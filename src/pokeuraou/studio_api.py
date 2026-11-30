"""Studio HTTP API extensions for ``pokeuraou`` (video import jobs + AI self-play viewer + live readout).

Keeps all PokéStudio-specific HTTP logic isolated from `analysis.py` so the core solver
and analysis service stay minimal and easy to merge.
"""

from __future__ import annotations

import contextlib
import json
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .kifu_to_record import _party_entries_to_roster, parse_pokepaste
from .match_store import (
    SCHEMA_V2,
    MatchStore,
    _choice_label_ja,
    build_match_v2,
    build_names_table,
    make_match_id,
)
from .names import Localiser, localiser
from .position import Position
from .regulation import Regulation, repo_root
from .teams import Roster
from .video_kifu import (
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicVlm,
    VlmClient,
    extract_video,
    resolve_anthropic_auth,
)


def _data_root(store: MatchStore) -> Path:
    """The ``data/`` directory: the match store's parent when it is one, else this checkout's."""
    cand = store.root.parent
    if cand.name == "data" and cand.is_dir():
        return cand
    return repo_root() / "data"


#: The paths a binary body is posted to (`liveview.LiveServer.binary_paths`): a raw video.
BINARY_PATHS = ("/api/videos/upload",)


def _under(root: Path, target: Path) -> Path | None:
    """``target`` resolved, when it is a file under ``root``; else None."""
    try:
        found = target.resolve()
        found.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return found if found.is_file() else None


def _safe_rel_jsonl(data_dir: Path, rel: str) -> Path | None:
    target = (data_dir / rel).resolve()
    root_res = data_dir.resolve()
    try:
        target.relative_to(root_res)
    except ValueError:
        return None
    if not target.is_file() or target.suffix.lower() != ".jsonl":
        return None
    return target


def list_selfplay_files(data_dir: Path, *, limit: int = 40) -> list[dict[str, Any]]:
    """Discover AI self-play / pool_match / human JSONL files under ``data/``."""
    candidates: list[Path] = []
    if not data_dir.is_dir():
        return []
    # Top-level demo JSONL files
    for p in data_dir.glob("*.jsonl"):
        if p.is_file():
            candidates.append(p)
    # Relevant subdirectories (skip discarded/ and raw priors/)
    prefixes = ("selfplay-mc", "matches-mc", "human", "selfplay-gen", "selfplay-hidden", "selfplay-open")
    for sub in data_dir.iterdir():
        if not sub.is_dir():
            continue
        if not any(sub.name.startswith(pref) for pref in prefixes):
            continue
        for p in sub.rglob("*.jsonl"):
            if p.is_file() and p.stat().st_size > 0:
                candidates.append(p)
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[dict[str, Any]] = []
    for p in candidates[:limit]:
        rel = p.relative_to(data_dir).as_posix()
        st = p.stat()
        out.append(
            {
                "file": rel,
                "name": p.name,
                "folder": p.parent.name if p.parent != data_dir else "",
                "sizeBytes": st.st_size,
                "updatedAt": int(st.st_mtime * 1000),
            }
        )
    return out


def list_selfplay_games(
    data_dir: Path, rel: str, *, offset: int = 0, limit: int = 30
) -> dict[str, Any] | None:
    path = _safe_rel_jsonl(data_dir, rel)
    if path is None:
        return None
    summaries: list[dict[str, Any]] = []
    total = 0
    with path.open("rb") as fh:
        for idx, raw in enumerate(fh):
            if not raw.strip():
                continue
            total += 1
            if idx < offset or len(summaries) >= limit:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            decs = [d for d in (rec.get("decisions") or []) if d.get("kind") == "move"]
            own_six = rec.get("ownSix") or [m.get("species", "") for m in (rec.get("ownTeam") or [])]
            foe_six = rec.get("foeSix") or [m.get("species", "") for m in (rec.get("foeTeam") or [])]
            win_rates = [
                (round(float(d["searchValue"]), 4) if d.get("searchValue") is not None else None)
                for d in decs
            ]
            summaries.append(
                {
                    "index": idx,
                    "file": rel,
                    "turns": len(decs),
                    "outcome": rec.get("outcome"),
                    "endReason": rec.get("endReason"),
                    "information": rec.get("information", "open"),
                    "objective": rec.get("searchObjective", ""),
                    "ownSix": own_six,
                    "foeSix": foe_six,
                    "winRates": win_rates,
                }
            )
    return {"file": rel, "total": total, "offset": offset, "games": summaries}


def _synth_selfplay_timeline(
    reg: Regulation,
    pos: Position,
    next_pos: Position | None,
    dec: dict[str, Any],
    loc: Localiser,
) -> list[dict[str, Any]]:
    """Build a readable action->effects timeline from a native self-play Decision + next Position."""
    nodes: list[dict[str, Any]] = []
    for side_idx, side_name, key in ((0, "ally", "ownChosen"), (1, "opponent", "foeChosen")):
        ch = dec.get(key)
        if not ch:
            continue
        label = _choice_label_ja(reg, pos, side_idx, str(ch), loc)
        nodes.append({"kind": "selfplay-choice", "side": side_name, "label": label, "choice": str(ch)})

    if next_pos is not None:
        effs: list[dict[str, Any]] = []
        for side_idx, side_name in ((0, "ally"), (1, "opponent")):
            before = {m.base_species: m for m in pos.sides[side_idx].pokemon}
            after = {m.base_species: m for m in next_pos.sides[side_idx].pokemon}
            for sp, bmon in before.items():
                amon = after.get(sp)
                if amon is None:
                    continue
                if not bmon.fainted and amon.fainted:
                    effs.append({"kind": "faint", "side": side_name, "target": sp})
                elif amon.hp != bmon.hp:
                    effs.append(
                        {
                            "kind": "hp",
                            "side": side_name,
                            "target": sp,
                            "hp": amon.hp,
                            "maxhp": amon.maxhp,
                            "hpPercent": int(round(amon.hp * 100.0 / max(amon.maxhp, 1))),
                        }
                    )
                if not bmon.is_mega and amon.is_mega:
                    effs.append({"kind": "mega-done", "side": side_name, "target": sp})
                if amon.boosts != bmon.boosts and amon.boosts:
                    effs.append(
                        {"kind": "stat-change", "side": side_name, "target": sp, "changes": amon.boosts}
                    )
        if effs:
            nodes.append({"kind": "turn-outcome", "side": None, "label": "ターン結果", "effects": effs})
    return nodes


def game_record_to_studio(
    record: dict[str, Any],
    reg: Regulation,
    *,
    loc: Localiser | None = None,
    match_id: str = "selfplay-0",
    label: str = "AI 自己対戦",
) -> dict[str, Any]:
    """Enrich any native `pokeuraou` ``GameRecord`` into ``pokeuraou-match-v2`` for Studio UI."""
    loc_obj = loc or localiser(reg, "ja")
    move_decs = [d for d in (record.get("decisions") or []) if d.get("kind") == "move"]
    final_pos = Position.from_json(record["finalPosition"]) if record.get("finalPosition") else None

    own_team = record.get("ownTeam") or []
    foe_team = record.get("foeTeam") or []
    own_six = record.get("ownSix") or [m.get("species", "") for m in own_team]
    foe_six = record.get("foeSix") or [m.get("species", "") for m in foe_team]

    enriched_decs: list[dict[str, Any]] = []
    for idx, dec in enumerate(move_decs):
        pos = Position.from_json(dec["position"])
        next_pos = (
            Position.from_json(move_decs[idx + 1]["position"]) if idx + 1 < len(move_decs) else final_pos
        )

        # Build clean boardDisplay from canonical Position
        slots_display: dict[str, dict[str, Any]] = {}
        for side_idx, prefix in ((0, "ally"), (1, "opp")):
            actives = pos.sides[side_idx].active_pokemon()
            for slot_i, slot_name in ((0, f"{prefix}_left"), (1, f"{prefix}_right")):
                mon = actives[slot_i] if slot_i < len(actives) else None
                if mon is None:
                    continue
                pct = int(round(mon.hp * 100.0 / max(mon.maxhp, 1))) if mon.hp > 0 else 0
                slots_display[slot_name] = {
                    "species": mon.base_species,
                    "hp": mon.hp,
                    "maxhp": mon.maxhp,
                    "hpPercent": pct,
                }

        # Format top choices for BOTH sides from ownActions/ownPolicy & foeActions/foePolicy
        own_chosen = dec.get("ownChosen")
        foe_chosen = dec.get("foeChosen")
        own_pairs = sorted(
            zip(dec.get("ownActions") or [], dec.get("ownPolicy") or [], strict=False),
            key=lambda x: -float(x[1]),
        )
        foe_pairs = sorted(
            zip(dec.get("foeActions") or [], dec.get("foePolicy") or [], strict=False),
            key=lambda x: -float(x[1]),
        )
        top_own = [
            {
                "choice": str(ch),
                "label": _choice_label_ja(reg, pos, 0, str(ch), loc_obj),
                "prob": round(float(p), 4),
                "isPlayed": bool(own_chosen and str(ch) == str(own_chosen)),
            }
            for ch, p in own_pairs[:6]
            if float(p) > 0.0005 or (own_chosen and str(ch) == str(own_chosen))
        ]
        top_foe = [
            {
                "choice": str(ch),
                "label": _choice_label_ja(reg, pos, 1, str(ch), loc_obj),
                "prob": round(float(p), 4),
                "isPlayed": bool(foe_chosen and str(ch) == str(foe_chosen)),
            }
            for ch, p in foe_pairs[:6]
            if float(p) > 0.0005 or (foe_chosen and str(ch) == str(foe_chosen))
        ]

        val0 = dec.get("searchValue")
        foe_val0 = dec.get("foeSearchValue")
        deep = dec.get("deepened") or [None, None]
        deep0 = deep[0] if (isinstance(deep, list) and deep and isinstance(deep[0], dict)) else {}
        cells = int(deep0.get("cells", deep0.get("spent", 0)) or 0)
        deep_steps = int(deep0.get("steps") or cells)
        deep_depth = int(deep0.get("depth") or 1) if deep0 else None
        deep_expanded = int(deep0.get("expanded") or 0) if deep0 else None
        deep_guard = int(deep0.get("levels") or 0) if deep0 else None

        own_played_rank = next(
            (i for i, (ch, _) in enumerate(own_pairs, start=1) if own_chosen and str(ch) == str(own_chosen)),
            None,
        )
        own_played_prob = next(
            (round(float(p), 4) for ch, p in own_pairs if own_chosen and str(ch) == str(own_chosen)),
            None,
        )
        foe_played_rank = next(
            (i for i, (ch, _) in enumerate(foe_pairs, start=1) if foe_chosen and str(ch) == str(foe_chosen)),
            None,
        )
        foe_played_prob = next(
            (round(float(p), 4) for ch, p in foe_pairs if foe_chosen and str(ch) == str(foe_chosen)),
            None,
        )

        analysis_obj = (
            {
                "winRate": round(float(val0), 4),
                **({"foeWinRate": round(float(foe_val0), 4)} if foe_val0 is not None else {}),
                "side": 0,
                "steps": deep_steps,
                "seconds": 0.0,
                "nodes": cells,
                **({"cells": cells} if cells else {}),
                **({"expanded": deep_expanded} if deep_expanded is not None else {}),
                **({"depth": deep_depth} if deep_depth is not None else {}),
                **({"guard": deep_guard} if deep_guard else {}),
                "stop": "selfplay",
                "totalChoices": len(own_pairs),
                "topChoices": top_own,
                "foeTopChoices": top_foe,
                "playedChoice": own_chosen,
                "playedLabel": (
                    _choice_label_ja(reg, pos, 0, str(own_chosen), loc_obj) if own_chosen else None
                ),
                "playedProb": own_played_prob,
                "playedRank": own_played_rank,
                "foePlayedChoice": foe_chosen,
                "foePlayedLabel": (
                    _choice_label_ja(reg, pos, 1, str(foe_chosen), loc_obj) if foe_chosen else None
                ),
                "foePlayedProb": foe_played_prob,
                "foePlayedRank": foe_played_rank,
            }
            if val0 is not None
            else None
        )

        enriched_decs.append(
            {
                **dec,
                "boardDisplay": {"slots": slots_display, "field": []},
                "timeline": _synth_selfplay_timeline(reg, pos, next_pos, dec, loc_obj),
                "analysis": analysis_obj,
            }
        )

    team_sheets = record.get("teamSheets") or [
        {"id": "side-0", "name": "側 0 (AI)", "sheet": own_team},
        {"id": "side-1", "name": "側 1 (AI)", "sheet": foe_team},
    ]
    obj_label = record.get("searchObjective", "value")
    info_label = record.get("information", "open")
    match: dict[str, Any] = {
        "schema": SCHEMA_V2,
        "sourceKind": "selfplay",
        "id": match_id,
        "label": label,
        "recordedAt": "",
        "format": "ots",
        "regulation": reg.meta.format_id,
        "information": str(info_label),
        "analysisStatus": "done",
        "outcome": record.get("outcome"),
        "endReason": record.get("endReason"),
        "ownSix": own_six,
        "foeSix": foe_six,
        "ownPick": record.get("ownPick") or [],
        "leads": record.get("leads") or [[], []],
        "teamSheets": team_sheets,
        "ownTeam": own_team,
        "foeTeam": foe_team,
        "observed": {"ally": {}, "opponent": {}},
        "decisions": enriched_decs,
        "notes": [f"AI 自己対戦ログ ({obj_label} / {info_label})"],
    }
    match["names"] = build_names_table(reg, match, loc=loc_obj)
    return match


# ----------------------------------------------------------------------------- Video import manager


class VideoImportManager:
    """Runs offline video extraction + port verification + auto-analysis in the background."""

    def __init__(
        self,
        reg: Regulation,
        store: MatchStore,
        *,
        loc: Localiser | None = None,
        on_match_ready: Callable[[str, float], None] | None = None,
        say: Callable[[str], None] = lambda _s: None,
    ) -> None:
        self.reg = reg
        self.store = store
        self.loc = loc or localiser(reg, "ja")
        self.on_match_ready = on_match_ready
        self.say = say
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            items = list(self.jobs.values())
        items.sort(key=lambda j: float(j.get("startedAt", 0.0)), reverse=True)
        return items[:20]

    def start_job(
        self,
        *,
        video_path: Path,
        display_name: str,
        party: list[dict[str, Any]] | None = None,
        foe_ots_text: str = "",
        use_vlm: bool = False,
        auto_seconds: float = 10.0,
        cleanup_path: Path | None = None,
    ) -> dict[str, Any]:
        job_id = make_match_id("vid")
        job: dict[str, Any] = {
            "jobId": job_id,
            "name": display_name,
            "status": "extracting",
            "matchId": None,
            "turns": 0,
            "error": None,
            "startedAt": time.time(),
        }
        with self.lock:
            self.jobs[job_id] = job

        def worker() -> None:
            try:
                own_roster: Roster | None = None
                if party:
                    r = _party_entries_to_roster(party, self.reg, name="自分(PokéStudio)")
                    if len(r.sets) >= 4:
                        own_roster = r
                foe_roster: Roster | None = None
                if foe_ots_text.strip():
                    sets = parse_pokepaste(foe_ots_text.strip(), self.reg)
                    if len(sets) >= 4:
                        foe_roster = Roster(
                            id="studio-ots",
                            name="相手(OTS)",
                            reg=self.reg,
                            sets=sets[:6],
                            shown_stats=[None] * min(len(sets), 6),
                            source={"kind": "pokepaste"},
                        )
                vlm: VlmClient | None = None
                if use_vlm and foe_roster is None:
                    kind, secret = resolve_anthropic_auth()
                    if secret:
                        vlm = AnthropicVlm(
                            api_key=secret if kind == "api_key" else "",
                            auth_token=secret if kind == "auth_token" else "",
                            model=DEFAULT_ANTHROPIC_MODEL,
                        )
                own_hint = [s.species for s in own_roster.sets] if own_roster else None
                foe_hint = [s.species for s in foe_roster.sets] if foe_roster else None
                kifu = extract_video(
                    video_path,
                    self.reg,
                    own_six_hint=own_hint,
                    foe_six_hint=foe_hint,
                    vlm=vlm,
                )
                kifu["sourceVideo"] = display_name
                with self.lock:
                    self.jobs[job_id]["status"] = "verifying"
                match = build_match_v2(
                    kifu,
                    self.reg,
                    own_roster=own_roster,
                    foe_roster=foe_roster,
                    view="live",
                    loc=self.loc,
                    verify=True,
                )
                self.store.save(match)
                with self.lock:
                    self.jobs[job_id]["status"] = "analyzing" if auto_seconds > 0 else "done"
                    self.jobs[job_id]["matchId"] = match["id"]
                    self.jobs[job_id]["turns"] = len(match["decisions"])
                self.say(f"動画インポート完了: {display_name} -> {match['id']} ({len(match['decisions'])}T)")
                if auto_seconds > 0 and self.on_match_ready is not None:
                    self.on_match_ready(str(match["id"]), auto_seconds)
                with self.lock:
                    self.jobs[job_id]["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.jobs[job_id]["status"] = "error"
                    self.jobs[job_id]["error"] = str(exc)
                self.say(f"動画インポート失敗 ({display_name}): {exc}")
            finally:
                if cleanup_path is not None and cleanup_path.exists():
                    with contextlib.suppress(OSError):
                        cleanup_path.unlink()

        threading.Thread(target=worker, daemon=True).start()
        return job


def handle_studio_http(
    service: Any,
    method: str,
    raw_path: str,
    body: bytes,
) -> tuple[int, dict[str, Any]] | None:
    """Handle PokéStudio extended endpoints (video import, AI self-play browser, live readout)."""
    parsed = urlsplit(raw_path)
    path = parsed.path
    qs = parse_qs(parsed.query)
    reg = service.analyzer.reg
    loc = service.analyzer.loc or localiser(reg, "ja")
    data_dir = _data_root(service.match_store)

    # 1. Latest live analysis readout for PokéStudio Live HUD
    if method == "GET" and path == "/api/live/latest":
        latest = getattr(service, "_latest_live_summary", None)
        return 200, {"ok": True, "latest": latest, "capture": service.capture.status()}

    # 2. Video import endpoints
    if method == "GET" and path == "/api/videos/jobs":
        return 200, {"ok": True, "jobs": service.video_importer.list_jobs()}

    if method == "POST" and path == "/api/videos/import":
        # JSON naming a video file under ``data/`` (a path elsewhere is refused unread, so a
        # request cannot read, or learn of, files outside it). The server has parsed the
        # body as a JSON object (Content-Type application/json).
        payload = json.loads(body.decode("utf-8")) if body else {}
        named = str(payload.get("videoPath") or "")
        if not named:
            return 400, {"ok": False, "error": "videoPath が必要です"}
        given = Path(named)
        vpath = _under(data_dir, given if given.is_absolute() else data_dir / given)
        if vpath is None:
            return 400, {"ok": False, "error": "videoPath は data/ の下の動画ファイルにしてください"}
        job = service.video_importer.start_job(
            video_path=vpath,
            display_name=vpath.name,
            party=payload.get("party"),
            foe_ots_text=str(payload.get("foeOtsText") or ""),
            # The VLM is sent images only when asked by name.
            use_vlm=payload.get("useVlm") is True,
            auto_seconds=float(payload.get("autoSeconds", service.auto_seconds)),
        )
        return 200, {"ok": True, "job": job}

    if method == "POST" and path == "/api/videos/upload":
        # The raw video bytes (Content-Type video/* or application/octet-stream), ?name=...
        try:
            if not body:
                return 400, {"ok": False, "error": "動画データが空です"}
            name = Path((qs.get("name") or ["upload.mp4"])[0]).name
            use_vlm = (qs.get("vlm") or ["0"])[0] == "1"
            auto_sec = float((qs.get("seconds") or [str(service.auto_seconds)])[0])
            suffix = Path(name).suffix or ".mp4"
            tmp = Path(tempfile.gettempdir()) / f"pokestudio_{make_match_id('up')}{suffix}"
            tmp.write_bytes(body)
            job = service.video_importer.start_job(
                video_path=tmp,
                display_name=name,
                use_vlm=use_vlm,
                auto_seconds=auto_sec,
                cleanup_path=tmp,
            )
            return 200, {"ok": True, "job": job}
        except Exception as exc:  # noqa: BLE001
            return 400, {"ok": False, "error": str(exc)}

    # 3. AI self-play JSONL browser endpoints
    if method == "GET" and path == "/api/selfplay/files":
        return 200, {"ok": True, "files": list_selfplay_files(data_dir)}

    if method == "GET" and path == "/api/selfplay/games":
        rel = (qs.get("file") or [""])[0]
        offset = int((qs.get("offset") or ["0"])[0])
        limit = min(100, int((qs.get("limit") or ["30"])[0]))
        res = list_selfplay_games(data_dir, rel, offset=offset, limit=limit)
        if res is None:
            return 404, {"ok": False, "error": "JSONL ファイルが見つかりません"}
        return 200, {"ok": True, **res}

    if method == "GET" and path == "/api/selfplay/game":
        rel = (qs.get("file") or [""])[0]
        idx = int((qs.get("index") or ["0"])[0])
        target = _safe_rel_jsonl(data_dir, rel)
        if target is None:
            return 404, {"ok": False, "error": "JSONL ファイルが見つかりません"}
        rec = None
        with target.open("rb") as fh:
            for cur_i, raw in enumerate(fh):
                if cur_i == idx:
                    rec = json.loads(raw)
                    break
        if rec is None:
            return 404, {"ok": False, "error": f"局 {idx} が見つかりません"}
        match = game_record_to_studio(
            rec,
            reg,
            loc=loc,
            match_id=f"selfplay-{target.stem}-{idx}",
            label=f"{target.name} #{idx + 1}",
        )
        return 200, {"ok": True, "match": match}

    return None


def _compute_action_order(
    reg: Regulation,
    pos: Position,
    own_act: Any,
    foe_act: Any,
    loc_obj: Localiser,
) -> list[dict[str, Any]]:
    """Compute Showdown Gen 9 turn execution order (switches, mega speed, dynamic Tailwind/TR)."""
    import numpy as np

    from .actions import MoveAction, SwitchAction
    from .battler import Battler, FieldState
    from .regulation import STAT_IDS
    from .speed import effective_speed, move_priority
    from .stats import nature_multipliers, stats_from_sp

    def _make_battler(mon: Any, species_override: str | None = None) -> Battler:
        sp_id = species_override or mon.species
        sp_entry = reg.species.get(sp_id) or reg.species.get(mon.base_species)
        base = np.array(
            [getattr(sp_entry.base_stats, k, 80) for k in STAT_IDS] if sp_entry else [80] * 6,
            dtype=np.int64,
        )
        sp_vec = np.array([int(mon.sp.get(k, 0)) for k in STAT_IDS], dtype=np.int64)
        nat_num = nature_multipliers(reg, [mon.nature or "Serious"])[0]
        final = stats_from_sp(reg, base, sp_vec, nat_num, level=mon.level)
        ab = (
            sp_entry.abilities[0]
            if (species_override and sp_entry and sp_entry.abilities)
            else mon.ability
        )
        return Battler(
            species=sp_id,
            types=tuple(sp_entry.types) if (species_override and sp_entry) else tuple(mon.types),
            ability=ab,
            item=mon.item,
            level=mon.level,
            stats=final,
            hp=np.array([mon.hp], dtype=np.int64),
            maxhp=np.array([mon.maxhp], dtype=np.int64),
            boosts=dict(mon.boosts),
            status=mon.status,
            volatiles=frozenset(mon.volatiles),
            gender=mon.gender,
            ability_state=dict(mon.ability_state),
        )

    side_conds: list[set[str]] = [
        {c.id for c in pos.sides[0].side_conditions},
        {c.id for c in pos.sides[1].side_conditions},
    ]
    pseudo = set(c.id for c in pos.field.pseudo_weather)
    trick_room = "trickroom" in pseudo

    # Build active battlers (applying mega form immediately for move-phase speed, since mega precedes moves)
    mega_flags: set[tuple[int, int]] = set()
    for s_idx, act in ((0, own_act), (1, foe_act)):
        for sa in act.slots:
            if isinstance(sa, MoveAction) and sa.mega:
                mega_flags.add((s_idx, sa.slot))

    battlers: list[dict[int, Battler]] = [{}, {}]
    for s_idx in (0, 1):
        for slot_i, p_idx in enumerate(pos.sides[s_idx].active):
            if p_idx is None:
                continue
            mon = next((m for m in pos.sides[s_idx].pokemon if m.slot == p_idx), None)
            if mon is None or mon.fainted:
                continue
            mega_sp = reg.mega_target(mon.species, mon.item) if (s_idx, slot_i) in mega_flags else None
            battlers[s_idx][slot_i] = _make_battler(mon, species_override=mega_sp)

    def _field_state() -> FieldState:
        return FieldState(
            weather=pos.field.weather,
            terrain=pos.field.terrain,
            pseudo_weather=frozenset(pseudo),
            side_conditions=(frozenset(side_conds[0]), frozenset(side_conds[1])),
            active_abilities=(
                tuple(b.ability for b in battlers[0].values()),
                tuple(b.ability for b in battlers[1].values()),
            ),
        )

    pending: list[dict[str, Any]] = []
    for s_idx, act in ((0, own_act), (1, foe_act)):
        side = pos.sides[s_idx]
        opp = pos.sides[1 - s_idx]
        for sa in act.slots:
            b = battlers[s_idx].get(sa.slot)
            if b is None:
                continue
            if isinstance(sa, SwitchAction):
                pending.append(
                    {
                        "order": 103,
                        "side": s_idx,
                        "slot": sa.slot,
                        "kind": "switch",
                        "species": b.species,
                        "mega": False,
                        "move": None,
                        "moveName": None,
                        "targetSpecies": None,
                        "switchSpecies": sa.species,
                        "priority": 0,
                    }
                )
            elif isinstance(sa, MoveAction):
                tgt_sp: str | None = None
                if sa.target and sa.target > 0:
                    t_idx = sa.target - 1
                    t_p = opp.active[t_idx] if t_idx < len(opp.active) else None
                    t_m = next((m for m in opp.pokemon if m.slot == t_p), None) if t_p is not None else None
                    tgt_sp = t_m.species if t_m else None
                elif sa.target and sa.target < 0:
                    t_idx = -sa.target - 1
                    t_p = side.active[t_idx] if t_idx < len(side.active) else None
                    t_m = next((m for m in side.pokemon if m.slot == t_p), None) if t_p is not None else None
                    tgt_sp = t_m.species if t_m else None
                prio = int(move_priority(reg, sa.move_id, b, _field_state()))
                pending.append(
                    {
                        "order": 200,
                        "side": s_idx,
                        "slot": sa.slot,
                        "kind": "move",
                        "species": b.species,
                        "mega": bool(sa.mega),
                        "move": sa.move_id,
                        "moveName": loc_obj.move(sa.move_id),
                        "targetSpecies": tgt_sp,
                        "switchSpecies": None,
                        "priority": prio,
                    }
                )

    resolved: list[dict[str, Any]] = []
    while pending:
        fs = _field_state()
        for item in pending:
            b = battlers[item["side"]][item["slot"]]
            item["speed"] = int(effective_speed(reg, b, fs, frozenset(side_conds[item["side"]]))[0])
        pending.sort(
            key=lambda it: (
                it["order"],
                -it["priority"],
                it["speed"] if trick_room else -it["speed"],
                it["side"],
                it["slot"],
            )
        )
        cur = pending.pop(0)
        tie = bool(
            pending
            and pending[0]["order"] == cur["order"]
            and pending[0]["priority"] == cur["priority"]
            and pending[0]["speed"] == cur["speed"]
        )
        resolved.append(
            {
                "step": len(resolved) + 1,
                "side": cur["side"],
                "slot": cur["slot"],
                "kind": cur["kind"],
                "species": cur["species"],
                "mega": cur["mega"],
                "move": cur["move"],
                "moveName": cur["moveName"],
                "targetSpecies": cur["targetSpecies"],
                "switchSpecies": cur["switchSpecies"],
                "priority": cur["priority"],
                "speed": cur["speed"],
                "speedTie": False,
            }
        )
        if tie and pending:
            pending[0]["_tie_with_prev"] = True
        if cur.get("_tie_with_prev"):
            resolved[-1]["speedTie"] = True

        # Gen 9 dynamic speed-order updates mid-turn
        if cur["kind"] == "move":
            if cur["move"] == "tailwind":
                side_conds[cur["side"]].add("tailwind")
            elif cur["move"] == "trickroom":
                if "trickroom" in pseudo:
                    pseudo.discard("trickroom")
                else:
                    pseudo.add("trickroom")
                trick_room = "trickroom" in pseudo

    return resolved


def simulate_what_if(
    reg: Regulation,
    position_dict: dict[str, Any],
    own_choice: str,
    foe_choice: str,
    *,
    loc: Localiser | None = None,
) -> dict[str, Any]:
    """Run Rust `engine.turn` on one `(ownChoice, foeChoice)` pair for instant what-if preview."""
    from . import engine
    from .actions import side_actions
    from .chance import ChanceConfig
    from .humanplay import parse_choice

    loc_obj = loc or localiser(reg, "ja")
    pos = Position.from_json(position_dict)
    own_act = parse_choice(own_choice, side_actions(reg, pos, 0))
    foe_act = parse_choice(foe_choice, side_actions(reg, pos, 1))
    res = engine.turn(reg, pos, [own_act, foe_act], ChanceConfig(), full=True)
    if not res.outcomes:
        raise ValueError("シミュレーション結果が空でした")

    ordered = sorted(res.outcomes, key=lambda b: -float(b.probability))

    def _pct(hp: int, maxhp: int) -> int:
        if hp <= 0 or maxhp <= 0:
            return 0
        return max(1, int(round(hp * 100.0 / maxhp)))

    def _serialize_branch(br: Any) -> tuple[dict[str, Any], list[str]]:
        bpos = br.position
        sides_out: list[list[dict[str, Any]]] = []
        summary: list[str] = []
        for s_idx in (0, 1):
            before_by_slot = {m.slot: m for m in pos.sides[s_idx].pokemon}
            before_active = set(s for s in pos.sides[s_idx].active if s is not None)
            after_active = set(s for s in bpos.sides[s_idx].active if s is not None)
            side_rows: list[dict[str, Any]] = []
            for amon in bpos.sides[s_idx].pokemon:
                bmon = before_by_slot.get(amon.slot)
                prev_hp = int(bmon.hp) if bmon else int(amon.hp)
                prev_max = int(bmon.maxhp) if bmon else int(amon.maxhp)
                prev_pct = _pct(prev_hp, prev_max)
                hp_pct = _pct(int(amon.hp), int(amon.maxhp))
                became_mega = bool(amon.is_mega and (not bmon or not bmon.is_mega))
                item_consumed = bool(bmon and bmon.item and not amon.item)
                switched_in = bool(amon.slot in after_active and amon.slot not in before_active)
                side_rows.append(
                    {
                        "slot": int(amon.slot),
                        "species": amon.species,
                        "baseSpecies": amon.base_species,
                        "prevHp": prev_hp,
                        "prevMaxhp": prev_max,
                        "hp": int(amon.hp),
                        "maxhp": int(amon.maxhp),
                        "prevPct": prev_pct,
                        "hpPct": hp_pct,
                        "fainted": bool(amon.fainted),
                        "wasFainted": bool(bmon.fainted) if bmon else False,
                        "isMega": bool(amon.is_mega),
                        "becameMega": became_mega,
                        "status": amon.status,
                        "boosts": dict(amon.boosts),
                        "item": amon.item,
                        "itemConsumed": item_consumed,
                        "switchedIn": switched_in,
                    }
                )
                sp_ja = loc_obj.species(amon.base_species)
                if amon.fainted and (not bmon or not bmon.fainted):
                    summary.append(f"{sp_ja} ひんし")
                elif int(amon.hp) != prev_hp:
                    if s_idx == 0:
                        summary.append(f"{sp_ja} {prev_hp}→{int(amon.hp)}")
                    else:
                        summary.append(f"{sp_ja} {prev_pct}%→{hp_pct}%")
                if switched_in:
                    summary.append(f"{sp_ja} 登場")
                if became_mega:
                    summary.append(f"{sp_ja} メガ")
                if item_consumed and bmon and bmon.item:
                    summary.append(f"{sp_ja} {loc_obj.item(bmon.item)}消費")
            sides_out.append(side_rows)

        field_added: list[str] = []
        for s_idx, prefix in ((0, "自分"), (1, "相手")):
            before_sc = {c.id for c in pos.sides[s_idx].side_conditions}
            for sc in bpos.sides[s_idx].side_conditions:
                if sc.id not in before_sc:
                    field_added.append(f"{prefix} {sc.id}")
                    summary.append(f"{prefix} {sc.id}")
        if bpos.field.weather and bpos.field.weather != pos.field.weather:
            field_added.append(bpos.field.weather)
            summary.append(bpos.field.weather)
        if bpos.field.terrain and bpos.field.terrain != pos.field.terrain:
            field_added.append(bpos.field.terrain)
            summary.append(bpos.field.terrain)

        branch_dict = {
            "prob": round(float(br.probability), 4),
            "ended": bool(bpos.ended),
            "winner": bpos.winner,
            "active": [list(bpos.sides[0].active), list(bpos.sides[1].active)],
            "sides": sides_out,
            "fieldAdded": field_added,
            "notes": [str(c) for c in (getattr(br, "chances", None) or [])][:4],
        }
        return branch_dict, summary[:6]

    primary_dict, _ = _serialize_branch(ordered[0])
    branches_summary: list[dict[str, Any]] = []
    for br in ordered[:3]:
        b_dict, b_sum = _serialize_branch(br)
        branches_summary.append({"prob": b_dict["prob"], "summary": b_sum})

    try:
        action_order = _compute_action_order(reg, pos, own_act, foe_act, loc_obj)
    except Exception:  # noqa: BLE001
        action_order = []

    return {
        "ownChoice": own_choice,
        "foeChoice": foe_choice,
        "primary": primary_dict,
        "branches": branches_summary,
        "actionOrder": action_order,
    }


__all__ = [
    "VideoImportManager",
    "game_record_to_studio",
    "handle_studio_http",
    "list_selfplay_files",
    "list_selfplay_games",
    "simulate_what_if",
]
