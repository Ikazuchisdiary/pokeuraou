"""One ``pokeuraou-match-v2`` kifu for every entry path, and the evaluation curve over it.

`match_store.build_match_v2` makes the record of a video or a live capture. This module makes
the same record from the other paths, so one viewer opens any game:

* `match_from_game_record`: a native ``GameRecord`` line (self-play, a board, a human game).
* `match_from_human_play`: `humanplay.play`'s record line (``tools/play_human.py``).
* `match_from_transcript`: one line of a time match's ``transcripts-worker*.jsonl``, with both
  seats' reads (values and mixtures) and its AIVAT terms when the run had them.
* `match_from_ranked_board`: the ranked screen's typed-in match (`rankedboard.BoardApp`), with
  the CTS belief (``ctsBelief`` / ``ctsBeliefSummary``, ``pokeuraou-cts-belief-v1``).
* `convert_any`: whichever of these a JSON object is (the viewer's import).

Every builder returns a dict that `tools/analyze.py --record` and `analysis.load_games` read
as they read a video match: ``decisions`` are the move decisions with their ``position``,
``shownIdentities``, ``ownChosen`` / ``foeChosen``, ``ownActions`` / ``ownPolicy``,
``foeActions`` / ``foePolicy`` and ``searchValue`` (side 0's win probability), plus the
viewer's ``boardDisplay``, ``timeline`` and ``analysis``. Replacement decisions are kept apart
under ``replacements`` (with their index in the original record), so nothing is dropped.

`eval_curve` reads the turn-by-turn value the same way whatever the source.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .names import Localiser, localiser
from .position import Position
from .regulation import Regulation, to_id

SCHEMA_V2 = "pokeuraou-match-v2"

#: Labels the viewer shows for each source kind.
SOURCE_LABELS_JA = {
    "video": "動画",
    "live": "ライブ",
    "human_play": "対人戦",
    "ranked_entry": "ランクマ検討",
    "time_match": "時間対局",
    "selfplay": "自己対戦",
    "import": "読み込み",
}

#: A change of side 0's win probability this large between two turns is a swing.
SWING = 0.15

#: Keys of a native record that are not copied verbatim (they are rebuilt).
_REBUILT = frozenset({"decisions"})


# ----------------------------------------------------------------------------- small helpers


def now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _round(value: Any, digits: int = 4) -> float | None:  # noqa: ANN401
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def source_of(match: dict[str, Any]) -> dict[str, Any]:
    """The match's ``source`` (``{"kind": ...}``), inferred for a file written before it existed.

    A video or live match from `build_match_v2` has no ``source``: a live capture's id ends
    in ``-live`` (`make_match_id("live")`), anything else built from a kifu is a video. The
    Studio self-play view wrote ``sourceKind``."""
    src = match.get("source")
    if isinstance(src, dict) and src.get("kind"):
        return dict(src)
    legacy = match.get("sourceKind")
    if isinstance(legacy, str) and legacy:
        return {"kind": legacy}
    mid = str(match.get("id") or "")
    if mid.endswith("-live") or "live-capture" in str(match.get("label") or ""):
        return {"kind": "live"}
    if match.get("kind") == "pokecam-record" or "observed" in match:
        return {"kind": "video"}
    if match.get("human"):
        return {"kind": "human_play"}
    return {"kind": "import"}


#: A record's ``format``: an open sheet, a closed one, or an open one with the SP hidden
#: (``ots-sp``: the nature shown, as in Pokemon Champions; ``ots-nature-sp``: both hidden;
#: `ots_belief.KNOWLEDGE`).
FORMATS = ("ots", "cts", "ots-sp", "ots-nature-sp")


def match_format(match: dict[str, Any]) -> str:
    """One of `FORMATS`: the record's own, else CTS for a ranked match and OTS otherwise."""
    fmt = match.get("format")
    if fmt in FORMATS:
        return str(fmt)
    return "cts" if source_of(match)["kind"] == "ranked_entry" else "ots"


def selection_of(match: dict[str, Any]) -> dict[str, Any]:
    """Who each side had and brought, the leads first (the selection is ordered)."""
    return {
        "ownSix": list(match.get("ownSix") or []),
        "foeSix": list(match.get("foeSix") or []),
        "ownPick": list(match.get("ownPick") or []),
        "foePick": list(match.get("foePick") or []),
        "leads": list(match.get("leads") or [[], []]),
    }


def result_of(match: dict[str, Any]) -> dict[str, Any]:
    """The result: side 0's outcome, why the game ended, and the winner's side (None: none/draw)."""
    outcome = match.get("outcome")
    if outcome is None:
        winner = None
    else:
        val = float(outcome)
        winner = None if val == 0.5 else (0 if val > 0.5 else 1)
    return {"outcome": outcome, "endReason": match.get("endReason"), "winner": winner}


def normalize_match_v2(
    match: dict[str, Any],
    *,
    reg: Regulation | None = None,
    loc: Localiser | None = None,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fill in place, and return, the keys every v2 match carries; nothing present is changed.

    ``schema``, ``id``, ``recordedAt`` and ``createdAt`` (the same time), ``format``,
    ``source``, ``analysisStatus``, ``selection``, ``result`` and, with ``reg``, ``names``;
    on each decision ``boardDisplay``, ``timeline`` and ``analysis`` (None when absent)."""
    from .match_store import build_names_table, make_match_id

    match["schema"] = SCHEMA_V2
    if source is not None:
        match["source"] = dict(source)
    elif not isinstance(match.get("source"), dict):
        match["source"] = source_of(match)
    kind = str(match["source"].get("kind") or "import")
    if not match.get("id"):
        match["id"] = make_match_id(kind)
    stamp = match.get("recordedAt") or match.get("createdAt") or now_iso()
    match["recordedAt"] = stamp
    match.setdefault("createdAt", stamp)
    match["format"] = match_format(match)
    for dec in match.get("decisions") or []:
        dec.setdefault("kind", "move")
        dec.setdefault("boardDisplay", {"slots": {}, "field": []})
        dec.setdefault("timeline", [])
        dec.setdefault("analysis", None)
    if "analysisStatus" not in match:
        decs = match.get("decisions") or []
        done = bool(decs) and all(d.get("analysis") is not None for d in decs)
        match["analysisStatus"] = "done" if done else "pending"
    match["selection"] = {**selection_of(match), **(match.get("selection") or {})}
    match["result"] = {**result_of(match), **(match.get("result") or {})}
    if reg is not None and not match.get("names"):
        match["names"] = build_names_table(reg, match, loc=loc)
    return match


def eval_curve(match: dict[str, Any]) -> list[dict[str, Any]]:
    """Side 0's win probability turn by turn, whatever the source.

    One entry a move decision: ``decision`` (its index), ``turn``, ``value`` (``searchValue``,
    else the analysis' ``winRate``; None when the turn was not read), ``delta`` from the last
    read turn, ``swing`` (``|delta|`` at least `SWING`), ``playedLabel`` / ``bestLabel`` /
    ``playedGrade`` from the analysis, ``foeValue`` (the other seat's own read, in side 0's
    units, when it had one) and ``aivat`` (the turn's chance and action terms, when present).
    When the result is known a last entry (``final``: True, ``decision`` None) holds it."""
    out: list[dict[str, Any]] = []
    prev: float | None = None
    last_turn = 0
    for i, dec in enumerate(match.get("decisions") or []):
        if dec.get("kind", "move") != "move":
            continue
        ana = dec.get("analysis") or {}
        value = _round(dec.get("searchValue"))
        if value is None:
            value = _round(ana.get("winRate"))
        delta = None if value is None or prev is None else round(value - prev, 4)
        top = ana.get("topChoices") or []
        turn = int(dec.get("turn") or last_turn + 1)
        entry: dict[str, Any] = {
            "decision": i,
            "turn": turn,
            "value": value,
            "delta": delta,
            "swing": bool(delta is not None and abs(delta) >= SWING),
            "playedLabel": ana.get("playedLabel"),
            "bestLabel": top[0].get("label") if top else None,
            "playedGrade": ana.get("playedGrade"),
        }
        foe = _round(dec.get("foeSearchValue"))
        if foe is None:
            foe = _round(ana.get("foeWinRate"))
        if foe is not None:
            entry["foeValue"] = foe
        if dec.get("aivat") is not None:
            entry["aivat"] = dec["aivat"]
        out.append(entry)
        last_turn = turn
        if value is not None:
            prev = value
    outcome = match.get("outcome")
    if outcome is not None and out:
        value = float(outcome)
        out.append({
            "decision": None, "turn": last_turn + 1, "value": value,
            "delta": None if prev is None else round(value - prev, 4),
            "swing": False, "final": True,
        })
    return out


def summary_fields(match: dict[str, Any]) -> dict[str, Any]:
    """What the match list adds to a stored match's summary (source, CTS belief, times)."""
    src = source_of(match)
    return {
        "source": src,
        "sourceLabel": SOURCE_LABELS_JA.get(str(src.get("kind")), str(src.get("kind"))),
        "createdAt": match.get("createdAt") or match.get("recordedAt") or "",
        "hasCtsBelief": bool(match.get("ctsBeliefSummary") or match.get("ctsBelief")),
        "hasAivat": bool(match.get("aivat")),
    }


def save_match(match: dict[str, Any], target: Path) -> Path:
    """Write ``match`` as pretty JSON (UTF-8, LF): ``target`` itself when it names a ``.json``
    file, else ``<target>/<id>.json`` (the directory is a `MatchStore`)."""
    from .match_store import MatchStore

    if target.suffix.lower() == ".json":
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_bytes((json.dumps(match, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        tmp.replace(target)
        return target
    return MatchStore(target).save(match)


# ----------------------------------------------------------------------------- the board display


def _hp_pct(hp: int, maxhp: int) -> int:
    return int(round(hp * 100.0 / max(maxhp, 1))) if hp > 0 else 0


def board_display(pos: Position) -> dict[str, Any]:
    """The viewer's board of a canonical position: the four actives' HP and the field's timers."""
    slots: dict[str, dict[str, Any]] = {}
    for side_idx, prefix in ((0, "ally"), (1, "opp")):
        actives = pos.sides[side_idx].active_pokemon()
        for slot_i, slot_name in ((0, f"{prefix}_left"), (1, f"{prefix}_right")):
            mon = actives[slot_i] if slot_i < len(actives) else None
            if mon is None:
                continue
            entry: dict[str, Any] = {
                "species": mon.base_species,
                "hp": mon.hp,
                "maxhp": mon.maxhp,
                "hpPercent": _hp_pct(mon.hp, mon.maxhp),
            }
            if mon.species != mon.base_species:
                entry["form"] = mon.species
            if mon.status:
                entry["status"] = mon.status
            boosts = {k: v for k, v in (mon.boosts or {}).items() if v}
            if boosts:
                entry["boosts"] = boosts
            slots[slot_name] = entry
    fld: list[dict[str, Any]] = []
    f = pos.field
    if f.weather:
        fld.append({"effect": to_id(f.weather), "remaining": f.weather_duration})
    if f.terrain:
        fld.append({"effect": to_id(f.terrain), "remaining": f.terrain_duration})
    for eff in f.pseudo_weather:
        fld.append({"effect": eff.id, "remaining": eff.duration})
    for side_idx, side_name in ((0, "ally"), (1, "opponent")):
        for eff in pos.sides[side_idx].side_conditions:
            row: dict[str, Any] = {"effect": eff.id, "remaining": eff.duration, "side": side_name}
            if eff.layers:
                row["layers"] = eff.layers
            fld.append(row)
    return {"slots": slots, "field": fld}


def outcome_timeline(
    reg: Regulation,
    pos: Position,
    next_pos: Position | None,
    dec: dict[str, Any],
    loc: Localiser,
) -> list[dict[str, Any]]:
    """A turn's timeline read from its two positions: each side's choice, then what changed
    (HP, faints, Mega Evolution, stat stages) as one ``turn-outcome`` node."""
    from .match_store import _choice_label_ja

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
                    effs.append({
                        "kind": "hp", "side": side_name, "target": sp, "hp": amon.hp,
                        "maxhp": amon.maxhp, "hpPercent": _hp_pct(amon.hp, amon.maxhp),
                    })
                if not bmon.is_mega and amon.is_mega:
                    effs.append({"kind": "mega-done", "side": side_name, "target": sp})
                if amon.boosts != bmon.boosts and amon.boosts:
                    effs.append({"kind": "stat-change", "side": side_name, "target": sp,
                                 "changes": amon.boosts})
        if effs:
            nodes.append({"kind": "turn-outcome", "side": None, "label": "ターン結果", "effects": effs})
    return nodes


# The port's trace lines (`engine.turn(..., events=True)`) a timeline reads; the rest are
# kept as plain log lines.
_HP_LINE = re.compile(r"^(p[12])([ab]) ([+-])(\d+) \((.+)\)$")
_FAINTED = re.compile(r"^(p[12])([ab]) fainted$")
_SWITCH_IN = re.compile(r"^(p[12])([ab]) <- (\S+)$")
_STATUS_LINE = re.compile(r"^(p[12])([ab]) -> (brn|psn|tox|par|slp|frz)(?: \((.+)\))?$")
_BOOST_LINE = re.compile(r"^(p[12])([ab]) (\w+) ([+-]\d+) -> ([+-]?\d+)(?: \((.+)\))?$")
_PROTECTED = re.compile(r"^(p[12])([ab]) (.+) protected \((\d+) in (\d+)\)$")
_SIDE_NAMES = {"p1": "ally", "p2": "opponent"}


def trace_timeline(
    pos: Position, lines: Sequence[str], acts: Sequence[Sequence[Any]]
) -> list[dict[str, Any]]:
    """A turn's timeline from the port's trace (a time match transcript's ``events``): one
    node an action (``acts``: ``[start line, "p1a <move>" | "p1a switch-><id>" | "p1a mega"]``)
    with its HP, faint, status, stat-stage and protect lines as effects; lines no rule reads
    are ``log`` effects with the text. The end of the turn is a ``residual`` node."""
    at: dict[str, str] = {}
    maxhp: dict[str, int] = {}
    by_species: dict[tuple[str, str], int] = {}
    for si, side in enumerate(pos.sides):
        tag = f"p{si + 1}"
        for slot, party in enumerate(side.active):
            if party is not None:
                at[f"{tag}{'ab'[slot]}"] = side.pokemon[party].base_species
                maxhp[f"{tag}{'ab'[slot]}"] = side.pokemon[party].maxhp
        for mon in side.pokemon:
            by_species[(tag, to_id(mon.species))] = mon.maxhp
            by_species[(tag, to_id(mon.base_species))] = mon.maxhp

    def effect(line: str) -> dict[str, Any]:
        if m := _HP_LINE.match(line):
            tag, slot, sign, amount, reason = m.groups()
            code = tag + slot
            amt = int(amount) * (-1 if sign == "-" else 1)
            out: dict[str, Any] = {"kind": "hp", "side": _SIDE_NAMES[tag], "target": at.get(code, code),
                                   "change": amt, "cause": reason}
            if maxhp.get(code):
                out["changePercent"] = round(amt * 100.0 / maxhp[code], 1)
            return out
        if m := _FAINTED.match(line):
            tag, slot = m.groups()
            return {"kind": "faint", "side": _SIDE_NAMES[tag], "target": at.get(tag + slot, tag + slot)}
        if m := _STATUS_LINE.match(line):
            tag, slot, status, _why = m.groups()
            return {"kind": "status", "side": _SIDE_NAMES[tag], "target": at.get(tag + slot, tag + slot),
                    "status": status}
        if m := _BOOST_LINE.match(line):
            tag, slot, stat, amount, _now, _why = m.groups()
            return {"kind": "stat-change", "side": _SIDE_NAMES[tag],
                    "target": at.get(tag + slot, tag + slot), "changes": {stat: int(amount)}}
        if m := _PROTECTED.match(line):
            tag, slot = m.group(1), m.group(2)
            return {"kind": "protected", "side": _SIDE_NAMES[tag], "target": at.get(tag + slot, tag + slot)}
        return {"kind": "log", "text": line}

    def enter(line: str) -> dict[str, Any] | None:
        if m := _SWITCH_IN.match(line):
            tag, slot, sid = m.groups()
            code = tag + slot
            at[code] = to_id(sid)
            maxhp[code] = by_species.get((tag, to_id(sid)), maxhp.get(code, 0))
            return {"kind": "switch", "side": _SIDE_NAMES[tag], "actor": to_id(sid), "direction": "in",
                    "reason": "switch"}
        return None

    nodes: list[dict[str, Any]] = []
    bounds = [int(a[0]) for a in acts] + [len(lines)]
    if acts and int(acts[0][0]) > 0:
        pre = [effect(ln) for ln in lines[: int(acts[0][0])] if enter(ln) is None]
        if pre:
            nodes.append({"kind": "pre", "side": None, "effects": pre})
    for k, act in enumerate(acts):
        start, label = int(act[0]), str(act[1])
        chunk = list(lines[start: bounds[k + 1]])
        words = label.split()
        code = words[0] if words else ""
        rest = " ".join(words[1:])
        side = _SIDE_NAMES.get(code[:2])
        if label == "residual" or side is None:
            effs = [effect(ln) for ln in chunk if enter(ln) is None]
            if effs:
                nodes.append({"kind": "residual", "side": None, "effects": effs})
            continue
        actor = at.get(code, code)
        if rest.startswith("switch->"):
            node: dict[str, Any] = {"kind": "switch", "side": side, "actor": to_id(rest[len("switch->"):]),
                                    "direction": "in", "reason": "switch", "from": actor}
            for ln in chunk:
                enter(ln)
            nodes.append(node)
            continue
        if rest == "mega":
            node = {"kind": "mega", "side": side, "actor": actor, "effects": []}
        else:
            node = {"kind": "action", "side": side, "actor": actor, "move": to_id(rest), "effects": []}
        for ln in chunk:
            if (switched := enter(ln)) is not None:
                if node["kind"] == "mega":
                    node["to"] = switched["actor"]
                continue
            node["effects"].append(effect(ln))
        nodes.append(node)
    if not acts and lines:
        nodes.append({"kind": "residual", "side": None,
                      "effects": [effect(ln) for ln in lines if enter(ln) is None]})
    return nodes


# ----------------------------------------------------------------------------- native records


def _pairs(actions: Sequence[Any], policy: Sequence[Any]) -> list[tuple[str, float]]:
    return sorted(
        ((str(a), float(p)) for a, p in zip(actions or [], policy or [], strict=False)),
        key=lambda x: -x[1],
    )


def recorded_analysis(
    reg: Regulation,
    pos: Position,
    dec: dict[str, Any],
    loc: Localiser,
    *,
    stop: str,
) -> dict[str, Any] | None:
    """The viewer's ``analysis`` of a decision read when it was played: both sides' heaviest
    moves (labels in Japanese), where the moves played stand in them, and the read's value."""
    from .match_store import _choice_label_ja

    val0 = dec.get("searchValue")
    if val0 is None:
        return None
    own_chosen = dec.get("ownChosen")
    foe_chosen = dec.get("foeChosen")
    own_pairs = _pairs(dec.get("ownActions") or [], dec.get("ownPolicy") or [])
    foe_pairs = _pairs(dec.get("foeActions") or [], dec.get("foePolicy") or [])

    def top(pairs: list[tuple[str, float]], side: int, played: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        return [
            {"choice": ch, "label": _choice_label_ja(reg, pos, side, ch, loc), "prob": round(p, 4),
             "isPlayed": bool(played and ch == str(played))}
            for ch, p in pairs[:6]
            if p > 0.0005 or (played and ch == str(played))
        ]

    def where(pairs: list[tuple[str, float]], played: Any) -> tuple[int | None, float | None]:  # noqa: ANN401
        for rank, (ch, p) in enumerate(pairs, start=1):
            if played and ch == str(played):
                return rank, round(p, 4)
        return None, None

    own_rank, own_prob = where(own_pairs, own_chosen)
    foe_rank, foe_prob = where(foe_pairs, foe_chosen)
    deep = dec.get("deepened") or [None, None]
    deep0 = deep[0] if isinstance(deep, list) and deep and isinstance(deep[0], dict) else {}
    cells = int(deep0.get("cells", deep0.get("spent", 0)) or 0)
    foe_val = dec.get("foeSearchValue")
    from .match_store import _grade_played_move

    return {
        "winRate": round(float(val0), 4),
        **({"foeWinRate": round(float(foe_val), 4)} if foe_val is not None else {}),
        "side": 0,
        "steps": int(deep0.get("steps") or cells),
        "seconds": 0.0,
        "nodes": cells,
        **({"cells": cells} if cells else {}),
        **({"expanded": int(deep0.get("expanded") or 0)} if deep0 else {}),
        **({"depth": int(deep0.get("depth") or 1)} if deep0 else {}),
        **({"guard": int(deep0["levels"])} if deep0.get("levels") else {}),
        "stop": stop,
        "totalChoices": len(own_pairs),
        "topChoices": top(own_pairs, 0, own_chosen),
        "foeTopChoices": top(foe_pairs, 1, foe_chosen),
        "playedChoice": own_chosen,
        "playedLabel": _choice_label_ja(reg, pos, 0, str(own_chosen), loc) if own_chosen else None,
        "playedProb": own_prob,
        "playedRank": own_rank,
        "playedGrade": _grade_played_move(own_prob, None),
        "foePlayedChoice": foe_chosen,
        "foePlayedLabel": _choice_label_ja(reg, pos, 1, str(foe_chosen), loc) if foe_chosen else None,
        "foePlayedProb": foe_prob,
        "foePlayedRank": foe_rank,
    }


def _team_sheets(record: dict[str, Any], names: Sequence[str]) -> list[dict[str, Any]]:
    sheets = record.get("teamSheets")
    if sheets and len(sheets) == 2:
        return list(sheets)
    ids = list(record.get("teams") or ["side-0", "side-1"])
    return [
        {"id": str(ids[0]), "name": names[0], "sheet": list(record.get("ownTeam") or [])},
        {"id": str(ids[1]), "name": names[1], "sheet": list(record.get("foeTeam") or [])},
    ]


def match_from_game_record(
    record: dict[str, Any],
    reg: Regulation,
    *,
    source: dict[str, Any] | None = None,
    match_id: str | None = None,
    label: str | None = None,
    loc: Localiser | None = None,
    recorded_at: str | None = None,
    side_names: Sequence[str] = ("側 0", "側 1"),
) -> dict[str, Any]:
    """A native ``GameRecord`` line as a ``pokeuraou-match-v2`` match.

    Every key of the record is kept (``ownTeam``, ``human``, ``teams``, ``pool``,
    ``finalPosition``, ...). The move decisions are the match's ``decisions``, each with its
    board, a timeline read from the next position and the read it was played with as
    ``analysis``; the replacement and self-switch decisions go to ``replacements``."""
    from .match_store import build_names_table, make_match_id

    loc_obj = loc or localiser(reg, "ja")
    src = dict(source or {"kind": "selfplay"})
    kind = str(src.get("kind") or "selfplay")
    all_decs = list(record.get("decisions") or [])
    move_idx = [i for i, d in enumerate(all_decs) if d.get("kind", "move") == "move"]
    final_pos = Position.from_json(record["finalPosition"]) if record.get("finalPosition") else None
    own_team = record.get("ownTeam") or []
    foe_team = record.get("foeTeam") or []

    decisions: list[dict[str, Any]] = []
    for k, i in enumerate(move_idx):
        dec = all_decs[i]
        pos = Position.from_json(dec["position"])
        nxt_i = move_idx[k + 1] if k + 1 < len(move_idx) else None
        next_pos = Position.from_json(all_decs[nxt_i]["position"]) if nxt_i is not None else final_pos
        out = {
            **dec,
            "kind": "move",
            "recordIndex": i,
            "boardDisplay": board_display(pos),
            "timeline": outcome_timeline(reg, pos, next_pos, dec, loc_obj),
            "analysis": recorded_analysis(reg, pos, dec, loc_obj, stop=kind),
        }
        decisions.append(out)
    replacements = [
        {**d, "recordIndex": i} for i, d in enumerate(all_decs) if d.get("kind", "move") != "move"
    ]
    own_six = record.get("ownSix") or [m.get("species", "") for m in own_team]
    foe_six = record.get("foeSix") or [m.get("species", "") for m in foe_team]
    stamp = recorded_at or record.get("recordedAt") or now_iso()
    base = {k: v for k, v in record.items() if k not in _REBUILT}
    match: dict[str, Any] = {
        **base,
        "schema": SCHEMA_V2,
        "sourceKind": kind,
        "source": src,
        "id": match_id or record.get("id") or make_match_id(kind),
        "label": label or record.get("label") or SOURCE_LABELS_JA.get(kind, kind),
        "recordedAt": stamp,
        "createdAt": stamp,
        "format": record.get("format") if record.get("format") in FORMATS else "ots",
        "regulation": reg.meta.format_id,
        "information": str(record.get("information", "open")),
        "analysisStatus": "done" if decisions and all(d["analysis"] for d in decisions) else "pending",
        "outcome": record.get("outcome"),
        "endReason": record.get("endReason"),
        "ownSix": own_six,
        "foeSix": foe_six,
        "ownPick": record.get("ownPick") or [],
        "foePick": record.get("foePick") or [],
        "leads": record.get("leads") or [[], []],
        "teamSheets": _team_sheets(record, side_names),
        "ownTeam": own_team,
        "foeTeam": foe_team,
        "observed": record.get("observed") or {"ally": {}, "opponent": {}},
        "decisions": decisions,
        "replacements": replacements,
    }
    match["selection"] = selection_of(match)
    match["result"] = result_of(match)
    match["names"] = build_names_table(reg, match, loc=loc_obj)
    return match


def match_from_human_play(
    payload: dict[str, Any],
    reg: Regulation,
    *,
    loc: Localiser | None = None,
    match_id: str | None = None,
) -> dict[str, Any]:
    """`humanplay.play`'s record line (``tools/play_human.py``) as a v2 match, from the
    person's side: side 0 is named ``あなた`` or ``AI`` by ``human.side``."""
    human = payload.get("human") or {}
    you = int(human.get("side", 0))
    names = ["あなた" if s == you else "AI" for s in (0, 1)]
    outcome = payload.get("outcome")
    result = "引き分け・打ち切り" if outcome is None else (
        "あなたの勝ち" if (float(outcome) > 0.5) == (you == 0) else "あなたの負け")
    index = payload.get("gameIndex")
    label = f"対人戦 {'' if index is None else f'{int(index) + 1} 局目 '}({result})"
    src = {
        "kind": "human_play",
        "humanSide": you,
        **({"gameIndex": int(index)} if index is not None else {}),
        **({"seed": payload["seed"]} if payload.get("seed") is not None else {}),
        **({"pool": payload["pool"]} if payload.get("pool") else {}),
    }
    return match_from_game_record(
        payload, reg, source=src, match_id=match_id, label=label, loc=loc, side_names=names,
    )


# ----------------------------------------------------------------------------- time match transcripts


def _mixture(rows: Sequence[Sequence[Any]] | None) -> tuple[list[str], list[float]]:
    if not rows:
        return [], []
    return [str(r[0]) for r in rows], [float(r[1]) for r in rows]


def aivat_by_decision(block: dict[str, Any] | None) -> dict[int, dict[str, float]]:
    """A game's AIVAT terms per move decision (``--aivat-detail``'s ``stages`` and
    ``actions``): ``{decision: {"chance": C, "action": A}}``. Empty without the detail."""
    out: dict[int, dict[str, float]] = {}
    if not block:
        return out
    for row in block.get("stages") or []:
        d = int(row.get("d", -1))
        if d >= 0:
            out.setdefault(d, {"chance": 0.0, "action": 0.0})["chance"] += float(row.get("c") or 0.0)
    for row in block.get("actions") or []:
        d = int(row.get("d", -1))
        if d >= 0:
            out.setdefault(d, {"chance": 0.0, "action": 0.0})["action"] += float(row.get("c") or 0.0)
    return {d: {k: round(v, 6) for k, v in terms.items()} for d, terms in out.items()}


def match_from_transcript(
    line: dict[str, Any],
    reg: Regulation,
    *,
    loc: Localiser | None = None,
    match_id: str | None = None,
    run: str | None = None,
) -> dict[str, Any]:
    """One line of a time match's ``transcripts-worker*.jsonl`` as a v2 match.

    Each seat reads every move decision of its own (`timematch.TimedGame`): side 0's seat's
    value is ``searchValue`` and its mixture ``ownActions`` / ``ownPolicy``; side 1's are
    ``foeSearchValue`` and ``foeActions`` / ``foePolicy`` (both in side 0's units). The mixtures
    are the reads' supports (every move at 0.5% or more) when the transcript has the reads,
    else its heaviest rows. Each seat's whole read (including the opponent mixture it modelled)
    stays under ``seatReads``; the port's trace of the turn is ``portEvents`` and the
    ``timeline``. AIVAT: the line's ``aivat`` block on the match, its per-decision terms on each
    decision (with ``--aivat-detail``)."""
    from .selfplay import replay_shown

    tr = line["transcript"]
    loc_obj = loc or localiser(reg, "ja")
    seat_value: dict[tuple[int, int], float] = {}
    for row in line.get("moves") or []:
        if row.get("value0") is None or row.get("decision") is None or row.get("side") is None:
            continue
        seat_value[(int(row["decision"]), int(row["side"]))] = float(row["value0"])
    aivat_terms = aivat_by_decision(line.get("aivat"))
    t_decs = list(tr.get("decisions") or [])
    shown_all: list[list[list[str]]] | None = None
    try:
        shown_all = replay_shown({"information": "hidden-bench", "decisions": t_decs})
    except (KeyError, ValueError, TypeError):
        shown_all = None

    record_decs: list[dict[str, Any]] = []
    for i, d in enumerate(t_decs):
        reads = d.get("reads") or {}
        r0, r1 = reads.get("0"), reads.get("1")
        own_a, own_p = _mixture((r0 or {}).get("supp") or d.get("own"))
        foe_a, foe_p = _mixture((r1 or {}).get("supp") or d.get("foe"))
        v0 = seat_value.get((i, 0))
        v1 = seat_value.get((i, 1))
        rec: dict[str, Any] = {
            "turn": d["turn"],
            "kind": d["kind"],
            "position": d["position"],
            "ownActions": own_a,
            "ownPolicy": own_p,
            "foeActions": foe_a,
            "foePolicy": foe_p,
            "searchValue": v0 if v0 is not None else d.get("value"),
            "ownChosen": d.get("ownChosen"),
            "foeChosen": d.get("foeChosen"),
        }
        if v1 is not None:
            rec["foeSearchValue"] = v1
        shown = d.get("shown") or (shown_all[i] if shown_all is not None else None)
        if shown is not None:
            rec["shownIdentities"] = shown
        if reads:
            rec["seatReads"] = reads
        if d.get("events") is not None:
            rec["portEvents"] = d["events"]
        if i in aivat_terms:
            rec["aivat"] = aivat_terms[i]
        record_decs.append(rec)

    record: dict[str, Any] = {
        "ownSix": tr.get("ownSix") or [],
        "foeSix": tr.get("foeSix") or [],
        "ownPick": tr.get("ownPick") or [],
        "foePick": tr.get("foePick") or [],
        "ownTeam": tr.get("ownTeam") or [],
        "foeTeam": tr.get("foeTeam") or [],
        "finalPosition": tr.get("finalPosition"),
        "decisions": record_decs,
        "outcome": line.get("outcome"),
        "endReason": line.get("endReason"),
        "turns": line.get("turns"),
        "teams": line.get("teams"),
        "information": "hidden-bench",
    }
    conditions = list(line.get("conditions") or ["", ""])
    team_names = list(tr.get("teamNames") or line.get("teams") or ["側 0", "側 1"])
    side_names = [f"{team_names[s]}（{conditions[s]}）" if conditions[s] else str(team_names[s])
                  for s in (0, 1)]
    src: dict[str, Any] = {"kind": "time_match"}
    for key in ("pair", "game", "seed", "teams", "picks", "conditions", "testedSide", "adjudicated"):
        if line.get(key) is not None:
            src[key] = line[key]
    if run:
        src["run"] = run
    pair, game = line.get("pair"), line.get("game")
    outcome = line.get("outcome")
    result = "側 0 の勝ち" if outcome == 1.0 else "側 1 の勝ち" if outcome == 0.0 else "打ち切り"
    label = f"時間対局 ペア {pair} 第 {game} 局: {conditions[0]} 対 {conditions[1]}（{result}）"
    match = match_from_game_record(
        record, reg, source=src, match_id=match_id, label=label, loc=loc_obj, side_names=side_names,
    )
    # A transcript's trace says what happened; the position diff stays as the last node.
    for dec in match["decisions"]:
        events = dec.get("portEvents")
        if events and (events.get("lines") or events.get("acts")):
            pos = Position.from_json(dec["position"])
            traced = trace_timeline(pos, events.get("lines") or [], events.get("acts") or [])
            choices = [n for n in dec["timeline"] if n.get("kind") == "selfplay-choice"]
            outcome_nodes = [n for n in dec["timeline"] if n.get("kind") == "turn-outcome"]
            dec["timeline"] = choices + traced + outcome_nodes
    if line.get("aivat") is not None:
        match["aivat"] = line["aivat"]
    return match


def read_transcripts(path: Path) -> list[dict[str, Any]]:
    """The lines of one transcripts file, or of a run directory's ``transcripts-worker*.jsonl``
    in worker order."""
    files = sorted(path.glob("transcripts-worker*.jsonl")) if path.is_dir() else [path]
    return [json.loads(raw) for f in files for raw in f.read_bytes().splitlines() if raw.strip()]


# ----------------------------------------------------------------------------- the ranked screen


def match_from_ranked_board(
    reg: Regulation,
    *,
    mine_sheet: list[dict[str, Any]],
    foe_sheet: list[dict[str, Any]],
    own_six: Sequence[str],
    foe_six: Sequence[str],
    own_pick: Sequence[int],
    leads: Sequence[Sequence[str]],
    turns: Sequence[dict[str, Any]],
    cts_belief: dict[str, Any] | None = None,
    cts_belief_summary: dict[str, Any] | None = None,
    loc: Localiser | None = None,
    match_id: str | None = None,
    label: str | None = None,
    extra_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ranked screen's typed-in match as a v2 match (``format`` CTS).

    ``turns`` hold per decision ``turn``, ``position`` (`Position.to_json`), ``shown``
    (identities each side has seen), optional ``read`` (``ours``/``strategy``/``theirs``/
    ``model``/``value0``: the screen's read of that turn, side 0's), ``timeline`` and
    ``ctsBelief`` (that turn's belief). ``foe_sheet`` is the opponent's six as estimated;
    ``cts_belief`` / ``cts_belief_summary`` are the last turn's (``pokeuraou-cts-belief-v1``)."""
    from .match_store import build_names_table, make_match_id

    loc_obj = loc or localiser(reg, "ja")
    decisions: list[dict[str, Any]] = []
    for t in turns:
        pos = Position.from_json(t["position"])
        read = t.get("read")
        dec: dict[str, Any] = {
            "turn": int(t["turn"]),
            "kind": "move",
            "position": t["position"],
            "shownIdentities": t.get("shown") or [[], []],
            "ownActions": list(read["ours"]) if read else [],
            "ownPolicy": [round(float(p), 5) for p in read["strategy"]] if read else [],
            "foeActions": list(read["theirs"]) if read else [],
            "foePolicy": [round(float(p), 5) for p in read["model"]] if read else [],
            "searchValue": round(float(read["value0"]), 4) if read else None,
            "ownChosen": t.get("ownChosen"),
            "foeChosen": t.get("foeChosen"),
            "boardDisplay": board_display(pos),
            "timeline": list(t.get("timeline") or []),
            "analysis": None,
        }
        if read:
            dec["analysis"] = recorded_analysis(reg, pos, dec, loc_obj, stop="time")
            if dec["analysis"] is not None and read.get("summary") is not None:
                dec["analysis"]["rankedRead"] = read["summary"]
        if t.get("ctsBelief") is not None:
            dec["ctsBelief"] = t["ctsBelief"]
        decisions.append(dec)
    stamp = now_iso()
    src = {"kind": "ranked_entry", **(extra_source or {})}
    match: dict[str, Any] = {
        "schema": SCHEMA_V2,
        "source": src,
        "sourceKind": "ranked_entry",
        "id": match_id or make_match_id("ranked"),
        "label": label or f"ランクマ検討（{len(decisions)} ターン）",
        "recordedAt": stamp,
        "createdAt": stamp,
        "format": "cts",
        "regulation": reg.meta.format_id,
        "information": "hidden-bench",
        "analysisStatus": "done" if decisions and all(d["analysis"] for d in decisions) else "pending",
        "outcome": None,
        "endReason": None,
        "human": {"side": 0},
        "ownSix": list(own_six),
        "foeSix": list(foe_six),
        "ownPick": list(own_pick),
        "foePick": [],
        "leads": [list(x) for x in leads],
        "teamSheets": [
            {"id": "mine", "name": "自分", "sheet": mine_sheet},
            {"id": "opponent-cts", "name": "相手（推定）", "sheet": foe_sheet},
        ],
        "observed": {"ally": {}, "opponent": {}},
        "decisions": decisions,
    }
    if cts_belief is not None:
        match["ctsBelief"] = cts_belief
    if cts_belief_summary is not None:
        match["ctsBeliefSummary"] = cts_belief_summary
    match["selection"] = selection_of(match)
    match["result"] = result_of(match)
    match["names"] = build_names_table(reg, match, loc=loc_obj)
    add_belief_names(reg, match, loc_obj)
    return match


def add_belief_names(reg: Regulation, match: dict[str, Any], loc: Localiser | None = None) -> dict[str, Any]:
    """Add the CTS belief's species, items, abilities and moves to ``names`` in place (a read
    the sheets never named, such as a ruled-out item, is named too), and return the match."""
    summary = match.get("ctsBeliefSummary") or {}
    if not summary.get("species"):
        return match
    loc = loc or localiser(reg, "ja")
    names = match.setdefault("names", {})
    for kind in ("species", "moves", "abilities", "items"):
        names.setdefault(kind, {})
    for sid, entry in (summary.get("species") or {}).items():
        names["species"].setdefault(sid, loc.species(sid) or sid)
        for row in entry.get("items") or []:
            if row.get("id"):
                names["items"].setdefault(row["id"], loc.item(row["id"]) or row["id"])
        for iid in entry.get("ruledOutItems") or []:
            names["items"].setdefault(iid, loc.item(iid) or iid)
        for row in entry.get("abilities") or []:
            if row.get("id"):
                names["abilities"].setdefault(row["id"], loc.ability(row["id"]) or row["id"])
        for row in entry.get("moves") or []:
            if row.get("id"):
                names["moves"].setdefault(row["id"], loc.move(row["id"]) or row["id"])
        for row in entry.get("joint") or []:
            if row.get("item"):
                names["items"].setdefault(row["item"], loc.item(row["item"]) or row["item"])
            if row.get("ability"):
                names["abilities"].setdefault(row["ability"], loc.ability(row["ability"]) or row["ability"])
        for aid in entry.get("ruledOutAbilities") or []:
            names["abilities"].setdefault(aid, loc.ability(aid) or aid)
    # The candidates the viewer offers to pin (the raw belief's sets).
    for raw in (match.get("ctsBelief") or {}).values():
        cands = raw.get("candidates") if isinstance(raw, dict) else None
        for cand in cands or []:
            if cand.get("item"):
                names["items"].setdefault(cand["item"], loc.item(cand["item"]) or cand["item"])
            for mid in cand.get("moves") or []:
                names["moves"].setdefault(mid, loc.move(mid) or mid)
    return match


# ----------------------------------------------------------------------------- import


def convert_any(
    payload: dict[str, Any],
    reg: Regulation,
    *,
    loc: Localiser | None = None,
    taken: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Whatever kifu ``payload`` is, as a v2 match: a v2 match (normalised), a time match
    transcript line, or a native record line (a person's game when it has ``human``, else
    self-play). ``taken(id)`` says an id is already used: the match then gets a fresh one.
    Anything else raises ``ValueError``."""
    from .match_store import make_match_id

    if not isinstance(payload, dict):
        raise ValueError("棋譜は JSON のオブジェクトにしてください")
    if payload.get("schema") == SCHEMA_V2:
        match = json.loads(json.dumps(payload))
        if not isinstance(match.get("source"), dict):
            match["source"] = source_of(match)
        normalize_match_v2(match, reg=reg, loc=loc)
    elif isinstance(payload.get("transcript"), dict):
        match = match_from_transcript(payload, reg, loc=loc)
    elif isinstance(payload.get("decisions"), list) and all(
        isinstance(d, dict) and "position" in d for d in payload["decisions"]
    ) and payload["decisions"]:
        if payload.get("human"):
            match = match_from_human_play(payload, reg, loc=loc)
        else:
            match = match_from_game_record(payload, reg, loc=loc)
    else:
        raise ValueError("pokeuraou-match-v2・時間対局の記録・対局記録のどれでもありません")
    from .match_store import _SAFE_ID_RE

    mid = str(match.get("id") or "")
    if not mid or _SAFE_ID_RE.sub("", mid) != mid or (taken is not None and taken(mid)):
        match["id"] = make_match_id(str(match["source"].get("kind") or "import"))
    return match


def handle_match_api(
    store: Any,  # noqa: ANN401 - match_store.MatchStore
    reg: Regulation,
    loc: Localiser | None,
    method: str,
    path: str,
    body: bytes,
) -> tuple[int, dict[str, Any]] | None:
    """The match store's routes any server can offer: ``GET /api/matches`` (the list),
    ``GET /api/matches/<id>`` (the match, its ``evalCurve`` and ``source``),
    ``POST /api/matches/import`` (any kifu `convert_any` reads, or ``{"match": ...}``; saved)
    and ``DELETE /api/matches/<id>``. None for any other request."""
    path = path.split("?", 1)[0]
    if method == "GET" and path == "/api/matches":
        return 200, {"ok": True, "matches": store.list_summaries()}
    if method == "POST" and path == "/api/matches/import":
        payload = json.loads(body.decode("utf-8")) if body else {}
        if isinstance(payload, dict) and isinstance(payload.get("match"), dict):
            payload = payload["match"]
        match = convert_any(payload, reg, loc=loc, taken=lambda mid: store.get(mid) is not None)
        add_belief_names(reg, match, loc)
        # Validate every decision's numeric fields & curve before persisting so malformed files never remain.
        for dec in match.get("decisions") or []:
            if not isinstance(dec, dict):
                raise ValueError("各判断はオブジェクトにしてください")
            for key in ("searchValue", "foeSearchValue"):
                if dec.get(key) is not None:
                    dec[key] = float(dec[key])
        curve = eval_curve(match)
        store.save(match)
        return 200, {"ok": True, "matchId": match["id"], "match": match, "evalCurve": curve}
    if not path.startswith("/api/matches/"):
        return None
    parts = path[len("/api/matches/"):].strip("/").split("/")
    if len(parts) != 1 or not parts[0]:
        return None
    if method == "GET":
        match = store.get(parts[0])
        if match is None:
            return 404, {"ok": False, "error": "試合が見つかりません"}
        add_belief_names(reg, match, loc)
        return 200, {"ok": True, "match": match, "evalCurve": eval_curve(match), "source": source_of(match)}
    if method == "DELETE":
        if not store.delete(parts[0]):
            return 404, {"ok": False, "error": "試合が見つかりません"}
        return 200, {"ok": True}
    return None


__all__ = [
    "SCHEMA_V2",
    "SOURCE_LABELS_JA",
    "SWING",
    "add_belief_names",
    "aivat_by_decision",
    "board_display",
    "convert_any",
    "eval_curve",
    "handle_match_api",
    "match_format",
    "match_from_game_record",
    "match_from_human_play",
    "match_from_ranked_board",
    "match_from_transcript",
    "normalize_match_v2",
    "outcome_timeline",
    "read_transcripts",
    "recorded_analysis",
    "result_of",
    "save_match",
    "selection_of",
    "source_of",
    "summary_fields",
    "trace_timeline",
]
