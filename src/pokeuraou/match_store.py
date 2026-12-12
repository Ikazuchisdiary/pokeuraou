"""Unified match record (``pokeuraou-match-v2``) builder, timeline structurer, and disk store.

A ``pokeuraou-match-v2`` file is a strict superset of `pokeuraou`'s native ``GameRecord``:

* Every standard ``GameRecord`` field (``ownSix``, ``foeSix``, ``ownPick``, ``leads``,
  ``teamSheets``, ``ownTeam``, ``foeTeam``, ``outcome``, ``endReason``, ``decisions`` with
  canonical ``position``, ``shownIdentities``, ``ownChosen``, ``foeChosen``, ``ownActions``,
  ``ownPolicy``, ``searchValue``) is preserved so ``tools/analyze.py --record`` reads it
  directly with zero conversion.
* Human-review extensions sit cleanly beside those fields:
  - ``observed``: strictly what was revealed in-game (separated from CTS prior assumptions).
  - ``decisions[i].boardDisplay``: display-friendly HP (ally exact ``hp/maxhp``, opp ``hpPercent``)
    and field durations, free of raw OCR noise.
  - ``decisions[i].timeline``: hierarchical **action -> effects** tree (move -> damage/ability/
    recoil/item/stat-change/faint, mega -> aura, faint-replacement switch).
  - ``decisions[i].analysis``: localized Top-N recommendations, played-move comparison, and
    opponent hidden-bench belief distribution.
  - ``names``: Japanese display names for every species/move/ability/item referenced in the match.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .kifu_to_record import kifu_to_record
from .names import Localiser, localiser
from .position import Position
from .regulation import Regulation, to_id
from .teams import Roster
from .video_kifu import RegulationDict

SCHEMA_V2 = "pokeuraou-match-v2"

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def make_match_id(prefix: str = "match") -> str:
    """A fresh id: local time to the microsecond plus 6 random hex digits, then the prefix.

    Two ids made in the same second (two imports, or a live match and a video job) used to
    collide and the later save overwrote the earlier match.
    """
    now = datetime.now(UTC).astimezone()
    slug = _SAFE_ID_RE.sub("-", prefix).strip("-").lower()[:24] or "match"
    return f"{now.strftime('%Y%m%d-%H%M%S-%f')}-{secrets.token_hex(3)}-{slug}"


def _end_reason(kifu: dict[str, Any], outcome: float | None) -> str | None:
    """``wipeout`` only when the record shows all four of the loser's Pokemon fainting.

    Otherwise the result came from the end-of-battle message alone (a forfeit, the timer, or
    faint messages OCR missed), so the reason is ``unknown``.
    """
    if outcome is None:
        return None
    loser = "opponent" if outcome >= 0.5 else "ally"
    fainted = {
        ev.get("species")
        for turn in kifu.get("turns") or []
        for ev in turn.get("events") or []
        if ev.get("kind") == "faint" and ev.get("side") == loser and ev.get("species")
    }
    return "wipeout" if len(fainted) >= 4 else "unknown"


def _mega_target_id(reg: Regulation, base_sid: str) -> str:
    for sid, sp in reg.species.items():
        if sp.is_mega and sp.changes_from and to_id(sp.changes_from) == base_sid:
            return sid
    return base_sid


#: Field effects by the scope a structured (S2, ``seenVersion`` 2) record gives them, as
#: `cts_likelihood._build_turn_plan` replays them.
FIELD_SCOPES: dict[str, str] = {
    **dict.fromkeys(("sunnyday", "raindance", "sandstorm", "snow", "snowscape", "hail",
                     "desolateland", "primordialsea", "deltastream"), "weather"),
    **dict.fromkeys(("trickroom", "magicroom", "wonderroom", "gravity", "fairylock"), "pseudo"),
    **dict.fromkeys(("tailwind", "reflect", "lightscreen", "auroraveil", "safeguard", "mist",
                     "luckychant", "stealthrock", "spikes", "toxicspikes", "stickyweb"), "side"),
}
#: The ``seenVersion`` of a record whose timeline carries structured field effects and
#: switch-in slots (`build_turn_timeline`).
SEEN_VERSION = 2
_SLOT_KEYS = {"ally": ("ally_left", "ally_right"), "opponent": ("opp_left", "opp_right")}


def field_scope(effect: str) -> str | None:
    """``weather`` / ``terrain`` / ``pseudo`` / ``side`` for a field effect id, else None."""
    eff = to_id(effect)
    if eff in FIELD_SCOPES:
        return FIELD_SCOPES[eff]
    if eff.endswith("terrain"):
        return "terrain"
    return None


def _event_slot(raw: Any) -> int | None:  # noqa: ANN401
    if raw in (0, 1) and not isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, str):
        return {"left": 0, "right": 1, "0": 0, "1": 1}.get(raw.strip().lower())
    return None


def build_turn_timeline(
    raw_events: Sequence[dict[str, Any]],
    reg: Regulation,
    board_start: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Structure flat turn events into a clean hierarchical ``action -> effects`` timeline.

    Drops OCR noise (``other``) and deduplicates consecutive identical banner events. A
    ``field`` effect carries its ``scope`` (`field_scope`); a switch-in carries its active
    ``slot`` when the event names it or when ``board_start`` (the turn's start board) and the
    switch-outs and faints before it leave exactly one slot of that side open.
    """
    timeline: list[dict[str, Any]] = []
    current_node: dict[str, Any] | None = None
    fainted_sides: set[str] = set()
    last_ability: tuple[str | None, str | None, str | None] | None = None
    # Who is in each active slot as the turn goes (None: unknown or open).
    occupant: dict[str, list[str | None]] = {}
    for side_name, keys in _SLOT_KEYS.items():
        slots = (board_start or {}).get("slots") or {}
        occupant[side_name] = [(slots.get(k) or {}).get("species") or None for k in keys]
    opened: dict[str, set[int]] = {"ally": set(), "opponent": set()}

    def vacate(side_name: Any, species: Any) -> None:  # noqa: ANN401
        occ = occupant.get(str(side_name))
        if occ is None or not species:
            return
        for i, who in enumerate(occ):
            if who == species:
                occ[i] = None
                opened[str(side_name)].add(i)

    def attach(effect: dict[str, Any]) -> None:
        if current_node is not None and "effects" in current_node:
            current_node["effects"].append(effect)
        else:
            timeline.append(effect)

    for ev in raw_events:
        kind = ev.get("kind")
        side = ev.get("side")
        sp = ev.get("species")

        if kind in (None, "other", "match-end"):
            continue

        if kind == "mega" and sp:
            last_ability = None
            node: dict[str, Any] = {
                "kind": "mega",
                "side": side,
                "actor": sp,
                "to": _mega_target_id(reg, sp),
                "effects": [],
            }
            timeline.append(node)
            current_node = node
            continue

        if kind == "move" and sp and ev.get("move"):
            last_ability = None
            node = {
                "kind": "action",
                "side": side,
                "actor": sp,
                "move": ev["move"],
                "effects": [],
            }
            timeline.append(node)
            current_node = node
            continue

        if kind == "switch" and sp:
            last_ability = None
            direction = ev.get("direction", "in")
            if direction == "in":
                reason = "faint" if side in fainted_sides else "switch"
                node = {
                    "kind": "switch",
                    "side": side,
                    "actor": sp,
                    "direction": "in",
                    "reason": reason,
                }
                slot = _event_slot(ev.get("slot"))
                open_now = opened.get(str(side), set())
                if slot is None and len(open_now) == 1:
                    slot = next(iter(open_now))
                if slot is not None:
                    node["slot"] = slot
                    if str(side) in occupant:
                        occupant[str(side)][slot] = sp
                        open_now.discard(slot)
                timeline.append(node)
                current_node = None
            else:
                vacate(side, sp)
                attach({"kind": "switch-out", "side": side, "target": sp})
            continue

        if kind == "ability" and sp and ev.get("ability"):
            sig = (side, sp, ev["ability"])
            if sig == last_ability:
                continue
            last_ability = sig
            attach({"kind": "ability", "side": side, "target": sp, "ability": ev["ability"]})
            continue

        if kind == "hp-observed" and sp:
            # Skip redundant 100% switch-in snapshots right after a switch-in node
            if current_node is None and ev.get("hpPercent") == 100:
                continue
            eff: dict[str, Any] = {"kind": "hp", "side": side, "target": sp}
            if ev.get("hp") is not None:
                eff["hp"] = int(ev["hp"])
                if ev.get("maxhp") is not None:
                    eff["maxhp"] = int(ev["maxhp"])
            elif ev.get("hpPercent") is not None:
                eff["hpPercent"] = int(ev["hpPercent"])
            attach(eff)
            continue

        if kind == "endured" and sp:
            # Upgrade preceding hp effect on same target to exactHp=1 if present
            if current_node is not None and "effects" in current_node:
                for prev in reversed(current_node["effects"]):
                    if prev.get("kind") == "hp" and prev.get("target") == sp:
                        prev["hpPercent"] = 1
                        prev["exactHp"] = 1
                        break
            attach({"kind": "endured", "side": side, "target": sp})
            continue

        if kind == "hit-confirm" and sp:
            eff_tag = ev.get("effectiveness")
            if eff_tag in ("super", "resist"):
                attach({"kind": "effectiveness", "side": side, "target": sp, "value": eff_tag})
            continue

        if kind == "recoil" and sp:
            attach({"kind": "recoil", "side": side, "target": sp})
            continue

        if kind == "lifeorb-recoil":
            # Already paired with the immediately preceding item: lifeorb event
            continue

        if kind == "item" and sp and ev.get("item"):
            attach(
                {
                    "kind": "item",
                    "side": side,
                    "target": sp,
                    "item": ev["item"],
                    "consumed": bool(ev.get("consumed", False)),
                }
            )
            continue

        if kind == "type-change" and sp and ev.get("types"):
            # If the species can have Protean/Libero and no ability effect is attached yet, show it
            sp_obj = reg.species.get(sp)
            if sp_obj is not None:
                legal_abs = {to_id(a) for a in sp_obj.abilities}
                for ab_id in ("protean", "libero"):
                    if ab_id in legal_abs:
                        already = current_node is not None and any(
                            e.get("kind") == "ability" and e.get("ability") == ab_id
                            for e in current_node.get("effects", [])
                        )
                        if not already:
                            attach({"kind": "ability", "side": side, "target": sp, "ability": ab_id})
                        break
            attach({"kind": "type-change", "side": side, "target": sp, "types": list(ev["types"])})
            continue

        if kind == "stat-change" and sp and ev.get("changes"):
            attach({"kind": "stat-change", "side": side, "target": sp, "changes": dict(ev["changes"])})
            continue

        if kind == "status" and sp and ev.get("status"):
            attach({"kind": "status", "side": side, "target": sp, "status": ev["status"]})
            continue

        if kind == "protected" and sp:
            attach({"kind": "protected", "side": side, "target": sp})
            continue

        if kind == "protect-stance" and sp:
            attach({"kind": "protect-stance", "side": side, "target": sp})
            continue

        if kind == "field" and ev.get("effect"):
            field_eff: dict[str, Any] = {
                "kind": "field",
                "side": side,
                "effect": ev["effect"],
                "active": bool(ev.get("active", True)),
            }
            scope = field_scope(str(ev["effect"]))
            if scope is not None:
                field_eff["scope"] = scope
            attach(field_eff)
            continue

        if kind == "faint" and sp:
            if side:
                fainted_sides.add(side)
            vacate(side, sp)
            attach({"kind": "faint", "side": side, "target": sp})
            continue

    # Merge recoil + immediately following hp effect on the same target into one crisp entry
    for node in timeline:
        effs = node.get("effects")
        if not effs:
            continue
        merged: list[dict[str, Any]] = []
        i = 0
        while i < len(effs):
            cur = effs[i]
            if (
                cur.get("kind") == "recoil"
                and i + 1 < len(effs)
                and effs[i + 1].get("kind") == "hp"
                and effs[i + 1].get("target") == cur.get("target")
            ):
                nxt = effs[i + 1]
                comb = {**cur}
                for key in ("hp", "maxhp", "hpPercent"):
                    if key in nxt:
                        comb[key] = nxt[key]
                merged.append(comb)
                i += 2
            else:
                merged.append(cur)
                i += 1
        node["effects"] = merged

    return timeline


def _clean_board_display(board_start: dict[str, Any]) -> dict[str, Any]:
    """Strip raw OCR debug fields from ``boardStart`` for crisp UI rendering."""
    slots_out: dict[str, dict[str, Any]] = {}
    for key, val in (board_start.get("slots") or {}).items():
        if not val or not val.get("species"):
            continue
        item: dict[str, Any] = {"species": val["species"]}
        if val.get("hp") is not None:
            item["hp"] = int(val["hp"])
        if val.get("maxhp") is not None:
            item["maxhp"] = int(val["maxhp"])
        if val.get("hpPercent") is not None:
            item["hpPercent"] = int(val["hpPercent"])
        slots_out[key] = item
    field_out = [
        {k: v for k, v in fb.items() if k in ("effect", "remaining", "total")}
        for fb in (board_start.get("fieldBanner") or [])
    ]
    return {"slots": slots_out, "field": field_out}


def build_names_table(
    reg: Regulation,
    match: dict[str, Any],
    loc: Localiser | None = None,
) -> dict[str, dict[str, str]]:
    """Collect Japanese display names for every species/move/ability/item in ``match``."""
    loc_obj = loc or localiser(reg, "ja")
    rdict = RegulationDict(reg)
    species_ids: set[str] = set()
    move_ids: set[str] = set()
    ability_ids: set[str] = set()
    item_ids: set[str] = set()

    for key in ("ownSix", "foeSix"):
        species_ids.update(match.get(key) or [])
    for sheet_obj in match.get("teamSheets") or []:
        for mon in sheet_obj.get("sheet") or []:
            if mon.get("species"):
                species_ids.add(mon["species"])
            if mon.get("ability"):
                ability_ids.add(mon["ability"])
            if mon.get("item"):
                item_ids.add(mon["item"])
            move_ids.update(mon.get("moves") or [])
    for dec in match.get("decisions") or []:
        pos = dec.get("position") or {}
        for side in pos.get("sides") or []:
            for mon in side.get("pokemon") or []:
                for k in ("species", "baseSpecies"):
                    if mon.get(k):
                        species_ids.add(mon[k])
                if mon.get("ability"):
                    ability_ids.add(mon["ability"])
                if mon.get("item"):
                    item_ids.add(mon["item"])
                for mv in mon.get("moves") or []:
                    if isinstance(mv, dict) and mv.get("id"):
                        move_ids.add(mv["id"])
        for node in dec.get("timeline") or []:
            for k in ("actor", "to", "target"):
                if node.get(k):
                    species_ids.add(node[k])
            if node.get("move"):
                move_ids.add(node["move"])
            for eff in node.get("effects") or []:
                if eff.get("target"):
                    species_ids.add(eff["target"])
                if eff.get("ability"):
                    ability_ids.add(eff["ability"])
                if eff.get("item"):
                    item_ids.add(eff["item"])

    def sp_name(sid: str) -> str:
        if sid in rdict.species_ja:
            return rdict.species_ja[sid]
        sp = reg.species.get(sid)
        if sp is not None and sp.is_mega and sp.changes_from:
            base = to_id(sp.changes_from)
            base_ja = rdict.species_ja.get(base) or loc_obj.species(base)
            if base_ja:
                suffix = ""
                if sid.endswith("megax"):
                    suffix = "X"
                elif sid.endswith("megay"):
                    suffix = "Y"
                elif sid.endswith("megaz"):
                    suffix = "Z"
                return f"メガ{base_ja}{suffix}"
        return loc_obj.species(sid) or sid

    return {
        "species": {sid: sp_name(sid) for sid in sorted(species_ids) if sid},
        "moves": {mid: loc_obj.move(mid) or mid for mid in sorted(move_ids) if mid},
        "abilities": {aid: loc_obj.ability(aid) or aid for aid in sorted(ability_ids) if aid},
        "items": {iid: loc_obj.item(iid) or iid for iid in sorted(item_ids) if iid},
    }


def _own_pick_indices(ally_info: dict[str, Any], own_six: Sequence[str]) -> list[int]:
    """The kifu's ``ally.pick`` (indices of ``ally.six``) re-based onto ``ownSix``.

    ``ownSix`` follows the team sheet, whose order can differ from the screen's, so the
    indices go through the species. Picks whose species is not on the sheet are dropped.
    """
    six = list(ally_info.get("six") or [])
    out: list[int] = []
    for idx in ally_info.get("pick") or []:
        if not (isinstance(idx, int) and 0 <= idx < len(six)):
            continue
        sp = six[idx]
        if sp in own_six:
            j = list(own_six).index(sp)
            if j not in out:
                out.append(j)
    return out


def build_match_v2(
    kifu: dict[str, Any],
    reg: Regulation,
    *,
    own_roster: Roster | None = None,
    foe_roster: Roster | None = None,
    view: str = "live",
    pool_name: str | None = None,
    match_id: str | None = None,
    label: str | None = None,
    recorded_at: str | None = None,
    analysis_status: str = "pending",
    loc: Localiser | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Build a ``pokeuraou-match-v2`` unified record from a kifu dict."""
    base = kifu_to_record(
        kifu,
        reg,
        own_roster=own_roster,
        foe_roster=foe_roster,
        view=view,
        pool_name=pool_name,
        label=label,
    )
    ally_info = kifu.get("ally") or {}
    foe_info = kifu.get("opponent") or {}
    raw_turns = kifu.get("turns") or []

    # Attach clean display board + structured action->effects timeline to each decision
    for idx, dec in enumerate(base["decisions"]):
        if idx < len(raw_turns):
            rt = raw_turns[idx]
            dec["boardDisplay"] = _clean_board_display(rt.get("boardStart") or {})
            dec["timeline"] = build_turn_timeline(rt.get("events") or [], reg, rt.get("boardStart") or {})
        else:
            dec["boardDisplay"] = {"slots": {}, "field": []}
            dec["timeline"] = []
        dec["seenVersion"] = SEEN_VERSION
        dec["analysis"] = None

    own_six = [m["species"] for m in base["teamSheets"][0]["sheet"]]
    foe_six = [m["species"] for m in base["teamSheets"][1]["sheet"]]
    foe_is_ots = foe_roster is not None

    match: dict[str, Any] = {
        "schema": SCHEMA_V2,
        "id": match_id or make_match_id(str(kifu.get("sourceVideo") or "battle").rsplit(".", 1)[0]),
        "recordedAt": recorded_at or datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "format": "ots" if foe_is_ots else "cts",
        "analysisStatus": analysis_status,
        "ownSix": own_six,
        "foeSix": foe_six,
        "ownPick": _own_pick_indices(ally_info, own_six),
        "endReason": _end_reason(kifu, base.get("outcome")),
        "observed": {
            "ally": ally_info.get("observed") or {},
            "opponent": foe_info.get("observed") or {},
        },
        **base,
    }
    match["names"] = build_names_table(reg, match, loc=loc)
    if verify and match["decisions"]:
        from .kifu_verify import verify_match

        verify_match(match, reg, loc=loc, update_choices=True)
    return match


def _choice_label_ja(reg: Regulation, pos: Position, side: int, choice: str, loc: Localiser) -> str:
    """Format a Showdown choice string into a readable Japanese label."""
    from .actions import side_actions
    from .humanplay import parse_choice
    from .progress import action_label

    try:
        legal = side_actions(reg, pos, side)
        act = parse_choice(choice, legal)
        return str(action_label(reg, act, pos, side, loc=loc))
    except Exception:  # noqa: BLE001
        return choice


def _grade_played_move(prob: float | None, ev_loss: float | None) -> str | None:
    """Classify a played move by equilibrium EV loss (and equilibrium adoption)."""
    if ev_loss is not None:
        if ev_loss <= 0.005 or (prob is not None and prob >= 0.15):
            return "best"
        if ev_loss <= 0.025:
            return "good"
        if ev_loss <= 0.06:
            return "inaccuracy"
        if ev_loss <= 0.12:
            return "mistake"
        return "blunder"
    if prob is not None:
        if prob >= 0.20:
            return "best"
        if prob >= 0.05:
            return "good"
        if prob > 0.0:
            return "inaccuracy"
    return None


def extract_search_stats(result: Any) -> dict[str, Any]:
    """Extract depth, node/cell/expanded/step counts from an `analysis.Result`."""
    deep = getattr(result, "deepened", None)
    deep_dict = deep if isinstance(deep, dict) else {}
    depth = int(deep_dict.get("depth") or 1)
    guard = int(deep_dict.get("levels") or getattr(result, "guard", 0) or 0)
    guard_lines = int(getattr(result, "guard_lines", 0) or 0)
    cells = int(deep_dict.get("cells") or 0)
    expanded = int(deep_dict.get("expanded") or 0)
    raw_steps = int(deep_dict.get("steps") or getattr(result, "steps", 0) or 0)
    nodes = int(getattr(result, "nodes", 0) or 0)
    seconds = round(float(getattr(result, "seconds", 0.0) or 0.0), 2)
    return {
        "steps": raw_steps,
        "seconds": seconds,
        "nodes": nodes,
        "cells": cells,
        "expanded": expanded,
        "depth": depth,
        **({"guard": guard} if guard > 0 else {}),
        "guardLines": guard_lines,
    }


def format_analysis_summary(
    reg: Regulation,
    pos: Position,
    result: Any,  # analysis.Result
    *,
    played_choice: str | None = None,
    foe_played_choice: str | None = None,
    loc: Localiser | None = None,
    top_k: int = 5,
    bench_belief: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce the concise Japanese analysis summary stored on ``decisions[i].analysis``."""
    loc_obj = loc or localiser(reg, "ja")
    side = int(result.side)
    opp_side = 1 - side
    win_rate = float(result.value0)

    ours_ev_loss_raw = getattr(result, "ev_loss", None)
    foe_ev_loss_raw = getattr(result, "foe_ev_loss", None)

    ours_rows: list[tuple[str, float, float | None]] = []
    for i, (ch, prob) in enumerate(zip(result.ours, [float(p) for p in result.strategy], strict=False)):
        loss = (
            max(0.0, float(ours_ev_loss_raw[i]))
            if ours_ev_loss_raw is not None and i < len(ours_ev_loss_raw)
            else None
        )
        ours_rows.append((ch, prob, loss))
    # Sort by equilibrium prob desc, then lowest EV loss asc so off-support moves rank cleanly!
    ours_rows.sort(key=lambda item: (-item[1], item[2] if item[2] is not None else 1.0))

    played_norm = played_choice.strip() if played_choice else None
    played_rank: int | None = None
    played_prob: float | None = None
    played_ev_loss: float | None = None
    played_ev: float | None = None
    for idx, (ch, prob, loss) in enumerate(ours_rows, start=1):
        if played_norm and ch == played_norm:
            played_rank = idx
            played_prob = round(prob, 4)
            if loss is not None:
                played_ev_loss = round(loss, 4)
                played_ev = round(max(0.0, min(1.0, win_rate - loss)), 4)
            break

    top_choices = [
        {
            "choice": ch,
            "label": _choice_label_ja(reg, pos, side, ch, loc_obj),
            "prob": round(prob, 4),
            "isPlayed": bool(played_norm and ch == played_norm),
            **(
                {"evLoss": round(loss, 4), "ev": round(max(0.0, min(1.0, win_rate - loss)), 4)}
                if loss is not None
                else {}
            ),
        }
        for ch, prob, loss in ours_rows[:top_k]
    ]

    theirs_rows: list[tuple[str, float, float | None]] = []
    for i, (ch, prob) in enumerate(zip(result.theirs, [float(p) for p in result.model], strict=False)):
        loss = (
            max(0.0, float(foe_ev_loss_raw[i]))
            if foe_ev_loss_raw is not None and i < len(foe_ev_loss_raw)
            else None
        )
        theirs_rows.append((ch, prob, loss))
    theirs_rows.sort(key=lambda item: (-item[1], item[2] if item[2] is not None else 1.0))

    foe_played_norm = foe_played_choice.strip() if foe_played_choice else None
    foe_played_rank: int | None = None
    foe_played_prob: float | None = None
    foe_played_ev_loss: float | None = None
    for idx, (ch, prob, loss) in enumerate(theirs_rows, start=1):
        if foe_played_norm and ch == foe_played_norm:
            foe_played_rank = idx
            foe_played_prob = round(prob, 4)
            if loss is not None:
                foe_played_ev_loss = round(loss, 4)
            break

    foe_top = [
        {
            "choice": ch,
            "label": _choice_label_ja(reg, pos, opp_side, ch, loc_obj),
            "prob": round(prob, 4),
            "isPlayed": bool(foe_played_norm and ch == foe_played_norm),
            **({"evLoss": round(loss, 4)} if loss is not None else {}),
        }
        for ch, prob, loss in theirs_rows[:4]
    ]

    matchup_matrix: dict[str, Any] | None = None
    payoff_mat = getattr(result, "payoff", None)
    if payoff_mat is not None:
        try:
            ours_idx = {ch: i for i, ch in enumerate(result.ours)}
            theirs_idx = {ch: j for j, ch in enumerate(result.theirs)}
            row_choices = [ch for ch, prob, _ in ours_rows if prob >= 0.005][:top_k]
            if not row_choices:
                row_choices = [ch for ch, _, _ in ours_rows[: min(3, top_k)]]
            if played_norm and played_norm in ours_idx and played_norm not in row_choices:
                row_choices.append(played_norm)
            col_choices = [ch for ch, prob, _ in theirs_rows if prob >= 0.005][:4]
            if not col_choices:
                col_choices = [ch for ch, _, _ in theirs_rows[:3]]
            if foe_played_norm and foe_played_norm in theirs_idx and foe_played_norm not in col_choices:
                col_choices.append(foe_played_norm)
            if row_choices and col_choices:
                values = [
                    [
                        round(float(payoff_mat[ours_idx[r], theirs_idx[c]]), 4)
                        if r in ours_idx and c in theirs_idx
                        else None
                        for c in col_choices
                    ]
                    for r in row_choices
                ]
                matchup_matrix = {"rows": row_choices, "cols": col_choices, "values": values}
        except (IndexError, KeyError, TypeError, ValueError):
            matchup_matrix = None

    stats = extract_search_stats(result)
    clean_meta = {k: v for k, v in (meta or {}).items() if v is not None}
    summary: dict[str, Any] = {
        "winRate": round(win_rate, 4),
        "side": side,
        **stats,
        **clean_meta,
        "stop": str(result.stop),
        "totalChoices": len(ours_rows),
        "topChoices": top_choices,
        "foeTopChoices": foe_top,
        **({"matchupMatrix": matchup_matrix} if matchup_matrix is not None else {}),
        "playedChoice": played_norm,
        "playedLabel": _choice_label_ja(reg, pos, side, played_norm, loc_obj) if played_norm else None,
        "playedProb": played_prob,
        "playedRank": played_rank,
        "playedEv": played_ev,
        "playedEvLoss": played_ev_loss,
        "playedGrade": _grade_played_move(played_prob, played_ev_loss),
        "foePlayedChoice": foe_played_norm,
        "foePlayedLabel": (
            _choice_label_ja(reg, pos, opp_side, foe_played_norm, loc_obj) if foe_played_norm else None
        ),
        "foePlayedProb": foe_played_prob,
        "foePlayedRank": foe_played_rank,
        "foePlayedEvLoss": foe_played_ev_loss,
    }
    if bench_belief:
        summary["foeBenchBelief"] = bench_belief
    return summary


# ----------------------------------------------------------------------------- Persistent MatchStore


class MatchStore:
    """Thread-safe local JSON store for ``pokeuraou-match-v2`` files under ``data/matches/``."""

    #: The coach sidecars held in memory (`get_coach_bundle`), most recent last.
    COACH_CACHE = 16

    def __init__(self, root: Path) -> None:
        self.root = root
        self.lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)
        self._coach_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _path(self, match_id: str) -> Path:
        safe = _SAFE_ID_RE.sub("", match_id)
        if not safe or safe != match_id:
            raise ValueError(f"invalid match id: {match_id!r}")
        return self.root / f"{safe}.json"

    def _write_unlocked(self, target: Path, match: dict[str, Any]) -> None:
        tmp = target.with_suffix(".json.tmp")
        data = (json.dumps(match, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        self.root.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        tmp.replace(target)

    def save(self, match: dict[str, Any]) -> Path:
        match_id = str(match["id"])
        target = self._path(match_id)
        with self.lock:
            self._write_unlocked(target, match)
        return target

    def update(
        self,
        match_id: str,
        fn: Callable[[dict[str, Any]], dict[str, Any] | None],
        *,
        create: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read, change and save one match under the store's lock, and return it.

        ``fn`` gets the stored match; it may change it in place (and return ``None``) or
        return the dict to save. A missing match raises ``KeyError``, unless ``create`` is
        given, in which case ``create`` is saved as-is and returned (``fn`` is not called).
        Readers and writers that go through the store cannot interleave with the change.
        """
        target = self._path(match_id)
        with self.lock:
            if target.is_file():
                current = json.loads(target.read_bytes().decode("utf-8"))
                out = fn(current)
                if out is None:
                    out = current
            elif create is not None:
                out = create
            else:
                raise KeyError(match_id)
            if str(out.get("id")) != match_id:
                raise ValueError(f"update of {match_id!r} produced id {out.get('id')!r}")
            self._write_unlocked(target, out)
            return out

    def get(self, match_id: str) -> dict[str, Any] | None:
        try:
            target = self._path(match_id)
        except ValueError:
            return None
        with self.lock:
            if not target.is_file():
                return None
            return json.loads(target.read_bytes().decode("utf-8"))

    def delete(self, match_id: str) -> bool:
        try:
            target = self._path(match_id)
        except ValueError:
            return False
        with self.lock:
            self._coach_cache.pop(match_id, None)
            coach = self._coach_path(match_id)
            if coach.is_file():
                coach.unlink()
            if not target.is_file():
                return False
            target.unlink()
            return True

    # -- the strategic coach's sidecar (`<id>.coach.json`): one root game per decision
    def _coach_path(self, match_id: str) -> Path:
        return self._path(match_id).with_suffix(".coach.json")

    def _read_coach_unlocked(self, match_id: str) -> dict[str, Any]:
        cached = self._coach_cache.get(match_id)
        if cached is not None:
            self._coach_cache.move_to_end(match_id)
            return cached
        path = self._coach_path(match_id)
        data: dict[str, Any] = {"schema": "pokeuraou-coach-v1", "matchId": match_id, "decisions": {}}
        if path.is_file():
            try:
                loaded = json.loads(path.read_bytes().decode("utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("decisions"), dict):
                    data = loaded
            except (OSError, ValueError):
                pass
        self._remember_coach(match_id, data)
        return data

    def _remember_coach(self, match_id: str, data: dict[str, Any]) -> None:
        self._coach_cache[match_id] = data
        self._coach_cache.move_to_end(match_id)
        while len(self._coach_cache) > self.COACH_CACHE:
            self._coach_cache.popitem(last=False)

    def _write_coach_unlocked(self, match_id: str, decision_idx: int, bundle: dict[str, Any]) -> None:
        data = dict(self._read_coach_unlocked(match_id))
        data["decisions"] = {**data.get("decisions", {}), str(int(decision_idx)): bundle}
        path = self._coach_path(match_id)
        tmp = path.with_suffix(".json.tmp")
        self.root.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes((json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8"))
        tmp.replace(path)
        self._remember_coach(match_id, data)

    def save_coach_bundle(self, match_id: str, decision_idx: int, bundle: dict[str, Any]) -> None:
        """Keep one decision's coach bundle (`studio_coach.make_bundle`) beside the match."""
        self._path(match_id)
        with self.lock:
            self._write_coach_unlocked(match_id, decision_idx, bundle)

    def get_coach_bundle(self, match_id: str, decision_idx: int) -> dict[str, Any] | None:
        """One decision's coach bundle, or None (no read saved one, or no such match)."""
        try:
            self._path(match_id)
        except ValueError:
            return None
        with self.lock:
            got = self._read_coach_unlocked(match_id).get("decisions", {}).get(str(int(decision_idx)))
        return got if isinstance(got, dict) else None

    def list_summaries(self) -> list[dict[str, Any]]:
        from .kifu_v2 import summary_fields

        # Read under the lock: on Windows a reader holding a file open makes a concurrent
        # save's `os.replace` fail with PermissionError.
        loaded: list[tuple[Path, dict[str, Any]]] = []
        with self.lock:
            for f in sorted(self.root.glob("*.json")):
                if f.name.endswith(".coach.json"):
                    continue
                try:
                    loaded.append((f, json.loads(f.read_bytes().decode("utf-8"))))
                except (OSError, ValueError):
                    continue
        out: list[dict[str, Any]] = []
        for f, m in loaded:
            try:
                if not isinstance(m, dict):
                    continue
                decs = m.get("decisions") or []
                win_rates = [
                    (round(float(d["searchValue"]), 4) if d.get("searchValue") is not None else None)
                    for d in decs
                ]
                analyzed = sum(1 for d in decs if d.get("analysis") is not None)
                out.append(
                    {
                        "id": m.get("id", f.stem),
                        "label": m.get("label", f.stem),
                        "recordedAt": m.get("recordedAt", ""),
                        "format": m.get("format", "cts"),
                        "outcome": m.get("outcome"),
                        "turns": len(decs),
                        "analyzedTurns": analyzed,
                        "analysisStatus": m.get("analysisStatus", "pending"),
                        "ownSix": m.get("ownSix") or [],
                        "foeSix": m.get("foeSix") or [],
                        "ownPick": m.get("ownPick") or [],
                        "leads": m.get("leads") or [[], []],
                        "winRates": win_rates,
                        "verification": m.get("verification"),
                        "names": m.get("names") or {},
                        **summary_fields(m),
                    }
                )
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
        out.sort(key=lambda item: str(item.get("recordedAt", "")), reverse=True)
        return out

    def update_turn_analysis(
        self,
        match_id: str,
        decision_idx: int,
        *,
        result: Any,  # analysis.Result
        summary: dict[str, Any],
        cts_belief: dict[str, Any] | None = None,
        coach_bundle: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Save one decision's read on the match, and its coach bundle (when given) in the
        match's sidecar, under one lock."""
        with self.lock:
            target = self._path(match_id)
            if not target.is_file():
                return None
            match = json.loads(target.read_bytes().decode("utf-8"))
            decs = match.get("decisions") or []
            if not (0 <= decision_idx < len(decs)):
                return None
            dec = decs[decision_idx]
            dec["searchValue"] = round(float(summary.get("winRate", result.value0)), 4)
            dec["ownActions"] = list(result.ours)
            dec["ownPolicy"] = [round(float(p), 5) for p in result.strategy]
            dec["foeActions"] = list(result.theirs)
            dec["foePolicy"] = [round(float(p), 5) for p in result.model]
            dec["analysis"] = summary
            if cts_belief is not None:
                dec["ctsBelief"] = cts_belief
                match["ctsBelief"] = cts_belief
            all_done = all(d.get("analysis") is not None for d in decs)
            match["analysisStatus"] = "done" if all_done else "running"
            tmp = target.with_suffix(".json.tmp")
            tmp.write_bytes((json.dumps(match, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            tmp.replace(target)
            if coach_bundle is not None:
                self._write_coach_unlocked(match_id, decision_idx, coach_bundle)
            return match

    def set_status(self, match_id: str, status: str) -> None:
        with self.lock:
            target = self._path(match_id)
            if not target.is_file():
                return
            match = json.loads(target.read_bytes().decode("utf-8"))
            match["analysisStatus"] = status
            tmp = target.with_suffix(".json.tmp")
            tmp.write_bytes((json.dumps(match, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            tmp.replace(target)


__all__ = [
    "SCHEMA_V2",
    "MatchStore",
    "build_match_v2",
    "build_names_table",
    "build_turn_timeline",
    "field_scope",
    "format_analysis_summary",
    "make_match_id",
]
