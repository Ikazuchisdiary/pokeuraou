"""The speed and damage evidence as it was read until 2026-12-11 (commit a0a41d08), frozen.

`cts_likelihood.extract_match_evidence` reads it with ``mode="legacy"`` (the ``ev_legacy`` knob
of `cts_belief.belief_config`, and ``v2_old``): the arm a match pits the guards (S1) and the
mid-turn snapshots (S3) against. Nothing here changes; the one difference from the code of that
commit is that it reads only the effects that code saw: a field effect of a side condition, a
field-wide condition or an ending (`cts_likelihood.legacy_field_change` false), and an item
loss recorded a second time (``again``) or on entry (``entry``), are newer records' and are
passed over.
"""

from __future__ import annotations

from typing import Any

from .cts_likelihood import (
    CtsObservation,
    DamageObservation,
    SpeedObservation,
    _actives,
    _base,
    _board_opp_percents,
    _has_volatile,
    _label_speed,
    _mon,
    _move_skip,
    _spread_hit,
    legacy_field_change,
)
from .hpdisplay import displayed_percent, uses_floor_display
from .regulation import Regulation, to_id

#: Moves that rearrange the turn's order: an order seen after one of them is not Speed's.
ORDER_MOVES = frozenset({"afteryou", "quash", "instruct", "allyswitch", "pursuit"})
#: Abilities whose activation copies or inserts a move out of order.
ORDER_ABILITIES = frozenset({"dancer"})
#: Moves that call another move: the order and the hit are the called move's.
CALLING_MOVES = frozenset(
    {"sleeptalk", "copycat", "mefirst", "metronome", "assist", "naturepower", "mirrormove"}
)
#: Moves whose damage is not the calculator's roll of the attacker against the defender.
FIXED_DAMAGE_MOVES = frozenset({"ruination", "naturesmadness", "endeavor", "counter",
                                "mirrorcoat", "metalburst", "comeuppance", "bide"})
#: Moves that alter field/speed conditions (even if OCR misses the field banner).
FIELD_MOVES = frozenset({
    "tailwind", "trickroom", "sunnyday", "raindance", "sandstorm", "snowscape", "hail",
    "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain", "gravity",
    "magicroom", "wonderroom",
})
#: Moves that remove the target's item only (opponent using them does not move its own item).
TARGET_ONLY_ITEM_MOVES = frozenset({"knockoff", "corrosivegas"})
#: Moves that may move the user's own item as well as the target's.
ACTOR_ITEM_MOVES = frozenset({"trick", "switcheroo", "thief", "covet", "bestow", "fling"})
ITEM_MOVING_MOVES = TARGET_ONLY_ITEM_MOVES | ACTOR_ITEM_MOVES
ITEM_MOVING_ABILITIES = frozenset({"pickpocket", "magician"})


def extract_match_evidence_legacy(
    match: dict[str, Any],
    reg: Regulation,
    up_to_decision_idx: int,
) -> tuple[dict[str, list[CtsObservation]], list[dict[str, Any]]]:
    """Speed and damage observations of each opponent species, from the turns before
    ``up_to_decision_idx`` (strictly causal, like `cts_belief.extract_turn_observations`).

    Returns per base species its observations, and a list of ``{turn, kind, species, reason}``
    for what was seen but skipped as ambiguous."""
    out: dict[str, list[CtsObservation]] = {}
    skipped: list[dict[str, Any]] = []
    floor_rule = uses_floor_display(reg)
    #: Per opponent species: ("orig",) its team-sheet item, ("known", item) what it holds now,
    #: ("uncertain",) possibly moved by an item-moving move or ability.
    item_state: dict[str, tuple[Any, ...]] = {}
    #: Last observed displayed HP per cent per opponent species across earlier turns.
    last_opp_pct: dict[str, int] = {}

    def skip(turn: int, kind: str, sid: str, reason: str) -> None:
        skipped.append({"turn": turn + 1, "kind": kind, "species": sid, "reason": reason})

    def override_for(sid: str, states: dict[str, tuple[Any, ...]] | None = None
                     ) -> tuple[bool, str | None] | None:
        state = (item_state if states is None else states).get(sid, ("orig",))
        if state[0] == "uncertain":
            return None
        if state[0] == "known":
            return (True, state[1])
        return (False, None)

    decisions = match.get("decisions") or []
    for t, d in enumerate(decisions[: max(0, up_to_decision_idx)]):
        timeline = _then_order(d.get("timeline") or [])
        pos = d.get("position")
        actives = _actives(reg, pos) if pos else {}
        # An order is decided before the turn's own item events (which dirty Speed anyway).
        items_at_start = dict(item_state)
        # Speed and damage are read only while the turn is still the position's.
        speed_dirty: dict[str, int] = {}  # "<side>:<sid>" -> first timeline index it changed
        dmg_dirty: dict[str, int] = {}
        field_dirty = len(timeline) + 1
        switch_at = len(timeline) + 1
        order_broken = len(timeline) + 1
        megas: set[str] = set()
        helped: dict[str, int] = {}  # side name -> index of a Helping Hand
        fainted_in_turn: set[tuple[str, str]] = set()
        acted_this_turn: set[tuple[str, str]] = set()
        actions: list[tuple[int, str, str, str]] = []
        hp_now: dict[tuple[str, str], int] = {}
        board_pct = _board_opp_percents(reg, d)
        if pos:
            for (side_name, sid), (s, _slot, party) in actives.items():
                mon = _mon(pos, s, party)
                hp, maxhp = int(mon.get("hp") or 0), int(mon.get("maxhp") or 0)
                if side_name == "ally":
                    hp_now[(side_name, sid)] = hp
                elif sid in board_pct:
                    hp_now[(side_name, sid)] = board_pct[sid]
                elif sid in last_opp_pct:
                    hp_now[(side_name, sid)] = last_opp_pct[sid]
                elif maxhp > 0:
                    hp_now[(side_name, sid)] = displayed_percent(hp, maxhp, floor_rule=floor_rule)

        def mark(table: dict[str, int], side_name: Any, sid: str, at: int) -> None:  # noqa: ANN401
            table.setdefault(f"{side_name}:{sid}", at)

        for i, node in enumerate(timeline):
            kind = node.get("kind")
            side_name = node.get("side")
            actor = _base(reg, node.get("actor")) if node.get("actor") else ""
            if kind == "mega" and actor:
                megas.add(f"{side_name}:{actor}")
                continue
            if kind == "switch":
                # A switch-in puts abilities on the field the position does not have (a Ruin,
                # Friend Guard, weather/terrain surge): hits and later speed pairs are not the
                # start-of-turn position's.
                switch_at = min(switch_at, i)
                continue
            if kind != "action" and "effects" not in node:
                effects = [node]
                move = ""
            else:
                effects = node.get("effects") or []
                move = to_id(str(node.get("move") or ""))
            effects = [e for e in effects if _seen_then(e)]
            if kind == "action" and actor and move:
                if move in ORDER_MOVES:
                    order_broken = min(order_broken, i)
                if move == "helpinghand":
                    helped.setdefault(str(side_name), i)
                if node.get("from"):
                    order_broken = min(order_broken, i)
                actor_pair = (str(side_name), actor)
                # Keep only the first action per Pokemon for speed pairs (Dancer/Instruct copies).
                if actor_pair not in acted_this_turn:
                    acted_this_turn.add(actor_pair)
                    actions.append((i, str(side_name), actor, move))
                # ---- damage observations on this action's hits
                if pos and actor_pair in actives:
                    _hits(reg, t, i, node, pos, actives, actor_pair, move, effects, hp_now,
                          speed_dirty, dmg_dirty, min(field_dirty, switch_at), megas, helped,
                          fainted_in_turn, override_for, floor_rule, out, skip)
                if move in FIELD_MOVES:
                    field_dirty = min(field_dirty, i)
            for eff in effects:
                ek = eff.get("kind")
                tgt = _base(reg, eff.get("target")) if eff.get("target") else ""
                tside = eff.get("side")
                if ek == "field":
                    field_dirty = min(field_dirty, i)
                elif ek == "ability" and to_id(str(eff.get("ability") or "")) in ORDER_ABILITIES:
                    order_broken = min(order_broken, i)
                if not tgt:
                    continue
                if ek == "stat-change":
                    mark(dmg_dirty, tside, tgt, i)
                    if any(to_id(str(k)) == "spe" for k in (eff.get("changes") or {})):
                        mark(speed_dirty, tside, tgt, i)
                elif ek in ("status", "item", "type-change", "ability"):
                    mark(dmg_dirty, tside, tgt, i)
                    mark(speed_dirty, tside, tgt, i)
                elif ek in ("hp", "recoil"):
                    key = (str(tside), tgt)
                    if "hp" in eff and tside == "ally":
                        hp_now[key] = int(eff["hp"])
                    elif "hpPercent" in eff:
                        pct = int(eff["hpPercent"])
                        hp_now[key] = pct
                        if tside == "opponent":
                            last_opp_pct[tgt] = pct
                elif ek == "faint":
                    mark(dmg_dirty, tside, tgt, i)
                    fainted_in_turn.add((str(tside), tgt))
                    if tside == "opponent":
                        last_opp_pct[tgt] = 0
                elif ek == "switch-out":
                    mark(dmg_dirty, tside, tgt, i)
            # ---- item state for later turns (after this node's hits were read)
            if kind == "action" and move in ITEM_MOVING_MOVES:
                if side_name == "opponent":
                    if move in ACTOR_ITEM_MOVES and actor:
                        item_state[actor] = ("uncertain",)
                    # Opponent's own Knock Off / Corrosive Gas does not move the user's item.
                elif node.get("targetSide") == "opponent" and node.get("target"):
                    item_state[_base(reg, node["target"])] = ("uncertain",)
                else:
                    for (sname, sid), _v in actives.items():
                        if sname == "opponent":
                            item_state[sid] = ("uncertain",)
            for eff in effects:
                ek = eff.get("kind")
                if ek == "ability" and to_id(str(eff.get("ability") or "")) in ITEM_MOVING_ABILITIES:
                    for (sname, sid), _v in actives.items():
                        if sname == "opponent":
                            item_state[sid] = ("uncertain",)
                if ek == "item" and eff.get("side") == "opponent" and eff.get("target"):
                    sid = _base(reg, eff["target"])
                    item = to_id(str(eff.get("item") or ""))
                    if item_state.get(sid, ("orig",))[0] != "uncertain" and item in reg.items:
                        item_state[sid] = ("known", None if eff.get("consumed") else item)

        # ---- speed observations: every (ally, opponent) pair of moves this turn
        if not pos:
            continue
        for a in range(len(actions)):
            ia, side_a, sid_a, mv_a = actions[a]
            for b in range(a + 1, len(actions)):
                _ib, side_b, sid_b, mv_b = actions[b]
                if {side_a, side_b} != {"ally", "opponent"}:
                    continue
                opp_sid = sid_a if side_a == "opponent" else sid_b
                why = None
                if (side_a, sid_a) not in actives or (side_b, sid_b) not in actives:
                    why = "an actor was not active at the turn's start"
                elif order_broken < ia:
                    why = "the order was rearranged earlier in the turn"
                elif switch_at < ia:
                    why = "a switch-in occurred earlier in the turn"
                elif field_dirty < ia:
                    why = "the field changed earlier in the turn"
                elif any(speed_dirty.get(f"{s}:{x}", 1 << 30) < ia
                         for s, x in ((side_a, sid_a), (side_b, sid_b))):
                    why = "Speed may have changed earlier in the turn"
                elif f"{side_a}:{sid_a}" in megas or f"{side_b}:{sid_b}" in megas:
                    why = "Mega Evolution this turn"
                elif mv_a in CALLING_MOVES or mv_b in CALLING_MOVES:
                    why = "a called move"
                elif mv_a not in reg.moves or mv_b not in reg.moves:
                    why = "unknown move"
                override = override_for(opp_sid, items_at_start)
                if why is None and override is None:
                    why = "item may have been moved"
                if why is not None:
                    skip(t, "speed", opp_sid, why)
                    continue
                assert override is not None
                sa, sla, _pa = actives[(side_a, sid_a)]
                sb, slb, _pb = actives[(side_b, sid_b)]
                unknown = actives[("opponent", opp_sid)]
                obs = SpeedObservation(
                    turn=t, species=opp_sid, unknown=(unknown[0], unknown[2]),
                    first=(sa, sla), second=(sb, slb), first_move=mv_a, second_move=mv_b,
                    position=pos, item_override=override,
                    label=_label_speed(sid_a, sid_b, t),
                )
                out.setdefault(opp_sid, []).append(obs)
    return out, skipped


def _hits(  # noqa: PLR0913
    reg: Regulation, t: int, i: int, node: dict[str, Any], pos: dict[str, Any],
    actives: dict[tuple[str, str], tuple[int, int, int]], attacker_key: tuple[str, str],
    move: str, effects: list[dict[str, Any]], hp_now: dict[tuple[str, str], int],
    speed_dirty: dict[str, int], dmg_dirty: dict[str, int], field_dirty: int, megas: set[str],
    helped: dict[str, int], fainted_in_turn: set[tuple[str, str]],
    override_for: Any, floor_rule: bool,  # noqa: ANN401
    out: dict[str, list[CtsObservation]], skip: Any,  # noqa: ANN401
) -> None:
    """The damage observations of one action node (one per opposing target it hit)."""
    del speed_dirty
    side_name, actor = attacker_key
    foe = "opponent" if side_name == "ally" else "ally"
    targets = list(dict.fromkeys(
        _base(reg, e.get("target")) for e in effects
        if e.get("kind") == "hp" and e.get("side") == foe and e.get("target")
    ))
    if not targets:
        return
    unknown_sid = actor if side_name == "opponent" else None
    why_move = _move_skip(reg, move)
    mv_obj = reg.moves.get(move)
    is_single_target = mv_obj is not None and mv_obj.target not in (
        "allAdjacentFoes", "allAdjacent", "all", "foeSide",
    )
    if why_move is None and is_single_target and len(targets) > 1:
        for tgt in targets:
            skip(t, "damage", unknown_sid or tgt, "multiple foe HP effects on a single-target move")
        return
    for tgt in targets:
        opp_sid = unknown_sid or tgt
        key = (foe, tgt)
        own = [e for e in effects if e.get("target") and _base(reg, e.get("target")) == tgt
               and e.get("side") == foe]
        why = why_move
        hp_eff = next(e for e in own if e.get("kind") == "hp")
        if why is None and key not in actives:
            why = "the target was not active at the turn's start"
        if why is None and field_dirty < i:
            why = "the field changed earlier in the turn"
        if why is None and any(dmg_dirty.get(f"{s}:{x}", 1 << 30) < i
                               for s, x in ((side_name, actor), (foe, tgt))):
            why = "a stat, status or item changed earlier in the turn"
        if why is None and (f"{side_name}:{actor}" in megas or f"{foe}:{tgt}" in megas):
            why = "Mega Evolution this turn"
        if why is None and any(e.get("kind") in ("endured", "item", "ability", "protected")
                               for e in own):
            why = "an item, ability, Endure or Protect changed the hit"
        if why is None and own.index(hp_eff) != next(
                k for k, e in enumerate(own) if e.get("kind") not in ("effectiveness",)):
            why = "something else happened to the target before the hit"
        s_t, slot_t, party_t = actives.get(key, (0, 0, 0))
        if why is None and _has_volatile(_mon(pos, s_t, party_t), "substitute"):
            why = "Substitute"
        if why is None and node.get("from"):
            why = "a called move"
        override = override_for(opp_sid)
        if why is None and override is None:
            why = "item may have been moved"
        if why is not None:
            skip(t, "damage", opp_sid, why)
            continue
        s_a, slot_a, party_a = actives[attacker_key]
        unknown = actives[("opponent", opp_sid)]
        before = hp_now.get(key)
        volatiles = ("helpinghand",) if helped.get(side_name, 1 << 30) < i else ()
        common = dict(
            turn=t, species=opp_sid, unknown=(unknown[0], unknown[2]),
            attacker=(s_a, slot_a), defender=(s_t, slot_t), move=move, position=pos,
            spread=_spread_hit(reg, pos, s_a, move, fainted_in_turn), crit=None,
            attacker_volatiles=volatiles, item_override=override,
        )
        if foe == "ally":
            after = hp_eff.get("hp")
            if after is None or before is None:
                skip(t, "damage", opp_sid, "the target's exact HP was not recorded")
                continue
            after = int(after)
            if after > before:
                skip(t, "damage", opp_sid, "the target healed")
                continue
            obs: CtsObservation = DamageObservation(
                **common, dealt=before - after, hp_before=before, ko=after == 0,
                label=f"turn {t + 1}: {actor}'s {move} took {before - after} HP from {tgt}",
            )
        else:
            after = hp_eff.get("hpPercent")
            if after is None or before is None:
                skip(t, "damage", opp_sid, "the target's per cent was not recorded")
                continue
            after = int(after)
            if after > before:
                skip(t, "damage", opp_sid, "the target healed")
                continue
            obs = DamageObservation(
                **common, pct_before=before, pct_after=after, floor=floor_rule,
                label=f"turn {t + 1}: {actor}'s {move} took {tgt} {before}% -> {after}%",
            )
        out.setdefault(opp_sid, []).append(obs)


def _then_order(timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The timeline in the order of a0a41d08's records: a switch an action caused
    (``within``, placed after it since S2) came before the action's node."""
    if not any(n.get("within") for n in timeline):
        return timeline
    out: list[dict[str, Any]] = []
    for node in timeline:
        if node.get("within") and node.get("kind") == "switch":
            k = len(out)
            while k > 0 and out[k - 1].get("kind") == "switch" and out[k - 1].get("within"):
                k -= 1
            out.insert(max(0, k - 1), node)
        else:
            out.append(node)
    return out


def _seen_then(eff: dict[str, Any]) -> bool:
    """Whether the code of a0a41d08 recorded this effect (see the module's docstring)."""
    if eff.get("kind") == "field":
        return legacy_field_change(eff)
    return not (eff.get("again") or eff.get("entry"))


__all__ = ["extract_match_evidence_legacy"]
