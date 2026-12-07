"""Speed and damage evidence on an opponent's hidden set, scored by the Rust engine (Phase B-2A).

A turn shows two things about a hidden set beyond what was used: **who moved first** and **how
much a hit took off**. Both are deterministic functions of item, ability, nature and SP, so
each candidate set has an exact probability of having produced them, and the engine computes
it with the same Speed, priority and damage code the solver resolves turns with
(`rust/src/ctslike.rs`, request ``ctsLikelihood``). Nothing here computes a Speed or a roll.

This module:

* defines the two observations, `SpeedObservation` and `DamageObservation`, each carrying the
  position at the start of its turn and the hidden Pokemon's party index;
* reads them out of a ``pokeuraou-match-v2`` record's timelines (`extract_match_evidence`),
  skipping every case the start-of-turn position cannot explain: different or changed
  priority, a turn whose order was rearranged, Speed or a stat changed earlier in the turn,
  a Mega Evolution that turn, fixed-damage, OHKO and multi-hit moves, hits that an item,
  ability, Endure or Substitute changed, and an item that may have been moved;
* scores them against `rankedentry.JointCandidate` lists in batched requests (`score`).

The floors and the update itself are `rankedentry.joint_posterior`'s.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .hpdisplay import displayed_percent, uses_floor_display
from .rankedentry import DAMAGE_EPS, SPEED_EPS, JointCandidate
from .regulation import Regulation, to_id

#: (side index, active slot), as `observe.SlotKey`.
SlotKey = tuple[int, int]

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


@dataclass(frozen=True, slots=True)
class SpeedObservation:
    """``first`` acted before ``second`` in the turn starting at ``position``.

    ``unknown`` is the hidden Pokemon's (side, party index); the other actor's set is the
    position's. ``first_move`` / ``second_move`` let the engine read priority (Prankster,
    Grassy Glide, Quick Claw) per candidate."""

    turn: int
    species: str
    unknown: tuple[int, int]
    first: SlotKey
    second: SlotKey
    first_move: str | None
    second_move: str | None
    position: dict[str, Any] = field(repr=False, compare=False)
    item_override: tuple[bool, str | None] = (False, None)
    label: str = ""

    kind = "speed"
    eps = SPEED_EPS

    def noise(self) -> float:
        """The order's chance under the noise model: a coin flip."""
        return 0.5

    def request(self) -> dict[str, Any]:
        return {"first": list(self.first), "second": list(self.second),
                "firstMove": self.first_move, "secondMove": self.second_move}


@dataclass(frozen=True, slots=True)
class DamageObservation:
    """A hit from ``attacker`` on ``defender`` in the turn starting at ``position``.

    Either ``dealt`` (exact HP the defender lost; its HP before is ``hp_before``, else the
    position's; ``ko``: it fainted, so ``dealt`` is a floor) or ``pct_before`` / ``pct_after``
    (the defender's displayed per cent; 0 after means it fainted). ``crit`` None mixes the
    move's crit chance in. ``attacker_volatiles`` are what the turn gave the attacker before
    it moved (Helping Hand)."""

    turn: int
    species: str
    unknown: tuple[int, int]
    attacker: SlotKey
    defender: SlotKey
    move: str
    position: dict[str, Any] = field(repr=False, compare=False)
    spread: bool = False
    crit: bool | None = None
    dealt: int | None = None
    hp_before: int | None = None
    ko: bool = False
    pct_before: int | None = None
    pct_after: int | None = None
    floor: bool = True
    attacker_volatiles: tuple[str, ...] = ()
    item_override: tuple[bool, str | None] = (False, None)
    label: str = ""

    kind = "damage"
    eps = DAMAGE_EPS

    def noise(self) -> float:
        """The outcome's chance under the noise model: uniform over every HP loss the defender
        could have shown (0 up to its HP, or 0 up to its per cent, before the hit)."""
        if self.dealt is None:
            return 1.0 / (int(self.pct_before or 0) + 1)
        before = self.hp_before
        if before is None:
            s, slot = self.defender
            side = self.position["sides"][s]
            before = int(side["pokemon"][side["active"][slot]].get("hp") or 0)
        return 1.0 / (int(before) + 1)

    def request(self) -> dict[str, Any]:
        out: dict[str, Any] = {"attacker": list(self.attacker), "defender": list(self.defender),
                               "move": self.move, "spread": self.spread, "crit": self.crit}
        if self.dealt is not None:
            out["dealt"] = int(self.dealt)
            out["ko"] = bool(self.ko)
            if self.hp_before is not None:
                out["hpBefore"] = int(self.hp_before)
        else:
            out["pctBefore"] = int(self.pct_before or 0)
            out["pctAfter"] = int(self.pct_after or 0)
            out["floor"] = bool(self.floor)
        if self.attacker_volatiles:
            out["attackerVolatiles"] = list(self.attacker_volatiles)
        return out


CtsObservation = SpeedObservation | DamageObservation


@dataclass(slots=True)
class Scored:
    """`score`'s answer: ``raw`` is (observations, candidates), NaN where unreadable;
    ``eps`` each observation's noise weight."""

    raw: np.ndarray
    errors: list[str | None]
    unmodelled: list[list[str]]
    eps: list[float]
    #: Each observation's chance under the noise model (`rankedentry.joint_posterior`).
    noise: list[float] = field(default_factory=list)


def score(
    reg: Regulation,
    observations: Sequence[CtsObservation],
    candidates: Sequence[JointCandidate],
    node: Any = None,  # noqa: ANN401
) -> Scored:
    """Each observation's probability under each candidate, from the Rust engine.

    One request per (turn position, hidden Pokemon, item override), every candidate in it;
    ``node`` defaults to `engine_client.require_node` (which stops, rather than skips, when
    the binary is missing or older than the sources)."""
    n_obs, n_cand = len(observations), len(candidates)
    raw = np.full((n_obs, n_cand), np.nan)
    errors: list[str | None] = [None] * n_obs
    unmodelled: list[list[str]] = [[] for _ in range(n_obs)]
    if n_obs and n_cand:
        from .engine_client import raise_for_reply, require_node

        if node is None:
            node = require_node(reg)
        groups: dict[tuple[Any, ...], list[int]] = {}
        for i, obs in enumerate(observations):
            key = (obs.turn, obs.unknown, obs.item_override, id(obs.position))
            groups.setdefault(key, []).append(i)
        cand_json = [c.request() for c in candidates]
        for (_turn, unknown, override, _pid), idx in groups.items():
            first = observations[idx[0]]
            request: dict[str, Any] = {
                "kind": "ctsLikelihood",
                "position": first.position,
                "unknown": list(unknown),
                "candidates": cand_json,
                "speed": [observations[i].request() for i in idx if observations[i].kind == "speed"],
                "damage": [observations[i].request() for i in idx if observations[i].kind == "damage"],
            }
            if override[0]:
                request["itemOverride"] = override[1]
            response = node.cts_likelihood(request)
            raise_for_reply(response, "ctsLikelihood")
            order = [i for i in idx if observations[i].kind == "speed"] + [
                i for i in idx if observations[i].kind == "damage"]
            rows = list(response["speed"]) + list(response["damage"])
            hits = [[] for _ in response["speed"]] + [list(u) for u in response.get("unmodelled", [])]
            for i, row, err, notes in zip(order, rows, response["errors"], hits, strict=True):
                # Do not apply hits the damage calculator flagged as unmodelled.
                if notes:
                    raw[i] = np.nan
                else:
                    raw[i] = [np.nan if v is None else float(v) for v in row]
                errors[i] = err
                unmodelled[i] = notes
    return Scored(raw, errors, unmodelled, [float(o.eps) for o in observations],
                  [float(o.noise()) for o in observations])


# ----------------------------------------------------------------------------- the record


def _base(reg: Regulation, raw: Any) -> str:  # noqa: ANN401
    sid = to_id(str(raw or ""))
    sp = reg.species.get(sid)
    if sp is not None and sp.is_mega and sp.changes_from:
        return to_id(sp.changes_from)
    return sid


def _actives(reg: Regulation, pos: dict[str, Any]) -> dict[tuple[str, str], tuple[int, int, int]]:
    """``(side name, base species) -> (side, slot, party)`` for the turn's active Pokemon."""
    out: dict[tuple[str, str], tuple[int, int, int]] = {}
    for s, name in ((0, "ally"), (1, "opponent")):
        sides = pos.get("sides") or []
        if len(sides) <= s:
            continue
        mons = sides[s].get("pokemon") or []
        for slot, party in enumerate(sides[s].get("active") or []):
            if isinstance(party, int) and 0 <= party < len(mons):
                mon = mons[party]
                if mon.get("fainted"):
                    continue
                out[(name, _base(reg, mon.get("baseSpecies") or mon.get("species")))] = (s, slot, party)
    return out


def _mon(pos: dict[str, Any], side: int, party: int) -> dict[str, Any]:
    return pos["sides"][side]["pokemon"][party]


def _has_volatile(mon: dict[str, Any], name: str) -> bool:
    return any(to_id(str((v or {}).get("id") or "")) == name for v in mon.get("volatiles") or [])


def _move_skip(reg: Regulation, move_id: str) -> str | None:
    """Why a hit by this move is not one roll of the calculator, or None."""
    mv = reg.moves.get(move_id)
    if mv is None:
        return "unknown move"
    if mv.category == "Status":
        return "status move"
    raw = mv.raw
    if raw.get("damage") or "damageCallback" in mv.custom_hooks or move_id in FIXED_DAMAGE_MOVES:
        return "fixed damage"
    if raw.get("ohko"):
        return "OHKO move"
    if raw.get("multihit"):
        return "multi-hit move"
    if move_id in CALLING_MOVES:
        return "calls another move"
    return None


def _spread_hit(
    reg: Regulation,
    pos: dict[str, Any],
    attacker_side: int,
    move_id: str,
    fainted_in_turn: set[tuple[str, str]] | None = None,
) -> bool:
    """Whether the move hits more than one live Pokemon in this position (the 0.75x)."""
    target = reg.moves[move_id].target
    fainted = fainted_in_turn or set()
    alive = []
    for s, sname in ((0, "ally"), (1, "opponent")):
        side = pos["sides"][s]
        count = 0
        for party in side.get("active") or []:
            if not isinstance(party, int):
                continue
            mon = side["pokemon"][party] or {}
            if mon.get("fainted"):
                continue
            sid = _base(reg, mon.get("baseSpecies") or mon.get("species"))
            if (sname, sid) in fainted:
                continue
            count += 1
        alive.append(count)
    if target == "allAdjacentFoes":
        return alive[1 - attacker_side] > 1
    if target == "allAdjacent":
        return alive[0] + alive[1] > 2
    return False


def _label_speed(first: str, second: str, turn: int) -> str:
    return f"turn {turn + 1}: {first} moved before {second}"


def _board_opp_percents(reg: Regulation, decision: dict[str, Any]) -> dict[str, int]:
    """Displayed opponent HP per cents at the start of a decision, from ``boardDisplay``."""
    out: dict[str, int] = {}
    slots = (decision.get("boardDisplay") or {}).get("slots") or {}
    for slot_key, val in slots.items():
        if not isinstance(val, dict) or not val.get("species"):
            continue
        if not str(slot_key).startswith("opp"):
            continue
        pct = val.get("hpPercent")
        if pct is not None:
            out[_base(reg, val["species"])] = int(pct)
    return out


def extract_match_evidence(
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
        timeline = d.get("timeline") or []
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


def evidence_json(
    observations: Sequence[CtsObservation],
    scored: Scored | None,
    ranges: Sequence[tuple[float, float] | None] = (),
) -> list[dict[str, Any]]:
    """The observations as the summary shows them: kind, turn, label, whether applied."""
    rows = []
    for k, obs in enumerate(observations):
        err = scored.errors[k] if scored is not None else None
        unmod = scored.unmodelled[k] if scored is not None else []
        rng = ranges[k] if k < len(ranges) else None
        rows.append({
            "kind": obs.kind,
            "turn": obs.turn + 1,
            "label": obs.label,
            "applied": err is None and not unmod and rng is not None,
            "informative": bool(rng is not None and rng[1] - rng[0] > 1e-9),
            "likelihood": [round(rng[0], 4), round(rng[1], 4)] if rng is not None else None,
            **({"error": err} if err else {}),
            **({"unmodelled": unmod} if unmod else {}),
        })
    return rows


__all__ = [
    "CtsObservation",
    "DamageObservation",
    "Scored",
    "SpeedObservation",
    "evidence_json",
    "extract_match_evidence",
    "score",
]
