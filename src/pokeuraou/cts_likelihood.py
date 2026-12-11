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

from collections import OrderedDict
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
#: Moves that alter field/speed conditions (even if OCR misses the field banner), the
#: screens among them (a screen set earlier in the turn changes the defender's damage).
FIELD_MOVES = frozenset({
    "tailwind", "trickroom", "sunnyday", "raindance", "sandstorm", "snowscape", "hail",
    "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain", "gravity",
    "magicroom", "wonderroom", "reflect", "lightscreen", "auroraveil",
})
#: Moves that remove the target's item only (opponent using them does not move its own item).
TARGET_ONLY_ITEM_MOVES = frozenset({"knockoff", "corrosivegas"})
#: Moves that may move the user's own item as well as the target's.
ACTOR_ITEM_MOVES = frozenset({"trick", "switcheroo", "thief", "covet", "bestow", "fling"})
ITEM_MOVING_MOVES = TARGET_ONLY_ITEM_MOVES | ACTOR_ITEM_MOVES
ITEM_MOVING_ABILITIES = frozenset({"pickpocket", "magician"})
#: Abilities a switch-in (or out) brings or takes that change Speed without a field event in
#: the record.
SWITCH_SPEED_ABILITIES = frozenset({"airlock", "cloudnine", "neutralizinggas"})
#: Abilities a switch-in (or out) brings or takes that change other Pokemon's damage without a
#: recorded event.
SWITCH_DAMAGE_ABILITIES = frozenset({
    "swordofruin", "tabletsofruin", "vesselofruin", "beadsofruin", "friendguard", "powerspot",
    "battery", "steelyspirit", "fairyaura", "darkaura", "aurabreak", "flowergift", "airlock",
    "cloudnine", "neutralizinggas", "plus", "minus", "commander",
})
#: Of those, the ones a snapshot cannot carry even when it knows the Pokemon: they switch
#: abilities or the weather off, or hide a Pokemon.
SWITCH_SUPPRESSING_ABILITIES = frozenset({"airlock", "cloudnine", "neutralizinggas", "commander"})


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


#: The evidence readings `extract_match_evidence` knows: ``legacy`` (frozen, `cts_evidence_legacy`),
#: ``guard`` (the false-evidence guards, S1) and ``midturn`` (and the mid-turn snapshots, S3).
EVIDENCE_READINGS = ("legacy", "guard", "midturn")
#: Moves whose base power is the user's HP share: read only while that HP is the position's.
HP_POWER_MOVES = frozenset({"dragonenergy", "eruption", "waterspout"})
#: Moves whose base power counts faints or hits taken, which the position does not carry.
COUNT_POWER_MOVES = frozenset({"lastrespects", "ragefist"})
#: Moves whose power hangs on whether the user holds an item.
ITEMLESS_POWER_MOVES = frozenset({"acrobatics"})
#: Abilities whose reveal is only an announcement: what they do is recorded as its own
#: effect (a stat change, a field change, HP), so the reveal changes nothing to replay.
ANNOUNCE_ONLY_ABILITIES = frozenset({
    "intimidate", "pressure", "moldbreaker", "teravolt", "turboblaze", "unnerve", "frisk",
    "drizzle", "drought", "sandstream", "snowwarning", "orichalcumpulse", "hadronengine",
    "electricsurge", "grassysurge", "mistysurge", "psychicsurge", "intrepidsword",
    "dauntlessshield", "regenerator", "roughskin", "ironbarbs", "competitive", "defiant",
    "moxie", "chillingneigh", "grimneigh", "asoneglastrier", "asonespectrier", "beastboost",
    "speedboost", "weakarmor", "stamina", "steamengine", "justified", "rattled",
    "angershell", "berserk", "thermalexchange", "windrider", "sapsipper", "lightningrod",
    "stormdrain", "motordrive", "waterabsorb", "voltabsorb", "dryskin", "eartheater",
    "flowerveil", "clearbody", "whitesmoke", "fullmetalbody", "innerfocus", "owntempo",
    "oblivious", "scrappy", "guarddog", "keeneye", "mirrorarmor",
})
#: Weather and terrain an ability sets as it comes in (or Mega Evolves).
ABILITY_WEATHER = {"drizzle": "raindance", "drought": "sunnyday", "sandstream": "sandstorm",
                   "snowwarning": "snowscape", "orichalcumpulse": "sunnyday"}
ABILITY_TERRAIN = {"electricsurge": "electricterrain", "grassysurge": "grassyterrain",
                   "mistysurge": "mistyterrain", "psychicsurge": "psychicterrain",
                   "hadronengine": "electricterrain"}
#: Side conditions and field-wide conditions a snapshot carries (the engine reads each);
#: any other one (Gravity, Magic Room, Wonder Room) is not replayed.
SNAPSHOT_SIDE_CONDITIONS = frozenset({"reflect", "lightscreen", "auroraveil", "tailwind"})
SNAPSHOT_PSEUDO_WEATHER = frozenset({"trickroom"})
#: Berries that cure a status as they are eaten, and what each cures (None: any).
STATUS_CURE_BERRIES = {"lumberry": None, "cheriberry": {"par"}, "rawstberry": {"brn"},
                       "pechaberry": {"psn", "tox"}, "aspearberry": {"frz"}, "chestoberry": {"slp"}}
#: A field effect's scopes that a record before the structured field effects (S2) never had.
NEW_FIELD_SCOPES = frozenset({"side", "pseudo"})


def legacy_field_change(eff: dict[str, Any]) -> bool:
    """Whether a ``field`` effect is one the records before the structured field effects (S2)
    carried: a weather or terrain coming up (a kifu's field effects all are)."""
    return eff.get("scope") not in NEW_FIELD_SCOPES and bool(eff.get("active", True))


def _possible_abilities(reg: Regulation, pos: dict[str, Any] | None, side_name: str, sid: str) -> set[str]:
    """Abilities a Pokemon may have: ours exactly (from the position), theirs every one its
    species can have."""
    if side_name == "ally" and pos:
        for m in pos["sides"][0].get("pokemon") or []:
            if _base(reg, m.get("baseSpecies") or m.get("species")) == sid:
                return {to_id(str(m.get("ability") or ""))}
    sp = reg.species.get(sid)
    return {to_id(a) for a in (sp.abilities if sp is not None else ())} or {"?"}


def _clone(pos: dict[str, Any]) -> dict[str, Any]:
    """A copy of a position JSON a snapshot may change: every container a change reaches is
    new, the rest (moves, the party's untouched values) shared."""
    out = dict(pos)
    fld = dict(pos.get("field") or {})
    fld["pseudoWeather"] = [dict(p) for p in fld.get("pseudoWeather") or []]
    out["field"] = fld
    sides = []
    for side in pos.get("sides") or []:
        new = dict(side)
        new["active"] = list(side.get("active") or [])
        new["sideConditions"] = [dict(c) for c in side.get("sideConditions") or []]
        mons = []
        for mon in side.get("pokemon") or []:
            m = dict(mon)
            m["boosts"] = dict(mon.get("boosts") or {})
            m["volatiles"] = [dict(v) for v in mon.get("volatiles") or []]
            mons.append(m)
        new["pokemon"] = mons
        sides.append(new)
    out["sides"] = sides
    return out


def _stone_for(reg: Regulation, base_sid: str, mega: str) -> str | None:
    """The stone that turns ``base_sid`` into ``mega``."""
    for (species, item), target in reg.mega_by_species.items():
        if to_id(species) == base_sid and to_id(target) == mega:
            return to_id(item)
    return None


def _party_of(reg: Regulation, pos: dict[str, Any], side: int, sid: str) -> int | None:
    for k, mon in enumerate(pos["sides"][side].get("pokemon") or []):
        if _base(reg, mon.get("baseSpecies") or mon.get("species")) == sid:
            return k
    return None


@dataclass(slots=True)
class _TurnPlan:
    """One turn's mid-turn snapshots (S3): ``before[i]`` is the position just before timeline
    node ``i`` (``before[len]``: after the last), changed only where the record says how;
    ``unknown_field_at`` is the first node whose field change could not be replayed."""

    before: list[dict[str, Any]]
    unknown_field_at: int
    #: (side name, species) -> first node index a change the snapshot cannot carry happened.
    speed_unsafe: dict[tuple[str, str], int]
    damage_unsafe: dict[tuple[str, str], int]
    #: First node a switch-in (or out) put or took an ability on the field that changes
    #: Speed (Air Lock, Neutralizing Gas) or other Pokemon's damage (a Ruin, Friend Guard)
    #: the snapshot does not know.
    switch_speed_at: int
    switch_damage_at: int
    #: First node a switch-in came into a slot the record does not name (before S2): which
    #: Pokemon a spread move met after it is not known.
    layout_unknown_at: int


#: Plans by decision (the decision is held so its id stays its own while cached).
_PLANS: OrderedDict[tuple[int, int], tuple[dict[str, Any], _TurnPlan]] = OrderedDict()
_PLAN_CACHE_SIZE = 4096


def _turn_plan(reg: Regulation, d: dict[str, Any]) -> _TurnPlan:
    key = (id(d), len(d.get("timeline") or []))
    got = _PLANS.get(key)
    if got is not None and got[0] is d:
        _PLANS.move_to_end(key)
        return got[1]
    plan = _build_turn_plan(reg, d)
    _PLANS[key] = (d, plan)
    if len(_PLANS) > _PLAN_CACHE_SIZE:
        _PLANS.popitem(last=False)
    return plan


def _build_turn_plan(reg: Regulation, d: dict[str, Any]) -> _TurnPlan:  # noqa: C901, PLR0912, PLR0915
    """Replays a turn's record on its start position (`_TurnPlan`).

    A record with structured field effects (``seenVersion`` 2: S2) replays them; an older
    one infers weather and terrain from the move or ability that set them, and side and
    field-wide conditions from the move that sets them (the move worked when the snapshot
    says it could). A switch-in is placed only when its slot is recorded."""
    timeline = d.get("timeline") or []
    start = d["position"]
    structured = int(d.get("seenVersion") or 0) >= 2
    n = len(timeline)
    cur = start
    owned = False
    before: list[dict[str, Any]] = []
    unknown_field_at = n + 1
    speed_unsafe: dict[tuple[str, str], int] = {}
    damage_unsafe: dict[tuple[str, str], int] = {}
    switch_speed_at = n + 1
    switch_damage_at = n + 1
    layout_unknown_at = n + 1
    inferred_weathers = 0
    names = {"ally": 0, "opponent": 1}

    def edit() -> dict[str, Any]:
        nonlocal cur, owned
        if not owned:
            cur = _clone(cur)
            owned = True
        return cur

    def mon_of(side_name: Any, sid: str) -> dict[str, Any] | None:  # noqa: ANN401
        s = names.get(str(side_name))
        if s is None:
            return None
        k = _party_of(reg, cur, s, sid)
        return None if k is None else edit()["sides"][s]["pokemon"][k]

    def unsafe(table: dict[tuple[str, str], int], side_name: Any, sid: str, at: int) -> None:  # noqa: ANN401
        table.setdefault((str(side_name), sid), at)

    def set_weather(weather: str | None) -> None:
        fld = edit()["field"]
        fld["weather"] = weather
        if weather:
            fld["weatherDuration"] = 5
        else:
            fld.pop("weatherDuration", None)

    def set_terrain(terrain: str | None) -> None:
        fld = edit()["field"]
        fld["terrain"] = terrain
        if terrain:
            fld["terrainDuration"] = 5
        else:
            fld.pop("terrainDuration", None)

    def side_condition(s: int, cid: str, on: bool) -> bool:
        if cid not in SNAPSHOT_SIDE_CONDITIONS:
            return False
        conds = edit()["sides"][s]["sideConditions"]
        have = any(to_id(str(c.get("id") or "")) == cid for c in conds)
        if on and not have:
            conds.append({"id": cid, "duration": 5})
        elif not on and have:
            edit()["sides"][s]["sideConditions"] = [
                c for c in conds if to_id(str(c.get("id") or "")) != cid]
        return True

    def pseudo(pid: str, on: bool) -> bool:
        if pid not in SNAPSHOT_PSEUDO_WEATHER:
            return False
        fld = edit()["field"]
        have = any(to_id(str(p.get("id") or "")) == pid for p in fld["pseudoWeather"])
        if on and not have:
            fld["pseudoWeather"].append({"id": pid, "duration": 5})
        elif not on and have:
            fld["pseudoWeather"] = [p for p in fld["pseudoWeather"]
                                    if to_id(str(p.get("id") or "")) != pid]
        return True

    def has_pseudo(pid: str) -> bool:
        return any(to_id(str(p.get("id") or "")) == pid
                   for p in (cur.get("field") or {}).get("pseudoWeather") or [])

    def has_side(s: int, cid: str) -> bool:
        return any(to_id(str(c.get("id") or "")) == cid
                   for c in cur["sides"][s].get("sideConditions") or [])

    def structured_field(eff: dict[str, Any]) -> bool:
        """Replays one S2 field effect; False when it is not one a snapshot carries."""
        scope = eff.get("scope")
        effect = to_id(str(eff.get("effect") or ""))
        on = bool(eff.get("active", True))
        if scope == "weather":
            set_weather(effect if on else None)
            return True
        if scope == "terrain":
            set_terrain(effect if on else None)
            return True
        if scope == "side":
            s = names.get(str(eff.get("side")))
            return s is not None and side_condition(s, effect, on)
        if scope == "pseudo":
            return pseudo(effect, on)
        return False

    def inferred_field(node: dict[str, Any], effects: list[dict[str, Any]]) -> bool:
        """Replays a field effect without a payload (a record before S2): the weather or
        terrain of the node's move, of an ability the node shows, or of a Mega's ability."""
        nonlocal inferred_weathers
        kind = node.get("kind")
        move = to_id(str(node.get("move") or ""))
        mv = reg.moves.get(move) if kind == "action" else None
        if mv is not None and mv.raw.get("weather"):
            set_weather(to_id(str(mv.raw["weather"])))
            return True
        if mv is not None and mv.raw.get("terrain"):
            set_terrain(to_id(str(mv.raw["terrain"])))
            return True
        abilities = {to_id(str(e.get("ability") or "")) for e in effects if e.get("kind") == "ability"}
        if kind == "mega" and node.get("to") in reg.species:
            abilities |= {to_id(a) for a in reg.species[str(node["to"])].abilities}
        weathers = {ABILITY_WEATHER[a] for a in abilities if a in ABILITY_WEATHER}
        terrains = {ABILITY_TERRAIN[a] for a in abilities if a in ABILITY_TERRAIN}
        if len(weathers) + len(terrains) == 1:
            if weathers:
                inferred_weathers += 1
                if inferred_weathers > 1:
                    return False  # two weather abilities in one turn: which came last is not known
                set_weather(next(iter(weathers)))
            else:
                set_terrain(next(iter(terrains)))
            return True
        return False

    def inferred_move_condition(node: dict[str, Any]) -> bool | None:
        """A record before S2 has no effect for a side or field-wide condition: replay the move
        that sets one (True), or say it cannot be replayed (False); None: not such a move."""
        move = to_id(str(node.get("move") or ""))
        mv = reg.moves.get(move)
        s = names.get(str(node.get("side")))
        if mv is None or s is None:
            return None
        cid = to_id(str(mv.raw.get("sideCondition") or "")) if mv.raw.get("sideCondition") else ""
        pid = to_id(str(mv.raw.get("pseudoWeather") or "")) if mv.raw.get("pseudoWeather") else ""
        if cid and mv.target in ("allySide", "allyTeam"):
            if cid == "auroraveil":
                return False  # works only in snow, which a record before S2 may have missed
            return side_condition(s, cid, True) or has_side(s, cid)
        if cid:
            return None  # an entry hazard on the other side: nothing a snapshot reads
        if pid:
            if pid == "trickroom":
                return pseudo(pid, not has_pseudo(pid))
            return False
        return None

    for i, node in enumerate(timeline):
        before.append(cur)
        owned = False
        kind = node.get("kind")
        side_name = node.get("side")
        actor = _base(reg, node.get("actor")) if node.get("actor") else ""
        if kind == "mega" and actor:
            mon = mon_of(side_name, actor)
            to = to_id(str(node.get("to") or ""))
            if mon is not None and to in reg.species:
                mon["species"] = to
                mon["isMega"] = True
                abil = reg.species[to].abilities
                if abil:
                    mon["ability"] = to_id(abil[0])
                mon["types"] = []
                stone = _stone_for(reg, actor, to)
                if stone:
                    mon["item"] = stone
            elif mon is not None:
                unsafe(speed_unsafe, side_name, actor, i)
                unsafe(damage_unsafe, side_name, actor, i)
        if kind == "switch":
            s = names.get(str(side_name))
            slot = node.get("slot")
            k = _party_of(reg, cur, s, actor) if s is not None else None
            leaving: set[str] = set()

            def abilities_at(party: Any, s: int = s, side_name: Any = side_name) -> set[str]:  # noqa: ANN401
                if not isinstance(party, int):
                    return set()
                m = cur["sides"][s]["pokemon"][party]
                return _possible_abilities(
                    reg, start, str(side_name), _base(reg, m.get("baseSpecies") or m.get("species")))

            slots = cur["sides"][s]["active"] if s is not None else []
            if s is not None and isinstance(slot, int) and k is not None and slot < len(slots):
                leaving = abilities_at(slots[slot])
                edit()["sides"][s]["active"][slot] = k
                exact = True
            else:
                # Which slot it came into is not recorded: any of the side's may have left.
                exact = False
                layout_unknown_at = min(layout_unknown_at, i)
                for party in slots:
                    leaving |= abilities_at(party)
            coming = _possible_abilities(reg, start, str(side_name), actor)
            # The snapshot holds the new occupant with its one possible ability: the engine
            # reads a Ruin or Friend Guard from it (`field_state`), except the ones that
            # switch abilities or the weather off, or hide a Pokemon.
            exact = exact and (side_name == "ally" or (len(coming) == 1 and len(leaving) <= 1))
            moved = coming | leaving
            if moved & SWITCH_SPEED_ABILITIES:
                switch_speed_at = min(switch_speed_at, i)
            damage_moved = moved & SWITCH_DAMAGE_ABILITIES
            if damage_moved and not (exact and not damage_moved & SWITCH_SUPPRESSING_ABILITIES):
                switch_damage_at = min(switch_damage_at, i)
            continue
        effects = [node] if kind != "action" and "effects" not in node else node.get("effects") or []
        if kind == "action" and not structured:
            replayed = inferred_move_condition(node)
            if replayed is False:
                unknown_field_at = min(unknown_field_at, i)
        move = to_id(str(node.get("move") or "")) if kind == "action" else ""
        if move in ITEM_MOVING_MOVES and actor:
            # Who holds what after a Trick or a Knock Off is not all in the record.
            foe_name = "opponent" if side_name == "ally" else "ally"
            hit = ([_base(reg, node["target"])] if node.get("target") and node.get("targetSide") == foe_name
                   else [sid for (sname, sid) in _actives(reg, start) if sname == foe_name])
            touched = [(foe_name, sid) for sid in hit]
            if move in ACTOR_ITEM_MOVES:
                touched.append((str(side_name), actor))
            for who in touched:
                unsafe(speed_unsafe, *who, i)
                unsafe(damage_unsafe, *who, i)
        for eff in effects:
            ek = eff.get("kind")
            tgt = _base(reg, eff.get("target")) if eff.get("target") else ""
            tside = eff.get("side")
            if ek == "field":
                ok = structured_field(eff) if eff.get("scope") else (
                    inferred_field(node, effects) if legacy_field_change(eff) else True)
                if not ok:
                    unknown_field_at = min(unknown_field_at, i)
                continue
            if not tgt:
                continue
            if ek == "stat-change":
                mon = mon_of(tside, tgt)
                if mon is None:
                    continue
                boosts = mon["boosts"]
                for stat, delta in (eff.get("changes") or {}).items():
                    stat = to_id(str(stat))
                    if "to" in eff and len(eff.get("changes") or {}) == 1:
                        boosts[stat] = int(eff["to"])
                    else:
                        boosts[stat] = max(-6, min(6, int(boosts.get(stat, 0)) + int(delta)))
            elif ek == "status":
                mon = mon_of(tside, tgt)
                if mon is not None:
                    mon["status"] = to_id(str(eff.get("status") or "")) or None
            elif ek == "item":
                if eff.get("consumed"):
                    mon = mon_of(tside, tgt)
                    if mon is None:
                        continue
                    item = to_id(str(eff.get("item") or ""))
                    mon["item"] = None
                    cures = STATUS_CURE_BERRIES.get(item, ())
                    if cures != () and mon.get("status") and (cures is None or mon["status"] in cures):
                        mon["status"] = None
                    if item == "whiteherb":
                        mon["boosts"] = {k: max(0, int(v)) for k, v in mon["boosts"].items()}
                    if to_id(str(mon.get("ability") or "")) == "unburden" and not any(
                            to_id(str(v.get("id") or "")) == "unburden" for v in mon["volatiles"]):
                        mon["volatiles"].append({"id": "unburden"})
            elif ek == "faint":
                mon = mon_of(tside, tgt)
                if mon is not None:
                    mon["fainted"] = True
                    mon["hp"] = 0
                unsafe(damage_unsafe, tside, tgt, i)
            elif ek == "ability":
                ability = to_id(str(eff.get("ability") or ""))
                if ability not in ANNOUNCE_ONLY_ABILITIES:
                    unsafe(speed_unsafe, tside, tgt, i)
                    unsafe(damage_unsafe, tside, tgt, i)
            elif ek == "type-change":
                unsafe(speed_unsafe, tside, tgt, i)
                unsafe(damage_unsafe, tside, tgt, i)
            elif ek == "switch-out":
                unsafe(damage_unsafe, tside, tgt, i)
    before.append(cur)
    return _TurnPlan(before, unknown_field_at, speed_unsafe, damage_unsafe,
                     switch_speed_at, switch_damage_at, layout_unknown_at)


def _in_place(snapshot: dict[str, Any], start_slots: Sequence[tuple[int, int, int]]) -> bool:
    """Whether each (side, slot, party) of the turn's start still holds its slot."""
    for s, slot, party in start_slots:
        active = snapshot["sides"][s].get("active") or []
        if slot >= len(active) or active[slot] != party:
            return False
    return True


def extract_match_evidence(  # noqa: C901, PLR0912, PLR0915
    match: dict[str, Any],
    reg: Regulation,
    up_to_decision_idx: int,
    *,
    mode: str = "guard",
) -> tuple[dict[str, list[CtsObservation]], list[dict[str, Any]]]:
    """Speed and damage observations of each opponent species, from the turns before
    ``up_to_decision_idx`` (strictly causal, like `cts_belief.extract_turn_observations`).

    Returns per base species its observations, and a list of ``{turn, kind, species, reason}``
    for what was seen but skipped as ambiguous.

    ``mode`` (`EVIDENCE_READINGS`): ``legacy`` reads as shipped until 2026-12-11
    (`cts_evidence_legacy`); ``guard`` adds the guards against false evidence (S1: screens set
    earlier in the turn, a Mega Evolution's field change, Encore, HP- and count-scaled power,
    a self stat change inside the hit's action, Commander, Acrobatics with an item not known,
    a possible Unburden in a record that may have missed the item's loss); ``midturn`` reads
    each order and hit on the turn replayed up to it (`_TurnPlan`, S3) instead of skipping
    what changed earlier in the turn, and tells Speed-only field moves and switch-ins without
    a field ability from the ones that change damage."""
    if mode == "legacy":
        from .cts_evidence_legacy import extract_match_evidence_legacy

        return extract_match_evidence_legacy(match, reg, up_to_decision_idx)
    if mode not in ("guard", "midturn"):
        raise ValueError(f"evidence reading {mode!r} is not one of {EVIDENCE_READINGS}")
    recover = mode == "midturn"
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
        structured = int(d.get("seenVersion") or 0) >= 2
        actives = _actives(reg, pos) if pos else {}
        plan = _turn_plan(reg, d) if (recover and pos) else None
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
        #: (index, side, species, move, item states when it moved)
        actions: list[tuple[int, str, str, str, dict[str, tuple[Any, ...]]]] = []
        hp_now: dict[tuple[str, str], int] = {}
        hp_changed: set[tuple[str, str]] = set()
        encores: list[tuple[int, str]] = []  # (index, side) of each Encore this turn
        commander = False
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
            commander = any(_has_volatile(m, v) for sd in pos.get("sides") or []
                            for m in sd.get("pokemon") or [] for v in ("commanded", "commanding"))
        commander = commander or any(
            to_id(str(e.get("ability") or "")) == "commander"
            for n in timeline for e in (n.get("effects") or ([] if n.get("kind") == "action" else [n])))

        def mark(table: dict[str, int], side_name: Any, sid: str, at: int) -> None:  # noqa: ANN401
            table.setdefault(f"{side_name}:{sid}", at)

        for i, node in enumerate(timeline):
            kind = node.get("kind")
            side_name = node.get("side")
            actor = _base(reg, node.get("actor")) if node.get("actor") else ""
            if kind == "mega" and actor:
                megas.add(f"{side_name}:{actor}")
                # Its effects (a weather its ability sets) are read below.
            if kind == "switch":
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
                if move == "encore":
                    encores.append((i, str(side_name)))
                if node.get("from"):
                    order_broken = min(order_broken, i)
                actor_pair = (str(side_name), actor)
                # Keep only the first action per Pokemon for speed pairs (Dancer/Instruct copies).
                if actor_pair not in acted_this_turn:
                    acted_this_turn.add(actor_pair)
                    actions.append((i, str(side_name), actor, move, dict(item_state)))
                # ---- damage observations on this action's hits
                if pos and actor_pair in actives:
                    if recover:
                        assert plan is not None
                        dmg_field = min(plan.unknown_field_at, plan.switch_damage_at)
                    else:
                        dmg_field = min(field_dirty, switch_at)
                    _hits(reg, t, i, node, pos, actives, actor_pair, move, effects, hp_now,
                          dmg_dirty, dmg_field, megas, helped, fainted_in_turn, override_for,
                          floor_rule, out, skip, plan=plan, item_state=item_state,
                          hp_changed=hp_changed, commander=commander, structured=structured)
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
                    hp_changed.add(key)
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
            if kind == "action" and move in ITEM_MOVING_MOVES and actor:
                # Who holds what after a Trick or a Knock Off is not all in the record.
                foe_name = "opponent" if side_name == "ally" else "ally"
                hit = ([_base(reg, node["target"])]
                       if node.get("target") and node.get("targetSide") == foe_name
                       else [sid for (sname, sid) in actives if sname == foe_name])
                for who in [(foe_name, sid) for sid in hit] + (
                        [(str(side_name), actor)] if move in ACTOR_ITEM_MOVES else []):
                    mark(speed_dirty, *who, i)
                    mark(dmg_dirty, *who, i)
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
            ia, side_a, sid_a, mv_a, items_a = actions[a]
            for b in range(a + 1, len(actions)):
                ib, side_b, sid_b, mv_b, _items_b = actions[b]
                if {side_a, side_b} != {"ally", "opponent"}:
                    continue
                opp_sid = sid_a if side_a == "opponent" else sid_b
                pair = ((side_a, sid_a), (side_b, sid_b))
                why = None
                snapshot = pos
                if pair[0] not in actives or pair[1] not in actives:
                    why = "an actor was not active at the turn's start"
                elif order_broken < ia:
                    why = "the order was rearranged earlier in the turn"
                elif recover:
                    assert plan is not None
                    snapshot = plan.before[ia]
                    if plan.switch_speed_at < ia:
                        why = "a switch-in occurred earlier in the turn"
                    elif plan.unknown_field_at < ia:
                        why = "the field changed earlier in the turn"
                    elif any(plan.speed_unsafe.get(p, 1 << 30) < ia for p in pair):
                        why = "Speed may have changed earlier in the turn"
                    elif not _in_place(snapshot, [actives[p] for p in pair]):
                        why = "an actor left its slot earlier in the turn"
                elif switch_at < ia:
                    why = "a switch-in occurred earlier in the turn"
                elif field_dirty < ia:
                    why = "the field changed earlier in the turn"
                elif any(speed_dirty.get(f"{s}:{x}", 1 << 30) < ia for s, x in pair):
                    why = "Speed may have changed earlier in the turn"
                elif f"{side_a}:{sid_a}" in megas or f"{side_b}:{sid_b}" in megas:
                    why = "Mega Evolution this turn"
                if why is None and (mv_a in CALLING_MOVES or mv_b in CALLING_MOVES):
                    why = "a called move"
                elif why is None and (mv_a not in reg.moves or mv_b not in reg.moves):
                    why = "unknown move"
                elif why is None and any(e < ib and (e < ia or side_b != by) for e, by in encores):
                    # An Encore earlier in the turn swaps the target's move for one its priority
                    # was not read for (one encored before the turn chose that move itself).
                    why = "Encore: the move may not be the one its priority was read for"
                elif why is None and not structured and item_state_may_hide_unburden(
                        reg, opp_sid, items_a if recover else items_at_start):
                    why = "possible Unburden after an item loss the record may have missed"
                override = override_for(opp_sid, items_a if recover else items_at_start)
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
                    position=snapshot, item_override=override,
                    label=_label_speed(sid_a, sid_b, t),
                )
                out.setdefault(opp_sid, []).append(obs)
    return out, skipped


def _loss_may_be_unrecorded(state: tuple[Any, ...]) -> bool:
    """Whether a record before S2 may have missed the loss of an item in this state: it
    recorded an item once, at its first mention, so a loss after the item was shown went
    unrecorded, and a loss before the first observed turn (a Seed or White Herb used on
    the lead or on entry) was never recorded at all. Only a recorded loss is sure."""
    return state != ("known", None)


def item_state_may_hide_unburden(reg: Regulation, sid: str, states: dict[str, tuple[Any, ...]]) -> bool:
    """Whether a species that may have Unburden is read in a record (before S2) that may
    have missed the loss of its item (`_loss_may_be_unrecorded`), which doubles its Speed."""
    sp = reg.species.get(sid)
    if sp is None or "unburden" not in {to_id(a) for a in sp.abilities}:
        return False
    return _loss_may_be_unrecorded(states.get(sid, ("orig",)))


def _hits(  # noqa: C901, PLR0912, PLR0913, PLR0915
    reg: Regulation, t: int, i: int, node: dict[str, Any], pos: dict[str, Any],
    actives: dict[tuple[str, str], tuple[int, int, int]], attacker_key: tuple[str, str],
    move: str, effects: list[dict[str, Any]], hp_now: dict[tuple[str, str], int],
    dmg_dirty: dict[str, int], field_dirty: int, megas: set[str],
    helped: dict[str, int], fainted_in_turn: set[tuple[str, str]],
    override_for: Any, floor_rule: bool,  # noqa: ANN401
    out: dict[str, list[CtsObservation]], skip: Any,  # noqa: ANN401
    *, plan: _TurnPlan | None, item_state: dict[str, tuple[Any, ...]],
    hp_changed: set[tuple[str, str]], commander: bool, structured: bool,
) -> None:
    """The damage observations of one action node (one per opposing target it hit). With a
    ``plan`` (``midturn``) each reads the turn replayed up to the node."""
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
    if why_move is None and move in COUNT_POWER_MOVES:
        why_move = "base power counts faints or hits taken"
    mv_obj = reg.moves.get(move)
    is_single_target = mv_obj is not None and mv_obj.target not in (
        "allAdjacentFoes", "allAdjacent", "all", "foeSide",
    )
    if why_move is None and is_single_target and len(targets) > 1:
        for tgt in targets:
            skip(t, "damage", unknown_sid or tgt, "multiple foe HP effects on a single-target move")
        return
    snapshot = plan.before[i] if plan is not None else pos
    first_hp = next((k for k, e in enumerate(effects) if e.get("kind") == "hp"), len(effects))
    self_boost = any(e.get("kind") == "stat-change" and e.get("side") == side_name
                     and e.get("target") and _base(reg, e["target"]) == actor
                     for e in effects[:first_hp])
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
        if plan is not None:
            if why is None and any(plan.damage_unsafe.get(p, 1 << 30) < i
                                   for p in ((side_name, actor), (foe, tgt))):
                why = "a stat, status or item changed earlier in the turn"
            if why is None and not _in_place(snapshot, [actives[attacker_key], actives[key]]):
                why = "a Pokemon left its slot earlier in the turn"
            if why is None and not is_single_target and plan.layout_unknown_at < i:
                why = "a spread move after a switch-in to an unrecorded slot"
        else:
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
        if why is None and commander:
            why = "Commander on the field"
        if why is None and self_boost:
            why = "the user's stat changed inside the action (Electro Shot, ...)"
        if why is None and move in HP_POWER_MOVES and attacker_key in hp_changed:
            why = "HP-scaled power and the user's HP changed earlier in the turn"
        if why is None and move in ITEMLESS_POWER_MOVES and side_name == "opponent" and not structured \
                and _loss_may_be_unrecorded(item_state.get(actor, ("orig",))):
            why = "Acrobatics and the user's item is not known from the record"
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
            attacker=(s_a, slot_a), defender=(s_t, slot_t), move=move, position=snapshot,
            spread=_spread_hit(reg, snapshot, s_a, move, fainted_in_turn), crit=None,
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
