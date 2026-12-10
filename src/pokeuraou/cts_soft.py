"""Soft evidence on an opponent's hidden item and ability for a v2 CTS belief.

v1 reads only what a game *showed* (`cts_belief.extract_turn_observations`) and the speed and
damage likelihoods (`cts_likelihood`). Some things a game shows by *not* happening: an
Intimidate holder that comes in is always announced, Leftovers always heals a hurt holder at
the end of the turn, a Focus Sash holder hit from full HP survives. This module reads such
absences out of a seat's record as **soft factors**: each scales the sets it speaks against by
``cfg.negative_floor`` (0.02 by default), never to zero, so a rule that misfires on an edge case
the guards miss costs a little probability, not the truth.

The record is a CTS seat's (`ctsmatch.CtsSeat.record`): a decision per observed stretch of the
game, its position at the stretch's start (the other side's hidden parts are the seat's own
guesses, so only what the game shows is read from it: species, HP per cent, status, volatiles,
the field) and its timeline. The rules follow what that record can show:

- **entry** (`ENTRY_ANNOUNCED`, weather and terrain setters): the game announces these
  abilities when their holder comes in (`ctsmatch.entry_reveals` reveals them the same way).
  A Pokemon that came in with no ability shown speaks against all of them. Guards: a Pokemon
  that has Mega Evolved (its ability is the Mega's), Neutralizing Gas shown on the field;
  Intrepid Sword and Dauntless Shield only on the first entry (once a battle); Trace is left
  out (it is silent with nothing to copy). A weather (terrain) setter only when the stretch
  shows no field change at all and the weather (terrain) was not already its own; for the leads,
  only when the turn began with no weather (terrain).
- **leftovers**: alive on the field at the turn's end below 100%, no item shown, and its HP
  below full all turn (it began the turn hurt; or it began full and nothing that hurts after
  Leftovers' heal (a status, Leech Seed, Salt Cure, Curse, binding) could have done it).
  Guards: Heal Block, Embargo, Magic Room, Psychic Noise, an item that may have moved.
- **sitrus**: a hit left it at 1-49% (below half under the floor display) and alive after
  that action, with no item shown. Guards: Unnerve / As One on our side, Heal Block, Embargo,
  Magic Room, Psychic Noise, an item that may have moved, Bug Bite / Pluck / Incinerate.
- **sash**: knocked out from 100% by one hit of a move of ours. Speaks against Focus Sash, and
  Sturdy where our attacker cannot ignore it. Guards: Magic Room, Embargo, Substitute,
  Parental Bond, multi-hit moves, an item that may have moved.
- **lifeorb**: its damaging move took HP off one of ours, it is alive after the action and no
  Life Orb was shown. Guards: Sheer Force and Magic Guard holders are exempt, Magic Room,
  Embargo, an item that may have moved.

A Klutz holder is exempt from every item rule (`SoftFactor.weight`).

**choice** (a positive proof, ``cfg.choice``): a move chosen again on the next turn of the
same stay scales the Choice items by ``cfg.choice`` (a likelihood ratio calibrated offline,
`tools/belief_replay.py --choice-pairs`). Guards: Encore, Disable, Taunt, Torment, a called
or unchosen move. The hard rule (two different moves in one stay rule Choice out) is v1's.

**clause** (``cfg.clause``): an item one of the six has shown is scaled by the floor for the
other five (the Item Clause).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .hpdisplay import displayed_percent, uses_floor_display
from .rankedentry import CHOICE_ITEMS, ITEM_SUPPRESSING_ABILITIES
from .regulation import Regulation, to_id

#: Abilities the game announces on every entry (`ctsmatch._ENTRY_ANNOUNCED` reveals them),
#: less Trace (silent with nothing to copy).
ENTRY_ANNOUNCED = frozenset({
    "intimidate", "pressure", "moldbreaker", "teravolt", "turboblaze", "unnerve",
    "intrepidsword", "dauntlessshield", "neutralizinggas",
})
#: Announced on the first entry only (once a battle in Generation 9).
ONCE_A_BATTLE = frozenset({"intrepidsword", "dauntlessshield"})
ENTRY_WEATHER = {"drizzle": "raindance", "drought": "sunnyday", "sandstream": "sandstorm",
                 "snowwarning": "snowscape", "orichalcumpulse": "sunnyday"}
ENTRY_TERRAIN = {"electricsurge": "electricterrain", "grassysurge": "grassyterrain",
                 "mistysurge": "mistyterrain", "psychicsurge": "psychicterrain",
                 "hadronengine": "electricterrain"}
#: Moves that may move or remove the target's held item.
TARGET_ITEM_MOVES = frozenset({"knockoff", "corrosivegas", "trick", "switcheroo", "thief",
                               "covet", "bugbite", "pluck", "incinerate"})
#: Moves that may move the user's own item.
USER_ITEM_MOVES = frozenset({"trick", "switcheroo", "bestow", "fling", "thief", "covet",
                             "recycle"})
ITEM_MOVING_ABILITIES = frozenset({"pickpocket", "magician", "harvest"})
#: Volatiles / moves that stop a held item or a heal.
NO_ITEM_VOLATILES = frozenset({"embargo"})
NO_HEAL_VOLATILES = frozenset({"healblock"})
NO_HEAL_MOVES = frozenset({"healblock", "psychicnoise"})
#: Hurt after Leftovers' heal in the end-of-turn order (poison and burn, Leech Seed, ...).
LATE_HURT_VOLATILES = frozenset({"leechseed", "saltcure", "curse", "partiallytrapped",
                                 "nightmare", "syrupbomb"})
LATE_HURT_STATUS = frozenset({"psn", "tox", "brn"})
#: Our abilities that keep the other side from eating berries.
UNNERVE = frozenset({"unnerve", "asoneglastrier", "asonespectrier"})
#: Our abilities (and moves) that ignore Sturdy.
IGNORES_ABILITIES = frozenset({"moldbreaker", "teravolt", "turboblaze"})
IGNORING_MOVES = frozenset({"sunsteelstrike", "moongeistbeam", "photongeyser",
                            "menacingmoonrazemaelstrom", "searingsunrazesmash"})
#: Life Orb holders whose recoil is not shown.
NO_RECOIL_ABILITIES = frozenset({"sheerforce", "magicguard"})
#: Moves that do not show a Choice lock when repeated.
CHOICE_SKIP_MOVES = frozenset({"struggle", "recharge"})
CHOICE_SKIP_VOLATILES = frozenset({"encore", "disable", "taunt", "torment", "imprison"})


@dataclass(frozen=True)
class SoftFactor:
    """One soft observation on species ``species``: a set holding one of ``items`` (a Klutz
    holder exempt) or ``abilities`` (unless ``exempt``) is scaled by ``ratio``.

    ``rule`` names it (``entry``, ``leftovers``, ``sitrus``, ``sash``, ``lifeorb``,
    ``choice``, ``clause``) and ``decision`` is the record decision it was read from."""

    species: str
    rule: str
    decision: int
    ratio: float
    items: frozenset[str] = frozenset()
    abilities: frozenset[str] = frozenset()
    #: Abilities whose holder the rule says nothing of (Sheer Force for Life Orb).
    exempt: frozenset[str] = frozenset()

    def weight(self, item: str | None, ability: str | None) -> float:
        if ability is not None and ability in self.exempt:
            return 1.0
        if item is not None and item in self.items and ability not in ITEM_SUPPRESSING_ABILITIES:
            return self.ratio
        if ability is not None and ability in self.abilities:
            return self.ratio
        return 1.0

    def speaks_against(self, item: str | None, ability: str | None) -> bool:
        return self.weight(item, ability) != 1.0


def _base(reg: Regulation, raw: Any) -> str:  # noqa: ANN401
    sid = to_id(str(raw or ""))
    sp = reg.species.get(sid)
    if sp is not None and sp.is_mega and sp.changes_from:
        return to_id(sp.changes_from)
    return sid


@dataclass
class _Side:
    """One side of a decision's start position, as the record shows it."""

    #: base species -> the Pokemon's JSON, for the active ones.
    active: dict[str, dict[str, Any]]
    #: base species -> displayed HP per cent, for every Pokemon in the position.
    pct: dict[str, int]


def _side(reg: Regulation, pos: dict[str, Any] | None, s: int, floor_rule: bool) -> _Side | None:
    if not pos:
        return None
    sides = pos.get("sides") or []
    if len(sides) <= s:
        return None
    mons = sides[s].get("pokemon") or []
    active = {}
    for party in sides[s].get("active") or []:
        if isinstance(party, int) and 0 <= party < len(mons) and not mons[party].get("fainted"):
            mon = mons[party]
            active[_base(reg, mon.get("baseSpecies") or mon.get("species"))] = mon
    pct = {}
    for mon in mons:
        maxhp = int(mon.get("maxhp") or 0)
        hp = int(mon.get("hp") or 0)
        sid = _base(reg, mon.get("baseSpecies") or mon.get("species"))
        pct[sid] = displayed_percent(hp, maxhp, floor_rule=floor_rule) if maxhp > 0 else 0
    return _Side(active, pct)


def _volatiles(mon: dict[str, Any] | None) -> set[str]:
    return {to_id(str((v or {}).get("id") or "")) for v in (mon or {}).get("volatiles") or []}


def _nodes(decision: dict[str, Any]) -> list[tuple[int, dict[str, Any], list[dict[str, Any]]]]:
    """``(index, node, effects)`` of a decision's timeline; a top-level effect is its own."""
    out = []
    for i, node in enumerate(decision.get("timeline") or []):
        effects = node.get("effects") if "effects" in node else [node]
        out.append((i, node, list(effects or [])))
    return out


def soft_factors(  # noqa: C901, PLR0912, PLR0915 - one pass over the record
    record: dict[str, Any],
    reg: Regulation,
    n: int,
    cfg: Any,  # noqa: ANN401 - cts_belief.BeliefConfig
    observed: dict[str, dict[str, Any]],
    six: Sequence[str],
    trace: list[tuple[int, str, bool, str]] | None = None,
) -> dict[str, list[SoftFactor]]:
    """Per species of the opposing ``six``, the soft factors of ``record``'s first ``n``
    decisions under ``cfg`` (its ``negative`` rules, ``choice`` and ``clause``).

    ``trace`` (with ``cfg.choice != 1``) collects every chance the Choice rule had: per
    species that chose a move on the turn before in the same stay, (decision, species,
    whether it chose the same move, the move) -- the corpus counts that calibrate the ratio."""
    floor = float(cfg.negative_floor)
    rules = set(cfg.negative)
    out: dict[str, list[SoftFactor]] = {}
    six_set = set(six)
    floor_rule = uses_floor_display(reg)
    decisions = (record.get("decisions") or [])[:n]

    def add(sid: str, rule: str, d: int, ratio: float, items: Sequence[str] = (),
            abilities: Sequence[str] = (), exempt: Sequence[str] = ()) -> None:
        if sid not in six_set:
            return
        out.setdefault(sid, []).append(SoftFactor(
            sid, rule, d, ratio, frozenset(items), frozenset(abilities), frozenset(exempt)))

    # -- the Item Clause: an item another of the six has shown
    if cfg.clause and reg.meta.item_clause is not None:
        shown = {sid: to_id(str(o["item"])) for sid, o in observed.items()
                 if o.get("item") and sid in six_set}
        for sid in six:
            others = sorted({item for other, item in shown.items() if other != sid})
            if others and sid not in shown:
                add(sid, "clause", n, floor, items=others)

    if not rules and cfg.choice == 1.0:
        return out

    # The state carried across decisions.
    mega: set[str] = set()
    item_unsure: set[str] = set()
    #: Species whose item (ability) the game has shown in an earlier stretch: an item rule
    #: (an ability rule) says nothing more of them (a berry eaten turns ago is not held now).
    item_known: set[str] = set()
    ability_known: set[str] = set()
    entries_seen: set[str] = set()
    last_pct: dict[str, int] = {}
    magic_room = False
    ng_shown = False
    #: Per opposing species in its current stay: its last chosen move and the decision.
    stay_move: dict[str, tuple[str, int]] = {}

    # Positions: each decision's own, and the next one's (the state after the stretch).
    positions = [d.get("position") for d in decisions]
    next_pos: list[dict[str, Any] | None] = [None] * len(decisions)
    upcoming = None
    for k in range(len(decisions) - 1, -1, -1):
        next_pos[k] = upcoming
        if positions[k]:
            upcoming = positions[k]

    for d, decision in enumerate(decisions):
        pos = positions[d]
        nodes = _nodes(decision)
        opp = _side(reg, pos, 1, floor_rule)
        ally = _side(reg, pos, 0, floor_rule)
        after = _side(reg, next_pos[d], 1, floor_rule)
        field = (pos or {}).get("field") or {}
        if pos:
            magic_room = any(to_id(str(p.get("id") or "")) == "magicroom"
                             for p in field.get("pseudoWeather") or [])
            for sid, mon in opp.active.items():
                if mon.get("isMega"):
                    mega.add(sid)
                last_pct.setdefault(sid, opp.pct.get(sid, 100))
            for sid, pct in opp.pct.items():
                if sid in opp.active:
                    last_pct[sid] = pct
        # What this stretch shows: per opposing species, ability / item reveals, entries,
        # hp effects in order, faints; which moves were used; field changes.
        ability_shown: set[str] = set()
        item_shown: set[str] = set()
        entered: list[str] = []
        moves_used: set[str] = set()
        entrants = 0
        field_changed = False
        fainted: set[str] = set()
        for _i, node, effects in nodes:
            kind = node.get("kind")
            if kind == "switch":
                entrants += 1
                if node.get("side") == "opponent" and node.get("actor"):
                    entered.append(_base(reg, node["actor"]))
            if kind == "mega" and node.get("side") == "opponent" and node.get("actor"):
                mega.add(_base(reg, node["actor"]))
            if kind == "action" and node.get("move"):
                moves_used.add(to_id(str(node["move"])))
            for eff in effects:
                ek = eff.get("kind")
                if ek == "field":
                    field_changed = True
                tgt = _base(reg, eff.get("target")) if eff.get("target") else ""
                if ek == "ability" and to_id(str(eff.get("ability") or "")) == "neutralizinggas":
                    ng_shown = True
                if eff.get("side") != "opponent" or not tgt:
                    continue
                if ek == "ability":
                    ability_shown.add(tgt)
                elif ek == "item":
                    item_shown.add(tgt)
                elif ek == "faint":
                    fainted.add(tgt)
        # The unordered remainder of the same stretch (a decision with no position after it).
        if d + 1 < len(decisions) and not decisions[d + 1].get("position"):
            for _i, _node, effects in _nodes(decisions[d + 1]):
                for eff in effects:
                    if eff.get("side") == "opponent" and eff.get("target"):
                        tgt = _base(reg, eff["target"])
                        if eff.get("kind") == "item":
                            item_shown.add(tgt)
                        elif eff.get("kind") == "ability":
                            ability_shown.add(tgt)
        item_shown |= item_known
        item_known |= item_shown
        ability_shown |= ability_known
        ability_known |= ability_shown
        if not pos:
            continue
        magic_room = magic_room or "magicroom" in moves_used
        no_heal_move = bool(NO_HEAL_MOVES & moves_used)
        our_abilities = {to_id(str(m.get("ability") or "")) for m in ally.active.values()} if ally else set()
        leads = d == 0

        # ---- entry
        if "entry" in rules:
            came = list(entered)
            if leads:
                came += [sid for sid in opp.active if sid not in came]
            for sid in came:
                if sid in ability_shown or sid in mega or ng_shown or "neutralizinggas" in our_abilities:
                    entries_seen.add(sid)
                    continue
                against = set(ENTRY_ANNOUNCED)
                if sid in entries_seen:
                    against -= ONCE_A_BATTLE
                if leads:
                    if not field.get("weather"):
                        against |= set(ENTRY_WEATHER)
                    if not field.get("terrain"):
                        against |= set(ENTRY_TERRAIN)
                elif not field_changed and entrants == 1:
                    against |= {a for a, w in ENTRY_WEATHER.items() if field.get("weather") != w}
                    against |= {a for a, t in ENTRY_TERRAIN.items() if field.get("terrain") != t}
                add(sid, "entry", d, floor, abilities=sorted(against))
                entries_seen.add(sid)

        # ---- per-node item rules
        hp_seq: dict[str, list[int]] = {}
        for _i, node, effects in nodes:
            kind = node.get("kind")
            side = node.get("side")
            actor = _base(reg, node.get("actor")) if node.get("actor") else ""
            move = to_id(str(node.get("move") or ""))
            mv = reg.moves.get(move) if move else None
            opp_hp = [(k, _base(reg, e.get("target")), int(e["hpPercent"])) for k, e in enumerate(effects)
                      if e.get("kind") == "hp" and e.get("side") == "opponent" and e.get("target")
                      and "hpPercent" in e]
            for _k, tgt, pct in opp_hp:
                hp_seq.setdefault(tgt, []).append(pct)
            node_faint = {_base(reg, e.get("target")) for e in effects
                          if e.get("kind") == "faint" and e.get("side") == "opponent" and e.get("target")}
            # Sash: one hit of ours from full HP to a knock-out
            if ("sash" in rules and kind == "action" and side == "ally" and mv is not None
                    and mv.category != "Status" and not node.get("from")):
                raw = mv.raw
                attacker = (ally.active.get(actor) if ally else None) or {}
                attacker_ability = to_id(str(attacker.get("ability") or ""))
                multi = bool(raw.get("multihit")) or attacker_ability == "parentalbond"
                for tgt in sorted(node_faint):
                    mine = [pct for _k, t, pct in opp_hp if t == tgt]
                    tgt_mon = opp.active.get(tgt)
                    if (multi or len(mine) != 1 or mine[0] != 0 or last_pct.get(tgt) != 100
                            or tgt_mon is None or "substitute" in _volatiles(tgt_mon)):
                        continue
                    item_ok = not (magic_room or tgt in item_unsure or tgt in item_shown
                                   or NO_ITEM_VOLATILES & _volatiles(tgt_mon))
                    ignores = (to_id(str(attacker.get("ability") or "")) in IGNORES_ABILITIES
                               or move in IGNORING_MOVES or tgt in mega)
                    items = ["focussash"] if item_ok else []
                    abilities = ["sturdy"] if (tgt not in ability_shown and not ignores) else []
                    if items or abilities:
                        add(tgt, "sash", d, floor, items=items, abilities=abilities)
            # Life Orb: its damaging move hurt one of ours and it is alive after the action
            if ("lifeorb" in rules and kind == "action" and side == "opponent" and mv is not None
                    and mv.category != "Status" and not node.get("from") and actor
                    and actor not in item_unsure and actor not in item_shown and not magic_room):
                hurt = any(e.get("kind") == "hp" and e.get("side") == "ally" for e in effects)
                own = opp.active.get(actor)
                if (hurt and actor not in node_faint and own is not None
                        and not NO_ITEM_VOLATILES & _volatiles(own)):
                    add(actor, "lifeorb", d, floor, items=["lifeorb"], exempt=sorted(NO_RECOIL_ABILITIES))
            # Sitrus: a drop to 1-49% the holder survived
            if "sitrus" in rules and not magic_room and not no_heal_move and not (UNNERVE & our_abilities):
                for _k, tgt, pct in opp_hp:
                    mon = opp.active.get(tgt)
                    if (0 < pct <= 49 and tgt not in node_faint and tgt not in item_unsure
                            and tgt not in item_shown and mon is not None
                            and not (NO_ITEM_VOLATILES | NO_HEAL_VOLATILES) & _volatiles(mon)
                            and last_pct.get(tgt, 100) > 49):
                        add(tgt, "sitrus", d, floor, items=["sitrusberry"])
                        break
            # the item state after this node
            if kind == "action" and move:
                if side == "opponent" and move in USER_ITEM_MOVES and actor:
                    item_unsure.add(actor)
                if side == "ally" and move in TARGET_ITEM_MOVES:
                    target = node.get("target") if node.get("targetSide") == "opponent" else None
                    if target:
                        item_unsure.add(_base(reg, target))
                    else:
                        item_unsure.update(opp.active)
            for eff in effects:
                named = to_id(str(eff.get("ability") or ""))
                if eff.get("kind") == "ability" and named in ITEM_MOVING_ABILITIES:
                    item_unsure.update(opp.active)
            for _k, tgt, pct in opp_hp:
                last_pct[tgt] = pct
            for tgt in node_faint:
                last_pct[tgt] = 0

        # ---- Leftovers at the turn's end
        a_turn = bool(next_pos[d]) and int(next_pos[d].get("turn") or 0) == int(pos.get("turn") or 0) + 1
        if ("leftovers" in rules and after is not None and a_turn and not magic_room
                and not no_heal_move):
            for sid, mon in after.active.items():
                if sid in fainted or sid in item_unsure or sid in item_shown:
                    continue
                end = after.pct.get(sid, 100)
                seq = hp_seq.get(sid, [])
                start = opp.pct.get(sid) if sid in opp.active else None
                if start is None:
                    continue  # came in this stretch: its HP before is not read
                if not 0 < end < 100 or 100 in seq:
                    continue
                vol = _volatiles(mon) | _volatiles(opp.active.get(sid))
                if (NO_ITEM_VOLATILES | NO_HEAL_VOLATILES) & vol:
                    continue
                if start >= 100 and (LATE_HURT_VOLATILES & vol or mon.get("status") in LATE_HURT_STATUS
                                     or (opp.active.get(sid) or {}).get("status") in LATE_HURT_STATUS):
                    continue
                if sid in entered:
                    continue
                add(sid, "leftovers", d, floor, items=["leftovers"])

        # ---- Choice lock: the same move chosen on the next turn of one stay
        if cfg.choice != 1.0:
            turn = int(pos.get("turn") or 0)
            for sid in [s for s in stay_move if s not in opp.active or s in entered]:
                stay_move.pop(sid)
            chosen: dict[str, str] = {}
            for _i, node, _effects in nodes:
                if (node.get("kind") == "action" and node.get("side") == "opponent"
                        and node.get("actor") and node.get("move") and not node.get("from")):
                    chosen.setdefault(_base(reg, node["actor"]), to_id(str(node["move"])))
            for sid, move in chosen.items():
                prev = stay_move.get(sid)
                mon = opp.active.get(sid)
                chance = (prev is not None and prev[1] == turn - 1 and prev[0] not in CHOICE_SKIP_MOVES
                          and mon is not None and not CHOICE_SKIP_VOLATILES & _volatiles(mon)
                          and sid not in item_unsure and not magic_room)
                if chance and trace is not None and sid in six_set:
                    trace.append((d, sid, prev[0] == move, move))
                if chance and prev[0] == move:
                    add(sid, "choice", d, float(cfg.choice), items=sorted(CHOICE_ITEMS))
                stay_move[sid] = (move, turn)
            for sid in fainted:
                stay_move.pop(sid, None)
    return out


__all__ = ["ENTRY_ANNOUNCED", "SoftFactor", "soft_factors"]
