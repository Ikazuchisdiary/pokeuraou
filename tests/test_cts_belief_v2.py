"""The v2 CTS belief (`cts_belief.SeatBelief`, `cts_soft`) and the held-out CTS prior.

What these hold (a synthetic field and synthetic records; no ``data/``, no GPU):

- **the held-out prior** drops every field team whose six (species, item, ability) copies a
  pool team's, and keeps a team that differs in one item;
- **the belief spec** (`cts_belief.belief_config`): v2 is the default (explicit ``v1`` stays
  available), v2 turns every part on,
  each knob turns one part on or off, a spec it cannot read is refused;
- **the team-paste mixture** (`JointRead`): its marginals, joint probabilities and the worlds
  it hands the search are one distribution, worked by hand; the Item Clause zeroes a world
  of the product part that holds one item twice; a seen item leaves only the pasted teams
  that hold it and lifts the rest of their sets (the positive control: a field of copies);
  with no team to paste the read is v1's;
- **every soft rule fires on its case and keeps quiet on each guard** (synthetic records);
- **Choice**: the same move on the next turn of one stay scales the Choice items, and a
  different move, a switch, Encore or a skipped turn does not;
- **the time_match wiring**: ``cts_belief=`` parses, v2 is the default, an open-sheet
  condition's JSON is unchanged, and the flags are ``--cts``'s.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pokeuraou import cts_belief, ctsmatch, timematch
from pokeuraou.cts_soft import SoftFactor, soft_factors
from pokeuraou.position import Position
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import position_from_sets

from ._harness import load_tool
from .test_cts_match import _field
from .test_timematch import pool  # noqa: F401 - the fixture

# ------------------------------------------------------------------------------ held-out prior


def test_the_held_out_prior_drops_every_copy_of_a_pool_team(pool) -> None:  # noqa: ANN001, F811
    # Each team 5 times as it is, 3 times with other items. The pool's two teams are one six
    # in two orders: one copy key, ten copies.
    prior = _field(pool.reg, pool.teams)
    held, removed = ctsmatch.without_teams(prior, pool.teams[:1])
    assert removed == 10
    assert len(held.standings.teams) == len(prior.standings.teams) - 10 == 6
    key = ctsmatch.team_key(pool.teams[0].sets)
    assert all(ctsmatch.team_key(t.members) != key for t in held.standings.teams)
    # A copy with other moves and natures is still a copy; one other item is not.
    other_moves = [replace(s, moves=["protect"], nature="Bold") for s in pool.teams[0].sets]
    assert ctsmatch.team_key(other_moves) == key
    one_item = [replace(s, item="leftovers") if k == 5 else s for k, s in enumerate(pool.teams[0].sets)]
    if pool.teams[0].sets[5].item != "leftovers":
        assert ctsmatch.team_key(one_item) != key
    # Nothing to drop: the prior itself.
    again, none = ctsmatch.without_teams(held, pool.teams[:1])
    assert none == 0 and again is held


# ------------------------------------------------------------------------------ the spec


def test_the_belief_spec() -> None:
    default = cts_belief.belief_config(None)
    assert not default.is_v1 and default.name == "v2"
    v1 = cts_belief.belief_config("v1")
    assert v1.is_v1 and v1.name == "v1"
    v2 = cts_belief.belief_config("v2")
    assert not v2.is_v1 and v2.clause
    assert v2.joint == cts_belief.V2_JOINT and v2.negative == cts_belief.V2_NEGATIVE
    assert v2.choice == cts_belief.V2_CHOICE
    one = cts_belief.belief_config("v1+joint0.3+neg_sash+floor0.05+choice2.5")
    assert (one.joint, one.negative, one.negative_floor, one.choice) == (0.3, {"sash"}, 0.05, 2.5)
    assert not one.clause and not one.is_v1
    off = cts_belief.belief_config("v2+nojoint+noneg+nochoice+noclause")
    assert off.joint == 0.0 and not off.negative and off.choice == 1.0 and not off.clause
    assert cts_belief.belief_config("v1+neg").negative == frozenset(cts_belief.NEGATIVE_RULES)
    for bad in ("v3", "v1+joint1.5", "v1+neg_bogus", "v1+floor0", "v1+choice0", "v1+shared1",
                "v1+decay0", "v1+what", "v1+jointx"):
        with pytest.raises(ValueError):
            cts_belief.belief_config(bad)


# ------------------------------------------------------------------------------ the mixture

A1, A2, B1, B2 = ("a1",), ("a2",), ("b1",), ("b2",)


def _read(clause: bool = False) -> cts_belief.JointRead:
    """Paste mass 0.5: team 1 (0.75) pins a=A1, b=B1; team 2 (0.25) pins a=A2 only."""
    joint = cts_belief.JointRead(
        w=0.5, teams=[(0.75, {"a": A1, "b": B1}), (0.25, {"a": A2})],
        product={"a": {A1: 0.5, A2: 0.5}, "b": {B1: 0.2, B2: 0.8}}, clause=clause)
    joint.cluster_keys = {"a": [frozenset({A1}), frozenset({A2})], "b": [frozenset({B1}), frozenset({B2})]}
    joint.cluster_items = {"a": ["choicescarf", "leftovers"], "b": ["choicescarf", "focussash"]}
    return joint


#: P(a, b) worked by hand: (1 - w) * product + w * paste.
_BY_HAND = {(A1, B1): 0.5 * 0.1 + 0.5 * 0.75, (A1, B2): 0.5 * 0.4, (A2, B1): 0.5 * 0.1 + 0.5 * 0.25 * 0.2,
            (A2, B2): 0.5 * 0.4 + 0.5 * 0.25 * 0.8}


def test_the_mixture_is_one_distribution() -> None:
    joint = _read()
    assert math.isclose(sum(_BY_HAND.values()), 1.0)
    for (a, b), want in _BY_HAND.items():
        assert math.isclose(joint.prob({"a": frozenset({a}), "b": frozenset({b})}), want)
    for sid, keys in (("a", (A1, A2)), ("b", (B1, B2))):
        marginal = joint.marginal(sid)
        assert math.isclose(sum(marginal.values()), 1.0)
        for key in keys:
            want = sum(p for pair, p in _BY_HAND.items() if key in pair)
            assert math.isclose(marginal[key], want)
    # The worlds the search reads: the same numbers, the heaviest first, renormalised.
    dims = [("a", [SimpleNamespace(index=0), SimpleNamespace(index=1)]),
            ("b", [SimpleNamespace(index=0), SimpleNamespace(index=1)])]
    worlds = joint.combos(dims, 4)
    assert len(worlds) == 4 and math.isclose(sum(w for w, _ in worlds), 1.0)
    for w, mapping in worlds:
        pair = (sorted(joint.cluster_keys["a"][mapping["a"].index])[0],
                sorted(joint.cluster_keys["b"][mapping["b"].index])[0])
        assert math.isclose(w, _BY_HAND[pair])
    top2 = joint.combos(dims, 2)
    want = sorted(_BY_HAND.values(), reverse=True)[:2]
    assert [round(w, 12) for w, _ in top2] == [round(p / sum(want), 12) for p in want]


def test_the_item_clause_zeroes_a_product_world_that_holds_one_item_twice() -> None:
    dims = [("a", [SimpleNamespace(index=0), SimpleNamespace(index=1)]),
            ("b", [SimpleNamespace(index=0), SimpleNamespace(index=1)])]
    got = {(m["a"].index, m["b"].index): w for w, m in _read(clause=True).combos(dims, 4)}
    # (A1, B1) both hold a Choice Scarf: only the paste part (a real team) is left of it.
    raw = dict(_BY_HAND)
    raw[(A1, B1)] = 0.5 * 0.75
    total = sum(raw.values())
    assert math.isclose(got[(0, 0)], raw[(A1, B1)] / total)
    assert math.isclose(got[(1, 1)], raw[(A2, B2)] / total)


def _seat(pool, belief, opponent=None):  # noqa: ANN001, ANN202, F811
    settings = ctsmatch.CtsSettings(prior=_field(pool.reg, pool.teams), selection="d1")
    return ctsmatch.CtsSeat(pool.reg, 0, (opponent or pool.teams[0]).sets, settings, belief=belief)


def _true_item_share(beliefs, sets) -> float:  # noqa: ANN001
    """The mean probability the read gives each species' true item."""
    shares = []
    for s in sets:
        b = beliefs[to_id(s.species)]
        shares.append(sum(c.prob for c in b.candidates if c.sampled.item == s.item))
    return sum(shares) / len(shares)


def test_a_seen_item_leaves_the_teams_that_hold_it_and_lifts_their_other_sets(pool) -> None:  # noqa: ANN001, F811
    seats = {name: _seat(pool, name) for name in ("v1", "v1+joint0.5")}
    sets = pool.teams[0].sets
    shown = next(s for s in sets if not pool.reg.items[s.item].mega_stone)
    sid = to_id(shown.species)
    effect = {"kind": "item", "side": 1, "target": sid, "item": shown.item}
    seen = ctsmatch.Seen(nodes=[{"kind": "action", "side": 1, "actor": sid, "move": shown.moves[0],
                                 "effects": [effect]}])
    pos = position_from_sets(pool.reg, pool.teams[1].sets[:4], sets[:4])
    reads = {}
    for name, seat in seats.items():
        seat.observe(pos, seen)
        reads[name] = seat.beliefs()
    joint = seats["v1+joint0.5"].joint
    assert seats["v1"].joint is None and joint is not None and 0.5 < joint.w < 1.0
    held = [members[sid] for _wt, members in joint.teams if sid in members]
    assert held and all(key[1] == shown.item for key in held)
    rest = [s for s in sets if s is not shown]
    # The field holds 5 copies of the true team and 3 with other items: the paste reads the rest.
    assert _true_item_share(reads["v1+joint0.5"], rest) > _true_item_share(reads["v1"], rest) + 0.05


def test_with_no_team_to_paste_the_read_is_v1s(pool) -> None:  # noqa: ANN001, F811
    v1, lone = _seat(pool, "v1"), _seat(pool, "v1+joint0.5+shared7")
    a, b = v1.beliefs(), lone.beliefs()
    assert lone.joint is None
    for sid in a:
        assert [(c.sampled, c.prob) for c in a[sid].candidates] == \
            [(c.sampled, c.prob) for c in b[sid].candidates]


def test_v2s_parts_off_read_as_v1(pool) -> None:  # noqa: ANN001, F811
    a = _seat(pool, "v1").beliefs()
    b = _seat(pool, "v2+nojoint+noneg+nochoice+noclause").beliefs()
    for sid in a:
        assert [(c.sampled, round(c.prob, 12)) for c in a[sid].candidates] == \
            [(c.sampled, round(c.prob, 12)) for c in b[sid].candidates]


# ------------------------------------------------------------------------------ soft rules


def _mon(species: str, hp: int = 100, **extra) -> dict:  # noqa: ANN003
    return {"species": species, "baseSpecies": species, "hp": hp, "maxhp": 100, "fainted": hp == 0,
            "volatiles": [], "status": "", "isMega": False, "ability": "", **extra}


def _pos(turn: int, ours: list[dict], theirs: list[dict], **field) -> dict:  # noqa: ANN003
    return {"turn": turn, "field": {"weather": None, "terrain": None, "pseudoWeather": [], **field},
            "sides": [{"pokemon": ours, "active": [0, 1]}, {"pokemon": theirs, "active": [0, 1]}]}


def _hit(attacker: str, move: str, target: str, pct: int, *, faint: bool = False, side: str = "ally") -> dict:
    """``attacker`` (of ``side``) hits ``target`` (of the other side) down to ``pct``."""
    other = "opponent" if side == "ally" else "ally"
    effects = [{"kind": "hp", "side": other, "target": target,
                **({"hpPercent": pct} if other == "opponent" else {"hp": pct})}]
    if faint:
        effects.append({"kind": "faint", "side": other, "target": target})
    return {"kind": "action", "side": side, "actor": attacker, "move": move, "effects": effects}


OURS = ["garchomp", "rillaboom"]
THEIRS = ["incineroar", "amoonguss", "pelipper", "kingambit"]


def _factors(reg, decisions, spec: str = "v1+neg", **kw) -> dict:  # noqa: ANN001, ANN003
    cfg = cts_belief.belief_config(spec)
    return soft_factors({"decisions": decisions}, reg, len(decisions), cfg, {}, THEIRS, **kw)


def _rules(got: dict, sid: str) -> set[str]:
    return {f.rule for f in got.get(sid, [])}


def _opp(**hp) -> list[dict]:  # noqa: ANN003
    return [_mon(s, hp.get(s, 100)) for s in THEIRS]


def _us(**extra) -> list[dict]:  # noqa: ANN003
    return [_mon(OURS[0], **extra), _mon(OURS[1])]


def test_entry_speaks_against_the_announced_abilities(reg) -> None:  # noqa: ANN001
    lead = {"position": _pos(1, _us(), _opp()), "timeline": [{"kind": "residual", "effects": []}]}
    got = _factors(reg, [lead, {"position": _pos(1, _us(), _opp()), "timeline": []}])
    entry = [f for f in got["incineroar"] if f.rule == "entry"]
    assert entry and {"intimidate", "drizzle", "grassysurge"} <= entry[0].abilities
    assert entry[0].ratio == 0.02 and entry[0].speaks_against(None, "intimidate")
    assert not entry[0].speaks_against(None, "blaze")
    # Guards: an ability shown, a Mega, Neutralizing Gas, a weather already up.
    shown = {"position": _pos(1, _us(), _opp()), "timeline": [{"kind": "residual", "effects": [
        {"kind": "ability", "side": "opponent", "target": "incineroar", "ability": "intimidate"}]}]}
    assert "entry" not in _rules(_factors(reg, [shown]), "incineroar")
    theirs = _opp()
    theirs[0]["isMega"] = True
    mega = {"position": _pos(1, _us(), theirs), "timeline": []}
    assert "entry" not in _rules(_factors(reg, [mega]), "incineroar")
    gas = {"position": _pos(1, _us(ability="neutralizinggas"), _opp()), "timeline": []}
    assert not _factors(reg, [gas])
    rain = {"position": _pos(1, _us(), _opp(), weather="raindance"), "timeline": []}
    against = next(f for f in _factors(reg, [rain])["incineroar"] if f.rule == "entry").abilities
    assert "intimidate" in against and "drizzle" not in against and "electricsurge" in against


def test_a_mid_turn_entry_reads_weather_only_alone_and_unchanged(reg) -> None:  # noqa: ANN001
    def stretch(effects: list, *, entrants: int = 1) -> dict:
        nodes = [{"kind": "switch", "side": "opponent", "actor": "pelipper"}]
        if entrants > 1:
            nodes.append({"kind": "switch", "side": "ally", "actor": "garchomp"})
        nodes.append({"kind": "residual", "effects": effects})
        return {"position": _pos(2, _us(), _opp()), "timeline": nodes}

    lead = {"position": _pos(1, _us(), _opp()), "timeline": []}
    alone = _factors(reg, [lead, stretch([])])
    assert "drizzle" in next(f for f in alone["pelipper"] if f.rule == "entry").abilities
    for decisions in ([lead, stretch([{"kind": "field"}])], [lead, stretch([], entrants=2)]):
        against = next(f for f in _factors(reg, decisions)["pelipper"] if f.rule == "entry").abilities
        assert "drizzle" not in against and "intimidate" in against


def _two_turns(start: dict, end: dict, nodes: list, *, next_turn: int = 2, ours: list | None = None) -> list:
    return [{"position": _pos(1, ours or _us(), _opp(**start)), "timeline": nodes},
            {"position": _pos(next_turn, _us(), _opp(**end)), "timeline": []}]


def test_leftovers_is_a_hurt_holder_that_did_not_heal(reg) -> None:  # noqa: ANN001
    hit = [_hit("garchomp", "earthquake", "incineroar", 50)]
    got = _factors(reg, _two_turns({"incineroar": 80}, {"incineroar": 50}, hit), "v1+neg_leftovers")
    assert _rules(got, "incineroar") == {"leftovers"}
    assert got["incineroar"][0].speaks_against("leftovers", "blaze")
    assert not got["incineroar"][0].speaks_against("leftovers", "klutz")
    # Guards: the next position is in the same turn (a replacement), full HP at the end,
    # HP 100 shown in the stretch, poisoned from full, Heal Block, an item knocked off.
    assert not _factors(reg, _two_turns({"incineroar": 80}, {"incineroar": 50}, hit, next_turn=1),
                        "v1+neg_leftovers")
    assert not _factors(reg, _two_turns({"incineroar": 80}, {"incineroar": 100}, []), "v1+neg_leftovers")
    full = [_hit("garchomp", "earthquake", "incineroar", 100),
            _hit("garchomp", "earthquake", "incineroar", 60)]
    assert not _factors(reg, _two_turns({"incineroar": 100}, {"incineroar": 60}, full), "v1+neg_leftovers")
    poisoned = _two_turns({"incineroar": 100}, {"incineroar": 88}, [])
    poisoned[0]["position"]["sides"][1]["pokemon"][0]["status"] = "psn"
    assert not _factors(reg, poisoned, "v1+neg_leftovers")
    blocked = _two_turns({"incineroar": 80}, {"incineroar": 50}, hit)
    blocked[1]["position"]["sides"][1]["pokemon"][0]["volatiles"] = [{"id": "healblock"}]
    assert not _factors(reg, blocked, "v1+neg_leftovers")
    knocked = _two_turns({"incineroar": 80}, {"incineroar": 50},
                         [_hit("garchomp", "knockoff", "incineroar", 50)])
    knocked[0]["timeline"][0]["target"], knocked[0]["timeline"][0]["targetSide"] = "incineroar", "opponent"
    assert not _factors(reg, knocked, "v1+neg_leftovers")


def test_sitrus_is_a_drop_below_half_it_survived(reg) -> None:  # noqa: ANN001
    hit = [_hit("garchomp", "earthquake", "incineroar", 30)]
    got = _factors(reg, _two_turns({"incineroar": 80}, {"incineroar": 30}, hit), "v1+neg_sitrus")
    assert _rules(got, "incineroar") == {"sitrus"} and got["incineroar"][0].items == {"sitrusberry"}
    # Guards: it was below half already, it fainted, Unnerve on our side, Psychic Noise used.
    assert not _factors(reg, _two_turns({"incineroar": 40}, {"incineroar": 30}, hit), "v1+neg_sitrus")
    ko = [_hit("garchomp", "earthquake", "incineroar", 0, faint=True)]
    assert not _factors(reg, _two_turns({"incineroar": 80}, {"incineroar": 0}, ko), "v1+neg_sitrus")
    unnerve = _two_turns({"incineroar": 80}, {"incineroar": 30}, hit, ours=_us(ability="unnerve"))
    assert not _factors(reg, unnerve, "v1+neg_sitrus")
    noise = [{"kind": "action", "side": "ally", "actor": "rillaboom", "move": "psychicnoise",
              "effects": []}, *hit]
    assert not _factors(reg, _two_turns({"incineroar": 80}, {"incineroar": 30}, noise), "v1+neg_sitrus")
    # A berry eaten in an earlier stretch is not held now (the corpus audit's 72 false hits).
    eaten = {"kind": "action", "side": "ally", "actor": "garchomp", "move": "earthquake", "effects": [
        {"kind": "hp", "side": "opponent", "target": "incineroar", "hpPercent": 49},
        {"kind": "item", "side": "opponent", "target": "incineroar", "item": "sitrusberry", "consumed": True},
        {"kind": "hp", "side": "opponent", "target": "incineroar", "hpPercent": 74}]}
    later = [{"position": _pos(1, _us(), _opp()), "timeline": [eaten]},
             *_two_turns({"incineroar": 74}, {"incineroar": 30}, hit, next_turn=3)]
    later[1]["position"]["turn"] = 2
    assert not _factors(reg, later, "v1+neg_sitrus")
    assert _factors(reg, [{"position": _pos(1, _us(), _opp()), "timeline": []}, *later[1:]], "v1+neg_sitrus")


def test_sash_is_one_hit_from_full_to_a_knock_out(reg) -> None:  # noqa: ANN001
    ko = [_hit("garchomp", "earthquake", "incineroar", 0, faint=True)]
    got = _factors(reg, _two_turns({}, {"incineroar": 0}, ko), "v1+neg_sash")
    f = got["incineroar"][0]
    assert f.rule == "sash" and f.items == {"focussash"} and f.abilities == {"sturdy"}
    # A Mold Breaker attacker says nothing of Sturdy; a multi-hit move, a hit from 90%,
    # a Substitute and Magic Room say nothing at all.
    breaker = _factors(reg, _two_turns({}, {"incineroar": 0}, ko, ours=_us(ability="moldbreaker")),
                       "v1+neg_sash")["incineroar"][0]
    assert breaker.abilities == frozenset() and breaker.items == {"focussash"}
    multi = [_hit("garchomp", "scaleshot", "incineroar", 0, faint=True)]
    assert not _factors(reg, _two_turns({}, {"incineroar": 0}, multi), "v1+neg_sash")
    assert not _factors(reg, _two_turns({"incineroar": 90}, {"incineroar": 0}, ko), "v1+neg_sash")
    sub = _two_turns({}, {"incineroar": 0}, ko)
    sub[0]["position"]["sides"][1]["pokemon"][0]["volatiles"] = [{"id": "substitute"}]
    assert not _factors(reg, sub, "v1+neg_sash")
    room = _two_turns({}, {"incineroar": 0}, ko)
    room[0]["position"]["field"]["pseudoWeather"] = [{"id": "magicroom"}]
    got = _factors(reg, room, "v1+neg_sash")
    assert all(not f.items for f in got.get("incineroar", []))


def test_life_orb_is_a_hit_with_no_recoil(reg) -> None:  # noqa: ANN001
    hit = [_hit("incineroar", "flareblitz", "garchomp", 40, side="opponent")]
    got = _factors(reg, _two_turns({}, {}, hit), "v1+neg_lifeorb")
    f = got["incineroar"][0]
    assert f.rule == "lifeorb" and f.speaks_against("lifeorb", "blaze")
    assert not f.speaks_against("lifeorb", "sheerforce") and not f.speaks_against("lifeorb", "magicguard")
    # Guards: a status move, an item shown, a holder that fainted in the action.
    status = [{"kind": "action", "side": "opponent", "actor": "incineroar", "move": "partingshot",
               "effects": [{"kind": "hp", "side": "ally", "target": "garchomp", "hp": 40}]}]
    assert not _factors(reg, _two_turns({}, {}, status), "v1+neg_lifeorb")
    shown = [{**hit[0], "effects": [*hit[0]["effects"],
                                    {"kind": "item", "side": "opponent", "target": "incineroar",
                                     "item": "lifeorb"}]}]
    assert not _factors(reg, _two_turns({}, {}, shown), "v1+neg_lifeorb")
    faint = {"kind": "faint", "side": "opponent", "target": "incineroar"}
    fell = [{**hit[0], "effects": [*hit[0]["effects"], faint]}]
    assert not _factors(reg, _two_turns({}, {}, fell), "v1+neg_lifeorb")


def test_the_floor_never_zeroes_a_set() -> None:
    f = SoftFactor("x", "leftovers", 0, 0.02, items=frozenset({"leftovers"}))
    assert f.weight("leftovers", "blaze") == 0.02 > 0.0
    assert f.weight("sitrusberry", "blaze") == 1.0
    assert f.weight("leftovers", "klutz") == 1.0


# ------------------------------------------------------------------------------ Choice


def _uses(turn: int, move: str, *, actor: str = "incineroar", volatiles: list | None = None,
          entered: bool = False) -> dict:
    theirs = _opp()
    if volatiles:
        theirs[0]["volatiles"] = [{"id": v} for v in volatiles]
    nodes = [{"kind": "switch", "side": "opponent", "actor": actor}] if entered else []
    nodes.append({"kind": "action", "side": "opponent", "actor": actor, "move": move, "effects": []})
    return {"position": _pos(turn, _us(), theirs), "timeline": nodes}


def test_choice_is_the_same_move_on_the_next_turn_of_one_stay(reg) -> None:  # noqa: ANN001
    trace: list = []
    got = _factors(reg, [_uses(1, "flareblitz"), _uses(2, "flareblitz")], "v1+choice2.5", trace=trace)
    f = got["incineroar"][0]
    assert f.rule == "choice" and f.ratio == 2.5 and f.items == {"choiceband", "choicescarf", "choicespecs"}
    assert trace == [(1, "incineroar", True, "flareblitz")]
    # Not: another move, a skipped turn, a new stay, Encore; and nothing with choice off.
    trace = []
    assert not _factors(reg, [_uses(1, "flareblitz"), _uses(2, "knockoff")], "v1+choice2.5", trace=trace)
    assert trace == [(1, "incineroar", False, "knockoff")]
    assert not _factors(reg, [_uses(1, "flareblitz"), _uses(3, "flareblitz")], "v1+choice2.5")
    assert not _factors(reg, [_uses(1, "flareblitz"), _uses(2, "flareblitz", entered=True)], "v1+choice2.5")
    assert not _factors(reg, [_uses(1, "flareblitz"), _uses(2, "flareblitz", volatiles=["encore"])],
                        "v1+choice2.5")
    assert not _factors(reg, [_uses(1, "flareblitz"), _uses(2, "flareblitz")], "v1")


def test_soft_factors_reweigh_the_posterior_and_its_evidence(pool) -> None:  # noqa: ANN001, F811
    seat = _seat(pool, "v1")
    sid = to_id(pool.teams[0].sets[0].species)
    post = seat.beliefs()[sid].posterior
    items = {one.candidate.item for one in post.sets}
    item = sorted(i for i in items if i)[0]
    f = SoftFactor(sid, "leftovers", 0, 0.02, items=frozenset({item}))
    got = cts_belief.apply_factors(post, [f])
    assert math.isclose(sum(one.prob for one in got.sets), 1.0)
    hit = sum(one.prob for one in post.sets if one.candidate.item == item)
    assert math.isclose(got.evidence, post.evidence * (1.0 - hit + 0.02 * hit))
    assert all(one.prob > 0.0 for one in got.sets if one.candidate.item == item)


# ------------------------------------------------------------------------------ wiring


def test_the_belief_is_a_cts_conditions_and_v1_by_default(pool) -> None:  # noqa: ANN001, F811
    plain = timematch.parse_condition("a:seconds=1")
    assert plain.cts_belief is None and "cts_belief" not in plain.to_json()
    v2 = timematch.parse_condition(ctsmatch.arm_spec("a:seconds=1,clock=count,cts_belief=v2+joint0.3"))
    assert v2.cts_belief == "v2+joint0.3" and v2.to_json()["cts_belief"] == "v2+joint0.3"
    with pytest.raises(ValueError):
        timematch.parse_condition("a:seconds=1,cts_belief=v9")
    seat = _seat(pool, None)
    assert not seat.belief.is_v1 and seat.diagnostics()["belief"] == "v2"
    v1_seat = _seat(pool, "v1")
    assert v1_seat.belief.is_v1 and v1_seat.diagnostics()["belief"] == "v1"
    seat.beliefs()
    assert seat.joint is not None
    v1_seat.beliefs()
    assert v1_seat.joint is None
    time_match = load_tool("time_match")
    base = ["--arm", "a:seconds=1", "--arm", "b:seconds=1", "--out", "x", "--pairs", "1"]
    for bad in (["--cts-exclude-pool"], ["--cts-log"], ["--arm", "c:seconds=1,cts_belief=v2"]):
        with pytest.raises(SystemExit):
            time_match.parse_args([*base, *bad])
    closed = time_match.parse_args([*base[:2], "--arm", "b:seconds=1,cts_belief=v2", *base[4:], "--cts",
                                    "--cts-exclude-pool", "--cts-log"])
    assert closed.cts_exclude_pool and closed.cts_log


def test_a_position_round_trips_for_the_replay(pool) -> None:  # noqa: ANN001, F811
    pos = position_from_sets(pool.reg, pool.teams[1].sets[:4], pool.teams[0].sets[:4])
    seen = ctsmatch.Seen(nodes=[{"kind": "action", "side": 1, "actor": "x", "move": "protect",
                                 "effects": []}])
    log = ctsmatch.CtsLog()
    log.observe(pos, seen)
    log.observe(pos, seen)
    log.worlds(0, pos, "none")
    out = log.to_json()
    assert len(out["positions"]) == 1
    assert [e["kind"] for e in out["events"]] == ["observe", "observe", "worlds"]
    again = Position.from_json(out["positions"][0])
    assert again.to_json() == pos.to_json()
    assert ctsmatch.seen_from_json(ctsmatch.seen_to_json(seen)) == seen
