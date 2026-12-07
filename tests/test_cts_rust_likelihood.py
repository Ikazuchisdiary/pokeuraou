"""Phase B-2A: speed and damage evidence on a hidden CTS set, scored by the Rust engine.

Every fixture is synthetic (no ``data/``): a small field and pool built in memory, positions
from `selfplay._opening` (no switch-in abilities, so nothing on the field unless a test puts
it there). The engine binary is required, as for every production road.

- **who moved first** moves the read toward Choice Scarf and the fast archetype; Trick Room
  turns that round, and the side's Tailwind is read through the engine's own Speed.
- **a special hit taken** moves it toward Assault Vest and the bulky archetype; **a hit dealt**
  toward Choice Specs / Choice Band.
- **the floor** keeps every set alive: an observation nothing explains changes nothing, and
  one that rules a set out leaves it at ``eps`` of its odds.
- **ambiguous turns are skipped**: priority settles an order before Speed (no shift), an item
  that may have been moved, a fixed-damage move, a Focus Sash cap.
- **the summary** (`cts_belief_summary`) is plain, deterministic, non-empty JSON.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from pokeuraou import cts_belief, cts_likelihood
from pokeuraou.cts_likelihood import DamageObservation, SpeedObservation, extract_match_evidence
from pokeuraou.priors import SampledSet
from pokeuraou.rankedentry import (
    DAMAGE_EPS,
    REG_MD,
    FieldPrior,
    JointCandidate,
    joint_posterior,
)
from pokeuraou.regulation import STAT_IDS, load_regulation, regulation_dir
from pokeuraou.selfplay import _opening
from pokeuraou.standings import Standings, TeamMember, TournamentTeam


@pytest.fixture(scope="module")
def md():  # noqa: ANN201
    if not (regulation_dir() / f"{REG_MD}.json").exists():
        pytest.skip("Reg M-D regulation dump missing")
    return load_regulation(REG_MD)


def _set(species: str, item: str | None, ability: str, nature: str, sp: tuple[int, ...],
         moves: list[str]) -> SampledSet:
    return SampledSet(species=species, ability=ability, item=item, nature=nature,
                      sp=dict(zip(STAT_IDS, sp, strict=True)), moves=moves)


BULKY_RILLA = (32, 32, 0, 0, 2, 0)
FAST_RILLA = (2, 32, 0, 0, 0, 32)
BULKY_TRAN = (32, 0, 0, 2, 32, 0)
FAST_TRAN = (2, 0, 0, 32, 0, 32)
FOE_SIX = ["heatran", "rillaboom", "incineroar", "tatsugiri", "dondozo", "whimsicott"]


def _member(species: str, item: str, ability: str, nature: str, moves: tuple[str, ...]) -> TeamMember:
    return TeamMember(species=species, ability=ability, item=item, nature=nature, moves=moves)


@pytest.fixture(scope="module")
def prior(md):  # noqa: ANN001, ANN201
    """Rillaboom: Miracle Seed 6, Choice Scarf 2, Choice Band 2 (all Adamant). Heatran: Assault
    Vest 5, Life Orb 3, Choice Specs 2 (all Modest). Spreads: a bulky and a fast one each."""
    rilla = ("woodhammer", "grassyglide", "fakeout", "protect")
    rilla_choice = ("woodhammer", "grassyglide", "uturn", "highhorsepower")
    tran = ("heatwave", "earthpower", "flashcannon", "protect")
    tran_av = ("heatwave", "earthpower", "flashcannon", "eruption")
    rows = (
        [("rillaboom", "miracleseed", "grassysurge", "Adamant", rilla)] * 6
        + [("rillaboom", "choicescarf", "grassysurge", "Adamant", rilla_choice)] * 2
        + [("rillaboom", "choiceband", "grassysurge", "Adamant", rilla_choice)] * 2
        + [("heatran", "assaultvest", "flashfire", "Modest", tran_av)] * 5
        + [("heatran", "lifeorb", "flashfire", "Modest", tran)] * 3
        + [("heatran", "choicespecs", "flashfire", "Modest", tran_av)] * 2
    )
    standings = Standings(
        event="Synthetic", event_format=REG_MD, player_count=len(rows),
        teams=[TournamentTeam(player=f"p{i}", place=i, country="", wins=0, losses=0, made_cut=False,
                              phase_two=False, members=(_member(*row),)) for i, row in enumerate(rows)],
    )
    spreads = (
        [("rillaboom", "Adamant", BULKY_RILLA)] * 3 + [("rillaboom", "Adamant", FAST_RILLA)] * 3
        + [("heatran", "Modest", BULKY_TRAN)] * 3 + [("heatran", "Modest", FAST_TRAN)] * 3
    )
    return FieldPrior(md, standings, None, spread_sets=spreads)


def _position(md, ours: list[SampledSet], theirs: list[SampledSet], *,  # noqa: ANN001
              pseudo: tuple[str, ...] = (), their_side: tuple[str, ...] = (),
              terrain: str | None = None) -> dict[str, Any]:
    pos = _opening(md, ours, theirs).to_json()
    pos["field"]["pseudoWeather"] = [{"id": p, "duration": 5} for p in pseudo]
    pos["field"]["terrain"] = terrain
    pos["sides"][1]["sideConditions"] = [{"id": c, "duration": 4} for c in their_side]
    return pos


GARCHOMP_JOLLY = _set("garchomp", "lifeorb", "roughskin", "Jolly", (2, 32, 0, 0, 0, 32),
                      ["earthquake", "dragonclaw", "protect", "rockslide"])
GARCHOMP_SPECIAL = _set("garchomp", "lifeorb", "roughskin", "Modest", (2, 0, 0, 32, 0, 32),
                        ["earthpower", "dracometeor", "protect", "earthquake"])
INCINEROAR = _set("incineroar", "sitrusberry", "intimidate", "Careful", (32, 0, 2, 0, 32, 0),
                  ["fakeout", "flareblitz", "knockoff", "partingshot"])
RILLA = _set("rillaboom", "miracleseed", "grassysurge", "Adamant", BULKY_RILLA,
             ["woodhammer", "grassyglide", "fakeout", "protect"])
TRAN = _set("heatran", "assaultvest", "flashfire", "Modest", BULKY_TRAN,
            ["heatwave", "earthpower", "flashcannon", "eruption"])


def _belief(md, prior, species: str, evidence: list[Any] | None = None):  # noqa: ANN001, ANN202
    return cts_belief.build_species_belief(md, prior, species, FOE_SIX, evidence=evidence)


def _items(belief: Any) -> dict[str, float]:  # noqa: ANN401
    return {row["id"]: row["prob"] for row in belief.item_probs}


def _sp(belief: Any) -> dict[str, float]:  # noqa: ANN401
    return {row["label"]: row["prob"] for row in belief.sp_probs}


def _speed(pos: dict[str, Any], first: tuple[int, int], second: tuple[int, int], moves: tuple[str, str],
           unknown_party: int = 0) -> SpeedObservation:
    return SpeedObservation(turn=0, species="rillaboom", unknown=(1, unknown_party), first=first,
                            second=second, first_move=moves[0], second_move=moves[1], position=pos,
                            label="test order")


# ----------------------------------------------------------------------------- speed


def test_outspeeding_moves_the_read_to_scarf_and_fast(md, prior) -> None:  # noqa: ANN001
    # Rillaboom (base 85) moved before a Jolly 32-Speed Garchomp (169): only a Scarf does that.
    pos = _position(md, [GARCHOMP_JOLLY, INCINEROAR], [RILLA, TRAN])
    before = _belief(md, prior, "rillaboom")
    after = _belief(md, prior, "rillaboom", [_speed(pos, (1, 0), (0, 0), ("woodhammer", "earthquake"))])
    assert after.evidence and after.evidence[0]["applied"] and after.evidence[0]["informative"]
    assert _items(before)["choicescarf"] < 0.25
    assert _items(after)["choicescarf"] > 0.9
    # A Scarf with no Speed (157) still loses to 169: the joint read is Scarf + fast.
    assert (after.joint[0]["item"], after.joint[0]["spLabel"]) == ("choicescarf", "fast")
    assert _sp(after)["fast"] > 0.9
    scarf = next(c for c in after.candidates if c.sampled.item == "choicescarf")
    assert scarf.sampled.sp["spe"] == 32 and scarf.spreads[0]["label"] == "fast"


def test_trick_room_turns_the_order_round(md, prior) -> None:  # noqa: ANN001
    # Under Trick Room moving first means slower: only a Scarf + fast Rillaboom (205) is
    # faster than Garchomp (169), so that one joint read is the one ruled out.
    pos = _position(md, [GARCHOMP_JOLLY, INCINEROAR], [RILLA, TRAN], pseudo=("trickroom",))
    before = _belief(md, prior, "rillaboom")
    after = _belief(md, prior, "rillaboom", [_speed(pos, (1, 0), (0, 0), ("woodhammer", "earthquake"))])
    assert _items(after)["choicescarf"] < _items(before)["choicescarf"]
    scarf_fast = next(r for r in after.joint if r["item"] == "choicescarf" and r["spLabel"] == "fast")
    assert scarf_fast["prob"] < 0.01


def test_their_tailwind_is_read_through_the_engine(md, prior) -> None:  # noqa: ANN001
    # Their Tailwind doubles Rillaboom; a Scarf Garchomp is 253. Moving first needs Speed:
    # Miracle Seed + bulky (210) cannot, Miracle Seed + fast (274) can.
    scarf_chomp = _set("garchomp", "choicescarf", "roughskin", "Jolly", (2, 32, 0, 0, 0, 32),
                       ["earthquake", "dragonclaw", "protect", "rockslide"])
    pos = _position(md, [scarf_chomp, INCINEROAR], [RILLA, TRAN], their_side=("tailwind",))
    before = _belief(md, prior, "rillaboom")
    after = _belief(md, prior, "rillaboom", [_speed(pos, (1, 0), (0, 0), ("woodhammer", "earthquake"))])
    assert not before.sp_probs and _sp(after)["fast"] > 0.7  # from the pool's 50/50
    seed = next(c for c in after.candidates if c.sampled.item == "miracleseed")
    assert seed.spreads[0]["label"] == "fast"
    assert seed.sampled.sp["spe"] == 32  # the sheet's spread follows the read


def test_priority_settles_the_order_before_speed(md, prior) -> None:  # noqa: ANN001
    # Grassy Glide in Grassy Terrain is +1: the order says nothing of Speed.
    pos = _position(md, [GARCHOMP_JOLLY, INCINEROAR], [RILLA, TRAN], terrain="grassyterrain")
    before = _belief(md, prior, "rillaboom")
    after = _belief(md, prior, "rillaboom", [_speed(pos, (1, 0), (0, 0), ("grassyglide", "earthquake"))])
    assert after.evidence[0]["applied"] and not after.evidence[0]["informative"]
    assert _items(after).keys() == _items(before).keys()
    assert all(abs(_items(after)[k] - _items(before)[k]) < 2e-3 for k in _items(before))


# ----------------------------------------------------------------------------- damage


def _modal_pct(md, pos: dict[str, Any], move: str, cand: JointCandidate) -> int:  # noqa: ANN001
    """The per cent after the hit that ``cand`` makes likeliest (the engine's answer)."""
    obs = [DamageObservation(turn=0, species="heatran", unknown=(1, 0), attacker=(0, 0),
                             defender=(1, 0), move=move, position=pos, crit=False,
                             pct_before=100, pct_after=p) for p in range(101)]
    scored = cts_likelihood.score(md, obs, [cand])
    return int(np.nanargmax(scored.raw[:, 0]))


def test_a_special_hit_taken_moves_the_read_to_assault_vest_and_bulk(md, prior) -> None:  # noqa: ANN001
    pos = _position(md, [GARCHOMP_SPECIAL, INCINEROAR], [TRAN, RILLA])
    av_bulky = JointCandidate("assaultvest", "flashfire", "Modest", BULKY_TRAN, "bulky", 1.0)
    pct = _modal_pct(md, pos, "dracometeor", av_bulky)
    obs = DamageObservation(turn=0, species="heatran", unknown=(1, 0), attacker=(0, 0), defender=(1, 0),
                            move="dracometeor", position=pos, crit=None, pct_before=100, pct_after=pct,
                            label="draco")
    before = _belief(md, prior, "heatran")
    after = _belief(md, prior, "heatran", [obs])
    assert _items(after)["assaultvest"] > _items(before)["assaultvest"] + 0.2
    assert _sp(after)["bulky"] > 0.9


def test_a_hit_dealt_moves_the_read_to_specs_and_band(md, prior) -> None:  # noqa: ANN001
    pos = _position(md, [GARCHOMP_SPECIAL, INCINEROAR], [TRAN, RILLA])
    # Heatran's Flash Cannon took 48 of Incineroar's 202: only Choice Specs reaches it.
    obs = DamageObservation(turn=0, species="heatran", unknown=(1, 0), attacker=(1, 0), defender=(0, 1),
                            move="flashcannon", position=pos, crit=False, dealt=48, label="cannon")
    before = _belief(md, prior, "heatran")
    after = _belief(md, prior, "heatran", [obs])
    # 3 of Specs + fast's 16 rolls give 48; under the noise model 48 is 1 of 203 outcomes,
    # so its odds rise by (0.02 / 203 + 0.98 * 3 / 16) / (0.02 / 203), about 1900x.
    assert _items(before)["choicespecs"] < 0.3
    assert _items(after)["choicespecs"] > 0.99
    assert _sp(after)["fast"] > 0.99
    # Rillaboom's Wood Hammer: the Band's top roll is past what a Miracle Seed can roll.
    pos = _position(md, [GARCHOMP_SPECIAL, INCINEROAR], [RILLA, TRAN])
    band = JointCandidate("choiceband", "grassysurge", "Adamant", BULKY_RILLA, "bulky", 1.0)
    rolls = [DamageObservation(turn=0, species="rillaboom", unknown=(1, 0), attacker=(1, 0),
                               defender=(0, 1), move="woodhammer", position=pos, crit=False, dealt=d)
             for d in range(203)]
    top = max(d for d in range(203) if cts_likelihood.score(md, rolls[d:d + 1], [band]).raw[0, 0] > 0)
    hit = DamageObservation(turn=0, species="rillaboom", unknown=(1, 0), attacker=(1, 0), defender=(0, 1),
                            move="woodhammer", position=pos, crit=False, dealt=top, label="hammer")
    before = _belief(md, prior, "rillaboom")
    after = _belief(md, prior, "rillaboom", [hit])
    assert _items(after)["choiceband"] > 2 * _items(before)["choiceband"]
    assert _items(after).get("miracleseed", 0.0) < _items(before)["miracleseed"]


# ----------------------------------------------------------------------------- the floor


def test_the_floor_never_collapses_the_read(md, prior) -> None:  # noqa: ANN001
    pos = _position(md, [GARCHOMP_SPECIAL, INCINEROAR], [TRAN, RILLA])
    # 150 HP from a resisted Flash Cannon: no candidate rolls it.
    impossible = DamageObservation(turn=0, species="heatran", unknown=(1, 0), attacker=(1, 0),
                                   defender=(0, 1), move="flashcannon", position=pos, crit=False,
                                   dealt=150, label="impossible")
    before = _belief(md, prior, "heatran")
    after = _belief(md, prior, "heatran", [impossible])
    assert after.evidence[0]["likelihood"] == [0.0, 0.0]
    assert _items(after).keys() == _items(before).keys()
    assert all(abs(_items(after)[k] - _items(before)[k]) < 2e-3 for k in _items(before))
    assert abs(sum(c.prob for c in after.candidates) + after.other_prob - 1.0) < 1e-9
    # One observation that rules a set out leaves it at eps of its odds, never at 0.
    post = prior.belief("heatran", FOE_SIX).posterior()
    keyed = [JointCandidate(s.candidate.item, s.candidate.ability, s.candidate.nature, BULKY_TRAN,
                            "bulky", 1.0) for s in post.sets]
    raw = np.array([[1.0 if j.item == "choicespecs" else 0.0 for j in keyed]])
    out = joint_posterior(post, keyed, raw, [DAMAGE_EPS])
    p_before = {s.candidate.item: 0.0 for s in post.sets}
    for s in post.sets:
        p_before[s.candidate.item] += s.prob
    p_after = {k: 0.0 for k in p_before}
    for s in out.posterior.sets:
        p_after[s.candidate.item] += s.prob
    assert all(v > 0.0 for v in p_after.values())
    odds_before = p_before["assaultvest"] / p_before["choicespecs"]
    odds_after = p_after["assaultvest"] / p_after["choicespecs"]
    assert odds_after == pytest.approx(odds_before * DAMAGE_EPS, rel=1e-9)


# ----------------------------------------------------------------------------- the record


def _action(side: str, actor: str, move: str, effects: list[dict[str, Any]] | None = None,
            **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"kind": "action", "side": side, "actor": actor, "move": move, "effects": effects or [], **extra}


def _hp(side: str, target: str, **values: int) -> dict[str, Any]:
    return {"kind": "hp", "side": side, "target": target, **values}


def _match(md, turns: list[list[dict[str, Any]]], pos: dict[str, Any] | None = None) -> dict[str, Any]:  # noqa: ANN001
    pos = pos or _position(md, [GARCHOMP_JOLLY, INCINEROAR], [RILLA, TRAN])
    return {
        "format": "cts",
        "foeSix": FOE_SIX,
        "decisions": [{"position": pos, "timeline": tl} for tl in [*turns, []]],
    }


def test_the_record_gives_orders_and_hits(md) -> None:  # noqa: ANN001
    match = _match(md, [[
        _action("opponent", "rillaboom", "woodhammer", [_hp("ally", "garchomp", hp=60, maxhp=183)]),
        _action("ally", "garchomp", "earthquake", [_hp("opponent", "rillaboom", hpPercent=70),
                                                   _hp("opponent", "heatran", hpPercent=90)]),
    ]])
    seen, skipped = extract_match_evidence(match, md, 1)
    kinds = sorted((o.kind, o.species) for obs in seen.values() for o in obs)
    assert kinds == [("damage", "heatran"), ("damage", "rillaboom"), ("damage", "rillaboom"),
                     ("speed", "rillaboom")]
    hit = next(o for o in seen["rillaboom"] if o.kind == "damage" and o.attacker[0] == 1)
    garchomp = match["decisions"][0]["position"]["sides"][0]["pokemon"][0]
    assert hit.dealt == garchomp["hp"] - 60 and hit.hp_before == garchomp["hp"]
    taken = next(o for o in seen["rillaboom"] if o.kind == "damage" and o.attacker[0] == 0)
    assert (taken.pct_before, taken.pct_after, taken.spread) == (100, 70, True)
    assert not skipped
    # Strictly causal: turn 1's events are not read at turn 1.
    assert extract_match_evidence(match, md, 0) == ({}, [])


@pytest.mark.parametrize(
    ("turns", "kind", "reason"),
    [
        # Knock Off on Rillaboom: its item may be gone, so turn 2's order is not read.
        ([[_action("ally", "incineroar", "knockoff", targetSide="opponent", target="rillaboom")],
          [_action("opponent", "rillaboom", "woodhammer"), _action("ally", "garchomp", "earthquake")]],
         "speed", "item may have been moved"),
        # Seismic Toss is fixed damage.
        ([[_action("ally", "garchomp", "seismictoss", [_hp("opponent", "rillaboom", hpPercent=70)])]],
         "damage", "fixed damage"),
        # A Focus Sash capped the hit: the HP left is not the roll.
        ([[_action("ally", "garchomp", "earthquake", [
            _hp("opponent", "rillaboom", hpPercent=1),
            {"kind": "item", "side": "opponent", "target": "rillaboom", "item": "Focus Sash",
             "consumed": True},
        ])]], "damage", "an item, ability, Endure or Protect changed the hit"),
        # After You rearranges the order of whatever follows it.
        ([[_action("opponent", "heatran", "afteryou"), _action("ally", "incineroar", "fakeout"),
           _action("opponent", "rillaboom", "woodhammer"), _action("ally", "garchomp", "earthquake")]],
         "speed", "the order was rearranged earlier in the turn"),
        # A Speed drop earlier in the turn.
        ([[_action("ally", "incineroar", "fakeout", [
            {"kind": "stat-change", "side": "opponent", "target": "rillaboom", "changes": {"spe": -1}}]),
           _action("opponent", "rillaboom", "woodhammer"), _action("ally", "garchomp", "earthquake")]],
         "speed", "Speed may have changed earlier in the turn"),
    ],
)
def test_ambiguous_turns_are_skipped(md, turns, kind, reason) -> None:  # noqa: ANN001
    seen, skipped = extract_match_evidence(_match(md, turns), md, len(turns))
    assert any(s["kind"] == kind and s["reason"] == reason and s["species"] == "rillaboom"
               for s in skipped), skipped
    if kind == "damage":
        assert not any(o.kind == "damage" for o in seen.get("rillaboom", []))


def test_the_summary_is_plain_deterministic_json(md, prior) -> None:  # noqa: ANN001
    match = _match(md, [[
        _action("opponent", "rillaboom", "woodhammer"),
        _action("ally", "garchomp", "earthquake"),
        _action("ally", "incineroar", "seismictoss", [_hp("opponent", "heatran", hpPercent=70)]),
    ]])
    beliefs = cts_belief.build_match_cts_belief(match, md, 1, prior=prior)
    summary = cts_belief.cts_belief_summary(beliefs)
    text = json.dumps(summary, sort_keys=False, ensure_ascii=False)
    rebuilt = cts_belief.build_match_cts_belief(match, md, 1, prior=prior)
    again = json.dumps(cts_belief.cts_belief_summary(rebuilt), sort_keys=False, ensure_ascii=False)
    assert text == again
    assert summary["schema"] == "pokeuraou-cts-belief-v1"
    rilla = summary["species"]["rillaboom"]
    assert set(rilla) == {"items", "abilities", "moves", "spArchetypes", "ruledOutItems",
                          "ruledOutAbilities", "joint", "evidence"}
    # Rillaboom moved before Garchomp and before Incineroar: two orders.
    assert rilla["evidence"]["speed"] == 2 and rilla["items"][0]["id"] == "choicescarf"
    assert {row["label"] for row in rilla["spArchetypes"]} >= {"fast", "bulky"}
    assert summary["species"]["heatran"]["evidence"]["skippedItems"][0]["reason"] == "fixed damage"
    first = rilla["joint"][0]
    assert set(first) == {"item", "ability", "nature", "spLabel", "sp", "prob"}
    # The worlds built from the beliefs carry the evidence too.
    from pokeuraou.position import Position
    from pokeuraou.teams import Roster

    pos = Position.from_json(match["decisions"][1]["position"])
    roster = Roster(id="t", name="t", reg=md, sets=[RILLA, TRAN], shown_stats=[None, None],
                    source={"kind": "test"})
    worlds = cts_belief.build_cts_worlds(md, pos, roster, beliefs)
    with_worlds = cts_belief.cts_belief_summary(beliefs, worlds)
    assert with_worlds["worlds"] and abs(sum(w["weight"] for w in with_worlds["worlds"]) - 1.0) < 1e-3
    assert with_worlds["worlds"][0]["sets"]["rillaboom"]["item"] == "choicescarf"
    json.dumps(with_worlds)
    # A refreshed record carries the summary beside its per-species beliefs.
    refreshed = cts_belief.apply_cts_override_to_match(match, md, "rillaboom", None)
    assert refreshed["ctsBeliefSummary"]["schema"] == "pokeuraou-cts-belief-v1"
    assert set(refreshed["ctsBeliefSummary"]["species"]) == set(refreshed["ctsBelief"])


def test_review_fixes_percent_seed_spread_faint_and_guards(md, prior) -> None:  # noqa: ANN001
    """Regression checks for Phase B-2A review findings."""
    from pokeuraou import live_capture
    from pokeuraou.rankedentry import joint_candidates, joint_posterior

    # SF8: live_capture preserves ctsBeliefSummary across rebuilds.
    assert "ctsBeliefSummary" in live_capture._MATCH_CTS_KEYS  # noqa: SLF001

    # M2: boardDisplay hpPercent avoids round(M*p/100) floor off-by-one (M=157, 71% -> 111 HP -> 70%).
    match = _match(md, [[
        _action("ally", "garchomp", "dracometeor", [_hp("opponent", "heatran", hpPercent=40)]),
    ]])
    match["decisions"][0]["position"]["sides"][1]["pokemon"][1]["maxhp"] = 157
    match["decisions"][0]["position"]["sides"][1]["pokemon"][1]["hp"] = 111
    match["decisions"][0]["boardDisplay"] = {
        "slots": {"opp1": {"species": "Heatran", "hpPercent": 71}}, "field": [],
    }
    seen, _ = extract_match_evidence(match, md, 1)
    dmg = [o for o in seen["heatran"] if o.kind == "damage"]
    assert len(dmg) == 1 and dmg[0].pct_before == 71 and dmg[0].pct_after == 40

    # M3: spread move after earlier faint in same turn is no longer 0.75x spread.
    match_faint = _match(md, [[
        _action("ally", "incineroar", "fakeout", [
            _hp("opponent", "rillaboom", hpPercent=0),
            {"kind": "faint", "side": "opponent", "target": "rillaboom"},
        ]),
        _action("ally", "garchomp", "rockslide", [_hp("opponent", "heatran", hpPercent=70)]),
    ]])
    seen_f, _ = extract_match_evidence(match_faint, md, 1)
    rs = [o for o in seen_f["heatran"] if o.kind == "damage"]
    assert len(rs) == 1 and rs[0].spread is False

    # SF4: second action by same Pokemon in a turn does not create a reverse speed pair.
    match_copy = _match(md, [[
        _action("opponent", "rillaboom", "woodhammer"),
        _action("ally", "garchomp", "earthquake"),
        _action("opponent", "rillaboom", "woodhammer"),
    ]])
    seen_c, _ = extract_match_evidence(match_copy, md, 1)
    sp_c = [o for o in seen_c["rillaboom"] if o.kind == "speed"]
    assert len(sp_c) == 1 and sp_c[0].first[0] == 1

    # SF5: switch-in earlier in turn voids later speed pairs.
    match_sw = _match(md, [[
        {"kind": "switch", "side": "ally", "actor": "incineroar"},
        _action("opponent", "rillaboom", "woodhammer"),
        _action("ally", "garchomp", "earthquake"),
    ]])
    seen_sw, skipped_sw = extract_match_evidence(match_sw, md, 1)
    assert not any(o.kind == "speed" for o in seen_sw.get("rillaboom", []))
    assert any(s["reason"] == "a switch-in occurred earlier in the turn" for s in skipped_sw)

    # SF6: opponent's own Knock Off does not mark opponent's item uncertain.
    match_ko = _match(md, [
        [_action("opponent", "rillaboom", "knockoff")],
        [_action("opponent", "rillaboom", "woodhammer"), _action("ally", "garchomp", "earthquake")],
    ])
    seen_ko, _ = extract_match_evidence(match_ko, md, 2)
    assert any(o.kind == "speed" and o.turn == 1 for o in seen_ko.get("rillaboom", []))

    # SF1 & SF2: partial-NaN row skipped for all candidates, and deep log-likelihood shifts cleanly.
    post = prior.belief("rillaboom", FOE_SIX).posterior()
    cands = joint_candidates(post, lambda nat: prior.spread_archetypes("rillaboom", nat))
    row_nan = np.full((1, len(cands)), 0.5)
    row_nan[0, 0] = np.nan
    jp = joint_posterior(post, cands, row_nan, [0.02], [0.5])
    assert jp.ranges == (None,)
    assert [s.prob for s in jp.posterior.sets] == pytest.approx([s.prob for s in post.sets])
    # 500 strong observations (log_like ~ -2000 << -745) must not underflow to prior.
    deep_raw = np.zeros((500, len(cands)))
    deep_raw[:, 0] = 1.0
    jp_deep = joint_posterior(post, cands, deep_raw, [0.01] * 500, [0.5] * 500)
    assert jp_deep.joint[0][0] == cands[0] and jp_deep.joint[0][1] > 0.99


def test_rust_node_lock_survives_concurrent_cts_requests(md, prior) -> None:  # noqa: ANN001
    """M1: concurrent threads sharing one RustNode serialize pipe exchanges safely."""
    import concurrent.futures

    match = _match(md, [[
        _action("opponent", "rillaboom", "woodhammer"),
        _action("ally", "garchomp", "earthquake"),
    ]])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(cts_belief.build_match_cts_belief, match, md, 1, prior=prior)
                for _ in range(8)]
        results = [f.result() for f in futs]
    first = results[0]["rillaboom"].item_probs
    assert all(r["rillaboom"].item_probs == first for r in results)
