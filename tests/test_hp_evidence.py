"""Max-HP evidence from fixed-fraction HP changes (`hp_evidence`) and the hidden-SP seat's
``hp`` and ``basis<x>`` knobs (`ots_belief`).

What these hold (synthetic records on the Reg M-D dump; no ``data/``, no GPU):

- **the display** is `hpdisplay.displayed_percent` at every HP;
- **the inversion is exact**: the filter's chance of a per cent after a fixed fraction equals
  a brute-force count over the band, through a chain of steps; the positive control is that a
  wrong max HP is ruled out (chance 0) where the floored per cent tells the two apart, and
  the true one is not;
- **the record is read by cause**: a hit is a ``set``; a sandstorm tick, Leftovers with
  Grassy Terrain (both 1/16), Life Orb and a Sitrus Berry are ``fixed``; a tick two causes
  of different size could explain is a ``set``;
- **the seat uses it**: ``evidence+hp`` moves the mass to the hypothesis whose max HP the
  record allows (either way round), ``evidence`` alone does not move;
- **the basis spreads** stay legal, sum to 1, never invest in the nature's lowered stat, and
  ``basis<x>`` keeps the prior a distribution.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pokeuraou import hp_evidence, ots_belief
from pokeuraou.hp_evidence import HpStep, display_table, extract_hp_evidence, hp_step_likelihoods
from pokeuraou.hpdisplay import displayed_percent
from pokeuraou.ots_belief import OtsSeatBelief, basis_spreads, sp_belief_config, stat_line
from pokeuraou.priors import SampledSet
from pokeuraou.rankedentry import REG_MD, FieldPrior
from pokeuraou.regulation import STAT_IDS, load_regulation, regulation_dir, to_id
from pokeuraou.selfplay import _opening
from pokeuraou.standings import Standings


@pytest.fixture(scope="module")
def md():  # noqa: ANN201
    if not (regulation_dir() / f"{REG_MD}.json").exists():
        pytest.skip("Reg M-D regulation dump missing")
    return load_regulation(REG_MD)


def _set(species: str, item: str | None, ability: str, nature: str, sp: tuple[int, ...],
         moves: list[str]) -> SampledSet:
    return SampledSet(species=species, ability=ability, item=item, nature=nature,
                      sp=dict(zip(STAT_IDS, sp, strict=True)), moves=moves)


BULKY_RILLA = (32, 32, 0, 0, 2, 0)  # max HP 207
FAST_RILLA = (2, 32, 0, 0, 0, 32)  # max HP 177
RILLA = _set("rillaboom", "miracleseed", "grassysurge", "Adamant", FAST_RILLA,
             ["woodhammer", "grassyglide", "fakeout", "protect"])
CHOMP = _set("garchomp", "lifeorb", "roughskin", "Adamant", (2, 32, 0, 0, 0, 32),
             ["earthquake", "dragonclaw", "protect", "rockslide"])
INCINEROAR = _set("incineroar", "sitrusberry", "intimidate", "Careful", (32, 0, 2, 0, 32, 0),
                  ["fakeout", "flareblitz", "knockoff", "partingshot"])
TRAN = _set("heatran", "leftovers", "flashfire", "Modest", (32, 0, 0, 2, 32, 0),
            ["heatwave", "earthpower", "flashcannon", "protect"])
SHEET = [RILLA, CHOMP, INCINEROAR, TRAN]


@pytest.fixture(scope="module")
def prior(md):  # noqa: ANN001, ANN201
    spreads = [("rillaboom", "Adamant", BULKY_RILLA)] * 3 + [("rillaboom", "Adamant", FAST_RILLA)] * 3
    standings = Standings(event="Synthetic", event_format=REG_MD, player_count=0, teams=[])
    return FieldPrior(md, standings, None, spread_sets=spreads)


# ----------------------------------------------------------------------------- the inversion


@pytest.mark.parametrize("maxhp", [1, 7, 100, 157, 176, 207, 341])
def test_the_display_table_is_the_displayed_percent(maxhp: int) -> None:
    table = display_table(maxhp)
    assert [int(v) for v in table] == [displayed_percent(h, maxhp) for h in range(maxhp + 1)]


def _brute(steps: list[HpStep], maxhp: int) -> list[float]:
    """The fixed steps' chances by enumerating every exact HP sequence (exact fractions)."""
    from fractions import Fraction

    shown = [displayed_percent(h, maxhp) for h in range(maxhp + 1)]
    w: dict[int, Fraction] | None = None
    out: list[float] = []
    for st in steps:
        band = [h for h in range(maxhp + 1) if shown[h] == st.pct]
        flat = {h: Fraction(1, len(band)) for h in band}
        if st.kind == "set" or (st.kind == "sync" and w is None):
            w = flat
            continue
        if st.kind == "sync":
            kept = {h: p for h, p in w.items() if shown[h] == st.pct}
            total = sum(kept.values())
            w = {h: p / total for h, p in kept.items()} if total else flat
            continue
        if w is None:
            out.append(math.nan)
            w = flat
            continue
        d = hp_evidence.fraction_amount(maxhp, st.fraction)
        moved: dict[int, Fraction] = {}
        for h, p in w.items():
            g = min(maxhp, max(0, h + d))
            moved[g] = moved.get(g, Fraction(0)) + p
        kept = {h: p for h, p in moved.items() if shown[h] == st.pct}
        total = sum(kept.values())
        out.append(float(total))
        w = {h: p / total for h, p in kept.items()} if total else flat
    return out


LEFTOVERS = (1, 1, 16)
SAND = (-1, 1, 16)
LIFE_ORB = (-1, 1, 10)
SITRUS = (1, 1, 4)


def test_a_wrong_max_hp_is_ruled_out_and_the_true_one_is_not() -> None:
    # Full HP, then one sandstorm tick: 207 - 12 = 195 shows 94%; 177 - 11 = 166 shows 93%.
    steps = [HpStep("sync", 100, 0), HpStep("fixed", 94, 0, SAND)]
    assert hp_step_likelihoods(steps, 207) == [1.0]
    assert hp_step_likelihoods(steps, 177) == [0.0]
    flipped = [HpStep("sync", 100, 0), HpStep("fixed", 93, 0, SAND)]
    assert hp_step_likelihoods(flipped, 207) == [0.0]
    assert hp_step_likelihoods(flipped, 177) == [1.0]
    # 16k is the edge: 176 - 11 = 165 shows 93%, 175 - 10 = 165 shows 94%.
    assert hp_step_likelihoods([HpStep("sync", 100, 0), HpStep("fixed", 93, 0, SAND)], 176) == [1.0]
    assert hp_step_likelihoods([HpStep("sync", 100, 0), HpStep("fixed", 93, 0, SAND)], 175) == [0.0]


@pytest.mark.parametrize("maxhp", [150, 177, 196, 207])
def test_the_filter_matches_brute_force_on_a_chain(maxhp: int) -> None:
    # A hit (unknown size), Leftovers twice, a hit, a Sitrus, Life Orb, a board sync. The per
    # cents are what the true HP shows, from an exact HP the hit left.
    h = maxhp * 61 // 100
    seq: list[HpStep] = [HpStep("set", displayed_percent(h, maxhp), 0)]
    for frac in (LEFTOVERS, LEFTOVERS):
        h = min(maxhp, h + hp_evidence.fraction_amount(maxhp, frac))
        seq.append(HpStep("fixed", displayed_percent(h, maxhp), 0, frac))
    h = maxhp * 23 // 100
    seq.append(HpStep("set", displayed_percent(h, maxhp), 1))
    for frac in (SITRUS, LIFE_ORB):
        h = min(maxhp, max(0, h + hp_evidence.fraction_amount(maxhp, frac)))
        seq.append(HpStep("fixed", displayed_percent(h, maxhp), 1, frac))
    seq.append(HpStep("sync", displayed_percent(h, maxhp), 2))
    for m in (maxhp - 3, maxhp - 1, maxhp, maxhp + 1, maxhp + 2):
        got = hp_step_likelihoods(seq, m)
        want = _brute(seq, m)
        assert got == pytest.approx(want, abs=1e-12), m
    assert all(p > 0 for p in hp_step_likelihoods(seq, maxhp))


def test_a_step_before_any_known_hp_is_not_scored() -> None:
    got = hp_step_likelihoods([HpStep("fixed", 50, 0, LEFTOVERS), HpStep("fixed", 56, 0, LEFTOVERS)], 160)
    assert math.isnan(got[0]) and got[1] > 0


# ----------------------------------------------------------------------------- the record


def _decision(pos: dict[str, Any], timeline: list[dict[str, Any]], shown: dict[str, int]) -> dict[str, Any]:
    return {"position": pos, "timeline": timeline, "seenVersion": 2,
            "boardDisplay": {"slots": {f"opp{k}": {"species": sid, "hpPercent": pct}
                                       for k, (sid, pct) in enumerate(shown.items())}}}


def _hp(target: str, pct: int, side: str = "opponent") -> dict[str, Any]:
    return {"kind": "hp", "side": side, "target": target, "hpPercent": pct}


def _pos(md, ours: list[SampledSet], theirs: list[SampledSet], *, weather: str | None = None,  # noqa: ANN001
         terrain: str | None = None, status: dict[str, str] | None = None) -> dict[str, Any]:
    pos = _opening(md, ours, theirs).to_json()
    pos["field"]["weather"] = weather
    pos["field"]["terrain"] = terrain
    for mon in pos["sides"][1]["pokemon"]:
        if status and mon["species"] in status:
            mon["status"] = status[mon["species"]]
    return pos


def _kinds(steps: list[HpStep]) -> list[tuple[str, int, Any]]:
    return [(s.kind, s.pct, s.fraction) for s in steps]


def test_the_record_is_read_by_cause(md) -> None:  # noqa: ANN001
    ours = [INCINEROAR, TRAN]
    pos = _pos(md, ours, [RILLA, CHOMP], weather="sandstorm")
    turn = [
        # Our hit on Rillaboom: a set. Garchomp's Earthquake and its Life Orb: fixed 1/10.
        {"kind": "action", "side": "ally", "actor": "heatran", "move": "flashcannon",
         "effects": [_hp("rillaboom", 60)]},
        {"kind": "action", "side": "opponent", "actor": "garchomp", "move": "earthquake",
         "effects": [{"kind": "hp", "side": "ally", "target": "incineroar", "hp": 150},
                     _hp("rillaboom", 41), _hp("garchomp", 90)]},
        # Sandstorm: Rillaboom takes 1/16; Garchomp is immune and takes nothing.
        {"kind": "residual", "effects": [_caused("rillaboom", 35, "sandstorm")]},
    ]
    record = {"decisions": [_decision(pos, turn, {"rillaboom": 100, "garchomp": 100}),
                            _decision(pos, [], {"rillaboom": 35, "garchomp": 90})]}
    got = extract_hp_evidence(record, md, 2)
    assert _kinds(got["rillaboom"]) == [("sync", 100, None), ("set", 60, None), ("set", 41, None),
                                        ("fixed", 35, SAND), ("sync", 35, None)]
    assert [s.hit for s in got["rillaboom"]] == [False, True, True, False, False]
    assert _kinds(got["garchomp"]) == [("sync", 100, None), ("fixed", 90, LIFE_ORB), ("sync", 90, None)]
    # Strictly before the decision: the first decision alone shows only the board.
    assert _kinds(extract_hp_evidence(record, md, 1)["rillaboom"]) == [("sync", 100, None), ("set", 60, None),
                                                                      ("set", 41, None), ("fixed", 35, SAND)]
    assert extract_hp_evidence(record, md, 0) == {}
    # Without its cause the tick is read only by inference from the public state.
    turn[-1] = {"kind": "residual", "effects": [_hp("rillaboom", 35)]}
    assert _kinds(extract_hp_evidence(record, md, 1)["rillaboom"])[-1] == ("set", 35, None)
    assert _kinds(extract_hp_evidence(record, md, 1, infer=True)["rillaboom"])[-1] == ("fixed", 35, SAND)


def test_two_causes_of_one_size_are_read_and_two_sizes_are_not(md) -> None:  # noqa: ANN001
    ours = [TRAN, INCINEROAR]
    lefties = _set("rillaboom", "leftovers", "grassysurge", "Adamant", FAST_RILLA, RILLA.moves)
    pos = _pos(md, ours, [lefties, INCINEROAR], terrain="grassyterrain")
    turn = [
        {"kind": "action", "side": "ally", "actor": "heatran", "move": "heatwave",
         "effects": [_hp("rillaboom", 50), _hp("incineroar", 45),
                     {"kind": "item", "side": "opponent", "target": "incineroar", "item": "sitrusberry",
                      "consumed": True}, _hp("incineroar", 70)]},
        # Grassy Terrain and Leftovers: two heals of 1/16 each.
        {"kind": "residual", "effects": [_caused("rillaboom", 56, "grassyterrain"),
                                         _caused("rillaboom", 62, "leftovers")]},
    ]
    record = {"decisions": [_decision(pos, turn, {"rillaboom": 100, "incineroar": 100})]}
    for infer in (False, True):
        got = extract_hp_evidence(record, md, 1, infer=infer)
        assert _kinds(got["rillaboom"])[-2:] == [("fixed", 56, LEFTOVERS), ("fixed", 62, LEFTOVERS)]
        assert _kinds(got["incineroar"])[-2:] == [("set", 45, None), ("fixed", 70, SITRUS)]
    # The same heals without their causes: inferred (both causes are 1/16), else not read.
    turn[-1] = {"kind": "residual", "effects": [_hp("rillaboom", 56), _hp("rillaboom", 62)]}
    assert _kinds(extract_hp_evidence(record, md, 1, infer=True)["rillaboom"])[-2:] == [
        ("fixed", 56, LEFTOVERS), ("fixed", 62, LEFTOVERS)]
    assert [k for k, _p, _f in _kinds(extract_hp_evidence(record, md, 1)["rillaboom"])][-2:] == ["set", "set"]
    # Sandstorm (1/16) and poison (1/8) on one Pokemon: by cause each is read; inferred,
    # which tick is which is not known.
    pos = _pos(md, ours, [RILLA, INCINEROAR], weather="sandstorm", status={"rillaboom": "psn"})
    turn = [{"kind": "residual", "effects": [_caused("rillaboom", 93, "sandstorm"),
                                             _caused("rillaboom", 81, "psn")]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1)
    assert _kinds(got["rillaboom"]) == [("sync", 100, None), ("fixed", 93, SAND), ("fixed", 81, (-1, 1, 8))]
    turn = [{"kind": "residual", "effects": [_hp("rillaboom", 93), _hp("rillaboom", 81)]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1, infer=True)
    assert [k for k, _p, _f in _kinds(got["rillaboom"])] == ["sync", "set", "set"]
    # A Pokemon whose item may have been moved is not read by its item when inferred.
    pos = _pos(md, ours, [lefties, INCINEROAR])
    turn = [{"kind": "action", "side": "ally", "actor": "incineroar", "move": "knockoff",
             "target": "rillaboom", "targetSide": "opponent", "effects": [_hp("rillaboom", 70)]},
            {"kind": "residual", "effects": [_hp("rillaboom", 76)]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1, infer=True)
    assert _kinds(got["rillaboom"])[-1] == ("set", 76, None)


# ----------------------------------------------------------------------------- what is not a fixed fraction


def _caused(target: str, pct: int, cause: str) -> dict[str, Any]:
    return {**_hp(target, pct), "cause": cause}


LEFTIES_RILLA = _set("rillaboom", "leftovers", "grassysurge", "Adamant", FAST_RILLA, RILLA.moves)


def test_a_wish_on_a_leftovers_holder_is_not_read_as_leftovers(md) -> None:  # noqa: ANN001
    pos = _pos(md, [TRAN, INCINEROAR], [LEFTIES_RILLA, CHOMP])
    turn = [{"kind": "action", "side": "ally", "actor": "heatran", "move": "flashcannon",
             "effects": [_hp("rillaboom", 40)]},
            {"kind": "residual", "effects": [_caused("rillaboom", 90, "wish"),
                                             _caused("rillaboom", 96, "leftovers")]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1)
    assert _kinds(got["rillaboom"])[-2:] == [("set", 90, None), ("fixed", 96, LEFTOVERS)]


def test_future_sight_on_a_burned_pokemon_is_not_read_as_the_burn(md) -> None:  # noqa: ANN001
    pos = _pos(md, [TRAN, INCINEROAR], [RILLA, CHOMP], status={"rillaboom": "brn"})
    turn = [{"kind": "residual", "effects": [_caused("rillaboom", 60, "futuresight"),
                                             _caused("rillaboom", 54, "brn")]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1)
    assert _kinds(got["rillaboom"]) == [("sync", 100, None), ("set", 60, None), ("fixed", 54, (-1, 1, 16))]


def test_an_hp_change_without_its_percent_forgets_the_hp(md) -> None:  # noqa: ANN001
    pos = _pos(md, [TRAN, INCINEROAR], [RILLA, CHOMP], weather="sandstorm")
    turn = [{"kind": "action", "side": "ally", "actor": "heatran", "move": "flashcannon",
             "effects": [{"kind": "hp", "side": "opponent", "target": "rillaboom"}]},
            {"kind": "residual", "effects": [_caused("rillaboom", 55, "sandstorm")]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1)
    assert [k for k, _p, _f in _kinds(got["rillaboom"])] == ["sync", "lost", "set"]
    # The filter forgets the HP at a lost step: a fixed step after it is not scored.
    steps = [HpStep("sync", 100, 0), HpStep("lost", 0, 0), HpStep("fixed", 94, 0, SAND)]
    assert math.isnan(hp_step_likelihoods(steps, 207)[0])


def test_leech_seed_drain_to_their_pokemon_is_not_read_as_leftovers(md) -> None:  # noqa: ANN001
    pos = _pos(md, [TRAN, INCINEROAR], [LEFTIES_RILLA, CHOMP])
    turn = [{"kind": "action", "side": "ally", "actor": "heatran", "move": "flashcannon",
             "effects": [_hp("rillaboom", 40)]},
            {"kind": "residual", "effects": [{"kind": "hp", "side": "ally", "target": "heatran", "hp": 150,
                                              "cause": "leechseed"},
                                             _caused("rillaboom", 52, "leechseed")]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1)
    assert _kinds(got["rillaboom"])[-1] == ("set", 52, None)


def test_inference_without_a_cause_steps_aside_for_what_it_cannot_size(md) -> None:  # noqa: ANN001
    turn = [{"kind": "action", "side": "ally", "actor": "heatran", "move": "flashcannon",
             "effects": [_hp("rillaboom", 40)]},
            {"kind": "residual", "effects": [_hp("rillaboom", 46)]}]

    def last(pos: dict[str, Any]) -> tuple[str, int, Any]:
        record = {"decisions": [_decision(pos, turn, {"rillaboom": 100})]}
        return _kinds(extract_hp_evidence(record, md, 1, infer=True)["rillaboom"])[-1]

    pos = _pos(md, [TRAN, INCINEROAR], [LEFTIES_RILLA, CHOMP])
    assert last(pos) == ("fixed", 46, LEFTOVERS)  # the control: the inference does fire
    seeded = _pos(md, [TRAN, INCINEROAR], [LEFTIES_RILLA, CHOMP])
    seeded["sides"][0]["pokemon"][seeded["sides"][0]["active"][0]]["volatiles"].append({"id": "leechseed"})
    assert last(seeded) == ("set", 46, None)  # Leech Seed on ours heals theirs
    wished = _pos(md, [TRAN, INCINEROAR], [LEFTIES_RILLA, CHOMP])
    wished["sides"][1]["slotConditions"] = [[{"id": "wish", "duration": 1}], []]
    assert last(wished) == ("set", 46, None)
    hosted = _pos(md, [TRAN, INCINEROAR], [LEFTIES_RILLA, CHOMP])
    hosted["sides"][1]["pokemon"][hosted["sides"][1]["active"][1]]["ability"] = "hospitality"
    assert last(hosted) == ("set", 46, None)  # a partner's Hospitality heals by its own amount
    foreseen = _pos(md, [TRAN, INCINEROAR], [RILLA, CHOMP], status={"rillaboom": "brn"})
    foreseen["sides"][1]["slotConditions"] = [[{"id": "futuremove", "duration": 1}], []]
    turn[-1] = {"kind": "residual", "effects": [_hp("rillaboom", 34)]}
    assert last(foreseen) == ("set", 34, None)


def test_fresh_only_skips_a_fixed_step_right_after_a_hit() -> None:
    steps = [HpStep("set", 60, 0, hit=True), HpStep("fixed", 66, 0, LEFTOVERS),
             HpStep("fixed", 72, 1, LEFTOVERS)]
    full = hp_step_likelihoods(steps, 207)
    fresh = hp_step_likelihoods(steps, 207, fresh_only=True)
    assert not math.isnan(full[0]) and math.isnan(fresh[0]) and not math.isnan(fresh[1])


def test_dry_skin_absorbing_a_water_move_is_not_its_rain_heal(md) -> None:  # noqa: ANN001
    # Dry Skin heals 1/4 when a Water move hits it (the port's cause is ``dryskin`` there
    # too); only its end-of-turn heal in rain is 1/8.
    pos = _pos(md, [TRAN, INCINEROAR], [RILLA, CHOMP], weather="raindance")
    for mon in pos["sides"][1]["pokemon"]:
        if mon["species"] == "rillaboom":
            mon["ability"] = "dryskin"
    turn = [{"kind": "action", "side": "ally", "actor": "heatran", "move": "flashcannon",
             "effects": [_hp("rillaboom", 40)]},
            {"kind": "action", "side": "ally", "actor": "incineroar", "move": "surf",
             "effects": [_caused("rillaboom", 65, "dryskin")]},
            {"kind": "residual", "effects": [_caused("rillaboom", 77, "dryskin")]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1)
    assert _kinds(got["rillaboom"])[-2:] == [("set", 65, None), ("fixed", 77, (1, 1, 8))]


def test_rough_skin_comes_before_rocky_helmet(md) -> None:  # noqa: ANN001
    # Our Garchomp has Rough Skin and holds a Rocky Helmet; their Rillaboom's contact move hits
    # it: Rough Skin (1/8) fires first, then the helmet (1/6).
    helmet_chomp = _set("garchomp", "rockyhelmet", "roughskin", "Jolly", (2, 32, 0, 0, 0, 32),
                        ["earthquake", "dragonclaw", "protect", "rockslide"])
    pos = _pos(md, [helmet_chomp, TRAN], [RILLA, CHOMP])
    turn = [{"kind": "action", "side": "opponent", "actor": "rillaboom", "move": "grassyglide",
             "effects": [{"kind": "hp", "side": "ally", "target": "garchomp", "hp": 120},
                         _hp("rillaboom", 87), _hp("rillaboom", 70)]}]
    got = extract_hp_evidence({"decisions": [_decision(pos, turn, {"rillaboom": 100})]}, md, 1)
    assert _kinds(got["rillaboom"]) == [("sync", 100, None), ("fixed", 87, (-1, 1, 8)),
                                        ("fixed", 70, (-1, 1, 6))]


# ----------------------------------------------------------------------------- the seat


def _sand_record(md, pct_after: int) -> dict[str, Any]:  # noqa: ANN001
    pos = _pos(md, [TRAN, INCINEROAR], [RILLA, CHOMP], weather="sandstorm")
    turn = [{"kind": "residual", "effects": [_caused("rillaboom", pct_after, "sandstorm")]}]
    return {"decisions": [_decision(pos, turn, {"rillaboom": 100, "garchomp": 100}),
                          _decision(pos, [], {"rillaboom": pct_after, "garchomp": 100})]}


def _mass(rows: list[tuple[Any, float]], sp: tuple[int, ...]) -> float:
    return sum(p for h, p in rows if h.sp == sp)


@pytest.mark.parametrize(("pct", "true_sp"), [(94, BULKY_RILLA), (93, FAST_RILLA)])
def test_the_seat_moves_the_mass_to_the_max_hp_the_record_allows(md, prior, pct, true_sp) -> None:  # noqa: ANN001
    assert int(stat_line(md, "rillaboom", "Adamant", BULKY_RILLA)[0]) == 207
    assert int(stat_line(md, "rillaboom", "Adamant", FAST_RILLA)[0]) == 177
    six = [to_id(s.species) for s in SHEET]
    record = _sand_record(md, pct)
    plain = OtsSeatBelief(md, prior, SHEET, config="evidence")
    plain.read(record, six, particles=4)
    before = _mass(plain.last_rows["rillaboom"], true_sp)
    assert 0.2 < before < 0.8
    seat = OtsSeatBelief(md, prior, SHEET, config="evidence+hp")
    read = seat.read(record, six, particles=4)
    after = _mass(seat.last_rows["rillaboom"], true_sp)
    assert seat.hp_applied == 1
    assert after > 0.95
    assert read["rillaboom"].candidates[0].sampled.sp == dict(zip(STAT_IDS, true_sp, strict=True))
    # The floor: the ruled-out hypothesis keeps eps of its prior odds.
    other = FAST_RILLA if true_sp == BULKY_RILLA else BULKY_RILLA
    odds_after = _mass(seat.last_rows["rillaboom"], other) / after
    odds = odds_after / (_mass(plain.last_rows["rillaboom"], other) / before)
    assert odds == pytest.approx(ots_belief.DEFAULT_HP_EPS, rel=1e-6)


# ----------------------------------------------------------------------------- the knobs and the basis


def test_the_knobs_parse() -> None:
    got = sp_belief_config("evidence+hp+hpeps0.005+basis0.05")
    assert (got.hp, got.hp_eps, got.basis) == (True, 0.005, 0.05)
    default = sp_belief_config("evidence")
    assert (default.hp, default.basis) == (False, 0.0)
    got = sp_belief_config("evidence+hpinfer+hpfresh")
    assert (got.hp, got.hp_infer, got.hp_fresh) == (True, True, True)
    for bad in ("evidence+hpeps2", "evidence+basis1", "evidence+basisx", "evidence+hpx"):
        with pytest.raises(ValueError):
            sp_belief_config(bad)


@pytest.mark.parametrize("nature", ["Adamant", "Timid", "Bold", "Hardy"])
def test_the_basis_spreads_are_legal_and_suit_the_nature(md, nature) -> None:  # noqa: ANN001
    got = basis_spreads(md, nature)
    assert got and len(got) <= ots_belief.BASIS_KEEP
    assert sum(w for _sp, w in got) == pytest.approx(1.0)
    minus = md.natures[nature].minus
    for sp, _w in got:
        assert sum(sp) == 66 and max(sp) == 32 and sorted(sp)[-2] == 32 and min(sp) >= 0
        if minus:
            assert sp[STAT_IDS.index(minus)] == 0
    plus = md.natures[nature].plus
    if plus:
        assert got[0][0][STAT_IDS.index(plus)] == 32


def test_the_basis_mixes_into_the_prior(md, prior) -> None:  # noqa: ANN001
    plain = OtsSeatBelief(md, prior, SHEET, config="prior").hypotheses("rillaboom")
    mixed = OtsSeatBelief(md, prior, SHEET, config="prior+basis0.05").hypotheses("rillaboom")
    assert sum(h.prior for h in mixed) == pytest.approx(1.0)
    assert {h.sp for h in plain} <= {h.sp for h in mixed}
    basis = [h for h in mixed if h.source == "basis"]
    assert basis and sum(h.prior for h in basis) < 0.05 + 1e-9
    by_sp = {h.sp: h.prior for h in mixed}
    for h in plain:
        assert by_sp[h.sp] >= 0.95 * h.prior - 1e-12
