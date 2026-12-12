"""`pokeuraou.sp_optimize` and `tools/optimize_sp.py`: the metagame SP optimiser.

Offline and synthetic: the metagame pool and the team are built here from the committed Reg M-D
dump (the spreads are made up to tell builds apart, not real teams), the heuristic scorer needs
no model, and the selection scorer is exercised with a stub solver. No GPU, no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pokeuraou import sp_augment
from pokeuraou import sp_optimize as so
from pokeuraou.pool import load_pool
from pokeuraou.rankedentry import spread_sets_from_teams
from pokeuraou.regulation import STAT_IDS, load_regulation, to_id
from pokeuraou.stats import stats_for
from pokeuraou.teams import roster_from_data

from ._harness import load_tool

REG_ID = "gen9championsvgc2026regmd"
REG = load_regulation(REG_ID)
tool = load_tool("optimize_sp")


def mon(
    species: str, ability: str, item: str | None, nature: str, moves: list[str], sp: dict[str, int]
) -> dict[str, Any]:
    return {"species": species, "ability": ability, "item": item, "nature": nature, "moves": moves, "sp": sp}


#: The metagame: three teams that differ in Speed control (Tailwind, Trick Room, rain), Scarf,
#: Intimidate and physical-versus-special bias.
META_TEAMS: list[dict[str, Any]] = [
    {
        "id": "tailwind",
        "team": [
            mon(
                "Whimsicott",
                "prankster",
                "focussash",
                "Timid",
                ["tailwind", "moonblast", "helpinghand", "protect"],
                {"hp": 2, "spa": 32, "spe": 32},
            ),
            mon(
                "Garchomp",
                "roughskin",
                "lifeorb",
                "Jolly",
                ["earthquake", "rockslide", "stoneedge", "protect"],
                {"hp": 2, "atk": 32, "spe": 32},
            ),
            mon(
                "Gholdengo",
                "goodasgold",
                "choicespecs",
                "Modest",
                ["makeitrain", "shadowball", "dazzlinggleam", "trick"],
                {"hp": 2, "spa": 32, "spe": 32},
            ),
            mon(
                "Incineroar",
                "intimidate",
                "sitrusberry",
                "Careful",
                ["fakeout", "knockoff", "flareblitz", "partingshot"],
                {"hp": 32, "spd": 32, "atk": 2},
            ),
            mon(
                "Sinistcha",
                "hospitality",
                "leftovers",
                "Calm",
                ["energyball", "shadowball", "protect", "helpinghand"],
                {"hp": 32, "spd": 32, "def": 2},
            ),
            mon(
                "Dragonite",
                "multiscale",
                "choicescarf",
                "Adamant",
                ["outrage", "extremespeed", "earthquake", "stoneedge"],
                {"hp": 2, "atk": 32, "spe": 32},
            ),
        ],
    },
    {
        "id": "trickroom",
        "team": [
            mon(
                "Torkoal",
                "drought",
                "charcoal",
                "Quiet",
                ["heatwave", "earthpower", "trickroom", "protect"],
                {"hp": 32, "spa": 32, "spd": 2},
            ),
            mon(
                "Farigiraf",
                "armortail",
                "sitrusberry",
                "Relaxed",
                ["trickroom", "hypervoice", "psychic", "protect"],
                {"hp": 32, "def": 32, "spd": 2},
            ),
            mon(
                "Kingambit",
                "defiant",
                "blackglasses",
                "Brave",
                ["suckerpunch", "ironhead", "kowtowcleave", "protect"],
                {"hp": 32, "atk": 32, "def": 2},
            ),
            mon(
                "Heatran",
                "flashfire",
                "assaultvest",
                "Modest",
                ["heatwave", "earthpower", "flamethrower", "protect"],
                {"hp": 32, "spa": 32, "spd": 2},
            ),
            mon(
                "Rillaboom",
                "grassysurge",
                "lifeorb",
                "Adamant",
                ["woodhammer", "grassyglide", "fakeout", "protect"],
                {"hp": 2, "atk": 32, "spe": 32},
            ),
            mon(
                "Archaludon",
                "stamina",
                "leftovers",
                "Modest",
                ["dracometeor", "flashcannon", "electroweb", "protect"],
                {"hp": 32, "spa": 32, "def": 2},
            ),
        ],
    },
    {
        "id": "rain",
        "team": [
            mon(
                "Pelipper",
                "drizzle",
                "focusband",
                "Modest",
                ["hurricane", "hydropump", "tailwind", "protect"],
                {"hp": 32, "spa": 32, "spd": 2},
            ),
            mon(
                "Basculegion",
                "swiftswim",
                "choiceband",
                "Adamant",
                ["waterfall", "flipturn", "shadowclaw", "aquajet"],
                {"hp": 2, "atk": 32, "spe": 32},
            ),
            mon(
                "Hydreigon",
                "levitate",
                "magnet",
                "Timid",
                ["dracometeor", "darkpulse", "flamethrower", "protect"],
                {"hp": 2, "spa": 32, "spe": 32},
            ),
            mon(
                "Primarina",
                "torrent",
                "mysticwater",
                "Modest",
                ["moonblast", "hypervoice", "surf", "protect"],
                {"hp": 2, "spa": 32, "spd": 32},
            ),
            mon(
                "Excadrill",
                "sandrush",
                "expertbelt",
                "Jolly",
                ["earthquake", "ironhead", "rockslide", "protect"],
                {"hp": 2, "atk": 32, "spe": 32},
            ),
            mon(
                "Charizard",
                "blaze",
                "miracleseed",
                "Timid",
                ["heatwave", "airslash", "protect", "dracometeor"],
                {"hp": 2, "spa": 32, "spe": 32},
            ),
        ],
    },
]

FLAT = {"hp": 32, "atk": 32, "spe": 2}
#: Our team: every member starts from the same flat spread, which is wrong for nearly all of them.
OUR_SIX = [
    mon(
        "Heatran",
        "flashfire",
        "assaultvest",
        "Modest",
        ["heatwave", "earthpower", "flamethrower", "protect"],
        FLAT,
    ),
    mon(
        "Rillaboom",
        "grassysurge",
        "lifeorb",
        "Adamant",
        ["woodhammer", "grassyglide", "fakeout", "protect"],
        FLAT,
    ),
    mon("Torkoal", "drought", "leftovers", "Quiet", ["heatwave", "trickroom", "protect", "earthpower"], FLAT),
    mon(
        "Farigiraf",
        "armortail",
        "sitrusberry",
        "Relaxed",
        ["trickroom", "hypervoice", "psychic", "protect"],
        FLAT,
    ),
    mon(
        "Charizard",
        "blaze",
        "focussash",
        "Timid",
        ["heatwave", "flamethrower", "protect", "dracometeor"],
        FLAT,
    ),
    mon(
        "Incineroar",
        "intimidate",
        "rockyhelmet",
        "Careful",
        ["fakeout", "flareblitz", "partingshot", "knockoff"],
        FLAT,
    ),
]


def our_team() -> list[dict[str, Any]]:
    return [dict(m, sp=dict(m["sp"])) for m in OUR_SIX]


@pytest.fixture(scope="module")
def profile() -> so.MetaProfile:
    return so.meta_profile(REG, META_TEAMS)


def row(sp: dict[str, int]) -> tuple[int, ...]:
    return tuple(sp.get(s, 0) for s in STAT_IDS)


# ---------------------------------------------------------------------------------------
# The fixtures are legal


def test_fixture_teams_are_legal_rosters() -> None:
    for entry in [*META_TEAMS, {"id": "ours", "team": OUR_SIX}]:
        roster_from_data(entry, default_id=entry["id"], reg=REG)


# ---------------------------------------------------------------------------------------
# allocate_bulk


def bulk_score(
    species: str, nature: str, item: str | None, split: dict[str, int], w_phys: float, w_spec: float
) -> float:
    stats = stats_for(REG, to_id(species), nature, split)
    dm, sm = so._bulk_multipliers(to_id(item or ""))  # noqa: SLF001
    return so.survivability(stats["hp"], stats["def"], stats["spd"], w_phys, w_spec, dm, sm)


def test_allocate_bulk_is_the_exact_optimum_and_beats_naive_splits() -> None:
    budget, w_phys, w_spec = 40, 0.6, 0.4
    got = so.allocate_bulk(REG, "incineroar", "Careful", budget, w_phys=w_phys, w_spec=w_spec)
    assert sum(got.values()) == budget
    assert all(0 <= v <= REG.meta.sp_per_stat_max for v in got.values())
    best = bulk_score("incineroar", "Careful", None, got, w_phys, w_spec)
    # Brute force over every split: nothing beats it.
    top = max(
        bulk_score("incineroar", "Careful", None, {"hp": h, "def": d, "spd": budget - h - d}, w_phys, w_spec)
        for h in range(33)
        for d in range(33)
        if 0 <= budget - h - d <= 32
    )
    assert best == pytest.approx(top)
    naive = [
        {"hp": 14, "def": 13, "spd": 13},
        {"hp": 32, "def": 8, "spd": 0},
        {"hp": 0, "def": 20, "spd": 20},
        {"hp": 8, "def": 32, "spd": 0},
        {"hp": 20, "def": 0, "spd": 20},
    ]
    for split in naive:
        assert bulk_score("incineroar", "Careful", None, split, w_phys, w_spec) <= best + 1e-9
    # And it is strictly better than the equal split.
    assert best > bulk_score("incineroar", "Careful", None, naive[0], w_phys, w_spec)


def test_allocate_bulk_follows_the_damage_mix() -> None:
    phys = so.allocate_bulk(REG, "heatran", "Modest", 40, w_phys=0.9, w_spec=0.1)
    spec = so.allocate_bulk(REG, "heatran", "Modest", 40, w_phys=0.1, w_spec=0.9)
    assert phys["def"] > spec["def"]
    assert spec["spd"] > phys["spd"]


def test_allocate_bulk_assault_vest_shifts_points_off_spd() -> None:
    plain = so.allocate_bulk(REG, "heatran", "Modest", 40, item=None, w_phys=0.5, w_spec=0.5)
    vest = so.allocate_bulk(REG, "heatran", "Modest", 40, item="assaultvest", w_phys=0.5, w_spec=0.5)
    assert vest["spd"] < plain["spd"]
    assert vest["hp"] + vest["def"] > plain["hp"] + plain["def"]
    # Evaluated with the Vest, the Vest-aware split is at least as good as the plain one.
    assert bulk_score("heatran", "Modest", "assaultvest", vest, 0.5, 0.5) >= bulk_score(
        "heatran", "Modest", "assaultvest", plain, 0.5, 0.5
    )


def test_allocate_bulk_respects_caps_and_total() -> None:
    cap = REG.meta.sp_per_stat_max
    for budget in (0, 1, 33, 66, 3 * cap):
        got = so.allocate_bulk(REG, "dondozo", "Impish", budget)
        assert sum(got.values()) == budget
        assert max(got.values()) <= cap
    capped = so.allocate_bulk(REG, "dondozo", "Impish", 30, caps={"hp": 4, "def": 32, "spd": 32})
    assert capped["hp"] <= 4
    with pytest.raises(ValueError, match="cannot place"):
        so.allocate_bulk(REG, "dondozo", "Impish", 3 * cap + 1)
    with pytest.raises(ValueError, match="cannot place"):
        so.allocate_bulk(REG, "dondozo", "Impish", -1)


def test_allocate_bulk_leans_on_the_defence_the_nature_does_not_boost() -> None:
    # Heatran's Def and SpD are equal: a +Def nature makes the Def stat high already, so the
    # points go to SpD, and the mirror nature does the opposite.
    bold = so.allocate_bulk(REG, "heatran", "Bold", 50, w_phys=0.5, w_spec=0.5)
    calm = so.allocate_bulk(REG, "heatran", "Calm", 50, w_phys=0.5, w_spec=0.5)
    assert bold["def"] < calm["def"] and bold["spd"] > calm["spd"]


# ---------------------------------------------------------------------------------------
# The metagame profile


def test_profile_speeds_are_a_distribution(profile: so.MetaProfile) -> None:
    assert profile.speed_cum[-1] == pytest.approx(1.0)
    assert (np.diff(profile.speeds) > 0).all()
    assert (np.diff(profile.speed_cum) > 0).all()
    quantiles = [profile.speed_quantile(q) for q in so.SPEED_QUANTILES]
    assert quantiles == sorted(quantiles)
    # Coverage is monotone in Speed and a complement of the slow coverage.
    assert profile.fast_coverage(0) == 0.0
    assert profile.fast_coverage(10_000) == pytest.approx(1.0)
    assert profile.fast_coverage(200) >= profile.fast_coverage(100)
    assert profile.fast_coverage(150) + profile.slow_coverage(150) == pytest.approx(1.0)
    assert 0.0 < profile.phys_share < 1.0
    assert profile.phys_share + profile.spec_share == pytest.approx(1.0)
    assert profile.intimidate_rate == pytest.approx(1 / 3)
    assert profile.trick_room_rate == pytest.approx(1 / 3)
    assert profile.tailwind_rate == pytest.approx(2 / 3)


def test_profile_includes_scarf_tailwind_and_rain_scenarios() -> None:
    dragonite = META_TEAMS[0]["team"][5]
    plain = so.member_stats(REG, dragonite)["spe"]
    solo = {"id": "solo", "team": [dragonite, META_TEAMS[0]["team"][3]]}
    prof = so.meta_profile(REG, [solo])
    assert int(plain * 3 // 2) in prof.speeds.tolist()
    # Whimsicott's team has Tailwind: its doubled Speed is in the distribution.
    tw = so.meta_profile(REG, [META_TEAMS[0]])
    base = so.member_stats(REG, META_TEAMS[0]["team"][1])["spe"]
    assert base in tw.speeds.tolist() and base * 2 in tw.speeds.tolist()
    # Swift Swim under the pool's rain setter (Pelipper's Drizzle) doubles Basculegion.
    rain = so.meta_profile(REG, [META_TEAMS[2]])
    bascule = so.member_stats(REG, META_TEAMS[2]["team"][1])["spe"]
    assert bascule * 2 in rain.speeds.tolist()


def test_profile_weights_move_the_distribution() -> None:
    even = so.meta_profile(REG, META_TEAMS)
    skew = so.meta_profile(REG, META_TEAMS, weights=[0.0, 1.0, 0.0])  # Trick Room only
    assert skew.trick_room_rate == pytest.approx(1.0)
    assert skew.speed_quantile(0.5) < even.speed_quantile(0.5)
    with pytest.raises(ValueError, match="no teams"):
        so.meta_profile(REG, [])
    with pytest.raises(ValueError, match="zero"):
        so.meta_profile(REG, META_TEAMS, weights=[0, 0, 0])


# ---------------------------------------------------------------------------------------
# Stage 1: candidates


def candidates_for(
    species: str, profile: so.MetaProfile, **kw: Any
) -> tuple[dict[str, Any], list[so.SpOption]]:
    member = next(m for m in our_team() if m["species"] == species)
    return member, so.metagame_sp_candidates(REG, member, profile, **kw)


def test_candidates_are_legal_distinct_and_keep_the_baseline(profile: so.MetaProfile) -> None:
    for member in our_team():
        cands = so.metagame_sp_candidates(REG, member, profile, limit=14)
        assert cands[0].tag == "baseline" and cands[0].sp == row(member["sp"])
        assert 2 <= len(cands) <= 14
        assert len({c.sp for c in cands}) == len(cands)
        for c in cands[1:]:
            assert sum(c.sp) == REG.meta.sp_limit, (member["species"], c)
            assert all(0 <= v <= REG.meta.sp_per_stat_max for v in c.sp)
        # The cap holds, and a small limit still keeps the baseline.
        assert len(so.metagame_sp_candidates(REG, member, profile, limit=3)) == 3
        assert so.metagame_sp_candidates(REG, member, profile, limit=1)[0].tag == "baseline"


def test_candidates_never_waste_points_on_a_dead_stat(profile: so.MetaProfile) -> None:
    idx = {s: i for i, s in enumerate(STAT_IDS)}
    _, heatran = candidates_for("Heatran", profile)
    assert all(c.sp[idx["atk"]] == 0 for c in heatran[1:])  # special-only
    _, rillaboom = candidates_for("Rillaboom", profile)
    assert all(c.sp[idx["spa"]] == 0 for c in rillaboom[1:])  # physical-only
    for species in ("Torkoal", "Farigiraf"):  # Trick Room users on Speed-lowering natures
        _, cands = candidates_for(species, profile)
        assert all(c.sp[idx["spe"]] == 0 for c in cands[1:])
        assert any(c.tag.startswith("speed:min") for c in cands)
    # Support with no attacks of its own category keeps both attacking stats at 0.
    _, farigiraf = candidates_for("Farigiraf", profile)
    assert all(c.sp[idx["atk"]] == 0 for c in farigiraf[1:])


def test_candidates_hit_the_metagame_speed_benchmarks_with_the_least_points(profile: so.MetaProfile) -> None:
    member, cands = candidates_for("Charizard", profile)
    species = so.effective_species(REG, member["species"], member["item"])
    tagged = [c for c in cands if c.tag.startswith("speed:p")]
    assert tagged
    for c in tagged:
        quantile = int(c.tag.split(":p")[1].split("+")[0]) / 100
        target = profile.speed_quantile(quantile)
        spe_sp = c.sp[STAT_IDS.index("spe")]
        got = stats_for(REG, species.id, member["nature"], {"spe": spe_sp})["spe"]
        below = stats_for(REG, species.id, member["nature"], {"spe": spe_sp - 1})["spe"]
        assert got > target >= below  # `target + 1`, and one point fewer is not enough
    # Maximum Speed is offered where it beats a real part of the field.
    assert any(c.sp[STAT_IDS.index("spe")] == REG.meta.sp_per_stat_max for c in cands)


def test_candidates_scarf_counts_in_the_speed_target(profile: so.MetaProfile) -> None:
    scarf = dict(next(m for m in our_team() if m["species"] == "Charizard"), item="choicescarf")
    plain = dict(scarf, item="focussash")
    scarf_c = so.metagame_sp_candidates(REG, scarf, profile, limit=30)
    plain_c = so.metagame_sp_candidates(REG, plain, profile, limit=30)
    spe = STAT_IDS.index("spe")
    # With a Scarf each benchmark needs fewer Speed points.
    assert min(c.sp[spe] for c in scarf_c if c.tag.startswith("speed:p")) <= min(
        c.sp[spe] for c in plain_c if c.tag.startswith("speed:p")
    )


def test_candidates_include_custom_and_real_spreads(profile: so.MetaProfile) -> None:
    member = our_team()[0]  # Heatran, Modest, Assault Vest
    library = sp_augment.RealSpLibrary(REG, min_samples=2)
    real = (32, 0, 1, 32, 1, 0)  # 66 points
    short = (30, 0, 0, 32, 2, 0)  # 64: the library keeps it, the candidate tops it up
    for sp in (real, real, short, short):
        assert library.add("Heatran", "assaultvest", "Modest", sp)
    cands = so.metagame_sp_candidates(REG, member, profile, limit=40, library=library)
    rows = {c.sp: c for c in cands}
    assert real in rows and rows[real].tag.startswith("real:")
    assert (32, 0, 0, 32, 2, 0) in rows  # `short` topped up to 66 into HP
    assert any(c.tag.startswith("custom:") for c in cands)
    assert all(sum(c.sp) == 66 for c in cands[1:])


# ---------------------------------------------------------------------------------------
# Stage 2: coordinate ascent on a stub scorer


class TableScorer:
    """A team's score is the sum over slots of a per-(slot, spread) table; calls are counted."""

    name = "table"

    def __init__(self, table: dict[int, dict[tuple[int, ...], float]]) -> None:
        self.table = table
        self.calls = 0

    def score(self, team: Any) -> float:
        self.calls += 1
        return sum(self.table.get(i, {}).get(row(m["sp"]), 0.0) for i, m in enumerate(team))


def opts(*rows: tuple[int, ...]) -> list[so.SpOption]:
    return [so.SpOption(r, f"o{i}") for i, r in enumerate(rows)]


A, B, C = (66, 0, 0, 0, 0, 0), (0, 66, 0, 0, 0, 0), (0, 0, 66, 0, 0, 0)


def six_with(sp: tuple[int, ...]) -> list[dict[str, Any]]:
    return [
        mon("Heatran", "flashfire", None, "Modest", ["protect"], sp_augment.sp_dict(sp)) for _ in range(6)
    ]


def test_coordinate_ascent_takes_the_best_strict_improvement_and_tags_only_changes() -> None:
    members = six_with(A)
    scorer = TableScorer({0: {A: 1.0, B: 3.0, C: 2.0}, 1: {A: 1.0, B: 1.0}, 2: {A: 0.0, C: 0.5}})
    candidates = [opts(A, B, C)] * 3 + [opts(A)] * 3
    res = so.optimize_team_sp(members, candidates, scorer, rounds=3, label="t")
    assert row(res.members[0]["sp"]) == B  # 3.0 beats 2.0 and 1.0
    assert row(res.members[1]["sp"]) == A  # a tie (1.0 vs 1.0) is not an improvement
    assert row(res.members[2]["sp"]) == C  # 0.5 > 0.0
    assert res.members[0]["spSource"] == "optimized:t" and res.members[2]["spSource"] == "optimized:t"
    assert "spSource" not in res.members[1]
    assert res.changed_slots == [0, 2]
    assert res.baseline_score == pytest.approx(1.0 + 1.0 + 0.0)
    assert res.score == pytest.approx(3.0 + 1.0 + 0.5)
    assert res.delta == pytest.approx(res.score - res.baseline_score)
    # The input is not touched.
    assert members[0]["sp"] == sp_augment.sp_dict(A) and "spSource" not in members[0]


def test_coordinate_ascent_is_monotone_and_stops_when_a_round_changes_nothing() -> None:
    members = six_with(A)
    scorer = TableScorer({0: {B: 1.0}, 1: {C: 1.0}})
    candidates = [opts(A, B)] + [opts(A, C)] + [opts(A)] * 4
    res = so.optimize_team_sp(members, candidates, scorer, rounds=5)
    assert res.rounds_run == 2 and res.converged  # round 1 improves, round 2 changes nothing
    assert res.round_scores == sorted(res.round_scores)
    assert res.round_scores == [0.0, 2.0, 2.0]
    assert [c.score_after for c in res.history] == sorted(c.score_after for c in res.history)
    # Run again from the result: nothing left to do, one round, same spreads.
    again = so.optimize_team_sp(res.members, candidates, scorer, rounds=5)
    assert again.rounds_run == 1 and again.converged and not again.history
    assert [row(m["sp"]) for m in again.members] == [row(m["sp"]) for m in res.members]
    # Members carried the tag from the first run and are left exactly so when nothing changes.
    assert again.members == res.members


def test_coordinate_ascent_revisits_a_slot_when_the_others_change() -> None:
    # Slot 0's best spread depends on slot 1's: only round 2 finds the pair (B, C).
    class Coupled:
        name = "coupled"

        def score(self, team: Any) -> float:
            a, b = row(team[0]["sp"]), row(team[1]["sp"])
            return {(A, A): 0.0, (B, A): -1.0, (A, C): 0.5, (B, C): 3.0}.get((a, b), -5.0)

    members = six_with(A)
    candidates = [opts(A, B), opts(A, C)] + [opts(A)] * 4
    one = so.optimize_team_sp(members, candidates, Coupled(), rounds=1)
    assert (row(one.members[0]["sp"]), row(one.members[1]["sp"])) == (A, C)
    assert one.rounds_run == 1 and not one.converged  # stopped by the limit while improving
    two = so.optimize_team_sp(members, candidates, Coupled(), rounds=2)
    assert (row(two.members[0]["sp"]), row(two.members[1]["sp"])) == (B, C)
    assert two.score == 3.0 and two.score > one.score


def test_coordinate_ascent_never_ends_below_the_baseline() -> None:
    members = six_with(A)
    scorer = TableScorer({0: {A: 5.0, B: 1.0, C: 2.0}})
    res = so.optimize_team_sp(members, [opts(A, B, C)] + [opts(A)] * 5, scorer)
    assert res.score == res.baseline_score and not res.history
    assert res.members == members


def test_prefilter_limits_what_the_expensive_scorer_sees() -> None:
    members = six_with(A)
    options = opts(A, B, C, (0, 0, 0, 66, 0, 0), (0, 0, 0, 0, 66, 0))
    cheap = TableScorer({0: {B: 9.0, C: 8.0, (0, 0, 0, 66, 0, 0): 1.0}})
    dear = TableScorer({0: {B: 1.0, C: 2.0, (0, 0, 0, 66, 0, 0): 100.0}})
    res = so.optimize_team_sp(
        members, [options] + [opts(A)] * 5, dear, rounds=1, prefilter=cheap, prefilter_top=2
    )
    # Only B and C (the cheap scorer's top two) reached the dear one: it never saw the 100.
    assert row(res.members[0]["sp"]) == C
    assert dear.calls == 1 + 2


def test_optimize_validates_its_inputs() -> None:
    members = six_with(A)
    with pytest.raises(ValueError, match="one candidate list"):
        so.optimize_team_sp(members, [opts(A)], TableScorer({}))
    with pytest.raises(ValueError, match="rounds"):
        so.optimize_team_sp(members, [opts(A)] * 6, TableScorer({}), rounds=0)


# ---------------------------------------------------------------------------------------
# The heuristic scorer and the full pipeline


def test_heuristic_scorer_is_deterministic_and_in_range(profile: so.MetaProfile) -> None:
    scorer = so.BulkSpeedHeuristicScorer(REG, profile)
    team = our_team()
    first = scorer.score(team)
    assert 0.0 < first < 1.0
    assert scorer.score(team) == first
    assert so.BulkSpeedHeuristicScorer(REG, profile).score(team) == first
    parts = scorer.breakdown(team)
    assert len(parts) == 6
    for p in parts:
        assert 0.0 <= p.speed <= 1.0 and 0.0 <= p.bulk <= 1.0 and 0.0 <= p.offense <= 1.0


def test_heuristic_rewards_the_obvious_improvements(profile: so.MetaProfile) -> None:
    scorer = so.BulkSpeedHeuristicScorer(REG, profile)
    base = our_team()
    # Dead Attack points on a special attacker are wasted: moving them to HP/SpD is no worse.
    heatran = dict(base[0], sp={"hp": 32, "spa": 32, "spd": 2})
    assert scorer.evaluate_member(heatran).score > scorer.evaluate_member(base[0]).score
    # Speed on a Timid Charizard beats none at all.
    fast = dict(base[4], sp={"hp": 2, "spa": 32, "spe": 32})
    slow = dict(base[4], sp={"hp": 32, "spa": 32, "spe": 2})
    assert scorer.evaluate_member(fast).speed_beat > scorer.evaluate_member(slow).speed_beat
    assert scorer.evaluate_member(fast).score > scorer.evaluate_member(slow).score
    # A Trick Room user is scored on being outsped: none beats a lot.
    torkoal_slow = dict(base[2], sp={"hp": 32, "spa": 32, "spd": 2})
    torkoal_fast = dict(base[2], sp={"hp": 2, "spa": 32, "spe": 32})
    assert scorer.evaluate_member(torkoal_slow).speed > scorer.evaluate_member(torkoal_fast).speed


def run_pipeline(profile: so.MetaProfile, **kw: Any) -> tuple[so.OptimizeResult, list[list[so.SpOption]]]:
    team = our_team()
    cands = [so.metagame_sp_candidates(REG, m, profile, limit=14) for m in team]
    scorer = so.BulkSpeedHeuristicScorer(REG, profile)
    return so.optimize_team_sp(team, cands, scorer, label="bulkspeed", **kw), cands


def test_pipeline_improves_the_flat_team_and_changes_nothing_else(profile: so.MetaProfile) -> None:
    res, _ = run_pipeline(profile, rounds=2)
    assert res.delta > 0 and res.round_scores == sorted(res.round_scores)
    assert res.changed_slots  # the flat spread is wrong for several of them
    before = our_team()
    for old, new in zip(before, res.members, strict=True):
        keep = {k: v for k, v in new.items() if k not in ("sp", "spSource")}
        assert keep == {k: v for k, v in old.items() if k != "sp"}
        if new["sp"] != old["sp"]:
            assert new["spSource"] == "optimized:bulkspeed"
            assert sum(new["sp"].values()) == REG.meta.sp_limit
        else:
            assert "spSource" not in new
    # The optimised team is still a legal roster.
    roster_from_data({"id": "o", "team": res.members}, default_id="o", reg=REG)
    # Deterministic: the same inputs give the same team.
    again, _ = run_pipeline(profile, rounds=2)
    assert again.members == res.members and again.score == res.score


def test_optimised_members_are_not_real_spread_evidence(profile: so.MetaProfile) -> None:
    res, _ = run_pipeline(profile)
    sets, read = spread_sets_from_teams(REG, [res.members])
    changed = {to_id(res.members[i]["species"]) for i in res.changed_slots}
    kept = {s[0] for s in sets}
    assert read == 1
    assert not (changed & kept)  # the re-spread members are skipped
    assert kept == {to_id(m["species"]) for m in res.members} - changed


def test_the_original_spread_is_a_candidate_so_the_score_cannot_fall(profile: so.MetaProfile) -> None:
    # Start from a team that is already the heuristic's pick: a second pass changes nothing.
    first, cands = run_pipeline(profile, rounds=4)
    scorer = so.BulkSpeedHeuristicScorer(REG, profile)
    second_cands = [so.metagame_sp_candidates(REG, m, profile, limit=14) for m in first.members]
    second = so.optimize_team_sp(first.members, second_cands, scorer, rounds=2)
    assert second.score >= first.score
    assert second.baseline_score == pytest.approx(first.score)


def test_report_and_record_describe_every_slot(profile: so.MetaProfile) -> None:
    res, _ = run_pipeline(profile)
    scorer = so.BulkSpeedHeuristicScorer(REG, profile)
    record = so.spoptimize_record(
        res,
        REG,
        profile,
        our_team(),
        label="bulkspeed",
        scorer=scorer,
        meta={"pool": "synthetic"},
        settings={"rounds": 2},
    )
    assert record["scorer"] == "heuristic" and record["delta"] > 0
    assert len(record["slots"]) == 6
    json.dumps(record)  # plain JSON
    text = so.format_report(record)
    assert "Heatran" in text and "beat%" in text
    for s in record["slots"]:
        assert 0.0 <= s["after"]["speedBeatPct"] <= 100.0
        assert s["changed"] == (s["before"]["sp"] != s["after"]["sp"])


# ---------------------------------------------------------------------------------------
# The selection scorer


def fake_solve(reg: Any, ours: Any, classes: Any, evaluate: Any) -> Any:  # noqa: ANN401
    """A value the candidate raises by taking Speed and the opponent's first member's Speed
    lowers (so the opponent matters)."""
    mine = sum(s.sp.get("spe", 0) for s in ours)
    theirs = classes[0].sets[0].sp.get("spe", 0)
    return SimpleNamespace(value=min(0.99, max(0.01, 0.4 + 0.004 * mine - 0.001 * theirs)))


def sheets() -> list[so.OpponentSheet]:
    out, skipped = so.opponent_sheets(
        REG, [{**t, "weight": w} for t, w in zip(META_TEAMS, (1, 2, 1), strict=True)]
    )
    assert not skipped
    return out


def test_selection_scorer_is_the_weighted_mean_over_opponents_and_caches() -> None:
    scorer = so.SelectionValueScorer(REG, sheets(), None, solve=fake_solve)
    team = our_team()
    got = scorer.score(team)
    expect = (
        sum(
            w
            * fake_solve(
                REG,
                roster_from_data({"id": "c", "team": team}, default_id="c", reg=REG).sets,
                [SimpleNamespace(sets=o.sets)],
                None,
            ).value
            for w, o in zip((1, 2, 1), scorer.opponents, strict=True)
        )
        / 4
    )
    assert got == pytest.approx(expect)
    assert scorer.solves == 3
    assert scorer.score(team) == got and scorer.solves == 3  # cached
    faster = [dict(m, sp={"spe": 32, "hp": 32, "spa": 2}) if i == 4 else m for i, m in enumerate(team)]
    assert scorer.score(faster) > got
    with pytest.raises(ValueError, match="no opponent"):
        so.SelectionValueScorer(REG, [], None)


def test_opponent_sheets_skip_teams_that_fail_the_roster_checks() -> None:
    broken = {
        "id": "broken",
        "team": [dict(META_TEAMS[0]["team"][0], nature="Nope")] + META_TEAMS[0]["team"][1:],
    }
    out, skipped = so.opponent_sheets(REG, [broken, META_TEAMS[1]])
    assert skipped == ["broken"] and [o.id for o in out] == ["trickroom"]


def test_subsample_is_deterministic_and_sorted() -> None:
    a = so.subsample_indices(100, 30, seed=7)
    assert a == so.subsample_indices(100, 30, seed=7)
    assert a != so.subsample_indices(100, 30, seed=8)
    assert a == sorted(a) and len(set(a)) == 30
    assert so.subsample_indices(5, 0, 1) == [0, 1, 2, 3, 4]
    assert so.subsample_indices(5, 9, 1) == [0, 1, 2, 3, 4]


def test_selection_scorer_drives_the_optimiser(profile: so.MetaProfile) -> None:
    team = our_team()
    cands = [so.metagame_sp_candidates(REG, m, profile, limit=14) for m in team]
    scorer = so.SelectionValueScorer(REG, sheets(), None, solve=fake_solve)
    heuristic = so.BulkSpeedHeuristicScorer(REG, profile)
    res = so.optimize_team_sp(team, cands, scorer, label="selection", prefilter=heuristic, prefilter_top=4)
    assert res.score > res.baseline_score  # the stub rewards Speed
    assert all(
        m["spSource"] == "optimized:selection"
        for m, old in zip(res.members, team, strict=True)
        if m["sp"] != old["sp"]
    )
    # 6 slots x 1 round x at most 4 prefiltered options, plus the baseline, per round.
    assert res.evaluations <= 1 + res.rounds_run * 6 * 4


# ---------------------------------------------------------------------------------------
# The command


def write_json(path: Path, data: Any) -> Path:  # noqa: ANN401
    path.write_bytes((json.dumps(data, indent=1) + "\n").encode("utf-8"))
    return path


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    meta = write_json(tmp_path / "meta.json", {"id": "meta", "regulation": REG_ID, "teams": META_TEAMS})
    team = write_json(
        tmp_path / "mine.json",
        {
            "id": "mine",
            "regulation": REG_ID,
            "teams": [{"id": "flat", "name": "flat", "team": OUR_SIX, "source": {"site": "synthetic"}}],
        },
    )
    return {"meta": meta, "team": team}


def assert_loadable_and_lf(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    data = json.loads(raw.decode("utf-8"))
    pool = load_pool(path)
    assert len(pool.teams) == 1
    for entry in data["teams"]:
        roster_from_data(entry, default_id=entry["id"], reg=REG)
    return data


def test_cli_heuristic_round_trip(
    files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out.json"
    argv = [
        "--team",
        str(files["team"]),
        "--team-id",
        "flat",
        "--meta-pool",
        str(files["meta"]),
        "--out",
        str(out),
        "--meta-sample",
        "0",
        "--rounds",
        "2",
    ]
    assert tool.main(argv) == 0
    data = assert_loadable_and_lf(out)
    team = data["teams"][0]
    record = team["source"]["spOptimize"]
    assert team["source"]["site"] == "synthetic"  # existing provenance kept
    assert (
        record["scorer"] == "heuristic" and record["delta"] > 0 and record["score"] > record["baselineScore"]
    )
    assert record["settings"]["candidatesPerMon"] == 14
    changed = [m for m in team["team"] if "spSource" in m]
    assert changed and all(m["spSource"] == "optimized:bulkspeed" for m in changed)
    assert {s["slot"] for s in record["slots"] if s["changed"]} == {
        i for i, m in enumerate(team["team"]) if "spSource" in m
    }
    assert all(sum(m["sp"].values()) == 66 for m in changed)
    shown = capsys.readouterr().out
    assert "scorer heuristic" in shown and "Charizard" in shown
    # Reproducible: the same arguments give the same team.
    out2 = tmp_path / "out2.json"
    argv2 = [*argv]
    argv2[argv2.index("--out") + 1] = str(out2)
    assert tool.main(argv2) == 0
    assert json.loads(out2.read_bytes())["teams"] == data["teams"]


def test_cli_by_index_and_dry_run_writes_nothing(
    files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "never.json"
    argv = [
        "--team",
        str(files["team"]),
        "--team-index",
        "0",
        "--meta-pool",
        str(files["meta"]),
        "--out",
        str(out),
        "--dry-run",
        "--meta-sample",
        "2",
    ]
    assert tool.main(argv) == 0
    assert not out.exists()
    assert "dry run" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # neither --team-id nor --team-index
        tool.main(["--team", str(files["team"]), "--meta-pool", str(files["meta"]), "--dry-run"])
    with pytest.raises(SystemExit):  # no --out and no --dry-run
        tool.main(["--team", str(files["team"]), "--team-id", "flat", "--meta-pool", str(files["meta"])])
    with pytest.raises(SystemExit):  # an id the file does not have
        tool.main(
            [
                "--team",
                str(files["team"]),
                "--team-id",
                "nope",
                "--meta-pool",
                str(files["meta"]),
                "--dry-run",
            ]
        )


def test_cli_reads_a_paste_and_uses_spread_pools(files: dict[str, Path], tmp_path: Path) -> None:
    def titled(table: dict[str, Any], key: str) -> str:
        return table[to_id(key)].name

    blocks = []
    for m in OUR_SIX:
        sp = " / ".join(
            f"{v} {label}"
            for (stat, v), label in zip(
                ((s, m["sp"].get(s, 0)) for s in STAT_IDS),
                ("HP", "Atk", "Def", "SpA", "SpD", "Spe"),
                strict=True,
            )
            if v
        )
        blocks.append(
            "\n".join(
                [
                    f"{REG.species[to_id(m['species'])].name} @ {titled(REG.items, m['item'])}",
                    f"Ability: {titled(REG.abilities, m['ability'])}",
                    f"EVs: {sp}",
                    f"{m['nature']} Nature",
                    *(f"- {titled(REG.moves, mv)}" for mv in m["moves"]),
                ]
            )
        )
    paste = tmp_path / "mine.txt"
    paste.write_bytes(("\n\n".join(blocks) + "\n").encode("utf-8"))
    out = tmp_path / "from_paste.json"
    argv = [
        "--paste",
        str(paste),
        "--meta-pool",
        str(files["meta"]),
        "--out",
        str(out),
        "--spread-pools",
        str(files["meta"]),
        "str-not-there",
        "--min-samples",
        "1",
    ]
    assert tool.main(argv) == 0
    data = assert_loadable_and_lf(out)
    assert data["teams"][0]["source"]["spOptimize"]["settings"]["spreadPools"] == ["meta"]
    assert data["teams"][0]["source"]["site"] == "paste"


def test_cli_selection_scorer_with_a_stubbed_solver(
    files: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: dict[str, Any] = {}

    def build(
        args: Any, reg: Any, opponent_sheets: list[so.OpponentSheet], say: Any
    ) -> so.SelectionValueScorer:  # noqa: ANN401
        built["sheets"] = [s.id for s in opponent_sheets]
        built["args"] = args
        return so.SelectionValueScorer(reg, opponent_sheets, None, solve=fake_solve)

    monkeypatch.setattr(tool, "build_selection_scorer", build)
    out = tmp_path / "selection.json"
    argv = [
        "--team",
        str(files["team"]),
        "--team-id",
        "flat",
        "--meta-pool",
        str(files["meta"]),
        "--scorer",
        "selection",
        "--meta-sample",
        "2",
        "--seed",
        "3",
        "--prefilter-top",
        "4",
        "--candidates-per-mon",
        "10",
        "--out",
        str(out),
    ]
    assert tool.main(argv) == 0
    data = assert_loadable_and_lf(out)
    record = data["teams"][0]["source"]["spOptimize"]
    assert record["scorer"] == "selection" and record["delta"] > 0
    assert record["meta"]["scored"] == 2 and len(built["sheets"]) == 2
    assert record["settings"]["prefilterTop"] == 4 and record["settings"]["candidatesPerMon"] == 10
    expected = so.subsample_indices(3, 2, 3)
    assert built["sheets"] == [META_TEAMS[i]["id"] for i in expected]
    assert any(m.get("spSource") == "optimized:selection" for m in data["teams"][0]["team"])


def test_cli_rejects_a_regulation_mismatch(files: dict[str, Path], tmp_path: Path) -> None:
    other = write_json(
        tmp_path / "other.json",
        {
            "id": "other",
            "regulation": "gen9championsvgc2026regmc",
            "teams": [{"id": "flat", "team": OUR_SIX}],
        },
    )
    assert (
        tool.main(["--team", str(other), "--team-id", "flat", "--meta-pool", str(files["meta"]), "--dry-run"])
        == 1
    )
