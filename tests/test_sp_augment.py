"""`pokeuraou.sp_augment` and `tools/augment_pool_sp.py`: the 3-tier hybrid SP rule.

Offline and synthetic: the pools here are built in the test (the spreads are made up to tell
the tiers apart, not real teams) and the regulation is the committed Reg M-D dump.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from pokeuraou import sp_augment as sa
from pokeuraou.pool import load_pool
from pokeuraou.rankedentry import spread_sets_from_teams
from pokeuraou.regulation import STAT_IDS, load_regulation
from pokeuraou.teams import roster_from_data

from ._harness import load_tool

REG_ID = "gen9championsvgc2026regmd"
REG = load_regulation(REG_ID)
tool = load_tool("augment_pool_sp")

#: Spreads (hp, atk, def, spa, spd, spe) that tell Heatran builds apart.
HEATRAN_VEST = (32, 0, 0, 32, 2, 0)
HEATRAN_VEST_B = (24, 0, 4, 32, 6, 0)
HEATRAN_SCARF = (2, 0, 0, 32, 0, 32)
HEATRAN_NATURE_ONLY = (16, 0, 10, 20, 10, 10)


def sp_of(values: tuple[int, ...]) -> dict[str, int]:
    return sa.sp_dict(values)


def mon(species: str, ability: str, item: str | None, nature: str, moves: list[str],
        sp: dict[str, int] | None = None, source: str | None = "neutral") -> dict[str, Any]:
    out: dict[str, Any] = {
        "species": species, "ability": ability, "item": item, "nature": nature,
        "moves": moves, "sp": sp if sp is not None else {"hp": 32, "atk": 32, "spe": 2},
    }
    if source:
        out["spSource"] = source
    return out


SIX: list[tuple[str, str, str, str, list[str]]] = [
    ("Heatran", "flashfire", "assaultvest", "Modest", ["heatwave", "earthpower", "flamethrower", "protect"]),
    ("Rillaboom", "grassysurge", "lifeorb", "Adamant", ["woodhammer", "grassyglide", "fakeout", "protect"]),
    ("Torkoal", "drought", "leftovers", "Quiet", ["heatwave", "trickroom", "protect", "earthpower"]),
    ("Farigiraf", "armortail", "sitrusberry", "Relaxed", ["trickroom", "hypervoice", "psychic", "protect"]),
    ("Charizard", "blaze", "focussash", "Timid", ["heatwave", "flamethrower", "protect", "dracometeor"]),
    ("Incineroar", "intimidate", "rockyhelmet", "Careful",
     ["fakeout", "flareblitz", "partingshot", "knockoff"]),
]


def team(team_id: str, *, source: str | None = "neutral", sp: dict[str, int] | None = None,
         overrides: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    members = [mon(s, a, i, n, m, sp, source) for s, a, i, n, m in SIX]
    for index, change in (overrides or {}).items():
        members[index].update(change)
    return {"id": team_id, "name": team_id, "team": members, "source": {"site": "synthetic"}}


def pool(teams: list[dict[str, Any]], pool_id: str = "synthetic") -> dict[str, Any]:
    return {"id": pool_id, "name": pool_id, "regulation": REG_ID, "teams": teams}


def library(*sets: tuple[str, str | None, str, tuple[int, ...]], min_samples: int = 3) -> sa.RealSpLibrary:
    lib = sa.RealSpLibrary(REG, min_samples=min_samples)
    for species, item, nature, sp in sets:
        assert lib.add(species, item, nature, sp)
    return lib


def valid(sp: dict[str, int]) -> bool:
    return sum(sp.values()) == REG.meta.sp_limit and all(
        0 <= v <= REG.meta.sp_per_stat_max for v in sp.values()
    ) and set(sp) <= set(STAT_IDS)


# ---------------------------------------------------------------------------------------
# Tier 1: the hierarchy


def test_item_beats_nature_for_the_same_species() -> None:
    lib = library(
        *[("heatran", "assaultvest", "Modest", HEATRAN_VEST)] * 3,
        *[("heatran", "choicescarf", "Modest", HEATRAN_SCARF)] * 3,
    )
    vest = sa.candidate_spreads(REG, lib, "heatran", "Modest", "assaultvest", ["heatwave"])
    scarf = sa.candidate_spreads(REG, lib, "heatran", "Modest", "choicescarf", ["heatwave"])
    assert [c.sp for c in vest] == [HEATRAN_VEST] and vest[0].tag == "real:item+nature"
    assert [c.sp for c in scarf] == [HEATRAN_SCARF] and scarf[0].tag == "real:item+nature"
    # the old (species, nature) rule would have given both the same, commonest, one
    assert lib.resolve("heatran", None, "Modest").level == "nature"


def test_the_levels_are_tried_in_order() -> None:
    lib = library(
        *[("heatran", "assaultvest", "Modest", HEATRAN_VEST)] * 3,
        *[("heatran", "choicespecs", "Timid", HEATRAN_SCARF)] * 3,
        *[("heatran", "leftovers", "Modest", HEATRAN_NATURE_ONLY)] * 3,
        *[("heatran", "sitrusberry", "Bold", HEATRAN_VEST_B)] * 3,
    )
    assert lib.resolve("heatran", "assaultvest", "Modest").tag == "real:item+nature"
    # (species, item): the vest was only seen with Modest; Timid asks for the item's bucket
    item = lib.resolve("heatran", "assaultvest", "Timid")
    assert (item.level, item.tag, dict(item.dist)) == ("item", "real:item", {HEATRAN_VEST: 3})
    # (species, nature): nobody played Modest Heatran with a Choice Scarf except the pool's three others
    nature = lib.resolve("heatran", "choicescarf", "Modest")
    assert nature.tag == "real:nature" and nature.n == 6
    # (species): no Adamant Heatran and no such item
    species = lib.resolve("heatran", "choicescarf", "Adamant")
    assert species.tag == "real:species" and species.n == 12
    assert lib.resolve("garchomp", "choicescarf", "Jolly").tag is None


def test_item_bucket_prefers_natures_with_the_same_effect() -> None:
    lib = library(
        ("heatran", "choicespecs", "Timid", HEATRAN_SCARF),
        ("heatran", "choicespecs", "Timid", HEATRAN_SCARF),
        ("heatran", "choicespecs", "Timid", HEATRAN_SCARF),
        ("heatran", "choicespecs", "Modest", HEATRAN_VEST),
        ("heatran", "choicespecs", "Modest", HEATRAN_VEST),
    )
    # Jolly (Speed up, Sp. Atk down) matches neither: all five natures' spreads
    assert lib.resolve("heatran", "choicespecs", "Jolly").n == 5
    # Hasty-effect natures: Timid's twin (+Spe -Atk) only: a Timid-effect nature reads Timid's alone
    like = lib.resolve("heatran", "choicespecs", "Timid")
    assert like.level == "item+nature" and dict(like.dist) == {HEATRAN_SCARF: 3}


def test_min_samples_decides_the_level() -> None:
    sets = [("heatran", "assaultvest", "Modest", HEATRAN_VEST)] * 2
    assert library(*sets, min_samples=2).resolve("heatran", "assaultvest", "Modest").tag == "real:item+nature"
    assert library(*sets, min_samples=3).resolve("heatran", "assaultvest", "Modest").tag is None


def test_add_pool_skips_what_is_not_evidence() -> None:
    real = team("real", source=None, sp=sp_of(HEATRAN_VEST))
    # a rule filled this team's spreads; the same six pasted twice (two pools) counts once
    filled = team("filled", source="pool-nature", sp=sp_of(HEATRAN_SCARF))
    bad = team("bad", source=None, sp={"hp": 40})
    zero = team("zero", source=None, sp={})
    lib = sa.RealSpLibrary(REG)
    lib.add_pool(pool([real, filled, bad, zero]))
    lib.add_pool(pool([real]))
    s = lib.stats
    assert s.sets == 6 and s.teams_duplicate == 1
    assert s.skipped_rule_filled == 6 and s.skipped_invalid == 12
    assert set(lib._by_species) == {"heatran", "rillaboom", "torkoal", "farigiraf", "charizard", "incineroar"}


def test_variants_of_one_six_count_each_set_once() -> None:
    first = team("a", source=None, sp=sp_of(HEATRAN_VEST))
    # same six species, one member differs: Heatran's set repeats and must not count twice
    second = team("b", source=None, sp=sp_of(HEATRAN_VEST), overrides={5: {"nature": "Adamant"}})
    deduped = sa.RealSpLibrary(REG)
    deduped.add_pool(pool([first, second]))
    counted = sa.RealSpLibrary(REG, dedup_variants=False)
    counted.add_pool(pool([first, second]))
    key = (REG.species["heatran"].id, "assaultvest", "Modest")
    assert deduped._by_in[key][HEATRAN_VEST] == 1
    assert counted._by_in[key][HEATRAN_VEST] == 2


# ---------------------------------------------------------------------------------------
# Tier 2: custom spreads


@pytest.mark.parametrize("species", [
    "heatran", "rillaboom", "torkoal", "farigiraf", "charizard", "incineroar", "garchomp", "gengar",
    "dragapult", "sneasler", "grimmsnarl", "kingambit", "whimsicott", "hatterene", "gholdengo",
    "dragonite", "tyranitar",
])
@pytest.mark.parametrize("nature", ["Adamant", "Modest", "Timid", "Quiet", "Careful", "Bold", "Hardy"])
@pytest.mark.parametrize("item", [None, "assaultvest", "choicescarf", "focussash", "lifeorb", "sitrusberry"])
def test_custom_candidates_are_legal_and_distinct(species: str, nature: str, item: str | None) -> None:
    moves = ["trickroom", "protect", "tailwind"] if species == "hatterene" else []
    got = sa.custom_sp_candidates(REG, species, nature, item, moves)
    assert 3 <= len(got) <= sa.MAX_CUSTOM
    assert len({tuple(sorted(c.sp.items())) for c in got}) == len(got)
    assert all(valid(c.sp) for c in got)
    assert abs(sum(c.weight for c in got) - 1.0) < 1e-9
    assert all(a.weight >= b.weight for a, b in zip(got, got[1:], strict=False))
    assert all(c.tag.startswith("custom:") for c in got)


def test_trick_room_sets_keep_zero_speed() -> None:
    # a Speed-lowering nature: nothing gets Speed, Trick Room or not
    lowered = sa.custom_sp_candidates(REG, "torkoal", "Quiet", "leftovers", ["heatwave", "protect"])
    assert all("spe" not in c.sp for c in lowered)
    # the Trick Room move on a neutral nature: the no-Speed builds outweigh every other
    setter = sa.custom_sp_candidates(REG, "farigiraf", "Relaxed", "sitrusberry", ["trickroom", "hypervoice"])
    assert "spe" not in setter[0].sp
    slow = sum(c.weight for c in setter if "spe" not in c.sp)
    assert slow > 0.7 and any(c.role.startswith("trickroom") for c in setter)


def test_assault_vest_gets_bulk_and_sash_gets_a_fast_sweeper() -> None:
    vest = sa.custom_sp_candidates(REG, "heatran", "Modest", "assaultvest", ["heatwave", "earthpower"])
    assert vest[0].role == sa.ROLE_BULKY_OFFENSE
    assert vest[0].sp["hp"] + vest[0].sp.get("spd", 0) >= 32 and vest[0].sp["spa"] == 32
    sash = sa.custom_sp_candidates(REG, "charizard", "Timid", "focussash", ["heatwave", "flamethrower"])
    assert sash[0].role == sa.ROLE_FAST_SWEEPER
    assert sash[0].sp == {"hp": 2, "spa": 32, "spe": 32}
    scarf = sa.custom_sp_candidates(REG, "heatran", "Modest", "choicescarf", ["heatwave"])
    assert scarf[0].role == sa.ROLE_FAST_SWEEPER


def test_the_wrong_attacking_stat_gets_nothing() -> None:
    physical = sa.custom_sp_candidates(
        REG, "rillaboom", "Adamant", "lifeorb", ["woodhammer", "grassyglide", "fakeout"]
    )
    assert all(c.sp.get("spa", 0) == 0 for c in physical) and physical[0].sp["atk"] == 32
    special = sa.custom_sp_candidates(
        REG, "heatran", "Modest", "lifeorb", ["heatwave", "earthpower", "protect"]
    )
    assert all(c.sp.get("atk", 0) == 0 for c in special) and special[0].sp["spa"] == 32
    # a physical-only set whose nature boosts Sp. Atk still invests in Attack
    odd = sa.custom_sp_candidates(REG, "rillaboom", "Modest", "lifeorb", ["woodhammer", "grassyglide"])
    assert all(c.sp.get("spa", 0) == 0 for c in odd)


def test_a_support_set_invests_in_bulk_and_speed_control() -> None:
    got = sa.custom_sp_candidates(
        REG, "whimsicott", "Timid", "leftovers", ["tailwind", "taunt", "protect", "helpinghand"]
    )
    assert all(c.sp.get("atk", 0) == 0 and c.sp.get("spa", 0) == 0 for c in got)
    assert got[0].role == sa.ROLE_SUPPORT_SPEED and got[0].sp["spe"] == 32
    assert any(c.sp["hp"] >= 32 for c in got)


def test_a_mega_stone_reads_the_mega_forms_stats() -> None:
    plain = sa._role(REG, "charizard", "Timid", "focussash", ["heatwave"])
    mega = sa._role(REG, "charizard", "Timid", "charizarditey", ["heatwave"])
    assert plain.base["spa"] == 109 and mega.base["spa"] > 109
    assert valid(sa.custom_sp_candidates(REG, "charizard", "Timid", "charizarditey", ["heatwave"])[0].sp)


def test_sparse_real_data_is_blended_not_replaced() -> None:
    lib = library(("heatran", "assaultvest", "Modest", HEATRAN_VEST))
    got = sa.candidate_spreads(REG, lib, "heatran", "Modest", "assaultvest", ["heatwave", "earthpower"])
    real = [c for c in got if c.tag.startswith("real:")]
    custom = [c for c in got if c.tag.startswith("custom:")]
    assert [c.tag for c in real] == ["real:item+nature"] and real[0].sp == HEATRAN_VEST
    assert len(custom) >= 3 and abs(sum(c.weight for c in got) - 1.0) < 1e-9
    assert all(valid(c.as_dict()) for c in custom)
    # nothing real at all: custom spreads only, several of them (never one neutral spread)
    none = sa.candidate_spreads(REG, library(), "heatran", "Modest", "assaultvest", ["heatwave"])
    assert len(none) >= 3 and all(c.tag.startswith("custom:") for c in none)


def test_a_real_fallback_bucket_joins_the_blend_at_half_weight() -> None:
    lib = library(*[("heatran", "leftovers", "Modest", HEATRAN_NATURE_ONLY)] * 4)
    got = sa.candidate_spreads(REG, lib, "heatran", "Modest", "assaultvest", ["heatwave"])
    fallback = [c for c in got if c.tag == "real:nature"]
    assert [c.sp for c in fallback] == [HEATRAN_NATURE_ONLY]
    assert abs(fallback[0].weight - (1.5 / (1.5 + 3.0))) < 1e-9


# ---------------------------------------------------------------------------------------
# Tier 3: perturbation


def test_perturb_sp_keeps_the_total_the_caps_and_the_frozen_stats() -> None:
    rng = random.Random(7)
    bases = [HEATRAN_VEST, HEATRAN_SCARF, HEATRAN_NATURE_ONLY, (32, 32, 2, 0, 0, 0), (0, 0, 0, 0, 0, 32)]
    moved = 0
    for base in bases:
        before = sp_of(base)
        for delta in (1, 3, 8):
            for _ in range(200):
                after = sa.perturb_sp(before, rng, delta=delta, never_add=("spe", "atk"))
                full = {s: after.get(s, 0) for s in STAT_IDS}
                assert sum(full.values()) == sum(base)
                assert min(full.values()) >= 0 and max(full.values()) <= 32
                assert full["spe"] <= base[5] and full["atk"] <= base[1]
                gap = sum(abs(full[s] - base[i]) for i, s in enumerate(STAT_IDS))
                assert gap <= 2 * delta
                moved += full != dict(zip(STAT_IDS, base, strict=True))
    assert moved > 1000


def test_perturb_sp_returns_the_input_when_nothing_can_move() -> None:
    full = {s: 11 for s in STAT_IDS}
    rng = random.Random(0)
    got = sa.perturb_sp(full, rng, delta=3, never_add=STAT_IDS)
    assert got == full and got is not full


def test_frozen_stats_follow_the_set() -> None:
    tr = sa.frozen_stats(REG, "Quiet", ["heatwave", "trickroom"], {"hp": 32, "spa": 32, "def": 2})
    assert tr == {"spe", "atk"}
    assert "spe" not in sa.frozen_stats(REG, "Quiet", ["heatwave"], {"hp": 30, "spa": 32, "spe": 4})
    assert sa.frozen_stats(REG, "Adamant", ["woodhammer"], {"atk": 32}) == {"spa"}
    assert sa.frozen_stats(REG, "Adamant", ["woodhammer", "heatwave"], {"atk": 32}) == frozenset()


def test_perturbed_members_are_tagged_and_keep_their_invariants() -> None:
    lib = library(*[("torkoal", "leftovers", "Quiet", (32, 0, 2, 32, 0, 0))] * 3,
                  *[("rillaboom", "lifeorb", "Adamant", (4, 32, 0, 0, 0, 30))] * 3)
    out = sa.augment_entry(team("t"), REG, lib, perturb_rate=1.0, perturb_delta=3, seed=5)
    assert len(out) == 1
    for member, info in zip(out[0]["team"], out[0]["source"]["spAssignments"], strict=True):
        if info["tag"] == sa.TAG_PERTURBED:
            assert member["spSource"] == sa.TAG_PERTURBED and "from" in info
        assert valid(member["sp"])
        if member["species"] == "Torkoal":
            assert "spe" not in member["sp"]
        if member["species"] == "Rillaboom":
            assert "spa" not in member["sp"]
    assert any(i["tag"] == sa.TAG_PERTURBED for i in out[0]["source"]["spAssignments"])


# ---------------------------------------------------------------------------------------
# Teams: variants, provenance, kept spreads


def test_variants_draw_the_spreads_in_proportion_and_the_first_is_the_mode() -> None:
    lib = library(
        *[("heatran", "assaultvest", "Modest", HEATRAN_VEST)] * 6,
        *[("heatran", "assaultvest", "Modest", HEATRAN_VEST_B)] * 3,
    )
    stats = sa.AugmentStats()
    out = sa.augment_entry(team("t"), REG, lib, variants=8, seed=3, stats=stats)
    heatran = [tuple(v["team"][0]["sp"].get(s, 0) for s in STAT_IDS) for v in out]
    assert heatran[0] == HEATRAN_VEST
    assert {HEATRAN_VEST, HEATRAN_VEST_B} <= set(heatran)
    assert [v["id"] for v in out] == [f"t__sp{i}" for i in range(len(out))]
    assert len({json.dumps([m["sp"] for m in v["team"]], sort_keys=True) for v in out}) == len(out) == 8
    assert stats.variants_made == 8 and stats.short_teams == 0
    # a deterministic function of the seed
    again = sa.augment_entry(team("t"), REG, lib, variants=8, seed=3)
    assert [v["team"] for v in again] == [v["team"] for v in out]


def test_one_variant_keeps_the_id_and_is_the_mode() -> None:
    lib = library(*[("heatran", "assaultvest", "Modest", HEATRAN_VEST)] * 3)
    (only,) = sa.augment_entry(team("keep"), REG, lib)
    assert only["id"] == "keep" and only["team"][0]["sp"] == sp_of(HEATRAN_VEST)
    assert only["team"][0]["spSource"] == "real:item+nature"


def test_provenance_separates_the_tiers() -> None:
    lib = library(*[("heatran", "assaultvest", "Modest", HEATRAN_VEST)] * 3)
    (out,) = sa.augment_entry(team("p"), REG, lib)
    info = out["source"]["spAssignments"]
    assert out["source"]["site"] == "synthetic" and out["source"]["spAugment"]["of"] == "p"
    assert info[0] == {"species": "Heatran", "tag": "real:item+nature", "n": 3}
    assert all(i["tag"].startswith("custom:") for i in info[1:])
    assert [m["spSource"] for m in out["team"]] == [i["tag"] for i in info]
    # every assigned member is "not evidence" to the real-spread readers
    spreads, _read = spread_sets_from_teams(REG, [out["team"]])
    assert spreads == []
    roster_from_data({**out, "regulation": REG_ID}, default_id="p", reg=REG)


def test_pasted_spreads_are_kept_unless_asked() -> None:
    lib = library(*[("heatran", "assaultvest", "Modest", HEATRAN_VEST)] * 3)
    pasted = team("k", source=None, sp=sp_of(HEATRAN_SCARF))
    (kept,) = sa.augment_entry(pasted, REG, lib)
    assert all(m["sp"] == sp_of(HEATRAN_SCARF) and "spSource" not in m for m in kept["team"])
    assert {i["tag"] for i in kept["source"]["spAssignments"]} == {"kept"}
    (redone,) = sa.augment_entry(pasted, REG, lib, reassign_real=True)
    assert redone["team"][0]["sp"] == sp_of(HEATRAN_VEST)
    # the input team is never touched
    assert pasted["team"][0]["sp"] == sp_of(HEATRAN_SCARF) and "spAugment" not in pasted["source"]


def test_a_team_with_one_possible_spread_returns_fewer_variants() -> None:
    pasted = team("one", source=None, sp=sp_of(HEATRAN_SCARF))
    stats = sa.AugmentStats()
    out = sa.augment_entry(pasted, REG, library(), variants=4, stats=stats)
    assert len(out) == 1 and out[0]["id"] == "one__sp0" and stats.short_teams == 1


# ---------------------------------------------------------------------------------------
# The command


def write(path: Path, data: dict[str, Any]) -> Path:
    path.write_bytes((json.dumps(data, indent=1) + "\n").encode("utf-8"))
    return path


def test_cli_round_trips_through_the_pool_and_roster_loaders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = pool([
        team("r1", source=None, sp=sp_of(HEATRAN_VEST)),
        team("r2", source=None, sp=sp_of(HEATRAN_VEST), overrides={5: {"nature": "Adamant"}}),
        team("r3", source=None, sp=sp_of(HEATRAN_VEST_B), overrides={4: {"nature": "Modest"}}),
    ], "ref")
    source = pool([team("a"), team("b", overrides={0: {"nature": "Bold"}})], "in")
    ref_path = write(tmp_path / "ref.json", reference)
    in_path = write(tmp_path / "in.json", source)
    out_path = tmp_path / "out.json"
    code = tool.main([
        "--in", str(in_path), "--out", str(out_path), "--spread-pools", str(ref_path), "missing-pool",
        "--variants", "3", "--perturb-rate", "0.3", "--seed", "4", "--no-dedup-variants",
    ])
    assert code == 0
    raw = out_path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    loaded = load_pool(out_path)
    assert len(loaded) == len(json.loads(raw)["teams"]) > 2
    assert len({t.id for t in loaded.teams}) == len(loaded)
    data = json.loads(raw)
    assert data["id"] == "out" and data["spAugment"]["missingSpreadPools"] == ["missing-pool"]
    tags = Counter(i["tag"] for t in data["teams"] for i in t["source"]["spAssignments"])
    assert any(t.startswith("real:") for t in tags) and any(t.startswith("custom:") for t in tags)
    assert sum(tags.values()) == 6 * len(data["teams"]) == data["spAugment"]["stats"]["members"]
    assert all(
        (m.get("spSource") or "kept") == i["tag"]
        for t in data["teams"] for m, i in zip(t["team"], t["source"]["spAssignments"], strict=True)
    )
    printed = capsys.readouterr()
    assert "tiers" in printed.out and "missing-pool" in printed.err
    assert {t["id"] for t in data["teams"]} >= {"a__sp0", "b__sp0"}
    # the input file is not modified
    assert json.loads(in_path.read_bytes()) == source


def test_cli_single_variant_replaces_in_place_and_stops_on_a_broken_team(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = write(tmp_path / "good.json", pool([team("a"), team("b")], "good"))
    out = tmp_path / "good-sp.json"
    assert tool.main(["--in", str(good), "--out", str(out), "--spread-pools"]) == 0
    assert [t.id for t in load_pool(out).teams] == ["a", "b"]
    assert "WARNING" not in capsys.readouterr().err
    broken = team("c")
    broken["team"][0]["moves"] = ["notamove"]
    bad = write(tmp_path / "bad.json", pool([team("a"), broken], "bad"))
    assert tool.main(["--in", str(bad), "--out", str(tmp_path / "bad-sp.json"), "--spread-pools"]) == 1
    assert not (tmp_path / "bad-sp.json").exists()
    assert "refusing to write" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------
# Move category: multi-hit weighing and the dead-stat filter on real pastes


def test_multihit_moves_count_as_real_attacks_but_light_single_hits_do_not() -> None:
    for move in ("dualwingbeat", "scaleshot", "tripleaxel", "dragondarts", "populationbomb"):
        prof = sa.offense_profile(REG, [move])
        assert prof.physical == 1, move
    assert sa.offense_profile(REG, ["twinbeam"]).special == 1
    for move in ("fakeout", "nuzzle", "feint"):
        assert not sa.offense_profile(REG, [move]).known, move
    assert sa.effective_power(REG.moves["dualwingbeat"]) == 80
    assert sa.effective_power(REG.moves["scaleshot"]) == 50
    assert sa.effective_power(REG.moves["fakeout"]) == 40


def test_dead_offense_stats_by_category() -> None:
    assert sa.dead_offense_stats(REG, ["earthpower", "protect"]) == {"atk"}
    assert sa.dead_offense_stats(REG, ["dragonclaw", "protect"]) == {"spa"}
    assert sa.dead_offense_stats(REG, ["overheat", "dualwingbeat"]) == frozenset()
    assert sa.dead_offense_stats(REG, ["protect", "tailwind"]) == frozenset()
    assert sa.dead_offense_stats(REG, []) == frozenset()


CHOMP_ATK = (2, 32, 0, 0, 0, 32)
CHOMP_SPA = (2, 0, 0, 32, 0, 32)
SPECIAL_CHOMP_MOVES = ["earthpower", "dragonpulse", "powergem", "protect"]


def test_a_special_attacker_never_takes_an_attack_paste() -> None:
    lib = library(*[("garchomp", "lifeorb", "Modest", CHOMP_ATK)] * 3,
                  *[("garchomp", "lifeorb", "Modest", CHOMP_SPA)] * 2)
    got = sa.candidate_spreads(REG, lib, "garchomp", "Modest", "lifeorb", SPECIAL_CHOMP_MOVES)
    assert all(c.sp[1] == 0 for c in got)
    assert got[0].sp == CHOMP_SPA and got[0].tag.startswith("real:")
    # With no moves the behaviour is unchanged: the commonest paste, atk and all.
    same = sa.candidate_spreads(REG, lib, "garchomp", "Modest", "lifeorb")
    assert [c.sp for c in same] == [CHOMP_ATK, CHOMP_SPA]


def test_all_pastes_dead_falls_back_to_custom_candidates() -> None:
    lib = library(*[("garchomp", "lifeorb", "Modest", CHOMP_ATK)] * 4)
    got = sa.candidate_spreads(REG, lib, "garchomp", "Modest", "lifeorb", SPECIAL_CHOMP_MOVES)
    assert got and all(c.sp[1] == 0 for c in got)
    assert all(c.tag.startswith("custom:") for c in got)
    assert abs(sum(c.weight for c in got) - 1.0) < 1e-9


def test_a_filtered_bucket_below_min_samples_blends_in_custom() -> None:
    lib = library(*[("garchomp", "lifeorb", "Modest", CHOMP_ATK)] * 3,
                  ("garchomp", "lifeorb", "Modest", CHOMP_SPA))
    got = sa.candidate_spreads(REG, lib, "garchomp", "Modest", "lifeorb", SPECIAL_CHOMP_MOVES)
    assert all(c.sp[1] == 0 for c in got)
    tags = {c.tag.split(":")[0] for c in got}
    assert tags == {"real", "custom"} and any(c.sp == CHOMP_SPA for c in got)


def test_a_physical_attacker_never_takes_a_special_attack_paste() -> None:
    lib = library(*[("dragapult", "choicescarf", "Jolly", CHOMP_SPA)] * 3,
                  *[("dragapult", "choicescarf", "Jolly", CHOMP_ATK)] * 3)
    got = sa.candidate_spreads(REG, lib, "dragapult", "Jolly", "choicescarf",
                               ["dragondarts", "phantomforce", "uturn", "protect"])
    assert got and all(c.sp[3] == 0 for c in got)
    assert got[0].sp == CHOMP_ATK


def test_a_mixed_attacker_keeps_both_attack_pastes() -> None:
    lib = library(*[("talonflame", "sitrusberry", "Jolly", CHOMP_ATK)] * 2,
                  *[("talonflame", "sitrusberry", "Jolly", CHOMP_SPA)] * 2)
    got = sa.candidate_spreads(REG, lib, "talonflame", "Jolly", "sitrusberry",
                               ["overheat", "dualwingbeat", "protect", "tailwind"])
    assert {c.sp for c in got} == {CHOMP_ATK, CHOMP_SPA}
