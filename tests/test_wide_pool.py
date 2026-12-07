"""`pokeuraou.widepool` and `tools/wide_pool.py`: dedup, leak-free splits, perturbation.

Synthetic fixtures only (no `data/`): Limitless ``decklist`` rows in the API's shape and a
cache directory written to ``tmp_path``. They exercise the rules and are not real teams.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from pokeuraou import widepool
from pokeuraou.rankedentry import FieldPrior
from pokeuraou.regulation import load_regulation, to_id
from pokeuraou.standings import Standings, TeamMember, TournamentTeam
from pokeuraou.teams import roster_from_data

from ._harness import load_tool

REG = "gen9championsvgc2026regmd"
MD = load_regulation(REG)
tool = load_tool("wide_pool")


# ---------------------------------------------------------------------------------------
# Fixtures


def member(
    species: str,
    ability: str,
    item: str | None,
    nature: str,
    moves: list[str],
    sp: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "species": MD.species[species].name,
        "ability": ability,
        "item": item,
        "nature": nature,
        "moves": moves,
        "sp": sp or {"hp": 32, "atk": 32, "spe": 2},
    }


CORE = [
    member("charizard", "blaze", "charizarditey", "Modest", ["heatwave", "airslash", "solarbeam", "protect"]),
    member(
        "garchomp",
        "roughskin",
        "choiceband",
        "Jolly",
        ["earthquake", "rockslide", "dragonclaw", "stompingtantrum"],
    ),
    member("dondozo", "oblivious", "leftovers", "Adamant", ["wavecrash", "orderup", "protect", "earthquake"]),
    member(
        "tatsugiri", "commander", "focussash", "Modest", ["dracometeor", "muddywater", "protect", "icywind"]
    ),
    member(
        "incineroar",
        "intimidate",
        "sitrusberry",
        "Careful",
        ["fakeout", "flareblitz", "knockoff", "partingshot"],
    ),
]
SIXTH = {
    "heatran": member(
        "heatran", "flashfire", "heatranite", "Modest", ["heatwave", "earthpower", "protect", "flashcannon"]
    ),
    "rillaboom": member(
        "rillaboom",
        "grassysurge",
        "assaultvest",
        "Adamant",
        ["fakeout", "grassyglide", "woodhammer", "uturn"],
    ),
    "sneasler": member(
        "sneasler", "unburden", "whiteherb", "Jolly", ["fakeout", "closecombat", "direclaw", "protect"]
    ),
    "gholdengo": member(
        "gholdengo",
        "goodasgold",
        "choicespecs",
        "Modest",
        ["makeitrain", "shadowball", "nastyplot", "protect"],
    ),
    "kingambit": member(
        "kingambit",
        "defiant",
        "blackglasses",
        "Adamant",
        ["kowtowcleave", "suckerpunch", "ironhead", "protect"],
    ),
}


def team(sixth: str = "heatran", **edit: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """CORE + one sixth member; ``edit`` maps a species id to field changes."""
    out = [json.loads(json.dumps(m)) for m in [*CORE, SIXTH[sixth]]]
    for m in out:
        for k, v in edit.get(to_id(m["species"]), {}).items():
            m[k] = v
    return out


def entry(t: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": widepool.entry_id(t, "l"), "name": "fixture", "team": t, "source": {}}


def prior_from(teams: list[list[dict[str, Any]]]) -> FieldPrior:
    field = [
        TournamentTeam(
            f"t:{i}",
            i + 1,
            "",
            1,
            0,
            False,
            False,
            tuple(
                TeamMember(to_id(m["species"]), m["ability"], m["item"], m["nature"], tuple(m["moves"]))
                for m in t
            ),
        )
        for i, t in enumerate(teams)
    ]
    sets = [
        (
            to_id(m["species"]),
            m["nature"],
            tuple(int(m["sp"].get(s, 0)) for s in ("hp", "atk", "def", "spa", "spd", "spe")),
        )
        for t in teams
        for m in t
    ]
    return FieldPrior(MD, Standings("fixture", REG, len(field), field), None, spread_sets=sets)


def valid(e: dict[str, Any]) -> str | None:
    try:
        roster_from_data({**e, "regulation": REG}, default_id=e["id"], reg=MD)
    except ValueError as error:
        return f"roster: {error}"
    return None


# ---------------------------------------------------------------------------------------
# Fingerprints, distance, clusters


def test_the_sheet_key_ignores_order_and_spread() -> None:
    a = team()
    b = list(reversed(team(heatran={"sp": {"hp": 1}})))
    assert widepool.sheet_fingerprint(a) == widepool.sheet_fingerprint(b)
    assert widepool.team_fingerprint(a) != widepool.team_fingerprint(b)
    # Move order inside a set is not part of a sheet either.
    c = team(heatran={"moves": ["protect", "flashcannon", "heatwave", "earthpower"]})
    assert widepool.sheet_fingerprint(a) == widepool.sheet_fingerprint(c)


def test_distance_counts_fields_within_one_six() -> None:
    a = team()
    assert widepool.sheet_distance(a, a) == 0
    assert (
        widepool.sheet_distance(a, team(heatran={"moves": ["heatwave", "earthpower", "protect", "overheat"]}))
        == 1
    )
    assert widepool.sheet_distance(a, team(heatran={"item": "lifeorb", "nature": "Timid"})) == 2
    assert widepool.sheet_distance(a, team("rillaboom")) is None


def test_clusters_join_near_duplicates_by_single_linkage() -> None:
    a = team()
    a1 = team(heatran={"moves": ["heatwave", "earthpower", "protect", "overheat"]})
    a2 = team(heatran={"moves": ["heatwave", "earthpower", "taunt", "overheat"]})  # 2 from a, 1 from a1
    b = team("rillaboom")
    teams = [a, b, a2, a1, a]
    assert widepool.cluster(teams, 1) == [[0, 2, 3, 4], [1]]
    assert widepool.cluster(teams, 0) == [[0, 4], [1], [2], [3]]
    # Two clusters are always more than `near` apart, so a split by cluster cannot leak.
    for near in (0, 1, 2):
        groups = widepool.cluster(teams, near)
        for x, g in enumerate(groups):
            for h in groups[x + 1 :]:
                for i in g:
                    for j in h:
                        d = widepool.sheet_distance(teams[i], teams[j])
                        assert d is None or d > near


def test_team_index_on_sets_and_on_species() -> None:
    a = team()
    near = team(heatran={"item": "lifeorb"})
    far = team(heatran={"item": "lifeorb", "nature": "Timid"})
    sets = widepool.TeamIndex([a], on="sets", near=1)
    assert sets.hits(a) and sets.hits(near) and not sets.hits(far) and not sets.hits(team("sneasler"))
    species = widepool.TeamIndex([a], on="species")
    assert species.hits(far) and not species.hits(team("sneasler"))
    with pytest.raises(ValueError):
        widepool.TeamIndex([], on="team")


def test_holdout_keys_are_seeded_and_sized() -> None:
    keys = [f"k{i}" for i in range(40)]
    first = widepool.holdout_keys(keys, 0.25, 7)
    assert first == widepool.holdout_keys(list(reversed(keys)) + keys[:5], 0.25, 7)
    assert len(first) == 10
    assert widepool.holdout_keys(keys, 0.25, 8) != first
    assert widepool.holdout_keys(keys, 0.0, 7) == set()
    with pytest.raises(ValueError):
        widepool.holdout_keys(keys, 1.0, 7)


def test_check_disjoint_finds_exact_near_and_six_leaks() -> None:
    a, b = team(), team("rillaboom")
    clean = widepool.check_disjoint([a], [b], on="sets", near=1)
    assert clean["leaks"] == 0
    assert widepool.check_disjoint([a], [a], on="sets", near=1)["exact"] == 1
    near = team(heatran={"item": "lifeorb"})
    assert widepool.check_disjoint([a], [near], on="sets", near=1)["withinNear"] == 1
    far = team(heatran={"item": "lifeorb", "nature": "Timid"})
    assert widepool.check_disjoint([a], [far], on="sets", near=1)["leaks"] == 0
    assert widepool.check_disjoint([a], [far], on="species", near=1)["leaks"] == 1


# ---------------------------------------------------------------------------------------
# Perturbation


def field_teams() -> list[list[dict[str, Any]]]:
    """A field where heatran also holds lifeorb / sitrusberry and knows overheat / taunt."""
    return [
        team(),
        team(heatran={"item": "lifeorb", "moves": ["heatwave", "earthpower", "protect", "overheat"]}),
        team(
            heatran={
                "item": "sitrusberry",
                "nature": "Timid",
                "sp": {"hp": 2, "spa": 32, "spe": 32},
                "moves": ["heatwave", "earthpower", "taunt", "flashcannon"],
            }
        ),
        team("rillaboom"),
    ]


def test_perturbation_changes_one_member_once_and_stays_legal() -> None:
    prior = prior_from(field_teams())
    pool_items = {m["item"] for t in field_teams() for m in t if m["item"]}
    stats = widepool.PerturbStats()
    seen_kinds: Counter[str] = Counter()
    for seed in range(60):
        src = entry(team())
        got = widepool.perturb_team(
            src, MD, prior, seed=seed, pool_items=pool_items, validate=valid, stats=stats
        )
        assert got is not None
        assert valid(got) is None
        changed = [i for i, (x, y) in enumerate(zip(src["team"], got["team"], strict=True)) if x != y]
        assert len(changed) == 1
        old, new = src["team"][changed[0]], got["team"][changed[0]]
        assert new["ability"] == old["ability"] and new["species"] == old["species"]
        kind = got["source"]["perturbed"]["kind"]
        seen_kinds[kind] += 1
        species = to_id(new["species"])
        support = prior.members[species]
        if kind == "item":
            assert new["item"] in {m.item for m in support} and new["item"] != old["item"]
            items = [m["item"] for m in got["team"] if m["item"]]
            assert len(items) == len(set(items)), "Item Clause"
        elif kind == "move":
            added = set(new["moves"]) - set(old["moves"])
            assert len(added) == 1 and added <= {mv for m in support for mv in m.moves}
        else:
            assert (new["nature"], new["sp"]) != (old["nature"], old["sp"])
            assert new["nature"] in {m.nature for m in support}
            assert new["spSource"].startswith("perturb-")
        assert got["id"].startswith("p") and got["id"] != src["id"]
        assert got["source"]["perturbed"]["from"] == src["id"]
    assert set(seen_kinds) == set(widepool.PERTURB_KINDS)
    assert stats.valid == 60 and stats.attempts >= 60


def test_an_item_a_teammate_holds_is_never_chosen() -> None:
    """Item Clause: the field's only alternative heatran item is incineroar's sitrus berry."""
    prior = prior_from([team(), team(heatran={"item": "sitrusberry"}, incineroar={"item": "lifeorb"})])
    for seed in range(40):
        got = widepool.perturb_team(
            entry(team()),
            MD,
            prior,
            seed=seed,
            kinds=("item",),
            pool_items={"sitrusberry", "lifeorb", "heatranite"},
            validate=valid,
        )
        if got is not None:
            assert got["source"]["perturbed"]["member"] != "Heatran"
            assert valid(got) is None


def test_items_outside_the_pool_and_excluded_moves_are_not_introduced() -> None:
    prior = prior_from(field_teams())
    for seed in range(40):
        got = widepool.perturb_team(
            entry(team()),
            MD,
            prior,
            seed=seed,
            kinds=("item", "move"),
            pool_items={m["item"] for m in team()},
            excluded_moves={"overheat", "taunt"},
            validate=valid,
        )
        if got is None:
            continue
        assert "lifeorb" not in {m["item"] for m in got["team"]}
        assert not {"overheat", "taunt"} & {mv for m in got["team"] for mv in m["moves"]}


def test_a_new_mega_stone_never_exceeds_the_cap() -> None:
    """The field's only other garchomp item is its own stone. A one-stone team (charizardite
    y) may not gain it (cap 1); a two-stone team (+ heatranite) may swap charizard's stone
    for X, but not add a third. The positive control: the stone is offered when allowed."""
    field = [
        team("rillaboom"),
        team("rillaboom", garchomp={"item": "garchompite"}, charizard={"item": "charizarditex"}),
    ]
    prior = prior_from(field)
    pool_items = {"garchompite", "charizarditex", "choiceband", "charizarditey", "assaultvest"}
    one = team("rillaboom")
    assert widepool.mega_count(MD, one) == 1
    picks = Counter()
    for seed in range(40):
        got = widepool.perturb_team(
            entry(one), MD, prior, seed=seed, kinds=("item",), pool_items=pool_items, validate=valid
        )
        if got is not None:
            assert widepool.mega_count(MD, got["team"]) <= 1
            picks[got["source"]["perturbed"]["change"]] += 1
    assert picks and all("garchompite" not in c for c in picks), picks
    assert any("charizarditex" in c for c in picks), "a stone-for-stone swap is allowed"
    # Without charizard's stone the cap is still 1, and garchompite is then offered.
    none = team("rillaboom", charizard={"item": "lifeorb"})
    offered = {
        widepool.perturb_team(
            entry(none),
            MD,
            prior,
            seed=s,
            kinds=("item",),
            pool_items=pool_items | {"lifeorb"},
            validate=valid,
        )["source"]["perturbed"]["change"]
        for s in range(40)
    }
    assert any("garchompite" in c for c in offered), offered


def test_perturbation_is_deterministic_and_seeded() -> None:
    prior = prior_from(field_teams())
    pool_items = {m["item"] for t in field_teams() for m in t if m["item"]}
    run = [widepool.perturb_team(entry(team()), MD, prior, seed=s, pool_items=pool_items) for s in range(12)]
    again = [
        widepool.perturb_team(entry(team()), MD, prior, seed=s, pool_items=pool_items) for s in range(12)
    ]
    assert run == again
    assert len({json.dumps(v["team"], sort_keys=True) for v in run}) > 1


def test_a_validator_that_refuses_is_counted_and_nothing_returned() -> None:
    prior = prior_from(field_teams())
    stats = widepool.PerturbStats()
    got = widepool.perturb_team(
        entry(team()),
        MD,
        prior,
        seed=0,
        pool_items={"lifeorb", "sitrusberry"},
        validate=lambda e: "leak: test",
        stats=stats,
        max_attempts=5,
    )
    assert got is None and stats.valid == 0 and stats.rejected["leak"] == stats.attempts > 0
    with pytest.raises(ValueError):
        widepool.perturb_team(entry(team()), MD, prior, seed=0, pool_items=set(), kinds=("ability",))


# ---------------------------------------------------------------------------------------
# The tool on a synthetic Limitless cache


def mon(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": to_id(m["species"]),
        "name": m["species"],
        "item": m["item"],
        "ability": m["ability"],
        "attacks": list(m["moves"]),
        "nature": m["nature"],
        "tera": None,
    }


def sheets() -> list[tuple[str, list[dict[str, Any]], int]]:
    """``(player, team, wins)``: five sixes, an exact copy, a near copy, and a sleep talker."""
    near = team(heatran={"moves": ["heatwave", "earthpower", "protect", "overheat"]})
    talk = team("kingambit", kingambit={"moves": ["kowtowcleave", "suckerpunch", "sleeptalk", "protect"]})
    rows = [("a", team(), 5), ("a-copy", team(), 1), ("a-near", near, 2)]
    rows += [
        (name, team(name), 4 - i)
        for i, name in enumerate(("rillaboom", "sneasler", "gholdengo", "kingambit"))
    ]
    rows += [("talker", talk, 0)]
    # Two fields from their six's first sheet: a cluster of their own, but the same six.
    rows += [
        (f"lo-{name}", team(name, incineroar={"item": "lifeorb", "nature": "Adamant"}), 0)
        for name in ("rillaboom", "sneasler")
    ]
    return rows


@pytest.fixture
def cache(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "cache"
    root.mkdir()
    (root / "t1.details.json").write_bytes(
        json.dumps(
            {"name": "Fixture Reg M-D", "date": "2026-12-05", "phases": [{"type": "BRACKET", "rounds": 1}]}
        ).encode()
    )
    rows = [
        {
            "player": p,
            "placing": i + 1,
            "record": {"wins": w, "losses": 5 - w},
            "decklist": [mon(m) for m in t],
        }
        for i, (p, t, w) in enumerate(sheets())
    ]
    (root / "t1.standings.json").write_bytes(json.dumps(rows).encode())
    events = tmp_path / "events.json"
    events.write_bytes(
        json.dumps(
            {"source": {"tournaments": [{"id": "t1"}]}, "excludedMoves": ["sleeptalk"], "teams": []}
        ).encode()
    )
    spreads = tmp_path / "spreads.json"
    spreads.write_bytes(json.dumps({"teams": [{"team": team()}]}).encode())
    return {"root": tmp_path, "cache": root, "events": events, "spreads": spreads}


def run(cache: dict[str, Path], name: str, *extra: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    out = cache["root"] / f"{name}.json"
    hold = cache["root"] / f"{name}-holdout.json"
    argv = [
        "--cache",
        str(cache["cache"]),
        "--tournaments-from",
        str(cache["events"]),
        "--spread-pools",
        str(cache["spreads"]),
        "--out",
        str(out),
        *extra,
    ]
    if "--holdout-fraction" in extra:
        argv += ["--holdout-out", str(hold)]
    assert tool.main(argv) == 0
    train = json.loads(out.read_bytes())
    held = json.loads(hold.read_bytes()) if hold.exists() else None
    return train, held


def test_the_tool_dedups_and_refuses_excluded_moves(cache) -> None:  # noqa: ANN001
    train, _ = run(cache, "plain")
    assert train["stats"]["refused"] == {"excluded-move": 1}
    # 10 sheets: the talker refused; a, a-copy and a-near are one cluster.
    assert train["stats"]["keptSheets"] == 9 and train["stats"]["distinctSheets"] == 8
    assert train["stats"]["clusters"] == 7 and len(train["teams"]) == 7
    first = next(t for t in train["teams"] if to_id(t["team"][5]["species"]) == "heatran")
    assert first["widePool"]["clusterSheets"] == 3 and first["source"]["player"] == "a"
    assert not any("perturbed" in t["source"] for t in train["teams"]), "perturbation is opt-in"
    assert train["excludedMoves"] == ["sleeptalk"]
    for t in train["teams"]:
        assert valid(t) is None


def test_the_tool_excludes_an_eval_pool_and_holds_out_disjointly(cache) -> None:  # noqa: ANN001
    evals = cache["root"] / "eval.json"
    evals.write_bytes(
        json.dumps({"regulation": REG, "teams": [entry(team(heatran={"nature": "Timid"}))]}).encode()
    )
    train, held = run(
        cache, "split", "--exclude-pool", str(evals), "--holdout-fraction", "0.34", "--seed", "3"
    )
    # The eval team is one field away from "a": the whole a cluster is gone.
    assert train["stats"]["excludedClusters"] == 1
    assert held is not None and len(held["teams"]) == 2 and len(train["teams"]) == 4
    t_fp = {t["widePool"]["sheetFingerprint"] for t in train["teams"]}
    h_fp = {t["widePool"]["sheetFingerprint"] for t in held["teams"]}
    assert not t_fp & h_fp
    for leak in train["stats"]["leaks"].values():
        assert leak["leaks"] == 0
    assert train["split"]["excludedPools"][0]["teams"] == 1
    assert not any(to_id(t["team"][5]["species"]) == "heatran" for t in train["teams"] + held["teams"])


def test_species_disjointness_keeps_a_six_on_one_side(cache) -> None:  # noqa: ANN001
    evals = cache["root"] / "eval.json"
    evals.write_bytes(
        json.dumps(
            {
                "regulation": REG,
                "teams": [entry(team("sneasler", sneasler={"item": "lifeorb", "nature": "Adamant"}))],
            }
        ).encode()
    )
    train, held = run(
        cache,
        "species",
        "--exclude-pool",
        str(evals),
        "--disjoint-on",
        "species",
        "--holdout-fraction",
        "0.5",
        "--seed",
        "1",
    )
    sixes_t = {widepool.six_key(t["team"]) for t in train["teams"]}
    sixes_h = {widepool.six_key(t["team"]) for t in held["teams"]}
    assert not sixes_t & sixes_h
    assert widepool.six_key(team("sneasler")) not in sixes_t | sixes_h
    # Both rillaboom sheets (one with a life orb) sit on the same side.
    rilla = widepool.six_key(team("rillaboom"))
    side = [rilla in sixes_t, rilla in sixes_h]
    assert side.count(True) == 1


def test_the_tool_is_deterministic_and_perturbs_only_when_asked(cache) -> None:  # noqa: ANN001
    args = ("--holdout-fraction", "0.3", "--perturb", "--perturb-rate", "1.0", "--seed", "5")
    first, held = run(cache, "p1", *args)
    second, held2 = run(cache, "p2", *args)
    strip = lambda d: {k: v for k, v in d.items() if k not in ("id", "name")}  # noqa: E731
    assert strip(first) == strip(second) and held["teams"] == held2["teams"]
    real = [t for t in first["teams"] if "perturbed" not in t["source"]]
    variants = [t for t in first["teams"] if "perturbed" in t["source"]]
    assert variants and len(variants) <= len(real)
    assert first["split"]["perturb"]["validRate"] == 1.0
    hold_index = widepool.TeamIndex([t["team"] for t in held["teams"]], on="sets", near=1)
    for v in variants:
        assert valid(v) is None
        assert not hold_index.hits(v["team"])
        assert v["source"]["perturbed"]["from"] in {t["id"] for t in real}
    other, _ = run(
        cache, "p3", "--holdout-fraction", "0.3", "--perturb", "--perturb-rate", "1.0", "--seed", "6"
    )
    assert strip(other) != strip(first)


def test_holdout_needs_an_output(cache) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        tool.main(
            [
                "--cache",
                str(cache["cache"]),
                "--out",
                str(cache["root"] / "x.json"),
                "--holdout-fraction",
                "0.2",
            ]
        )
