"""`tools/fetch_limitless_regmd.py` offline: parsing, normalisation, grouping and spreads.

No network and no torch: the fixtures below are synthetic Limitless ``decklist`` rows in
the API's own shape (display names, ``attacks``, ``tera``), built only to exercise the
rules. They are not real teams and never reach a pool file.
"""

from __future__ import annotations

import argparse
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest

from pokeuraou.regulation import load_regulation
from pokeuraou.teams import roster_from_data

from ._harness import load_tool

tool = load_tool("fetch_limitless_regmd")

MD = load_regulation(tool.REG_MD)
MC = load_regulation(tool.REG_MC)


def mon(
    pid: str,
    item: str | None,
    ability: str,
    attacks: list[str],
    nature: str = "Modest",
    tera: str | None = None,
) -> dict[str, Any]:
    return {
        "id": pid,
        "name": pid,
        "item": item,
        "ability": ability,
        "attacks": attacks,
        "nature": nature,
        "tera": tera,
    }


def deck() -> list[dict[str, Any]]:
    return [
        # The sheet records the mega's ability (Drought): normalised later.
        mon("charizard", "Charizardite Y", "Drought", ["Heat Wave", "Air Slash", "Solar Beam", "Protect"]),
        mon(
            "garchomp",
            "Choice Band",
            "Rough Skin",
            ["Earthquake", "Rock Slide", "Dragon Claw", "Stomping Tantrum"],
            "Jolly",
        ),
        mon(
            "dondozo",
            "Leftovers",
            "Oblivious",
            ["Wave Crash", "Order Up", "Protect", "Earthquake"],
            "Adamant",
        ),
        mon("tatsugiri", "Focus Sash", "Commander", ["Draco Meteor", "Muddy Water", "Protect", "Icy Wind"]),
        mon("heatran", "Heatranite", "Flash Fire", ["Heat Wave", "Earth Power", "Protect", "Flash Cannon"]),
        mon(
            "incineroar",
            "Sitrus Berry",
            "Intimidate",
            ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
            "Careful",
        ),
    ]


def test_titles_decide_md_other_or_evidence() -> None:
    since = "2026-12-02"
    md = [
        "Alpensee Tour (Reg M-D) #86",
        "🍋Sitrus-Series🍋|Champions-MD|#85",
        "REG. M-D|CROWN FIGHT",
        "[MD Shiny Tatsu to 1st] The Grim Challenge",
        "ApexVGC REG MD TOUR-1",
        "Regulation M-D cup",
    ]
    for name in md:
        assert tool.classify_title({"name": name, "date": "2026-12-03", "format": "M-C"}, since)[0] == "md", (
            name
        )
    other = ["Pre-Vegas Reg MC #2", "Hydra TCG Serbia VGC REG M-C Tournament", "Runback Series - Reg I"]
    for name in other:
        assert (
            tool.classify_title({"name": name, "date": "2026-12-03", "format": "CUSTOM"}, since)[0] == "other"
        ), name
    assert (
        tool.classify_title(
            {"name": "Synchronized Worlds #3", "date": "2026-12-05", "format": "CUSTOM"}, since
        )[0]
        == "evidence"
    )
    # Scarlet/Violet format codes and events before the regulation are out whatever the title.
    assert (
        tool.classify_title({"name": "Reg M-D", "date": "2026-12-03", "format": "SVI"}, since)[0] == "other"
    )
    assert (
        tool.classify_title({"name": "Reg M-D", "date": "2026-12-01", "format": "M-C"}, since)[0] == "other"
    )


def test_a_valid_sheet_parses_with_the_mega_ability_marked() -> None:
    members, problem = tool.parse_sheet(deck(), MD)
    assert problem == "" and members is not None
    assert [m.species for m in members] == [
        "charizard",
        "garchomp",
        "dondozo",
        "tatsugiri",
        "heatran",
        "incineroar",
    ]
    zard = members[0]
    assert zard.post_mega and zard.ability is None and zard.item == "charizarditey"
    assert members[1].item == "choiceband" and members[1].moves[0] == "earthquake"
    assert all(not m.post_mega for m in members[1:])
    assert tool.md_only(members, MD, MC) == [
        "item:choiceband",
        "species:dondozo",
        "species:tatsugiri",
        "species:heatran",
        "item:heatranite",
    ]


def test_mega_forme_written_as_the_mega_goes_back_to_base() -> None:
    sheet = deck()
    sheet[0] = mon(
        "charizard-mega-y", "Charizardite Y", "Blaze", ["Heat Wave", "Air Slash", "Solar Beam", "Protect"]
    )
    members, problem = tool.parse_sheet(sheet, MD)
    assert problem == "" and members is not None and members[0].species == "charizard"
    sheet[0]["item"] = "Leftovers"
    sheet[2]["item"] = "Mystic Water"
    assert tool.parse_sheet(sheet, MD) == (None, "mega forme charizardmegay without its stone")


def test_the_only_floette_is_eternal_floette_and_tera_is_ignored() -> None:
    sheet = deck()
    sheet[5] = mon(
        "floette",
        "Floettite",
        "Flower Veil",
        ["Moonblast", "Dazzling Gleam", "Calm Mind", "Protect"],
        tera="Fairy",
    )
    members, problem = tool.parse_sheet(sheet, MD)
    assert problem == "" and members is not None and members[5].species == "floetteeternal"


@pytest.mark.parametrize(
    ("change", "category"),
    [
        (lambda d: d[0]["attacks"].__setitem__(0, "Flash"), "move"),
        (lambda d: d[1].__setitem__("item", "Heatranite"), "clause"),  # Item Clause
        (lambda d: d[3].__setitem__("nature", "Adament"), "nature"),
        (lambda d: d[2].__setitem__("ability", "Dragon"), "ability"),
        (lambda d: d[4].__setitem__("id", "girafarig"), "species"),
        (lambda d: d[5].__setitem__("attacks", ["Fake Out", "Fake Out", "Knock Off", "Protect"]), "moves"),
        (lambda d: d.pop(), "size"),
    ],
)
def test_one_bad_member_rejects_the_whole_sheet(change: Any, category: str) -> None:  # noqa: ANN401
    sheet = deck()
    change(sheet)
    members, problem = tool.parse_sheet(sheet, MD)
    assert members is None and problem.split(" ")[0] == category, problem


def _sheet(player: str, rows: list[dict[str, Any]], wins: int, placing: int, cut: bool) -> Any:  # noqa: ANN401
    members, problem = tool.parse_sheet(rows, MD)
    assert members is not None, problem
    return tool.Sheet(
        tournament="t1",
        tournament_name="T",
        date="2026-12-04",
        player=player,
        placing=placing,
        wins=wins,
        losses=8 - wins,
        ties=0,
        cut=cut,
        members=members,
    )


def test_standings_are_tallied_and_cut_comes_from_the_bracket() -> None:
    details = {
        "phases": [
            {"phase": 1, "type": "SWISS", "rounds": 8},
            {"phase": 2, "type": "SINGLE_BRACKET", "rounds": 3},
        ]
    }
    assert tool.cut_size(details) == 8
    bad = deck()
    bad[0]["attacks"][0] = "Flash"
    rows = [
        {"player": "a", "placing": 1, "record": {"wins": 9, "losses": 1}, "decklist": deck()},
        {"player": "b", "placing": 12, "record": {"wins": 5, "losses": 3}, "decklist": deck()},
        {"player": "c", "placing": 30, "record": {"wins": 2, "losses": 6}, "decklist": bad},
        {"player": "d", "placing": 31, "record": {"wins": 2, "losses": 6}, "decklist": None},
    ]
    tally = tool.Tally()
    sheets = tool.parse_standings(
        {"id": "x", "name": "T", "date": "2026-12-04T00:00:00Z"}, details, rows, MD, tally
    )
    assert (tally.entries, tally.valid, tally.no_sheet, dict(tally.rejected)) == (4, 2, 1, {"move": 1})
    assert [s.cut for s in sheets] == [True, False]


def test_groups_dedupe_by_six_species_and_rank_by_cut_then_entries() -> None:
    a = deck()
    b = deck()
    b[1] = mon(
        "rillaboom",
        "Assault Vest",
        "Grassy Surge",
        ["Fake Out", "Grassy Glide", "Wood Hammer", "U-turn"],
        "Adamant",
    )
    sheets = [
        _sheet("p1", a, 5, 20, False),
        _sheet("p2", a, 7, 3, False),
        _sheet("p3", a, 4, 40, False),
        _sheet("p4", b, 8, 1, True),
    ]
    groups = tool.group_sheets(sheets)
    assert [(g["cut"], g["entries"]) for g in groups] == [(1, 1), (0, 3)]
    assert [s.player for s in tool.ranked_sheets(groups[1])] == ["p2", "p1", "p3"]


def test_spreads_fall_back_from_nature_to_species_to_neutral() -> None:
    spreads = tool.Spreads(
        [
            ("garchomp", "Jolly", {"atk": 32, "spe": 32, "hp": 2}),
            ("garchomp", "Jolly", {"atk": 32, "spe": 32, "hp": 2}),
            ("garchomp", "Adamant", {"atk": 32, "hp": 32, "spe": 2}),
            ("incineroar", "Careful", {"hp": 32, "spd": 32, "def": 2}),
        ],
        MD,
    )
    assert spreads.pick("garchomp", "Jolly") == ({"hp": 2, "atk": 32, "spe": 32}, "pool-nature")
    assert spreads.pick("garchomp", "Adamant") == ({"hp": 32, "atk": 32, "spe": 2}, "pool-nature")
    assert spreads.pick("garchomp", "Naive") == ({"hp": 2, "atk": 32, "spe": 32}, "pool-species")
    sp, source = spreads.pick("dondozo", "Adamant")  # newly legal in M-D: no reference set
    assert source == "neutral" and sum(sp.values()) <= MD.meta.sp_limit
    assert all(v <= MD.meta.sp_per_stat_max for v in sp.values())


def test_entry_normalises_the_mega_ability_and_builds_as_a_roster() -> None:
    sheet = _sheet("p1", deck(), 6, 2, True)
    spreads = tool.Spreads([("charizard", "Modest", {"spa": 32, "spe": 32, "hp": 2})], MD)
    abilities = {"charizard": Counter({"solarpower": 3, "blaze": 1})}
    entry, sources = tool.to_entry(sheet, MD, spreads, abilities)
    zard = entry["team"][0]
    assert zard["ability"] == "solarpower" and zard["spSource"] == "pool-nature"
    assert any("sheet showed the mega's" in n for n in entry["notes"])
    assert sources == Counter({"pool-nature": 1, "neutral": 5})
    assert entry["id"].startswith("l") and entry["source"]["cut"] is True
    roster = roster_from_data({**entry, "regulation": MD.meta.format_id}, default_id=entry["id"], reg=MD)
    assert [s.species for s in roster.sets][:3] == ["charizard", "garchomp", "dondozo"]
    # With no pre-mega ability seen anywhere, the species' first ability stands in.
    entry, _ = tool.to_entry(sheet, MD, spreads, {})
    assert entry["team"][0]["ability"] == "blaze"


def test_select_falls_back_to_the_next_sheet_of_a_refused_group() -> None:
    a = deck()
    b = deck()
    b[5] = mon(
        "incineroar",
        "Sitrus Berry",
        "Intimidate",
        ["Fake Out", "Flare Blitz", "Knock Off", "Sleep Talk"],
        "Careful",
    )
    groups = tool.group_sheets([_sheet("best", b, 8, 1, True), _sheet("next", a, 6, 5, True)])

    def build(sheet: Any) -> Any:  # noqa: ANN401
        if "sleeptalk" in {mv for m in sheet.members for mv in m.moves}:
            return "excluded move: sleeptalk"
        return {"id": sheet.player, "source": {}}

    kept, refused = tool.select(groups, 5, build)
    assert [k["id"] for k in kept] == ["next"] and refused == Counter({"excluded move: sleeptalk": 1})
    assert kept[0]["source"]["groupEntries"] == 2


def _group(rank: int, species: list[str]) -> dict[str, Any]:
    sheet = SimpleNamespace(
        cut=False,
        wins=0,
        losses=0,
        ties=0,
        placing=rank,
        date="2026-12-04",
        player=f"g{rank}",
        species=species,
    )
    return {"species": frozenset(species), "cut": 0, "entries": 1, "wins": 0, "losses": 0, "sheets": [sheet]}


def test_min_pair_promotes_the_best_real_groups_below_the_cut() -> None:
    plain = ["garchomp", "incineroar", "rillaboom", "heatran", "charizard", "whimsicott"]
    pair = ["dondozo", "tatsugiri", "garchomp", "incineroar", "heatran", "rillaboom"]
    droopy = ["dondozo", "tatsugiridroopy", "garchomp", "incineroar", "heatran", "sinistcha"]
    groups = [
        _group(0, pair),
        _group(1, plain),
        _group(2, plain[:5] + ["kingambit"]),
        _group(3, plain[:5] + ["amoonguss"]),
        _group(4, pair[:5] + ["whimsicott"]),  # every sheet refused: skipped
        _group(5, droopy),  # a forme counts as its base species
        _group(6, pair[:5] + ["kingambit"]),
        _group(7, plain[:5] + ["pelipper"]),  # below the cut, no pair: never built
    ]
    calls: list[str] = []

    def build(sheet: Any) -> Any:  # noqa: ANN401
        calls.append(sheet.player)
        if sheet.player == "g4":
            return "excluded move: sleeptalk"
        return {"id": sheet.player, "team": [{"species": s} for s in sheet.species], "source": {}}

    want = tool.parse_min_pair("Dondozo+Tatsugiri=3")
    assert want == ("dondozo", "tatsugiri", 3)
    base = {sid: tool.to_id(sp.base_species) for sid, sp in MD.species.items()}
    kept, evals, refused = tool.select_pools(
        groups,
        4,
        build,
        min_pairs=[want],
        eval_size=2,
        eval_min_pairs=[("dondozo", "tatsugiri", 2)],
        base=base,
    )
    # g3 and g2 (the lowest-ranked teams without the pair) give way to g5 and g6, in rank order.
    assert [k["id"] for k in kept] == ["g0", "g1", "g5", "g6"]
    promoted = [k["source"].get("promotedForPair") for k in kept]
    assert promoted == [None, None, "dondozo+tatsugiri", "dondozo+tatsugiri"]
    assert refused == Counter({"excluded move: sleeptalk": 1}) and "g7" not in calls
    # The eval pool takes the pool's next pair team first: it stays inside the pool.
    assert [k["id"] for k in evals] == ["g0", "g5"]
    # No minimum: the plain cut, unchanged.
    assert [k["id"] for k in tool.select(groups, 4, build)[0]] == ["g0", "g1", "g2", "g3"]
    with pytest.raises(argparse.ArgumentTypeError):
        tool.parse_min_pair("dondozo=8")


def test_offline_cache_reads_what_is_cached_and_refuses_the_rest(tmp_path: Any, monkeypatch: Any) -> None:  # noqa: ANN401
    def no_network(url: str) -> bytes:
        raise AssertionError(f"network touched: {url}")

    monkeypatch.setattr(tool, "fetch_bytes", no_network)
    (tmp_path / "x.standings.json").write_bytes(b'[{"player": "a"}]\n')
    cache = tool.Cache(tmp_path, delay=0.0, offline=True)
    assert cache.get("x.standings.json", "https://example.invalid/x", refresh=True) == [{"player": "a"}]
    with pytest.raises(SystemExit):
        cache.get("y.standings.json", "https://example.invalid/y")
    assert cache.fetched == 0 and "torch" not in vars(tool)
