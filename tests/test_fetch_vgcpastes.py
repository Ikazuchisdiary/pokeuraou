"""The VGCPastes importer, on fixed strings and a pre-filled cache -- no network.

`tools/fetch_vgcpastes.py` reads the community VGCPastes Master Repository sheet (and extra
pokepast.es lists) into a Reg M-D / M-C pool with SP. Parsing, mega normalisation and the SP
caps are `tools/fetch_pastes.py`'s and tested there; what is checked here is what this tool
adds, each against the failure it prevents:

- **the header row is found by its cells**, not by position: the sheet has banner rows above
  it, multi-line header cells and two ``Team ID`` columns.
- **``EVs=No`` rows are not fetched, and an ``EVs=Yes`` row whose paste has no SP is
  rejected** with its own reason, so a blank spread never reaches a pool as if it were 0 SP.
- **the creator survives**: a later split of the evaluation by player needs ``source.creator``.
- **a paste listed twice is kept once and the drop is recorded**; the same six sets under two
  paste ids are counted, and kept unless asked.
- **an unreadable list stops the run** (a mistyped URL is not skipped), and an unfetchable
  paste is excluded with its reason rather than hiding or stopping the other teams.
- **the output is a function of the cache** and loads through the pool loader.

The fixture team is made up (every field legal in the M-D dump); no real paste is copied.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokeuraou.pool import load_pool
from pokeuraou.rankedentry import _spread_sets_from_pool_files
from pokeuraou.regulation import Regulation, load_regulation, regulation_dir

from ._harness import load_tool

fv = load_tool("fetch_vgcpastes")

MD = "gen9championsvgc2026regmd"

TEAM = """\
Latias-Mega @ Latiasite
Ability: Levitate
Level: 50
EVs: 32 HP / 2 SpA / 32 Spe
Timid Nature
- Draco Meteor
- Psychic
- Protect
- Tailwind

Meganium-Mega (F) @ Meganiumite
Ability: Overgrow
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Giga Drain
- Protect
- Helping Hand
- Leech Seed

Basculegion @ Choice Band
Ability: Swift Swim
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Wave Crash
- Aqua Jet
- Last Respects
- Flip Turn

Lycanroc-Dusk @ Focus Sash
Ability: Tough Claws
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Accelerock
- Close Combat
- Protect
- Rock Slide

Sneasler @ White Herb
Ability: Unburden
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Fake Out
- Close Combat
- Dire Claw
- Protect

Kingambit @ Assault Vest
Ability: Defiant
EVs: 32 HP / 32 Atk / 2 SpD
Adamant Nature
- Kowtow Cleave
- Sucker Punch
- Iron Head
- Low Kick
"""

NO_SP = "\n".join(line for line in TEAM.split("\n") if not line.startswith("EVs:"))
SLEEP_TALK = TEAM.replace("- Tailwind", "- Sleep Talk")
# Same species and moves, another item and another spread (the spread reader reads a team
# once when all six spreads repeat).
OTHER_ITEMS = TEAM.replace("Choice Band", "Mystic Water").replace(
    "EVs: 32 HP / 32 Atk / 2 SpD", "EVs: 32 HP / 2 Atk / 32 SpD"
)

A, B, C, D, E, F = (f"{c}0123456789abcdef"[:16] for c in "abcdef")

# The real sheet's layout: banner rows, a multi-line header with two "Team ID" columns, an
# "EVs" column, "-" placeholders, and a team id with no link.
HEADER = (
    'Team ID,Team Description,Full Name,1,2,Pokepaste,EVs,"Extracted\npaste?",Date Shared,'
    "Tournament / Event,Rank,Link to Source,Owner,Team ID\r\n"
)
SHEET = (
    ",VGCPastes Repository (Champions M-D),,,,,,,,,,,,\r\n"
    ",Total Team Count:,,,,,,,,,,,,\r\n"
    + HEADER
    + f"MD5,Latias Team,Jane Doe,x,y,https://pokepast.es/{A},Yes,Owner's,6 Dec 2026,Local Cup,Champion,"
    "https://x.com/jane/status/1,janedoe,MD5\r\n"
    + f"MD4,Blank Team,John Roe,x,y,https://pokepast.es/{B},Yes,Extracted,5 Dec 2026,-,,-,johnroe,MD4\r\n"
    + f"MD3,No EVs Team,Ann Poe,x,y,https://pokepast.es/{C},No,Extracted,4 Dec 2026,-,,-,annpoe,MD3\r\n"
    + ",,,,,,,,,,,,,\r\n"
    + "MD2,Link Missing,Kim Lee,x,y,not yet,Yes,Owner's,3 Dec 2026,-,,-,kimlee,MD2\r\n"
    + f"MD1,Same Paste Again,Zed Zo,x,y,https://pokepast.es/{A}  ,Yes,Owner's,2 Dec 2026,-,,-,zedzo,MD1\r\n"
)


@pytest.fixture(scope="module")
def reg_md() -> Regulation:
    if not (regulation_dir() / f"{MD}.json").exists():
        pytest.skip("Reg M-D config missing; run `node packages/sim-bridge/dist/cli/dump-regulation.js`")
    return load_regulation(MD)


# -- the sheet -----------------------------------------------------------------------------


def test_the_header_row_is_found_by_its_cells_and_the_first_team_id_column_is_used() -> None:
    parsed = fv.parse_sheet(SHEET)
    assert parsed.title == "VGCPastes Repository (Champions M-D)"
    assert parsed.header_row == 3
    first = parsed.rows[0]
    assert (first.row, first.team_id, first.description, first.paste_id) == (4, "MD5", "Latias Team", A)
    assert (first.full_name, first.owner) == ("Jane Doe", "janedoe")
    assert (first.evs, first.extracted) == ("Yes", "Owner's")
    assert (first.date_shared, first.event, first.rank) == ("6 Dec 2026", "Local Cup", "Champion")
    assert first.source_link == "https://x.com/jane/status/1"


def test_placeholders_are_none_blank_rows_are_ignored_and_a_missing_link_is_kept() -> None:
    rows = fv.parse_sheet(SHEET).rows
    assert [r.team_id for r in rows] == ["MD5", "MD4", "MD3", "MD2", "MD1"]  # the blank row is gone
    blank = rows[1]
    assert (blank.event, blank.rank, blank.source_link) == (None, None, None)  # "-" and empty
    assert rows[3].paste_id is None and rows[3].team_id == "MD2"
    assert [r.row for r in rows] == [4, 5, 6, 8, 9]  # 1-based spreadsheet rows


def test_a_sheet_without_the_header_stops_the_run() -> None:
    with pytest.raises(SystemExit, match="Pokepaste"):
        fv.parse_sheet("a,b\nc,d\n")


def test_only_evs_skips_no_evs_rows_and_rows_without_a_link_before_fetching() -> None:
    parsed = fv.parse_sheet(SHEET)
    got, skipped = fv.sheet_candidates(parsed, only_evs=True)
    assert [c.paste_id for c in got] == [A, B, A]
    assert [(s["teamId"], s["reason"]) for s in skipped] == [
        ("MD3", "EVs is 'No', not 'Yes'"),
        ("MD2", "no pokepast.es link"),
    ]
    everyone, skipped = fv.sheet_candidates(parsed, only_evs=False)
    assert [c.paste_id for c in everyone] == [A, B, C, A]
    assert [s["teamId"] for s in skipped] == ["MD2"]


def test_the_creator_and_event_travel_with_the_candidate() -> None:
    got, _ = fv.sheet_candidates(fv.parse_sheet(SHEET), only_evs=True)
    origin = got[0].origin
    assert origin["creator"] == "Jane Doe"  # the full name, not the handle
    assert (origin["fullName"], origin["owner"], origin["teamId"], origin["sheetRow"]) == (
        "Jane Doe",
        "janedoe",
        "MD5",
        4,
    )
    assert (origin["event"], origin["rank"], origin["dateShared"]) == ("Local Cup", "Champion", "6 Dec 2026")
    assert got[0].name == "Latias Team"


# -- extra pastes --------------------------------------------------------------------------

PASTE_FILE = f"""\
# rentals from an article
https://pokepast.es/{D}   Rental 1  # trailing comment

https://pokepast.es/{E}/raw
https://pokepast.es/{F} raw rain
"""


def test_the_paste_file_reads_urls_labels_and_comments() -> None:
    lines = fv.parse_paste_file(PASTE_FILE)
    assert [(p.line, p.paste_id, p.label) for p in lines] == [
        (2, D, "Rental 1"),
        (4, E, None),
        (5, F, "raw rain"),  # a label that begins like "/raw" is not eaten
    ]


def test_a_line_that_is_not_a_paste_url_stops_the_run() -> None:
    with pytest.raises(SystemExit, match="line 2"):
        fv.parse_paste_file(f"https://pokepast.es/{D}\nhttps://pokepast.es/xyz\n")


def test_paste_file_pastes_merge_after_the_sheet_and_do_not_duplicate_it() -> None:
    from_sheet, _ = fv.sheet_candidates(fv.parse_sheet(SHEET), only_evs=True)
    lines = fv.parse_paste_file(PASTE_FILE + f"https://pokepast.es/{B} again\n")
    extra = fv.paste_file_candidates(lines, "extra.txt")
    unique, dropped = fv.dedup_pastes(from_sheet + extra)
    assert [c.paste_id for c in unique] == [A, B, D, E, F]
    assert unique[2].origin == {"pasteFile": "extra.txt", "pasteFileLine": 2}
    assert unique[2].name == "Rental 1"
    assert [(d["pasteId"], d["dropped"], d["keptListing"]["teamId"]) for d in dropped] == [
        (A, {"teamId": "MD1", "sheetRow": 9, "creator": "Zed Zo"}, "MD5"),
        (B, {"pasteFile": "extra.txt", "pasteFileLine": 6}, "MD4"),
    ]


# -- the pool ------------------------------------------------------------------------------


def _fetched(candidates: list, texts: dict[str, str]) -> list:
    out = []
    for c in candidates:
        text = texts.get(c.paste_id)
        if text is None:
            out.append(fv.Fetched(c, None, None, "fetch failed: curl failed: HTTP 404"))
            continue
        raw = text.encode("utf-8")
        out.append(fv.Fetched(c, raw, {"fetchedAt": "2026-12-12T00:00:00Z", "sha256": fv.fp.sha256(raw)}))
    return out


def _sheet_info(parsed, skipped) -> object:
    return fv.SheetInfo(
        sheet_id=fv.SHEET_ID,
        gid="1931060032",
        tab="md",
        title=parsed.title,
        header_row=parsed.header_row,
        rows_listed=len(parsed.rows),
        export="https://example.invalid/export",
        record={"fetchedAt": "2026-12-12T00:00:00Z", "sha256": "0" * 64},
        skipped=skipped,
    )


def _pool(reg: Regulation, texts: dict[str, str], *, options=None, include_no_evs: bool = False) -> dict:
    options = options or fv.Options(only_evs=not include_no_evs)
    parsed = fv.parse_sheet(SHEET)
    candidates, skipped = fv.sheet_candidates(parsed, only_evs=options.only_evs)
    unique, dropped = fv.dedup_pastes(candidates)
    return fv.build_pool(
        reg, _sheet_info(parsed, skipped), _fetched(unique, texts), duplicates=dropped, options=options
    )


def test_a_good_team_keeps_its_creator_event_and_row(reg_md: Regulation) -> None:
    pool = _pool(reg_md, {A: TEAM, B: TEAM})
    team = next(t for t in pool["teams"] if t["id"] == A)
    source = team["source"]
    assert team["name"] == "Latias Team"
    assert (source["creator"], source["fullName"], source["owner"]) == ("Jane Doe", "Jane Doe", "janedoe")
    assert (source["teamId"], source["sheetRow"], source["event"], source["rank"]) == (
        "MD5",
        4,
        "Local Cup",
        "Champion",
    )
    assert (source["dateShared"], source["paste"], source["pasteId"]) == (
        "6 Dec 2026",
        f"https://pokepast.es/{A}",
        A,
    )
    assert (source["sheet"], source["gid"], source["tab"]) == (
        f"https://docs.google.com/spreadsheets/d/{fv.SHEET_ID}/",
        "1931060032",
        "md",
    )
    assert source["fetchedAt"] == "2026-12-12T00:00:00Z" and len(source["sha256"]) == 64
    assert pool["regulation"] == MD and pool["id"] == "regmd-vgcpastes"
    assert pool["counts"]["creatorsKept"] == 2


def test_mega_listings_are_normalised_to_base_species_and_stone_in_reg_md(reg_md: Regulation) -> None:
    pool = _pool(reg_md, {A: TEAM, B: TEAM})
    members = next(t for t in pool["teams"] if t["id"] == A)["team"]
    latias, meganium = members[0], members[1]
    assert (latias["species"], latias["item"], latias["writtenAs"]) == ("Latias", "Latiasite", "Latias-Mega")
    assert (meganium["species"], meganium["item"], meganium["gender"]) == ("Meganium", "Meganiumite", "F")
    assert latias["sp"] == {"hp": 32, "spa": 2, "spe": 32}
    assert pool["counts"]["writtenAsMega"] == {"listed": 4, "kept": 4}  # two megas in each of two teams


def test_a_blank_sp_paste_is_rejected_with_its_own_reason(reg_md: Regulation) -> None:
    pool = _pool(reg_md, {A: TEAM, B: NO_SP})
    assert [t["id"] for t in pool["teams"]] == [A]
    (bad,) = pool["excluded"]
    assert bad["id"] == B
    assert [(p["field"], p["reason"]) for p in bad["problems"]] == [
        ("sp", "no SP on any member (the EVs lines are blank or zero)")
    ]
    assert bad["source"]["creator"] == "John Roe"  # the excluded team keeps its provenance
    assert pool["counts"]["excludedByField"] == {"sp": 1}


def test_include_no_evs_keeps_a_paste_without_sp_and_counts_it(reg_md: Regulation) -> None:
    pool = _pool(reg_md, {A: TEAM, B: NO_SP, C: NO_SP}, include_no_evs=True)
    assert [t["id"] for t in pool["teams"]] == [A, B, C]
    assert pool["counts"]["membersWithoutSpKept"] == 12
    assert pool["source"]["onlyEvs"] is False


def test_require_all_sp_rejects_a_team_with_one_blank_member(reg_md: Regulation) -> None:
    partial = TEAM.replace("EVs: 32 HP / 32 Atk / 2 SpD\n", "")  # only Kingambit blank
    options = fv.Options(require_all_sp=True)
    pool = _pool(reg_md, {A: TEAM, B: partial}, options=options)
    assert [t["id"] for t in pool["teams"]] == [A]
    assert pool["excluded"][0]["problems"][0]["reason"] == "1 of 6 members have no SP"
    assert [t["id"] for t in _pool(reg_md, {A: TEAM, B: partial})["teams"]] == [A, B]


def test_excluded_moves_reject_the_team_with_the_move_named(reg_md: Regulation) -> None:
    options = fv.Options(excluded_moves=frozenset({"sleeptalk"}))
    pool = _pool(reg_md, {A: TEAM, B: SLEEP_TALK}, options=options)
    assert [t["id"] for t in pool["teams"]] == [A]
    assert pool["excluded"][0]["problems"] == [
        {"member": None, "writtenAs": None, "field": "moves", "reason": "excluded move: sleeptalk"}
    ]
    assert pool["source"]["excludedMoves"] == ["sleeptalk"]


def test_a_failed_fetch_excludes_that_team_only_and_says_why(reg_md: Regulation) -> None:
    pool = _pool(reg_md, {A: TEAM})
    assert [t["id"] for t in pool["teams"]] == [A]
    (bad,) = pool["excluded"]
    assert bad["problems"] == [
        {"member": None, "writtenAs": None, "field": "fetch", "reason": "fetch failed: curl failed: HTTP 404"}
    ]
    assert "sha256" not in bad["source"]  # nothing was fetched, so nothing is claimed


def test_the_duplicate_paste_is_recorded_and_not_counted_twice(reg_md: Regulation) -> None:
    pool = _pool(reg_md, {A: TEAM, B: TEAM})
    assert pool["counts"]["duplicatePastes"] == 1
    assert pool["duplicatePastes"][0]["dropped"]["teamId"] == "MD1"
    assert pool["counts"]["teams"] == {"listed": 2, "kept": 2, "excluded": 0}
    assert pool["counts"]["sheetRowsListed"] == 5 and pool["counts"]["sheetRowsSkipped"] == 2


def test_the_same_six_sets_under_two_paste_ids_are_counted_and_kept_unless_asked(
    reg_md: Regulation,
) -> None:
    kept = _pool(reg_md, {A: TEAM, B: TEAM.replace("- Tailwind", "- Tailwind\n")})  # same sets
    assert [t["id"] for t in kept["teams"]] == [A, B]
    assert kept["counts"]["fingerprintDuplicates"] == 1
    (group,) = kept["fingerprintDuplicates"]
    assert group["kept"] == A
    assert group["alsoListedAs"] == [{"id": B, "teamId": "MD4", "creator": "John Roe"}]

    dropped = _pool(reg_md, {A: TEAM, B: TEAM}, options=fv.Options(dedup_fingerprint=True))
    assert [t["id"] for t in dropped["teams"]] == [A]
    assert dropped["counts"]["fingerprintDuplicates"] == 1  # still said

    other = _pool(reg_md, {A: TEAM, B: OTHER_ITEMS})
    assert other["counts"]["fingerprintDuplicates"] == 0  # another item is another set


def test_the_member_order_does_not_change_the_fingerprint(reg_md: Regulation) -> None:
    members, _ = fv.fp.build_team(reg_md, TEAM)
    assert fv.fingerprint(members) == fv.fingerprint(list(reversed(members)))


def test_the_pool_bytes_are_lf_and_a_function_of_the_inputs(reg_md: Regulation) -> None:
    first = fv.fp.encode(_pool(reg_md, {A: TEAM, B: TEAM}))
    assert first == fv.fp.encode(_pool(reg_md, {A: TEAM, B: TEAM}))
    assert b"\r" not in first and first.endswith(b"\n")


# -- the cache and the command ---------------------------------------------------------------


def _fill_cache(root: Path, sheet: str, pastes: dict[str, str]) -> None:
    """A cache as `fetch_pastes.Cache` leaves it: the bytes and a log of their hashes."""
    log = {}

    def put(key: str, url: str, text: str) -> None:
        raw = text.encode("utf-8")
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        log[key] = {
            "url": url,
            "fetchedAt": "2026-12-12T00:00:00Z",
            "bytes": len(raw),
            "sha256": fv.fp.sha256(raw),
        }

    export = f"https://docs.google.com/spreadsheets/d/{fv.SHEET_ID}/export?format=csv&gid=1931060032"
    put("sheet.csv", export, sheet)
    for paste_id, text in pastes.items():
        put(f"pastes/{paste_id}.txt", f"https://pokepast.es/{paste_id}/raw", text)
    (root / "fetch-log.json").write_bytes(json.dumps(log, indent=2).encode("utf-8"))


def test_offline_reads_the_cache_and_a_miss_is_notcached(tmp_path: Path) -> None:
    _fill_cache(tmp_path, SHEET, {A: TEAM})
    cache = fv.Cache(tmp_path, refetch=False, delay=0.0, offline=True)
    raw, record = cache.get(f"pastes/{A}.txt", f"https://pokepast.es/{A}/raw")
    assert raw == TEAM.encode("utf-8") and record["fetchedAt"] == "2026-12-12T00:00:00Z"
    with pytest.raises(fv.NotCached):
        cache.get(f"pastes/{B}.txt", f"https://pokepast.es/{B}/raw")
    assert cache.fetched == 0  # no network


def test_fetch_all_marks_what_the_offline_cache_lacks(tmp_path: Path) -> None:
    _fill_cache(tmp_path, SHEET, {A: TEAM})
    cache = fv.Cache(tmp_path, refetch=False, delay=0.0, offline=True)
    got, _ = fv.sheet_candidates(fv.parse_sheet(SHEET), only_evs=True)
    unique, _ = fv.dedup_pastes(got)
    first, second = fv.fetch_all(unique, cache)
    assert first.raw == TEAM.encode("utf-8") and first.error is None
    assert second.raw is None and second.error == "not in the cache (--offline)"


def test_a_failing_curl_is_kept_as_that_pastes_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(url: str, dest: Path) -> dict:
        raise SystemExit(f"{url}: curl failed: HTTP 404")

    monkeypatch.setattr(fv.fp, "curl_get", boom)
    cache = fv.Cache(tmp_path, refetch=False, delay=0.0)
    got, _ = fv.sheet_candidates(fv.parse_sheet(SHEET), only_evs=True)
    (only, *_) = fv.fetch_all(got[:1], cache)
    assert only.raw is None and "curl failed: HTTP 404" in only.error


def test_main_offline_writes_a_pool_the_loader_and_the_spread_reader_accept(
    reg_md: Regulation, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir, out = tmp_path / "cache", tmp_path / "out" / "regmd-vgcpastes.json"
    extra = tmp_path / "extra.txt"
    extra.write_bytes(f"https://pokepast.es/{D} Rental 1\n".encode())
    _fill_cache(cache_dir, SHEET, {A: TEAM, B: NO_SP, D: OTHER_ITEMS})
    argv = [
        "--tab", "md", "--offline", "--cache", str(cache_dir), "--out", str(out), "--paste-file", str(extra),
    ]  # fmt: skip
    fv.main(argv)
    first = out.read_bytes()
    fv.main(argv)
    assert out.read_bytes() == first  # a rerun from the cache writes the same bytes
    assert b"\r" not in first

    pool = json.loads(first)
    assert [t["id"] for t in pool["teams"]] == [A, D]
    assert pool["excluded"][0]["id"] == B
    assert pool["source"]["pasteFiles"][0]["name"] == "extra.txt"  # a name, not a machine path
    assert str(tmp_path) not in first.decode("utf-8")
    assert pool["teams"][1]["source"] == {
        "pasteFile": "extra.txt",
        "pasteFileLine": 1,
        "paste": f"https://pokepast.es/{D}",
        "pasteId": D,
        "fetchedAt": "2026-12-12T00:00:00Z",
        "sha256": fv.fp.sha256(OTHER_ITEMS.encode("utf-8")),
    }

    loaded = load_pool(out)
    assert [t.id for t in loaded.teams] == [A, D]
    sets, used, teams = _spread_sets_from_pool_files(reg_md, [out])
    assert (used, teams) == ([out.stem], 2) and len(sets) == 12
    assert "excluded" in capsys.readouterr().out


def test_main_limit_takes_only_the_first_pastes(reg_md: Regulation, tmp_path: Path) -> None:
    _ = reg_md
    cache_dir, out = tmp_path / "cache", tmp_path / "pool.json"
    _fill_cache(cache_dir, SHEET, {A: TEAM, B: TEAM})
    fv.main(["--offline", "--cache", str(cache_dir), "--out", str(out), "--limit", "1"])
    pool = json.loads(out.read_bytes())
    assert [t["id"] for t in pool["teams"]] == [A]
    assert pool["source"]["limit"] == 1


def test_a_custom_gid_needs_its_regulation() -> None:
    args = fv.build_parser().parse_args(["--gid", "123"])
    with pytest.raises(SystemExit, match="--regulation"):
        fv.resolve_target(args)
    args = fv.build_parser().parse_args(["--gid", "123", "--regulation", MD])
    assert fv.resolve_target(args) == (fv.SHEET_ID, "123", "gid123", MD)
    assert fv.resolve_target(fv.build_parser().parse_args(["--tab", "mc"])) == (
        fv.SHEET_ID,
        "2001945654",
        "mc",
        "gen9championsvgc2026regmc",
    )
