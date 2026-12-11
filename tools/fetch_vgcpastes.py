"""Imports SP-included teams from the VGCPastes Master Repository sheet and from pokepaste lists.

The repository is a community Google Sheet (``1axlwmzPA49rYkqXh7zHvAtSP-TKbM0ijGYBPRflLSWw``)
that collects teams posted for the Champions formats, one tab per regulation:

* ``md``: "Champions M-D" (gid 1931060032)
* ``mc``: "Champions M-C" (gid 2001945654)

Each row names the team's creator, the event and rank when there is one, the date it was
shared, and a ``pokepast.es`` link. In the Champions format the ``EVs:`` line of a paste holds
the SP, so a paste is the one place a spread is published whole (open team sheets blank it).
The sheet's ``EVs`` column says whether the paste has them (``Yes``/``No``).

This tool reuses the parsing, mega-forme normalisation and validation of
``tools/fetch_pastes.py`` (the Match Up Web importer) unchanged and adds what a shared,
growing list needs:

1. the header row is found by its cells (``Pokepaste`` and ``Team ID``), and every column is
   read by its header name; the sheet has two ``Team ID`` columns, the first one is used
2. ``--only-evs`` (default): a row whose ``EVs`` cell is not ``Yes`` is skipped before it is
   fetched, and a paste with no SP on any member is rejected with its own reason
   (``--include-no-evs`` keeps both)
3. ``--paste-file`` merges extra ``pokepast.es`` URLs (one per line, ``#`` starts a comment,
   an optional label after the URL becomes the team's name), e.g. rentals or articles
4. a paste listed twice is kept once (the first listing wins, in sheet order, then the paste
   file) and every dropped listing is recorded under ``duplicatePastes``. Teams that
   differ by paste id but hold the same six sets are counted under
   ``fingerprintDuplicates`` and kept, unless ``--dedup-fingerprint`` drops the later ones
5. a team with any problem is excluded whole and listed with its reasons, never repaired; a
   field a paste leaves out is not filled in (``teams.py``: no fourth source). A paste that
   cannot be fetched is excluded the same way, with the reason, rather than stopping the run

The creator is the point of the sheet for evaluation that splits by player, so every team
carries ``source.creator`` (the sheet's Full Name, else Owner), ``fullName``, ``owner``,
``event``, ``rank``, ``dateShared``, ``teamId`` and the row, copied as written; the sheet's
``-`` placeholder becomes ``null``.

Fetching is curl in a subprocess (``fetch_pastes.curl_get``), cached byte for byte with a
log of hashes, so a rerun from the cache writes the same bytes. Nothing fetched is committed:
``data/`` is gitignored.

    # Reg M-D, the 171 listed teams (EVs=Yes only)
    uv run python tools/fetch_vgcpastes.py --tab md
    # a smoke test of five pastes, then the same offline from the cache
    uv run python tools/fetch_vgcpastes.py --tab md --limit 5
    uv run python tools/fetch_vgcpastes.py --tab md --limit 5 --offline
    # add rental / article pastes
    uv run python tools/fetch_vgcpastes.py --tab md --paste-file rentals.txt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_pastes as fp  # noqa: E402

from pokeuraou.atomicfile import write_bytes_atomic  # noqa: E402
from pokeuraou.regulation import Regulation, load_regulation, regulation_dir, to_id  # noqa: E402

SHEET_ID = "1axlwmzPA49rYkqXh7zHvAtSP-TKbM0ijGYBPRflLSWw"
TOOL = "tools/fetch_vgcpastes.py"

#: tab -> (gid, regulation). ``--sheet-id`` / ``--gid`` override the sheet and the tab.
TABS: dict[str, tuple[str, str]] = {
    "md": ("1931060032", "gen9championsvgc2026regmd"),
    "mc": ("2001945654", "gen9championsvgc2026regmc"),
}

PASTE_URL = fp.PASTE_URL

CHARACTER = (
    "VGCPastes Master Repository に投稿された公開構築。使用率ではなく、コミュニティが共有した構築を"
    "投稿ごとに 1 つずつ並べたもの。作成者・大会・順位は source に残してあり、作成者ごとの評価に使える。"
)
ROLE = "配分（SP）つきの構築の出典。paste の `EVs:` 欄に書かれた数字を SP として読む。"
NOTES = {
    "sp": "paste の `EVs:` 欄に書かれている数字は SP（Champions の形式。合計 66・各 32 まで）",
    "normalisation": (
        "メガ形で書かれた個体は、持っている石から素の種族に戻す（fetch_pastes.py と同じ。"
        "`writtenAs` が paste の表記）"
    ),
    "exclusion": (
        "問題が 1 つでもある構築は丸ごと除外し、理由を excluded に残す。欠けた欄は推測しない"
        "（teams.py: 4 つめの出典を作らない）"
    ),
    "noSp": "--only-evs（既定）では、EVs 列が Yes でも paste のどの個体にも SP が無い構築は除外する",
    "duplicates": (
        "同じ paste が複数の行にある場合は最初の 1 件だけ残し、残りは duplicatePastes に記録する。"
        "paste が違っても 6 匹の中身が同じ構築は fingerprintDuplicates に数える（既定では残す）"
    ),
    "placeholders": "シートの `-` と空欄は null にする。それ以外は書かれたとおり",
}

#: What an ``EVs`` cell says when the paste has the SP.
EVS_YES = "yes"


class NotCached(Exception):  # noqa: N818 - a plain control-flow signal, not an error to report
    """``--offline`` and the file is not in the cache."""


# -- the sheet ---------------------------------------------------------------------------


def _norm(cell: str) -> str:
    return re.sub(r"\s+", " ", cell).strip().lower()


def _clean(cell: str | None) -> str | None:
    """A cell as written, whitespace collapsed; the sheet's ``-`` placeholder and blank are ``None``."""
    if cell is None:
        return None
    text = re.sub(r"\s+", " ", cell).strip()
    return None if text in {"", "-"} else text


@dataclass(frozen=True, slots=True)
class SheetRow:
    """One listed team. ``row`` is the 1-based spreadsheet row."""

    row: int
    team_id: str | None
    description: str | None
    full_name: str | None
    paste_id: str | None
    evs: str | None
    extracted: str | None
    date_shared: str | None
    event: str | None
    rank: str | None
    source_link: str | None
    owner: str | None


@dataclass(frozen=True, slots=True)
class ParsedSheet:
    title: str | None
    header_row: int  # 1-based
    rows: list[SheetRow]


#: header (normalised) -> SheetRow field. The first column with a header name is used.
COLUMNS = {
    "team id": "team_id",
    "team description": "description",
    "full name": "full_name",
    "pokepaste": "paste",
    "evs": "evs",
    "extracted paste?": "extracted",
    "date shared": "date_shared",
    "tournament / event": "event",
    "rank": "rank",
    "link to source": "source_link",
    "owner": "owner",
}


def parse_sheet(text: str) -> ParsedSheet:
    """The listed teams of one tab, in sheet order.

    The header row is the first one holding both a ``Pokepaste`` and a ``Team ID`` cell; the
    CSV is read as CSV because header cells span lines. Rows with neither a team id nor a
    paste link are blank separators and are ignored; a team id without a link is kept (its
    ``paste_id`` is ``None``) so the caller can say so.
    """
    rows = list(csv.reader(io.StringIO(text, newline="")))
    header_index = next(
        (i for i, row in enumerate(rows) if {"pokepaste", "team id"} <= {_norm(c) for c in row}), None
    )
    if header_index is None:
        raise SystemExit("sheet: no row with both 'Pokepaste' and 'Team ID' headers")
    index: dict[str, int] = {}
    for col, cell in enumerate(rows[header_index]):
        key = COLUMNS.get(_norm(cell))
        if key is not None and key not in index:
            index[key] = col
    title = next((c.strip() for row in rows[:header_index] for c in row if c.strip()), None)

    def cell(row: list[str], key: str) -> str | None:
        col = index.get(key)
        return row[col] if col is not None and col < len(row) else None

    out: list[SheetRow] = []
    for number, row in enumerate(rows[header_index + 1 :], start=header_index + 2):
        match = PASTE_URL.search(cell(row, "paste") or "")
        team_id = _clean(cell(row, "team_id"))
        if match is None and team_id is None:
            continue
        out.append(
            SheetRow(
                row=number,
                team_id=team_id,
                description=_clean(cell(row, "description")),
                full_name=_clean(cell(row, "full_name")),
                paste_id=match.group(1) if match else None,
                evs=_clean(cell(row, "evs")),
                extracted=_clean(cell(row, "extracted")),
                date_shared=_clean(cell(row, "date_shared")),
                event=_clean(cell(row, "event")),
                rank=_clean(cell(row, "rank")),
                source_link=_clean(cell(row, "source_link")),
                owner=_clean(cell(row, "owner")),
            )
        )
    return ParsedSheet(title=title, header_row=header_index + 1, rows=out)


# -- extra pastes ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PasteLine:
    line: int  # 1-based
    paste_id: str
    label: str | None


def parse_paste_file(text: str) -> list[PasteLine]:
    """``pokepast.es`` URLs, one per line; ``#`` starts a comment (whole line or after the URL).

    Text after the URL on the same line is the team's label. A line that is neither blank, a
    comment nor a paste URL stops the run: a typo should not silently drop a team.
    """
    out: list[PasteLine] = []
    bad: list[str] = []
    for number, raw in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = PASTE_URL.match(line)
        if match is None:
            bad.append(f"line {number}: {raw.strip()!r}")
            continue
        label = re.sub(r"^/raw\b", "", line[match.end() :]).strip() or None
        out.append(PasteLine(number, match.group(1), label))
    if bad:
        raise SystemExit("paste file: not a pokepast.es URL: " + "; ".join(bad))
    return out


# -- candidates, filtering and deduplication -----------------------------------------------


@dataclass(slots=True)
class Candidate:
    """A paste to fetch, with where it was listed."""

    paste_id: str
    name: str
    origin: dict[str, Any]  # the team's ``source`` fields known before the fetch
    evs_listed: bool | None = None  # the sheet's EVs cell; None for a paste file


def sheet_candidates(
    parsed: ParsedSheet, *, only_evs: bool
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """Candidates from the sheet and the rows skipped (with the reason)."""
    out: list[Candidate] = []
    skipped: list[dict[str, Any]] = []
    for r in parsed.rows:
        if r.paste_id is None:
            skipped.append({"sheetRow": r.row, "teamId": r.team_id, "reason": "no pokepast.es link"})
            continue
        listed = (r.evs or "").lower() == EVS_YES
        if only_evs and not listed:
            skipped.append(
                {"sheetRow": r.row, "teamId": r.team_id, "reason": f"EVs is {r.evs!r}, not 'Yes'"}
            )
            continue
        creator = r.full_name or r.owner
        origin: dict[str, Any] = {
            "teamId": r.team_id,
            "sheetRow": r.row,
            "creator": creator,
            "fullName": r.full_name,
            "owner": r.owner,
            "event": r.event,
            "rank": r.rank,
            "dateShared": r.date_shared,
            "evs": r.evs,
            "pasteOrigin": r.extracted,
            "sourceLink": r.source_link,
        }
        name = r.description or r.team_id or r.paste_id
        out.append(Candidate(r.paste_id, name, origin, listed))
    return out, skipped


def paste_file_candidates(lines: list[PasteLine], file_name: str) -> list[Candidate]:
    return [
        Candidate(
            p.paste_id,
            p.label or p.paste_id,
            {"pasteFile": file_name, "pasteFileLine": p.line},
        )
        for p in lines
    ]


def dedup_pastes(candidates: list[Candidate]) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """Keep the first listing of each paste id; return the dropped ones with what they duplicate."""
    kept: dict[str, Candidate] = {}
    dropped: list[dict[str, Any]] = []
    for c in candidates:
        first = kept.get(c.paste_id)
        if first is None:
            kept[c.paste_id] = c
            continue
        dropped.append(
            {
                "pasteId": c.paste_id,
                "dropped": _where(c),
                "keptListing": _where(first),
            }
        )
    return list(kept.values()), dropped


def _where(c: Candidate) -> dict[str, Any]:
    keys = ("teamId", "sheetRow", "creator", "pasteFile", "pasteFileLine")
    return {k: c.origin[k] for k in keys if c.origin.get(k) is not None}


def fingerprint(members: list[dict[str, Any]]) -> str:
    """The six sets, order-free: species (as the roster names it), item, ability, nature, moves, SP."""
    sets = sorted(
        json.dumps(
            [
                to_id(m["species"]),
                to_id(m["item"] or ""),
                to_id(m["ability"] or ""),
                m["nature"],
                sorted(to_id(x) for x in m["moves"]),
                sorted(m["sp"].items()),
            ]
        )
        for m in members
    )
    return hashlib.sha256("\n".join(sets).encode("utf-8")).hexdigest()[:16]


# -- one team ------------------------------------------------------------------------------


def team_problems(
    members: list[dict[str, Any]],
    problems: list[dict[str, Any]],
    *,
    only_evs: bool,
    require_all_sp: bool,
    excluded_moves: set[str],
) -> list[dict[str, Any]]:
    """``build_team``'s problems plus this importer's: blank SP and the engine-refused moves."""
    out = list(problems)

    def add(field_: str, reason: str) -> None:
        out.append({"member": None, "writtenAs": None, "field": field_, "reason": reason})

    if members:
        blank = [i for i, m in enumerate(members) if not m["sp"]]
        if only_evs and len(blank) == len(members):
            add("sp", "no SP on any member (the EVs lines are blank or zero)")
        elif require_all_sp and blank:
            add("sp", f"{len(blank)} of {len(members)} members have no SP")
    refused = sorted({to_id(mv) for m in members for mv in m["moves"]} & excluded_moves)
    if refused:
        add("moves", f"excluded move: {', '.join(refused)}")
    return out


@dataclass(slots=True)
class Fetched:
    candidate: Candidate
    raw: bytes | None
    record: dict[str, Any] | None
    error: str | None = None


def fetch_all(candidates: list[Candidate], cache: fp.Cache) -> list[Fetched]:
    """Every candidate's paste text. A paste that cannot be had is kept with its error."""
    out: list[Fetched] = []
    for c in candidates:
        try:
            raw, record = cache.get(f"pastes/{c.paste_id}.txt", f"https://pokepast.es/{c.paste_id}/raw")
        except NotCached:
            out.append(Fetched(c, None, None, "not in the cache (--offline)"))
        except SystemExit as exc:
            message = str(exc)
            if "cached bytes are not the ones fetched" in message or "curl is not on PATH" in message:
                raise  # an edited cache or a missing curl stops the run, as in fetch_pastes
            out.append(Fetched(c, None, None, f"fetch failed: {message[:200]}"))
        else:
            out.append(Fetched(c, raw, record))
    return out


class Cache(fp.Cache):
    """``fetch_pastes.Cache`` that can refuse to touch the network and notices a changed URL."""

    def __init__(self, root: Path, *, refetch: bool, delay: float, offline: bool = False) -> None:
        super().__init__(root, refetch=refetch, delay=delay)
        self.offline = offline

    def get(self, key: str, url: str) -> tuple[bytes, dict[str, Any]]:
        known = self.log.get(key)
        if known is not None and known.get("url") != url and not self.offline:
            del self.log[key]  # another sheet or tab behind the same cache directory: take it again
        if self.offline and (self.refetch or not (self.root / key).exists() or key not in self.log):
            raise NotCached(key)
        return super().get(key, url)


# -- the pool file -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Options:
    only_evs: bool = True
    require_all_sp: bool = False
    dedup_fingerprint: bool = False
    excluded_moves: frozenset[str] = frozenset()


@dataclass(slots=True)
class SheetInfo:
    """What the pool records about the sheet read."""

    sheet_id: str
    gid: str
    tab: str
    title: str | None
    header_row: int
    rows_listed: int
    export: str
    record: dict[str, Any]  # fetchedAt, sha256 of the CSV bytes
    skipped: list[dict[str, Any]] = field(default_factory=list)


def sheet_url(sheet_id: str) -> str:
    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/"


def pool_id_for(reg: Regulation, tab: str) -> str:
    return f"{regulation_short(reg.meta.format_id)}-vgcpastes" if tab in TABS else f"vgcpastes-{tab}"


def regulation_short(format_id: str) -> str:
    match = re.search(r"(reg[a-z0-9]+)$", format_id)
    return match.group(1) if match else format_id


def build_pool(
    reg: Regulation,
    sheet: SheetInfo | None,
    fetched: list[Fetched],
    *,
    duplicates: list[dict[str, Any]],
    options: Options = Options(),  # noqa: B008 - frozen dataclass default
    paste_files: list[dict[str, Any]] | None = None,
    pool_id: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """The output document. A pure function of its inputs, so the cache reproduces it."""
    dump_bytes = (regulation_dir() / f"{reg.meta.format_id}.json").read_bytes()
    dump_meta = json.loads(dump_bytes)["meta"]

    def written_as_mega(member: dict[str, Any]) -> bool:
        species = reg.species.get(to_id(member["writtenAs"]))
        return species is not None and species.is_mega

    teams: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for item in fetched:
        c = item.candidate
        source: dict[str, Any] = {}
        if sheet is not None and "sheetRow" in c.origin:
            source = {"sheet": sheet_url(sheet.sheet_id), "gid": sheet.gid, "tab": sheet.tab}
        source |= {k: v for k, v in c.origin.items() if v is not None}
        source |= {"paste": f"https://pokepast.es/{c.paste_id}", "pasteId": c.paste_id}
        if item.record is not None:
            source["fetchedAt"] = item.record["fetchedAt"]
            source["sha256"] = item.record["sha256"]
        team: dict[str, Any] = {"id": c.paste_id, "name": c.name, "source": source}
        if item.raw is None:
            problems = [{"member": None, "writtenAs": None, "field": "fetch", "reason": item.error}]
            excluded.append({**team, "team": [], "problems": problems})
            continue
        try:
            text = item.raw.decode("utf-8")
        except UnicodeDecodeError:
            problems = [{"member": None, "writtenAs": None, "field": "fetch", "reason": "not UTF-8 text"}]
            excluded.append({**team, "team": [], "problems": problems})
            continue
        members, problems = fp.build_team(reg, text)
        problems = team_problems(
            members,
            problems,
            only_evs=options.only_evs,
            require_all_sp=options.require_all_sp,
            excluded_moves=set(options.excluded_moves),
        )
        team["team"] = members
        (excluded if problems else teams).append({**team, "problems": problems} if problems else team)

    # Same six sets under different paste ids: counted, and dropped only on request.
    groups: dict[str, list[dict[str, Any]]] = {}
    for t in teams:
        groups.setdefault(fingerprint(t["team"]), []).append(t)
    fingerprint_duplicates = [
        {
            "fingerprint": fpr,
            "kept": ts[0]["id"],
            "alsoListedAs": [
                {"id": t["id"], **{k: t["source"][k] for k in ("teamId", "creator") if t["source"].get(k)}}
                for t in ts[1:]
            ],
        }
        for fpr, ts in groups.items()
        if len(ts) > 1
    ]
    if options.dedup_fingerprint:
        drop = {t["id"] for ts in groups.values() for t in ts[1:]}
        teams = [t for t in teams if t["id"] not in drop]

    listed = [m for t in teams + excluded for m in t["team"]]
    kept = [m for t in teams for m in t["team"]]
    totals = [sum(m["sp"].values()) for m in kept]
    by_field = Counter(f for t in excluded for f in sorted({p["field"] for p in t["problems"]}))
    creators = {t["source"].get("creator") for t in teams if t["source"].get("creator")}
    sheet_skipped = sheet.skipped if sheet else []
    return {
        "id": pool_id or pool_id_for(reg, sheet.tab if sheet else "md"),
        "name": f"VGCPastes の {reg.meta.format_id} 構築（pokepaste、SP つき）",
        "regulation": reg.meta.format_id,
        "character": CHARACTER,
        "role": ROLE,
        "notes": NOTES,
        "source": {
            "kind": "VGCPastes Master Repository",
            **(
                {
                    "sheet": sheet_url(sheet.sheet_id),
                    "sheetId": sheet.sheet_id,
                    "gid": sheet.gid,
                    "tab": sheet.tab,
                    "sheetTitle": sheet.title,
                    "headerRow": sheet.header_row,
                    "export": sheet.export,
                    "fetchedAt": sheet.record["fetchedAt"],
                    "sha256": sheet.record["sha256"],
                }
                if sheet
                else {"sheet": None}
            ),
            "pasteFiles": paste_files or [],
            "onlyEvs": options.only_evs,
            "requireAllSp": options.require_all_sp,
            "dedupFingerprint": options.dedup_fingerprint,
            "excludedMoves": sorted(options.excluded_moves),
            "limit": limit,
            "tool": TOOL,
        },
        "validatedAgainst": {
            "formatId": dump_meta["formatId"],
            "showdownCommit": dump_meta["showdownCommit"],
            "generatedAt": dump_meta["generatedAt"],
            "sha256": fp.sha256(dump_bytes),
        },
        "counts": {
            "sheetRowsListed": sheet.rows_listed if sheet else 0,
            "sheetRowsSkipped": len(sheet_skipped),
            "duplicatePastes": len(duplicates),
            "fingerprintDuplicates": len(fingerprint_duplicates),
            "teams": {"listed": len(fetched), "kept": len(teams), "excluded": len(excluded)},
            "members": {"listed": len(listed), "kept": len(kept)},
            "writtenAsMega": {
                "listed": sum(map(written_as_mega, listed)),
                "kept": sum(map(written_as_mega, kept)),
            },
            "spTotalKept": [min(totals), max(totals)] if totals else None,
            "membersWithoutSpKept": sum(1 for m in kept if not m["sp"]),
            "creatorsKept": len(creators),
            "excludedByField": dict(sorted(by_field.items())),
        },
        "teams": teams,
        "excluded": excluded,
        "skipped": sheet_skipped,
        "duplicatePastes": duplicates,
        "fingerprintDuplicates": fingerprint_duplicates,
    }


# -- command line ----------------------------------------------------------------------------


def resolve_target(args: argparse.Namespace) -> tuple[str, str, str, str]:
    """(sheet id, gid, tab label, regulation id) from the flags."""
    if args.gid is not None:
        if args.regulation is None:
            raise SystemExit("--gid needs --regulation (the tab's regulation is not inferred)")
        return args.sheet_id, args.gid, f"gid{args.gid}", args.regulation
    gid, regulation = TABS[args.tab]
    return args.sheet_id, gid, args.tab, args.regulation or regulation


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tab", choices=sorted(TABS), default="md", help="sheet tab (default md)")
    ap.add_argument("--sheet-id", default=SHEET_ID, help="another Google Sheet with the same columns")
    ap.add_argument("--gid", default=None, help="another tab by gid (needs --regulation)")
    ap.add_argument("--regulation", default=None, help="format id (default: the tab's)")
    evs = ap.add_mutually_exclusive_group()
    evs.add_argument("--only-evs", action="store_true", help="(default) EVs=Yes rows with SP in the paste")
    evs.add_argument("--include-no-evs", action="store_true", help="also EVs=No rows and pastes without SP")
    ap.add_argument("--require-all-sp", action="store_true", help="reject a team with a member without SP")
    ap.add_argument(
        "--exclude-moves", nargs="*", default=[], metavar="MOVE", help="reject teams with these moves"
    )
    ap.add_argument("--dedup-fingerprint", action="store_true", help="drop later teams with the same sets")
    ap.add_argument("--paste-file", type=Path, default=None, help="pokepast.es URLs, one per line")
    ap.add_argument("--no-sheet", action="store_true", help="read only --paste-file")
    ap.add_argument("--cache", type=Path, default=None, help="default data/pool/vgcpastes-<tab>/")
    ap.add_argument("--out", type=Path, default=None, help="default data/pool/reg<tab>-vgcpastes.json")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between network requests")
    ap.add_argument("--offline", action="store_true", help="the cache only; no network")
    ap.add_argument("--refetch", action="store_true", help="take the sheet and every paste again")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pastes (smoke test)")
    ap.add_argument("--show-excluded", type=int, default=25, help="excluded teams to print (default 25)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    sheet_id, gid, tab, regulation = resolve_target(args)
    if args.no_sheet and args.paste_file is None:
        raise SystemExit("--no-sheet needs --paste-file")
    reg = load_regulation(regulation)
    options = Options(
        only_evs=not args.include_no_evs,
        require_all_sp=args.require_all_sp,
        dedup_fingerprint=args.dedup_fingerprint,
        excluded_moves=frozenset(to_id(m) for m in args.exclude_moves),
    )
    pool_id = pool_id_for(reg, tab)
    cache_dir = args.cache or ROOT / "data" / "pool" / (f"vgcpastes-{tab}")
    out_path = args.out or ROOT / "data" / "pool" / f"{pool_id}.json"
    cache = Cache(cache_dir, refetch=args.refetch, delay=args.delay, offline=args.offline)

    candidates: list[Candidate] = []
    sheet: SheetInfo | None = None
    if not args.no_sheet:
        export = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
        try:
            sheet_bytes, record = cache.get("sheet.csv", export)
        except NotCached:
            raise SystemExit(f"--offline: {cache_dir / 'sheet.csv'} is not cached") from None
        parsed = parse_sheet(sheet_bytes.decode("utf-8"))
        from_sheet, skipped = sheet_candidates(parsed, only_evs=options.only_evs)
        candidates += from_sheet
        sheet = SheetInfo(
            sheet_id=sheet_id,
            gid=gid,
            tab=tab,
            title=parsed.title,
            header_row=parsed.header_row,
            rows_listed=len(parsed.rows),
            export=export,
            record=record,
            skipped=skipped,
        )
    paste_files: list[dict[str, Any]] = []
    if args.paste_file is not None:
        raw = args.paste_file.read_bytes()
        candidates += paste_file_candidates(parse_paste_file(raw.decode("utf-8")), args.paste_file.name)
        paste_files.append({"name": args.paste_file.name, "sha256": fp.sha256(raw)})

    unique, duplicates = dedup_pastes(candidates)
    if args.limit is not None:
        unique = unique[: args.limit]
    fetched = fetch_all(unique, cache)

    pool = build_pool(
        reg, sheet, fetched, duplicates=duplicates, options=options, paste_files=paste_files,
        pool_id=pool_id, limit=args.limit,
    )
    body = fp.encode(pool)
    write_bytes_atomic(out_path, body)
    report(pool, cache, args.show_excluded)
    print(f"-> {out_path} ({len(body):,} bytes, sha256 {fp.sha256(body)})")


def report(pool: dict[str, Any], cache: fp.Cache, show: int) -> None:
    c = pool["counts"]
    teams, members, mega = c["teams"], c["members"], c["writtenAsMega"]
    src = pool["source"]
    print(
        f"{pool['regulation']} tab {src.get('tab')}: {c['sheetRowsListed']} rows listed, "
        f"{c['sheetRowsSkipped']} skipped, {c['duplicatePastes']} duplicate pastes; "
        f"{cache.fetched} fetched now"
    )
    print(
        f"teams kept {teams['kept']}, excluded {teams['excluded']} (of {teams['listed']}); "
        f"members {members['listed']} listed, {members['kept']} kept; written as the mega forme "
        f"{mega['listed']} listed, {mega['kept']} kept; SP totals of the kept {c['spTotalKept']}; "
        f"{c['creatorsKept']} creators; {c['fingerprintDuplicates']} fingerprint duplicates"
    )
    if c["excludedByField"]:
        print("excluded by field: " + ", ".join(f"{k} {v}" for k, v in c["excludedByField"].items()))
    skipped = Counter(s["reason"] for s in pool["skipped"])
    for reason, n in skipped.most_common():
        print(f"  skipped {n} rows: {reason}")
    for team in pool["excluded"][:show]:
        reasons = "; ".join(
            f"{p['writtenAs'] or 'team'} {p['field']}: {p['reason']}" for p in team["problems"]
        )
        print(f"  excluded {team['name']!r} ({team['source']['paste']}): {reasons}")
    if len(pool["excluded"]) > show:
        print(f"  ... {len(pool['excluded']) - show} more excluded (see 'excluded' in the pool file)")


if __name__ == "__main__":
    main()
