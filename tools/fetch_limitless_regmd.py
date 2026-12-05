"""Builds a Reg M-D pool from real Limitless tournament team sheets (Phase D3-1).

Reportworm (`fetch_standings.py`) carries the official events; the first weeks of Reg M-D
(from 2026-12-02) are online grassroots events on Limitless, whose public API publishes
each entrant's open team sheet (species, ability, item, nature, four moves). This tool
turns those sheets into a pool file the generation and match tools read
(`data/pool/regmd-limitless.json`), under the same rules as `field_pool.py`:

* **No team is made up.** Every pool team is one entrant's sheet, whole. A sheet with one
  problem (unknown species, illegal move or item, Species / Item Clause, a Tera type, a
  sheet Showdown's own validator refuses) is rejected whole and the reason is counted.
* **Which events are Reg M-D.** Limitless has no M-D format code, so organisers file M-D
  events under ``M-C``, ``CUSTOM`` or nothing. An event is kept when it is dated on or
  after ``--since`` and its title says M-D (``REG M-D``, ``Reg MD``, ``Regulation M-D``,
  ``Champions-MD`` ...). A title that names another regulation (M-C, SV Reg F-I) or a
  Scarlet/Violet format code drops it. Any other event on or after ``--since`` is kept only
  on evidence: at least ``--evidence-min`` of its valid sheets use something M-C does not
  allow (a newly legal species, item or ability).
* **Archetypes.** Sheets are grouped by their six species. A group's weight is how many of
  its sheets made the top cut, then how many entered, then their total wins; the
  representative is the group's best-placed sheet.
* **Spreads.** A sheet shows no spread (SP). The spread is the IKA-407 rule: the reference
  pools' commonest spread of the species with the same nature (``pool-nature``), else of
  the species (``pool-species``), else `rankedentry.neutral_spread` (``neutral``), which is
  how the newly legal species get theirs.
* **Moves the engine refuses.** ``--exclude-moves`` names moves the Rust engine answers
  with `EngineRefused` (Sleep Talk's ``sleepUsable`` at the time of writing): a sheet with
  one is refused with that reason and its group falls back to the next sheet, so the pool
  stays playable end to end. The pool file lists what was excluded.
* **Pairs kept at their real share.** Six-species deduplication counts a popular core once
  per distinct team, so a core whose players vary the other four (Dondozo + Tatsugiri:
  106 of 1,561 sheets on 2026-12-06) lands far below its share of the sheets.
  ``--min-pair dondozo+tatsugiri=8`` (repeatable; ``--eval-min-pair`` for the eval pool)
  moves the best-ranked real groups holding both species from below the cut into the
  pool, replacing its lowest-ranked teams that hold no requested pair. Nothing is made up:
  a promoted team is a real sheet like any other, marked ``source.promotedForPair``.
* **Mega abilities.** A sheet that records the mega forme's ability is normalised to the
  species' commonest pre-mega ability among the sheets (else its first ability), and the
  team says so.

Raw API responses are cached under ``data/standings/limitless-regmd/`` (gitignored, not
redistributed); ``--offline`` rebuilds from the cache alone.

    fetch_limitless_regmd.py --spread-pools <pool120.json> <regmc-matchupweb.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou.regulation import STAT_IDS, Regulation, load_regulation, repo_root, to_id  # noqa: E402

API = "https://play.limitlesstcg.com/api"
USER_AGENT = "pokeuraou/0.0 (Pokemon Champions doubles solver; personal research; manual fetch)"
REG_MD = "gen9championsvgc2026regmd"
REG_MC = "gen9championsvgc2026regmc"
SINCE = "2026-12-02"

#: Titles that name Reg M-D. ``M-D``, ``MD``, ``M D`` after "reg"/"regulation"/"champions",
#: or a bare ``M-D`` token.
_MD_TITLE = re.compile(r"(?:\breg(?:ulation)?\.?\s*|champions[\s-]*|\b)m[\s-]?d\b", re.IGNORECASE)
#: Titles that name another regulation: Reg M-A/B/C or a Scarlet/Violet regulation.
_OTHER_TITLE = re.compile(
    r"(?:\breg(?:ulation)?\.?\s*|champions[\s-]*)(?:m[\s-]?[abc]|[a-l])\b"
    r"|\bm-[abc]\b|\breg\s*mc\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------------------
# Network and cache


def fetch_bytes(url: str) -> bytes:
    """GET with an identifying User-Agent; falls back to curl on a stale local CA store."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            return response.read()
    except urllib.error.URLError as error:
        if "CERTIFICATE_VERIFY_FAILED" not in str(error.reason):
            raise
        curl = shutil.which("curl")
        if curl is None:
            raise SystemExit(f"TLS verification failed ({error.reason}) and curl is missing") from error
        done = subprocess.run(  # noqa: S603
            [curl, "-sS", "--fail", "--max-time", "90", "-A", USER_AGENT, url],
            capture_output=True,
            check=False,
        )
        if done.returncode != 0:
            raise SystemExit(f"curl failed: {done.stderr.decode(errors='replace')}") from error
        return done.stdout


class Cache:
    """Raw JSON responses on disk, fetched at most once each, ``delay`` seconds apart."""

    def __init__(self, root: Path, delay: float, offline: bool) -> None:
        self.root = root
        self.delay = delay
        self.offline = offline
        self._last = 0.0
        self.fetched = 0

    def get(self, name: str, url: str, *, refresh: bool = False) -> Any:  # noqa: ANN401
        path = self.root / name
        if path.exists() and (self.offline or not refresh):
            return json.loads(path.read_bytes().decode("utf-8"))
        if self.offline:
            raise SystemExit(f"--offline: {path} is not cached")
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        raw = fetch_bytes(url)
        self._last = time.monotonic()
        self.fetched += 1
        data = json.loads(raw.decode("utf-8"))  # parse before writing: a cache is valid JSON
        self.root.mkdir(parents=True, exist_ok=True)
        write_json(path, data, indent=None)
        return data


def write_json(path: Path, data: Any, *, indent: int | None = 1) -> None:  # noqa: ANN401
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def list_tournaments(
    cache: Cache, since: str, *, page_size: int = 100, max_pages: int = 10
) -> list[dict[str, Any]]:
    """Every VGC tournament listed on or after ``since`` (the list is newest first)."""
    out: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        rows = cache.get(
            f"tournaments-p{page}.json",
            f"{API}/tournaments?game=VGC&limit={page_size}&page={page}",
            refresh=True,
        )
        if not rows:
            break
        out.extend(r for r in rows if str(r.get("date", ""))[:10] >= since)
        if str(rows[-1].get("date", ""))[:10] < since or len(rows) < page_size:
            break
    seen: set[str] = set()
    unique = []
    for r in out:
        if r["id"] not in seen:
            seen.add(r["id"])
            unique.append(r)
    return unique


# ---------------------------------------------------------------------------------------
# Classification and parsing (pure; unit-tested offline)


def classify_title(meta: dict[str, Any], since: str) -> tuple[str, str]:
    """``("md" | "other" | "evidence", reason)`` from the listing alone.

    ``evidence`` means the title does not decide it and the sheets have to.
    """
    date = str(meta.get("date", ""))[:10]
    if date < since:
        return "other", f"dated {date}, before {since}"
    fmt = str(meta.get("format") or "")
    if fmt.upper().startswith("SV"):
        return "other", f"format {fmt} (Scarlet/Violet)"
    name = str(meta.get("name") or "")
    if _MD_TITLE.search(name):
        return "md", "title names M-D"
    if _OTHER_TITLE.search(name):
        return "other", "title names another regulation"
    return "evidence", f"format {fmt or '-'}, title silent"


@dataclass(frozen=True, slots=True)
class Member:
    species: str
    ability: str | None
    item: str | None
    nature: str
    moves: tuple[str, ...]
    #: The sheet recorded the mega forme's ability; ``ability`` is None until normalised.
    post_mega: bool = False


@dataclass(slots=True)
class Sheet:
    tournament: str
    tournament_name: str
    date: str
    player: str
    placing: int | None
    wins: int
    losses: int
    ties: int
    cut: bool
    members: tuple[Member, ...]

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(m.species for m in self.members)


@dataclass(slots=True)
class Tally:
    """What happened to every entry, by reason."""

    entries: int = 0
    no_sheet: int = 0
    valid: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[str]] = field(default_factory=dict)
    tera_ignored: int = 0


def _base_of_mega(reg: Regulation) -> dict[tuple[str, str], str]:
    return {(mega, stone): base for (base, stone), mega in reg.mega_by_species.items()}


def _sole_forme(reg: Regulation) -> dict[str, str]:
    """Base-species id -> its one team-legal forme, where the base itself is not in the dump.

    Champions has only Eternal Floette, and some sheets write it ``floette``: the reading is
    the only species of that name the regulation has, not a guess.
    """
    by: dict[str, list[str]] = {}
    for sid, sp in reg.species.items():
        if sp.team_legal:
            by.setdefault(to_id(sp.base_species), []).append(sid)
    return {b: v[0] for b, v in by.items() if len(v) == 1 and b not in reg.species}


def parse_sheet(raw: list[dict[str, Any]], reg: Regulation) -> tuple[tuple[Member, ...] | None, str]:
    """A Limitless ``decklist`` as six validated members, or ``(None, reason)``.

    The checks are `standings.load_standings`'s: team size, team-legal species, moves and
    items in the dump, a known nature, Species and Item Clause. A Tera type on the sheet is
    ignored: Showdown's paste export writes one by default, Champions has none, and the
    event was already judged M-D (`teraIgnored` counts them). Reasons start with a category
    word (``species``, ``move``, ``item`` ...) for the tally.
    """
    if not isinstance(raw, list) or len(raw) != reg.meta.team_size:
        return None, f"size {len(raw) if isinstance(raw, list) else 0}"
    back = _base_of_mega(reg)
    sole = _sole_forme(reg)
    members: list[Member] = []
    for mon in raw:
        item = to_id(str(mon.get("item") or ""))
        item_id = None if item in ("", "noitem", "nothing", "none") else item
        if item_id is not None and item_id not in reg.items:
            return None, f"item {item_id}"
        species_id = to_id(str(mon.get("id") or mon.get("name") or ""))
        species_id = sole.get(species_id, species_id)
        species = reg.species.get(species_id)
        if species is not None and species.is_mega:
            base = back.get((species_id, item_id or ""))
            if base is None:
                return None, f"mega forme {species_id} without its stone"
            species_id, species = base, reg.species[base]
        if species is None or not species.team_legal:
            return None, f"species {species_id}"
        moves = tuple(to_id(str(m)) for m in (mon.get("attacks") or []) if m)
        if not moves or len(moves) > reg.meta.max_move_count:
            return None, f"moves {species_id}: {len(moves)}"
        bad = [m for m in moves if m not in reg.moves]
        if bad:
            return None, f"move {bad[0]}"
        if len(set(moves)) != len(moves):
            return None, f"moves {species_id}: a move repeats"
        nature = str(mon.get("nature") or "")
        if nature not in reg.natures:
            return None, f"nature {nature or '-'}"
        ability = to_id(str(mon.get("ability") or "")) or None
        post_mega = False
        if ability is None:
            return None, f"ability {species_id}: none"
        if ability not in {to_id(a) for a in species.abilities}:
            if ability in reg.abilities and reg.mega_target(species_id, item_id):
                post_mega, ability = True, None
            else:
                return None, f"ability {ability} on {species_id}"
        members.append(Member(species_id, ability, item_id, nature, moves, post_mega))
    bases = [reg.species[m.species].base_species for m in members]
    if len(set(bases)) != len(bases):
        return None, "clause species"
    items = [m.item for m in members if m.item]
    if reg.meta.item_clause is not None and len(set(items)) != len(items):
        return None, "clause item"
    return tuple(members), ""


def md_only(members: Iterable[Member], md: Regulation, mc: Regulation) -> list[str]:
    """What on these members M-C does not allow: the evidence a sheet is an M-D one."""
    out: list[str] = []
    for m in members:
        legal_mc = mc.species.get(m.species)
        if legal_mc is None or not legal_mc.team_legal:
            out.append(f"species:{m.species}")
        if m.item and m.item not in mc.items:
            out.append(f"item:{m.item}")
        if m.ability and m.ability not in mc.abilities:
            out.append(f"ability:{m.ability}")
    return out


def cut_size(details: dict[str, Any]) -> int:
    """How many players the top cut holds (the bracket phase's 2^rounds), else 0."""
    for phase in details.get("phases") or []:
        if "BRACKET" in str(phase.get("type", "")).upper():
            return 2 ** int(phase.get("rounds") or 0)
    return 0


def parse_standings(
    meta: dict[str, Any], details: dict[str, Any], rows: list[dict[str, Any]], reg: Regulation, tally: Tally
) -> list[Sheet]:
    cut = cut_size(details)
    sheets: list[Sheet] = []
    for row in rows:
        tally.entries += 1
        deck = row.get("decklist")
        if not deck:
            tally.no_sheet += 1
            continue
        members, problem = parse_sheet(deck, reg)
        if members is None:
            tally.rejected[problem.split(" ")[0]] += 1
            tally.examples.setdefault(problem.split(" ")[0], []).append(problem)
            continue
        tally.valid += 1
        tally.tera_ignored += int(any(mon.get("tera") for mon in deck))
        rec = row.get("record") or {}
        placing = row.get("placing")
        sheets.append(
            Sheet(
                tournament=str(meta["id"]),
                tournament_name=str(meta.get("name") or ""),
                date=str(meta.get("date") or "")[:10],
                player=str(row.get("player") or row.get("name")),
                placing=int(placing) if placing is not None else None,
                wins=int(rec.get("wins") or 0),
                losses=int(rec.get("losses") or 0),
                ties=int(rec.get("ties") or 0),
                cut=bool(cut and placing is not None and int(placing) <= cut),
                members=members,
            )
        )
    return sheets


def premega_abilities(sheets: Iterable[Sheet]) -> dict[str, Counter[str]]:
    out: dict[str, Counter[str]] = {}
    for s in sheets:
        for m in s.members:
            if m.ability and not m.post_mega:
                out.setdefault(m.species, Counter())[m.ability] += 1
    return out


def group_sheets(sheets: Iterable[Sheet]) -> list[dict[str, Any]]:
    """Sheets grouped by six species, heaviest first (cut count, entries, wins)."""
    groups: dict[frozenset[str], dict[str, Any]] = {}
    for s in sheets:
        g = groups.setdefault(
            frozenset(s.species),
            {"species": frozenset(s.species), "cut": 0, "entries": 0, "wins": 0, "losses": 0, "sheets": []},
        )
        g["cut"] += int(s.cut)
        g["entries"] += 1
        g["wins"] += s.wins
        g["losses"] += s.losses
        g["sheets"].append(s)
    out = list(groups.values())
    out.sort(key=lambda g: (-g["cut"], -g["entries"], -g["wins"], sorted(g["species"])))
    return out


def ranked_sheets(group: dict[str, Any]) -> list[Sheet]:
    """A group's sheets, best placed first (cut, win share, wins, placing, newest)."""

    def key(s: Sheet) -> tuple[Any, ...]:
        games = s.wins + s.losses + s.ties
        return (
            not s.cut,
            -(s.wins / games if games else 0.0),
            -s.wins,
            s.placing if s.placing is not None else 1 << 30,
            s.date[::-1],
            s.player,
        )

    return sorted(group["sheets"], key=key)


class Spreads:
    """The IKA-407 spread rule over reference pools' sets (`field_pool.Spreads`)."""

    def __init__(self, sets: Iterable[tuple[str, str, dict[str, int]]], reg: Regulation) -> None:
        self.reg = reg
        self.have: dict[str, list[tuple[str, tuple[int, ...]]]] = {}
        for species, nature, sp in sets:
            self.have.setdefault(species, []).append((nature, tuple(int(sp.get(s, 0)) for s in STAT_IDS)))

    @classmethod
    def from_pool_files(cls, paths: Iterable[Path], reg: Regulation) -> Spreads:
        sets: list[tuple[str, str, dict[str, int]]] = []
        for path in paths:
            data = json.loads(Path(path).read_bytes().decode("utf-8"))
            for team in data["teams"]:
                for mon in team["team"]:
                    sets.append((to_id(mon["species"]), str(mon["nature"]), dict(mon.get("sp") or {})))
        return cls(sets, reg)

    def pick(self, species: str, nature: str) -> tuple[dict[str, int], str]:
        from pokeuraou.rankedentry import neutral_spread

        have = self.have.get(species, [])
        for label, found in (
            ("pool-nature", [s for n, s in have if n == nature]),
            ("pool-species", [s for _n, s in have]),
        ):
            if found:
                top = sorted(Counter(found).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                return {k: v for k, v in zip(STAT_IDS, top, strict=True) if v}, label
        return {k: v for k, v in neutral_spread(self.reg, species).items() if v}, "neutral"


def to_entry(
    sheet: Sheet, reg: Regulation, spreads: Spreads, abilities: dict[str, Counter[str]]
) -> tuple[dict[str, Any], Counter[str]]:
    """A pool team (the roster member shape) and its spread-source counts."""
    members: list[dict[str, Any]] = []
    notes: list[str] = []
    sources: Counter[str] = Counter()
    for m in sheet.members:
        ability = m.ability
        if ability is None:
            seen = abilities.get(m.species)
            ability = seen.most_common(1)[0][0] if seen else to_id(reg.species[m.species].abilities[0])
            notes.append(f"{m.species}: ability {ability} (sheet showed the mega's)")
        sp, source = spreads.pick(m.species, m.nature)
        sources[source] += 1
        member: dict[str, Any] = {
            "species": reg.species[m.species].name,
            "ability": ability,
            "item": m.item,
            "nature": m.nature,
            "moves": list(m.moves),
            "sp": sp,
            "spSource": source,
        }
        members.append(member)
    blob = json.dumps(
        [{k: v for k, v in x.items() if k != "spSource"} for x in members], sort_keys=True, ensure_ascii=False
    ).encode("utf-8")
    tid = "l" + hashlib.sha256(blob).hexdigest()[:15]
    names = " ".join(reg.species[s].name for s in sheet.species)
    entry = {
        "id": tid,
        "name": f"{sheet.date} {sheet.placing or '-'} {names}",
        "team": members,
        "source": {
            "site": "limitless",
            "tournament": sheet.tournament,
            "tournamentName": sheet.tournament_name,
            "date": sheet.date,
            "player": sheet.player,
            "placing": sheet.placing,
            "record": [sheet.wins, sheet.losses, sheet.ties],
            "cut": sheet.cut,
            "url": f"https://play.limitlesstcg.com/tournament/{sheet.tournament}/standings",
        },
        "notes": notes,
    }
    return entry, sources


# ---------------------------------------------------------------------------------------
# Building the pool


def showdown_validator() -> Any:  # noqa: ANN401
    from pokeuraou.oracle import Oracle

    return Oracle()


def showdown_problems(oracle: Any, entry: dict[str, Any], format_id: str) -> list[str]:  # noqa: ANN401
    from pokeuraou.oracle import TeamSet

    team = [
        TeamSet(
            species=m["species"],
            ability=m["ability"],
            nature=m["nature"],
            moves=list(m["moves"]),
            sp=dict(m["sp"]),
            item=m["item"],
        )
        for m in entry["team"]
    ]
    return list(oracle.validate_team(format_id, team) or [])


#: ``(species a, species b, minimum count)``; the species are ids or base-species ids.
MinPair = tuple[str, str, int]


def parse_min_pair(text: str) -> MinPair:
    """``dondozo+tatsugiri=8`` -> ``("dondozo", "tatsugiri", 8)``."""
    pair, sep, count = text.partition("=")
    a, plus, b = pair.partition("+")
    if not (sep and plus and a.strip() and b.strip() and count.strip().isdigit()):
        raise argparse.ArgumentTypeError(f"expected speciesA+speciesB=N, got {text!r}")
    return to_id(a), to_id(b), int(count)


def has_pair(species: Iterable[str], pair: MinPair, base: dict[str, str]) -> bool:
    """Whether a six holds both species of ``pair``, a forme matching its base species."""
    names = {n for sid in species for n in (sid, base.get(sid, sid))}
    return pair[0] in names and pair[1] in names


def entry_species(entry: dict[str, Any]) -> frozenset[str]:
    return frozenset(to_id(m["species"]) for m in entry["team"])


def promote_pairs(
    kept: list[dict[str, Any]],
    candidates: Iterable[tuple[frozenset[str], Any]],
    min_pairs: Iterable[MinPair],
    base: dict[str, str],
) -> list[dict[str, Any]]:
    """``kept`` with each pair raised to its minimum count.

    ``candidates`` are the groups below the cut in rank order, as ``(six species,
    thunk)``; a thunk builds the group's entry or returns None when every sheet is refused,
    and only a group holding a short pair is built. Each promoted entry replaces the
    lowest-ranked kept team holding no requested pair and joins the bottom, in rank order;
    when none is left to replace, promotion stops.
    """
    pairs = list(min_pairs)
    out = list(kept)
    candidates = list(candidates)

    def protected(entry: dict[str, Any]) -> bool:
        return any(has_pair(entry_species(entry), p, base) for p in pairs)

    for pair in pairs:
        need = pair[2] - sum(1 for e in out if has_pair(entry_species(e), pair, base))
        taken = {entry_species(e) for e in out}
        for species, thunk in candidates:
            if need <= 0:
                break
            if species in taken or not has_pair(species, pair, base):
                continue
            victim = next((i for i in range(len(out) - 1, -1, -1) if not protected(out[i])), None)
            if victim is None:
                break
            got = thunk()
            if got is None:
                continue
            del out[victim]
            got["source"]["promotedForPair"] = f"{pair[0]}+{pair[1]}"
            out.append(got)
            taken.add(species)
            need -= 1
    return out


def _take(g: dict[str, Any], build: Any, refused: Counter[str]) -> dict[str, Any] | None:  # noqa: ANN401
    for sheet in ranked_sheets(g):
        got = build(sheet)
        if isinstance(got, str):
            refused[got] += 1
            continue
        got["source"].update(
            groupCut=g["cut"], groupEntries=g["entries"], groupWins=g["wins"], groupLosses=g["losses"]
        )
        return got
    return None


def select_pools(
    groups: list[dict[str, Any]],
    reps: int,
    build: Any,  # noqa: ANN401
    *,
    min_pairs: Iterable[MinPair] = (),
    eval_size: int = 0,
    eval_min_pairs: Iterable[MinPair] = (),
    base: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    """The pool, the eval pool (empty when ``eval_size`` is 0) and the refusal counts.

    The pool is the first ``reps`` groups whose best valid sheet builds, then
    `promote_pairs`. The eval pool is the pool's first ``eval_size`` teams, raised to
    ``eval_min_pairs`` from the rest of the pool and then the groups below it.
    """
    base = base or {}
    refused: Counter[str] = Counter()
    built: dict[int, dict[str, Any] | None] = {}

    def take(i: int) -> dict[str, Any] | None:
        if i not in built:
            built[i] = _take(groups[i], build, refused)
        return built[i]

    head: list[dict[str, Any]] = []
    i = 0
    while len(head) < reps and i < len(groups):
        got = take(i)
        i += 1
        if got is not None:
            head.append(got)
    below = [(frozenset(groups[j]["species"]), lambda j=j: take(j)) for j in range(i, len(groups))]
    kept = promote_pairs(head, below, min_pairs, base)
    evals: list[dict[str, Any]] = []
    if eval_size > 0:
        rest = [(entry_species(e), lambda e=e: e) for e in kept[eval_size:]]
        evals = promote_pairs(kept[:eval_size], rest + below, eval_min_pairs, base)
    return kept, evals, refused


def select(groups: list[dict[str, Any]], reps: int, build: Any) -> tuple[list[dict[str, Any]], Counter[str]]:  # noqa: ANN401
    """The first ``reps`` groups whose best valid sheet builds; ``build(sheet)`` returns an
    entry or a refusal string. A refused sheet falls back to the group's next sheet."""
    kept, _, refused = select_pools(groups, reps, build)
    return kept, refused


def summarise(sheets: list[Sheet], kept: list[dict[str, Any]], reg: Regulation) -> dict[str, Any]:
    species = Counter(s for sh in sheets for s in set(sh.species))
    items = Counter(m.item for sh in sheets for m in sh.members if m.item)
    abilities = Counter(m.ability for sh in sheets for m in sh.members if m.ability)
    pool_species = Counter(to_id(m["species"]) for e in kept for m in e["team"])
    pool_items = Counter(m["item"] for e in kept for m in e["team"] if m["item"])
    spsrc = Counter(m["spSource"] for e in kept for m in e["team"])

    def name(sid: str) -> str:
        return reg.species[sid].name if sid in reg.species else sid

    return {
        "sheets": len(sheets),
        "topSpecies": [[name(k), v] for k, v in species.most_common(20)],
        "topItems": [[k, v] for k, v in items.most_common(15)],
        "abilities": dict(abilities),
        "speciesCounts": {name(k): v for k, v in species.items()},
        "itemCounts": dict(items),
        "pool": {
            "teams": len(kept),
            "species": {name(k): v for k, v in pool_species.items()},
            "items": dict(pool_items),
            "spSource": dict(spsrc),
        },
    }


def pool_file(
    kept: list[dict[str, Any]],
    reg: Regulation,
    out_id: str,
    name: str,
    stats: dict[str, Any],
    tournaments: list[dict[str, Any]],
    min_pairs: list[str] | None = None,
) -> dict[str, Any]:
    dump = reg.source if getattr(reg, "source", None) else None
    dump_bytes = Path(dump).read_bytes() if dump else b""
    dump_meta = json.loads(dump_bytes)["meta"] if dump_bytes else {}
    return {
        "id": out_id,
        "name": name,
        "regulation": reg.meta.format_id,
        "character": (
            "Limitless の Reg M-D オンライン大会の実エントリー（オープンシート）。"
            "6種族の組で束ね、トップカット数・参加数・勝利数の順に重い組から代表を取った。"
            "配分（SP）はシートに無いので IKA-407 の規則で補った（各個体の spSource）。"
        ),
        "validatedAgainst": {
            "formatId": dump_meta.get("formatId", reg.meta.format_id),
            "showdownCommit": dump_meta.get("showdownCommit", reg.meta.showdown_commit),
            "generatedAt": dump_meta.get("generatedAt"),
            "sha256": hashlib.sha256(dump_bytes).hexdigest() if dump_bytes else None,
        },
        "source": {
            "site": "https://play.limitlesstcg.com",
            "tool": "tools/fetch_limitless_regmd.py",
            "tournaments": [
                {k: t.get(k) for k in ("id", "name", "date", "format", "players")} for t in tournaments
            ],
        },
        "excludedMoves": stats.get("excludeMoves", []),
        "minPairs": min_pairs or [],
        "stats": stats["pool"],
        "teams": kept,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default=SINCE)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between API requests")
    ap.add_argument("--offline", action="store_true", help="use the cache only")
    ap.add_argument("--cache", default=None, help="default data/standings/limitless-regmd")
    ap.add_argument(
        "--evidence-min",
        type=float,
        default=0.25,
        help="share of valid sheets using M-D-only ids for a title-silent event",
    )
    ap.add_argument("--min-players", type=int, default=4)
    ap.add_argument(
        "--spread-pools",
        nargs="+",
        default=["pool120", "regmc-matchupweb"],
        help="reference pools (names under data/pool or paths) for the spread rule",
    )
    ap.add_argument("--reps", type=int, default=120, help="pool size cap")
    ap.add_argument(
        "--eval-size",
        type=int,
        default=60,
        help="when more than --reps archetypes exist, also write the top N as --eval-out",
    )
    ap.add_argument("--out", default=None, help="default data/pool/regmd-limitless.json")
    ap.add_argument("--eval-out", default=None, help="default data/pool/regmd-eval.json")
    ap.add_argument("--stats-out", default=None, help="also write the statistics as JSON")
    ap.add_argument(
        "--exclude-moves",
        nargs="*",
        default=[],
        help="refuse sheets carrying these move ids (moves the engine refuses)",
    )
    ap.add_argument(
        "--min-pair",
        action="append",
        type=parse_min_pair,
        default=[],
        metavar="A+B=N",
        help="keep at least N pool teams holding both species (repeatable; real groups below the cut)",
    )
    ap.add_argument(
        "--eval-min-pair",
        action="append",
        type=parse_min_pair,
        default=[],
        metavar="A+B=N",
        help="--min-pair for the eval pool",
    )
    ap.add_argument(
        "--no-showdown-validate",
        action="store_true",
        help="skip Showdown's TeamValidator (learnsets) on the kept teams",
    )
    args = ap.parse_args()

    reg = load_regulation(REG_MD)
    mc = load_regulation(REG_MC)
    cache = Cache(
        Path(args.cache) if args.cache else repo_root() / "data" / "standings" / "limitless-regmd",
        args.delay,
        args.offline,
    )
    out = Path(args.out) if args.out else repo_root() / "data" / "pool" / "regmd-limitless.json"
    eval_out = Path(args.eval_out) if args.eval_out else out.with_name("regmd-eval.json")

    listed = list_tournaments(cache, args.since)
    print(f"{len(listed)} VGC tournaments listed on or after {args.since}")
    used: list[dict[str, Any]] = []
    sheets: list[Sheet] = []
    tally = Tally()
    for meta in sorted(listed, key=lambda t: (t["date"], t["id"])):
        verdict, reason = classify_title(meta, args.since)
        players = int(meta.get("players") or 0)
        tag = f"{meta['date'][:10]} {str(meta.get('format') or '-'):<6} {players:4d}  {meta['name']}"
        if verdict == "other":
            print(f"  skip  {tag}  [{reason}]")
            continue
        if players < args.min_players:
            print(f"  skip  {tag}  [{players} players]")
            continue
        details = cache.get(f"{meta['id']}.details.json", f"{API}/tournaments/{meta['id']}/details")
        if not details.get("decklists", True):
            print(f"  skip  {tag}  [no open sheets]")
            continue
        rows = cache.get(f"{meta['id']}.standings.json", f"{API}/tournaments/{meta['id']}/standings")
        local = Tally()
        got = parse_standings(meta, details, rows, reg, local)
        evidence = sum(1 for s in got if md_only(s.members, reg, mc))
        share = evidence / len(got) if got else 0.0
        if verdict == "evidence" and share < args.evidence_min:
            print(f"  skip  {tag}  [{reason}; M-D evidence {evidence}/{len(got)}]")
            continue
        used.append(meta)
        sheets.extend(got)
        tally.entries += local.entries
        tally.no_sheet += local.no_sheet
        tally.valid += local.valid
        tally.rejected.update(local.rejected)
        tally.tera_ignored += local.tera_ignored
        for k, v in local.examples.items():
            tally.examples.setdefault(k, []).extend(v)
        print(
            f"  keep  {tag}  [{reason}; {local.valid}/{local.entries} valid, "
            f"M-D evidence {evidence}/{len(got)}, cut {cut_size(details)}]"
        )
    print(f"fetched {cache.fetched} responses")
    print(
        f"tournaments {len(used)}, entries {tally.entries}, no sheet {tally.no_sheet}, "
        f"valid {tally.valid} (Tera field ignored on {tally.tera_ignored}), "
        f"rejected {sum(tally.rejected.values())}: {dict(tally.rejected.most_common())}"
    )
    for k, v in sorted(tally.examples.items()):
        print(f"  {k}: " + "; ".join(sorted(Counter(v), key=lambda x: -Counter(v)[x])[:8]))

    abilities = premega_abilities(sheets)
    spread_paths = []
    for name in args.spread_pools:
        p = Path(name)
        spread_paths.append(p if p.exists() else repo_root() / "data" / "pool" / f"{name}.json")
    spreads = Spreads.from_pool_files(spread_paths, reg)
    groups = group_sheets(sheets)
    print(f"{len(groups)} distinct six-species archetypes")

    from pokeuraou.teams import TeamError, roster_from_data

    oracle = None if args.no_showdown_validate else showdown_validator()

    excluded = {to_id(m) for m in args.exclude_moves}

    def build(sheet: Sheet) -> dict[str, Any] | str:
        refused_moves = sorted({mv for m in sheet.members for mv in m.moves} & excluded)
        if refused_moves:
            return f"excluded move: {', '.join(refused_moves)}"
        entry, _ = to_entry(sheet, reg, spreads, abilities)
        try:
            roster_from_data({**entry, "regulation": reg.meta.format_id}, default_id=entry["id"], reg=reg)
        except (TeamError, KeyError, ValueError) as error:
            return f"roster: {str(error)[:80]}"
        if oracle is not None:
            problems = showdown_problems(oracle, entry, reg.meta.format_id)
            if problems:
                return f"showdown: {problems[0][:100]}"
        return entry

    base = {sid: to_id(sp.base_species) for sid, sp in reg.species.items()}
    known = set(base) | set(base.values())
    for a, b, _ in args.min_pair + args.eval_min_pair:
        for sid in (a, b):
            if sid not in known:
                ap.error(f"--min-pair: unknown species {sid!r}")
    try:
        kept, evals, refused = select_pools(
            groups,
            args.reps,
            build,
            min_pairs=args.min_pair,
            eval_size=args.eval_size if len(groups) > args.reps else 0,
            eval_min_pairs=args.eval_min_pair,
            base=base,
        )
    finally:
        if oracle is not None:
            oracle.close()
    if refused:
        print(f"refused sheets (fell back to the group's next): {dict(refused.most_common())}")

    def pair_text(pairs: list[MinPair]) -> list[str]:
        return [f"{a}+{b}={n}" for a, b, n in pairs]

    pair_share: dict[str, dict[str, Any]] = {}
    for a, b, n in args.min_pair + args.eval_min_pair:
        pair = (a, b, n)
        key = f"{a}+{b}"
        if key in pair_share:
            continue
        pair_share[key] = {
            "sheets": sum(1 for sh in sheets if has_pair(sh.species, pair, base)),
            "groups": sum(1 for g in groups if has_pair(g["species"], pair, base)),
            "pool": sum(1 for e in kept if has_pair(entry_species(e), pair, base)),
            "eval": sum(1 for e in evals if has_pair(entry_species(e), pair, base)),
        }
        got = pair_share[key]
        print(
            f"pair {key}: {got['sheets']}/{len(sheets)} sheets, {got['groups']}/{len(groups)} groups, "
            f"pool {got['pool']}/{len(kept)}, eval {got['eval']}/{len(evals)}"
        )

    stats = summarise(sheets, kept, reg)
    stats.update(
        minPairs=pair_text(args.min_pair),
        evalMinPairs=pair_text(args.eval_min_pair),
        pairShare=pair_share,
        excludeMoves=sorted(excluded),
        tournaments=len(used),
        entries=tally.entries,
        noSheet=tally.no_sheet,
        valid=tally.valid,
        teraIgnored=tally.tera_ignored,
        rejected=dict(tally.rejected),
        rejectedExamples=tally.examples,
        archetypes=len(groups),
        refused=dict(refused),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        out,
        pool_file(
            kept,
            reg,
            out.stem,
            f"Reg M-D Limitless: top {len(kept)} of {len(groups)} six-species groups",
            stats,
            used,
            pair_text(args.min_pair),
        ),
    )
    print(f"-> {out} ({len(kept)} teams)")
    if evals:
        write_json(
            eval_out,
            pool_file(
                evals,
                reg,
                eval_out.stem,
                f"Reg M-D Limitless eval: top {len(evals)} groups",
                stats,
                used,
                pair_text(args.eval_min_pair),
            ),
        )
        print(f"-> {eval_out} ({len(evals)} teams)")
    if args.stats_out:
        write_json(Path(args.stats_out), stats)
    print("top species:", ", ".join(f"{k} {v}" for k, v in stats["topSpecies"]))
    print("top items:", ", ".join(f"{k} {v}" for k, v in stats["topItems"]))
    print("pool spread sources:", stats["pool"]["spSource"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
