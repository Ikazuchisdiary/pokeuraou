"""A wide training pool from every cached real sheet, with a leak-free holdout (Phase D-2).

`fetch_limitless_regmd.py` keeps one representative per six-species group (120 teams) and
the top 60 as the eval pool. Training on that narrow pool lets a value net memorise it;
this tool builds the wide pool from all the cached sheets instead (`pokeuraou.widepool`):

1. **Every valid sheet.** The events are the ones the regulation's shipped expanded pool
   was built from (its ``source.tournaments``: the fetch tool's own M-D verdicts), read
   from the Limitless cache by `standings.load_limitless_standings`. Spreads and a mega's
   pre-mega ability are filled by the fetch tool's rules, so a sheet gets the same team
   (and the same ``l...`` id) as in `regmd-limitless.json`. A sheet with an
   ``--exclude-moves`` move (default: the expanded pool's ``excludedMoves``) or that fails
   `teams.roster_from_data` is refused; ``--showdown-validate`` adds Showdown's validator.
2. **Dedup.** Sheets within ``--near-dup`` fields of each other (same six) form one cluster
   (single linkage); the best-placed sheet represents it and the cluster's size and cut
   count ride along (``widePool``).
3. **Disjoint from eval.** A cluster any of whose sheets is within ``--near-dup`` of an
   ``--exclude-pool`` team (``--disjoint-on species``: shares its six) is dropped whole.
4. **Holdout.** ``--holdout-fraction`` of the remaining units (clusters, or six-species
   cores under ``--disjoint-on species``), chosen by a hash seeded with ``--seed``, go to
   ``--holdout-out``; the rest is the training pool ``--out``.
5. **Perturbation** (``--perturb``, off by default). Each training team, with probability
   ``--perturb-rate``, adds one variant (`widepool.perturb_team`) sampled from a
   `FieldPrior` of the training sheets only. A variant must pass the roster checks, stay
   more than ``--near-dup`` from every holdout and excluded team, and be new.

The tool checks its own output before writing: 0 shared fingerprints and 0 near pairs
between train and holdout / excluded, or it stops.

    uv run python tools/wide_pool.py --exclude-pool regmd-eval --holdout-fraction 0.1 \\
        --holdout-out data/pool/regmd-wide-holdout.json --out data/pool/regmd-wide.json \\
        [--perturb --perturb-rate 0.25] [--seed 0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import widepool  # noqa: E402
from pokeuraou.regulation import STAT_IDS, Regulation, load_regulation, repo_root, to_id  # noqa: E402
from pokeuraou.standings import Standings, TournamentTeam, load_limitless_standings  # noqa: E402
from pokeuraou.teams import TeamError, roster_from_data  # noqa: E402

REG_MD = "gen9championsvgc2026regmd"


def write_json(path: Path, data: Any) -> None:  # noqa: ANN401
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def pool_path(name: str) -> Path:
    path = Path(name)
    return path if path.exists() else repo_root() / "data" / "pool" / f"{name}.json"


def read_pool(name: str) -> dict[str, Any]:
    path = pool_path(name)
    if not path.exists():
        raise SystemExit(f"no pool at {name} or {path}")
    return json.loads(path.read_bytes().decode("utf-8"))


class Spreads:
    """The IKA-407 spread rule over reference pools (as `fetch_limitless_regmd.Spreads`)."""

    def __init__(self, sets: list[tuple[str, str, dict[str, int]]], reg: Regulation) -> None:
        self.reg = reg
        self.have: dict[str, list[tuple[str, tuple[int, ...]]]] = {}
        for species, nature, sp in sets:
            self.have.setdefault(species, []).append((nature, tuple(int(sp.get(s, 0)) for s in STAT_IDS)))

    @classmethod
    def from_pools(cls, pools: list[dict[str, Any]], reg: Regulation) -> Spreads:
        sets = [
            (to_id(m["species"]), str(m["nature"]), dict(m.get("sp") or {}))
            for data in pools
            for team in data["teams"]
            for m in team["team"]
        ]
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


def premega_abilities(teams: list[TournamentTeam]) -> dict[str, Counter[str]]:
    out: dict[str, Counter[str]] = {}
    for team in teams:
        for m in team.members:
            if m.ability and not m.ability_is_post_mega:
                out.setdefault(m.species, Counter())[m.ability] += 1
    return out


def to_entry(
    team: TournamentTeam,
    meta: dict[str, Any],
    reg: Regulation,
    spreads: Spreads,
    abilities: dict[str, Counter[str]],
) -> dict[str, Any]:
    """A pool team as `fetch_limitless_regmd.to_entry` builds it (same members, same id)."""
    members: list[dict[str, Any]] = []
    notes: list[str] = []
    for m in team.members:
        ability = m.ability
        if ability is None:
            seen = abilities.get(m.species)
            ability = seen.most_common(1)[0][0] if seen else to_id(reg.species[m.species].abilities[0])
            notes.append(f"{m.species}: ability {ability} (sheet showed the mega's)")
        sp, source = spreads.pick(m.species, m.nature)
        members.append(
            {
                "species": reg.species[m.species].name,
                "ability": ability,
                "item": m.item,
                "nature": m.nature,
                "moves": list(m.moves),
                "sp": sp,
                "spSource": source,
            }
        )
    tournament, _, player = team.player.partition(":")
    names = " ".join(reg.species[s].name for s in team.species)
    date = str(meta.get("date") or "")[:10]
    return {
        "id": widepool.entry_id(members, "l"),
        "name": f"{date} {team.place or '-'} {names}",
        "team": members,
        "source": {
            "site": "limitless",
            "tournament": tournament,
            "tournamentName": str(meta.get("name") or ""),
            "date": date,
            "player": player,
            "placing": team.place or None,
            "record": [team.wins, team.losses, 0],
            "cut": team.made_cut,
        },
        "notes": notes,
    }


def rank_key(team: TournamentTeam) -> tuple[Any, ...]:
    games = team.wins + team.losses
    return (
        not team.made_cut,
        -(team.wins / games if games else 0.0),
        -team.wins,
        team.place or 1 << 30,
        team.player,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regulation", default=REG_MD)
    ap.add_argument("--cache", default=None, help="default data/standings/limitless-regmd")
    ap.add_argument(
        "--tournaments-from",
        nargs="*",
        default=None,
        help="pools whose source.tournaments name the events (default: the regulation's "
        "shipped expandedPool); pass none to read every cached event titled M-D",
    )
    ap.add_argument("--spread-pools", nargs="+", default=["pool120", "regmc-matchupweb"])
    ap.add_argument(
        "--exclude-moves",
        nargs="*",
        default=None,
        help="refuse sheets with these moves (default: the event pools' excludedMoves)",
    )
    ap.add_argument("--exclude-pool", nargs="*", default=[], help="pools no training team may touch")
    ap.add_argument("--disjoint-on", choices=widepool.DISJOINT_ON, default="sets")
    ap.add_argument(
        "--near-dup",
        type=int,
        default=1,
        help="sheets this many fields apart or fewer are one team (0: exact only)",
    )
    ap.add_argument("--holdout-fraction", type=float, default=0.0)
    ap.add_argument("--holdout-out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturb", action="store_true", help="add structured variants (off by default)")
    ap.add_argument("--perturb-rate", type=float, default=0.25)
    ap.add_argument(
        "--perturb-kinds", nargs="+", choices=widepool.PERTURB_KINDS, default=list(widepool.PERTURB_KINDS)
    )
    ap.add_argument(
        "--showdown-validate",
        action="store_true",
        help="also run Showdown's TeamValidator on every kept team and variant",
    )
    ap.add_argument("--oracle-script", default=None, help="the sim-bridge oracle.js to validate with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-out", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:  # noqa: C901, PLR0912, PLR0915
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.near_dup < 0:
        ap.error("--near-dup must be >= 0")
    if args.holdout_fraction > 0 and not args.holdout_out:
        ap.error("--holdout-fraction needs --holdout-out")
    if not 0.0 <= args.perturb_rate <= 1.0:
        ap.error("--perturb-rate outside [0, 1]")
    reg = load_regulation(args.regulation)
    fmt = reg.meta.format_id
    cache = Path(args.cache) if args.cache else repo_root() / "data" / "standings" / "limitless-regmd"

    from pokeuraou.shipped import for_regulation

    sources = args.tournaments_from
    if sources is None:
        sources = [str(for_regulation(fmt)["expandedPool"])]
    source_pools = [read_pool(name) for name in sources if name.lower() != "none"]
    ids: list[str] | None = None
    if source_pools:
        ids = list(
            dict.fromkeys(
                str(t["id"]) for p in source_pools for t in (p.get("source") or {}).get("tournaments") or ()
            )
        )
    excluded_moves = (
        {to_id(m) for m in args.exclude_moves}
        if args.exclude_moves is not None
        else {to_id(m) for p in source_pools for m in p.get("excludedMoves") or ()}
    )
    standings = load_limitless_standings(cache, reg, tournament_ids=ids)
    metas = {}
    for tid in {t.player.partition(":")[0] for t in standings.teams}:
        path = cache / f"{tid}.details.json"
        metas[tid] = json.loads(path.read_bytes().decode("utf-8")) if path.exists() else {}
    print(
        f"{len(ids) if ids is not None else 'all M-D-titled'} events; {standings.player_count} entries, "
        f"{len(standings.teams)} valid sheets, {len(standings.rejected)} rejected"
    )

    spreads = Spreads.from_pools([read_pool(n) for n in args.spread_pools], reg)
    abilities = premega_abilities(standings.teams)

    oracle = None
    if args.showdown_validate:
        from pokeuraou.oracle import ORACLE_JS, Oracle

        oracle = Oracle(script=Path(args.oracle_script) if args.oracle_script else ORACLE_JS)

    def problem(entry: dict[str, Any]) -> str | None:
        moves = sorted({to_id(mv) for m in entry["team"] for mv in m["moves"]} & excluded_moves)
        if moves:
            return f"excluded-move: {', '.join(moves)}"
        try:
            roster_from_data({**entry, "regulation": fmt}, default_id=entry["id"], reg=reg)
        except (TeamError, KeyError, ValueError) as error:
            return f"roster: {str(error)[:100]}"
        if oracle is not None:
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
            found = oracle.validate_team(fmt, team)
            if found:
                return f"showdown: {found[0][:100]}"
        return None

    try:
        ordered = sorted(standings.teams, key=rank_key)
        entries: list[dict[str, Any]] = []
        kept_teams: list[TournamentTeam] = []
        refused: Counter[str] = Counter()
        for team in ordered:
            entry = to_entry(team, metas.get(team.player.partition(":")[0], {}), reg, spreads, abilities)
            why = problem(entry)
            if why:
                refused[why.split(":")[0]] += 1
                continue
            entries.append(entry)
            kept_teams.append(team)
        print(f"refused {sum(refused.values())}: {dict(refused)}; {len(entries)} sheets kept")

        teams = [e["team"] for e in entries]
        clusters = widepool.cluster(teams, args.near_dup)
        exact = len({widepool.sheet_fingerprint(t) for t in teams})
        print(
            f"dedup: {len(entries)} sheets -> {exact} distinct sheets -> {len(clusters)} clusters "
            f"(near-dup {args.near_dup}); {len({widepool.six_key(t) for t in teams})} six-species cores"
        )

        excluded_teams = []
        excluded_meta = []
        for name in args.exclude_pool:
            data = read_pool(name)
            excluded_teams += [t["team"] for t in data["teams"]]
            raw = pool_path(name).read_bytes()
            excluded_meta.append(
                {
                    "id": data.get("id", Path(name).stem),
                    "teams": len(data["teams"]),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        against = widepool.TeamIndex(excluded_teams, on=args.disjoint_on, near=args.near_dup)
        survivors = [c for c in clusters if not any(against.hits(teams[i]) for i in c)]
        dropped = len(clusters) - len(survivors)
        lost = sum(len(c) for c in clusters) - sum(len(c) for c in survivors)
        print(
            f"exclude: {len(excluded_teams)} teams in {len(args.exclude_pool)} pool(s) "
            f"remove {dropped} clusters ({lost} sheets)"
        )

        keys = [widepool.split_key([teams[i] for i in c], args.disjoint_on) for c in survivors]
        held = widepool.holdout_keys(keys, args.holdout_fraction, args.seed)
        train_c = [c for c, k in zip(survivors, keys, strict=True) if k not in held]
        hold_c = [c for c, k in zip(survivors, keys, strict=True) if k in held]

        def represent(c: list[int], split: str) -> dict[str, Any]:
            entry = json.loads(json.dumps(entries[c[0]]))
            entry["widePool"] = {
                "split": split,
                "clusterSheets": len(c),
                "clusterCut": sum(1 for i in c if kept_teams[i].made_cut),
                "sheetFingerprint": widepool.sheet_fingerprint(entry["team"]),
            }
            return entry

        def order(cs: list[list[int]]) -> list[list[int]]:
            return sorted(cs, key=lambda c: (-sum(kept_teams[i].made_cut for i in c), -len(c), c[0]))

        train = [represent(c, "train") for c in order(train_c)]
        holdout = [represent(c, "holdout") for c in order(hold_c)]
        hold_sheets = [teams[i] for c in hold_c for i in c]
        train_sheets = [teams[i] for c in train_c for i in c]
        print(
            f"split: train {len(train)} teams ({len(train_sheets)} sheets), holdout {len(holdout)} "
            f"teams ({len(hold_sheets)} sheets), seed {args.seed}, fraction {args.holdout_fraction}"
        )

        perturb_stats = widepool.PerturbStats()
        variants: list[dict[str, Any]] = []
        if args.perturb:
            from pokeuraou.rankedentry import FieldPrior

            train_field = Standings(
                event="wide-pool train",
                event_format=fmt,
                player_count=len(train_sheets),
                teams=[kept_teams[i] for c in train_c for i in c],
            )
            prior = FieldPrior(
                reg,
                train_field,
                None,
                spread_sets=[(s, n, v) for s, rows in spreads.have.items() for n, v in rows],
            )
            pool_items = {to_id(m["item"]) for e in train for m in e["team"] if m.get("item")}
            guard = widepool.TeamIndex(hold_sheets + excluded_teams, on="sets", near=args.near_dup)
            seen = {widepool.team_fingerprint(e["team"]) for e in train + holdout}

            def check(variant: dict[str, Any]) -> str | None:
                why = problem(variant)
                if why:
                    return why
                if guard.hits(variant["team"]):
                    return "leak: within near-dup of a holdout or excluded team"
                if widepool.team_fingerprint(variant["team"]) in seen:
                    return "duplicate: already in the pool"
                return None

            for entry in sorted(train, key=lambda e: e["id"]):
                perturb_stats.teams += 1
                if widepool.team_rng(args.seed, entry["id"], "rate").random() >= args.perturb_rate:
                    continue
                perturb_stats.tried += 1
                got = widepool.perturb_team(
                    entry,
                    reg,
                    prior,
                    seed=args.seed,
                    kinds=args.perturb_kinds,
                    pool_items=pool_items,
                    excluded_moves=excluded_moves,
                    validate=check,
                    stats=perturb_stats,
                )
                if got is not None:
                    got["widePool"] = {
                        **entry["widePool"],
                        "split": "train-perturbed",
                        "sheetFingerprint": widepool.sheet_fingerprint(got["team"]),
                    }
                    seen.add(widepool.team_fingerprint(got["team"]))
                    variants.append(got)
                    perturb_stats.produced += 1
            print(f"perturb: {perturb_stats.as_dict()}")
    finally:
        if oracle is not None:
            oracle.close()

    out_train = train + variants
    leaks = {
        "holdout": widepool.check_disjoint(
            [e["team"] for e in out_train], hold_sheets, on=args.disjoint_on, near=args.near_dup
        ),
        "excluded": widepool.check_disjoint(
            [e["team"] for e in out_train], excluded_teams, on=args.disjoint_on, near=args.near_dup
        ),
        "holdoutVsExcluded": widepool.check_disjoint(
            [e["team"] for e in holdout], excluded_teams, on=args.disjoint_on, near=args.near_dup
        ),
    }
    print(f"leak check: {leaks}")
    if any(v["leaks"] for v in leaks.values()):
        print("refusing to write: the split leaks", file=sys.stderr)
        return 1
    ids_out = [e["id"] for e in out_train]
    if len(set(ids_out)) != len(ids_out):
        print("refusing to write: team ids repeat", file=sys.stderr)
        return 1

    dump = getattr(reg, "source", None)
    dump_bytes = Path(dump).read_bytes() if dump else b""
    dump_meta = json.loads(dump_bytes)["meta"] if dump_bytes else {}
    split = {
        "seed": args.seed,
        "holdoutFraction": args.holdout_fraction,
        "disjointOn": args.disjoint_on,
        "nearDup": args.near_dup,
        "excludedPools": excluded_meta,
        "perturb": (
            {"rate": args.perturb_rate, "kinds": args.perturb_kinds, **perturb_stats.as_dict()}
            if args.perturb
            else None
        ),
    }
    stats = {
        "entries": standings.player_count,
        "validSheets": len(standings.teams),
        "refused": dict(refused),
        "keptSheets": len(entries),
        "distinctSheets": exact,
        "clusters": len(clusters),
        "excludedClusters": dropped,
        "train": len(train),
        "trainPerturbed": len(variants),
        "holdout": len(holdout),
        "trainSheets": len(train_sheets),
        "holdoutSheets": len(hold_sheets),
        "leaks": leaks,
    }

    def pool_file(teams_out: list[dict[str, Any]], path: Path, role: str) -> dict[str, Any]:
        return {
            "id": path.stem,
            "name": f"{fmt} wide pool ({role}): {len(teams_out)} teams",
            "regulation": fmt,
            "character": (
                "大会の実シートすべてから重複（--near-dup 以内）をまとめたチーム。"
                "評価プールと holdout とはシート単位で重ならない（widePool.split）。"
                + (
                    "学習側には実チームを 1 体 1 箇所だけ変えた派生を含む（source.perturbed）。"
                    if role == "train" and args.perturb
                    else ""
                )
            ),
            "validatedAgainst": {
                "formatId": dump_meta.get("formatId", fmt),
                "showdownCommit": dump_meta.get("showdownCommit", reg.meta.showdown_commit),
                "generatedAt": dump_meta.get("generatedAt"),
                "sha256": hashlib.sha256(dump_bytes).hexdigest() if dump_bytes else None,
            },
            "source": {
                "site": "https://play.limitlesstcg.com",
                "tool": "tools/wide_pool.py",
                "tournaments": [
                    t for p in source_pools for t in (p.get("source") or {}).get("tournaments") or ()
                ],
            },
            "excludedMoves": sorted(excluded_moves),
            "split": {**split, "role": role},
            "stats": stats,
            "teams": teams_out,
        }

    out = Path(args.out)
    write_json(out, pool_file(out_train, out, "train"))
    print(f"-> {out} ({len(out_train)} teams: {len(train)} real + {len(variants)} perturbed)")
    if args.holdout_out and holdout:
        hold_path = Path(args.holdout_out)
        write_json(hold_path, pool_file(holdout, hold_path, "holdout"))
        print(f"-> {hold_path} ({len(holdout)} teams)")
    if args.stats_out:
        write_json(Path(args.stats_out), {**stats, "split": split})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
