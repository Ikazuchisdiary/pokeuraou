"""Optimises one team's Stat Point spreads against a metagame pool (`pokeuraou.sp_optimize`).

The six sets (species, item, ability, nature, moves) stay as they are; only each member's SP
moves. Stage 1 builds a handful of distinct spreads per member from the pool's real Speed
benchmarks, a bulk-efficient split of what is left and the member's own and known spreads;
stage 2 is coordinate ascent over the six slots on a scorer:

- ``--scorer heuristic`` (default): an analytic proxy -- Speed-tier coverage, survivability and
  damage against the pool. No GPU, no model, instant. For smoke tests, ranking, pre-filtering.
- ``--scorer selection``: the selection game's equilibrium value against the pool
  (`selection.solve_selection`, the leaf `tools/team_search.py` uses), on an inference server.
  Needs a CUDA card and a value model (``--value``, ``--vpq-model``, ``--inference``).

    # instant, offline
    uv run python tools/optimize_sp.py --team data/pool/regmd-limitless.json --team-id 12 \\
        --meta-pool data/pool/regmd-limitless.json --out data/pool/team12-sp.json

    # a Showdown paste, solver-scored on 30 sampled opponents, heuristic pre-filter
    uv run python tools/optimize_sp.py --paste team.txt --meta-pool regmd-limitless \\
        --scorer selection --meta-sample 30 --prefilter-top 4 --out data/pool/mine-sp.json

The output is a pool file holding the optimised team (loadable by `pool.load_pool`; each team
passes `teams.roster_from_data`). A re-spread member carries ``spSource = "optimized:<label>"``
-- so `rankedentry.spread_sets_from_teams` never takes it for a real spread -- and the team's
``source.spOptimize`` records the baseline and optimised score, each slot's spread, Lv 50
stats and Speed benchmark share before and after, and every accepted change. ``--dry-run``
prints the report and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from pokeuraou import sp_augment, sp_optimize  # noqa: E402
from pokeuraou.agent_config import add_model_args  # noqa: E402
from pokeuraou.atomicfile import json_bytes, write_bytes_atomic  # noqa: E402
from pokeuraou.regulation import Regulation, load_regulation, repo_root  # noqa: E402
from pokeuraou.teams import TeamError, roster_from_data  # noqa: E402

DEFAULT_LABEL = {"heuristic": "bulkspeed", "selection": "selection"}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes().decode("utf-8"))


def resolve_pool(name: str) -> Path | None:
    """A path, else ``data/pool/<name>.json`` of this checkout; None when neither exists."""
    path = Path(name)
    if path.exists():
        return path
    candidate = repo_root() / "data" / "pool" / f"{name}.json"
    return candidate if candidate.exists() else None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("the team (one of)")
    src.add_argument("--team", help="a pool file (path or data/pool name) holding the team")
    src.add_argument("--team-id", help="with --team: the team's id")
    src.add_argument("--team-index", type=int, help="with --team: the team's position in the file")
    src.add_argument("--paste", type=Path, help="a Showdown export of the six (SP in the EVs line)")
    ap.add_argument("--meta-pool", required=True, help="the metagame: a pool file (path or data/pool name)")
    ap.add_argument("--regulation", default=None, help="default: the meta pool's")
    ap.add_argument("--scorer", choices=("heuristic", "selection"), default="heuristic")
    ap.add_argument("--meta-limit", type=int, default=0,
                    help="use only the pool's first N teams (the file's order; 0: all)")
    ap.add_argument("--meta-sample", type=int, default=40,
                    help="the scorer is evaluated against this many pool teams, drawn with --seed "
                    "(0: all). Stage 1's Speed benchmarks always read the whole pool")
    ap.add_argument("--candidates-per-mon", type=int, default=14, help="spreads tried per member")
    ap.add_argument("--rounds", type=int, default=2, help="most coordinate-ascent rounds")
    ap.add_argument("--prefilter-top", type=int, default=0,
                    help="with --scorer selection: rank each slot's candidates by the heuristic "
                    "first and solve only the best N (0: solve all)")
    ap.add_argument("--spread-pools", nargs="*", default=[],
                    help="pools whose pasted spreads join the candidates (names or paths)")
    ap.add_argument("--min-samples", type=int, default=3, help="observations a real bucket needs")
    ap.add_argument("--label", default=None, help="spSource suffix: optimized:<label> (default: by scorer)")
    ap.add_argument("--out", type=Path, default=None, help="the optimised team's pool file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    sel = ap.add_argument_group("--scorer selection")
    add_model_args(sel, value_help="the leaf (one model or an ensemble). Default: the regulation's shipped",
                   vpq_help="VPQ file(s), served alongside (the selection value reads the value arm)")
    sel.add_argument("--inference", default=None, metavar="HOST:PORT",
                     help="the machine's inference server (its value arm must be --value's files). "
                     "Default: POKEURAOU_INFERENCE, else the Rust server is started (needs CUDA)")
    return ap


# -- the team ------------------------------------------------------------------------------


def team_from_pool(path: Path, team_id: str | None, index: int | None) -> dict[str, Any]:
    data = read_json(path)
    teams = data["teams"]
    if (team_id is None) == (index is None):
        raise SystemExit("--team needs exactly one of --team-id and --team-index")
    if team_id is not None:
        found = [t for t in teams if str(t.get("id")) == team_id]
        if not found:
            raise SystemExit(f"no team with id {team_id!r} in {path.name} "
                             f"({len(teams)} teams, first ids {[t.get('id') for t in teams[:5]]})")
        entry = found[0]
    else:
        if not 0 <= index < len(teams):
            raise SystemExit(f"--team-index {index} is outside 0..{len(teams) - 1}")
        entry = teams[index]
    out = json.loads(json.dumps(entry))
    out.setdefault("regulation", data.get("regulation"))
    return out


def team_from_paste(path: Path, reg: Regulation) -> dict[str, Any]:
    import fetch_pastes

    mons = fetch_pastes.parse_paste(path.read_bytes().decode("utf-8"))
    members, problems = [], []
    for i, mon in enumerate(mons):
        member, bad = fetch_pastes.normalise(reg, mon)
        members.append(member)
        problems += [f"[{i}] {mon.species}: {field} {why}" for field, why in bad]
    if problems:
        raise SystemExit("the paste does not read as a team of this regulation:\n  " + "\n  ".join(problems))
    return {"id": path.stem, "name": path.stem, "regulation": reg.meta.format_id, "team": members,
            "source": {"site": "paste", "file": path.name}}


# -- the scorer ----------------------------------------------------------------------------


def build_selection_scorer(args: argparse.Namespace, reg: Regulation,
                           sheets: list[sp_optimize.OpponentSheet],
                           say: Callable[[str], None]) -> sp_optimize.SelectionValueScorer:
    """The selection-game scorer on an inference server (as `team_search.py value` builds it)."""
    from pokeuraou import humanplay
    from pokeuraou.agent_config import resolve_agent_paths
    from pokeuraou.damage import register_mega_stones

    register_mega_stones(reg)
    values, _q, _vpq = resolve_agent_paths(reg, value=args.value, q_model=args.q_model,
                                           vpq_model=args.vpq_model)
    if args.q_model is not None:
        say("note: --q-model is not read: the selection value is the value arm's")
    address = humanplay.inference_address_or_start(args.inference, reg, values, None, say,
                                                   vpq_path=args.vpq_model)
    evaluate, _encoder = humanplay.served_leaf(reg, address, values, vpq_path=args.vpq_model)
    say(f"leaf on the inference server {address}")
    return sp_optimize.SelectionValueScorer(reg, sheets, evaluate)


# -- main ----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    ap = build_parser()
    args = ap.parse_args(argv)
    say: Callable[[str], None] = lambda text: print(text, file=sys.stderr)  # noqa: E731
    if args.candidates_per_mon < 1:
        ap.error("--candidates-per-mon must be at least 1")
    if args.rounds < 1:
        ap.error("--rounds must be at least 1")
    if (args.team is None) == (args.paste is None):
        ap.error("give exactly one of --team and --paste")
    if args.out is None and not args.dry_run:
        ap.error("give --out (or --dry-run)")

    meta_path = resolve_pool(args.meta_pool)
    if meta_path is None:
        say(f"no pool at {args.meta_pool} or in data/pool")
        return 1
    meta_data = read_json(meta_path)
    format_id = args.regulation or str(meta_data["regulation"])
    reg = load_regulation(format_id)

    if args.team is not None:
        team_path = resolve_pool(args.team)
        if team_path is None:
            say(f"no pool at {args.team} or in data/pool")
            return 1
        entry = team_from_pool(team_path, args.team_id, args.team_index)
        if entry.get("regulation") not in (None, format_id):
            say(f"the team is {entry['regulation']} but the regulation is {format_id}")
            return 1
    else:
        entry = team_from_paste(args.paste, reg)
    entry["regulation"] = format_id
    try:
        roster_from_data(entry, default_id=str(entry.get("id", "team")), reg=reg)
    except (TeamError, KeyError, ValueError) as exc:
        say(f"the team does not load: {exc}")
        return 1
    members = entry["team"]

    meta_teams = list(meta_data["teams"])
    if args.meta_limit > 0:
        meta_teams = meta_teams[: args.meta_limit]
    try:
        profile = sp_optimize.meta_profile(reg, meta_teams)
    except ValueError as exc:
        say(f"the metagame pool is unusable: {exc}")
        return 1
    sample = sp_optimize.subsample_indices(len(meta_teams), args.meta_sample, args.seed)
    scored_teams = [meta_teams[i] for i in sample]
    say(f"metagame {meta_path.stem}: {len(meta_teams)} teams ({len(scored_teams)} scored), "
        f"{profile.members} members; physical share {profile.phys_share:.2f}, "
        f"Intimidate {profile.intimidate_rate:.2f}, Tailwind {profile.tailwind_rate:.2f}, "
        f"Trick Room {profile.trick_room_rate:.2f}")

    library = None
    used, missing = [], []
    if args.spread_pools:
        library = sp_augment.RealSpLibrary(reg, min_samples=args.min_samples)
        for name in args.spread_pools:
            path = resolve_pool(name)
            if path is None:
                missing.append(name)
                continue
            library.add_pool(read_json(path))
            used.append(path.stem)
        if missing:
            say(f"WARNING: spread pools not found and skipped: {', '.join(missing)}")

    candidates = [sp_optimize.metagame_sp_candidates(reg, m, profile, limit=args.candidates_per_mon,
                                                     library=library) for m in members]
    say("candidates per member: " + ", ".join(
        f"{m['species']} {len(c)}" for m, c in zip(members, candidates, strict=True)))

    heuristic = sp_optimize.BulkSpeedHeuristicScorer(reg, sp_optimize.meta_profile(reg, scored_teams))
    prefilter = None
    if args.scorer == "heuristic":
        scorer: sp_optimize.Scorer = heuristic
    else:
        sheets, skipped = sp_optimize.opponent_sheets(reg, scored_teams)
        if skipped:
            say(f"WARNING: {len(skipped)} metagame team(s) fail the roster checks and are not "
                f"solved against: {', '.join(skipped[:5])}")
        scorer = build_selection_scorer(args, reg, sheets, say)
        if args.prefilter_top > 0:
            prefilter = heuristic

    label = args.label or DEFAULT_LABEL[args.scorer]
    result = sp_optimize.optimize_team_sp(
        members, candidates, scorer, rounds=args.rounds, label=label,
        prefilter=prefilter, prefilter_top=args.prefilter_top)
    settings = {"candidatesPerMon": args.candidates_per_mon, "rounds": args.rounds,
                "metaSample": args.meta_sample, "seed": args.seed,
                "prefilterTop": args.prefilter_top, "spreadPools": used}
    meta = {"pool": meta_path.stem, "teams": len(meta_teams), "scored": len(scored_teams),
            "limit": args.meta_limit}
    record = sp_optimize.spoptimize_record(result, reg, profile, members, label=label,
                                           scorer=scorer, meta=meta, settings=settings)
    print(sp_optimize.format_report(record))

    out_team = dict(entry)
    out_team["id"] = f"{entry.get('id', 'team')}__spopt"
    out_team["name"] = f"{entry.get('name', entry.get('id', 'team'))} (SP optimized)"
    out_team["team"] = result.members
    out_team["source"] = {**(entry.get("source") or {}), "spOptimize": record}
    try:
        roster_from_data(out_team, default_id=out_team["id"], reg=reg)
    except (TeamError, KeyError, ValueError) as exc:
        say(f"refusing to write: the optimised team does not load: {exc}")
        return 1
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out_path: Path = args.out
    pool = {
        "id": out_path.stem, "name": out_team["name"], "regulation": format_id,
        "character": "配分（SP）を metagame 向けに最適化した 1 チームのプール。"
        "変更した個体は spSource が optimized:<label> で、source.spOptimize に前後の比較を残す。",
        "teams": [out_team],
    }
    write_bytes_atomic(out_path, json_bytes(pool))
    print(f"-> {out_path} (1 team, {len(result.changed_slots)} member(s) re-spread)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
