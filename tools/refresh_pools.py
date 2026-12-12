"""One command from Limitless standings to a wide, SP-augmented training pool and its pair list.

Chains the four tools that build a Gen-6 self-play pool, each into a path of its own:

    1. `fetch_limitless_regmd.py`  new events into the standings cache (network; skipped by
                                   ``--offline``). Its pools go to ``--work-dir``, never to
                                   ``data/pool/regmd-eval.json`` or ``regmd-limitless.json``.
    2. `wide_pool.py`              every cached real sheet, deduplicated, disjoint from the eval
                                   pools (``--exclude-pool``), a holdout split off
                                   -> ``--train-out`` and ``--holdout-out``
    3. `augment_pool_sp.py`        the 3-tier hybrid SP (real spread, role-aware custom, a nudge)
                                   as ``--variants`` copies of every team -> ``--augmented-out``
    4. `sample_pairs.py`           ``--pairs`` balanced pairs of the augmented pool
                                   -> ``--pair-list-out`` (for `presolve_selection.py --pair-list`
                                   and `selfplay.py --pair-list`)

and then checks the result on its own, whatever the tools said: the augmented pool shares no
sheet with the holdout or an excluded pool (`widepool.check_disjoint`), every augmented team is a
variant of a train team, ids are unique, and the manifest names this very pool file (size and
sha256) with every team in some pair. Any failure exits 2 and names it.

    # rebuild from the cached standings, nothing fetched (the usual run)
    uv run python tools/refresh_pools.py --offline --name regmd-wide-g6

    # the same, and then Gen-6's 8,000-pair presolve
    uv run python tools/presolve_selection.py --pool regmd-wide-g6-sp \\
        --pair-list data/pairs/regmd-wide-g6-sp-pairs8000-s1.json \\
        --out data/selfplay-gen6/selection-solved --selection-content-store data/selection-content

    # print the commands and exit
    uv run python tools/refresh_pools.py --offline --dry-run

**Nothing is overwritten by accident.** The outputs must not exist (``--force`` replaces them),
and are never one of the shipped pools (`configs/shipped.json`), an ``--exclude-pool`` or
``--spread-pools`` file, or inside the standings cache. A fetch writes into ``--cache``; into the
default cache (``data/standings/limitless-regmd``) only with ``--update-live-cache``, otherwise
point ``--cache`` at a staging directory (seeded by a copy of it) or use ``--offline``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import widepool  # noqa: E402
from pokeuraou.atomicfile import json_bytes, write_bytes_atomic  # noqa: E402
from pokeuraou.pair_sample import coverage, load_manifest  # noqa: E402

DEFAULT_REGULATION = "gen9championsvgc2026regmd"
DEFAULT_SPREAD_POOLS = ("regmd-vgcpastes", "regmc-vgcpastes", "pool120", "regmc-matchupweb")
DEFAULT_CACHE = "data/standings/limitless-regmd"
#: Exit code of a run whose outputs failed the leak / integrity checks.
EXIT_CHECK_FAILED = 2
#: Where `augment_pool_sp.py --variants N` puts the variant index in a team id (``<id>__sp<k>``).
VARIANT_SEPARATOR = "__sp"


@dataclass(frozen=True)
class Step:
    name: str
    cmd: list[str]
    outputs: tuple[Path, ...] = ()
    note: str = ""


@dataclass
class Paths:
    cache: Path
    work: Path
    train: Path
    holdout: Path
    augmented: Path
    pairs: Path
    fetched_pool: Path = field(init=False)
    fetched_eval: Path = field(init=False)
    fetch_stats: Path = field(init=False)
    wide_stats: Path = field(init=False)

    def __post_init__(self) -> None:
        self.fetched_pool = self.work / "limitless-fetched.json"
        self.fetched_eval = self.work / "eval-fetched.json"
        self.fetch_stats = self.work / "fetch-stats.json"
        self.wide_stats = self.work / "wide-stats.json"


# ---------------------------------------------------------------------------------------
# Paths and pool names


def pool_file(name: str | Path) -> Path | None:
    """A path, else ``data/pool/<name>.json`` of this checkout; None when neither exists."""
    path = Path(name)
    if path.exists():
        return path
    candidate = ROOT / "data" / "pool" / f"{name}.json"
    return candidate if candidate.exists() else None


def under_root(path: Path) -> Path:
    """``path`` made absolute against the repository root when it is relative."""
    return path if path.is_absolute() else ROOT / path


def show(value: str | Path) -> str:
    """A path as the commands print it: POSIX, relative to the repository root when inside it."""
    path = Path(value)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return str(value)


def display(cmd: Sequence[str]) -> str:
    """A command as one pasteable line (``uv run python`` for the interpreter)."""
    def token(text: str) -> str:
        looks_like_path = "/" in text or "\\" in text or text.endswith((".json", ".py"))
        return show(text) if looks_like_path else text

    return shlex.join(["uv", "run", "python", *(token(c) for c in cmd[1:])])


def same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a.absolute() == b.absolute()


def inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except (ValueError, OSError):
        return False
    return True


def protected_files(args: argparse.Namespace) -> list[Path]:
    """Pool files a run must not write: the shipped pools of the regulation and every pool the
    run reads as an exclusion or a spread reference."""
    names: list[str] = [*args.exclude_pool, *args.spread_pools]
    try:
        from pokeuraou.shipped import for_regulation

        shipped = for_regulation(args.regulation)
        names += [str(shipped["pool"]), str(shipped["expandedPool"])]
    except (KeyError, ValueError, OSError):
        pass
    # A name that is not on disk yet is still protected: it may be the file a later step reads.
    return [pool_file(n) or ROOT / "data" / "pool" / f"{n}.json" for n in names]


def output_problems(args: argparse.Namespace, paths: Paths) -> list[str]:
    """Why these outputs may not be written: a collision with itself, a protected file, the
    cache, or an existing file (without ``--force``)."""
    outputs = {
        "--train-out": paths.train, "--holdout-out": paths.holdout,
        "--augmented-out": paths.augmented, "--pair-list-out": paths.pairs,
    }
    problems: list[str] = []
    seen: dict[str, str] = {}
    for flag, path in outputs.items():
        key = str(path.resolve())
        if key in seen:
            problems.append(f"{flag} and {seen[key]} are the same file {show(path)}")
        seen[key] = flag
        if inside(path, paths.cache):
            problems.append(f"{flag} {show(path)} is inside the standings cache")
        for protected in protected_files(args):
            if same_file(path, protected):
                problems.append(f"{flag} {show(path)} is a pool this run reads or ships")
        if path.exists() and not args.force:
            problems.append(f"{flag} {show(path)} exists (--force replaces it)")
    return problems


# ---------------------------------------------------------------------------------------
# The pipeline


def wanted_spread_pools(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    """``(present, missing)`` of ``--spread-pools``: a spread reference that is not on disk is
    skipped by `augment_pool_sp.py` and would stop `wide_pool.py`, so only present ones go."""
    present = [n for n in args.spread_pools if pool_file(n) is not None]
    return present, [n for n in args.spread_pools if pool_file(n) is None]


def excluded_moves(args: argparse.Namespace) -> list[str]:
    """``--exclude-moves``, else the shipped expanded pool's ``excludedMoves`` (none if the pool
    is not on disk): what the fetch must refuse to build the same event pool."""
    if args.exclude_moves is not None:
        return list(args.exclude_moves)
    try:
        from pokeuraou.shipped import for_regulation

        found = pool_file(for_regulation(args.regulation)["expandedPool"])
        if found is not None:
            return [str(m) for m in json.loads(found.read_bytes().decode("utf-8")).get("excludedMoves") or ()]
    except (KeyError, ValueError, OSError):
        pass
    return []


def build_pipeline(args: argparse.Namespace, paths: Paths) -> list[Step]:
    """The four commands, as `subprocess` argument lists, with explicit staging paths."""
    py = sys.executable
    spread, _missing = wanted_spread_pools(args)
    spread = spread or list(args.spread_pools)  # nothing on disk: say what was asked, run refuses
    steps: list[Step] = []
    tools = ROOT / "tools"

    moves = excluded_moves(args)
    if args.skip_fetch:
        steps.append(Step("fetch", [], note="skipped (--offline / --skip-fetch): the cache is used as it is"))
    else:
        steps.append(Step(
            "fetch",
            [py, str(tools / "fetch_limitless_regmd.py"),
             "--cache", str(paths.cache), "--delay", str(args.delay),
             "--spread-pools", *spread,
             "--out", str(paths.fetched_pool), "--eval-out", str(paths.fetched_eval),
             "--stats-out", str(paths.fetch_stats),
             *(["--exclude-moves", *moves] if moves else [])],
            outputs=(paths.fetched_pool, paths.fetched_eval, paths.fetch_stats),
            note="network; writes into --cache, its pools into --work-dir",
        ))

    tournaments = args.tournaments_from
    if tournaments is None and not args.skip_fetch:
        tournaments = [str(paths.fetched_pool)]  # the events of the fetch just made
    wide = [
        py, str(tools / "wide_pool.py"),
        "--regulation", args.regulation, "--cache", str(paths.cache),
        *(["--tournaments-from", *tournaments] if tournaments is not None else []),
        "--spread-pools", *spread,
        "--exclude-pool", *args.exclude_pool,
        *(["--exclude-moves", *moves] if moves else []),
        "--disjoint-on", args.disjoint_on, "--near-dup", str(args.near_dup),
        "--holdout-fraction", str(args.holdout_fraction), "--holdout-out", str(paths.holdout),
        "--seed", str(args.seed),
        *(["--perturb", "--perturb-rate", str(args.structural_perturb_rate)]
          if args.structural_perturb_rate > 0 else []),
        "--out", str(paths.train), "--stats-out", str(paths.wide_stats),
    ]
    steps.append(Step("wide_pool", wide, outputs=(paths.train, paths.holdout, paths.wide_stats),
                      note="refuses to write a split that leaks"))

    steps.append(Step(
        "augment_pool_sp",
        [py, str(tools / "augment_pool_sp.py"), "--in", str(paths.train), "--out", str(paths.augmented),
         "--regulation", args.regulation, "--spread-pools", *spread,
         "--variants", str(args.variants), "--perturb-rate", str(args.perturb_rate),
         "--seed", str(args.seed)],
        outputs=(paths.augmented,),
    ))
    steps.append(Step(
        "sample_pairs",
        [py, str(tools / "sample_pairs.py"), "--pool", str(paths.augmented),
         "--pairs", str(args.pairs), "--seed", str(args.seed), "--out", str(paths.pairs)],
        outputs=(paths.pairs,),
    ))
    return steps


def describe_pipeline(steps: Sequence[Step], args: argparse.Namespace, paths: Paths) -> list[str]:
    lines = [f"refresh_pools: {args.name} ({args.regulation}), seed {args.seed}"]
    for k, step in enumerate(steps, start=1):
        lines.append(f"[{k}/{len(steps)}] {step.name}" + (f" -- {step.note}" if step.note else ""))
        if step.cmd:
            lines.append("    " + display(step.cmd))
    _present, missing = wanted_spread_pools(args)
    if missing:
        lines.append(f"note: spread pools not on disk, left out: {', '.join(missing)}")
    lines.append("outputs:")
    for label, path in (("train", paths.train), ("holdout", paths.holdout),
                        ("augmented", paths.augmented), ("pair list", paths.pairs)):
        lines.append(f"    {label}: {show(path)}" + ("  (exists)" if path.exists() else ""))
    lines.append(f"    staging: {show(paths.work)}")
    return lines


# ---------------------------------------------------------------------------------------
# Checks on the result


def read_pool_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes().decode("utf-8"))


def base_id(team_id: str) -> str:
    """The train team an augmented id comes from (``<id>__sp<k>`` -> ``<id>``)."""
    head, sep, tail = team_id.rpartition(VARIANT_SEPARATOR)
    return head if sep and tail.isdigit() else team_id


def verify_outputs(args: argparse.Namespace, paths: Paths) -> dict[str, Any]:
    """The leak and integrity checks, independent of what the tools printed. Returns a report
    whose ``problems`` list is empty for a good result."""
    problems: list[str] = []
    train = read_pool_json(paths.train)
    augmented = read_pool_json(paths.augmented)
    if paths.holdout.exists():
        holdout = read_pool_json(paths.holdout)
    else:  # wide_pool.py writes no holdout file when the split leaves none
        holdout = {"teams": []}
        problems.append(f"no holdout pool at {show(paths.holdout)}: the split left no unseen teams")
    for label, data in (("train", train), ("holdout", holdout), ("augmented", augmented)):
        if not data["teams"]:
            if label != "holdout":
                problems.append(f"{label} pool has no teams")
            continue
        if data.get("regulation") != args.regulation:
            problems.append(f"{label} pool is {data.get('regulation')!r}, not {args.regulation}")
        ids = [t["id"] for t in data["teams"]]
        if len(set(ids)) != len(ids):
            problems.append(f"{label} pool repeats team ids")

    train_ids = {t["id"] for t in train["teams"]}
    hold_ids = {t["id"] for t in holdout["teams"]}
    stray = [t["id"] for t in augmented["teams"] if base_id(t["id"]) not in train_ids]
    if stray:
        problems.append(f"{len(stray)} augmented team(s) are no variant of a train team, first {stray[:3]}")
    shared = sorted(hold_ids & {base_id(t["id"]) for t in augmented["teams"]})
    if shared:
        problems.append(f"{len(shared)} holdout team id(s) are in the augmented pool, first {shared[:3]}")

    excluded: list[list[dict[str, Any]]] = []
    for name in args.exclude_pool:
        found = pool_file(name)
        if found is None:
            problems.append(f"--exclude-pool {name} is not on disk: the split cannot be shown disjoint")
            continue
        excluded += [t["team"] for t in read_pool_json(found)["teams"]]
    aug_teams = [t["team"] for t in augmented["teams"]]
    leaks = {
        "holdout": widepool.check_disjoint(
            aug_teams, [t["team"] for t in holdout["teams"]], on=args.disjoint_on, near=args.near_dup),
        "excluded": widepool.check_disjoint(aug_teams, excluded, on=args.disjoint_on, near=args.near_dup),
    }
    for where, found_leaks in leaks.items():
        if found_leaks["leaks"]:
            problems.append(f"the augmented pool leaks into the {where} teams: {found_leaks}")

    manifest_report: dict[str, Any] = {}
    if not paths.pairs.exists():
        problems.append(f"no pair list at {show(paths.pairs)}")
    else:
        manifest = load_manifest(paths.pairs)
        sha = hashlib.sha256(paths.augmented.read_bytes()).hexdigest()
        if manifest.teams != len(augmented["teams"]):
            problems.append(
                f"pair list is for {manifest.teams} teams, the pool has {len(augmented['teams'])}"
            )
        if manifest.pool_sha256 != sha:
            problems.append("pair list names another pool file (sha256 differs from the augmented pool)")
        manifest_report = coverage(list(manifest.pairs), manifest.teams)
        if manifest_report["uncovered"]:
            problems.append(f"{manifest_report['uncovered']} team(s) are in no pair")
        n = len(augmented["teams"])
        wanted = min(args.pairs, n * (n + 1) // 2)
        if len(manifest.pairs) != wanted:
            problems.append(f"pair list has {len(manifest.pairs)} pairs, --pairs asked {wanted}")
    return {
        "train": len(train["teams"]), "holdout": len(holdout["teams"]),
        "augmented": len(augmented["teams"]), "excludedTeams": len(excluded),
        "leaks": leaks, "pairs": manifest_report, "problems": problems,
    }


# ---------------------------------------------------------------------------------------
# The command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="regmd-wide-g6",
                    help="stem of the default outputs (data/pool/<name>.json, <name>-holdout, <name>-sp)")
    ap.add_argument("--regulation", default=DEFAULT_REGULATION)
    ap.add_argument("--cache", type=Path, default=Path(DEFAULT_CACHE),
                    help=f"the Limitless standings cache (default {DEFAULT_CACHE})")
    ap.add_argument("--offline", "--skip-fetch", dest="skip_fetch", action="store_true",
                    help="no network: rebuild from the cached standings")
    ap.add_argument("--update-live-cache", action="store_true",
                    help=f"allow a fetch into the default cache {DEFAULT_CACHE}")
    ap.add_argument("--delay", type=float, default=3.0,
                    help="seconds between API requests (passed to fetch_limitless_regmd.py)")
    ap.add_argument("--tournaments-from", nargs="*", default=None, metavar="POOL",
                    help="pools whose source.tournaments name the events (wide_pool.py). Default: "
                    "the fetch's own event pool, or the shipped expanded pool with --offline")
    ap.add_argument("--exclude-moves", nargs="*", default=None,
                    help="moves the fetch refuses. Default: the shipped expanded pool's excludedMoves")
    ap.add_argument("--spread-pools", nargs="+", default=list(DEFAULT_SPREAD_POOLS),
                    help="pools whose pasted spreads are the real evidence (missing ones are left out)")
    ap.add_argument("--exclude-pool", nargs="*", default=None,
                    help="pools no train team may touch (the eval pools, e.g. regmd-eval "
                    "regmd-eval-unseen103). Default: the regulation's shipped pool")
    ap.add_argument("--disjoint-on", choices=widepool.DISJOINT_ON, default="sets")
    ap.add_argument("--near-dup", type=int, default=1,
                    help="sheets this many fields apart or fewer are one team")
    ap.add_argument("--holdout-fraction", type=float, default=0.1,
                    help="share of the units held out as the unseen evaluation pool")
    ap.add_argument("--structural-perturb-rate", type=float, default=0.0,
                    help="also add wide_pool.py's structural variants (one item or move changed) "
                    "to this share of train teams. Default: off")
    ap.add_argument("--variants", type=int, default=2, help="SP variants per team (augment_pool_sp.py)")
    ap.add_argument("--perturb-rate", type=float, default=0.25,
                    help="chance a member's spread is nudged (augment_pool_sp.py)")
    ap.add_argument("--pairs", type=int, default=8000, metavar="K", help="pairs to sample")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train-out", type=Path, default=None, help="default data/pool/<name>.json")
    ap.add_argument("--holdout-out", type=Path, default=None, help="default data/pool/<name>-holdout.json")
    ap.add_argument("--augmented-out", type=Path, default=None, help="default data/pool/<name>-sp.json")
    ap.add_argument("--pair-list-out", type=Path, default=None,
                    help="default data/pairs/<name>-sp-pairs<K>-s<seed>.json")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="staged files (fetched pools, statistics, summary). Default data/refresh/<name>")
    ap.add_argument("--force", action="store_true", help="replace outputs that exist")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit 0")
    return ap


def resolve(args: argparse.Namespace, ap: argparse.ArgumentParser) -> Paths:
    """Fills the defaults and checks the numbers; returns the paths."""
    if args.exclude_pool is None:
        try:
            from pokeuraou.shipped import for_regulation

            args.exclude_pool = [str(for_regulation(args.regulation)["pool"])]
        except (KeyError, ValueError, OSError):
            args.exclude_pool = []
    if not args.exclude_pool:
        ap.error("--exclude-pool: name at least one eval pool; a wide pool with none cannot be "
                 "shown to be unseen")
    if args.variants < 1:
        ap.error("--variants must be at least 1")
    if args.pairs < 1:
        ap.error("--pairs must be at least 1")
    if not 0.0 <= args.perturb_rate <= 1.0 or not 0.0 <= args.structural_perturb_rate <= 1.0:
        ap.error("--perturb-rate and --structural-perturb-rate are shares in [0, 1]")
    if not 0.0 < args.holdout_fraction < 1.0:
        ap.error("--holdout-fraction must be in (0, 1): the holdout is the unseen pool")
    if args.near_dup < 0 or args.delay < 0:
        ap.error("--near-dup and --delay must not be negative")
    name = args.name
    pool_dir = ROOT / "data" / "pool"
    paths = Paths(
        cache=under_root(args.cache),
        work=under_root(args.work_dir or Path("data") / "refresh" / name),
        train=under_root(args.train_out or pool_dir / f"{name}.json"),
        holdout=under_root(args.holdout_out or pool_dir / f"{name}-holdout.json"),
        augmented=under_root(args.augmented_out or pool_dir / f"{name}-sp.json"),
        pairs=under_root(args.pair_list_out
                         or ROOT / "data" / "pairs" / f"{name}-sp-pairs{args.pairs}-s{args.seed}.json"),
    )
    if (not args.skip_fetch and same_file(paths.cache, ROOT / DEFAULT_CACHE)
            and not args.update_live_cache):
        ap.error(f"a fetch would write into the live cache {DEFAULT_CACHE}: pass --offline, point "
                 "--cache at a staging directory, or pass --update-live-cache")
    return paths


def run_step(step: Step) -> int:
    print(f"\n== {step.name}: {display(step.cmd)}", flush=True)
    return subprocess.run(step.cmd, cwd=str(ROOT), check=False).returncode  # noqa: S603


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    paths = resolve(args, ap)
    steps = build_pipeline(args, paths)
    if args.dry_run:
        for line in describe_pipeline(steps, args, paths):
            print(line)
        for problem in output_problems(args, paths):
            print(f"note: the real run would stop: {problem}")
        print("dry run: nothing fetched, nothing written")
        return 0

    problems = output_problems(args, paths)
    if problems:
        for problem in problems:
            print(f"refusing to start: {problem}", file=sys.stderr)
        return 1
    _present, missing = wanted_spread_pools(args)
    if missing:
        print(f"note: spread pools not on disk, left out: {', '.join(missing)}", file=sys.stderr)
    for name in args.exclude_pool:
        if pool_file(name) is None:
            print(f"refusing to start: --exclude-pool {name} is not on disk", file=sys.stderr)
            return 1
    began = time.perf_counter()
    paths.work.mkdir(parents=True, exist_ok=True)
    ran: list[dict[str, Any]] = []
    for step in steps:
        if not step.cmd:
            print(f"\n== {step.name}: {step.note}")
            continue
        code = run_step(step)
        ran.append({"step": step.name, "cmd": display(step.cmd), "exit": code})
        if code != 0:
            print(f"refresh_pools: {step.name} exited {code}; stopping (earlier outputs stay)",
                  file=sys.stderr)
            return code
    report = verify_outputs(args, paths)
    summary = {
        "name": args.name, "regulation": args.regulation, "seed": args.seed, "pairs": args.pairs,
        "variants": args.variants, "perturbRate": args.perturb_rate, "offline": args.skip_fetch,
        "excludePools": args.exclude_pool, "steps": ran, "check": report,
        "outputs": {
            "train": show(paths.train), "holdout": show(paths.holdout),
            "augmented": show(paths.augmented), "pairList": show(paths.pairs),
        },
        "wallSeconds": time.perf_counter() - began,
    }
    write_bytes_atomic(paths.work / "refresh-summary.json", json_bytes(summary))
    print(f"\ntrain {report['train']} teams, holdout {report['holdout']}, augmented "
          f"{report['augmented']}; pairs {report['pairs'].get('pairs')} "
          f"(per team {report['pairs'].get('degreeMin')}..{report['pairs'].get('degreeMax')})")
    if report["problems"]:
        for problem in report["problems"]:
            print(f"CHECK FAILED: {problem}", file=sys.stderr)
        return EXIT_CHECK_FAILED
    print(f"checks passed -> {show(paths.work / 'refresh-summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
