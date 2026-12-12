"""Presolves M-SM selection games into the shared selection store (generation's `selection-solved/`).

Generation (`tools/generate_queue.py` -> `tools/selfplay.py` -> the Rust workers) solves the 90 x 90
selection game of a pair of pool teams the first time a worker meets it. A pair solved here, with
the deeper 2-stage M-SM reading (`pokeuraou.selection_deep`), is found instead: every worker
reads it from the store. The files are the ones generation writes -- ``<lo:03d>-<hi:03d>.json`` by
pool index, tagged ``<pool sha256>|<leaf label>`` (`poolplay.SolvedSelections`) -- so ``--out``
is what ``--selection-store`` takes, and the leaf label is the one generation echoes
(``leaf = ... = value:<model>``).

    # Gen-6: the 8,000 pairs of a manifest (`tools/sample_pairs.py`), a content store shared
    # with every later run, the models `configs/shipped.json` names
    uv run python tools/presolve_selection.py --pool regmd-wide-sp --pair-list \\
        data/pairs/regmd-wide-sp-pairs8000-s1.json --out data/selfplay-gen6/selection-solved \\
        --selection-content-store data/selection-content

    # every N(N+1)/2 pair of a small pool (refused past --max-pairs)
    uv run python tools/presolve_selection.py --pool regmd-limitless --out selection-solved

    # what would run, without starting a server or loading a model
    ... --dry-run

The protocol is the one the Gen-3..5 presolves ran (2 inference servers of 4 slots, 16 worker
processes, ``stage=sm,sims=256,width=16,rects=8-11,confirm=2,shift=add``, Q-free):

* **Idempotent.** A pair already in ``--out`` is not solved again; a pair in the content store
  (`poolplay.content_store_for_leaf`, keyed on the two sheets' contents and the leaf) is copied
  into ``--out`` instead of solved, and every pair solved here is written to both. A rerun after
  a stop, or on a pool that changed a few teams, solves only what is new. A file of another pool
  or another leaf stops the run, as it does in generation.
* **Pairs.** With ``--pair-list`` only the manifest's pairs (`pokeuraou.pair_sample`; a manifest
  of another pool stops the run); without it, all ``n(n+1)/2``. The pending pairs are dealt to
  the workers by stride (`pair_sample.shard`).
* **Checks.** The mirrors (a team against itself) are exactly 0.5 in value by symmetry, so
  their mean is checked (``--mirror-tol``), and every solve's duality gap (``--gap-tol``). The
  summary and ``summary.json`` carry both; a failed check exits 3.

The leaf is the VPQ arm's value head (what ``generate_queue.py --vp-model`` plays), or with
``--value`` that value ensemble's. ``--leaf-label`` names the store after another net than the one
that solved -- e.g. a 2-net ensemble solving for a self-play that plays the first net alone.

Needs the Rust engine (``cargo build --release``) and a CUDA card for the inference servers; a
heavy run: check ``nvidia-smi`` and the running jobs first.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# OpenBLAS commits a buffer per thread it may run; one is enough in every process here (IKA-431).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou.atomicfile import json_bytes, write_bytes_atomic  # noqa: E402
from pokeuraou.pair_sample import (  # noqa: E402
    PairManifestError,
    load_pairs_for_pool,
    shard,
)
from pokeuraou.pool import find_pool  # noqa: E402
from pokeuraou.poolplay import SolvedSelections, content_store_for_leaf  # noqa: E402
from pokeuraou.selection_cache import BookEntry  # noqa: E402

#: The 2-stage M-SM reading of the Gen-3..5 presolves (`pokeuraou.selection_deep.parse_reading`).
READING_TEMPLATE = "stage=sm,sims={sims},width={width},rects=8-11,confirm=2,shift=add"
#: The VPQ arm's name on the servers (`rustworker.SM_VP_ARM`).
VP_ARM = "vpq"
#: Exit code of a run whose result failed a check (mirrors, duality gap).
EXIT_CHECK_FAILED = 3
#: Ordered four of six on each side.
SELECTIONS = 90


# ---------------------------------------------------------------------------------------
# Pool identity, pairs and the store's files -- all without loading a model or a roster


@dataclass(frozen=True)
class PoolIdentity:
    """What a pair list and a store are keyed on, read off the pool file without validating its
    teams (a wide pool's validation takes minutes; `pokeuraou.pool.load_pool`)."""

    id: str
    sha256: str
    teams: int
    format_id: str
    path: Path

    @property
    def pair_count(self) -> int:
        return self.teams * (self.teams + 1) // 2

    def as_pool(self) -> SimpleNamespace:
        """The shape `pair_sample.check_manifest_for_pool` reads (``id``, ``sha256``, ``teams``)."""
        return SimpleNamespace(id=self.id, sha256=self.sha256, teams=range(self.teams))


def read_identity(name: str | Path) -> PoolIdentity:
    import hashlib

    path = find_pool(name)
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return PoolIdentity(
        id=str(data.get("id", path.stem)),
        sha256=hashlib.sha256(raw).hexdigest(),
        teams=len(data["teams"]),
        format_id=str(data["regulation"]),
        path=path,
    )


def listed_pairs(
    identity: PoolIdentity, pair_list: Path | None, max_pairs: int
) -> list[tuple[int, int]]:
    """The pairs to solve: the manifest's (checked against the pool), else every pair.

    Raises `PairManifestError` for a manifest that is not this pool's, and `ValueError` for
    "every pair" of a pool with more than ``max_pairs``."""
    if pair_list is not None:
        return load_pairs_for_pool(pair_list, identity.as_pool())
    if identity.pair_count > max_pairs:
        raise ValueError(
            f"pool {identity.id} has {identity.pair_count} pairs ({identity.teams} teams); "
            f"presolving all of them is past --max-pairs {max_pairs}. Name {max_pairs} or fewer "
            "of them with tools/sample_pairs.py and --pair-list"
        )
    n = identity.teams
    return [(a, b) for a in range(n) for b in range(a, n)]


def index_path(store: Path, lo: int, hi: int) -> Path:
    """A pair's file in the index store, named as `poolplay.SolvedSelections` and the Rust workers do."""
    return store / f"{lo:03d}-{hi:03d}.json"


def split_cached(
    pairs: Sequence[tuple[int, int]], store: Path
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(cached, pending)``: the pairs with a file in ``store`` and the pairs without one."""
    cached: list[tuple[int, int]] = []
    pending: list[tuple[int, int]] = []
    for lo, hi in pairs:
        (cached if index_path(store, lo, hi).exists() else pending).append((lo, hi))
    return cached, pending


def check_store_tags(store: Path, pairs: Sequence[tuple[int, int]], tag: str) -> None:
    """Stops on a file of ``pairs`` that another pool or leaf solved, or that is not a whole
    solve -- before a server starts, rather than in the first worker that reads it."""
    for lo, hi in pairs:
        path = index_path(store, lo, hi)
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_bytes().decode("utf-8"))
        except (OSError, ValueError) as problem:
            raise ValueError(f"{path}: not a readable store file ({problem}); delete it") from problem
        entry = data.get("entry") or {}
        if (
            data.get("tag") != tag
            or data.get("pair") != [lo, hi]
            or len(entry.get("ourStrategy", ())) != SELECTIONS
        ):
            raise ValueError(
                f"{path} was solved for tag {data.get('tag')!r} (pair {data.get('pair')}), not "
                f"{tag!r} (pair {[lo, hi]}): another pool or leaf. Give this run its own --out"
            )


def leaf_label_of(files: Sequence[str | Path]) -> str:
    """The label generation stamps for a leaf of these model files (`tools/selfplay.py build_leaf`):
    ``value:<stem without -sN>``, with ``x<count>`` for an ensemble."""
    if not files:
        raise ValueError("a leaf has at least one model file")
    stem = re.sub(r"-s\d+$", "", Path(str(files[0])).stem)
    return f"value:{stem}" if len(files) <= 1 else f"value:{stem}x{len(files)}"


def reading_spec(sims: int, width: int) -> str:
    return READING_TEMPLATE.format(sims=sims, width=width)


# ---------------------------------------------------------------------------------------
# The solver: SolvedSelections with the deep reading as its solve


@dataclass
class DeepSolvedSelections(SolvedSelections):
    """`poolplay.SolvedSelections` whose solve is ``solve_fn(lo, hi)`` (the deep M-SM reading).

    Everything else is the parent's: the in-process memo, the index store read first, the content
    store read next (copied into the index store) and both written on a solve. Having no
    evaluator here is deliberate: ``solve_fn`` closes over the leaf and the reader."""

    solve_fn: Callable[[int, int], BookEntry] | None = None

    def _solve(self, lo: int, hi: int) -> BookEntry:
        if self.solve_fn is None:
            raise RuntimeError("DeepSolvedSelections has no solve_fn")
        began = time.perf_counter()
        entry = self.solve_fn(lo, hi)
        took = time.perf_counter() - began
        entry.seconds = took
        self.solves += 1
        self.seconds += took
        self.per_solve.append(took)
        return entry


def mirror_symmetrised(entry: BookEntry) -> BookEntry:
    """A mirror's column strategy is its row strategy (the matrix is antisymmetric), as
    `poolplay.SolvedSelections._solve` leaves it."""
    import numpy as np

    entry.their_strategies = (np.array(entry.our_strategy, dtype=np.float64),)
    entry.their_ev_loss = (np.array(entry.our_ev_loss, dtype=np.float64),)
    return entry


def load_teams(identity: PoolIdentity, indices: Sequence[int], reg: Any) -> list[Any]:  # noqa: ANN401
    """The pool's team list with only ``indices`` built (others None): a worker meets a few
    hundred of a wide pool's thousands, and each build is a roster check. Ids are
    `pokeuraou.pool.load_pool`'s, so a stored file's ``teams`` check agrees."""
    from pokeuraou.teams import roster_from_data

    data = json.loads(identity.path.read_bytes().decode("utf-8"))
    if len(data["teams"]) != identity.teams:
        raise ValueError(f"{identity.path} changed under the run")
    teams: list[Any] = [None] * identity.teams
    for index in sorted(set(indices)):
        team = data["teams"][index]
        default_id = str(team.get("id", f"{data.get('id', identity.path.stem)}[{index}]"))
        teams[index] = roster_from_data(team, default_id=default_id, where=default_id, reg=reg)
    return teams


# ---------------------------------------------------------------------------------------
# Verification and the summary


def verify_store(
    store: Path, pairs: Sequence[tuple[int, int]], tag: str, *,
    gap_tol: float, mirror_tol: float,
) -> dict[str, Any]:
    """Reads every listed pair back and checks the store: all present and tagged ``tag``, the
    largest duality gap, and the mirrors' mean value against 0.5 (±SE reported)."""
    missing: list[str] = []
    gaps: list[float] = []
    mirrors: list[float] = []
    for lo, hi in pairs:
        path = index_path(store, lo, hi)
        if not path.exists():
            missing.append(path.name)
            continue
        data = json.loads(path.read_bytes().decode("utf-8"))
        if data.get("tag") != tag:
            missing.append(f"{path.name} (tag {data.get('tag')!r})")
            continue
        entry = data["entry"]
        gaps.append(float(entry.get("dualityGap", 0.0)))
        if lo == hi:
            mirrors.append(float(entry["value"]))
    mean = sum(mirrors) / len(mirrors) if mirrors else None
    se = None
    if len(mirrors) > 1 and mean is not None:
        variance = sum((m - mean) ** 2 for m in mirrors) / (len(mirrors) - 1)
        se = math.sqrt(variance / len(mirrors))
    max_gap = max(gaps) if gaps else None
    problems: list[str] = []
    if missing:
        problems.append(f"{len(missing)} listed pair(s) missing or mistagged, first {missing[:3]}")
    if max_gap is not None and max_gap > gap_tol:
        problems.append(f"max duality gap {max_gap:.3e} > --gap-tol {gap_tol:g}")
    if mean is not None and abs(mean - 0.5) > mirror_tol:
        problems.append(f"mirror mean {mean:.5f} is off 0.5 by more than --mirror-tol {mirror_tol:g}")
    return {
        "listed": len(pairs),
        "present": len(gaps),
        "missing": len(missing),
        "mirrors": len(mirrors),
        "mirrorMean": mean,
        "mirrorSE": se,
        "maxGap": max_gap,
        "problems": problems,
    }


def format_summary(summary: dict[str, Any]) -> str:
    mean, se = summary["mirrorMean"], summary["mirrorSE"]
    mirror = (
        "no mirrors"
        if mean is None
        else f"mirror {mean:.5f}" + (f" ± {se:.5f}" if se is not None else "") + f" (n={summary['mirrors']})"
    )
    gap = "n/a" if summary["maxGap"] is None else f"{summary['maxGap']:.2e}"
    return (
        f"pairs {summary['listed']}: cached {summary['cachedInOut']} in --out, "
        f"{summary['fromContentStore']} from the content store, solved now {summary['solvedNow']}"
        f" | {mirror} | max_gap {gap} | wall {summary['wallSeconds']:.0f}s"
    )


# ---------------------------------------------------------------------------------------
# The plan (what a worker is told) and the dry run


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", help="a data/pool/<id>.json (or a path): the pool the pairs are of")
    ap.add_argument(
        "--pair-list", type=Path, default=None, metavar="MANIFEST",
        help="solve only the pairs of this manifest (tools/sample_pairs.py). Default: all n(n+1)/2",
    )
    ap.add_argument("--out", type=Path, help="the index store to fill (generation's --selection-store)")
    ap.add_argument(
        "--selection-content-store", type=Path, default=None, metavar="ROOT",
        help="a root of content-keyed solves shared across pools and runs (the leaf in its own "
        "subdirectory): pairs it holds are copied, pairs solved here are added. Default: none",
    )
    ap.add_argument("--regulation", default=None, help="default: the pool's")
    ap.add_argument(
        "--vpq-model", nargs="+", default=None, metavar="PT",
        help="the VPQ net(s) whose policy ranks and expands the M-SM menus (several: an "
        "ensemble). Default: configs/shipped.json's vpq of the regulation",
    )
    ap.add_argument(
        "--value", nargs="+", default=None, metavar="PT",
        help="solve with this value ensemble as the leaf. Default: the VPQ arm's value head, "
        "what generate_queue.py --vp-model plays",
    )
    ap.add_argument(
        "--leaf-label", default=None,
        help="tag the store with this leaf (e.g. value:vpq-md5) instead of the solving models' "
        "own label -- for a self-play that plays another net than the one that solved",
    )
    ap.add_argument("--sims", type=int, default=256, help="M-SM simulations per cell")
    ap.add_argument("--width", type=int, default=16, help="candidate width")
    ap.add_argument("--workers", type=int, default=16, help="worker processes")
    ap.add_argument("--servers", type=int, default=2, help="inference server processes")
    ap.add_argument("--slots", type=int, default=4, help="each server's slots per pool")
    ap.add_argument("--max-pairs", type=int, default=200_000,
                    help="without --pair-list, refuse a pool with more pairs than this")
    ap.add_argument("--limit", type=int, default=0,
                    help="solve at most this many pending pairs (a smoke run; the check then "
                    "fails on the pairs left)")
    ap.add_argument("--gap-tol", type=float, default=1e-6, help="largest duality gap accepted")
    ap.add_argument("--mirror-tol", type=float, default=0.01, help="largest |mirror mean - 0.5| accepted")
    ap.add_argument("--job-dir", type=Path, default=None,
                    help="logs, plan, per-pair stats and summary.json. Default: <out>-job")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the pair count, the sharding and the server plan, and exit")
    # What the coordinator tells a worker process (not for a person).
    ap.add_argument("--worker-plan", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    return ap


def validate(args: argparse.Namespace, ap: argparse.ArgumentParser) -> None:
    for name in ("sims", "width", "workers", "servers", "slots", "max_pairs"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.limit < 0:
        ap.error("--limit must be 0 (no limit) or positive")
    if args.gap_tol < 0 or args.mirror_tol < 0:
        ap.error("--gap-tol and --mirror-tol must not be negative")
    if args.pool is None or args.out is None:
        ap.error("--pool and --out are required")
    if args.leaf_label is not None and not args.leaf_label.strip():
        ap.error("--leaf-label must not be empty")


def resolve_models(
    args: argparse.Namespace, format_id: str, ap: argparse.ArgumentParser
) -> tuple[list[str], list[str] | None]:
    """``(vpq files, value files or None)``, the shipped vpq when ``--vpq-model`` is absent."""
    vpq = args.vpq_model
    if vpq is None:
        from pokeuraou.shipped import for_regulation

        shipped = for_regulation(format_id)
        if "vpq" not in shipped:
            ap.error(f"configs/shipped.json has no vpq for {format_id}: pass --vpq-model")
        vpq = [str(ROOT / p) if not Path(p).is_absolute() else p for p in shipped["vpq"]]
    return [str(p) for p in vpq], ([str(p) for p in args.value] if args.value else None)


def shard_report(count: int, workers: int) -> list[int]:
    """The share of each worker when ``count`` pairs are dealt by stride to ``workers``."""
    return [len(range(k, count, workers)) for k in range(workers)]


def plan_lines(
    args: argparse.Namespace, identity: PoolIdentity, pairs: Sequence[tuple[int, int]],
    cached: Sequence[tuple[int, int]], pending: Sequence[tuple[int, int]],
    vpq: Sequence[str], value: Sequence[str] | None,
) -> list[str]:
    solving = pending[: args.limit] if args.limit else pending
    shares = shard_report(len(solving), args.workers)
    leaf_files = value if value else vpq
    label = args.leaf_label or leaf_label_of(leaf_files)
    listing = f"--pair-list {args.pair_list}" if args.pair_list else "every pair"
    mirrors = sum(1 for a, b in pairs if a == b)
    lines = [
        f"pool {identity.id}: {identity.teams} teams, sha256 {identity.sha256[:12]}, "
        f"{identity.pair_count} pairs in all",
        f"pairs: {len(pairs)} ({listing}; {mirrors} mirrors); {len(cached)} already in {args.out} "
        f"(tag unchecked), {len(pending)} pending"
        + (f", --limit {args.limit}" if args.limit else ""),
        "content store: "
        + (
            f"{content_store_for_leaf(args.selection_content_store, label)} "
            "(hits are counted at run time: a pair's key is its two sheets' contents)"
            if args.selection_content_store is not None
            else "none"
        ),
        f"reading: {reading_spec(args.sims, args.width)}",
        f"leaf: {'value ensemble ' + str(len(value)) + ' file(s)' if value else 'the VPQ arm value head'}"
        f" -> store tag {identity.sha256[:12]}...|{label}",
        f"models: vpq {[Path(p).name for p in vpq]}"
        + (f", value {[Path(p).name for p in value]}" if value else ""),
        f"servers: {args.servers} x {args.slots} slots, regulation {identity.format_id}",
        f"workers: {args.workers}, pairs dealt by stride: {shares[0]}..{shares[-1]} each "
        f"({len(solving)} in all)",
    ]
    return lines


# ---------------------------------------------------------------------------------------
# A worker process


def identity_of(plan: dict[str, Any]) -> PoolIdentity:
    pool = plan["pool"]
    return PoolIdentity(
        id=pool["id"], sha256=pool["sha256"], teams=pool["teams"],
        format_id=pool["format"], path=Path(pool["path"]),
    )


def shares_of(
    plan: dict[str, Any], index: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(pending, cached)`` of worker ``index``: its stride of each list (`pair_sample.shard`)."""
    return (
        shard([(a, b) for a, b in plan["pending"]], index, plan["workers"]),
        shard([(a, b) for a, b in plan["cached"]], index, plan["workers"]),
    )


def solve_shard(  # noqa: PLR0913 - a worker's whole job
    plan: dict[str, Any], index: int, reg: Any, teams: Sequence[Any],  # noqa: ANN401
    solve_fn: Callable[[int, int], BookEntry], *, cells: Callable[[], int] = lambda: 0,
) -> dict[str, Any]:
    """Worker ``index``'s job: backfill the content store from its cached pairs, solve its pending
    ones (a pair the content store holds is copied, not solved), write ``worker-NN.json``.

    ``solve_fn(lo, hi)`` is the deep solve; the rest is `SolvedSelections`' own protocol."""
    pending, cached = shares_of(plan, index)
    content_root = plan.get("contentRoot")
    solver = DeepSolvedSelections(
        reg, teams, None, model=plan["model"],  # type: ignore[arg-type] - solve_fn solves
        store=Path(plan["out"]), tag=plan["tag"],
        content_store=content_store_for_leaf(Path(content_root), plan["label"]) if content_root else None,
        leaf_tag=plan["label"] if content_root else "",
        solve_fn=solve_fn,
    )
    if content_root:
        solver.backfill_content_from_index(cached)
    for lo, hi in pending:
        solver.canonical(lo, hi)
    done = {
        "index": index, "pending": len(pending), "solved": solver.solves,
        "fromIndex": solver.loaded, "fromContentStore": solver.content_loaded,
        "cells": cells(), "seconds": solver.seconds,
    }
    write_bytes_atomic(Path(plan["jobDir"]) / f"worker-{index:02d}.json", json_bytes(done))
    return done


def run_worker(plan_path: Path, index: int) -> int:
    """One worker process of the plan: the deep M-SM solve of its pairs on the servers' leaf."""
    import numpy as np

    from pokeuraou import engine_client, vpq
    from pokeuraou.damage import register_mega_stones
    from pokeuraou.encode import Encoder
    from pokeuraou.humanplay import solve_entry
    from pokeuraou.inference import RemoteValue
    from pokeuraou.regulation import load_regulation
    from pokeuraou.selection_deep import SerialReader

    plan = json.loads(plan_path.read_bytes().decode("utf-8"))
    identity = identity_of(plan)
    pending, cached = shares_of(plan, index)
    address = plan["addresses"][index % len(plan["addresses"])]
    reg = load_regulation(identity.format_id)
    register_mega_stones(reg)
    engine_client.set_port_threads(1)
    encoder = Encoder(reg)
    leaf = RemoteValue(address, plan["leafArm"], encoder)
    vpq.install(vpq.RemoteVP(address, VP_ARM, encoder))
    reader = SerialReader(reg, leaf)
    teams = load_teams(identity, [i for pair in (*pending, *cached) for i in pair], reg)
    stats = (Path(plan["jobDir"]) / f"stats-w{index:02d}.jsonl").open("a", encoding="utf-8", newline="\n")

    def solve(lo: int, hi: int) -> BookEntry:
        report: list[Any] = []
        entry = solve_entry(
            reg, (teams[lo], teams[hi]), leaf, plan["model"],
            reading=plan["reading"], reader=reader, report=report,
        )
        if lo == hi:
            mirror_symmetrised(entry)
        deep = report[0] if report else None
        x = np.asarray(entry.our_strategy)
        y = np.asarray(entry.their_strategies[0])
        row = {
            "pair": [lo, hi], "value": float(entry.value),
            "dualityGap": float(entry.duality_gap), "supportRow": int((x > 1e-6).sum()),
            "supportCol": int((y > 1e-6).sum()),
        }
        if deep is not None:
            row.update(
                cells=deep.cells, readSeconds=deep.seconds, completed=deep.completed,
                leafValue=deep.leaf_value,
            )
        stats.write(json.dumps(row) + "\n")
        stats.flush()
        return entry

    try:
        done = solve_shard(plan, index, reg, teams, solve, cells=lambda: reader.cells)
    finally:
        stats.close()
    print(f"worker {index}: {done}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------
# The coordinator


def run(args: argparse.Namespace, ap: argparse.ArgumentParser) -> int:
    from pokeuraou.encode import Encoder
    from pokeuraou.inference import RemoteValue, start_server
    from pokeuraou.regulation import load_regulation

    began = time.perf_counter()
    identity = read_identity(args.pool)
    if args.regulation and args.regulation != identity.format_id:
        ap.error(f"--regulation {args.regulation} but pool {identity.id} is {identity.format_id}")
    try:
        pairs = listed_pairs(identity, args.pair_list, args.max_pairs)
    except (PairManifestError, ValueError) as problem:
        ap.error(f"--pair-list: {problem}" if isinstance(problem, PairManifestError) else str(problem))
    vpq, value = resolve_models(args, identity.format_id, ap)
    for path in [*vpq, *(value or [])]:
        if not args.dry_run and not Path(path).exists():
            ap.error(f"model file not found: {path}")
    out: Path = args.out
    job: Path = args.job_dir or out.with_name(out.name + "-job")
    cached, pending = split_cached(pairs, out)
    if args.dry_run:
        for line in plan_lines(args, identity, pairs, cached, pending, vpq, value):
            print(line)
        print("dry run: no server started, nothing written")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    (job / "servers").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OPENBLAS_NUM_THREADS="1")
    servers: list[Any] = []
    try:
        addresses: list[str] = []
        for k in range(args.servers):
            proc, address = start_server(
                {"value": value} if value else {}, vpq_arms={VP_ARM: vpq},
                regulation=identity.format_id, slots=args.slots,
                log=job / "servers" / f"inference{k}.log", env=env,
            )
            servers.append(proc)
            addresses.append(address)
        print(f"servers ({args.slots} slots each): {addresses}", flush=True)
        leaf_arm = "value" if value else VP_ARM
        probe = RemoteValue(addresses[0], leaf_arm, Encoder(load_regulation(identity.format_id)))
        try:
            solved_files = probe.describe()
        finally:
            probe.close()
        real_label = leaf_label_of(solved_files)
        label = args.leaf_label or real_label
        tag = f"{identity.sha256}|{label}"
        model = real_label if label == real_label else f"{real_label}@{label}"
        try:
            check_store_tags(out, cached, tag)
        except ValueError as problem:
            print(f"refusing to start: {problem}", file=sys.stderr)
            return 1
        cached, pending = split_cached(pairs, out)
        solving = pending[: args.limit] if args.limit else pending
        reading = reading_spec(args.sims, args.width)
        plan = {
            "pool": {"id": identity.id, "sha256": identity.sha256, "teams": identity.teams,
                     "format": identity.format_id, "path": str(identity.path)},
            "out": str(out), "jobDir": str(job), "tag": tag, "label": label, "model": model,
            "leafArm": leaf_arm, "reading": reading, "workers": args.workers,
            "contentRoot": (None if args.selection_content_store is None
                            else str(Path(args.selection_content_store).resolve())),
            "addresses": addresses, "pending": [list(p) for p in solving],
            "cached": [list(p) for p in cached],
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        plan_path = job / "plan.json"
        write_bytes_atomic(plan_path, json_bytes(plan))
        print(f"tag: {tag} | model: {model} | reading: {reading}", flush=True)
        print(f"pairs {len(pairs)}: {len(cached)} in --out, {len(solving)} to solve now", flush=True)
        failures = _run_workers(args, plan_path, job, env, len(pairs), out)
    finally:
        for proc in servers:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    if failures:
        print(f"worker failures: {failures}", file=sys.stderr)
        return 1

    summary = verify_store(out, pairs, tag, gap_tol=args.gap_tol, mirror_tol=args.mirror_tol)
    done = [json.loads(p.read_bytes().decode("utf-8")) for p in sorted(job.glob("worker-*.json"))]
    summary.update(
        cachedInOut=len(cached),
        fromContentStore=sum(d["fromContentStore"] for d in done),
        solvedNow=sum(d["solved"] for d in done),
        wallSeconds=time.perf_counter() - began, tag=tag, model=model, reading=reading,
        pool=identity.id, poolSha256=identity.sha256,
    )
    write_bytes_atomic(job / "summary.json", json_bytes(summary))
    print(format_summary(summary), flush=True)
    for problem in summary["problems"]:
        print(f"CHECK FAILED: {problem}", file=sys.stderr)
    if summary["problems"]:
        return EXIT_CHECK_FAILED
    write_bytes_atomic(job / "DONE", b"ok\n")
    return 0


def _run_workers(
    args: argparse.Namespace, plan_path: Path, job: Path, env: dict[str, str], total: int, out: Path
) -> list[int]:
    plan = json.loads(plan_path.read_bytes().decode("utf-8"))
    if not plan["pending"] and not (plan["cached"] and plan["contentRoot"]):
        return []
    items = len(plan["pending"]) + (len(plan["cached"]) if plan["contentRoot"] else 0)
    workers = min(args.workers, items)
    plan["workers"] = workers
    write_bytes_atomic(plan_path, json_bytes(plan))
    procs = []
    for k in range(workers):
        log = (job / f"worker{k:02d}.log").open("w", encoding="utf-8")
        procs.append(subprocess.Popen(  # noqa: S603
            [sys.executable, str(Path(__file__).resolve()), "--worker-plan", str(plan_path),
             "--worker-index", str(k)],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        ))
    began = time.perf_counter()
    last = 0.0
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        if time.perf_counter() - last > 60:
            last = time.perf_counter()
            have = sum(1 for _ in out.glob("*.json"))
            rate = have / max(1.0, last - began) * 60.0
            print(f"{time.strftime('%H:%M:%S')} files {have}/{total} elapsed {last - began:.0f}s "
                  f"(~{rate:.1f}/min counting the cached)", flush=True)
    return [p.returncode for p in procs if p.returncode]


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.worker_plan is not None:
        if args.worker_index is None:
            ap.error("--worker-plan needs --worker-index")
        return run_worker(args.worker_plan, args.worker_index)
    validate(args, ap)
    return run(args, ap)


if __name__ == "__main__":
    raise SystemExit(main())
