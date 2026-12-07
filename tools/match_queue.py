"""A two-seat match whose games are handed out rather than dealt.

The same argument `tools/generate_queue.py` makes for generation applies to matches, and
matches are where most of this project's machine time goes -- one is fifty minutes and the
answers it gives cost fifty minutes each. Generation 8 left 25% of the machine idle under a
fixed split, because a game's cost varies eightfold and a block ends when its unluckiest
worker does.

One index names a whole job: the seat *and* the game. Draining game indices per seat would
let the first seat empty the queue and leave the second with none, and the pairing between
the seats -- the entire reason for playing both -- would be gone. So index `i` is game
`i // 2` in seat `i % 2`, and a worker plays whichever it is handed.

Games are seeded from their index inside the worker, so the work is the same whoever plays
it and in whatever order. That is what makes a queue reproducible and a retried game the
game that was lost.

The driver is `pokeuraou.workqueue.run_workers`, shared with generation: the two had a copy
each, differing only in which program they start and how the indices are laid out, and the
second one written inherited none of the first one's reporting.

    uv run --group learn python tools/match_queue.py \\
        --out data/matches/foo --games 848 --workers 6 \\
        --value data/models/a.pt --baseline data/models/b.pt --hide-bench \\
        -- --limit 48 --rank-leaf --baseline-rank-leaf

A match that exists to decide something -- ship it or not -- can stop as soon as it has
decided (`--sprt`, IKA-89); `--games` is then the most it will play. A match whose number
is the point (a conversion rate, one side of a triangle) plays its count out.

**AIVAT** (Phase 2-B Part 2). ``--aivat`` has every worker write its game's AIVAT terms under
each record's ``aivat`` (`rust/src/aivat.rs`: the action term from both sides' own matrices, the
chance term from ``--aivat-samples`` sampled paths of each turn scored by the other arm's leaf);
the games are the same games. With ``--sprt`` or ``--gate`` a normal GSPRT on the corrected
pairs runs beside the trinomial test as a shadow (`sprt.json`'s ``aivat``). ``--sprt-aivat``
(the AIVAT test decides the stop) is refused here (`sprt.validate_aivat_flags`): it is unlocked
only for `tools/time_match.py` until the shadow's calibration passes on match_queue runs.
`tools/promote.py` refuses a run whose stop the AIVAT test drove.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

# IKA-431: OpenBLAS commits a buffer per thread it may run when it loads -- numpy's copy
# and scipy's, about 0.5 GB each on this 16-thread machine, a gigabyte in every process
# that never touches it. Set before numpy loads, and inherited by the workers, servers and
# port nodes this starts. A worker runs on one core and no answer moves (records/IKA-431.md).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import runmanifest, shipped  # noqa: E402
from pokeuraou.benchflags import add_bench_flags, bench_argv, require_bench  # noqa: E402
from pokeuraou.sprt import (  # noqa: E402
    AIVAT_BURN_IN,
    GAME_FILES,
    NormalSprt,
    Sprt,
    StopWhenDecided,
    fields_of_line,
    validate_aivat_flags,
)
from pokeuraou.workqueue import (  # noqa: E402
    DEFAULT_POLL,
    RUN_RECORD,
    cut_torn_tails,
    run_workers,
)

#: The files this driver's workers write their games to.
WORKER_GAMES = "games-worker*.jsonl"


def backfill_selection_content(config: Path, pool_name: str, root: Path) -> int:
    """Phase F-3a: the pairs the board's workers solved into each arm's index store copied to
    that arm's leaf's content store under ``root``; the count written. Arms sharing a store
    and tag are read once; an arm with no selection (hp-share), no store yet (no game ran) or
    a pool that changed since writes nothing."""
    from pokeuraou.pool import load_pool
    from pokeuraou.poolplay import backfill_content_store

    if not config.exists():
        return 0
    data = json.loads(config.read_bytes().decode("utf-8"))
    stores: list[tuple[str, str]] = []
    for arm in data.get("arms") or []:
        block = arm.get("selection") or arm
        store, tag = block.get("store"), block.get("tag")
        if store and tag and (store, tag) not in stores:
            stores.append((store, tag))
    if not stores:
        return 0
    pool = load_pool(pool_name)
    if data.get("pool", {}).get("sha256") not in (None, pool.sha256):
        print(f"  selection content store: {pool_name} changed since the board's config; "
              "nothing copied", file=sys.stderr)
        return 0
    return sum(
        backfill_content_store(pool.reg, pool.teams, Path(store), tag, root, pool.pairs)
        for store, tag in stores
    )


class LineCounter:
    """Complete non-blank lines in a directory's game files, read incrementally.

    A match directory grows to gigabytes; each call reads only the bytes appended since the
    last one, per file, and stops at the last newline so a half-written line is counted once
    it is whole.
    """

    def __init__(self, directory: Path, pattern: str = WORKER_GAMES) -> None:
        self.directory = Path(directory)
        self.pattern = pattern
        self._offsets: dict[Path, int] = {}
        self._lines: dict[Path, int] = {}

    def __call__(self) -> int:
        for path in sorted(self.directory.glob(self.pattern)):
            offset = self._offsets.get(path, 0)
            with path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
            end = chunk.rfind(b"\n")
            if end < 0:
                continue
            body = chunk[:end]
            self._lines[path] = self._lines.get(path, 0) + sum(
                1 for line in body.split(b"\n") if line.strip())
            self._offsets[path] = offset + end + 1
        return sum(self._lines.values())


def repair_torn_lines(directory: Path) -> list[tuple[Path, int]]:
    """Cuts a torn last line (a worker killed mid-write) off every game file, keeping the
    torn bytes beside it as `<name>.torn`, which no reader globs (as `queue_restart.py`).
    Returns (file, bytes cut) for each file repaired."""
    return cut_torn_tails(directory, GAME_FILES)


def completed_seats(directory: Path) -> set[int]:
    """The seat indices (`2 * gameIndex + seat`) whose records are on disk. Records without
    an index (runs from before 2026-09-19) are left out."""
    done: set[int] = set()
    for pattern in GAME_FILES:
        for path in sorted(Path(directory).glob(pattern)):
            with path.open("rb") as handle:
                for line in handle:
                    if not line.strip() or not line.endswith(b"\n"):
                        continue
                    _outcome, index, seat_label, seat_index = fields_of_line(line.rstrip(b"\r\n"))
                    if index is None:
                        continue
                    if seat_index is None:
                        seat_index = 0 if str(seat_label or "").endswith("side 0") else 1
                    done.add(2 * int(index) + int(seat_index))
    return done


def archive_run_record(directory: Path) -> Path | None:
    """Moves an earlier run's `workers.json` aside as `workers.resumeN.json`, so a resumed
    run's record is its own and the earlier one is kept."""
    record = Path(directory) / RUN_RECORD
    if not record.exists():
        return None
    n = 1
    while (target := record.with_name(f"workers.resume{n}.json")).exists():
        n += 1
    record.replace(target)
    return target


def archive_manifest(directory: Path) -> Path | None:
    """Moves an earlier run's `run.json` aside as `run.resumeN.json` (as `archive_run_record`)."""
    manifest = Path(directory) / runmanifest.MANIFEST
    if not manifest.exists():
        return None
    n = 1
    while (target := manifest.with_name(f"run.resume{n}.json")).exists():
        n += 1
    manifest.replace(target)
    return target


def run_manifest(args: argparse.Namespace, extra: list[str]) -> dict:
    """This match's `run.json` (`pokeuraou.runmanifest`)."""
    qs = {name: str(model) for name, model in args.q_model_named}
    if args.q_model is not None:
        qs["q"] = str(args.q_model)
    return runmanifest.build_manifest(
        "match", sys.argv,
        pool=args.pool, seed=args.seed, games=args.games,
        value_models=list(args.value), baseline_models=list(args.baseline or ()),
        q_models=qs or None,
        extra={"resume": bool(args.resume), "sprt": args.sprt, "gate": args.gate,
               "baselineHpShare": bool(args.baseline_hp_share), "workers": args.workers,
               "servers": args.servers, "slots": getattr(args, "slots", None),
               "compact": bool(getattr(args, "compact", False)),
               **({"aivat": aivat_settings(args)} if getattr(args, "aivat", False) else {}),
               "rest": list(extra)},
    )


def reference_leaf(args: argparse.Namespace) -> str:
    """The name of the chance term's reference leaf: the other arm's (`match_worker.rs`'s
    default), as `tools/pool_match.py`'s `leaf_name` names it."""
    if args.baseline_hp_share or not args.baseline:
        return "hp-share"
    stem = re.sub(r"-s\d+$", "", Path(args.baseline[0]).stem)
    return stem if len(args.baseline) == 1 else f"{stem}x{len(args.baseline)}"


def aivat_settings(args: argparse.Namespace) -> dict:
    """What the AIVAT terms and their test depend on (`run.json`'s ``aivat``). The workers'
    config carries the samples and the rule too, so a resume that changes them is refused."""
    return {
        "samples": int(args.aivat_samples), "chance": args.aivat_chance,
        "referenceLeaf": reference_leaf(args), "qSource": "search", "burnIn": AIVAT_BURN_IN,
        "drive": "aivat" if args.sprt_aivat else "shadow",
    }


def normal_test(args: argparse.Namespace) -> NormalSprt | None:
    """The normal GSPRT on the corrected pairs, registered from the SPRT's parameters (None
    without --aivat or a test)."""
    if not getattr(args, "aivat", False) or args.sprt is None:
        return None
    samples = args.aivat_samples if args.aivat_chance == "mc" else f"exact|{args.aivat_samples}"
    return NormalSprt(args.sprt[0], args.sprt[1], alpha=args.sprt_alpha, beta=args.sprt_beta,
                      burn=AIVAT_BURN_IN, reference_leaf=reference_leaf(args), q_source="search",
                      samples=samples)


def check_aivat(args: argparse.Namespace, error: Callable[[str], None]) -> None:
    """`--aivat`'s flags: `--sprt-aivat` drives a registered test and implies `--aivat`; the
    samples and the rule are `--aivat`'s. Resolves their defaults."""
    from pokeuraou.rustworker import AIVAT_SAMPLES

    try:
        validate_aivat_flags("match_queue", aivat=args.aivat, sprt_aivat=args.sprt_aivat,
                             gate=args.gate, registered=args.sprt is not None)
    except ValueError as refused:
        error(str(refused))
    if args.sprt_aivat:
        args.aivat = True
    if not args.aivat:
        if args.aivat_samples is not None or args.aivat_chance is not None:
            error("--aivat-samples and --aivat-chance are --aivat's")
        return
    args.aivat_samples = AIVAT_SAMPLES if args.aivat_samples is None else args.aivat_samples
    args.aivat_chance = args.aivat_chance or "mc"
    if args.aivat_samples < 1:
        error("--aivat-samples is at least 1")


def check_other_arm(args: argparse.Namespace, extra: list[str]) -> None:
    """The other arm is named, never defaulted (IKA-335).

    Without `--baseline` the other arm has no leaf: hp-share. Leaving it out used to mean
    that silently, and IKA-296's null control ran an arm against hp-share instead of
    against itself. So a match names its baseline leaf or says `--baseline-hp-share`.
    """
    named = bool(args.baseline) or any(
        flag in extra for flag in ("--baseline", "--baseline-inference-arm")
    )
    if args.baseline_hp_share and named:
        raise SystemExit(
            "--baseline-hp-share contradicts the baseline leaf also given; one of them is "
            "not what you meant."
        )
    if args.baseline_hp_share and not args.served:
        raise SystemExit(
            "--baseline-hp-share is the inference server's hp-share arm: it needs --served "
            "(IKA-460 step 4)"
        )
    if not args.baseline_hp_share and not named:
        raise SystemExit(
            "no --baseline: the other arm would be hp-share without anyone choosing it "
            "(IKA-296's null control ran against hp-share this way). Pass --baseline with "
            "the other arm's leaf -- the same files as --value for a null control -- or "
            "--baseline-hp-share to mean hp-share (IKA-335)."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--games", type=int, default=848, help="games *per seat*")
    # Six, not the eight generation uses, because a match worker carries two leaves and a
    # generation worker carries one. Measured on this machine (31.1 GB, RTX 5070 12.2 GB),
    # two-member ensembles on both arms:
    #
    #   one match worker   4.0 GB committed, 1.5 GB VRAM, and 27 MB of that is our data --
    #                      the rest is numpy 491 MB, torch 816, a CUDA context 446 and
    #                      torch's arena about 2,000, one set per process
    #   eight of them      31.8 GB committed against 31.1 physical, and 14.8 GB of VRAM
    #                      against 12.2. Neither fits. Eight died at 505 games with
    #                      `illegal memory access` on the first worker and `unknown error`
    #                      on the other seven, which is what the card reports when the
    #                      machine underneath it has run out
    #   six of them        completed 1,696 games in 31 minutes. Free memory did fall to
    #                      0.1 GB on the way and nothing died, so this is the ceiling
    #                      rather than a comfortable number -- a browser holding 3.5 GB is
    #                      enough to change the answer
    #
    # With --served a worker is 224 MB and holds no CUDA context, so this number stops
    # being a memory question and becomes a throughput one: 16 workers over 2 servers ran
    # 116.2 games/min against 82.5 for the best direct configuration. Raise it when serving.
    # Resolved after parsing, because the right number depends on where the leaf
    # lives: 6 when every worker carries one, 24 when they are served.
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--value", nargs="+", required=True)
    ap.add_argument("--baseline", nargs="+", default=None,
                    help="the other arm's leaf. This or --baseline-hp-share is required")
    ap.add_argument(
        "--baseline-hp-share",
        action="store_true",
        help="the other arm has no leaf and you mean it: hp-share (the M-C origin, "
        "passed on to every worker). Leaving --baseline out used to mean this silently, "
        "and IKA-296's null control -- an arm against itself -- ran against hp-share "
        "because its driver left it out (IKA-335).",
    )
    ap.add_argument(
        "--served",
        action="store_true",
        default=True,
        help="(the default, and the only mode the Rust board worker has; still accepted) "
        "run the leaves in inference servers instead of in every worker. --value and "
        "--baseline then say what the servers load rather than what each worker loads, and "
        "a worker holds no torch at all: 224 MB against 4.0 GB, and no CUDA context. See "
        "--servers, which decides whether this is faster or slower than not using it.",
    )
    ap.add_argument(
        "--servers",
        type=int,
        default=2,
        help="inference server processes, with workers dealt round robin between them. Two: "
        "first for the Python server, which serialised the JSON and the buffer views (sixteen "
        "workers ran 55.5 games/min through one and 116.2 through two), and still for the Rust "
        "one (IKA-FJ): on an RTX 5070 under WDDM one process tops out about 13%% below two "
        "whatever its slots, and a third adds nothing. Answers do not depend on this: requests "
        "are never merged, so a batch gets the same numbers wherever it is served.",
    )
    ap.add_argument(
        "--slots",
        type=int,
        default=None,
        help="each server's slots per pool (`inference-server --slots`): the requests it runs "
        "at once. Default: the server's (4)",
    )
    add_bench_flags(ap)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bridge", action="store_true")
    ap.add_argument(
        "--port-threads",
        type=int,
        default=None,
        help="threads each worker's port resolves a node's cells on (IKA-32; "
        "POKEURAOU_PORT_THREADS). The games are the same at any count; only the wall clock "
        "moves. For a match shaped like play on a clock (one worker); with many workers the "
        "machine is already full. Default: the environment's, else 1.",
    )
    ap.add_argument(
        "--sprt",
        nargs=2,
        type=float,
        metavar=("ELO0", "ELO1"),
        default=None,
        help="stop as soon as a sequential probability ratio test decides between 'the "
        "tested arm is worth ELO0' and 'it is worth ELO1' (logistic Elo per game, over "
        "game pairs; `pokeuraou.sprt`). --games becomes the cap: a run undecided there ends "
        "there, and its fixed count is the answer. The test is written to sprt.json before "
        "the first game and its outcome after the last; tools/sprt_replay.py replays it over "
        "a finished match. For a decision only -- a run stopped early reports a win rate "
        "biased away from 50%%, so a size needs a fixed count.",
    )
    ap.add_argument(
        "--pool",
        required=True,
        help="an M-C match (IKA-259): both seats from this pool (data/pool/<id>.json), "
        "played by tools/pool_match.py. Each arm solves each pair's selection with its own "
        "leaf and believes the opponent's bench from that solve, so there is no book; "
        "--baseline-hp-share makes the other arm hp-share (the M-C origin). The servers load "
        "the pool's vocabulary.",
    )
    ap.add_argument(
        "--selection-content-store",
        type=Path,
        default=None,
        help="Phase F-3a: a root of content-keyed selection solves that outlives the pool, "
        "each leaf in its own subdirectory, so the two arms may share it whatever their "
        "leaves. Its pairs are copied into each arm's selection store before the workers "
        "start (tools/pool_match.py), and the pairs they solve are copied back after. "
        "Default: none, as before",
    )
    ap.add_argument(
        "--q-model",
        type=Path,
        default=None,
        help="the Q a q / q-nocover rank fill ranks by (IKA-274): with --served the servers "
        "load it as the Q arm `q` and every worker gets --q-arm q; otherwise every worker "
        "gets --q-model. Default with --pool: data/models/q-mc6.pt when an arm ranks by the "
        "default Q -- an arm with --rank-leaf and no --rank-fill after -- plays q-nocover, "
        "what M-C generation plays (IKA-338) -- and a stop if that file is not there",
    )
    ap.add_argument(
        "--q-model-named",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "MODEL"),
        help="the Q a q.NAME / q-nocover.NAME rank fill ranks by (IKA-274 stage 3), so two "
        "arms can rank by two Qs: with --served the servers load it as the Q arm NAME and "
        "every worker gets --q-arm-named NAME NAME; otherwise --q-model-named NAME MODEL",
    )
    ap.add_argument("--sprt-alpha", type=float, default=None,
                    help="chance of passing a change worth ELO0 or less (default 0.05)")
    ap.add_argument("--sprt-beta", type=float, default=None,
                    help="chance of failing a change worth ELO1 or more (default 0.05)")
    ap.add_argument(
        "--gate",
        choices=tuple(sorted(shipped.GATES)),
        default=None,
        help="the adoption gate of configs/shipped.json for this kind of model: its "
        "(elo0, elo1, alpha, beta) become the SPRT. Not with --sprt / --sprt-alpha / "
        "--sprt-beta; tools/promote.py checks the decision against the same gate.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue a stopped run in the same --out: torn last lines are cut (kept as "
        ".torn), only the seat-games with no record are queued, and a registered SPRT "
        "(sprt.json) is checked against this one and replayed over the records first -- a "
        "run already decided exits without starting a worker. Pass the same flags as the "
        "first run; a different worker config is refused.",
    )
    ap.add_argument(
        "--poll",
        type=float,
        default=DEFAULT_POLL,
        help="seconds between the SPRT's looks at the records (default %(default)s; they are "
        "read incrementally, so a look is cheap)",
    )
    ap.add_argument(
        "--drain-on-stop",
        action="store_true",
        help="when the SPRT decides, let the games in flight finish and be written (the old "
        "behaviour). Default: their workers are ended at once -- the decision is on the pairs "
        "before them in index order, so it is the same, and the board is free sooner; a torn "
        "last line is cut off (kept as .torn)",
    )
    ap.add_argument(
        "--compact",
        action="store_true",
        help="records without each decision's position (most of a record's bytes). The "
        "outcome, the indices, the provenance and the rest stay, so tools/sprt_replay.py, "
        "tools/paired_result.py and tools/ratings.py read them the same; a record cannot be "
        "replayed position by position. Default: off",
    )
    ap.add_argument(
        "--aivat",
        action="store_true",
        help="each record carries its game's AIVAT terms under `aivat` (rust/src/aivat.rs); the "
        "games are the same games. With --sprt / --gate a normal GSPRT on the corrected pairs "
        "runs beside the trinomial test as a shadow and is recorded in sprt.json's `aivat`; the "
        "trinomial test still decides the stop. Default: off",
    )
    ap.add_argument(
        "--sprt-aivat",
        action="store_true",
        help="refused in match_queue (sprt.validate_aivat_flags): an AIVAT-driven stop is "
        "unlocked only for tools/time_match.py. Use --aivat for the shadow test",
    )
    ap.add_argument(
        "--aivat-samples",
        type=int,
        default=None,
        help="with --aivat: sampled paths a turn for the chance term (default 8)",
    )
    ap.add_argument(
        "--aivat-chance",
        choices=("mc", "exact"),
        default=None,
        help="with --aivat: mc (default) takes the chance term's expectation from the sampled "
        "paths on every turn; exact from the turn's exact branches where its enumeration is exact",
    )
    ap.add_argument(
        "--max-worker-failures",
        type=int,
        default=0,
        help="stop once more workers than this have failed (IKA-336); -1 never stops. "
        "Default 0: the first failure stops the board -- the queue would hand the dead "
        "worker's games to the others, so the games would all arrive and the run would "
        "look whole while its clock and CPU per game were wrong (IKA-307).",
    )
    ap.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="after --, options passed to every worker unchanged",
    )
    args = ap.parse_args()
    require_bench(args)
    if args.gate is not None:
        if args.sprt is not None or args.sprt_alpha is not None or args.sprt_beta is not None:
            ap.error("--gate sets the SPRT from configs/shipped.json: not with --sprt, "
                     "--sprt-alpha or --sprt-beta")
        elo0, elo1, alpha, beta = shipped.gate_params(args.gate)
        args.sprt, args.sprt_alpha, args.sprt_beta = [elo0, elo1], alpha, beta
    args.sprt_alpha = 0.05 if args.sprt_alpha is None else args.sprt_alpha
    args.sprt_beta = 0.05 if args.sprt_beta is None else args.sprt_beta
    check_aivat(args, ap.error)
    if args.workers is None:
        # Swept on the board, width 16 against 48, startup discarded, one machine, back to
        # back:
        #
        #   direct,      6 workers    84.0 games/min   1.00x
        #   2 servers,  16 workers    97.4             1.16x
        #   2 servers,  24 workers   108.8             1.30x
        #   3 servers,  24 workers   109.4             1.30x  -- a third server buys 0.6%
        #   4 servers,  32 workers   112.7             1.34x  -- a third more workers, 3%
        #
        # So 24 served workers over two servers, and no more: past that the curve
        # flattens and the CPU is pegged. Direct stays at 6 because a direct worker is
        # 4.0 GB and eight of them did not fit in 31.1.
        args.workers = 24 if getattr(args, "served", False) else 6
    extra = args.rest[1:] if args.rest and args.rest[0] == "--" else args.rest

    # The guard `tools/generate_queue.py` has had since generation 9, and this wrapper
    # did not. A book reaches the workers only through the free-form tail, so leaving it
    # out looks exactly like not wanting one -- and the two differ by about 141 Elo, the
    # whole distance from the parameter-free baseline to the best agent on the scale.
    # Every width match and several generation matches recorded `books: [uniform,
    # uniform]` without anyone choosing that.
    pool_regulation = None
    if args.pool is not None:
        from pokeuraou.pool import find_pool

        if "--selection-book" in extra or "--roster" in extra:
            raise SystemExit(
                "--pool has no book, no roster and no uniform switch: each arm solves its "
                "own selection (IKA-259)"
            )
        pool_regulation = json.loads(find_pool(args.pool).read_bytes().decode("utf-8"))[
            "regulation"
        ]

    check_other_arm(args, extra)
    if args.q_model is None and args.pool is not None:
        from pokeuraou import qrank

        # IKA-338: an arm ranks its leaf-ranked menus by the default Q unless the tail names
        # another fill -- the player M-C generation ships. Found here so that the servers
        # hold it and a missing file stops the board before any worker starts.
        if qrank.tail_wants_default_q(extra):
            q_path = qrank.default_q(pool_regulation)
            if not q_path.exists():
                raise SystemExit(qrank.missing_q(q_path))
            args.q_model = q_path
    if args.pool is not None and args.baseline_hp_share:
        extra = [*extra, "--baseline-hp-share"]

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    done: set[int] = set()
    if args.resume:
        for path, cut in repair_torn_lines(out_dir):
            print(f"  {path.name}: dropped a torn last line ({cut} bytes, kept in "
                  f"{path.name}.torn)", file=sys.stderr, flush=True)
        done = completed_seats(out_dir)
    jobs = [index for index in range(2 * args.games) if index not in done]

    monitor = None
    record = out_dir / "sprt.json"
    if args.sprt is None and args.resume and record.exists():
        raise SystemExit(
            f"{record} exists: the run being resumed registered a test. Pass the same "
            "--sprt / --gate to continue it."
        )
    if args.sprt is not None:
        test = Sprt(args.sprt[0], args.sprt[1], alpha=args.sprt_alpha, beta=args.sprt_beta)
        monitor = StopWhenDecided(out_dir, test, record=record, shadow=normal_test(args),
                                  drive="aivat" if args.sprt_aivat else "trinomial")
        monitor.gate = args.gate
        if record.exists() and args.resume:
            existing = json.loads(record.read_bytes().decode("utf-8"))
            try:
                monitor.load_existing(existing)
            except ValueError as error:
                raise SystemExit(f"{record}: {error}") from error
            reason = monitor.consume_existing(done)
            state = monitor.state()
            print(
                f"  resumed SPRT({test.elo0:+g}, {test.elo1:+g}): {state['pairs']} pairs "
                f"replayed from {len(done)} seat-games on disk, LLR {state['llr']:+.3f}",
                file=sys.stderr,
                flush=True,
            )
            if reason is not None:
                print(f"  {reason}: already decided, no worker started -> {record}",
                      file=sys.stderr, flush=True)
                raise SystemExit(0)
        elif record.exists():
            # One registration per run. A test whose bounds could be rewritten after games
            # exist is not a test fixed in advance, and a leftover file from an earlier run in
            # the same directory would be read as this run's.
            raise SystemExit(
                f"{record} already exists: a registered test belongs to one run. Use a new "
                "--out, --resume to continue that run, or remove the file if that run is being "
                "discarded."
            )
        elif done:
            raise SystemExit(
                f"{out_dir} holds {len(done)} seat-games but no sprt.json: a test registered "
                "after games exist is not fixed in advance. Use a new --out."
            )
        else:
            monitor.save()
            print(
                f"  registered SPRT({test.elo0:+g}, {test.elo1:+g}), alpha {test.alpha}, "
                f"beta {test.beta}: LLR bounds [{test.lower:+.3f}, {test.upper:+.3f}] -> "
                f"{record}",
                file=sys.stderr,
                flush=True,
            )
            if monitor.shadow is not None:
                print(
                    f"  registered the AIVAT normal SPRT beside it (burn-in {AIVAT_BURN_IN} pairs, "
                    f"{args.aivat_samples} samples, {args.aivat_chance}): "
                    + ("it decides the stop" if args.sprt_aivat else "a shadow"),
                    file=sys.stderr,
                    flush=True,
                )
    if args.resume:
        print(f"  resume: {len(done)} of {2 * args.games} seat-games on disk, "
              f"{len(jobs)} to play", file=sys.stderr, flush=True)
        if not jobs:
            if monitor is not None:
                monitor.save()
            print("  nothing left to play", file=sys.stderr, flush=True)
            raise SystemExit(0)

    env = dict(os.environ)
    env["POKEURAOU_RUST_NODE"] = "0" if args.no_bridge else "1"
    env["PYTHONPATH"] = str(ROOT / "src")
    if args.port_threads is not None:
        if args.port_threads < 1:
            raise SystemExit("--port-threads must be at least 1")
        env["POKEURAOU_PORT_THREADS"] = str(args.port_threads)

    servers: list[subprocess.Popen] = []
    server_logs: list[Path] = []

    def stop_servers() -> None:
        # The server outlives every worker and is ours to end, however the run ended --
        # a leftover one holds 1.5 GB of VRAM and answers the next run's questions with
        # the previous run's models.
        for process in servers:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()

    def launch(arms: dict[str, list[str]], qs: dict[str, str], tag: str, count: int,
               hp_arms: tuple[str, ...] = ()) -> list[str]:
        """`count` Rust inference servers holding `arms` and the Qs `qs`; their addresses (each
        server's first line of stdout)."""
        server_log = out_dir / "logs"
        server_log.mkdir(parents=True, exist_ok=True)
        found: list[str] = []
        for index in range(count):
            # IKA-461: every arm and every Q in the Rust server.
            from pokeuraou.rustnet import server_command

            command = server_command(pool_regulation, arms, qs, out_dir, hp_arms, slots=args.slots)
            log = server_log / f"inference{tag}{index}.log"
            process = subprocess.Popen(  # noqa: S603
                command, env=env, cwd=str(ROOT), stdout=subprocess.PIPE,
                stderr=log.open("w", encoding="utf-8"), text=True,
            )
            servers.append(process)
            server_logs.append(log)
            # The address is the server's first line of stdout, read before any worker
            # starts: a worker that starts first has nothing to connect to, and that
            # failure reads as the run dying for a reason of its own.
            assert process.stdout is not None
            address = process.stdout.readline().strip()
            if not address:
                stop_servers()
                raise SystemExit(f"inference server {tag}{index} exited before naming an address; see {log}")
            found.append(address)
        return found

    # From the first server on, every way out ends the servers: a failed config, an import or an
    # OS error, Ctrl-C, or the run's own end.
    try:
        status = _serve_and_run(args, extra, out_dir, env, launch, server_logs, monitor, jobs)
    finally:
        stop_servers()
    raise SystemExit(status)


def _serve_and_run(  # noqa: PLR0913 - main's state
    args: argparse.Namespace, extra: list[str], out_dir: Path, env: dict[str, str],
    launch: Callable[..., list[str]], server_logs: list[Path], monitor: StopWhenDecided | None,
    jobs: list[int] | None = None,
) -> int:
    """The servers, the Rust workers' config, and the board; its exit status. The caller ends
    the servers however this ends. `jobs` are the seat indices to queue (all of them unless
    resuming)."""
    if jobs is None:
        jobs = list(range(2 * args.games))
    served_at: list[str] = []
    if args.served:
        for name, _model in args.q_model_named:
            if name == "q" and args.q_model is not None:
                raise SystemExit("--q-model-named q collides with --q-model's server arm q")
        arms = {"value": list(args.value)}
        if args.baseline:
            arms["baseline"] = list(args.baseline)
        qs = {name: model for name, model in args.q_model_named}
        if args.q_model is not None:
            qs["q"] = str(args.q_model)
        if args.pool is None or args.device != "cuda":
            raise SystemExit("the inference server is the Rust one: an M-C pool match (--pool) "
                             "on CUDA (IKA-460)")
        served_at = launch(arms, qs, "", args.servers,
                           ("hp-share",) if args.baseline_hp_share else ())
        print(f"  inference: {', '.join(served_at)} (workers hold no model)",
              file=sys.stderr, flush=True)

    # IKA-458 stage 3.7: the workers are `pokeuraou-engine pool-match-worker`. The flags are read
    # once, by tools/pool_match.py, into the config every worker reads. Which worker lands on
    # which server does not affect any answer: requests are never merged.
    if not served_at:
        raise SystemExit("the Rust board worker plays the leaves of the inference servers: pass --served")
    from pokeuraou import rustworker

    config = out_dir / "worker-config.json"
    earlier = config.read_bytes() if args.resume and config.exists() else None
    content_root = (
        Path(args.selection_content_store).resolve()
        if getattr(args, "selection_content_store", None) is not None else None
    )
    flags = [
        sys.executable, str(ROOT / "tools" / "pool_match.py"),
        "--pool", args.pool,
        "--seed", str(args.seed),
        "--games", str(args.games),
        "--games-out", str(out_dir / "games-worker0.jsonl"),
        "--inference", served_at[0], "--inference-arm", "value",
        *(["--baseline-inference-arm", "baseline"] if args.baseline else []),
        *(["--q-arm", "q"] if args.q_model is not None else []),
        *[part for name, _model in args.q_model_named for part in ("--q-arm-named", name, name)],
        *bench_argv(args.hide_bench),
        # Skip pre-seeding during --resume before the worker-config comparison passes, so a
        # rejected resume with a modified pool never writes mismatched files into the old store.
        *(["--selection-content-store", str(content_root)]
          if content_root is not None and not args.resume else []),
        *extra,
        *(["--aivat", "--aivat-samples", str(args.aivat_samples), "--aivat-chance", args.aivat_chance]
          if getattr(args, "aivat", False) else []),
        "--rust-config", str(config),
    ]
    made = subprocess.run(  # noqa: S603
        flags, env=env, cwd=str(ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    if made.returncode != 0:
        raise SystemExit(f"the Rust board worker's config was not written:\n{made.stdout}")
    if earlier is not None and json.loads(earlier) != json.loads(config.read_bytes()):
        # The resumed games must be the games the first run would have played.
        config.with_name("worker-config.resume.json").write_bytes(config.read_bytes())
        config.write_bytes(earlier)
        raise SystemExit(
            "--resume: these flags give another worker config than the run being resumed "
            f"(kept: {config}; this one: worker-config.resume.json). Pass the first run's flags."
        )
    manifest = run_manifest(args, extra)
    if args.resume:
        archived = archive_run_record(out_dir)
        if archived is not None:
            print(f"  the earlier run's {RUN_RECORD} -> {archived.name}",
                  file=sys.stderr, flush=True)
        earlier_manifest = out_dir / runmanifest.MANIFEST
        if earlier_manifest.exists():
            # The worker config check above is the gate; this only reports drift in files.
            for reason in runmanifest.compare_manifests(
                    json.loads(earlier_manifest.read_bytes().decode("utf-8")), manifest):
                print(f"  warning: run.json differs from the run being resumed: {reason}",
                      file=sys.stderr, flush=True)
        archived = archive_manifest(out_dir)
        if archived is not None:
            print(f"  the earlier run's {runmanifest.MANIFEST} -> {archived.name}",
                  file=sys.stderr, flush=True)
    runmanifest.write_manifest(out_dir, manifest)
    print(f"  workers: pokeuraou-engine {rustworker.BOARD_SUBCOMMAND} (config {config})",
          file=sys.stderr, flush=True)
    baseline_server = (extra[extra.index("--baseline-inference") + 1]
                       if "--baseline-inference" in extra else None)

    def build(worker: int, address: str) -> list[str]:
        return rustworker.board_command(
            config, served_at[worker % len(served_at)],
            out_dir / f"games-worker{worker}.jsonl", out_dir / f"worker{worker}.jsonl",
            baseline_inference=baseline_server, queue=address,
            compact=bool(getattr(args, "compact", False)),
        )

    written = LineCounter(out_dir)

    print(
        f"match: {args.workers} workers sharing {len(jobs)} seat-games "
        f"-> {out_dir}\n  seed {args.seed}, device {args.device}",
        file=sys.stderr,
        flush=True,
    )
    # Two seats per game, interleaved, so a straggler cannot strand half of a pair.
    outcome: dict = {}
    status = run_workers(
        jobs, build,
        workers=args.workers, out_dir=out_dir, env=env, cwd=str(ROOT),
        label="match", counts=written, monitor=monitor,
        max_failures=None if args.max_worker_failures < 0 else args.max_worker_failures,
        server_logs=server_logs,
        outcome=outcome,
        poll=getattr(args, "poll", DEFAULT_POLL),
        cancel_on_stop=monitor is not None and not getattr(args, "drain_on_stop", False),
        torn_patterns=GAME_FILES,
    )
    if outcome.get("stoppedForFailures"):
        # Before the SPRT's line, which would otherwise read "ran to --games" (IKA-336).
        print(
            f"  the board STOPPED because a worker failed ({outcome['stoppedForFailures']}): "
            f"its count and its test below are of the games before the stop, not an "
            f"answer -> {out_dir / 'workers.json'}",
            file=sys.stderr,
            flush=True,
        )
    if monitor is not None:
        monitor.save()
        state = monitor.state()
        print(
            f"  SPRT: {state['decision'] or 'no decision'} after {state['pairs']} pairs, "
            f"LLR {state['llr']:+.3f}"
            + ("" if state["stoppedEarly"]
               else " -- stopped by a failed worker, no answer"
               if outcome.get("stoppedForFailures")
               else " -- ran to --games, so the fixed count is the answer")
            + f"\n  {json.dumps(state['counts'])} -> {out_dir / 'sprt.json'}",
            file=sys.stderr,
            flush=True,
        )
        shadow = state.get("aivat")
        if shadow is not None:
            ratio = shadow.get("ratio")
            print(
                f"  AIVAT ({shadow['drive']}): {shadow['decision'] or 'no decision'} after "
                f"{shadow['pairs']} pairs, LLR {shadow['llr']:+.3f}"
                + (f", first decided at pair {shadow['shadowStoppedAtPair']}"
                   if shadow.get("shadowStoppedAtPair") else "")
                + (f", variance ratio {ratio:.3f}" if ratio is not None else ""),
                file=sys.stderr,
                flush=True,
            )
    if content_root is not None:
        try:
            copied = backfill_selection_content(config, args.pool, content_root)
        except Exception as problem:  # noqa: BLE001 - best-effort backfill
            # The games are written either way; the store only misses this board's pairs.
            print(f"  selection content store: NOT filled back: {problem}",
                  file=sys.stderr, flush=True)
        else:
            print(f"  selection content store {content_root}: {copied} new pair(s) from this board",
                  file=sys.stderr, flush=True)
    return status

if __name__ == "__main__":
    main()
