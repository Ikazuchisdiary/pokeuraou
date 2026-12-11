"""Generation with the games in one queue instead of dealt out in blocks.

`generate_parallel.sh` gives every worker a fixed block, so a run ends when the unluckiest
worker does, and the cost is measured rather than supposed: from the real logs, idle cores
were 1.4% of gen2345, 16.4% of gen6, and 10.5% of gen7 once its two dead workers are set
aside, the last worker finishing 28 minutes after the first. Generation 8 was 25%.

The dead workers are the other half. gen7's seeds 7108 and 7112 stopped after 126 and 50
games of 1,098 -- one of them with `the Rust node sent 0 of 64219920 bytes` in its log --
and their remaining blocks died with them, about 2,100 games that nobody noticed were
missing until the files were counted. Here a worker's unplayed games are still in the
queue, and the game it was holding goes back to the front when its socket closes.

What a worker plays is decided by the queue, so what a game *is* must not be. Each game is
seeded from its own number, which makes a run reproducible again -- `--first-game` and
`--games` name exactly the same games every time, whatever the machine does with them --
and makes a retry after a death a retry of the game that was lost.

The driver itself lives in `pokeuraou.workqueue`, shared with `tools/match_queue.py`.

    uv run --group learn python tools/generate_queue.py --out data/selfplay-gen9 \\
        --games 12000 --workers 8 --pool regmc-matchupweb --value data/models/value-all.pt

The bench is hidden in every game; `--hide-bench` is accepted and changes nothing (IKA-460
removed the open game and M-B's roster path, so `--pool` is the only generation).

Everything after `--` goes to the workers untouched, for options this does not name:

    ... --workers 8 -- --rank-leaf
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# IKA-431: OpenBLAS commits a buffer per thread it may run when it loads -- numpy's copy
# and scipy's, about 0.5 GB each on this 16-thread machine, a gigabyte in every process
# that never touches it. Set before numpy loads, and inherited by the workers, servers and
# port nodes this starts. A worker runs on one core and no answer moves (records/IKA-431.md).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import runmanifest  # noqa: E402
from pokeuraou.benchflags import add_bench_flags, bench_argv, require_bench  # noqa: E402
from pokeuraou.workqueue import run_workers  # noqa: E402


def config_command(
    args: argparse.Namespace, inference: str, out_dir: Path, extra: list[str]
) -> list[str]:
    """`tools/selfplay.py`'s command line for this run's flags (it writes the workers' config).
    `--out` places the default selection store, `selection-solved/` beside the games. Without
    `--value` the leaf is the VPQ arm's value head (`--vp-model`)."""
    from pokeuraou import rustworker

    leaf_arm = "value" if args.value else rustworker.SM_VP_ARM
    return [
        sys.executable, str(ROOT / "tools" / "selfplay.py"),
        "--seed", str(args.seed),
        "--limit", str(args.limit),
        "--pool", args.pool,
        *bench_argv(args.hide_bench),
        "--out", str(out_dir / "games-worker0.jsonl"),
        "--inference", inference, "--inference-arm", leaf_arm,
        *(["--q-arm", "q"] if args.q_model else []),
        *(["--vp-arm", rustworker.SM_VP_ARM] if args.vp_model else []),
        *rustworker.sm_argv(args),
        *(["--selection-content-store", str(Path(args.selection_content_store).resolve())]
          if getattr(args, "selection_content_store", None) is not None else []),
        *extra,
    ]


def backfill_selection_content(config: Path, pool_name: str, root: Path) -> int:
    """Phase F-3a: the pairs the workers solved into the run's index store (``store`` and
    ``tag`` of the worker config) copied to the leaf's content store under ``root``; the count
    written. No config, no store (no game ran) or a pool that changed since writes nothing."""
    from pokeuraou.pool import load_pool
    from pokeuraou.poolplay import backfill_content_store

    if not config.exists():
        return 0
    data = json.loads(config.read_bytes().decode("utf-8"))
    # Generation's config holds its store at the top (`rustworker.build_config`); a nested
    # `selection` block is read too, should the layout move there.
    block = data.get("selection") or data
    store, tag = block.get("store"), block.get("tag")
    if not store or not tag:
        return 0
    pool = load_pool(pool_name)
    if data.get("pool", {}).get("sha256") not in (None, pool.sha256):
        print(f"  selection content store: {pool_name} changed since the run's config; "
              "nothing copied", file=sys.stderr)
        return 0
    # The pairs the games were drawn from (`--pair-list`, `--pairs-with`): the rest were never
    # solved, and a wide pool's every pair is millions of files to look for.
    drawn = data.get("pairs")
    pairs = pool.pairs if drawn is None else [(int(a), int(b)) for a, b in drawn]
    return backfill_content_store(pool.reg, pool.teams, Path(store), tag, root, pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="directory for the games")
    ap.add_argument("--games", type=int, required=True, help="games for the whole run")
    ap.add_argument("--first-game", type=int, default=0, help="first game number")
    # Resolved after parsing, because the right number depends on where the leaf
    # lives: 8 when every worker carries one, 24 when they are served.
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1, help="seeds the run, not a worker")
    ap.add_argument("--value", default=None)
    ap.add_argument("--q-model", default=None,
                    help="the Q a q / q-nocover --rank-fill ranks by (IKA-274): the servers "
                    "load it as the Q arm `q` (workers get --q-arm q); unserved, every "
                    "worker loads it (--q-model). Default with --pool: data/models/q-mc6.pt "
                    "when the workers rank by the default Q -- with --rank-leaf after -- and "
                    "no --rank-fill, q-nocover is what M-C generation plays (IKA-338) -- and "
                    "a stop if that file is not there")
    ap.add_argument(
        "--vp-model",
        default=None,
        help="a VPQ net (`vpq.save_vpq`, Milestone 2A-1): the servers load it as the VPQ arm "
        "`vpq` (its policy and its value head). With --sm it ranks and expands M-SM's menus; "
        "without --value its value head is the leaf too.",
    )
    from pokeuraou.rustworker import add_sm_flags

    add_sm_flags(ap)
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    # 24, swept on the board against 48 with the same model on both sides: -1.3 [-3.7,
    # +1.1] at 2.03x the speed, while 16 is -5.6 and 12 is -7.5. Only 24 sits inside the
    # band, so it is a floor rather than a direction, and the doubling it buys is the one
    # thing that has reliably moved the leaf.
    #
    # 2026-09-20, IKA-12: that -1.3 was a failure to reject on 1,696 games. Replayed at
    # 12,000 it is +3.4 +-0.7 for 48, and all four runs ever recorded had that sign; 96
    # over 48 buys nothing (+0.5 +-0.6), so breadth saturates one step above this default.
    # Two things stopped it being a one-line change here, and IKA-66 settled both on
    # 2026-09-22 by building the pools rather than converting between them:
    #
    #   * the +3.4 was measured in the OPEN game, and this flag's runs hide the bench.
    #     Remeasured hidden (`belief_solve`, 12,000 games) it is +3.12 +-0.72, so the
    #     gain is a property of the width and not of the information condition
    #   * width 48 costs GENERATION 2.43x the wall clock -- not the 2.00x a match pays.
    #     Confirmed a fourth time by the pools themselves: 19,800 games at 24 in 6,022s
    #     against 8,400 at 48 in 6,131s, a rate ratio of 2.400
    #
    # So two pools were generated for the same wall clock, each trained alone into a
    # two-seed ensemble, and played at width 24 where the only difference is the leaf.
    # 12,000 games each, the setting firing on 100% of pairs:
    #
    #   48's pool against 24's, EQUAL WALL CLOCK    46.55% +-0.82
    #   48's pool against 24's, EQUAL GAME COUNT    49.41% +-0.82   <- the answer
    #   24's big pool against 24's small one        53.16% +-0.82   = +2.50 a doubling
    #
    # The middle row removes the quantity term by construction, and the gain is gone with
    # it. **Playing strength is not teaching quality**: the payback arithmetic had assumed
    # the +3.12 carried into the games as training data, and nothing had ever measured
    # that. Because the quantity term is structurally absent from that row, the reading
    # does not depend on the operating point -- training on the pool alone or on the
    # cumulative pool cannot change it.
    #
    # 2026-09-23, IKA-73: so the knob was turned the other way, and THAT is where the
    # generation gain was. Width 12 runs 1.889x this default's games per hour (43,999 in
    # 7,084s against 19,800 in 6,022s), and the same three-match design says:
    #
    #   12's pool against 24's, EQUAL GAME COUNT    51.00% +-0.83   <- not worse. better
    #   12's pool against 24's, EQUAL WALL CLOCK    52.83% +-0.83
    #
    # The first row is the one that does not depend on the operating point, and it points
    # the same way as the clock does: a width-12 game is at least as good a training
    # example as a width-24 one, and you get 1.889 of them for the price. Nothing points
    # back, so generation runs at 12.
    #
    # This is the opposite sign to the board, where 12 is about -6 points against 24, and
    # that is the whole lesson of the pair of issues: THE POOL IS NOT THE AGENT. What
    # reads a position well and what teaches a network to read positions are different
    # questions, and this repository had been answering the second with the first.
    #
    # Two things this number is not:
    #
    #   * it is not the agent's width. An agent still searches 24 here and 48 at 45
    #     seconds against a human (+3.12 +-0.72); only the teacher is narrow
    #   * +2.83 is the STEADY STATE, both arms trained on their own pool alone: what a
    #     pool that had always been generated at 12 is worth against one always generated
    #     at 24. ONE generation added to the existing ~83,000 is a much smaller change --
    #     37,401 against 19,800 moves the whole pool by 0.227 doublings rather than 0.918
    #     (about +0.45), and the quality term dilutes with the same share. What does not
    #     depend on the operating point is the DIRECTION: the games are at least as good
    #     one for one, and there are 1.889 times as many. No term points back
    #
    # The old rationale for 24 is dead twice over now. "48 beat 24 by nothing, so take
    # half" was a failure to reject on 1,696 games at +-2.4 (IKA-12 replayed it at
    # +3.42 +-0.73), and 24 was never measured against anything narrower as a TEACHER.
    #
    # Untested below 12. The wall clock has about 2.7 doublings in it before the fixed
    # cost per game dominates, and 12 has taken 0.918 of them.
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument(
        "--served",
        action="store_true",
        help="run the leaf in inference servers instead of in every worker. A generation "
        "worker then holds no torch and no CUDA context -- 224 MB against about 1.7 GB -- "
        "so the worker count stops being a memory question. Measured on matches, which "
        "carry two leaves: 16 workers over 2 servers ran 116.2 games/min against 82.5 for "
        "the best direct configuration. Generation carries one leaf, so the memory saved "
        "is smaller and the contention is the same; it is worth measuring here rather "
        "than assuming the same 1.41x.",
    )
    ap.add_argument(
        "--servers",
        type=int,
        default=2,
        help="inference server processes, workers dealt round robin. Two: first for the "
        "Python server, which serialised the JSON and the buffer views (55.5 games/min through "
        "one against 116.2), and still for the Rust one (IKA-FJ): on an RTX 5070 under WDDM one "
        "process tops out about 13%% below two whatever its slots, and a third adds nothing "
        "(synthetic 7-client load of value and VP requests, the old binary the same).",
    )
    ap.add_argument(
        "--slots",
        type=int,
        default=None,
        help="each server's slots per pool (`inference-server --slots`): the requests it runs "
        "at once. Default: the server's (4)",
    )
    add_bench_flags(ap)
    ap.add_argument("--no-bridge", action="store_true")
    ap.add_argument(
        "--pool",
        required=True,
        help="M-C generation (IKA-81): both seats from this pool (data/pool/<id>.json), "
        "a pair's selection solved with the leaf the first time a worker meets it.",
    )
    ap.add_argument(
        "--selection-content-store",
        type=Path,
        default=None,
        help="Phase F-3a: a root of content-keyed selection solves that outlives the pool (the "
        "leaf in its own subdirectory): its pairs are copied into the run's selection store "
        "before the workers start, and the pairs they solve are copied back after. "
        "Default: none, as before",
    )
    ap.add_argument(
        "--max-worker-failures",
        type=int,
        default=None,
        help="stop once more workers than this have failed (IKA-336); -1 never stops. "
        "Default: a quarter of --workers (6 of 24). A failed worker's games are replayed by "
        "the others and come out byte for byte the same, so the games stay right and only "
        "the run's speed suffers -- up to a quarter, not past it. Every failure is echoed "
        "with its error and written to workers.json as it happens. profile_stages.py "
        "passes 0: a timing run stops at the first.",
    )
    ap.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="after --, options passed to every worker unchanged",
    )
    args = ap.parse_args()
    require_bench(args)
    if not args.served or not (args.value or args.vp_model):
        # IKA-458 stage 3.7: the Rust worker scores its leaves on the inference servers only.
        ap.error("the workers play the leaf of the inference servers: pass --served and --value "
                 "(or --vp-model, whose value head is then the leaf)")
    if args.sm and not args.vp_model:
        ap.error("--sm ranks and expands M-SM's menus by a VPQ arm: pass --vp-model")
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
        # flattens and the CPU is pegged. Direct stays at 8 because a direct worker is
        # 4.0 GB and eight of them did not fit in 31.1.
        args.workers = 24 if getattr(args, "served", False) else 8
    # IKA-336. Not 0, unlike a board or a timing run: an hours-long generation that stops at
    # its first failure idles the machine until somebody looks, and the failure took no game
    # with it (a game is seeded by its number, so whoever replays it writes the same bytes).
    # Past a quarter the failures are the run's condition rather than an accident, and it
    # stops for `queue_restart.py` to resume once the cause is fixed.
    max_failures = (
        max(1, args.workers // 4) if args.max_worker_failures is None
        else None if args.max_worker_failures < 0
        else args.max_worker_failures
    )

    extra = args.rest[1:] if args.rest and args.rest[0] == "--" else args.rest
    # The servers build their encoder from the pool's regulation, and its shipped Q is the default.
    from pokeuraou.pool import find_pool

    pool_regulation = json.loads(find_pool(args.pool).read_bytes().decode("utf-8"))["regulation"]
    if args.q_model is None and not args.sm:
        from pokeuraou import qrank

        # IKA-338: M-C generation ranks its leaf-ranked menus by the default Q unless the
        # tail names another fill. Found here, not in each worker, so that the servers
        # hold it and a missing file stops the run before any worker starts.
        if qrank.tail_wants_default_q(extra):
            q_path = qrank.default_q(pool_regulation)
            if not q_path.exists():
                raise SystemExit(qrank.missing_q(q_path))
            args.q_model = str(q_path)

    print("  selection: solved per pair with the leaf, in each worker", file=sys.stderr)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["POKEURAOU_RUST_NODE"] = "0" if args.no_bridge else "1"
    env["PYTHONPATH"] = str(ROOT / "src")

    servers: list[subprocess.Popen] = []

    def stop_servers() -> None:
        # However the run ended. A leftover server holds VRAM and answers the next run's
        # questions with the previous run's model, so ending it is not conditional on
        # anything having gone well.
        for process in servers:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()

    # From the first server on, every way out ends the servers: a failed config, an import or
    # an OS error, Ctrl-C, or the run's own end.
    try:
        served_at: list[str] = []
        if args.served:
            server_log = out_dir / "logs"
            server_log.mkdir(parents=True, exist_ok=True)
            for index in range(args.servers):
                errors = (server_log / f"inference{index}.log").open("w", encoding="utf-8")
                if args.device != "cuda":
                    raise SystemExit("the inference server is the Rust one and needs CUDA (IKA-460)")
                # IKA-461: the value arm and the Q arm both in the Rust server (and the VPQ arm,
                # Milestone 2B-1).
                from pokeuraou.rustnet import server_command
                from pokeuraou.rustworker import SM_VP_ARM

                command = server_command(
                    pool_regulation,
                    {"value": [args.value]} if args.value else {},
                    {"q": args.q_model} if args.q_model else {},
                    out_dir,
                    vpq_arms={SM_VP_ARM: [args.vp_model]} if args.vp_model else None,
                    slots=args.slots,
                )
                process = subprocess.Popen(  # noqa: S603
                    command, env=env, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=errors, text=True,
                )
                servers.append(process)
                # Read before any worker starts: one that starts first has nothing to connect
                # to, and that failure reads as the run dying for a reason of its own.
                assert process.stdout is not None
                address = process.stdout.readline().strip()
                if not address:
                    stop_servers()
                    raise SystemExit(
                        f"inference server {index} exited before naming an address; see "
                        f"{server_log / f'inference{index}.log'}"
                    )
                served_at.append(address)
            print(f"  inference: {', '.join(served_at)} (workers hold no model)",
                  file=sys.stderr, flush=True)

        # An index is a game. Generation has no seats to keep paired, so this is the simple
        # case of what `match_queue.py` does.
        numbers = range(args.first_game, args.first_game + args.games)

        # IKA-458 stage 3.7: the workers are `pokeuraou-engine selfplay-worker`. The flags are read
        # once, by tools/selfplay.py, into the config every worker reads. Which worker lands on which
        # server changes no answer: requests are never merged.
        from pokeuraou import rustworker

        config = out_dir / "worker-config.json"
        flags = config_command(args, served_at[0], out_dir, extra)
        made = subprocess.run(  # noqa: S603
            [*flags, "--rust-config", str(config)], env=env, cwd=str(ROOT),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
        if made.returncode != 0:
            raise SystemExit(f"the Rust worker's config was not written:\n{made.stdout}")
        print(f"  workers: pokeuraou-engine {rustworker.SUBCOMMAND} (config {config})",
              file=sys.stderr, flush=True)
        # Provenance for `queue_restart.py merge`: pool, seed and model digests.
        runmanifest.write_manifest(out_dir, runmanifest.build_manifest(
            "generation", sys.argv,
            pool=args.pool, seed=args.seed, games=args.games,
            value_models=[args.value] if args.value else ([args.vp_model] if args.vp_model else []),
            q_models={"q": str(args.q_model)} if args.q_model else None,
            extra={"firstGame": args.first_game, "limit": args.limit,
                   "workers": args.workers, "servers": args.servers, "slots": args.slots,
                   "rest": list(extra),
                   **({"vpModel": str(args.vp_model)} if args.vp_model else {}),
                   **({"sm": rustworker.sm_argv(args)} if args.sm else {})},
        ))

        def build(worker: int, address: str) -> list[str]:
            return rustworker.command(
                config, served_at[worker % len(served_at)],
                out_dir / f"games-worker{worker}.jsonl", queue=address,
            )

        def written() -> int:
            return sum(
                1
                for path in out_dir.glob("games-worker*.jsonl")
                for line in path.open(encoding="utf-8")
                if line.strip()
            )

        print(
            f"generation: {args.workers} workers sharing {args.games} games "
            f"({numbers.start}..{numbers.stop - 1}) -> {out_dir}\n"
            f"  run seed {args.seed}, search {args.limit}, "
            f"leaf {args.value or args.vp_model} on {args.device}, "
            f"{'Q ' + Path(args.q_model).name + ', ' if args.q_model else ''}"
            f"{'VPQ ' + Path(args.vp_model).name + ', ' if args.vp_model else ''}"
            f"{'M-SM self-play (' + ' '.join(rustworker.sm_argv(args)[1:]) + '), ' if args.sm else ''}"
            "bench hidden"
            f"\n  worker failures: stop after "
            f"{'none (never)' if max_failures is None else max_failures} "
            f"(IKA-336, -> {out_dir / 'workers.json'})",
            file=sys.stderr,
            flush=True,
        )
        status = run_workers(
            numbers, build,
            workers=args.workers, out_dir=out_dir, env=env, cwd=str(ROOT),
            label="generation", counts=written, max_failures=max_failures,
            server_logs=[out_dir / "logs" / f"inference{i}.log" for i in range(len(servers))],
        )
    finally:
        stop_servers()
    if args.selection_content_store is not None:
        content_root = Path(args.selection_content_store).resolve()
        try:
            copied = backfill_selection_content(
                out_dir / "worker-config.json", args.pool, content_root
            )
        except Exception as problem:  # noqa: BLE001 - best-effort backfill
            # The games are written either way; the store only misses this run's pairs.
            print(f"  selection content store: NOT filled back: {problem}",
                  file=sys.stderr, flush=True)
        else:
            print(f"  selection content store {content_root}: {copied} new "
                  "pair(s) from this run", file=sys.stderr, flush=True)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
