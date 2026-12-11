"""A match between two clocks: the human-play agent on both seats (IKA-333).

    uv run python tools/time_match.py --out data/time/100ms-1s \\
        --arm long:seconds=1 --arm short:seconds=0.1 --pairs 400 --sprt 0 10 --parallel 2
    uv run python tools/time_match.py --out data/time/g16 \\
        --arm g16:seconds=10,levels=16 --arm g8:seconds=10,levels=8 --pairs 200 --sprt 0 10

The game and the conditions are `pokeuraou.timematch`'s (its docstring says how the two
seats read, what is outside the clock and what a pair is). A condition is
``name:key=value,...`` with the keys ``seconds`` (required), ``threads``, ``cores``,
``clock`` (wall|count), ``oracle`` (sall|none|s<W>), ``levels`` (the deepening's guard; 0:
`deepen.MAX_LEVELS` unrecorded), ``width_only``, ``width`` (fixed, in place of the rule),
``selection`` and ``batch`` (the cells a deepening step refines, IKA-467). A key left out is
the human-play default -- what ``tools/play_human.py``
plays with no flag (IKA-343) -- and so are the pool (``--pool``, else ``--regulation``'s
shipped one, by default the registry's default regulation's, Reg M-D), the leaf
(the pool's regulation's shipped one, `shipped.for_regulation`), the search (``search=sm``,
M-SM; on it ``sm_prior=vp`` and so ``sm_root=vp`` where the condition reads a VPQ -- named, or
the regulation's shipped one, Reg M-D's -- else ``sm_prior=q``: `default_search`, written into
the condition so ``settings.json`` records it; ``search=deepen`` is the best-first deepening),
the menus (``q-nocover`` by
that regulation's shipped Q; a match stops without the Q, as a board does, IKA-338), a VPQ
when a condition reads one and the regulation ships one, and the bench belief. **The first --arm is the
tested condition**: the Elo is its, and ``--sprt E0 E1`` tests it (`pokeuraou.sprt`: H1
is "it is worth E1 or more"). ``--pairs`` is the cap.

**The leaf on a server** (IKA-363, IKA-460). ``--served`` starts one inference server (the
Rust one) and every process sends its forward passes there; ``--inference HOST:PORT`` names a
server already running. A process holds no torch and no CUDA context, so the processes are
limited by the CPU and the RAM rather than the card. ``--served`` starts two server processes
(IKA-FJ, ``--servers``): measured on this machine's RTX 5070 under WDDM, one process tops out
about 13% below two whatever its slots (synthetic 7-client load: 2,190 against 2,470 requests
a second, the old binary the same), and a third adds nothing. When the conditions have leaves
or VPQ files of their own, each condition's arms are one server's (``value`` and ``vpq`` on
both) and the Q rides the tested condition's; otherwise the two servers hold the same arms and
the processes are dealt between them. ``--servers 1`` puts every arm on one process (``value``,
``other-value``, ``vpq``, ``other-vpq``, ``q``): less memory, slower. A value arm whose files
are a VPQ arm's trunks bit for bit (a ``-value.pt`` exported from it) rides that arm's graphs.

The pairs are handed out by `workqueue.run_workers` to ``--parallel`` processes, one game at
a time in each. Each process is held to its own share of the logical cores (``--cpu-sets``;
by default the machine split evenly, so ``--parallel 2`` gives each game four physical
cores, what a person's game uses), and the processes it starts inherit it. A process that
fails stops the run (``workers.json``, IKA-336), and so does a process whose memory watch
stopped a move's deepening (``--allow-memory-stops``).
The SPRT reads the pairs in index order, once the queue has resolved them.

A run longer than one sitting is played in pieces: ``--resume`` with the next ``--start``
plays more pairs into the same ``--out`` (the settings must match; the SPRT goes on in pair
order; each piece's ``logs`` and ``workers.json`` are kept as ``logs.<n>``, ``workers.<n>.json``).

Output in ``--out``: ``settings.json`` (everything that decides the games, written before
the first; ``chunks`` lists the pieces), ``games-worker<k>.jsonl`` (`timematch.game_line`),
``transcripts-worker<k>.jsonl`` with ``--transcript`` (one line a game: the game's identity and
reads, and its account for a reader, `timematch.transcript_of`; the games files are the same with or
without it; ``tools/show_game.py --transcript FILE --pair P --which G --out game.html`` shows a game
as one page in Japanese),
``logs/`` (each process echoes its settings at its start), ``sprt.json`` with ``--sprt``,
``summary.json`` at the end (the Elo with its interval, and per condition the seconds against the budget, the
width, the cells and the deepening's steps and depth).

**Closed team sheet** (``--cts``, `pokeuraou.ctsmatch`). Each seat sees only the other
side's six species and reads it through its own belief over a tournament field
(``--cts-prior``; by default the pool's regulation's own under ``data/standings``). The
selection is the K-sheet solve (``--cts-sheets``, ``--cts-selection``), every move a Bayesian
M-SM root over (set world x hidden bench), so every condition reads
``search=sm,sm_prior=vp,sm_root=vp,oracle=none`` (added where left out; anything else is
refused). ``--aivat`` works as in the open game. ``settings.json`` records the prior's sha256,
each game line its seats' belief diagnostics (``cts``), ``summary.json`` their means.

**Open sheet, SP hidden** (``--ots-hidden sp``, `pokeuraou.ots_belief`). As in Pokemon
Champions: each seat sees the other side's whole sheet but its SP (``--ots-hidden nature+sp``
hides the natures too). Each seat reads the SP from the prior's pasted spreads and the game's
Speed and damage evidence (the condition key ``sp_belief=evidence|prior|oracle|neutral``;
``oracle`` is the null control through the same path), on the same seats, worlds, selection
and forced M-SM settings as ``--cts``; the ``--cts-*`` options apply to it as well.
``--spread-pools`` (``--cts-spread-pools``) names the pools the SP prior is read from, so an
honest run plays one half of the paste players and reads its prior from the other half.

**AIVAT** (Phase 2-B, `pokeuraou.luck`). ``--aivat`` plays every game inside the ledger: each
move decision's chance term (the turn's exact weights, reopened once and scored by a reference
leaf on a client of its own) and action term (both seats' mixtures, Q from their own root
matrices), written under each line's ``aivat``. The games are the same games with it on. With
``--sprt`` a normal GSPRT on the corrected pairs runs beside the trinomial test as a shadow and
is recorded under ``sprt.json``'s ``aivat``; ``--sprt-aivat`` lets it decide the stop (the
trinomial test is still recorded, and stays what `tools/promote.py` reads). ``summary.json``
gets the raw and corrected Elo, the variance ratios and the pair-clustered bias z-scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import openmp  # noqa: E402

openmp.quiet_wait()  # before anything loads torch (IKA-360); the processes it starts inherit it

from pokeuraou import analysis, ctsmatch, humanplay, qrank, shipped, timematch  # noqa: E402
from pokeuraou.agent_config import (  # noqa: E402
    Q_FILL,
    SHIPPED_DEFAULT,
    add_model_args,
    add_regulation_args,
    leaf_name,
    memory_watch,
    resolve_pool,
)
from pokeuraou.hidden import DEFAULT_BENCH_DROP, parse_bench_drop  # noqa: E402
from pokeuraou.selfplay import MAX_TURNS  # noqa: E402
from pokeuraou.sprt import AIVAT_BURN_IN, NormalSprt, Sprt, aivat_state, aivat_statistics  # noqa: E402
from pokeuraou.workqueue import DEFAULT_POLL, WorkClient, cut_torn_tails, run_workers  # noqa: E402

GAME_FILES = "games-*worker*.jsonl"
#: Every file a worker appends to: cut of a torn last line after a stop or before a resume.
WRITTEN_FILES = (GAME_FILES, "transcripts-worker*.jsonl", "ctslog-worker*.jsonl")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True,
                    help="a condition, name:key=value,... (twice; the first is tested)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", type=int, required=True, help="pairs to play at most (2 games each)")
    ap.add_argument("--start", type=int, default=0, help="the first pair's index")
    ap.add_argument("--seed", type=int, default=33300)
    ap.add_argument("--sprt", type=float, nargs=2, default=None, metavar=("ELO0", "ELO1"))
    ap.add_argument("--sprt-alpha", type=float, default=0.05)
    ap.add_argument("--sprt-beta", type=float, default=0.05)
    ap.add_argument("--parallel", default="2",
                    help="games at once, one process each (default 2: a person's game shape on "
                    "the wall clock). 'auto': on the count clock (both conditions), one process "
                    "for every `threads` logical cores -- a count-clock game is the same game "
                    "however busy the machine is, so it may fill it; on the wall clock, 2")
    ap.add_argument("--cpu-sets", default=None,
                    help="each process's logical cores, ';' between processes (e.g. 0-7;8-15), "
                    "or none. Default: the machine split evenly when --parallel > 1, else none")
    add_regulation_args(ap)
    add_model_args(
        ap, value_help=f"the leaf. Default: {SHIPPED_DEFAULT}",
        vpq_help="Milestone 2A-1: VPQ files (`vpq.save_vpq`), served as arm 'vpq' beside the "
        "Q and read by a condition with sm_prior=vp (M-SM's expansion by its policy "
        "logits; several: the members' value logits and policy logits both averaged). "
        "With --served it is the tested condition's server's arm 'vpq'; with "
        "--inference that server must hold it as arm 'vpq'")
    ap.add_argument("--other-value", type=Path, nargs="+", default=None,
                    help="IKA-398: the second condition's own leaf (the first --arm reads --value, "
                    "the second this). Served only, and threads=1 in both conditions. With "
                    "--served it is the other condition's server's arm 'value' (with --servers 1, the one "
                    "server's 'other-value')")
    ap.add_argument("--other-inference", default=None, metavar="HOST:PORT",
                    help="a running server holding --other-value as arm 'value' (and "
                    "--other-vpq-model as arm 'vpq')")
    ap.add_argument("--q-inference", default=None, metavar="HOST:PORT",
                    help="a running server holding the Q (--q-model) as arm 'q', asked for the "
                    "menus of both conditions; default: the --inference server")
    ap.add_argument("--other-vpq-model", type=Path, nargs="+", default=None,
                    help="The second condition's own VPQ files (`vpq.save_vpq`), for VPQ-vs-VPQ "
                    "matches. With --served it is the other condition's server's arm 'vpq' "
                    "(with --servers 1, the one server's 'other-vpq')")
    ap.add_argument("--bench-drop", default=DEFAULT_BENCH_DROP)
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--served", action="store_true",
                    help="start the inference servers holding every leaf, VPQ and Q the run "
                    "reads; the processes hold no model (IKA-363)")
    ap.add_argument("--servers", type=int, choices=(1, 2), default=2,
                    help="IKA-FJ: --served's server processes: 2 (one a condition with Q on the "
                    "tested server, or two of the same arms with the processes dealt between them; "
                    "about 13%% more requests a second than one on an RTX 5070 under WDDM) or 1 "
                    "(every arm on one process: less memory). Count-clock games do not depend on "
                    "it; wall-clock timing can differ slightly")
    ap.add_argument("--inference", default=None, metavar="HOST:PORT",
                    help="an inference server already running (its arms value and q must be the "
                    "leaf's and the Q's files); --served starts one")
    ap.add_argument("--adjudicate", type=float, nargs=2, default=None,
                    metavar=("FIRST_TURN", "THRESHOLD"),
                    help="IKA-384: stop a game as decided when the mean of a turn's two reads' values "
                    "is THRESHOLD or more from 1/2 (from turn FIRST_TURN on), the side of 1/2 "
                    "giving the result. 3 0.45 stopped 94%% of 3,118 recorded games early, 1.6%% of "
                    "those on the wrong side (records/IKA-384.md). Default: every game is played "
                    "to its end")
    ap.add_argument("--transcript", action="store_true",
                    help="also write each game's account for a reader to transcripts-worker<k>.jsonl "
                    "(the positions, both sides' choices, the port's account of each turn, the "
                    "reads; `tools/show_game.py --transcript` shows it). The games, their lines "
                    "and the games files are the same with it on. Default: off")
    ap.add_argument("--save-match-dir", type=Path, default=None, metavar="DIR",
                    help="also save each game as a pokeuraou-match-v2 kifu in DIR (one file a game: "
                    "both seats' values and mixtures, the positions, the port's account of each "
                    "turn, the AIVAT terms with --aivat; the kifu viewer opens it). Collects the "
                    "transcript's account as --transcript does; the games are the same")
    ap.add_argument("--aivat", action="store_true",
                    help="Phase 2-B: compute each game's AIVAT terms (chance and action, "
                    "`pokeuraou.luck`) into its line's `aivat`, and with --sprt run the normal "
                    "GSPRT on the corrected pairs as a shadow (sprt.json's `aivat`). The games "
                    "are the same with it on. Default: off")
    ap.add_argument("--sprt-aivat", action="store_true",
                    help="with --sprt (implies --aivat): the normal GSPRT on the corrected pairs "
                    "decides the stop; the trinomial test is still recorded and stays the gate "
                    "`tools/promote.py` reads")
    ap.add_argument("--aivat-leaf", choices=("tested", "other"), default="tested",
                    help="the reference leaf that scores the chance term: the tested condition's "
                    "(--value) or, with --other-value, the other's (default: %(default)s)")
    ap.add_argument("--aivat-detail", action="store_true",
                    help="with --aivat: each line's `aivat` also holds its per-decision rows")
    ap.add_argument("--max-rss-gb", type=float, default=analysis.Limits.rss_gb)
    ap.add_argument("--min-free-gb", type=float, default=analysis.Limits.free_gb)
    ap.add_argument("--max-gpu-gb", type=float, default=analysis.Limits.gpu_gb)
    ap.add_argument("--allow-memory-stops", action="store_true",
                    help="go on after the memory watch stopped a move's deepening (by default a "
                    "process whose pair had one fails, and the run stops: that move was not the "
                    "condition's)")
    ap.add_argument("--poll", type=float, default=DEFAULT_POLL,
                    help="seconds between the SPRT's looks (default %(default)s; the games files "
                    "are read incrementally)")
    ap.add_argument("--drain-on-stop", action="store_true",
                    help="when the SPRT decides, let the pairs in flight finish and be written. "
                    "Default: their processes are ended at once (the test decided on the pairs "
                    "before them in order, so the answer is the same); a torn last line is cut "
                    "off and kept as .torn")
    ap.add_argument("--port-threads", type=humanplay.thread_count, default=None,
                    help="the port's cell threads in every read, whatever the conditions' threads "
                    "(node-time runs only: their games do not depend on it; IKA-362): a count, "
                    "physical or all")
    ap.add_argument("--resume", action="store_true",
                    help="play more pairs in a run's --out: the same settings (bar the pairs, the "
                    "processes and the checkout's head), the SPRT going on from the pairs in, in "
                    "order. Pairs already in are not played again")
    ap.add_argument("--selection-pool", action="store_true",
                    help="a selection reading's cells on one worker process per logical core "
                    "(selection_deep.LazyPoolReader), as play_human reads them. Needs a server. "
                    "Default: off (the cells read in each game's process)")
    ap.add_argument("--single-game", action="store_true",
                    help="play only game 0 of each pair (a showcase game; the selection is "
                    "solved once)")
    ap.add_argument("--starts", type=Path, default=None,
                    help="IKA-423: begin each pair at a recorded position, in place of the "
                    "selection: pair N is line N of this file (`tools/targeted_positions.py` "
                    "writes it). The pool is not drawn from; the two games of a pair differ "
                    "only in which seat reads under which condition. Default: off")
    ap.add_argument("--probe", action="store_true",
                    help="IKA-423, with --starts: play only each start's first move decision "
                    "and write both seats' reads (the answer's most played move, its "
                    "probability, the value, the stage), in place of a result. "
                    "`tools/targeted_positions.py select` reads them. Default: off")
    ap.add_argument("--cts", action="store_true",
                    help="closed team sheet: each seat sees only the other's six species and "
                    "reads it through its own belief (pokeuraou.ctsmatch). Default: open sheet")
    ap.add_argument("--ots-hidden", choices=("sp", "nature+sp"), default=None,
                    help="open team sheet with the SP hidden (sp: the nature shown, as in Pokemon "
                    "Champions) or the nature and SP hidden (nature+sp): each seat reads the other "
                    "side's through pokeuraou.ots_belief (the condition key sp_belief=). The "
                    "--cts-* options apply to it too. Default: off (the open sheet, all shown)")
    ap.add_argument("--cts-prior", type=Path, default=None,
                    help="with --cts: the tournament field the beliefs are read from (a Limitless "
                    "cache directory or a Reportworm-shaped file). Default: the pool's "
                    "regulation's own under data/standings; refused when there is none")
    ap.add_argument("--cts-sheets", type=int, default=None,
                    help=f"with --cts: opposing sheets of the selection solve, and the most set "
                    f"worlds of a decision before the hidden bench (default {ctsmatch.DEFAULT_SHEETS})")
    ap.add_argument("--cts-particles", type=int, default=None,
                    help=f"with --cts: candidate sets kept per opposing species "
                    f"(default {ctsmatch.DEFAULT_PARTICLES})")
    ap.add_argument("--cts-spread-pools", "--spread-pools", dest="cts_spread_pools", nargs="*",
                    default=None,
                    help="with --cts or --ots-hidden: the pools (names under data/pool, or "
                    "paths) the prior's spreads are read from, in place of the regulation's "
                    "(configs/shipped.json pool, expandedPool, spreadPools); none: every spread "
                    "neutral. Per arm, the "
                    "cts_belief knob nosp does the same. Default: the regulation's")
    ap.add_argument("--cts-exclude-pool", action="store_true",
                    help="with --cts: leave out of the prior every field team whose six (species, "
                    "item, ability) copy a team of the match pool (ctsmatch.without_teams): an "
                    "honest held-out prior for an evaluation pool drawn from the same field. Play "
                    "(play_human, ranked_entry) keeps the full prior. Default: off")
    ap.add_argument("--cts-log", "--belief-log", dest="cts_log", action="store_true",
                    help="with --cts or --ots-hidden: also write each game's seat log (every observation and "
                    "world read, ctsmatch.CtsLog) to ctslog-worker<k>.jsonl, which "
                    "tools/belief_replay.py replays under any belief. The games are the same")
    ap.add_argument("--cts-selection", choices=ctsmatch.SELECTION_STAGES, default=None,
                    help="with --cts: the K-sheet selection's stage: sm (an M-SM rectangle on the "
                    "VPQ, the ranked screen's; default) or d1 (the leaf alone)")
    # A worker's own.
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--address", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--cpus", default="", help=argparse.SUPPRESS)
    # IKA-FJ: the other condition's arms on --other-inference ('value' / 'vpq' on a server a
    # person started; the --served server's names when the driver started it).
    ap.add_argument("--other-arm", default="value", help=argparse.SUPPRESS)
    ap.add_argument("--other-vpq-arm", default="vpq", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.cts and args.ots_hidden:
        ap.error("--cts and --ots-hidden are two sheets: give one")
    if args.ots_hidden and any("cts_belief=" in spec.replace("-", "_") for spec in args.arm):
        ap.error("cts_belief= is a --cts condition's: --ots-hidden reads sp_belief=")
    if not args.ots_hidden and any("sp_belief=" in spec.replace("-", "_") for spec in args.arm):
        ap.error("sp_belief= is an --ots-hidden condition's")
    if args.cts or args.ots_hidden:
        flag = "--cts" if args.cts else "--ots-hidden"
        if args.starts is not None or args.probe:
            ap.error(f"{flag} begins at team preview: no --starts / --probe")
        if args.selection_pool:
            ap.error(f"{flag} solves its selection in the port: no --selection-pool")
        try:
            args.arm = [ctsmatch.arm_spec(spec) for spec in args.arm]
            for spec in args.arm:
                timematch.parse_condition(spec)  # a bad sp_belief= / cts_belief= stops here
        except ValueError as problem:
            ap.error(str(problem))
        if args.cts_sheets is None:
            args.cts_sheets = ctsmatch.DEFAULT_SHEETS
        if args.cts_particles is None:
            args.cts_particles = ctsmatch.DEFAULT_PARTICLES
        if args.cts_selection is None:
            args.cts_selection = "sm"
        if args.cts_sheets < 1 or args.cts_particles < 1:
            ap.error("--cts-sheets and --cts-particles are 1 or more")
    elif any(v is not None for v in (args.cts_prior, args.cts_sheets, args.cts_particles,
                                     args.cts_selection, args.cts_spread_pools)) \
            or args.cts_exclude_pool or args.cts_log:
        ap.error("--cts-prior / --cts-sheets / --cts-particles / --cts-selection / "
                 "--cts-spread-pools / --cts-exclude-pool / --cts-log are --cts's or --ots-hidden's")
    elif any("cts_belief=" in spec.replace("-", "_") for spec in args.arm):
        ap.error("cts_belief= is a --cts condition's")
    args.parallel = resolve_parallel(args.parallel, args.arm)
    args.pool = resolve_pool(args.pool, args.regulation)
    if args.sprt_aivat:
        from pokeuraou import sprt

        try:
            sprt.validate_aivat_flags(
                "time_match",
                aivat=True,
                sprt_aivat=True,
                registered=args.sprt is not None,
            )
        except ValueError as err:
            ap.error(str(err))
        args.aivat = True
    if args.aivat_leaf == "other" and args.other_value is None:
        ap.error("--aivat-leaf other names the --other-value leaf: give --other-value")
    if args.aivat_detail and not args.aivat:
        ap.error("--aivat-detail is --aivat's")
    if args.aivat and args.probe:
        ap.error("--probe plays no turn: nothing for --aivat to correct")
    return args


def reads_seats(args: argparse.Namespace) -> bool:
    """Whether each seat reads the other side through a `ctsmatch.CtsSeat`: a closed sheet
    (``--cts``) or an open one with the SP hidden (``--ots-hidden``)."""
    return bool(getattr(args, "cts", False) or getattr(args, "ots_hidden", None))


def cts_settings(args: argparse.Namespace) -> tuple[ctsmatch.CtsSettings, dict]:
    """The run's CTS (or hidden-SP) settings, the prior loaded, and what ``settings.json``
    says of them (``otsHidden`` in place of ``cts`` for an open sheet with the SP hidden)."""
    from pokeuraou.pool import find_pool
    from pokeuraou.regulation import load_regulation

    exclude = None
    if getattr(args, "cts_exclude_pool", False):
        from pokeuraou.pool import load_pool

        exclude = load_pool(find_pool(args.pool)).teams
    try:
        prior, about = ctsmatch.load_prior(load_regulation(pool_regulation(args.pool)), args.cts_prior,
                                           pool_file=find_pool(args.pool), exclude=exclude,
                                           spread_pools=getattr(args, "cts_spread_pools", None))
    except (FileNotFoundError, ValueError) as problem:
        raise SystemExit(f"--cts: {problem}") from problem
    log = bool(getattr(args, "cts_log", False))
    ots = getattr(args, "ots_hidden", None)
    return (
        ctsmatch.CtsSettings(prior=prior, sheets=args.cts_sheets, particles=args.cts_particles,
                             selection=args.cts_selection, log=log, ots=ots),
        {**({"otsHidden": ots} if ots else {"cts": True}), "ctsPrior": about, "ctsSheets": args.cts_sheets,
         "ctsParticles": args.cts_particles, "ctsSelection": args.cts_selection,
         **({"ctsExcludePool": True} if exclude is not None else {}),
         **({"ctsLog": True} if log else {})},
    )


def aivat_leaf(args: argparse.Namespace, values: list[Path]) -> tuple[list[Path], str]:
    """The reference leaf's files and name (``--aivat-leaf``)."""
    files_ = values if args.aivat_leaf == "tested" else other_files(args)
    assert files_ is not None
    return files_, leaf_name(files_)


def aivat_settings(args: argparse.Namespace, values: list[Path]) -> dict:
    """What the AIVAT terms and their test depend on: in ``settings.json``, so a resume
    that turns it on, off or to another leaf is refused."""
    files_, name = aivat_leaf(args, values)
    return {
        "leaf": args.aivat_leaf, "leafName": name, "leafFiles": [str(f) for f in files_],
        "drive": "aivat" if args.sprt_aivat else "shadow", "detail": bool(args.aivat_detail),
        "burnIn": AIVAT_BURN_IN, "qSource": "search", "samples": "exact",
    }


def normal_test(args: argparse.Namespace, values: list[Path]) -> NormalSprt | None:
    """The normal GSPRT on the corrected pairs, registered from ``--sprt`` (None without
    --aivat or --sprt)."""
    if not args.aivat or args.sprt is None:
        return None
    _files, name = aivat_leaf(args, values)
    return NormalSprt(args.sprt[0], args.sprt[1], alpha=args.sprt_alpha, beta=args.sprt_beta,
                      burn=AIVAT_BURN_IN, reference_leaf=name, q_source="search", samples="exact")


def resolve_parallel(value: str, arms: list[str]) -> int:
    """``--parallel``: a count, or 'auto' (the machine's logical cores over the conditions'
    threads when both read on the count clock, else 2)."""
    if value != "auto":
        try:
            count = int(value)
        except ValueError:
            raise SystemExit(f"--parallel: a count or 'auto', not {value!r}") from None
        if count < 1:
            raise SystemExit("--parallel must be at least 1")
        return count
    try:
        parsed = [timematch.parse_condition(spec) for spec in arms]
    except ValueError as problem:
        raise SystemExit(f"--arm: {problem}") from problem
    if not parsed or any(c.clock != "count" for c in parsed):
        return 2
    return max(1, (os.cpu_count() or 1) // max(c.threads for c in parsed))


def conditions(args: argparse.Namespace) -> tuple[timematch.Condition, timematch.Condition]:
    if args.port_threads is not None and "wall" in (
        timematch.parse_condition(spec).clock for spec in args.arm
    ):
        raise SystemExit("--port-threads is for node-time conditions: on the wall clock it is the agent")
    if len(args.arm) != 2:
        raise SystemExit(f"--arm twice: the tested condition, then the other ({len(args.arm)} given)")
    try:
        tested, other = (timematch.parse_condition(spec) for spec in args.arm)
    except ValueError as problem:
        raise SystemExit(f"--arm: {problem}") from problem
    if tested.name == other.name:
        raise SystemExit("the two conditions need different names")
    if (getattr(args, "selection_pool", False)
            and (getattr(args, "other_value", None) is not None
                 or getattr(args, "other_vpq_model", None) is not None)
            and other.selection is not None):
        # Phase S3: the pool's workers read one leaf/VPQ, the tested condition's (--inference).
        raise SystemExit(
            "--selection-pool reads every cell on the tested condition's leaf/VPQ (--inference): "
            "the other condition's selection= reads its own --other-value / --other-vpq-model. "
            "Drop --selection-pool (each game's process then reads the other's cells on its own)")
    if getattr(args, "vpq_model", None) is None or getattr(args, "other_vpq_model", None) is None:
        from pokeuraou import selection_deep

        for c, has_vpq in (
            (tested, getattr(args, "vpq_model", None) is not None),
            (other, getattr(args, "other_vpq_model", None) is not None
             or getattr(args, "vpq_model", None) is not None),
        ):
            if (not has_vpq and c.selection is not None
                    and selection_deep.parse_reading(c.selection).stage == "sm"):
                raise SystemExit(f"{c.name}: selection=stage=sm needs --vpq-model")
    if args.probe and args.starts is None:
        raise SystemExit("--probe reads the first move of a start: it needs --starts")
    if args.starts is not None:
        if not args.starts.exists():
            raise SystemExit(f"--starts {args.starts} does not exist")
        n = sum(1 for raw in args.starts.read_bytes().splitlines() if raw.strip())
        if args.start + args.pairs > n:
            raise SystemExit(f"--starts holds {n} positions: pairs {args.start}.."
                             f"{args.start + args.pairs - 1} go past them")
        if args.single_game:
            raise SystemExit("--starts plays both games of a pair (the seats swap)")
    for c in (tested, other):
        priced = (humanplay.Agent.form, c.price_cores) in humanplay.COSTS
        if c.clock == "count" and not c.width_only and not priced:
            raise SystemExit(f"{c.name}: the count clock has prices for 1 core only (deepen.COSTS)")
    return tested, other


def needs_q(args: argparse.Namespace) -> bool:
    """Whether either condition's games ask the Q (`timematch.Condition.uses_q`). Neither does
    when both read M-SM with the vp prior and ``sm_root=vp`` (and no depth-1 selection
    reading): the servers then hold no Q arm and no process asks for one."""
    return any(timematch.parse_condition(spec).uses_q for spec in args.arm)


def pool_regulation(pool: str) -> str:
    """The pool's format id, read from its file (no roster check)."""
    from pokeuraou.pool import find_pool

    return str(json.loads(find_pool(pool).read_bytes().decode("utf-8"))["regulation"])


def shipped_models(args: argparse.Namespace) -> dict:
    """The shipped models of the pool's regulation: what --value, --q-model and --vpq-model
    default to. Never another regulation's (`shipped.for_regulation` raises instead)."""
    return shipped.for_regulation(pool_regulation(args.pool))


def reads_vp(condition: timematch.Condition) -> bool:
    """Whether the condition's games read a VPQ arm: M-SM with the vp prior, or a
    ``stage=sm`` selection reading."""
    from pokeuraou import engine_deepen, selection_deep

    search = engine_deepen.SEARCH if condition.search is None else condition.search
    prior = engine_deepen.SM_PRIOR if condition.sm_prior is None else condition.sm_prior
    if search == "sm" and prior == "vp":
        return True
    return (condition.selection is not None
            and selection_deep.parse_reading(condition.selection).stage == selection_deep.SM_STAGE)


def shipped_vpq(args: argparse.Namespace) -> list[Path] | None:
    """The pool's regulation's shipped VPQ files when it ships one and every file is here
    (None: none; an unlisted regulation ships none -- `files` says what is wrong)."""
    from pokeuraou.regulation import repo_root

    try:
        own = shipped_models(args).get("vpq")
    except (KeyError, FileNotFoundError):
        return None
    paths = [repo_root() / p for p in own or ()]
    return paths if paths and all(p.exists() for p in paths) else None


def default_search(args: argparse.Namespace) -> None:
    """Each condition's unnamed search, made explicit in its spec (in place, before
    `default_vpq` and `conditions` read it), as a person's game resolves it
    (`agent_config.resolve_search`): ``search=sm`` (`engine_deepen.SEARCH`), and on M-SM an
    unnamed prior is ``vp`` when the condition reads a VPQ (``--vpq-model``, the regulation's
    shipped one, or for the other condition ``--other-vpq-model``), else ``q``. Written into
    the spec, the condition's ``settings.json`` names it, so a run from before this default
    (``search`` null, the deepening) is not resumed on another search."""
    from pokeuraou import engine_deepen

    tested_vpq = getattr(args, "vpq_model", None) is not None or shipped_vpq(args) is not None
    other_vpq = tested_vpq or getattr(args, "other_vpq_model", None) is not None
    out: list[str] = []
    for k, spec in enumerate(args.arm):
        try:
            condition = timematch.parse_condition(spec)
        except ValueError:
            out.append(spec)  # `conditions` says what is wrong
            continue
        extra: list[str] = []
        search = condition.search
        if search is None:
            search = engine_deepen.SEARCH
            extra.append(f"search={search}")
        if search == "sm" and condition.sm_prior is None:
            extra.append("sm_prior=" + ("vp" if (tested_vpq if k == 0 else other_vpq) else "q"))
        out.append(spec + "".join(f",{e}" for e in extra))
    args.arm = out


def default_vpq(args: argparse.Namespace) -> None:
    """``--vpq-model`` left off while a condition that reads it reads a VPQ: the pool's
    regulation's shipped VPQ, when it ships one (set in place, before `conditions` checks it).
    The other condition reads ``--vpq-model`` only without ``--other-vpq-model``."""
    if getattr(args, "vpq_model", None) is not None:
        return
    try:
        parsed = [timematch.parse_condition(spec) for spec in args.arm]
    except ValueError:
        return  # `conditions` says what is wrong
    readers = parsed[:1] if getattr(args, "other_vpq_model", None) is not None else parsed
    if not any(reads_vp(c) for c in readers):
        return
    from pokeuraou.regulation import repo_root

    own = shipped_models(args).get("vpq")
    if own:
        args.vpq_model = [repo_root() / p for p in own]


def files(args: argparse.Namespace) -> tuple[list[Path], Path | None]:
    """The leaf's files and the Q's (None: no condition asks a Q, `needs_q`). Left off, each
    is the pool's regulation's shipped one (`shipped_models`)."""
    from pokeuraou.regulation import repo_root

    values = args.value
    q_path = args.q_model if needs_q(args) else None
    if values is None or (needs_q(args) and q_path is None):
        own = shipped_models(args)
        if values is None:
            values = [repo_root() / p for p in own["value"]]
        if needs_q(args) and q_path is None:
            q_path = repo_root() / own["q"]
    missing = [str(p) for p in [*values, *([q_path] if q_path is not None else [])]
               if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)} (--value / --q-model name them)")
    return [Path(v) for v in values], None if q_path is None else Path(q_path)


def other_files(args: argparse.Namespace) -> list[Path] | None:
    """The second condition's leaf files (``--other-value``), or None: the same leaf."""
    if args.other_value is None:
        return None
    missing = [str(p) for p in args.other_value if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)} (--other-value)")
    if not (args.served or (args.inference and args.other_inference)):
        raise SystemExit("--other-value needs the leaves on servers: --served, or --inference "
                         "with --other-inference")
    return [Path(v) for v in args.other_value]


def other_vpq_files(args: argparse.Namespace) -> list[Path] | None:
    """The second condition's VPQ files (``--other-vpq-model``), or None: shared --vpq-model."""
    if getattr(args, "other_vpq_model", None) is None:
        return None
    missing = [str(p) for p in args.other_vpq_model if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)} (--other-vpq-model)")
    if not (args.served or (args.inference and args.other_inference)):
        raise SystemExit("--other-vpq-model needs servers: --served, or --inference "
                         "with --other-inference")
    return [Path(v) for v in args.other_vpq_model]


#: IKA-FJ: the other condition's arms when ``--servers 1`` puts every arm on one server.
OTHER_ARM = "other-value"
OTHER_VPQ_ARM = "other-vpq"
#: The most slots a pool of one server holds: a 2-net VPQ-Base value slot and its VP slot are
#: about 0.56 GB together with fork-join (`infer_gpu`), so 8 is about 5 GB of the card.
MAX_SERVED_SLOTS = 8


def served_arms(args: argparse.Namespace, values: list[Path]) -> tuple[dict, dict]:
    """(value arms, VPQ arms) of every arm the run reads, as one server holds them: the tested
    leaf ``value``, the other condition's ``other-value`` (``--other-value``), the VPQ arms
    ``vpq`` (``--vpq-model``) and ``other-vpq`` (``--other-vpq-model``). The Q is arm ``q``."""
    arms: dict[str, list[Path]] = {"value": list(values)}
    other_values = other_files(args)
    if other_values is not None:
        arms[OTHER_ARM] = other_values
    vpq_arms: dict[str, list[Path]] = {}
    if args.vpq_model is not None:
        vpq_arms["vpq"] = [Path(f) for f in args.vpq_model]
    other_vpqs = other_vpq_files(args)
    if other_vpqs is not None:
        vpq_arms[OTHER_VPQ_ARM] = other_vpqs
    return arms, vpq_arms


def _condition_in_flight(condition: object) -> int:
    """Concurrent inference requests one process can keep in flight for ``condition``."""
    from pokeuraou import engine_deepen

    trees = int(getattr(condition, "sm_trees", None) or engine_deepen.SM_TREES)
    raw_lanes = getattr(condition, "sm_lanes", None)
    lanes = (0 if trees > 1 else engine_deepen.SM_LANES) if raw_lanes is None else int(raw_lanes)
    base = max(1, lanes, trees)
    raw_async = getattr(condition, "sm_async_oracle", None)
    async_on = engine_deepen.SM_ASYNC_ORACLE if raw_async is None else raw_async
    extra = 1 if async_on else 0
    return base + extra


def served_slots(args: argparse.Namespace, share: float = 1.0, *,
                 conditions: tuple[object, ...] = ()) -> int:
    """Each pool's slots on a --served server that gets ``share`` of the processes' requests:
    the requests that can be in flight there at once. A plain process asks one thing at a time,
    while multi-lane / root-parallel / async-oracle conditions keep several requests in flight
    per process; capped per server share to fit a 12 GB card."""
    cap = max(2, math.ceil(MAX_SERVED_SLOTS * share))
    if args.selection_pool:
        return cap
    per_process = max((_condition_in_flight(c) for c in conditions), default=1)
    needed = math.ceil(args.parallel * share * per_process)
    return max(2, min(cap, needed))


def served_plan(args: argparse.Namespace, values: list[Path], *,
                with_q: bool = True, conditions: tuple[object, ...] = ()) -> tuple[list[dict], str]:
    """The --served servers (each its value arms, VPQ arms, whether it holds the Q, its slots and
    its log's name) and how the processes use them: ``one`` (every arm on one server), ``split``
    (one server a condition: the tested's with the Q, the other's arms named ``value`` / ``vpq``
    as on a server a person started) or ``dealt`` (two servers of the same arms, process k on
    server k % 2). ``with_q`` False: no server holds the Q (no condition asks it)."""
    arms, vpq_arms = served_arms(args, values)
    if args.servers == 1 or args.parallel == 1:
        return [{"arms": arms, "vpq": vpq_arms, "q": with_q,
                 "slots": served_slots(args, conditions=conditions),
                 "log": "inference.log"}], "one"
    if OTHER_ARM in arms or OTHER_VPQ_ARM in vpq_arms:
        # Each server is asked by every process, for its condition's moves: about half of them
        # at once (7 processes: 4 slots, waits of 0.00 ms a request; 5 cost 1.1 GB more peak).
        slots = served_slots(args, 0.5, conditions=conditions)
        tested = {"arms": {"value": arms["value"]},
                  "vpq": {"vpq": vpq_arms["vpq"]} if "vpq" in vpq_arms else {},
                  "q": with_q, "slots": slots, "log": "inference.log"}
        other = {"arms": {"value": arms[OTHER_ARM]} if OTHER_ARM in arms else {},
                 "vpq": {"vpq": vpq_arms[OTHER_VPQ_ARM]} if OTHER_VPQ_ARM in vpq_arms else {},
                 "q": False, "slots": slots, "log": "inference-other.log"}
        return [tested, other], "split"
    return [{"arms": arms, "vpq": vpq_arms, "q": with_q,
             "slots": served_slots(args, 0.5, conditions=conditions),
             "log": f"inference{'' if k == 0 else '-1'}.log"} for k in range(2)], "dealt"


def server_shared(address: str) -> dict:
    """The arms riding another arm's graphs on the server at ``address`` (its ``describe``)."""
    import socket

    host, _, port = address.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=30) as sock:
            stream = sock.makefile("rwb")
            stream.write(b'{"op": "describe"}\n')
            stream.flush()
            return dict(json.loads(stream.readline()).get("shared") or {})
    except (OSError, ValueError):
        return {}


def cpu_sets(spec: str | None, parallel: int) -> list[list[int]]:
    if spec is None:
        if parallel <= 1:
            return [[] for _ in range(parallel)]
        logical = os.cpu_count() or 1
        share = logical // parallel
        if share < 1:
            raise SystemExit(f"{parallel} processes do not fit on {logical} logical cores")
        return [list(range(k * share, (k + 1) * share)) for k in range(parallel)]
    if spec == "none":
        return [[] for _ in range(parallel)]
    sets = []
    for part in spec.split(";"):
        cores: list[int] = []
        for item in part.split(","):
            lo, _, hi = item.partition("-")
            cores.extend(range(int(lo), int(hi or lo) + 1))
        sets.append(cores)
    if len(sets) != parallel:
        raise SystemExit(f"--cpu-sets names {len(sets)} sets for {parallel} processes")
    return sets


def settings(args: argparse.Namespace, tested, other, values, q_path) -> dict:  # noqa: ANN001
    import hashlib

    from pokeuraou.pool import find_pool

    try:
        head = subprocess.run(  # noqa: S603
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        head = ""
    pool_path = find_pool(args.pool)
    return {
        "tool": "time_match",
        "head": head,
        "tested": tested.to_json(),
        "other": other.to_json(),
        "leaf": [str(v) for v in values],
        "leafName": leaf_name(values),
        **({"otherLeaf": [str(v) for v in other_files(args)]} if args.other_value else {}),
        "rankFill": Q_FILL if q_path is not None else "vp",
        "qModel": None if q_path is None else str(q_path),
        **({"vpqModel": [str(f) for f in args.vpq_model]}
           if getattr(args, "vpq_model", None) is not None else {}),
        **({"otherVpqModel": [str(f) for f in other_vpq_files(args)]}
           if getattr(args, "other_vpq_model", None) is not None else {}),
        "benchDrop": args.bench_drop,
        "pool": {"id": args.pool, "sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest()},
        "seed": args.seed,
        "pairs": [args.start, args.start + args.pairs],
        "maxTurns": args.max_turns,
        "parallel": args.parallel,
        "cpuSets": cpu_sets(args.cpu_sets, args.parallel),
        "sprt": None if args.sprt is None else {
            "elo0": args.sprt[0], "elo1": args.sprt[1], "alpha": args.sprt_alpha,
            "beta": args.sprt_beta,
        },
        "limits": {"rssGb": args.max_rss_gb, "freeGb": args.min_free_gb, "gpuGb": args.max_gpu_gb},
        # IKA-363: where the forward passes ran, and whether the server merged them.
        "served": bool(args.served or args.inference),
        # Closed team sheet: only when set, so an open run keeps its settings.
        **(cts_settings(args)[1] if reads_seats(args) else {}),
        # IKA-384: only when set, so a run without them keeps its settings.
        **({"adjudicate": [int(args.adjudicate[0]), args.adjudicate[1]]}
           if args.adjudicate is not None else {}),
        **({"transcript": True} if (args.transcript or args.save_match_dir is not None) else {}),
        # Phase 2-B: only when set, so a run without it keeps its settings.
        **({"aivat": aivat_settings(args, values)} if args.aivat else {}),
        **({"selectionPool": True} if args.selection_pool else {}),
        **({"singleGame": True} if args.single_game else {}),
        **({"starts": {"path": str(args.starts),
                       "sha256": hashlib.sha256(args.starts.read_bytes()).hexdigest()},
            "probe": args.probe} if args.starts is not None else {}),
    }


# ----------------------------------------------------------------------------- the worker


def worker(args: argparse.Namespace) -> None:
    import numpy as np

    default_search(args)
    default_vpq(args)

    from pokeuraou.damage import register_mega_stones
    from pokeuraou.pool import draw_pair, load_pool

    if args.cpus:
        import psutil

        psutil.Process().cpu_affinity([int(c) for c in args.cpus.split(",")])
    tested, other = conditions(args)
    values, q_path = files(args)
    other_values = other_files(args)
    other_vpqs = other_vpq_files(args)
    parse_bench_drop(args.bench_drop)
    pool = load_pool(args.pool)
    reg = pool.reg
    register_mega_stones(reg)
    threads = max(tested.threads, other.threads)
    timematch.PORT_THREADS = args.port_threads
    if not args.inference:
        raise SystemExit("a leaf is the inference server's (IKA-460): --served or --inference")
    # IKA-363: the leaf and the Q on the server; no torch here.
    evaluate, encoder = humanplay.served_leaf(
        reg, args.inference, values, q_path=None if args.q_inference else q_path)
    if args.q_inference and q_path is not None:
        qrank.install(humanplay.served_q(args.q_inference, q_path, encoder))
    tested_vpq = other_vpq = None
    if other_vpqs is not None:
        from pokeuraou import vpq

        if args.vpq_model is not None:
            tested_vpq = vpq.RemoteVP(args.inference, "vpq", encoder)
            vpq.install(tested_vpq)
        other_vpq = vpq.RemoteVP(args.other_inference, args.other_vpq_arm, encoder)
    elif args.vpq_model is not None:
        from pokeuraou import vpq

        vpq.install(vpq.RemoteVP(args.q_inference or args.inference, "vpq", encoder))
    device = f"server {args.inference}"
    q = qrank.installed() if q_path is not None else None
    humanplay.use_threads(threads)
    if args.selection_pool and (tested.selection is not None or other.selection is not None):
        from pokeuraou import selection_deep

        readers = os.cpu_count() or 2
        # Phase S1: a stage=sm reading's workers ask the VPQ arm where this process does.
        vp_address = None if args.vpq_model is None else (args.q_inference or args.inference)
        selection_deep.use_reader(selection_deep.LazyPoolReader(
            reg, readers, humanplay.worker_spec(address=args.inference, q_path=q_path,
                                                vp_address=vp_address),
            rank_fill=Q_FILL))
        print(f"selection pool: {readers} worker process(es)", file=sys.stderr, flush=True)
    halt = humanplay.MemoryBrake()  # the move's own growth, IKA-355
    watch = memory_watch(
        analysis.Limits(rss_gb=args.max_rss_gb, free_gb=args.min_free_gb, gpu_gb=args.max_gpu_gb),
        halt, lambda text: print(text, file=sys.stderr, flush=True),
    )
    other_evaluate = None
    other_note = ""
    if other_values is not None:
        other_evaluate, _ = humanplay.served_leaf(reg, args.other_inference, other_values,
                                                  arm=args.other_arm)
        other_note = (f"  other condition's leaf {leaf_name(other_values)} "
                      f"({', '.join(str(v) for v in other_values)}) on server "
                      f"{args.other_inference}, Q on {args.q_inference or args.inference}\n")
    if other_vpqs is not None:
        other_note += (f"  VPQ: tested ({', '.join(str(v) for v in (args.vpq_model or ()))}) on "
                       f"{args.inference}, other ({', '.join(str(v) for v in other_vpqs)}) on "
                       f"{args.other_inference}\n")
    aivat_note = ""
    aivat_evaluate = aivat_name = None
    if args.aivat:
        # A client of its own on the reference leaf's server: the arms' leaves count no
        # extra call, and it is the same leaf in every game and seat.
        ref_files, aivat_name = aivat_leaf(args, values)
        ref_address = args.inference if args.aivat_leaf == "tested" else args.other_inference
        ref_arm = "value" if args.aivat_leaf == "tested" else args.other_arm
        aivat_evaluate, _ = humanplay.served_leaf(reg, ref_address, ref_files, arm=ref_arm)
        aivat_note = (f"  AIVAT: reference leaf {aivat_name} ({args.aivat_leaf} condition's) on "
                      f"{ref_address}, its own client; "
                      + ("drives the stop" if args.sprt_aivat else "shadow") + "\n")
    match = timematch.Match(
        reg=reg, evaluate=evaluate, leaf_name=leaf_name(values), rank_fill=Q_FILL,
        aivat=bool(args.aivat), aivat_evaluate=aivat_evaluate, aivat_name=aivat_name,
        aivat_detail=bool(args.aivat_detail),
        other_evaluate=other_evaluate,
        other_leaf_name=None if other_values is None else leaf_name(other_values),
        tested_vpq=tested_vpq,
        other_vpq=other_vpq,
        bench_drop=args.bench_drop, tested=tested, other=other, seed=args.seed,
        max_turns=args.max_turns, halt=halt,
        adjudication=None if args.adjudicate is None
        else (int(args.adjudicate[0]), float(args.adjudicate[1])),
        transcript=bool(args.transcript or args.save_match_dir),
        cts=cts_settings(args)[0] if reads_seats(args) else None,
    )
    cts_note = ""
    if reads_seats(args):
        sheet = "closed team sheet" if args.cts else f"open team sheet, {args.ots_hidden} hidden"
        cts_note = (f"  {sheet}: prior {match.cts.prior.event_file} "
                    f"({len(match.cts.prior.standings.teams)} teams), {args.cts_sheets} sheets, "
                    f"{args.cts_particles} sets a species, selection {args.cts_selection}, "
                    f"spreads {match.cts.prior.pool_id} ({match.cts.prior.pool_teams} teams)\n")
    # The echo: what this process plays, as it resolved it (read this, not the command).
    print(
        f"worker {args.worker}: cpus {args.cpus or 'all'} "
        f"(affinity {len(__import__('psutil').Process().cpu_affinity())} logical)\n"
        f"  tested {tested.describe()}\n  other  {other.describe()}\n"
        f"{other_note}"
        f"{aivat_note}"
        f"{cts_note}"
        f"  leaf {match.leaf_name} ({', '.join(str(v) for v in values)}) on {device}, "
        + (f"menus {Q_FILL} ({', '.join(q.describe())})" if q is not None
           else "menus by the VPQ arm (sm_root=vp; no Q)")
        + f", bench drop {args.bench_drop}\n"
        f"  threads {threads}, "
        f"port threads {args.port_threads or threads}, "
        f"seed {args.seed}, max turns {args.max_turns}",
        file=sys.stderr, flush=True,
    )
    out = args.out / f"games-worker{args.worker}.jsonl"
    starts = None
    if args.starts is not None:
        # IKA-423: pair N begins at line N of the file, on the teams it names.
        starts = [humanplay.GameStart.from_json(json.loads(raw))
                  for raw in args.starts.read_bytes().splitlines() if raw.strip()]
        roster = {t.id: t for t in pool.teams}
        missing = sorted({i for s in starts for i in s.teams if i not in roster})
        if missing:
            raise SystemExit(f"--starts names teams the pool {args.pool} does not hold: {missing[:3]}")
        print(f"  starts {args.starts} ({len(starts)} positions)"
              + (", probing the first move only" if args.probe else ""), file=sys.stderr, flush=True)
    with WorkClient(args.address) as client:
        while True:
            pair = client.take()
            if pair is None:
                break
            if starts is not None:
                teams = (roster[starts[pair].teams[0]], roster[starts[pair].teams[1]])
                lines = timematch.play_pair(match, pair, teams, start=starts[pair],
                                            probe=args.probe)
            else:
                _k, a, b = draw_pair(np.random.default_rng([args.seed, pair]), pool.pairs)
                teams = (pool.teams[a], pool.teams[b])
                lines = timematch.play_pair(match, pair, teams,
                                            games=(0,) if args.single_game else (0, 1))
            accounts = ([line.pop("transcript") for line in lines]
                        if args.transcript or args.save_match_dir else [])
            cts_logs = [line.pop("ctsLog") for line in lines if "ctsLog" in line]
            if cts_logs:
                with (args.out / f"ctslog-worker{args.worker}.jsonl").open("ab") as handle:
                    for line, one in zip(lines, cts_logs, strict=True):
                        head = {k: line[k] for k in ("pair", "game", "seed", "teams", "conditions",
                                                     "testedSide", "outcome", "turns")}
                        handle.write((json.dumps({**head, "ctsLog": one}, ensure_ascii=False)
                                      + "\n").encode("utf-8"))
            peak = watch.peak
            for line in lines:
                line["worker"] = args.worker
                # The memory watch's worst so far in this process: its own and its workers'
                # resident memory, the host's least free, the card's most held (all
                # processes, so both games of a parallel run).
                line["peak"] = {"rssGb": round(peak.rss_gb, 2), "leastFreeGb": round(peak.free_gb, 2),
                                "gpuGb": round(peak.gpu_gb, 2)}
            with out.open("ab") as handle:
                for line in lines:
                    handle.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))
            if accounts:
                # The same identity as the game's line, and its reads; then the account.
                heads = []
                for line, account in zip(lines, accounts, strict=True):
                    head = {k: line[k] for k in (
                        "pair", "game", "seed", "teams", "picks", "conditions", "testedSide",
                        "outcome", "turns", "endReason", "moves", "others",
                    )}
                    for extra in ("adjudicated", "aivat"):
                        if extra in line:
                            head[extra] = line[extra]
                    heads.append({**head, "transcript": account})
                if args.transcript:
                    with (args.out / f"transcripts-worker{args.worker}.jsonl").open("ab") as handle:
                        for head in heads:
                            handle.write((json.dumps(head, ensure_ascii=False) + "\n").encode("utf-8"))
                if args.save_match_dir is not None:
                    from pokeuraou.kifu_v2 import match_from_transcript
                    from pokeuraou.match_store import MatchStore

                    if args.save_match_dir.suffix.lower() == ".json":
                        print(
                            "警告: --save-match-dir はディレクトリを指定してください: "
                            f"{args.save_match_dir}",
                            file=sys.stderr,
                        )
                    else:
                        store = MatchStore(args.save_match_dir)
                        for head in heads:
                            try:
                                store.save(match_from_transcript(
                                    head, reg, loc=match.loc, run=args.out.name,
                                ))
                            except Exception as exc:  # noqa: BLE001 - never crash a match worker
                                print(
                                    f"警告: pair {pair} game {head.get('game')} の棋譜保存に失敗: "
                                    f"{type(exc).__name__}: {exc}",
                                    file=sys.stderr,
                                )
            braked = sum(line["memoryStops"] for line in lines)
            if braked and not args.allow_memory_stops:
                # A move the memory watch stopped did not read what its condition says: the
                # games are not the agents compared. 9/27: a card shared with other jobs
                # reached 11.1 GB and stopped 912 moves of a node-time run.
                raise SystemExit(
                    f"the memory watch stopped {braked} move(s) of pair {pair} (peak "
                    f"{lines[-1]['peak']}): those moves were not the configured agents'. Fewer "
                    "--parallel, or --allow-memory-stops to keep going"
                )
            client.finish(pair)
            print(
                f"pair {pair}: " + ", ".join(
                    f"game {ln['game']} {ln['conditions'][0]}/{ln['conditions'][1]} "
                    f"outcome {ln['outcome']} {ln['turns']} turns {ln['seconds']:.1f}s"
                    for ln in lines
                ),
                file=sys.stderr, flush=True,
            )
    watch.close()


# ----------------------------------------------------------------------------- the driver


def read_lines(out: Path) -> list[dict]:
    lines = []
    for path in sorted(out.glob(GAME_FILES)):
        for raw in path.read_bytes().splitlines():
            if raw.strip():
                lines.append(json.loads(raw))
    return lines


class LineTail:
    """The games lines of a run directory, read incrementally: each call parses only the
    complete lines appended since the last, so a long run's look does not re-read every file
    from its first byte. A half-written last line is left for the next call."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.lines: list[dict] = []
        self._offsets: dict[Path, int] = {}

    def __call__(self) -> list[dict]:
        for path in sorted(self.out.glob(GAME_FILES)):
            offset = self._offsets.get(path, 0)
            with path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
            end = chunk.rfind(b"\n")
            if end < 0:
                continue
            for raw in chunk[:end].split(b"\n"):
                if raw.strip():
                    self.lines.append(json.loads(raw))
            self._offsets[path] = offset + end + 1
        return self.lines


class Monitor:
    """Feeds the SPRT the pairs in index order, each once the queue has resolved it. With
    ``shadow`` (``--aivat``) the normal GSPRT on the corrected pairs is fed the same pairs in
    the same order; it decides the stop only when ``drive`` is ``aivat`` (``--sprt-aivat``)."""

    def __init__(self, out: Path, start: int, test: Sprt | None, before: set[int] | None = None,
                 *, shadow: NormalSprt | None = None, drive: str = "trinomial") -> None:
        if drive == "aivat" and (shadow is None or test is None):
            raise ValueError("an AIVAT-driven stop needs the registered test and its shadow")
        self.out = out
        self.next = start
        self.test = test
        self.shadow = shadow
        self.drive = drive
        #: Pairs written by earlier invocations of the run (``--resume``): resolved already.
        self.before = set(before or ())
        self.trail: list[float] = []
        self.shadow_trail: list[float] = []
        #: Pairs the shadow had read when it first decided, and the pair it decided at.
        self.shadow_stopped: tuple[int, int] | None = None
        self.corrected: list = []
        self.skipped: dict[int, str] = {}
        self.stopped_at: int | None = None
        self._tail = LineTail(out)
        self._reported: tuple[int, int] | None = None

    def __call__(self, queue) -> str | None:  # noqa: ANN001
        if self.stopped_at is not None:
            # Decided: frozen, as `StopWhenDecided` is. Games still arriving change nothing.
            return None
        resolved = queue.resolved() | self.before
        lines = self._tail()
        scores, left = timematch.pair_scores(lines)
        corrected = timematch.corrected_pair_scores(lines)[0] if self.shadow is not None else {}
        while self.next in resolved:
            pair = self.next
            self.next += 1
            if pair in left or pair not in scores:
                self.skipped[pair] = left.get(pair, "not written")
                continue
            if self.test is None:
                continue
            self.test.add(scores[pair])
            self.trail.append(round(self.test.llr, 4))
            if self.shadow is not None:
                self.corrected.append(corrected[pair])
                self.shadow.add(corrected[pair].corrected, raw=corrected[pair].raw)
                self.shadow_trail.append(round(self.shadow.llr, 4))
                if self.shadow_stopped is None and self.shadow.decision is not None:
                    self.shadow_stopped = (self.shadow.pairs, pair)
            reason = self._stop_reason()
            if reason is not None:
                self.stopped_at = pair
                self.save()
                return reason
        done = [scores[p] for p in sorted(scores)]
        if (len(done), self.next) == self._reported:
            # Nothing new since the last look (a look is every couple of seconds).
            return None
        self._reported = (len(done), self.next)
        got = timematch.elo_interval(done)
        print(
            f"  {len(done)} pairs scored: tested {got.get('elo', '-')} Elo "
            f"[{got.get('low', '-')}, {got.get('high', '-')}]"
            + (f", LLR {self.test.llr:+.3f} over {self.test.pairs} in order" if self.test else ""),
            file=sys.stderr, flush=True,
        )
        if self.test is not None:
            self.save()
        return None

    def _stop_reason(self) -> str | None:
        assert self.test is not None
        if self.drive == "aivat":
            assert self.shadow is not None
            if self.shadow.decision is None:
                return None
            return (
                f"AIVAT normal SPRT({self.shadow.elo0:+g}, {self.shadow.elo1:+g}) accepted "
                f"{self.shadow.decision} after {self.shadow.pairs} pairs, LLR "
                f"{self.shadow.llr:+.3f} (trinomial {self.test.llr:+.3f})"
            )
        if self.test.decision is None:
            return None
        return (
            f"SPRT({self.test.elo0:+g}, {self.test.elo1:+g}) accepted "
            f"{self.test.decision} after {self.test.pairs} pairs, LLR {self.test.llr:+.3f}"
        )

    def state(self) -> dict:
        if self.test is None:
            return {}
        lost, split, won = self.test.counts
        out = {
            "registered": self.test.registration(),
            "decision": self.test.decision,
            "pairs": self.test.pairs,
            "counts": {"lost": lost, "split": split, "won": won},
            "llr": self.test.llr,
            "stoppedAtPair": self.stopped_at,
            "skippedPairs": {str(k): v for k, v in self.skipped.items()},
            "llrTrail": self.trail,
        }
        if self.shadow is not None:
            out["aivat"] = aivat_state(
                self.shadow, self.drive,
                None if self.shadow_stopped is None else self.shadow_stopped[0],
                self.shadow_trail, self.corrected)
            out["aivat"]["shadowStoppedAtPairIndex"] = (
                None if self.shadow_stopped is None else self.shadow_stopped[1])
        return out

    def save(self) -> None:
        if self.test is not None:
            (self.out / "sprt.json").write_bytes(
                (json.dumps(self.state(), indent=1) + "\n").encode("utf-8")
            )


def aivat_summary(lines: list[dict], bounds: tuple[float, float] | None,
                  *, alpha: float = 0.05, beta: float = 0.05) -> dict:
    """``summary.json``'s ``aivat``: `sprt.aivat_statistics` of every complete pair (in pair
    order), the normal GSPRT replayed over them (``--sprt``'s bounds, else (0, +10), at the
    run's ``alpha`` and ``beta``), and
    what the ledger cost against the reads' own seconds."""
    from pokeuraou import sprt

    pairs, _left = timematch.corrected_pair_scores(lines)
    ordered = [pairs[p] for p in sorted(pairs)]
    out = aivat_statistics(ordered)
    elo0, elo1 = bounds if bounds is not None else (0.0, 10.0)
    path = sprt.llr_normal_path(
        [p.corrected for p in ordered], elo0, elo1, raw=[p.raw for p in ordered],
    )
    lower, upper = sprt.bounds(alpha, beta)
    stop = sprt.first_crossing(path, lower, upper)
    out["replay"] = {"elo0": elo0, "elo1": elo1, "burnIn": AIVAT_BURN_IN,
                     "decision": stop.decision, "pairs": stop.pairs, "llr": stop.llr}
    ledger = sum(float(ln["aivat"].get("seconds", 0.0)) for ln in lines)
    reads = sum(float(r.get("seconds", 0.0)) for ln in lines for r in ln["moves"])
    games = sum(float(ln.get("seconds", 0.0)) for ln in lines)
    out["cost"] = {
        "ledgerSeconds": round(ledger, 3), "readSeconds": round(reads, 3),
        "gameSeconds": round(games, 3),
        "ofReads": round(ledger / reads, 5) if reads > 0 else None,
        "ofGames": round(ledger / games, 5) if games > 0 else None,
        "portSeconds": round(sum(float(ln["aivat"].get("portSeconds", 0.0)) for ln in lines), 3),
        "leafSeconds": round(sum(float(ln["aivat"].get("leafSeconds", 0.0)) for ln in lines), 3),
        "leaves": sum(int(ln["aivat"].get("leaves", 0)) for ln in lines),
    }
    return out


def summary(out: Path, tested, other, monitor: Monitor, outcome: dict,  # noqa: ANN001
            *, aivat: bool = False, bounds: tuple[float, float] | None = None,
            alpha: float = 0.05, beta: float = 0.05) -> dict:
    lines = read_lines(out)
    scores, left = timematch.pair_scores(lines)
    ordered = timematch.prefix(scores, left, min([ln["pair"] for ln in lines], default=0))
    return {
        **({"aivat": aivat_summary(lines, bounds, alpha=alpha, beta=beta)} if aivat else {}),
        **({"cts": ctsmatch.summarise(lines)} if any("cts" in ln for ln in lines) else {}),
        "tested": tested.name,
        "other": other.name,
        "games": len(lines),
        "elo": timematch.elo_interval([scores[p] for p in sorted(scores)]),
        "eloInOrder": timematch.elo_interval(ordered),
        "noWinner": {str(k): v for k, v in left.items()},
        "sprt": monitor.state(),
        "conditions": {c.name: timematch.move_profile(lines, c.name) for c in (tested, other)},
        "fallbacks": {
            c.name: sum(ln["fallbacks"][s] for ln in lines for s in (0, 1)
                        if ln["conditions"][s] == c.name)
            for c in (tested, other)
        },
        "memoryStops": sum(ln["memoryStops"] for ln in lines),
        "peak": {
            "rssGb": max((ln["peak"]["rssGb"] for ln in lines), default=None),
            "leastFreeGb": min((ln["peak"]["leastFreeGb"] for ln in lines), default=None),
            "gpuGb": max((ln["peak"]["gpuGb"] for ln in lines), default=None),
        },
        "gameSeconds": timematch._quantiles([ln["seconds"] for ln in lines]),
        "turns": timematch._quantiles([ln["turns"] for ln in lines]),
        "workers": outcome,
    }


def driver(args: argparse.Namespace, argv: list[str]) -> int:
    default_search(args)
    default_vpq(args)
    tested, other = conditions(args)
    values, q_path = files(args)
    parse_bench_drop(args.bench_drop)
    out: Path = args.out
    sets = cpu_sets(args.cpu_sets, args.parallel)
    fixed = settings(args, tested, other, values, q_path)
    chunk = {k: fixed[k] for k in ("head", "pairs", "parallel", "cpuSets")}
    before: set[int] = set()
    first = args.start
    if args.resume:
        old = json.loads((out / "settings.json").read_bytes())
        differs = sorted(k for k in set(old) | set(fixed)
                         if k not in (*chunk, "chunks") and old.get(k) != fixed.get(k))
        if differs:
            raise SystemExit(f"--resume with other settings than {out}'s: {', '.join(differs)}")
        for path, cut in cut_torn_tails(out, WRITTEN_FILES):
            print(f"  {path.name}: cut a torn last line ({cut} bytes, kept in {path.name}.torn)",
                  file=sys.stderr, flush=True)
        before = {int(ln["pair"]) for ln in read_lines(out)}
        overlap = sorted(before & set(range(args.start, args.start + args.pairs)))
        if overlap:
            raise SystemExit(f"pairs {overlap[0]}..{overlap[-1]} are in already: start past them")
        first = old["pairs"][0]
        n = len(old.get("chunks", []))
        # run_workers writes these afresh; the earlier invocations' are kept beside them.
        for name in ("logs", "workers.json"):
            if (out / name).exists():
                (out / name).rename(out / f"{name}.{n}" if name == "logs" else out / f"workers.{n}.json")
        old["chunks"] = [*old.get("chunks", []), chunk]
        fixed = old
    elif out.exists() and any(out.glob(GAME_FILES)):
        raise SystemExit(f"{out} already holds games: a run is one directory (--resume adds to it)")
    else:
        fixed["chunks"] = [chunk]
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_bytes((json.dumps(fixed, indent=1) + "\n").encode("utf-8"))
    print(
        f"time match -> {out}\n  tested {tested.describe()}\n  other  {other.describe()}\n"
        f"  leaf {fixed['leafName']}, menus "
        + (f"{Q_FILL} by {q_path}" if q_path is not None else "by the VPQ arm (no Q)")
        + f", bench drop {args.bench_drop}, "
        f"pool {args.pool}\n  pairs {args.start}..{args.start + args.pairs - 1} (cap), seed "
        f"{args.seed}, {args.parallel} process(es) on "
        + ("; ".join(f"{s[0]}-{s[-1]}" if s else "all" for s in sets)),
        file=sys.stderr, flush=True,
    )
    test = None
    shadow = None
    if args.sprt is not None:
        if (out / "sprt.json").exists() and not args.resume:
            raise SystemExit(f"{out / 'sprt.json'} already exists: a registered test belongs to one run")
        test = Sprt(args.sprt[0], args.sprt[1], alpha=args.sprt_alpha, beta=args.sprt_beta)
        shadow = normal_test(args, values)
        if args.resume:
            earlier = json.loads((out / "sprt.json").read_bytes())
            registered = earlier.get("registered")
            if registered != test.registration():
                raise SystemExit(f"--resume with another test than the one registered: {registered}")
            mine = None if shadow is None else json.loads(json.dumps(shadow.registration()))
            theirs = (earlier.get("aivat") or {}).get("registered")
            if mine != theirs:
                raise SystemExit(f"--resume with another AIVAT test than the one registered: {theirs}")
        print(
            f"  registered SPRT({test.elo0:+g}, {test.elo1:+g}), alpha {test.alpha}, beta "
            f"{test.beta}: LLR bounds [{test.lower:+.3f}, {test.upper:+.3f}]",
            file=sys.stderr, flush=True,
        )
    monitor = Monitor(out, first, test, before, shadow=shadow,
                      drive="aivat" if args.sprt_aivat else "trinomial")
    if before:
        # The pairs already in, in order, as the run left them.
        class _Nothing:
            @staticmethod
            def resolved() -> set[int]:
                return set()

        driving = shadow if args.sprt_aivat else test
        if monitor(_Nothing()) is not None or (driving is not None and driving.decision is not None):
            raise SystemExit(f"the SPRT of {out} has decided already: {driving.decision}")
    monitor.save()

    if not (args.served or args.inference):
        raise SystemExit("a leaf is the inference server's (IKA-460): --served starts one, or "
                         "--inference names one that is running")
    if args.served and args.other_inference:
        raise SystemExit("--served starts the servers; do not combine with --other-inference")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    servers: list = []
    inference = args.inference
    other_inference = args.other_inference
    q_inference = args.q_inference
    layout: dict | None = None
    started: list[list[str]] = []
    outcome: dict = {}
    try:
        if args.served:
            from pokeuraou.inference import start_server
            from pokeuraou.pool import load_pool

            regulation = load_pool(args.pool).reg.meta.format_id
            plan, mode = served_plan(args, values, with_q=q_path is not None,
                                     conditions=(tested, other))
            addresses = []
            for one in plan:
                process, address = start_server(
                    one["arms"], q_arms={"q": q_path} if one["q"] else None, vpq_arms=one["vpq"] or None,
                    regulation=regulation, log=out / "logs" / one["log"], env=env, slots=one["slots"],
                )
                servers.append(process)
                addresses.append(address)
            if mode == "one":
                arms, vpq_arms = plan[0]["arms"], plan[0]["vpq"]
                # Not `other`: that name is the other condition, read again by `summary`.
                other_args = (["--other-inference", addresses[0], "--other-arm",
                               OTHER_ARM if OTHER_ARM in arms else "value", "--other-vpq-arm",
                               OTHER_VPQ_ARM]
                              if OTHER_ARM in arms or OTHER_VPQ_ARM in vpq_arms else [])
                started = [["--inference", addresses[0], *other_args]]
            elif mode == "split":
                started = [["--inference", addresses[0], "--other-inference", addresses[1]]]
            else:
                started = [["--inference", address] for address in addresses]
            layout = {
                "processes": len(plan), "mode": mode,
                "servers": [{
                    "address": address, "slots": one["slots"], "log": one["log"],
                    "arms": {name: [Path(f).name for f in files] for name, files in one["arms"].items()},
                    "vpqArms": {name: [Path(f).name for f in files] for name, files in one["vpq"].items()},
                    **({"qArms": {"q": Path(q_path).name}} if one["q"] else {}),
                    "shared": server_shared(address),
                } for one, address in zip(plan, addresses, strict=True)],
            }
            for one in layout["servers"]:
                arms_s = ", ".join(one["arms"]) or "none"
                vpq_s = ", ".join(one["vpqArms"]) or "none"
                print(f"  inference server {one['address']} ({mode}): arms {arms_s}, VPQ arms {vpq_s}"
                      + (", Q arm q" if "qArms" in one else "") + f", {one['slots']} slots"
                      + (f"; riding another arm's graphs: {one['shared']}" if one["shared"] else ""),
                      file=sys.stderr, flush=True)
            print("  (the processes hold no model)", file=sys.stderr, flush=True)

        def command(k: int, address: str) -> list[str]:
            mine = started[k % len(started)] if started and not args.inference else []
            return [sys.executable, str(Path(__file__).resolve()), *argv, "--worker", str(k),
                    "--address", address, "--cpus", ",".join(str(c) for c in sets[k]),
                    *(["--inference", inference] if inference and not args.inference and not mine else []),
                    *mine,
                    *(["--other-inference", other_inference]
                      if other_inference and not args.other_inference and not mine else []),
                    *(["--q-inference", q_inference] if q_inference and not args.q_inference else [])]

        code = run_workers(
            range(args.start, args.start + args.pairs), command, workers=args.parallel,
            out_dir=out, env=env, label="time match", monitor=monitor,
            poll=args.poll, max_failures=0, outcome=outcome,
            cancel_on_stop=test is not None and not args.drain_on_stop,
            torn_patterns=WRITTEN_FILES,
        )
    finally:
        for process in servers:
            process.terminate()
    monitor.save()
    result = summary(out, tested, other, monitor, outcome, aivat=bool(args.aivat),
                     bounds=None if args.sprt is None else (args.sprt[0], args.sprt[1]),
                     alpha=args.sprt_alpha, beta=args.sprt_beta)
    if layout is not None:
        # Where the forward passes ran (count-clock answers do not depend on it; wall-clock timing
        # can differ slightly), so it is recorded beside this invocation's summary.
        result["inference"] = layout
    (out / "summary.json").write_bytes((json.dumps(result, indent=1) + "\n").encode("utf-8"))
    e = result["elo"]
    print(
        f"\n{tested.name} over {other.name}: {e.get('elo', '-')} Elo "
        f"[{e.get('low', '-')}, {e.get('high', '-')}] over {e.get('pairs', 0)} pairs "
        f"(lost/split/won {e.get('counts')}); no winner {len(result['noWinner'])}, "
        f"fallbacks {result['fallbacks']}, memory stops {result['memoryStops']}, "
        f"peak {result['peak']}"
        + (f"\nSPRT: {monitor.state()['decision'] or 'no decision'}, LLR {monitor.state()['llr']:+.3f}"
           if test is not None else ""),
        file=sys.stderr,
    )
    if args.aivat:
        a = result["aivat"]
        print(
            f"  AIVAT over {a['pairs']} pairs: raw {a.get('rawElo', {}).get('elo')} Elo, corrected "
            f"{a.get('correctedElo', {}).get('elo')} Elo [{a.get('correctedElo', {}).get('low')}, "
            f"{a.get('correctedElo', {}).get('high')}]; variance ratio {a.get('ratio')} (chance "
            f"{a.get('ratioC')}, action {a.get('ratioA')}); z C {a.get('zC')}, A0 {a.get('zA0')}, "
            f"A1 {a.get('zA1')}; normal GSPRT replay {a['replay']['decision']} at "
            f"{a['replay']['pairs']}; ledger {a['cost']['ofReads']} of the reads' seconds",
            file=sys.stderr,
        )
    for c in (tested, other):
        p = result["conditions"][c.name]
        print(
            f"  {c.name}: {p['moves']} moves, seconds/budget p50 {p['ratio'].get('p50')} "
            f"max {p['ratio'].get('max')}, width {p['width']}, steps p50 {p['steps'].get('p50')}, "
            f"depth {p['depth']}, node cells p50 {p['nodeCells'].get('p50')}",
            file=sys.stderr,
        )
    print(f"  -> {out / 'summary.json'}", file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.worker is not None:
        worker(args)
        return 0
    return driver(args, argv)


if __name__ == "__main__":
    sys.exit(main())
