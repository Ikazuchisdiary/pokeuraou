"""Play one game against the agent at the terminal, on a clock (IKA-330, stage 1).

    uv run python tools/play_human.py --seconds 45 --cores 8
    uv run python tools/play_human.py --seconds 15 --human-team 3 --agent-team 17 --human-side 1
    uv run python tools/play_human.py --seconds 5 --person random --seed 4     # a stand-in person
    uv run python tools/play_human.py --person record:data/human/games.jsonl --clock count

The game, the view and the clock are `pokeuraou.humanplay`'s (its docstring says what the
person is shown and how the agent spends its seconds). This file loads the pieces:

* the teams: two of the pool's (``--pool``; left off, ``--regulation``'s shipped pool, by
  default the registry's default regulation's, Reg M-D: `agent_config.resolve_pool`;
  ``--human-team`` / ``--agent-team``, by index or id; both drawn from the seed when neither
  is given) or a roster file each (``--human-team-file`` / ``--agent-team-file``,
  `teams.load_roster`'s shape);
* the leaf: the pool's regulation's shipped ensemble (`shipped.for_regulation`) when it is
  there, ``--value`` to name another, ``--hp-share`` for none -- said at the start either way;
* the menus: ``q-nocover`` when a Q is there (``--q-model``, default the regulation's shipped
  Q), the default fill otherwise, with a note; ``--rank-fill`` overrides. Unlike generation and the
  board, which stop without the Q (IKA-338), a person's game falls back and says so, as it
  does for a missing leaf: the note is printed at the start and the record names the fill;
* the cores: ``--cores`` prices the budget rule and spreads a move over that many threads
  (`humanplay.use_threads`: the port's cell threads, IKA-32); ``--threads`` sets the
  threads alone;
* the search below the root (`agent_config.resolve_search`, ``--search`` and the M-SM
  flags): M-SM, with the vp prior and the vp root menus where a VPQ is read (the
  regulation's shipped one: Reg M-D's), so the move asks no Q; else M-SM's q prior.
  ``--search deepen`` is the port's best-first deepening (IKA-464). The deepening and the q
  prior read the Q on the inference server (`install_deepening_q`; ``--width-only`` plays
  without either).

The person: ``terminal`` (you), ``first`` / ``random`` (stand-ins, for smoke runs),
``script:<file>`` (one answer per line: the selection as party numbers, then each choice
as its number in the legal list or its choice string), or ``record:<games.jsonl>[@n]``
(the inputs of the n-th game in a record: that game again, byte for byte on the count
clock).

Each game appends one line to ``--out`` and its clock to ``<out>.clock.jsonl``.

``--current-out`` writes the move in hand before each of the agent's moves, for the
analysis mode to read while the game goes on (``tools/analyze.py --current``, IKA-337).

The screen (IKA-332): ``--view`` serves a page at http://127.0.0.1:8332/ (``--view-port``)
that shows the board, the agent's answer as it forms (its mixture, the value over time, the
cells and levels read, the opponent's mixture and the bench belief, the principal variation
as a tree) and takes the person's input with ``--person web``. ``--live-out`` keeps the
page's frames (`liveview.FileSink`); ``tools/live_view.py`` shows such a file again.

    uv run python tools/play_human.py --seconds 15 --cores 8 --person web --view

``--hidden-sp`` plays the game as Pokemon Champions' open team sheets do: each side sees the
other's whole sheet but its SP (``--hidden-sp nature+sp``, or ``--hidden-nature``, hides the
natures too). The person's screen shows the agent's sheet without them; the agent reads the
person's SP through `pokeuraou.ots_belief.OtsSeatBelief` (``--sp-belief``, the pasted spreads
of ``--spread-pools`` and the game's Speed and damage evidence), selects over the K sheets it
believes in and reads every move as one Bayesian M-SM root over its worlds
(`pokeuraou.ctsmatch.HiddenSpHumanGame`): never the person's true SP or exact HP. It needs a
VPQ arm (the regulation's shipped one). Without the flag the game is the open sheet's,
unchanged.

    uv run python tools/play_human.py --seconds 45 --cores 8 --person web --view --hidden-sp
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import openmp  # noqa: E402

openmp.quiet_wait()  # before anything loads torch (IKA-360)

from pokeuraou import analysis, humanplay, liveview, qrank  # noqa: E402
from pokeuraou.agent_config import (  # noqa: E402
    NO_Q_FILL,
    Q_FILL,
    SHIPPED_DEFAULT,
    AgentConfig,
    add_model_args,
    add_regulation_args,
    add_search_args,
    build_served_arms,
    install_deepening_q,
    install_menus,
    memory_watch,
    oracle_width_for,
    resolve_pool,
)
from pokeuraou.damage import register_mega_stones  # noqa: E402
from pokeuraou.deepen import MAX_LEVELS  # noqa: E402
from pokeuraou.hidden import DEFAULT_BENCH_DROP, parse_bench_drop  # noqa: E402
from pokeuraou.names import localiser  # noqa: E402
from pokeuraou.pool import draw_pair, load_pool  # noqa: E402
from pokeuraou.selfplay import MAX_TURNS  # noqa: E402
from pokeuraou.teams import load_roster  # noqa: E402


def _team(pool, key: str):  # noqa: ANN001, ANN202
    if key.isdigit():
        return pool.teams[int(key)]
    for team in pool.teams:
        if team.id == key:
            return team
    raise SystemExit(f"no team {key!r} in {pool.id}")


def _person(spec: str, reg, loc, seed: int, server=None):  # noqa: ANN001, ANN202
    if spec == "web":
        if server is None:
            raise SystemExit("--person web answers from the page: give --view")
        return liveview.WebPerson(server)
    if spec == "terminal":
        return humanplay.TerminalPerson(reg, loc)
    if spec in ("first", "random"):
        return humanplay.PolicyPerson(spec, seed)
    if spec.startswith("script:"):
        return humanplay.ScriptPerson.from_file(Path(spec[len("script:"):]))
    if spec.startswith("record:"):
        path, _, line = spec[len("record:"):].partition("@")
        return humanplay.ScriptPerson.from_record(Path(path), int(line or 0))
    raise SystemExit(
        f"--person is terminal, web, first, random, script:<file> or record:<file>[@n], not {spec!r}"
    )


def resolve_selection(args: argparse.Namespace, evaluate: Any) -> tuple[str | None, float | None]:  # noqa: ANN401
    """The reading a person's selection gets and its wall-clock seconds (IKA-392). Unset: the
    default reading for `humanplay.PLAY_SELECTION_SECONDS` on the wall clock with a leaf, else
    the leaf's solve (a count-clock game replays, a game without a leaf has nothing to read
    with). The default (unset or ``default``) is M-SM when a VPQ arm is served and the depth-1
    reading without one (`humanplay.play_selection_reading`); ``d1`` / ``sm`` name either.
    ``none``: the leaf's solve. A reading named alone on the count clock reads its stages, not
    seconds."""
    from pokeuraou import selection_deep

    given = args.selection_reading
    if given == "none" or (given is None and (args.clock != "wall" or evaluate is None)):
        return None, None
    if given is not None and evaluate is None:
        raise SystemExit("--selection-reading reads cells by a leaf: it needs one")
    reading = humanplay.play_selection_reading(
        given, vpq=getattr(args, "vpq_model", None) is not None)
    if (selection_deep.parse_reading(reading).stage == selection_deep.SM_STAGE
            and getattr(args, "vpq_model", None) is None):
        raise SystemExit("--selection-reading stage=sm reads its cells by M-SM on a VPQ arm: "
                         "it needs --vpq-model")
    seconds = args.selection_seconds
    if seconds is None and args.clock == "wall":
        seconds = humanplay.PLAY_SELECTION_SECONDS
    return reading, seconds


def resolve_cores(threads: int | None, cores: int | None, clock: str) -> tuple[int, int]:
    """The threads a move spreads over and the cores the budget rule prices it at (IKA-343).

    ``--cores`` alone sets both, as before. Neither: `humanplay.default_threads` threads,
    priced at that many cores on the wall clock and at 1 on the count clock, whose prices
    are measured for 1 core only -- so a count-clock game is the same game at any
    ``--threads``."""
    if threads is None:
        threads = cores if cores is not None else humanplay.default_threads()
    if cores is None:
        cores = threads if clock == "wall" else 1
    return threads, cores


def save_human_match(payload: dict, reg: object, loc: object, target: Path, index: int,  # noqa: ANN001
                     games: int = 1) -> Path:
    """One game's record line saved as a pokeuraou-match-v2 kifu (`kifu_v2.match_from_human_play`)
    at ``target``: a directory, or a .json file (``-<index>`` added when there are several games)."""
    from pokeuraou.kifu_v2 import match_from_human_play, save_match

    match = match_from_human_play(payload, reg, loc=loc)
    if target.suffix.lower() == ".json" and games > 1:
        target = target.with_name(f"{target.stem}-{index}.json")
    return save_match(match, target)


def hidden_sp_setup(args: argparse.Namespace, reg: Any, config: Any, say: Any) -> dict[str, Any]:  # noqa: ANN401
    """``--hidden-sp``: the field prior with the SP pools (`ctsmatch.load_prior`), and the
    settings every game's agent seat reads with."""
    from pokeuraou import ctsmatch

    if config.vpq is None:
        raise SystemExit("--hidden-sp reads every move by M-SM on a VPQ arm: give --vpq-model "
                         "(the regulation has no shipped one)")
    try:
        prior, about = ctsmatch.load_prior(reg, spread_pools=args.spread_pools)
    except (FileNotFoundError, ValueError) as problem:
        raise SystemExit(f"--hidden-sp: {problem}") from problem
    settings = ctsmatch.CtsSettings(prior=prior, ots=args.hidden_sp)
    say(f"hidden {args.hidden_sp}: the person's SP read by {args.sp_belief or 'evidence'} "
        f"from {prior.pool_id} ({prior.pool_teams} teams; field {about['teams']} teams), "
        f"{settings.sheets} sheets, {settings.particles} SP a species")
    return {"settings": settings, "mode": args.hidden_sp, "sp_belief": args.sp_belief}


def hidden_sp_game(  # noqa: PLR0913 - the setup, the agent and the game's teams
    hidden: dict[str, Any], agent: Any, mine: Any, human: Any, agent_side: int,  # noqa: ANN401
    selection_seconds: float | None, say: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """One ``--hidden-sp`` game's `humanplay.play` arguments: the agent's selection over the
    sheets it believes in (`ctsmatch.solve_selection_seat`), its seat, and the game that reads
    through it (`ctsmatch.HiddenSpHumanGame`)."""
    from pokeuraou import ctsmatch
    from pokeuraou.ots_belief import OtsSeatBelief
    from pokeuraou.selection_cache import BenchPrior

    reg, settings = agent.reg, hidden["settings"]
    belief = OtsSeatBelief(reg, settings.prior, human.sets, mode=hidden["mode"], config=hidden["sp_belief"])
    species = [s.species for s in human.sets]
    chosen = ctsmatch.solve_selection_seat(
        reg, mine, species, settings, agent.evaluate, agent.name, seconds=selection_seconds,
        sheets=belief.sheets(settings.sheets, particles=settings.particles))
    say(f"selection over {chosen.info['sheets']} SP sheets ({chosen.info['stage']}, "
        f"{chosen.info['seconds']} s)")
    seat = ctsmatch.CtsSeat(
        reg, agent_side, human.sets, settings, sp_belief=hidden["sp_belief"],
        bench_prior=BenchPrior.of(chosen.entry, 1, species, epsilon=humanplay.BELIEF_EPSILON,
                                  temperature=1.0))

    def make_game(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return ctsmatch.HiddenSpHumanGame(*args, cts_seat=seat, **kwargs)

    return {"make_game": make_game, "agent_entry": chosen.entry, "hidden": hidden["mode"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_regulation_args(ap)
    ap.add_argument("--human-team", default=None, help="the person's pool team, by index or id")
    ap.add_argument("--agent-team", default=None, help="the agent's pool team, by index or id")
    ap.add_argument("--human-team-file", type=Path, default=None, help="a roster file instead")
    ap.add_argument("--agent-team-file", type=Path, default=None, help="a roster file instead")
    ap.add_argument("--human-side", type=int, default=0, choices=(0, 1))
    ap.add_argument("--seconds", type=float, default=45.0, help="the agent's budget per move")
    ap.add_argument("--cores", type=int, default=None,
                    help="the cores the budget rule prices a move at and, unless --threads says "
                    "otherwise, the threads. Default: the threads on the wall clock, 1 on the "
                    "count clock (the only count priced, deepen.COSTS)")
    ap.add_argument("--threads", type=humanplay.thread_count, default=None,
                    help="threads a move spreads over (the port's cells, the deepening's cells "
                    "expanded ahead, a big game's two LPs at once). Default: --cores when given, "
                    f"else {humanplay.PLAY_THREADS} (IKA-32 stage 2; fewer on a smaller machine). "
                    "They change no move: a count-clock game is the same game at any number; "
                    "--threads 1 turns them off; physical is the physical cores, all every "
                    "logical core")
    ap.add_argument("--clock", default="wall", choices=humanplay.CLOCKS,
                    help="wall: stop the deepening at the budget by the clock (default); "
                    "count: spend it at measured prices, reproducible by seed")
    ap.add_argument("--width-only", action="store_true",
                    help="no deepening: the width rule alone (a baseline; how NODE_TIME is measured)")
    ap.add_argument("--max-levels", type=int, default=humanplay.PLAY_MAX_LEVELS,
                    help=f"the deepening's depth guard (IKA-307; default {humanplay.PLAY_MAX_LEVELS}, "
                    "humanplay.PLAY_MAX_LEVELS, IKA-342). Set, each move's record says why the "
                    f"deepening and its lines stopped; 0: deepen.MAX_LEVELS ({MAX_LEVELS}) unrecorded, "
                    "as before IKA-343")
    ap.add_argument("--oracle", default="sall",
                    help="the root's swap oracle while deepening: sall (every legal action, the "
                    "default: IKA-307's allocation), s<W> (the rest of a width-W menu) or none")
    ap.add_argument("--selection-reading", default=None,
                    help="how the AI reads the selection (IKA-392, selection_deep): `none` (the "
                    "value function's one estimate of each cell), `sm` "
                    f"(`{humanplay.PLAY_SELECTION_READING_SM}`: each cell read by M-SM on the "
                    "VPQ arm, 512 sims), `d1` "
                    f"(`{humanplay.PLAY_SELECTION_READING_D1}`: each cell the depth-1 node of "
                    "its turn-1 position), `default` (sm when a VPQ arm is served, else d1), or "
                    "a spec. Unset: `default` on the wall clock with a leaf (sm was 7x faster "
                    "than d1 and +1.5 Elo over it, Pillar 1-a; d1 was +23.2 over `none`, "
                    "IKA-392), else `none`. With --selection-seconds S the reading runs at most "
                    "S seconds of wall time (a reading with fill on widens the rectangle while "
                    "time is left), else exactly the stages it names")
    ap.add_argument("--selection-seconds", type=float, default=None,
                    help="the wall-clock cap of the deeper selection (unset: "
                    f"{humanplay.PLAY_SELECTION_SECONDS:g} s on the wall clock)")
    ap.add_argument("--selection-workers", type=int, default=None,
                    help="worker processes reading the selection's cells (default: every logical "
                    "core)")
    ap.add_argument("--ponder", default="on" if humanplay.PLAY_PONDER else "off", choices=("on", "off"),
                    help="on: the agent reads on while you choose (IKA-344) -- you are asked as "
                    "its move starts, and it deepens until you have chosen (its budget at least, "
                    "--ponder-seconds at most), then draws its action; yours is read after. "
                    f"Default {'on' if humanplay.PLAY_PONDER else 'off'} (humanplay.PLAY_PONDER). "
                    "A count-clock game replays from its record (record:<file>) with the stop "
                    "points it wrote")
    ap.add_argument("--ponder-seconds", type=float, default=humanplay.PLAY_PONDER_SECONDS,
                    help="with --ponder on: the longest a move reads, from its start")
    add_model_args(
        ap, value_help=f"the agent's leaf (one model or an ensemble). Default: {SHIPPED_DEFAULT}",
        vpq_help="Phase S3: VPQ file(s) (`vpq.save_vpq`), served as arm 'vpq' and read by "
        "a `stage=sm` --selection-reading (its cells read by M-SM). With --inference "
        "that server must hold it as arm 'vpq'. Default: regulation's shipped VPQ "
        "when present, else none")
    add_search_args(ap)
    ap.add_argument("--hp-share", action="store_true", help="no leaf: the hp-share proxy")
    ap.add_argument("--rank-fill", default=None,
                    help=f"how the agent's menus are ranked. Default: {Q_FILL} when a Q is there, "
                    f"else {NO_Q_FILL} with a note")
    ap.add_argument("--bench-drop", default=DEFAULT_BENCH_DROP)
    ap.add_argument("--person", default="terminal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--game-index", type=int, default=0)
    ap.add_argument("--games", type=int, default=1, help="games in a row (game index counts up)")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--out", type=Path, default=Path("data/human/games.jsonl"))
    ap.add_argument("--locale", default="ja")
    ap.add_argument("--inference", default=None, metavar="HOST:PORT",
                    help="the machine's inference server to send the forward passes to (IKA-363; "
                    "its arms value and q must be the leaf's and the Q's files). Default: "
                    "POKEURAOU_INFERENCE, else the Rust server is started (it needs a CUDA card)")
    ap.add_argument("--max-rss-gb", type=float, default=analysis.Limits.rss_gb,
                    help="the memory watch (IKA-337): a move stops deepening before this process "
                    "and its workers hold this much (0: off)")
    ap.add_argument("--min-free-gb", type=float, default=analysis.Limits.free_gb,
                    help="... or before the host's free memory falls under this because the "
                    "move's own reading grew (0: off). Under it from other work, the agent "
                    "reads on and says so (IKA-355)")
    ap.add_argument("--hard-free-gb", type=float, default=analysis.Limits.hard_free_gb,
                    help="... and before the host's free memory falls under this, whatever the "
                    "cause (0: off)")
    ap.add_argument("--max-gpu-gb", type=float, default=analysis.Limits.gpu_gb,
                    help="... or before the card holds this much, all processes (0: off)")
    ap.add_argument("--quiet", action="store_true", help="no board on the terminal (stand-in persons)")
    ap.add_argument("--view", action="store_true",
                    help="serve the page that shows the game and the agent's reading (IKA-332)")
    ap.add_argument("--view-host", default="127.0.0.1")
    ap.add_argument("--view-port", type=int, default=8332)
    ap.add_argument("--open-browser", action="store_true",
                    help="with --view: open the page in the browser once it is served")
    ap.add_argument("--live-out", type=Path, default=None,
                    help="keep the page's frames in this file (tools/live_view.py shows it again)")
    ap.add_argument("--sprite-url", default=None,
                    help="the page's images, {id} = Showdown's sprite id (default: Showdown's server; "
                    "\"\" for none, name cards)")
    ap.add_argument("--analysis-url", default=None,
                    help="the analysis page's address, for the page's links to it (default: the "
                    "launcher's port 8337 on the same host)")
    ap.add_argument("--interval-ms", type=float, default=100.0,
                    help="the least time between two steps sent while the agent thinks")
    ap.add_argument("--save-match", type=Path, default=None, metavar="PATH_OR_DIR",
                    help="also save each game as a pokeuraou-match-v2 kifu (every turn's position, "
                    "board, both choices, the agent's read and its value: the kifu viewer and "
                    "tools/analyze.py --record open it): a directory (one file a game) or a .json "
                    "file (with --games > 1, -<game index> is added to its name)")
    ap.add_argument("--hidden-sp", nargs="?", const="sp", default=None, choices=("sp", "nature+sp"),
                    help="open team sheets with the SP hidden (sp, the default with the flag: the "
                    "nature shown, as in Pokemon Champions) or the nature and SP hidden "
                    "(nature+sp): the agent reads the person's through pokeuraou.ots_belief. "
                    "Default: off (every sheet shown whole)")
    ap.add_argument("--hidden-nature", action="store_true",
                    help="with --hidden-sp: hide the natures too (= --hidden-sp nature+sp)")
    ap.add_argument("--sp-belief", default=None,
                    help="with --hidden-sp: how the agent reads the person's SP "
                    "(pokeuraou.ots_belief.sp_belief_config: evidence, prior, oracle, neutral; "
                    "default evidence)")
    ap.add_argument("--spread-pools", nargs="*", default=None,
                    help="with --hidden-sp: the pools (names under data/pool, or paths) the SP "
                    "prior is read from. Default: the regulation's (configs/shipped.json)")
    ap.add_argument("--current-out", type=Path, default=None,
                    help="before each move of the agent, write the position in hand here for the "
                    "analysis mode (tools/analyze.py --current, IKA-337)")
    args = ap.parse_args(argv)
    if args.person == "web":
        args.view = True
    parse_bench_drop(args.bench_drop)
    if args.hidden_nature:
        if args.hidden_sp is None:
            ap.error("--hidden-nature is --hidden-sp's")
        args.hidden_sp = "nature+sp"
    if args.hidden_sp is None and (args.sp_belief is not None or args.spread_pools is not None):
        ap.error("--sp-belief / --spread-pools are --hidden-sp's")
    if args.sp_belief is not None:
        from pokeuraou.ots_belief import sp_belief_config

        try:
            sp_belief_config(args.sp_belief)
        except ValueError as problem:
            ap.error(str(problem))

    pool = load_pool(resolve_pool(args.pool, args.regulation))
    reg = pool.reg
    register_mega_stones(reg)
    loc = localiser(reg, args.locale)
    say = (lambda text: None) if args.quiet else (lambda text: print(text, file=sys.stderr))

    # The leaf.
    if args.hp_share:
        raise SystemExit("--hp-share is stopped: the hp-share leaf returns as an arm of the Rust "
                         "inference server in IKA-460 step 4")
    config = AgentConfig.resolve(
        reg, value=args.value, q_model=args.q_model, vpq_model=args.vpq_model,
        width_only=args.width_only, oracle_width=oracle_width_for(args.oracle),
        rank_fill=args.rank_fill, search=args.search, sm_prior=args.sm_prior,
        sm_root=args.sm_root, sm_pipe=args.sm_pipe, sm_trees=args.sm_trees,
        sm_async_oracle=args.sm_async_oracle, sm_lanes=args.sm_lanes, sm_vloss=args.sm_vloss)
    args.vpq_model = config.vpq  # the shipped VPQ, when left off and there
    # IKA-363: the forward passes on the machine's server; no CUDA context here.
    served = build_served_arms(reg, config, say, inference=args.inference)
    address, evaluate, encoder, name = served.address, served.evaluate, served.encoder, served.name
    say(f"leaf on the inference server {address}")

    # The menus.
    q_path = config.q_path
    fill, q_files = install_menus(config.rank_fill, q_path, encoder, address, say)

    threads, cores = resolve_cores(args.threads, args.cores, args.clock)
    humanplay.use_threads(threads)
    selection_reading, selection_seconds = resolve_selection(args, evaluate)
    if selection_reading is not None:
        from pokeuraou import selection_deep

        readers = args.selection_workers if args.selection_workers is not None else (
            os.cpu_count() or 2)
        if readers > 1:
            # Made for each selection and closed after it: no idle workers through the moves.
            selection_deep.use_reader(selection_deep.LazyPoolReader(
                reg, readers,
                humanplay.worker_spec(
                    address=address, q_path=q_path if qrank.is_q(fill) else None,
                    vp_address=address if args.vpq_model is not None else None),
                rank_fill=fill))
        say(f"selection read {selection_reading} on {max(readers, 1)} process(es)"
            + (f" for at most {selection_seconds:g} s" if selection_seconds else " (its stages)"))
    else:
        say("selection: the leaf's one estimate of each cell")
    halt = humanplay.MemoryBrake()
    agent = humanplay.Agent(
        reg=reg, evaluate=evaluate, name=name, seconds=args.seconds, cores=cores,
        clock=args.clock, rank_fill=fill, bench_drop=args.bench_drop,
        width_only=args.width_only, max_levels=args.max_levels or None,
        oracle=config.oracle_width, halt=halt,
        ponder=args.ponder == "on", ponder_seconds=args.ponder_seconds,
        selection_reading=selection_reading, selection_seconds=selection_seconds,
        search=config.search, sm_prior=config.sm_prior, sm_root=config.sm_root,
        sm_pipe=config.sm_pipe, sm_oracle_free_ms=config.sm_oracle_free_ms,
        sm_oracle_ms=config.sm_oracle_ms, sm_skip_done=config.sm_skip_done,
        sm_trees=config.sm_trees, sm_async_oracle=config.sm_async_oracle,
        sm_lanes=config.sm_lanes, sm_vloss=config.sm_vloss, sm_skip_live=config.sm_skip_live,
        sm_skip_still=config.sm_skip_still,
    )
    if config.reads_q_below_root:
        install_deepening_q(q_path, encoder, address, say)
    say(f"agent: leaf {name} / menus {fill}" + (f" ({', '.join(q_files)})" if q_files else "")
        + f" / {args.seconds:g} s a move on {cores} core(s), {args.clock} clock, {threads} thread(s)"
        + f" / {config.describe_search()}"
        + f" / oracle {args.oracle} / guard {args.max_levels or MAX_LEVELS}"
        + (f" / depth discount {agent.discount:g}" if agent.discount is not None else "")
        + (" / width only" if args.width_only else "")
        + (f" / ponder (up to {args.ponder_seconds:g} s)" if args.ponder == "on" else "")
        + " / bench hidden")

    server = None
    if args.view or args.live_out is not None:
        sink = liveview.FileSink(args.live_out) if args.live_out is not None else None
        server = liveview.LiveServer(
            args.view_host, args.view_port if args.view else 0, sink=sink,
            sprite_url=args.sprite_url,
            links={"analysis-url": args.analysis_url} if args.analysis_url else None,
        ).start()
        if args.view:
            print(f"画面: {server.url}", file=sys.stderr)
            if args.open_browser:
                webbrowser.open(server.url)
    watch = memory_watch(
        analysis.Limits(rss_gb=args.max_rss_gb, free_gb=args.min_free_gb, gpu_gb=args.max_gpu_gb,
                        hard_free_gb=args.hard_free_gb),
        halt, lambda text: print(text, file=sys.stderr),
        emit=None if server is None else server.listener,
    )
    person = _person(args.person, reg, loc, args.seed, server)
    hidden = hidden_sp_setup(args, reg, config, say) if args.hidden_sp else None
    for n in range(args.games):
        index = args.game_index + n
        if server is not None:
            # The page's end card says whether another game follows (IKA-349); its links to
            # the analysis page name the game by its index in the record (IKA-356).
            server.listener("session", {"game": n, "games": args.games, "gamesLeft": args.games - n - 1,
                                        "gameIndex": index})
        if args.human_team_file or args.agent_team_file:
            if not (args.human_team_file and args.agent_team_file):
                raise SystemExit("give both --human-team-file and --agent-team-file")
            human, mine = load_roster(args.human_team_file), load_roster(args.agent_team_file)
        elif args.human_team is not None or args.agent_team is not None:
            if args.human_team is None or args.agent_team is None:
                raise SystemExit("give both --human-team and --agent-team")
            human, mine = _team(pool, args.human_team), _team(pool, args.agent_team)
        else:
            import numpy as np

            _k, a, b = draw_pair(np.random.default_rng([args.seed, index]), pool.pairs)
            human, mine = pool.teams[a], pool.teams[b]
        agent_side = 1 - args.human_side
        teams = (mine, human) if agent_side == 0 else (human, mine)
        started = time.perf_counter()
        on_move = None
        if args.current_out is not None:
            def on_move(pos, seen, leads, index=index, you=1 - agent_side, teams=teams):  # noqa: ANN001, ANN202
                analysis.write_point(args.current_out, analysis.point_json(
                    reg, pos, you, seen, leads, teams,
                    label=f"進行中の局 {index}・ターン {pos.turn}",
                ))
        hidden_kwargs = {} if hidden is None else hidden_sp_game(
            hidden, agent, mine, human, agent_side, selection_seconds, say)
        payload, clock, game = humanplay.play(
            agent, person, teams, agent_side=agent_side, seed=args.seed, game_index=index,
            max_turns=args.max_turns, loc=loc,
            out=None if args.quiet or args.person == "web" else sys.stdout,
            listener=None if server is None else server.listener, interval_ms=args.interval_ms,
            on_move=on_move, **hidden_kwargs,
        )
        payload["pool"] = {"id": pool.id, "sha256": pool.sha256}
        if q_files:
            payload["qModel"] = q_files
        clock["gameSeconds"] = round(time.perf_counter() - started, 3)
        humanplay.write_line(args.out, payload)
        humanplay.write_line(humanplay.clock_path(args.out), clock)
        if args.save_match is not None:
            try:
                saved = save_human_match(payload, reg, loc, args.save_match, index, args.games)
                print(f"棋譜（pokeuraou-match-v2）: {saved}", file=sys.stderr)
            except Exception as exc:  # noqa: BLE001 - keep playing remaining games
                print(f"警告: 棋譜を保存できませんでした ({type(exc).__name__}: {exc})", file=sys.stderr)
        outcome = payload["outcome"]
        you = 1 - agent_side
        result = ("引き分け・打ち切り" if outcome is None
                  else "あなたの勝ち" if (outcome > 0.5) == (you == 0) else "あなたの負け")
        moves = [d for d in clock["decisions"] if d["kind"] == "move"]
        ratios = [d["ratio"] for d in moves]
        print(
            f"game {index}: {result} ({payload['endReason']}, {payload['turns']} turns). "
            f"agent moves {len(moves)}, seconds/budget "
            + (f"mean {sum(ratios) / len(ratios):.3f} min {min(ratios):.3f} max {max(ratios):.3f}"
               if ratios else "-")
            + f"; written to {args.out}",
            file=sys.stderr,
        )
        del game
    watch.close()
    if server is not None:
        if server.sink is not None:
            server.sink.close()
        if args.view and not args.quiet:
            with contextlib.suppress(EOFError, KeyboardInterrupt):
                input("画面を閉じるには Enter（Ctrl+C）> ")
        server.close()


if __name__ == "__main__":
    main()
