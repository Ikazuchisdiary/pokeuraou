"""Where a run's time goes, by stage, measured in the processes that actually run it.

The alternative was `cProfile`, and it answers a different question. A profile attributes
time to *functions*, and the stages here do not line up with functions: the branch
generation of a node is `resolve_turn` when the bridge is off and a Rust child when it is
on, and the forward pass is in this process, or in a server, or nowhere visible at all.
A profiler also stops at the process boundary, which is where two of the three things
being measured live.

So this is a handful of named stages, accumulated where the work is, and written out by
every process that took part::

    POKEURAOU_TIMING=/some/dir uv run python tools/generate_queue.py ...

Off unless that variable is set, and off is the default everywhere. A stage that is not
enabled costs a module-global check and a shared no-op object, which is why the timers can
sit on `resolve_turn` -- a hot path at 576 calls a node -- rather than only on the outside
of a run.

**Time is charged to one stage at a time.** A stage entered inside another suspends the
outer one and resumes it on the way out, so what each row holds is its own time and not
its nestings: narrowing that ranks by the leaf calls the encoder and the net, and a
narrowing row that quietly contained them would make encode and forward appear twice in a
table whose whole purpose is to add up. What is left over -- elapsed minus the rows -- is
the simulator bridge, the I/O and the interpreter, and it is reported rather than assumed
to be zero.

Two clocks, and they are not the same measurement:

    wall    `perf_counter`, exact. Includes time this process spent waiting for another
    cpu     this thread's CPU seconds, from `thread_cpu`. Off Windows that is
            `time.thread_time`. On Windows `thread_time` advances in 15.625 ms steps
            whatever `get_clock_info` claims (19 distinct values in a 0.3 s busy loop), and
            the steps land on the short rows after a wait: IKA-452 measured a `rust.score`
            call at 0.209 ms wall and 0.603 ms CPU, where the cycle count said 0.100 ms. So
            on Windows (timing on) the CPU is the thread's cycle count from
            `QueryThreadCycleTime` divided by a rate measured at start-up
            (`calibrate_cycles_per_second`, error under 0.3% against a long window, IKA-454).
            A call's CPU is then at most its wall time, and a row above that
            (`CPU_OVER_WALL_TOLERANCE`) is a clock fault that `profile_stages` reports.
            Read it per call, not only as a total

The process totals come from `psutil` instead, which reads the kernel's own cumulative
counters and does not have that problem. Children are counted separately, because the Rust
node is a child and its CPU is not this process's.

Three things were added for IKA-98, each because a table had been read for something it
could not say, and each off by the same rule as the rest -- a decorator hands the function
back, a context manager is the shared no-op, a call is a module-global check:

    purpose     what a stage's work was *for*, when one stage serves several callers.
                `rust.fill` is one row for the leaf ranking, a node's matrix and a hidden
                bench's dirty cells, and those are three different fixes (IKA-108, -105)
    decision    which decision the work belongs to, so a count can be read per decision
                (forward passes, completions, fills, LPs). Counts do not move with how
                busy the machine is, which is why they are the part of a shared-machine
                run that can be quoted
    startup     the wall clock from this module's import to the first game, as a row
                of its own. It was inside "the rest", and IKA-97 named 28.8% of a 40-game
                run "startup" without having measured it; it was, and it would not have
                been in a two-hour run, and the table could not tell the two apart
"""

from __future__ import annotations

import atexit
import functools
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: Directory each process drops its report into. Unset means every timer here is a no-op.
ENV_DIR = "POKEURAOU_TIMING"

#: What a fill of the Rust node can be for. `other` is everything no caller named, so the
#: purposes always add up to the whole: the replacement and self-switch nodes, the analyser.
PURPOSES = ("rank", "matrix", "dirty", "other")

#: IKA-258's rows: where a pool worker's clock went that no earlier row named.
WORKER_STAGES = (
    "selection",        # a game's four each side and bench priors: the solve read, the draw
    "selection.solve",  # solving a pair's selection game, minus the encode/forward inside it
    "record",           # a finished game's JSON and its line in the file
    "completions",      # the hidden bench's completions at a node (hidden.completions)
    "position.json",    # Position.to_json, wherever it is called (a request, a record)
    "position.parse",   # Position.from_json, wherever it is called (an answer)
    "rust.turn",        # a turn through the port (engine.turn), the wait included
    "rust.needed",      # the replacement check before every decision, the wait included
    "rust.leads",       # the leads' switch-ins (a game's start, the selection solve)
    "rust.replacements",  # the replacement phase
    "rust.game",        # a game's turns in one crossing (IKA-458 stage 3.6b)
    "rust.resume",     # a paused turn resumed
    "rust.alternatives",  # a pause's alternatives, encoded or not
    "rust.bind",        # the bind columns Encoder.encode_positions asks the port for (IKA-429)
    # A Q rank fill's request (IKA-339), in the order a request makes them:
    "rust.menus",       # a move node's two menus by the Q in one crossing (IKA-457 stage 2.3)
    "rust.qfeatures",   # the port's per-candidate features (RustNode.qfeatures, IKA-350), the wait included
    "q.arrays",         # the actions' encoding, the arrays and their copy into the block
    "serve.q",          # from sending the Q request to having the matrices (RemoteQ)
)

#: The stages, in the order a report prints them. Named here rather than created on first
#: use so that a report always has every row -- a stage missing because it never ran and a
#: stage missing because nobody instrumented it look identical otherwise, and the second
#: one is the mistake this module exists to avoid.
STAGES = (
    "startup",       # this module's import to the first game (see `decided`)
    "narrow",        # building the candidate menus, minus any leaf call inside them
    "branch",        # resolve_turn, in Python
    "encode",        # Encoder.encode_positions / Encoder.encode, in Python
    "forward",       # the net, in this process
    "lp",            # solve / solve_bayesian
    "belief",        # belief_payoffs' own Python: the per-completion copies, spans, folds
    # The self-switch node's own Python (IKA-150), minus the encode/forward inside it:
    "selfswitch.resume",    # resume_alternatives: every option's rest of the turn, per world
    "selfswitch.complete",  # the opponent's completions, and the pause rebuilt in each
    "selfswitch.leaves",    # turn_leaves (a nested pause's options included), fast-path copies
    "selfswitch.fold",      # folding the leaf values into scores, the argmax, the record
    "rust.fill",     # a node asked of the Rust child, and the wait for its header
    "rust.ask",      # building the request's JSON, here
    "rust.header",   # reading the answer's JSON, here
    "rust.body",     # getting the encoded leaves: off the pipe, or out of the shared block
    "rust.unpack",   # turning the header and blob into arrays, spans and folds
    "rust.resolve",  # advancing a real turn through the child
    "rust.score",    # the damage ranking, through the child
    "rust.child.resolve",  # what the child says it spent resolving  (its own clock)
    "rust.child.encode",   # what the child says it spent encoding   (its own clock)
    "rust.child.bind",     # ... of which the bind columns (IKA-429)  (its own clock)
    "rust.child.parse",    # ... reading the request's JSON          (its own clock)
    "rust.child.header",   # ... building and serialising the header (its own clock)
    "serve.copy",    # laying an encoded batch into the shared block
    "serve.wait",    # from sending the control line to having the answer
    "server.held",   # the serving side, working  (its own counter)
    "server.queue",  # the serving side, queueing (its own counter)
    "refused",       # filling the cells the port declined, in one call a node
    # What a worker does outside the search, and the Python around every crossing that no
    # row above held (IKA-258): each of these was in "the rest" or inside `rust.fill`.
    *WORKER_STAGES,
    # One fill's whole call here (header, body, unpack and the wait), by what it was for...
    *(f"rust.fill@{name}" for name in PURPOSES),
    # ...and what the child says that fill cost it, all four of its clocks together.
    *(f"rust.child@{name}" for name in PURPOSES),
)

#: The purpose rows, which split `rust.fill` and the `rust.child.*` rows by caller.
PURPOSE_ROWS = tuple(name for name in STAGES if "@" in name)

#: Rows that repeat time another row already holds, and so are never added into a total.
#: `rust.child.*` is the child's own account of a span this process spent inside
#: `rust.fill`, and `server.*` is the serving thread's own account of what it spent inside
#: `forward`. Both are worth printing -- they say what the wait was *for* -- and adding
#: either to the rows beside it would count the same seconds twice. The purpose rows are
#: `rust.fill` and its nestings cut the other way, so they are borrowed for the same reason.
BORROWED = frozenset(
    {"rust.child.resolve", "rust.child.encode", "rust.child.bind", "rust.child.parse",
     "rust.child.header",
     "server.held", "server.queue", "refused", *PURPOSE_ROWS}
)

#: Counts that are also kept per purpose, as `name@purpose`: the rows the net scored and
#: the passes it took to score them, and the fills of the Rust node with their size.
PURPOSED = frozenset({"leaves", "forward.passes", "fills", "fill.cells", "fill.leaves"})


class _Off:
    """What `stage()` hands back when timing is off: enter, exit, nothing else."""

    __slots__ = ()

    def __enter__(self) -> _Off:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


_OFF = _Off()

#: Per thread: [stage, wall it last resumed at, cpu it last resumed at], innermost last.
#:
#: Thread-local because the inference server answers each connection on its own thread and
#: `thread_time` is per thread. One shared stack would interleave two threads' nestings and
#: pop the wrong entry, which is not a slightly wrong number -- it is a negative one.
_LOCAL = threading.local()


def _stack() -> list[list[Any]]:
    found = getattr(_LOCAL, "stack", None)
    if found is None:
        found = _LOCAL.stack = []
    return found


class _Stage:
    """One named stage's running totals, and its own context manager.

    No per-entry state lives here: the clock a nesting started on is on the stack, so one
    shared object can be entered from inside itself without losing the outer entry.
    """

    __slots__ = ("calls", "cpu", "name", "wall")

    def __init__(self, name: str) -> None:
        self.name = name
        self.wall = 0.0
        self.cpu = 0.0
        self.calls = 0

    def __enter__(self) -> _Stage:
        wall = time.perf_counter()
        cpu = thread_cpu()
        stack = _stack()
        if stack:
            outer = stack[-1]
            outer[0].wall += wall - outer[1]
            outer[0].cpu += cpu - outer[2]
            if REGIONS:
                _charge_region(outer[0].name, wall - outer[1], cpu - outer[2], 0)
        stack.append([self, wall, cpu])
        self.calls += 1
        if REGIONS:
            _charge_region(self.name, 0.0, 0.0, 1)
        return self

    def __exit__(self, *_exc: object) -> bool:
        wall = time.perf_counter()
        cpu = thread_cpu()
        stack = _stack()
        mine = stack.pop()
        mine[0].wall += wall - mine[1]
        mine[0].cpu += cpu - mine[2]
        if REGIONS:
            _charge_region(mine[0].name, wall - mine[1], cpu - mine[2], 0)
        if stack:
            outer = stack[-1]
            outer[1] = wall
            outer[2] = cpu
        return False


class _Purpose:
    """One named purpose, as a context manager. Per-entry state lives on the thread's stack."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> _Purpose:
        _purposes().append(self.name)
        return self

    def __exit__(self, *_exc: object) -> bool:
        _purposes().pop()
        return False


def _purposes() -> list[str]:
    found = getattr(_LOCAL, "purposes", None)
    if found is None:
        found = _LOCAL.purposes = []
    return found


ON = bool(os.environ.get(ENV_DIR))


def calibrate_cycles_per_second(
    counter: Callable[[], int], spans: int = 20, span: float = 0.005
) -> float:
    """Cycles per second of a thread's cycle counter, from the least-interrupted spin.

    It spins `spans` times for `span` seconds each and reads the cycles the counter advanced
    over the `perf_counter` time that passed. A spin that was descheduled in the middle has
    run fewer cycles than the wall clock says, so the rate it gives is too low and the CPU
    seconds made from it too high. The fastest spin is the one that was not interrupted,
    and that is the one kept.

    Why not one long spin: IKA-452 calibrated over 0.3 s, and with 21 workers on 16
    logical cores some of those spins were off by up to +65% (measured IKA-454, a 0.3 s
    spin: median -3.9%, worst +65.2% from the true rate; this form: +0.0%, worst +1.2%
    for 10 x 10 ms and +0.1%, worst +0.2% for 20 x 5 ms, both with 21 busy processes beside
    it). The counter ticks at a constant rate: over 3 s windows its cycles per
    `thread_time` second were 4,679-4,705 MHz idle and 4,664-4,811 MHz under load.
    """
    best = 0.0
    for _ in range(spans):
        t0 = time.perf_counter()
        c0 = counter()
        t1 = t0
        while t1 - t0 < span:
            t1 = time.perf_counter()
        rate = (counter() - c0) / (t1 - t0)
        best = max(best, rate)
    return best


def _windows_cycle_clock() -> tuple[Callable[[], float], float]:
    """This thread's CPU seconds on Windows, from `QueryThreadCycleTime`, and its rate.

    `time.thread_time` is `GetThreadTimes`, which the kernel advances in 15.625 ms steps
    whatever its 100 ns unit says. This counts the cycles the thread has run instead, which
    the kernel keeps exactly, and divides by a rate measured here (see
    `calibrate_cycles_per_second`). Called with the pseudo handle for the current thread,
    so it reads the calling thread in every thread. The DLL is loaded as `PyDLL`, which
    keeps the GIL through the call, and each read has its own result cell, so two threads
    cannot overwrite each other's value between the call and the read.
    """
    import ctypes

    kernel = ctypes.PyDLL("kernel32")
    query = kernel.QueryThreadCycleTime
    query.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    query.restype = ctypes.c_int
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    handle = kernel.GetCurrentThread()
    cell, address = ctypes.c_ulonglong, ctypes.addressof

    def cycles() -> int:
        out = cell()
        query(handle, address(out))
        return out.value

    rate = calibrate_cycles_per_second(cycles)

    def seconds() -> float:
        out = cell()
        query(handle, address(out))
        return out.value / rate

    return seconds, rate


def _choose_cpu_clock() -> tuple[Callable[[], float], str, float]:
    """The clock the stages' CPU column reads, its name, and its cycle rate (0 if none).

    Windows with timing on: the cycle counter. Anywhere else, and whenever timing is off
    (so a normal run does not pay the 0.1 s calibration): `time.thread_time`, which is exact
    where the OS keeps thread CPU time to the nanosecond.
    """
    if ON and sys.platform == "win32":
        try:
            seconds, rate = _windows_cycle_clock()
        except (OSError, AttributeError, ValueError):
            pass
        else:
            return seconds, "thread_cycles", rate
    return time.thread_time, "thread_time", 0.0


#: The one place this module reads the thread's CPU. Nothing else here calls
#: `time.thread_time`: a second clock in the same table would put two scales side by side.
thread_cpu, CPU_CLOCK, CYCLES_PER_SECOND = _choose_cpu_clock()

#: How far a row's CPU per call may sit above its wall time per call before the table
#: calls it a clock fault. One thread cannot run longer than the wall clock says, so a
#: higher ratio is the clock or its rate being wrong. The calibration above is within 0.3%
#: at the worst measured (IKA-454), and the per-call CPU and wall are read at slightly
#: different instants, so 5% is far from noise and still catches the 10% of IKA-452.
CPU_OVER_WALL_TOLERANCE = 0.05

_STAGES: dict[str, _Stage] = {name: _Stage(name) for name in STAGES} if ON else {}
_COUNTS: dict[str, int] = {}
_PURPOSE_OBJECTS: dict[str, _Purpose] = {}
_STARTED = time.perf_counter()
_STARTED_CPU = thread_cpu()

#: The decision now being charged: [kind, details, wall it opened at, the stage totals and
#: the counts as they stood then]. None before the first one and between none at all.
_OPEN: list[Any] = [None]
#: Closed decisions, summed by kind: {"n", "wall", "stages": {name: [wall, calls]}, "counts"}.
_DECISIONS: dict[str, dict[str, Any]] = {}
#: The process's CPU seconds (every thread, from the kernel) when startup ended.
_STARTUP_CPU: list[float] = []
#: Whether this process's leaf is a server's: set by `RemoteValue` when one is built.
_SERVED: list[bool] = [False]


#: IKA-258: count calls that repeat an input already seen in the same decision stretch.
#: Its own switch on top of `POKEURAOU_TIMING`, because hashing every request and every
#: leaf row is not free: a run that counts is a run whose clock is not read.
ENV_DUPES = "POKEURAOU_TIMING_DUPES"
DUPES = ON and bool(os.environ.get(ENV_DUPES))
#: kind -> the keys seen since the stretch opened. Cleared by `decided`.
_SEEN: dict[str, set[Any]] = {}


def repeat(kind: str, key: Any, n: int = 1) -> bool:
    """Count `n` calls of `kind` on input `key`; True when this stretch saw `key` already.

    Counted as `dup.<kind>.calls` and `dup.<kind>.repeat`, so they land in the per-decision
    table beside everything else. A stage timer cannot see a call made twice on the same
    input -- both calls look like work -- and that is the waste a cache would remove.
    """
    if not DUPES:
        return False
    seen = _SEEN.setdefault(kind, set())
    count(f"dup.{kind}.calls", n)
    if key in seen:
        count(f"dup.{kind}.repeat", n)
        return True
    seen.add(key)
    return False


#: IKA-264: which caller sent a key first in this stretch, so a repeat names both ends.
_FIRST: dict[str, dict[Any, str]] = {}
#: The exchange's own modules: a caller is the first frame outside them.
_PLUMBING = frozenset(
    {"timing.py", "engine_client.py", "engine.py", "position.py", "inference.py", "functools.py"}
)

#: IKA-264: called at every decision boundary, timing on or off -- what a cache that
#: lives one decision forgets on.
_ON_DECIDED: list[Callable[[], None]] = []


def on_decided(hook: Callable[[], None]) -> None:
    """Run `hook` at every `decided` call from now on (once, however often asked)."""
    if hook not in _ON_DECIDED:
        _ON_DECIDED.append(hook)


def caller(depth: int = 3) -> str:
    """`module.function` of the first `depth` frames outside the exchange's own modules,
    innermost first, joined by `<`. For the repeat counts only: walking the stack is not free.
    """
    frame = sys._getframe(1)
    names: list[str] = []
    while frame is not None and len(names) < depth:
        name = os.path.basename(frame.f_code.co_filename)
        if name not in _PLUMBING:
            names.append(f"{name.removesuffix('.py')}.{frame.f_code.co_name}")
        frame = frame.f_back
    return "<".join(names) or "?"


def repeat_where(kind: str, key: Any, n: int = 1, where: str | None = None) -> bool:
    """`repeat`, and the same counts by caller (IKA-264): `dup.<kind>.calls@<caller>` and
    `dup.<kind>.repeat@<first caller> >> <this caller>`. `where` saves the stack walk
    when one call counts many keys."""
    if not DUPES:
        return False
    if where is None:
        where = caller()
    again = repeat(kind, key, n)
    first = _FIRST.setdefault(kind, {})
    count(f"dup.{kind}.calls@{where}", n)
    if again:
        count(f"dup.{kind}.repeat@{first.get(key, '?')} >> {where}", n)
    else:
        first[key] = where
    return again


#: IKA-32: which part of a decision a stage's time was spent in -- the menus, a hidden
#: node's completions, a depth-2 pass's sub-games -- because what may run beside what is a
#: property of the part, not of the stage (`rust.fill` is a cell-parallel matrix in one
#: part and a completion-parallel dirty fill in another). Its own switch on top of
#: `POKEURAOU_TIMING`: it reads the Rust child's CPU from the kernel at every part's edge.
ENV_REGIONS = "POKEURAOU_TIMING_REGIONS"
REGIONS = ON and bool(os.environ.get(ENV_REGIONS))
#: "part" -> [wall, cpu, calls, child cpu], each the part's OWN time (an inner part
#: suspends it, as a stage suspends its outer one); "part|stage" -> [wall, cpu, calls, 0],
#: the stage's time spent while that part was the innermost; "part|#count" -> [n, 0, 0, 0].
#: "-" is no part at all. Process-wide rather than per thread: parts are entered on the main
#: thread only, and a stage the pipe's reader thread times belongs to the part waiting on it.
_REGION_ROWS: dict[str, list[float]] = {}
#: [part, wall, cpu, child cpu] it last resumed at, innermost last.
_REGION_STACK: list[list[Any]] = []
#: The Rust children whose CPU a part is charged with (`child_process`).
_CHILDREN: list[Any] = []


def _region_name() -> str:
    return _REGION_STACK[-1][0] if _REGION_STACK else "-"


def _charge_region(stage_name: str, wall: float, cpu: float, calls: int) -> None:
    row = _REGION_ROWS.setdefault(f"{_region_name()}|{stage_name}", [0.0, 0.0, 0, 0.0])
    row[0] += wall
    row[1] += cpu
    row[2] += calls


def _children_cpu() -> float:
    spent = 0.0
    for child in _CHILDREN:
        try:
            times = child.cpu_times()
        except Exception:  # noqa: BLE001, S112 - a child that is gone has stopped spending
            continue
        spent += float(times.user + times.system)
    return spent


def child_process(pid: int) -> None:
    """Charge this child's CPU (a Rust node) to the parts it works in. Only with regions."""
    if not REGIONS:
        return
    try:
        import psutil

        _CHILDREN.append(psutil.Process(pid))
    except Exception:  # noqa: BLE001 - a report is never worth failing a run for
        return


class _Region:
    """One named part of a decision, as a context manager (`region`)."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> _Region:
        wall, cpu, child = time.perf_counter(), thread_cpu(), _children_cpu()
        _split_stage(wall, cpu)
        if _REGION_STACK:
            _charge_own(_REGION_STACK[-1], wall, cpu, child)
        else:
            _charge_outside(wall, cpu, child)
        _REGION_STACK.append([self.name, wall, cpu, child])
        _REGION_ROWS.setdefault(self.name, [0.0, 0.0, 0, 0.0])[2] += 1
        return self

    def __exit__(self, *_exc: object) -> bool:
        wall, cpu, child = time.perf_counter(), thread_cpu(), _children_cpu()
        _split_stage(wall, cpu)
        _charge_own(_REGION_STACK.pop(), wall, cpu, child)
        if _REGION_STACK:
            outer = _REGION_STACK[-1]
            outer[1], outer[2], outer[3] = wall, cpu, child
        else:
            _OUTSIDE[1], _OUTSIDE[2], _OUTSIDE[3] = wall, cpu, child
        return False


def _split_stage(wall: float, cpu: float) -> None:
    """Charge the running stage up to a part's edge, so each side of it gets its own share.

    The stage's own totals are the same either way: its time is only cut in two.
    """
    stack = _stack()
    if stack:
        top = stack[-1]
        top[0].wall += wall - top[1]
        top[0].cpu += cpu - top[2]
        _charge_region(top[0].name, wall - top[1], cpu - top[2], 0)
        top[1] = wall
        top[2] = cpu


def _charge_own(entry: list[Any], wall: float, cpu: float, child: float) -> None:
    row = _REGION_ROWS.setdefault(entry[0], [0.0, 0.0, 0, 0.0])
    row[0] += wall - entry[1]
    row[1] += cpu - entry[2]
    row[3] += child - entry[3]


#: The time outside every part, as a part named "-": it resumes where the last one ended.
_OUTSIDE: list[Any] = ["-", time.perf_counter(), thread_cpu(), 0.0]


def _charge_outside(wall: float, cpu: float, child: float) -> None:
    _charge_own(_OUTSIDE, wall, cpu, child)


def _settle_outside() -> None:
    """Bring the "-" part up to now, so a decision's delta holds its own outside time."""
    if not REGIONS or _REGION_STACK:
        return
    wall, cpu, child = time.perf_counter(), thread_cpu(), _children_cpu()
    _charge_outside(wall, cpu, child)
    _OUTSIDE[1], _OUTSIDE[2], _OUTSIDE[3] = wall, cpu, child


_REGION_OBJECTS: dict[str, _Region] = {}


def region(name: str) -> Any:
    """A context manager naming the part of a decision its body is, or a no-op when off.

    Nothing about the work changes: it is the stage clocks cut the other way (IKA-32).
    """
    if not REGIONS:
        return _OFF
    found = _REGION_OBJECTS.get(name)
    if found is None:
        found = _REGION_OBJECTS[name] = _Region(name)
    return found


#: IKA-258: sample the main thread's stack this many times a second, into the report.
#: Zero (the default) starts no thread. Only with timing on.
ENV_SAMPLE = "POKEURAOU_SAMPLE_HZ"
_SAMPLES: dict[str, dict[str, int]] = {"self": {}, "own": {}, "inclusive": {}}
_SAMPLE_TICKS = [0]
#: Set to stop the sampler (a test's; a worker's stops with the process).
_SAMPLER_STOP = threading.Event()
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


#: code object -> (its name in a report, whether it is this package's). Once per code.
_CODES: dict[Any, tuple[str, bool]] = {}


def _frame_name(code: Any) -> tuple[str, bool]:
    found = _CODES.get(code)
    if found is None:
        path = code.co_filename
        found = _CODES[code] = (
            f"{os.path.basename(path)}:{code.co_name}",
            os.path.dirname(os.path.abspath(path)) == _PACKAGE_DIR,
        )
    return found


#: IKA-339: with this set as well as `ENV_SAMPLE`, the sampler also reads every Python
#: thread's CPU seconds at each tick and sums them by thread (numbers taken out of the
#: name, so 24 serving threads are one row), with what was spent before the first decision
#: (or a server's `ready`) apart. It says which threads a process's CPU is on -- a server's
#: serving threads against its main thread and the sampler itself.
#:
#: It does not say where in a thread the CPU went, and a first version that charged each
#: tick's CPU to the frame the thread was in at the tick was wrong in exactly the threads
#: in question: a thread that works for a millisecond and then blocks is found blocked,
#: so a worker's tick showed 37% of its CPU in `threading.wait` and a server's 63% in
#: `socket.readinto`, where the stages' own `thread_time` put next to nothing. Where the
#: CPU goes inside a thread is the stages' `cpu` column. Off unless set.
ENV_SAMPLE_CPU = "POKEURAOU_SAMPLE_CPU"
#: Kernel CPU seconds by thread kind, over the ticks.
_CPU_SAMPLES: dict[str, dict[str, float]] = {"thread": {}}


class _ThreadClock:
    """Another thread's CPU seconds, read from the sampler's thread (IKA-339):
    `GetThreadTimes` on Windows, the thread's POSIX CPU clock elsewhere."""

    def __init__(self) -> None:
        self._handles: dict[int, Any] = {}
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            self._ctypes = ctypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self._open = kernel.OpenThread
            self._open.restype = wintypes.HANDLE
            self._open.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            self._times = kernel.GetThreadTimes
            self._times.argtypes = (wintypes.HANDLE, *(ctypes.POINTER(ctypes.c_ulonglong),) * 4)
            self._close = kernel.CloseHandle
            self._filetimes = [ctypes.c_ulonglong() for _ in range(4)]

    def read(self, thread: threading.Thread) -> float | None:
        """The CPU seconds the thread has spent, or None."""
        if sys.platform != "win32":
            try:
                return time.clock_gettime(time.pthread_getcpuclockid(thread.ident))
            except (OSError, AttributeError, TypeError):
                return None
        native = thread.native_id
        if native is None:
            return None
        handle = self._handles.get(native)
        if handle is None:
            handle = self._open(0x0800, False, native)  # THREAD_QUERY_LIMITED_INFORMATION
            if not handle:
                return None
            self._handles[native] = handle
        if not self._times(handle, *(self._ctypes.byref(f) for f in self._filetimes)):
            return None
        # FILETIMEs: creation, exit, kernel, user, in 100 ns.
        return (self._filetimes[2].value + self._filetimes[3].value) / 1e7

    def forget(self, alive: set[int]) -> None:
        """Close the handles of threads that have gone."""
        for native in [n for n in self._handles if n not in alive]:
            self._close(self._handles.pop(native))


def _thread_kind(name: str) -> str:
    """A thread's name without its numbers: 24 serving threads are one row."""
    import re

    return re.sub(r"[0-9]+", "N", name)


def _cpu_tick(clock: _ThreadClock, last: dict[int, float]) -> None:
    """Add each thread's CPU since the last tick to its kind's row."""
    kinds = _CPU_SAMPLES["thread"]
    alive: set[int] = set()
    for thread in threading.enumerate():
        ident = thread.ident
        if ident is None:
            continue
        if thread.native_id is not None:
            alive.add(thread.native_id)
        now = clock.read(thread)
        if now is None:
            continue
        before = last.get(ident)
        last[ident] = now
        if before is None or now <= before:
            continue
        kind = _thread_kind(thread.name)
        if not _STARTUP_CPU:
            kind = f"(startup) {kind}"
        kinds[kind] = kinds.get(kind, 0.0) + (now - before)
    if sys.platform == "win32":
        clock.forget(alive)


def _sample_loop(hz: float, target: int) -> None:
    """Every 1/hz seconds, where the main thread is: its innermost frame (`self`), its
    innermost frame in this package (`own`, so numpy and json are charged to the caller
    that asked for them) and every function on its stack once (`inclusive`). With
    `ENV_SAMPLE_CPU`, also every thread's CPU since the last tick (`_cpu_tick`)."""
    every = 1.0 / hz
    selfs, owns, inclusive = _SAMPLES["self"], _SAMPLES["own"], _SAMPLES["inclusive"]
    clock = _ThreadClock() if SAMPLE_CPU else None
    last: dict[int, float] = {}
    while not _SAMPLER_STOP.wait(every):
        if clock is not None:
            _cpu_tick(clock, last)
        frame = sys._current_frames().get(target)  # noqa: SLF001 - the sampler's whole job
        if frame is None:
            continue
        _SAMPLE_TICKS[0] += 1
        leaf = _frame_name(frame.f_code)[0]
        selfs[leaf] = selfs.get(leaf, 0) + 1
        mine = None
        names: set[str] = set()
        while frame is not None:
            name, ours = _frame_name(frame.f_code)
            names.add(name)
            if mine is None and ours:
                mine = name
            frame = frame.f_back
        if mine is not None:
            owns[mine] = owns.get(mine, 0) + 1
        for name in names:
            inclusive[name] = inclusive.get(name, 0) + 1


SAMPLE_CPU = ON and bool(os.environ.get(ENV_SAMPLE_CPU))


def _start_sampler() -> float:
    hz = float(os.environ.get(ENV_SAMPLE) or 0) if ON else 0.0
    if hz > 0:
        threading.Thread(
            target=_sample_loop, args=(hz, threading.main_thread().ident), daemon=True,
            name="pokeuraou-sampler",
        ).start()
    return hz


SAMPLE_HZ = _start_sampler()


def stage(name: str) -> Any:
    """A context manager that charges its body to `name`, or a no-op when timing is off."""
    if not ON:
        return _OFF
    found = _STAGES.get(name)
    if found is None:
        found = _STAGES[name] = _Stage(name)
    return found


def purpose(name: str) -> Any:
    """A context manager naming what the work inside it is for, or a no-op when off.

    Nothing is timed by this. A stage that serves several callers reads the innermost
    purpose in force when it charges a purpose row (`rust.fill@rank`) or a purposed count
    (`leaves@rank`), so the stage keeps one row and the split sits beside it. Innermost
    wins: the dirty cells of a hidden bench are filled from inside a node's matrix, and
    they are the dirty cells.
    """
    if not ON:
        return _OFF
    found = _PURPOSE_OBJECTS.get(name)
    if found is None:
        found = _PURPOSE_OBJECTS[name] = _Purpose(name)
    return found


def labelled(name: str) -> Callable[[Callable], Callable]:
    """`purpose` for a whole function; the function itself, untouched, when timing is off."""

    def wrap(function: Callable) -> Callable:
        if not ON:
            return function
        here = purpose(name)

        @functools.wraps(function)
        def inner(*args: Any, **kwargs: Any) -> Any:
            with here:
                return function(*args, **kwargs)

        return inner

    return wrap


def current_purpose() -> str:
    """The innermost purpose in force on this thread, as one of `PURPOSES`."""
    found = getattr(_LOCAL, "purposes", None)
    if not found:
        return "other"
    name = found[-1]
    return name if name in PURPOSES else "other"


def clock() -> float:
    """`perf_counter` when timing is on, 0.0 when it is off -- for a caller's own span."""
    return time.perf_counter() if ON else 0.0


def timed(name: str) -> Callable[[Callable], Callable]:
    """Charge a whole function to `name`.

    When timing is off this hands the function straight back, so a decorated hot path --
    `resolve_turn` is 576 calls a node -- costs literally nothing in a normal run rather
    than a check per call.

    Recursion is safe: an inner entry charges to the same stage, and the stack only
    accumulates once per entry, so a row is the time spent inside the stage and never the
    sum of its nestings.
    """

    def wrap(function: Callable) -> Callable:
        if not ON:
            return function
        here = stage(name)

        @functools.wraps(function)
        def inner(*args: Any, **kwargs: Any) -> Any:
            with here:
                return function(*args, **kwargs)

        return inner

    return wrap


def add(name: str, seconds: float, *, calls: int = 1) -> None:
    """Charge `seconds` to a stage that was timed somewhere this process cannot stand.

    The Rust child reports its own resolve and encode microseconds in the node header, and
    that is the only honest source for them: from here the two are one wait on a pipe.
    These rows are listed in `BORROWED` and are never added into this process's total.
    """
    if not ON or seconds <= 0:
        return
    found = _STAGES.get(name)
    if found is None:
        found = _STAGES[name] = _Stage(name)
    found.wall += seconds
    found.calls += calls
    if REGIONS:
        _charge_region(name, seconds, 0.0, calls)


def count(name: str, n: int = 1) -> None:
    """Tally something that is not a duration: refusals by reason, rows per call.

    Kept apart from the stages so that nothing here can end up in a column of
    seconds. A share of the clock and a count of events answer different
    questions, and the table prints them under different headings.

    A name in `PURPOSED` is also kept as `name@purpose`, under the purpose in force.
    """
    if not ON:
        return
    _COUNTS[name] = _COUNTS.get(name, 0) + n
    if REGIONS:
        _REGION_ROWS.setdefault(f"{_region_name()}|#{name}", [0.0, 0.0, 0, 0.0])[0] += n
    if name in PURPOSED:
        key = f"{name}@{current_purpose()}"
        _COUNTS[key] = _COUNTS.get(key, 0) + n


def decided(kind: str) -> None:
    """Close the stretch since the last call as one decision of `kind`, and open the next.

    Called right after a decision is recorded, when its kind is known -- `move`,
    `selfswitch`, `replacement` -- and at the start of each game as `between`, which is
    what the end of the last game, its record and the next game's set-up cost. Every
    second and every count between two calls therefore belongs to exactly one stretch.
    A move's stretch begins where the previous record ended, so it holds advancing the
    game to this decision as well as searching it. What is kept per kind is the change in
    every stage's clock and every count across the stretch, so a table can say "8
    forward passes a hidden decision" without any site having to know which it is in.

    Callers close one at a point where no stage is running; a stage still open would have
    its time since it last resumed charged to the next stretch instead.

    The first call only ends `startup`: the wall clock from this module's import to here,
    less any stage that ran in between, becomes that row. It is not part of "the rest".
    """
    for hook in _ON_DECIDED:
        hook()
    if not ON:
        return
    _SEEN.clear()
    _FIRST.clear()
    while REGIONS and _REGION_STACK:
        # A part an exception left open (its body raised): closed here, and counted.
        count("region.unclosed")
        _REGION_OBJECTS[_REGION_STACK[-1][0]].__exit__(None, None, None)
    _settle_outside()
    now = time.perf_counter()
    if not _STARTUP_CPU:
        _end_startup(now)
    else:
        _close(now, kind)
    _OPEN[0] = [
        set(),
        now,
        {name: (s.wall, s.calls) for name, s in _STAGES.items()},
        dict(_COUNTS),
        {key: tuple(row) for key, row in _REGION_ROWS.items()} if REGIONS else None,
    ]


def ready() -> None:
    """End `startup` without opening a decision, for a process that makes none.

    The inference server: its CPU over the time it held a request is read as whether it
    spins (IKA-106), and the seconds it spent importing torch and building a CUDA context
    are in its CPU and not in its holding. With this the reader can take them out.
    """
    if not ON or _STARTUP_CPU:
        return
    _end_startup(time.perf_counter())


def refine(detail: str) -> None:
    """Qualify the open stretch's kind: `move` becomes `move.hidden` or `move.exact`.

    A set rather than a replacement, because two nodes of one decision can disagree -- a
    match whose arms hold different leaves solves each side's game over the other's bench
    alone -- and `move.exact+hidden` says so where a last-write would not.
    """
    if not ON or _OPEN[0] is None:
        return
    _OPEN[0][0].add(detail)


def _kind(kind: str, opened: list[Any]) -> str:
    details = opened[0]
    return kind if not details else f"{kind}.{'+'.join(sorted(details))}"


def _delta(opened: list[Any], now: float) -> dict[str, Any]:
    """What the open stretch has cost so far: its wall clock, stage clocks and counts."""
    _details, started, stages, counts, regions = opened
    moved: dict[str, list[float]] = {}
    for name, found in _STAGES.items():
        wall, calls = stages.get(name, (0.0, 0))
        if found.wall != wall or found.calls != calls:
            moved[name] = [found.wall - wall, found.calls - calls]
    tallied = {
        name: value - counts.get(name, 0)
        for name, value in _COUNTS.items()
        if value != counts.get(name, 0)
    }
    out = {"wall": now - started, "stages": moved, "counts": tallied}
    if regions is not None:
        _settle_outside()
        zero = (0.0, 0.0, 0, 0.0)
        out["regions"] = {
            key: [a - b for a, b in zip(row, regions.get(key, zero), strict=True)]
            for key, row in _REGION_ROWS.items()
            if tuple(row) != regions.get(key, zero)
        }
    return out


def _merge(into: dict[str, Any], delta: dict[str, Any]) -> None:
    into["n"] += 1
    into["wall"] += delta["wall"]
    for name, (wall, calls) in delta["stages"].items():
        row = into["stages"].setdefault(name, [0.0, 0])
        row[0] += wall
        row[1] += calls
    for name, value in delta["counts"].items():
        into["counts"][name] = into["counts"].get(name, 0) + value
    for key, row in delta.get("regions", {}).items():
        have = into.setdefault("regions", {}).setdefault(key, [0.0, 0.0, 0, 0.0])
        for index, value in enumerate(row):
            have[index] += value


def _empty() -> dict[str, Any]:
    return {"n": 0, "wall": 0.0, "stages": {}, "counts": {}}


def _close(now: float, kind: str) -> None:
    opened = _OPEN[0]
    if opened is None:
        return
    _merge(_DECISIONS.setdefault(_kind(kind, opened), _empty()), _delta(opened, now))
    _OPEN[0] = None


def _end_startup(now: float) -> None:
    """Turn the stretch before the first decision into the `startup` row."""
    own_wall = sum(s.wall for name, s in _STAGES.items() if name not in BORROWED)
    own_cpu = sum(s.cpu for name, s in _STAGES.items() if name not in BORROWED)
    row = _STAGES["startup"]
    row.wall = max(now - _STARTED - own_wall, 0.0)
    row.cpu = max(thread_cpu() - _STARTED_CPU - own_cpu, 0.0)
    row.calls = 1
    _STARTUP_CPU.append(time.process_time())


def _decisions() -> dict[str, dict[str, Any]]:
    """The closed stretches by kind, with the open one's cost so far as `between`.

    The stretch still open when a report is written is the one after the last record --
    the last game's end and the process's exit -- which is what `between` holds.
    """
    out = {
        kind: {
            "n": row["n"],
            "wall": row["wall"],
            "stages": {name: list(pair) for name, pair in row["stages"].items()},
            "counts": dict(row["counts"]),
            **({"regions": {k: list(v) for k, v in row["regions"].items()}}
               if "regions" in row else {}),
        }
        for kind, row in _DECISIONS.items()
    }
    opened = _OPEN[0]
    if opened is not None:
        trailing = _kind("between", opened)
        _merge(out.setdefault(trailing, _empty()), _delta(opened, time.perf_counter()))
    return out


def serving() -> None:
    """Record that this process scores its leaves on an inference server.

    Called by `RemoteValue` when one is built, so a report's `served` says which leaf the
    process actually held. It used to be read off `POKEURAOU_INFERENCE`, which nothing
    sets: generate_queue.py and match_queue.py hand the address over as `--inference`, so
    every served run reported `served: false` and read as direct (IKA-144). Set whether or
    not timing is on -- it is one assignment, made once a process.
    """
    _SERVED[0] = True


def set_total(name: str, seconds: float, *, calls: int = 0) -> None:
    """Set a borrowed row to a running total, rather than adding to it.

    For a counter somebody else keeps cumulatively. The inference server is killed with
    `TerminateProcess` when its launcher is done -- on Windows that is not a signal and
    no `atexit` handler runs -- so it writes its report over and over while it lives, and
    a row it re-reports must replace the last one rather than pile on top of it.
    """
    if not ON:
        return
    found = _STAGES.get(name)
    if found is None:
        found = _STAGES[name] = _Stage(name)
    found.wall = seconds
    found.calls = calls


def snapshot() -> dict[str, Any]:
    """The report as it stands, for a caller that runs the workload in its own process."""
    return {
        "pid": os.getpid(),
        "argv": list(sys.argv),
        # Which checkout's code this process ran. A worktree run without PYTHONPATH does
        # not fail -- it runs the main checkout's src and reports it as the worktree's.
        "source": str(Path(__file__).resolve().parent),
        "elapsed": time.perf_counter() - _STARTED,
        "rust_node": os.environ.get("POKEURAOU_RUST_NODE", ""),
        # From the leaf this process built, not from the environment (IKA-144).
        "served": _SERVED[0],
        # IKA-454: which clock the stages' cpu column was read from, and its cycle rate.
        "cpu_clock": CPU_CLOCK,
        "cycles_per_second": CYCLES_PER_SECOND,
        "stages": {
            name: {"wall": s.wall, "cpu": s.cpu, "calls": s.calls}
            for name, s in _STAGES.items()
        },
        "counts": dict(_COUNTS),
        "decisions": _decisions() if ON else {},
        "startup_process_cpu": _STARTUP_CPU[0] if _STARTUP_CPU else None,
        "process": _process_times(),
        # IKA-258: whether this process counted repeats, and its stack samples if any.
        "dupes": DUPES,
        # IKA-32: the parts of a decision, when this process kept them.
        "regions": {k: list(v) for k, v in _REGION_ROWS.items()} if REGIONS else None,
        "sample_hz": SAMPLE_HZ,
        "samples": (
            {"ticks": _SAMPLE_TICKS[0], **{k: dict(v) for k, v in _SAMPLES.items()}}
            if SAMPLE_HZ > 0 else None
        ),
        # IKA-339: every thread's CPU seconds over the ticks, by thread kind.
        "cpu_samples": (
            {k: dict(v) for k, v in _CPU_SAMPLES.items()}
            if SAMPLE_HZ > 0 and SAMPLE_CPU else None
        ),
    }


def _process_times() -> dict[str, Any]:
    """This process's CPU seconds, and its children's, from the kernel's own counters.

    The per-stage CPU is a thread clock (`thread_cpu`), and these are the kernel's process
    totals, so the shares can be checked against a total that is not made of them.
    Children are separate because the Rust node is a child: counting its CPU as this
    process's is exactly the confusion that made "Rust 84% / Python 4%" read as a CPU
    split when it was a wall-clock one.
    """
    out: dict[str, Any] = {
        "process_time": time.process_time(),
        "wall": time.perf_counter() - _STARTED,
    }
    try:
        import psutil
    except ImportError:
        return out
    try:
        me = psutil.Process()
        mine = me.cpu_times()
        out["cpu_user"] = float(mine.user)
        out["cpu_system"] = float(mine.system)
        child_user = child_system = 0.0
        names: dict[str, float] = {}
        for child in me.children(recursive=True):
            try:
                times = child.cpu_times()
                child_user += float(times.user)
                child_system += float(times.system)
                label = child.name()
                names[label] = names.get(label, 0.0) + float(times.user + times.system)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        out["children_user"] = child_user
        out["children_system"] = child_system
        out["children_by_name"] = names
        out["rss"] = int(me.memory_info().rss)
    except Exception as error:  # noqa: BLE001 - a report is never worth failing a run for
        out["psutil_error"] = f"{type(error).__name__}: {error}"
    return out


def write_report(tag: str = "") -> Path | None:
    """Drop this process's report into the directory the environment named.

    Registered at import when timing is on, and registered *early* on purpose: `atexit`
    runs handlers in reverse, so the first one registered is the last one to run, and a
    child read after it has been reaped reports nothing.
    """
    directory = os.environ.get(ENV_DIR)
    if not directory:
        return None
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    report = snapshot()
    report["tag"] = tag
    path = target / f"timing-{os.getpid()}.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


if ON:
    atexit.register(write_report)


__all__ = [
    "BORROWED",
    "ENV_DIR",
    "ON",
    "PURPOSED",
    "PURPOSES",
    "PURPOSE_ROWS",
    "STAGES",
    "WORKER_STAGES",
    "add",
    "child_process",
    "clock",
    "count",
    "current_purpose",
    "decided",
    "labelled",
    "purpose",
    "ready",
    "refine",
    "region",
    "repeat",
    "serving",
    "set_total",
    "snapshot",
    "stage",
    "timed",
    "write_report",
]
