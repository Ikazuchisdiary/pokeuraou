"""The selection game read deeper than the leaf (IKA-392).

`selection.solve_selection` fills the 90 x 90 matrix of one pair with the value function's
one estimate of each turn-1 position (about a second). This reads the cells that matter as
the depth-1 node of their turn-1 position (`humanplay.solve_move`: the menus and the matrix
of the move, not the leaf's one estimate), and solves the game again on the port's LP:

* the prices start as the leaf matrix; a cell read replaces its price with the read's value;
* a stage takes a rectangle of the current answer -- its support first, then the rows that
  do best against the other side's answer (and the columns that do worst against ours) --
  reads the cells of it not read yet, all in the same way, and solves the whole game on the
  prices in hand;
* a confirmation reads the cells of the new answer's support and best replies that are
  still unread, and solves again, until none is or the passes are used;
* the answer is the last stage or confirmation that *completed*, so it is the equilibrium of
  prices of which every cell it plays and is played against was read the same way.

**A read is not a leaf.** The deep value of a cell is systematically off the leaf's (the
depth-1 read of a turn-1 position measured +0.04 above the leaf on average, +0.09..+0.13
with the bench hidden; IKA-392 plan). Solving a game in which the cells read are deep and
the rest leaf would find the read cells better than they are: the price of a cell not read
is the leaf plus a shift estimated from the cells read (``shift``: ``none``, ``const``: the
mean of (read - leaf), ``add``: c + a_i + b_j fitted by ridge regression on the read cells;
a row or column with few reads keeps its own effect near zero, so ``add`` falls back to
``const``). Whether the shift helps or distorts is measured, not assumed: the B0 sweep
compares the three.

The cells are read with the bench open: both fours are known. A real turn 1 hides the other
side's two benched members, so this hands both players more than they have (the direction
is not known); reading it hidden costs 3-4 times as much (`records/IKA-392.md`).

`read_cell` is the one reading of a cell; `SerialReader` reads them here, `PoolReader` on
worker processes (each with the leaf and the Q, one port thread), for a person's 90 s.

**Phase S1: a cell read by M-SM** (``stage=sm``; ``d1``, the depth-1 node, stays the default).
Each turn-1 position of the cell is read as M-SM self-play reads an open turn (the port's
`selectionSm`, `rust/src/selsm.rs`): both root menus by the served VPQ arm's policy logits
(``width`` a side, 16 unless named), then one M-SM read of side 0 for ``sims`` simulations
(``sm_batch`` descents a batch, ``sm_k0`` actions to start widening from, the prior's softmax at
``vp_temp``), its tree seeded by ``seed`` and the cell's (i, j) and branch (`branch_seed`), so a
repeat is the same read. It needs the leaf and the VPQ arm on the inference server
(`vpq.install`), and no Q.

**Phase S3: an anytime budget.** With a deadline and ``fill``, the rectangle widens by ``step``
(8 unless named) up to ``max_rect`` (90 unless named) after ``rects``. A ``stage=sm`` reading
may name several sim tiers (``sims=512-1024-2048``): the first is every cell's read as before;
once the widening is done, each higher tier reads again the ``refine_rect`` x ``refine_rect``
core of the current answer (16 unless named, never wider than the last side), then its
confirmation passes upgrade the support and best replies not yet read at that tier. A tier
counts only when the whole core completes before the deadline: else it is dropped and the
answer is the last one completed. A tier's cells are named by its own sims (`Reading.cell_key`
of the tier's reading), so a memo never hands a shallower read for a deeper one.

**Step 3: an estimated finish** (``eta=on``, ``stage=sm`` only, off by default). With a deadline,
every completed read of the selection times itself: the seconds per cell-simulation slot
(`_Eta`: a read of ``n`` cells on ``W`` workers runs ``ceil(n / W)`` waves, ``ceil(n / W) * W``
slots). Before a read is begun its time is estimated from the last one (``slots * sims *`` the
rate, times `ETA_MARGIN`) and held against the time left:

* a widening stage whose rectangle does not fit is shrunk to the widest side above the last
  stage's that fits; none fits: the widening ends;
* a tier's core that does not fit is shrunk to the widest side, at least the answer's support
  and `ETA_MIN_RECT`, that fits; none fits: the tier and every higher one are not begun;
* a confirmation pass that does not fit is not begun, and the reading ends at the step before.

A read that still meets the deadline (the estimate is a guess) is dropped whole as before.
"""

from __future__ import annotations

import multiprocessing
import queue
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from . import engine_lp
from .chance import ChanceConfig
from .equilibrium import BayesianEquilibrium
from .priors import SampledSet
from .selection import SelectionAnalysis, SpreadClass, solve_selection

SHIFTS = ("none", "const", "add")
#: How a cell is read: the depth-1 node of its turn-1 position, the only reading left. A spec
#: may still name it as the ladder's ``L6@0`` (no stage of the ladder: the depth-1 answer),
#: which is what a person's game played (IKA-440). IKA-464 removed the ladder and the deeper
#: stages a spec could name (``d2r4b3k8``, the reading ``default`` was before).
DEPTH1_STAGES = ("L6@0", "d1")
#: Phase S1: a cell read by M-SM on the VPQ arm (the module's docstring).
SM_STAGE = "sm"
STAGES = (*DEPTH1_STAGES, SM_STAGE)
#: ``stage=sm``'s defaults: the menus' width a side (``d1``'s is 64) and the read's settings.
SM_WIDTH = 16
SM_SIMS = 512
SM_BATCH = 64
SM_K0 = 6
SM_VP_TEMP = 0.5
#: The keys only ``stage=sm`` reads.
SM_KEYS = ("sims", "sm_batch", "sm_k0", "vp_temp", "seed", "refine_rect")
#: Phase S3's defaults: the widening's step and cap, and the side of the core a higher sim tier
#: reads again.
FILL_STEP = 8
MAX_RECT = 90
REFINE_RECT = 16
#: Step 3 (``eta=on``): the estimate's safety factor, and the narrowest core a tier is shrunk to
#: (never below the answer's support).
ETA_MARGIN = 1.15
ETA_MIN_RECT = 8

#: The reader a person's game reads its selection on (`humanplay.play`; None: this process,
#: `SerialReader`). A tool that has worker processes sets it (`use_reader`).
READER: Any = None


def use_reader(reader: Any) -> None:  # noqa: ANN401
    """The reader `humanplay.play` hands `solve_selection_deep` (None: read in the process)."""
    global READER  # noqa: PLW0603 - the process's one reader
    READER = reader


@dataclass(frozen=True, slots=True)
class Reading:
    """How the selection is read deeper: a spec like ``rects=8-11,confirm=2,shift=add``.

    Each cell is the depth-1 node of its turn-1 position (`DEPTH1_STAGES`). ``rects``: the
    rectangle's side of each stage, ``confirm``: confirmation passes after each stage,
    ``shift``: how the unread cells are priced (module docstring), ``width``: the menus'
    width at each cell, ``fill``: with a deadline, keep widening (by ``step``, up to
    ``max_rect``) after ``rects``.
    ``stage``: ``d1`` (the depth-1 node, the default) or ``sm`` (an M-SM read on the VPQ arm,
    with ``sims``, ``sm_batch``, ``sm_k0``, ``vp_temp`` and ``seed``; `parse_reading` makes its
    ``width`` `SM_WIDTH` unless named). ``sims`` is the first tier; ``refine_sims`` the higher
    ones (``sims=512-1024`` in a spec) and ``refine_rect`` the core they read again (Phase S3,
    the module's docstring).
    """

    rects: tuple[int, ...] = (8, 11)
    confirm: int = 2
    shift: str = "add"
    width: int = 64
    fill: bool = True
    #: The ridge weight of the additive shift, in cells.
    ridge: float = 2.0
    stage: str = "d1"
    sims: int = SM_SIMS
    sm_batch: int = SM_BATCH
    sm_k0: int = SM_K0
    vp_temp: float = SM_VP_TEMP
    seed: int = 0
    step: int = FILL_STEP
    max_rect: int = MAX_RECT
    refine_sims: tuple[int, ...] = ()
    refine_rect: int = REFINE_RECT
    #: Step 3: begin no read the time left cannot hold (the module's docstring); ``stage=sm`` only.
    eta: bool = False

    @property
    def label(self) -> str:
        out = (f"rects={'-'.join(str(r) for r in self.rects)},"
               f"confirm={self.confirm},shift={self.shift},width={self.width}")
        if self.stage == SM_STAGE:
            sims = "-".join(str(s) for s in (self.sims, *self.refine_sims))
            out += (f",stage=sm,sims={sims},sm_batch={self.sm_batch},sm_k0={self.sm_k0},"
                    f"vp_temp={self.vp_temp:g},seed={self.seed}")
            if self.refine_rect != REFINE_RECT:
                out += f",refine_rect={self.refine_rect}"
        if self.step != FILL_STEP:
            out += f",step={self.step}"
        if self.max_rect != MAX_RECT:
            out += f",max_rect={self.max_rect}"
        if self.eta:
            out += ",eta=on"
        return out

    def tier(self, sims: int) -> Reading:
        """This reading at one sim tier alone: how a tier's cells are read and named."""
        return replace(self, sims=sims, refine_sims=())

    @property
    def cell_key(self) -> tuple:
        """What a cell's read depends on besides the leaf and the two fours (`MemoReader`):
        the width for a depth-1 read, the width and every M-SM setting for an M-SM read."""
        if self.stage == SM_STAGE:
            return (SM_STAGE, self.width, self.sims, self.sm_batch, self.sm_k0, self.vp_temp, self.seed)
        return (self.width,)


def parse_reading(spec: str) -> Reading:
    """`Reading` from its spec; ``default`` is the depth-1 reading
    (`humanplay.PLAY_SELECTION_READING_D1`). A person's tool resolves its own ``default``
    first (`humanplay.play_selection_reading`: M-SM where a VPQ arm is served)."""
    base = Reading()
    if spec in ("", "default"):
        return base
    given: dict[str, Any] = {}
    # A reading is written with commas or, inside a condition (whose keys are comma
    # separated), semicolons.
    for part in spec.replace(";", ",").split(","):
        key, _sep, value = part.partition("=")
        if key == "stage":
            if value not in STAGES:
                raise ValueError(
                    f"a selection cell is read at depth 1 ({' or '.join(DEPTH1_STAGES)}) or by "
                    f"M-SM ({SM_STAGE}); the ladder's stages are gone (IKA-464), not {value!r}"
                )
            if value == SM_STAGE:
                given["stage"] = SM_STAGE
        elif key == "rects":
            given["rects"] = tuple(int(v) for v in value.split("-"))
        elif key == "sims":
            tiers = [int(v) for v in value.split("-")]
            if any(b <= a for a, b in zip(tiers, tiers[1:], strict=False)):
                raise ValueError(f"sim tiers rise strictly, not {value!r} in {spec!r}")
            given["sims"] = tiers[0]
            if len(tiers) > 1:
                given["refine_sims"] = tuple(tiers[1:])
        elif key in ("confirm", "width", "sm_batch", "sm_k0", "seed", "step", "max_rect",
                     "refine_rect"):
            given[key] = int(value)
        elif key == "vp_temp":
            given[key] = float(value)
        elif key == "ridge":
            given["ridge"] = float(value)
        elif key == "shift":
            if value not in SHIFTS:
                raise ValueError(f"shift is one of {SHIFTS}, not {value!r}")
            given["shift"] = value
        elif key == "fill":
            given["fill"] = value not in ("0", "off", "no")
        elif key == "eta":
            if value not in ("on", "off"):
                raise ValueError(f"eta is on or off, not {value!r} in {spec!r}")
            given["eta"] = value == "on"
        else:
            raise ValueError(f"unknown selection reading key {key!r} in {spec!r}")
    if given.get("step", 1) < 1:
        raise ValueError(f"step is a positive count, not {given['step']!r} in {spec!r}")
    if not 1 <= given.get("max_rect", 1) <= MAX_RECT:
        raise ValueError(f"max_rect is 1..{MAX_RECT}, not {given['max_rect']!r} in {spec!r}")
    if given.get("stage") == SM_STAGE:
        given.setdefault("width", SM_WIDTH)
        for key in ("sims", "sm_batch", "sm_k0", "width", "refine_rect"):
            if given.get(key, 1) < 1:
                raise ValueError(f"{key} is a positive count, not {given[key]!r} in {spec!r}")
        if not (np.isfinite(given.get("vp_temp", 1.0)) and given.get("vp_temp", 1.0) > 0.0):
            raise ValueError(f"vp_temp is a positive number in {spec!r}")
        if given.get("seed", 0) < 0:
            raise ValueError(f"seed is not negative in {spec!r}")
    else:
        extra = [k for k in SM_KEYS if k in given]
        if given.get("eta"):
            extra.append("eta=on")
        if extra:
            raise ValueError(f"{', '.join(extra)} read only with stage=sm, in {spec!r}")
    return replace(base, **given)


# --------------------------------------------------------------------------- one cell


def read_cell(  # noqa: PLR0913 - a cell and how it is read
    reg: Any,  # noqa: ANN401
    our_sets: Sequence[SampledSet],
    their_sets: Sequence[SampledSet],
    leaf: Any,  # noqa: ANN401
    reading: Reading,
    *,
    rank_fill: str | None = "q-nocover",
    rank_by_leaf: bool = True,
    cell: tuple[int, int] = (0, 0),
) -> tuple[float, dict[str, Any]]:
    """Side 0's value of the turn-1 position of two ordered fours: the depth-1 node of that
    position, both benches open (`humanplay.solve_move`, the port's `beliefNode`), or with
    ``stage=sm`` its M-SM read (`read_cells_sm`; ``cell`` names its trees' seeds).

    A draw among the leads' switch-ins (`selfplay.lead_branches_from_sets`) is every outcome
    read at its weight, the value their mean, as `solve_selection` treats it (IKA-352).
    """
    if reading.stage == SM_STAGE:
        return read_cells_sm(reg, [(our_sets, their_sets, cell)], leaf, reading)[0]
    from . import humanplay
    from .selfplay import _menus, lead_branches_from_sets

    branches = lead_branches_from_sets(reg, [(list(our_sets), list(their_sets))])[0]
    total = 0.0
    weight = 0.0
    for w, pos in branches:
        ours, theirs = _menus(reg, pos, (reading.width, reading.width), leaf, ChanceConfig.matrix(),
                              rank_by_leaf, None, rank_fill=rank_fill)
        if not ours or not theirs:
            raise RuntimeError("a selection cell has no menu")
        solved = humanplay.solve_move(
            reg, pos, 0, list(ours), list(theirs), None, leaf, budget=ChanceConfig.matrix(), exact=True,
        )
        total += float(w) * float(solved.value)
        weight += float(w)
    return total / weight, {"branches": len(branches)}


def branch_seed(seed: int, cell: tuple[int, int], branch: int) -> int:
    """The M-SM tree seed of branch ``branch`` of cell ``cell`` under a reading's ``seed``: a
    64-bit draw of numpy's `SeedSequence` of the four, so every cell and branch has its own."""
    state = np.random.SeedSequence([int(seed), int(cell[0]), int(cell[1]), int(branch)]).generate_state(
        1, dtype=np.uint64)
    return int(state[0])


def read_cells_sm(
    reg: Any,  # noqa: ANN401
    cells: Sequence[tuple[Sequence[SampledSet], Sequence[SampledSet], tuple[int, int]]],
    leaf: Any,  # noqa: ANN401 - an inference.RemoteValue (or its bound method)
    reading: Reading,
) -> list[tuple[float, dict[str, Any]]]:
    """Each cell's value (side 0's win probability) read by M-SM, in one port request
    (`selectionSm`): ``cells`` are (our four, their four, (i, j)), the last naming the seeds.
    The leaf and the installed VPQ arm (`vpq.installed`) are the inference server's; no Q."""
    from . import engine, engine_deepen, vpq
    from .beliefnode import served_leaf
    from .encode import rules_of
    from .engine_client import raise_for_reply
    from .rustworker import static_node
    from .selfplay import lead_branches_from_sets

    if not cells:
        return []
    served = served_leaf(leaf, "a selection cell's M-SM read")
    vp = vpq.installed()
    width = int(reading.width)
    menus = {"widths": [width, width], "properties": bool(vp.properties),
             "megaFromSlots": bool(vp.encoder.rules.mega_from_slots)}
    node = static_node(menus, served, served.encoder, rules_of(served), ChanceConfig.matrix())
    sm = engine_deepen.sm_settings(batch=reading.sm_batch, k0=reading.sm_k0, prior="vp",
                                   vp_temp=reading.vp_temp, info_set=False)
    sm["vpServer"] = vp.server_json()
    sm["vpProperties"] = bool(vp.properties)
    branches = lead_branches_from_sets(reg, [(list(ours), list(theirs)) for ours, theirs, _ in cells])
    request = {
        "kind": "selectionSm", "node": node, "sm": sm, "sims": int(reading.sims),
        "cells": [
            [{"weight": float(w), "position": pos.to_json(), "seed": branch_seed(reading.seed, at, k)}
             for k, (w, pos) in enumerate(led)]
            for (_ours, _theirs, at), led in zip(cells, branches, strict=True)
        ],
    }
    got = engine.ask(reg, lambda port: port._exchange(request))  # noqa: SLF001
    # Each class as its own exception: a server's CUDA OOM stays `ServerOutOfMemory`, which
    # the work queue reads to stop a run (IKA-336), instead of becoming a fault.
    raise_for_reply(got, "selectionSm")
    return [(float(c["value"]), {"branches": len(c["branches"]), "reads": c["branches"]})
            for c in got["cells"]]


# --------------------------------------------------------------------------- readers


class SerialReader:
    """Reads the cells in this process, one after the other."""

    workers = 1

    def __init__(self, reg: Any, leaf: Any, *, rank_fill: str | None = "q-nocover",  # noqa: ANN401
                 rank_by_leaf: bool = True) -> None:
        self.reg, self.leaf, self.rank_fill, self.rank_by_leaf = reg, leaf, rank_fill, rank_by_leaf
        #: Cells read, and the seconds they took (a positive control that the path ran).
        self.cells = 0
        self.seconds = 0.0
        #: Each M-SM cell's read (its branches' counts), for a measurement.
        self.infos: list[dict[str, Any]] = []

    def read(
        self, reading: Reading, our_six: Sequence[SampledSet], their_six: Sequence[SampledSet],
        selections: Sequence[tuple[int, ...]], cells: Sequence[tuple[int, int]],
        deadline: float | None = None,
    ) -> dict[tuple[int, int], float]:
        out: dict[tuple[int, int], float] = {}
        if reading.stage == SM_STAGE and deadline is None and cells:
            # Every cell in one port request (no deadline to look at between two).
            began = time.perf_counter()
            got = read_cells_sm(self.reg, [([our_six[k] for k in selections[i]],
                                            [their_six[k] for k in selections[j]], (i, j))
                                           for i, j in cells], self.leaf, reading)
            self.seconds += time.perf_counter() - began
            self.cells += len(got)
            self.infos.extend(info for _value, info in got)
            return {c: value for c, (value, _info) in zip(cells, got, strict=True)}
        for i, j in cells:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            began = time.perf_counter()
            value, info = read_cell(
                self.reg, [our_six[k] for k in selections[i]],
                [their_six[k] for k in selections[j]], self.leaf, reading,
                rank_fill=self.rank_fill, rank_by_leaf=self.rank_by_leaf, cell=(i, j))
            if reading.stage == SM_STAGE:
                self.infos.append(info)
            self.seconds += time.perf_counter() - began
            self.cells += 1
            out[(i, j)] = value
        return out

    def close(self) -> None:
        return None


def _worker(format_id: str, spec: tuple, rank_fill: str | None, rank_by_leaf: bool,
            tasks: Any, results: Any, stop: Any) -> None:  # noqa: ANN401
    """A pool worker: its own regulation, leaf and Q (`humanplay.worker_leaf`) and a
    port of one thread; reads the cells it is sent, or hands one back unread once ``stop``."""
    import traceback

    from . import engine_client, humanplay
    from .damage import register_mega_stones
    from .regulation import load_regulation

    reg = load_regulation(format_id)
    register_mega_stones(reg)
    engine_client.set_port_threads(1)
    try:
        leaf = humanplay.worker_leaf(reg, *spec)
    except Exception as error:  # noqa: BLE001 - said to the parent
        results.put(("failed", f"{type(error).__name__}: {error}"))
        return
    results.put(("ready", None))
    while True:
        task = tasks.get()
        if task is None:
            return
        generation, i, j, ours, theirs, reading = task
        if stop.is_set():
            results.put((generation, i, j, None, "skipped"))
            continue
        try:
            value, _info = read_cell(reg, ours, theirs, leaf, reading, rank_fill=rank_fill,
                                     rank_by_leaf=rank_by_leaf, cell=(i, j))
            results.put((generation, i, j, value, None))
        except Exception:  # noqa: BLE001 - said to the parent, which stops
            results.put((generation, i, j, None, traceback.format_exc()))


def _worker_args(args: tuple[Any, ...], index: int) -> tuple[Any, ...]:
    """IKA-390: a served leaf's address may name several inference servers (``a,b``): worker
    ``index`` asks the ``index mod n``th, its leaf, its Q and its port's direct requests
    alike (they all read the address the leaf was made with). One address: unchanged."""
    if len(args) > 1 and args[0] == "served" and isinstance(args[1], str) and "," in args[1]:
        addresses = [a for a in args[1].split(",") if a]
        return (args[0], addresses[index % len(addresses)], *args[2:])
    return args


class PoolReader:
    """Reads the cells on ``count`` worker processes (spawned, kept for the reader's life)."""

    def __init__(self, reg: Any, count: int, spec: tuple, *,  # noqa: ANN401
                 rank_fill: str | None = "q-nocover", rank_by_leaf: bool = True) -> None:
        context = multiprocessing.get_context("spawn")
        self.tasks = context.Queue()
        self.results = context.Queue()
        self.stop = context.Event()
        self.generation = 0
        self.cells = 0
        self.seconds = 0.0
        self.processes = []

        for k in range(count):
            process = context.Process(
                target=_worker, args=(reg.meta.format_id, _worker_args(tuple(spec), k),
                                      rank_fill, rank_by_leaf,
                                      self.tasks, self.results, self.stop), daemon=True)
            process.start()
            self.processes.append(process)
        for _ in range(count):
            state, why = self.results.get()
            if state != "ready":
                self.close()
                raise RuntimeError(f"a selection reading worker did not start: {why}")

    @property
    def workers(self) -> int:
        return len(self.processes)

    def read(
        self, reading: Reading, our_six: Sequence[SampledSet], their_six: Sequence[SampledSet],
        selections: Sequence[tuple[int, ...]], cells: Sequence[tuple[int, int]],
        deadline: float | None = None,
    ) -> dict[tuple[int, int], float]:
        self.generation += 1
        self.stop.clear()
        began = time.perf_counter()
        for i, j in cells:
            self.tasks.put((self.generation, i, j, [our_six[k] for k in selections[i]],
                            [their_six[k] for k in selections[j]], reading))
        out: dict[tuple[int, int], float] = {}
        replies = 0
        while replies < len(cells):
            wait = 0.2 if deadline is None else max(0.0, min(0.2, deadline - time.perf_counter()))
            try:
                generation, i, j, value, error = self.results.get(timeout=max(wait, 0.01))
            except queue.Empty:
                if deadline is not None and time.perf_counter() >= deadline:
                    self.stop.set()
                if not any(p.is_alive() for p in self.processes):
                    raise RuntimeError("every selection reading worker died") from None
                continue
            if generation != self.generation:
                continue
            replies += 1
            if error == "skipped":
                continue
            if error is not None:
                self.stop.set()
                raise RuntimeError(f"a selection cell failed in a worker:\n{error}")
            out[(i, j)] = value
        self.stop.clear()
        self.cells += len(out)
        self.seconds += time.perf_counter() - began
        return out

    def close(self) -> None:
        for _ in self.processes:
            self.tasks.put(None)
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        self.processes = []


class LazyPoolReader:
    """A `PoolReader` made when a selection is read and closed when it is done (`release`), so
    the workers do not sit on memory and cores through the game's moves. Made again for the
    next game (a second or so on a served leaf)."""

    def __init__(self, reg: Any, count: int, spec: tuple, *,  # noqa: ANN401
                 rank_fill: str | None = "q-nocover", rank_by_leaf: bool = True) -> None:
        self.reg, self.count, self.spec = reg, count, spec
        self.rank_fill, self.rank_by_leaf = rank_fill, rank_by_leaf
        self.inner: PoolReader | None = None
        self.workers = count

    @property
    def cells(self) -> int:
        return 0 if self.inner is None else self.inner.cells

    @property
    def seconds(self) -> float:
        return 0.0 if self.inner is None else self.inner.seconds

    def read(self, *args: Any, **kwargs: Any) -> dict[tuple[int, int], float]:  # noqa: ANN401
        if self.inner is None:
            self.inner = PoolReader(self.reg, self.count, self.spec, rank_fill=self.rank_fill,
                                    rank_by_leaf=self.rank_by_leaf)
        return self.inner.read(*args, **kwargs)

    def release(self) -> None:
        if self.inner is not None:
            self.inner.close()
            self.inner = None

    def close(self) -> None:
        self.release()


class MemoReader:
    """``reader`` with the cells it read kept in ``memo`` (IKA-416): two readings of one pair
    (two conditions of a match) read a cell once. A cell is named by what its read depends on
    -- ``tag`` (the leaf and the menus, the caller's), the reading's width and the two ordered
    fours -- so a hit is the value the reader would give again (a cell's read is the depth-1
    node of one position: the same every time). An M-SM read's settings and seed are part of
    the name (`Reading.cell_key`), so it never shares a cell with a depth-1 read or another
    M-SM read. The answer keeps the order of ``cells``, as the reader's does."""

    def __init__(self, reader: Any, memo: dict, tag: Any = None) -> None:  # noqa: ANN401
        self.reader, self.memo, self.tag = reader, memo, tag
        self.workers = getattr(reader, "workers", 1)
        #: Cells answered from the memo, and cells read (a positive control that it ran).
        self.hits = 0
        self.cells = 0

    def read(
        self, reading: Reading, our_six: Sequence[SampledSet], their_six: Sequence[SampledSet],
        selections: Sequence[tuple[int, ...]], cells: Sequence[tuple[int, int]],
        deadline: float | None = None,
    ) -> dict[tuple[int, int], float]:
        head = (self.tag, *reading.cell_key)

        def name(cell: tuple[int, int]) -> tuple:
            return (head, tuple(selections[cell[0]]), tuple(selections[cell[1]]))

        fresh = [c for c in cells if name(c) not in self.memo]
        got = self.reader.read(reading, our_six, their_six, selections, fresh, deadline) if fresh else {}
        for c, v in got.items():
            self.memo[name(c)] = v
        self.cells += len(got)
        out: dict[tuple[int, int], float] = {}
        for c in cells:
            if name(c) in self.memo:
                out[c] = self.memo[name(c)]
        self.hits += len(out) - len(got)
        return out

    def release(self) -> None:
        if hasattr(self.reader, "release"):
            self.reader.release()

    def close(self) -> None:
        if hasattr(self.reader, "close"):
            self.reader.close()


# --------------------------------------------------------------------------- the prices


def fit_shift(
    read: dict[tuple[int, int], float], leaf: np.ndarray, mode: str, ridge: float = 2.0
) -> np.ndarray:
    """The shift added to every unread cell's leaf price (module docstring)."""
    shape = leaf.shape
    if mode == "none" or not read:
        return np.zeros(shape)
    cells = list(read)
    d = np.array([read[c] - leaf[c] for c in cells])
    if mode == "const":
        return np.full(shape, float(d.mean()))
    n, m = shape
    a = np.zeros((len(cells) + n + m, 1 + n + m))
    a[:len(cells), 0] = 1.0
    for k, (i, j) in enumerate(cells):
        a[k, 1 + i] = 1.0
        a[k, 1 + n + j] = 1.0
    root = float(np.sqrt(ridge))
    for k in range(n + m):
        a[len(cells) + k, 1 + k] = root
    y = np.concatenate([d, np.zeros(n + m)])
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    return coef[0] + coef[1:1 + n][:, None] + coef[1 + n:][None, :]


def prices(
    leaf: np.ndarray, read: dict[tuple[int, int], float], mode: str, ridge: float = 2.0
) -> np.ndarray:
    """Every cell's price: the value where read, else the leaf plus the shift, kept in [0, 1]."""
    p = np.clip(leaf + fit_shift(read, leaf, mode, ridge), 0.0, 1.0)
    for (i, j), v in read.items():
        p[i, j] = v
    return p


def _rectangle(
    p: np.ndarray, x: np.ndarray, y: np.ndarray, count: int
) -> tuple[list[int], list[int]]:
    """The rows and columns of a stage: the support first, then the rows best against ``y``
    and the columns worst against ``x`` (the ladder's ``_order``, before IKA-464 removed it)."""
    def order(strength: np.ndarray, value: np.ndarray, larger: bool) -> list[int]:
        support = [k for k in np.argsort(-strength) if strength[k] > 1e-6]
        rest = [k for k in np.argsort(-value if larger else value) if strength[k] <= 1e-6]
        return [int(k) for k in (support + rest)[:count]]

    return order(x, p @ y, True), order(y, x @ p, False)


def _replies(p: np.ndarray, x: np.ndarray, y: np.ndarray, count: int) -> tuple[list[int], list[int]]:
    """The support and the ``count`` best replies of each side."""
    rows_ev, cols_ev = p @ y, x @ p
    rows = {int(k) for k in np.flatnonzero(x > 1e-6)} | {int(k) for k in np.argsort(-rows_ev)[:count]}
    cols = {int(k) for k in np.flatnonzero(y > 1e-6)} | {int(k) for k in np.argsort(cols_ev)[:count]}
    return sorted(rows), sorted(cols)


# --------------------------------------------------------------------------- the solve


@dataclass(slots=True)
class DeepReport:
    """What a deeper selection did: for the record and the sweep's controls."""

    reading: str
    leaf_value: float
    value: float
    #: One row per completed step: label, cells read so far, seconds, value, row strategy.
    steps: list[dict[str, Any]] = field(default_factory=list)
    cells: int = 0
    seconds: float = 0.0
    completed: str = ""
    leaf_row: np.ndarray | None = None
    leaf_col: np.ndarray | None = None
    read: dict[tuple[int, int], float] = field(default_factory=dict)
    leaf_matrix: np.ndarray | None = None
    #: Phase S3: each read cell's sim tier, when a reading refined by tiers (else empty).
    read_sims: dict[tuple[int, int], int] = field(default_factory=dict)
    #: Step 3 (``eta=on``): each read shrunk or not begun for the time left (else empty).
    eta: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class _Eta:
    """Step 3: the selection's reads timed, and a read's time estimated before it is begun."""

    workers: int
    #: Seconds per cell-simulation slot, from the last completed read (None: none yet).
    rate: float | None = None

    def slots(self, n: int) -> int:
        """A read of ``n`` cells on the workers: whole waves of ``workers`` cells."""
        w = max(1, self.workers)
        return -(-n // w) * w

    def observe(self, n: int, sims: int, seconds: float) -> None:
        if n > 0 and sims > 0 and seconds > 0.0:
            self.rate = seconds / (self.slots(n) * sims)

    def seconds(self, n: int, sims: int) -> float:
        """The estimated time of reading ``n`` cells at ``sims`` (0 before any read is timed)."""
        return 0.0 if self.rate is None or n <= 0 else self.slots(n) * sims * self.rate * ETA_MARGIN


def solve_selection_deep(  # noqa: PLR0913, PLR0912, PLR0915, C901 - the stages, the clock, the record
    reg: Any,  # noqa: ANN401
    our_six: Sequence[SampledSet],
    their_six: Sequence[SampledSet],
    evaluate: Callable[[list], np.ndarray],
    reader: Any,  # noqa: ANN401
    reading: Reading,
    *,
    deadline: float | None = None,
    base: SelectionAnalysis | None = None,
) -> tuple[SelectionAnalysis, DeepReport]:
    """The selection game of one pair read as ``reading`` says (the module's docstring).

    ``deadline`` is a `time.perf_counter` time: stages are begun while it is not past (and
    ``reading.fill`` widens beyond ``reading.rects``); None reads exactly the stages named.
    """
    started = time.perf_counter()
    first = base or solve_selection(
        reg, our_six, [SpreadClass(weight=1.0, sets=tuple(their_six), label="sheet")], evaluate)
    leaf = np.asarray(first.matrices[0], dtype=np.float64)
    selections = first.ours
    x = np.asarray(first.equilibrium.row_strategy, dtype=np.float64)
    y = np.asarray(first.equilibrium.col_strategies[0], dtype=np.float64)
    report = DeepReport(reading=reading.label, leaf_value=float(first.value), value=float(first.value),
                        leaf_row=x.copy(), leaf_col=y.copy(), leaf_matrix=leaf.copy())
    read: dict[tuple[int, int], float] = {}
    answer = (x, y, leaf, first.equilibrium)
    completed = "leaf"

    def past() -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    def resolve() -> tuple[np.ndarray, BayesianEquilibrium]:
        p = prices(leaf, read, reading.shift, reading.ridge)
        # The port's LP (IKA-464), as the selection's own solve (`selectionSolve`) is.
        got = engine_lp.solve_bayesian_many(reg, [([p], np.ones(1))])[0]
        if isinstance(got, Exception):
            raise got
        return p, got

    eta = (_Eta(int(getattr(reader, "workers", 1) or 1))
           if reading.eta and reading.stage == SM_STAGE and deadline is not None else None)

    def fetch(cells: list[tuple[int, int]]) -> bool:
        fresh = [c for c in cells if c not in read]
        if not fresh:
            return True
        hits_before = getattr(reader, "hits", 0)
        began = time.perf_counter()
        got = reader.read(reading, our_six, their_six, selections, fresh, deadline)
        read.update(got)
        if eta is not None and len(got) == len(fresh) and getattr(reader, "hits", 0) == hits_before:
            eta.observe(len(fresh), reading.sims, time.perf_counter() - began)
        return len(got) == len(fresh)

    def left() -> float:
        return float("inf") if deadline is None else deadline - time.perf_counter()

    def fits(n: int, sims: int) -> bool:
        return eta is None or eta.seconds(n, sims) <= left()

    def fit_side(p: np.ndarray, x: np.ndarray, y: np.ndarray, hi: int, lo: int, sims: int,
                 unread: Callable[[tuple[int, int]], bool], phase: str) -> int | None:
        """The widest side from ``hi`` down to ``lo`` whose rectangle's unread cells fit the time
        left (``hi`` itself without an estimate); None: none does. A shrink or a stop is noted."""
        if eta is None or eta.rate is None:
            return hi
        for side in range(hi, max(1, lo) - 1, -1):
            rows, cols = _rectangle(p, x, y, side)
            n = sum(1 for i in rows for j in cols if unread((i, j)))
            if fits(n, sims):
                if side < hi:
                    note(phase, sims, hi, side, n)
                return side
        rows, cols = _rectangle(p, x, y, max(1, min(hi, lo)))
        note(phase, sims, hi, None, sum(1 for i in rows for j in cols if unread((i, j))))
        return None

    def note(phase: str, sims: int, wanted: int | None, side: int | None, n: int) -> None:
        report.eta.append({
            "phase": phase, "sims": sims, "wanted": wanted, "side": side, "cells": n,
            "seconds": round(time.perf_counter() - started, 2),
            "estimate": round(eta.seconds(n, sims), 2) if eta is not None else None,
            "left": round(left(), 2), "action": "stop" if side is None else "shrink",
        })

    def record(label: str, eq: BayesianEquilibrium, sims: int | None = None) -> None:
        report.steps.append({
            "step": label, "cells": len(read), "seconds": round(time.perf_counter() - started, 2),
            "value": float(eq.value),
            "support": [int((np.asarray(eq.row_strategy) > 1e-6).sum()),
                        int((np.asarray(eq.col_strategies[0]) > 1e-6).sum())],
            # Phase S3: the sim tier a step read at (an M-SM reading's only).
            **({"sims": reading.sims if sims is None else sims} if reading.stage == SM_STAGE else {}),
        })

    sides = list(reading.rects)
    widest = min(len(selections), reading.max_rect)
    stage = 0
    stopped = False
    finished = False
    while not stopped:
        if stage >= len(sides):
            if not (reading.fill and deadline is not None) or sides[-1] >= widest:
                finished = True
                break
            sides.append(min(widest, sides[-1] + reading.step))
        if past():
            break
        p, eq = resolve()
        x, y = np.asarray(eq.row_strategy), np.asarray(eq.col_strategies[0])
        if eta is not None and stage > 0:
            side = fit_side(p, x, y, sides[stage], sides[stage - 1] + 1, reading.sims,
                            lambda c: c not in read, "widen")
            if side is None:
                # Not even the narrowest wider rectangle fits: the widening is done (at the
                # last side read, which bounds a tier's core).
                del sides[stage:]
                finished = True
                break
            sides[stage] = side
        rows, cols = _rectangle(p, x, y, sides[stage])
        if not fetch([(i, j) for i in rows for j in cols]):
            break
        p, eq = resolve()
        x, y = np.asarray(eq.row_strategy), np.asarray(eq.col_strategies[0])
        answer, completed = (x, y, p, eq), f"stage {stage + 1} (rect {sides[stage]})"
        record(completed, eq)
        for k in range(reading.confirm):
            rows, cols = _replies(p, x, y, 2)
            cells = [(i, j) for i in rows for j in cols if (i, j) not in read]
            if not cells:
                break
            if not fits(len(cells), reading.sims):
                note("confirm", reading.sims, None, None, len(cells))
                stopped = True
                break
            if not fetch(cells):
                stopped = True
                break
            p, eq = resolve()
            x, y = np.asarray(eq.row_strategy), np.asarray(eq.col_strategies[0])
            answer, completed = (x, y, p, eq), f"stage {stage + 1} confirm {k + 1}"
            record(completed, eq)
        stage += 1

    if finished and reading.stage == SM_STAGE and reading.refine_sims:
        # Phase S3: each higher sim tier reads the answer's core again, all of it or nothing.
        read_sims = dict.fromkeys(read, reading.sims)
        refine_side = max(1, min(sides[-1], reading.max_rect, reading.refine_rect, len(selections)))

        def deepen(tier: Reading, cells: list[tuple[int, int]]) -> bool:
            """Read ``cells`` at ``tier``; commit them only when every one completed."""
            fresh = [c for c in cells if read_sims.get(c, 0) < tier.sims]
            if not fresh:
                return True
            hits_before = getattr(reader, "hits", 0)
            began = time.perf_counter()
            got = reader.read(tier, our_six, their_six, selections, fresh, deadline)
            if len(got) < len(fresh) or any(c not in got for c in fresh):
                return False
            if eta is not None and getattr(reader, "hits", 0) == hits_before:
                eta.observe(len(fresh), tier.sims, time.perf_counter() - began)
            read.update(got)
            read_sims.update(dict.fromkeys(got, tier.sims))
            return True

        for sims in reading.refine_sims:
            if past():
                break
            tier = reading.tier(sims)
            x, y, p, _eq = answer
            side = refine_side
            if eta is not None:
                support = max(int((x > 1e-6).sum()), int((y > 1e-6).sum()))
                got_side = fit_side(p, x, y, refine_side, min(refine_side, max(support, ETA_MIN_RECT)),
                                    sims, lambda c, s=sims: read_sims.get(c, 0) < s, "refine")
                if got_side is None:
                    # The narrowest core would not finish: neither this tier nor a higher one.
                    break
                side = got_side
            rows, cols = _rectangle(p, x, y, side)
            if not deepen(tier, [(i, j) for i in rows for j in cols]):
                break
            p, eq = resolve()
            x, y = np.asarray(eq.row_strategy), np.asarray(eq.col_strategies[0])
            answer, completed = (x, y, p, eq), f"refine sims={sims} (rect {side})"
            record(completed, eq, sims)
            done = True
            for k in range(reading.confirm):
                rows, cols = _replies(p, x, y, 2)
                cells = [(i, j) for i in rows for j in cols if read_sims.get((i, j), 0) < sims]
                if not cells:
                    break
                if not fits(len(cells), sims):
                    note("confirm", sims, None, None, len(cells))
                    done = False
                    break
                if not deepen(tier, cells):
                    done = False
                    break
                p, eq = resolve()
                x, y = np.asarray(eq.row_strategy), np.asarray(eq.col_strategies[0])
                answer, completed = (x, y, p, eq), f"refine sims={sims} confirm {k + 1}"
                record(completed, eq, sims)
            if not done:
                break
        report.read_sims = read_sims

    x, y, p, eq = answer
    seconds = time.perf_counter() - started
    report.value = float(eq.value)
    report.cells = len(read)
    report.seconds = seconds
    report.completed = completed
    report.read = dict(read)
    notes = first.notes + (
        f"選出を深く読んだ（{reading.label}、最後に完了した段: {completed}、読んだセル "
        f"{len(read)}、{seconds:.1f} 秒）。セルは裏を開いた読みで、実際の 1 ターン目は相手の裏 2 体が"
        "見えないので、両者に情報を与えすぎた値になる（向きは不明）。",
    )
    analysis = replace(first, matrices=(p,), equilibrium=eq, notes=notes,
                       seconds=first.seconds + seconds)
    return analysis, report


__all__ = [
    "DeepReport", "LazyPoolReader", "MemoReader", "PoolReader", "Reading", "SerialReader", "branch_seed",
    "fit_shift", "parse_reading", "prices", "read_cell", "read_cells_sm", "solve_selection_deep",
]
