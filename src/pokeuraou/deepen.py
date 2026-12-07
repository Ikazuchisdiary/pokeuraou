"""The best-first deepening's shared pieces: its budget, its report and its progress steps.

The deepening itself is the port's (`engine_deepen`, `rust/src/deepen.rs`, IKA-464): a move's
root is the depth-1 node, and a budget of further cells is spent a step at a time, best
first over the whole tree (IKA-33), the root re-solved after every step, so wherever the
budget stops the last equilibrium is an answer. A step refines the `engine_deepen.BATCH` best
cells (IKA-467; one cell before it). The tree, the priorities (``bern/gap``,
IKA-281), the depth guard (IKA-307), the depth discount (IKA-342), the root's swap oracle
(IKA-293/310), the Bayesian root where a bench is hidden (IKA-294), the children's menus by
the Q (IKA-307 after IKA-322 section 18) and the widening mid-read (IKA-354) are there.
Python's own deepening (this module's tree before IKA-464) was removed in IKA-464 stage A3.

What stays here is what the callers and the port's road share:

* **the budget** (`SearchBudget`: `WallBudget`, `CountedBudget`, `SimBudget`,
  `EndlessBudget`; `Cost`, `COSTS`, `cells_for_seconds`, `_Meter`): a read is given one typed
  budget, which says which clock it reads. Counted cells, or a clock's units when a `Cost`
  prices each kind of counted work (IKA-293, IKA-342): a game on counted cells is the same
  game on any machine.
* **the report** (`Deepened`): what a deepened move did, written into its decision's record.
* **the progress** (`Step`, `Root`, `announce_depth1`): what a page reads while the answer
  forms (IKA-332).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .action_filter import slot_options
from .actions import SideAction
from .regulation import Regulation

#: Levels below the root a refined cell may open. A guard, not a tuning knob: at the
#: default widths the budget runs out long before it, and a node with nothing left but
#: decided cells stops on its own (priority 0). A person's game raises it (IKA-307, IKA-342).
MAX_LEVELS = 8


@dataclass(frozen=True, slots=True)
class SmPrices:
    """What each kind of M-SM's counted work costs, in milliseconds (an M-SM read's count clock,
    `engine_deepen`): a batch (its descents, backups, root solve and the oracle's share), a
    request to the value server (the batch's leaves and every mid-turn and post-faint
    replacement the turns score), a leaf, a resolved turn, and an expansion (its legal pools,
    arrays, the prior's request and ranking). The deepening's kinds (`Cost.fill`, ...) count
    none of M-SM's expansions and price its leaf batches as refinements of a child: on M-SM's
    counts they read 8.5x the wall time (below)."""

    batch: float
    leaf_request: float
    leaf: float
    turn: float
    expansion: float

    def ms(self, snap: dict[str, Any]) -> float:
        """Milliseconds of an M-SM read's work so far, from its snapshot's counts (the read's
        ``leafRequests``, M-SM's ``batches``, ``leafEvals``, ``turns`` and ``expansions``)."""
        sm = snap["sm"]
        return (
            self.batch * int(sm["batches"]) + self.leaf_request * int(snap["leafRequests"])
            + self.leaf * int(sm["leafEvals"]) + self.turn * int(sm["turns"])
            + self.expansion * int(sm["expansions"])
        )


#: M-SM's prices on ``local`` at 1 core (2026-12-07): the vp prior (batch 64, k0 6), Reg M-D's
#: 2-net VPQ-Base (``vpq-md1`` + ``-s1``, its value arm the VPQ's trunks) and one inference
#: server on the RTX 5070, one port thread, the batch's expansions started before its turns
#: (``overlap``). Each price is its phases' measured time over its count (`smmcts.rs`
#: ``phaseUs``), summed over 96 reads (16 random Reg M-D positions, both sides, 8,000 / 20,000
#: / 45,000 counted cells): the value server's waits over its requests (0.352 ms), the leaves'
#: encoding (4.5 us), the turns' work less those waits (81 us), the expansions' whole phase
#: (168 us; its request hidden behind the turns), and what is left of the read's wall time
#: over its batches (0.773 ms). Against the reads' own wall time: R^2 0.895, totals 1.000;
#: fitted on half the positions, the other half's totals 0.906 / 1.123. The deepening's
#: prices on the same counts read 8.46x the wall time.
SM_LOCAL_1 = SmPrices(batch=0.773, leaf_request=0.352, leaf=0.0045, turn=0.0814, expansion=0.168)


@dataclass(frozen=True, slots=True)
class Cost:
    """What each kind of counted work costs, in milliseconds, on one machine form at one
    number of cores (IKA-293).

    A deepening spends three kinds of work, and their prices do not move together: a
    `fill` is one crossing to the port and one call into the leaf, whatever its size; a
    `refine` is one refined cell's own turn with every branch, the menus of each child
    and the re-solves up to the root; a `cell` is one resolved turn of a matrix and its
    leaves. One number of cells a second (IKA-33's 1,500) was 4x off on the middle game
    with a local GPU, because the count of fills and refinements per cell moves with the
    size of the child matrices. On more cores each kind shrinks differently (IKA-32), so a
    price belongs to a core count and is measured there, never scaled.
    """

    fill: float
    refine: float
    cell: float
    #: A probed cell of the root's double oracle (IKA-294's fourth kind, IKA-322), or
    #: None: priced as any `cell`. Probed cells are among `cells`; this reprices them.
    probe: float | None = None
    #: One inference of a Q that narrows the oracle's probe (``q<k>``, IKA-322).
    q: float = 0.0
    #: Each level below the root of a refined cell's node (IKA-342): a step re-solves every
    #: node on the path back to the root and walks a deeper tree, so a deep refinement
    #: costs more than a shallow one. `_Meter` adds it and `root`; `ms` does not read them.
    level: float = 0.0
    #: Each cell of the root's game, a step (IKA-342): the root's LP is solved again after
    #: every step, and a wide Bayesian root (menus x completions) is most of a step. Since
    #: IKA-467 a step refines `engine_deepen.BATCH` cells and the port counts the root's cells
    #: once a step; before, a step was one refinement.
    root: float = 0.0
    #: An M-SM read's prices (`SmPrices`), which an M-SM read's count clock reads in place of the
    #: deepening's kinds; None: it reads the deepening's.
    sm: SmPrices | None = None

    def ms(
        self, fills: int, refines: int, cells: int, probed: int = 0, qs: int = 0
    ) -> float:
        """Milliseconds of the counted work; `probed` of the `cells` were probes."""
        rest = cells - probed if self.probe is not None else cells
        return (
            fills * self.fill + refines * self.refine + rest * self.cell
            + (probed * self.probe if self.probe is not None else 0.0) + qs * self.q
        )


#: Measured prices, by (machine form, logical cores) -- IKA-293, 2026-09-26.
#:
#: ``local``: one process, the shipped ensemble leaf (value-mc0 + value-mc0-s1) on the
#: local GPU -- a person's opponent. Wall milliseconds, least squares over 624 deepenings
#: (78 recorded M-C positions x 8 labels, m25 to m1000o24): R^2 0.979 against 0.581 for
#: one number of cells a second (4,478/s at best; IKA-33's 1,500/s was 3.06x slow). Held
#: out by halves: R^2 0.976 / 0.980, totals within 2%.
#:
#: ``served``: the board's shape (24 workers over 2 inference servers, one server arm, the
#: 16 cores busy), CPU milliseconds of every process (workers, port, servers) above the
#: width-12 depth-1 arm, least squares over 11 same-arm board runs of 300 games (m100 to
#: m3000o24, swaps and breadth alone). A fill there costs what it costs locally; a cell
#: 5.6x (the port, the server's forward passes and the Python are all on the CPU).
#:
#: One core only (the counts above were run one process a worker); IKA-32 measures the
#: others, per kind, rather than scaling these.
#:
#: ``local``'s `level` and `root` (IKA-342, 2026-09-27): the long reads of the analysis
#: mode (width 64, a Bayesian root, the guard at 8 and 32) ran 1.5x (guard 8) to 2.2x
#: (guard 32) past the three prices above -- a step's time did not fall with its cells, and
#: rose with the refined cell's level and the root's size. Least squares over the steps of
#: 24 reads (8 recorded M-C positions x guards 8 / 32 / 32 with a discount, 30 s each, the
#: GPU leaf, one thread), the three prices held: 0.36 ms a level, 0.52 us a root cell (halves:
#: 0.41 / 0.40 ms and 0.54 / 0.12 us). The reads' wall over the priced clock went from 1.49
#: / 2.18 (guard 8 / 32) to 0.87 / 0.95.
#:
#: These prices were measured on Python's deepening (before IKA-464). The port's deepening
#: reads its budget in the same units (`engine_deepen`), so a count-clock move stops where the
#: same work would have; how many cells the port reads in those milliseconds of wall time
#: was not measured again. They were fitted on steps of one cell; a step of
#: `engine_deepen.BATCH` cells (IKA-467) solves the root once for all of them and fills their
#: children at once, and the prices were not fitted again for it.
COSTS: dict[tuple[str, int], Cost] = {
    ("local", 1): Cost(fill=4.925, refine=1.494, cell=0.0286, level=0.36, root=0.00052,
                       sm=SM_LOCAL_1),
    ("served", 1): Cost(fill=4.990, refine=1.354, cell=0.1602),
}

#: A record's deepening label where a side did not deepen (generation and the board never
#: deepen; `selfplay.GameRecord.deepen`).
DEFAULT_DEEPEN = "none"

#: The swap oracle's candidates as a width: every legal action (``sall``).
ALL_ACTIONS = 1 << 30


def cells_for_seconds(seconds: float, cores: int = 1, *, form: str = "local") -> int:
    """The budget that fits in `seconds` on `cores` logical cores (the human's clock), in
    units of one cell at `COSTS[form, cores]`'s prices.

    Spend it with ``cost=COSTS[form, cores]``: each fill and each refinement is then charged
    its own price in cells, so the budget stops where the clock would. It is still a count
    -- the same answer on a busy machine and an idle one.
    """
    try:
        cost = COSTS[form, cores]
    except KeyError:
        measured = sorted(COSTS)
        raise ValueError(
            f"no measured prices for {form!r} on {cores} core(s); measured: {measured}. "
            "A price is measured at its core count, not scaled (IKA-32)"
        ) from None
    return max(0, int(seconds * 1000.0 / cost.cell))


#: An endless read's budget (`EndlessBudget` without a cap): more units than any read reaches,
#: and it fits the page's u32. The reading is this once the read is told to stop.
ENDLESS = (1 << 31) - 1

#: A budget's gate (IKA-344's ponder, `humanplay.PonderGate`): called at every reading of the
#: budget with the units read and the counted work so far (`_Meter.work`), it returns the units
#: the read sees (below the budget: read on).
Gate = Callable[[float, int], float]


def _amount(name: str, value: float) -> float:
    """``value`` as a finite, non-negative float, or a ValueError / TypeError naming ``name``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} is a number, not {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out < 0:
        raise ValueError(f"{name} is finite and >= 0, not {value!r}")
    return out


def _predicate(name: str, value: object, *, required: bool = False) -> None:
    if value is None and not required:
        return
    if not callable(value):
        raise TypeError(f"{name} is a callable, not {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class WallBudget:
    """Wall-clock search budget in milliseconds since ``start`` (`time.perf_counter` seconds;
    None: the read's own start). ``stop`` reads the budget as spent once it returns true (the
    memory brake); ``gate`` filters each reading (`Gate`, the ponder)."""

    ms: float
    stop: Callable[[], bool] | None = None
    start: float | None = None
    gate: Gate | None = None

    def __post_init__(self) -> None:
        _amount("WallBudget.ms", self.ms)
        _predicate("WallBudget.stop", self.stop)
        _predicate("WallBudget.gate", self.gate)
        if self.start is not None and not math.isfinite(float(self.start)):
            raise ValueError(f"WallBudget.start is finite, not {self.start!r}")


@dataclass(frozen=True, slots=True)
class CountedBudget:
    """Deterministic counted-work search budget in cell-equivalent units: ``cells`` counted
    cells (``prices`` None: the port counts them, IKA-33), or units of one cell at ``prices``
    (`Cost`; an M-SM read of the vp prior reads `Cost.sm`). ``stop`` and ``gate`` as
    `WallBudget`'s; a gate reads priced units only."""

    cells: float
    prices: Cost | None = None
    stop: Callable[[], bool] | None = None
    gate: Gate | None = None

    def __post_init__(self) -> None:
        _amount("CountedBudget.cells", self.cells)
        if self.prices is not None and not isinstance(self.prices, Cost):
            raise TypeError(
                f"CountedBudget.prices is a deepen.Cost or None, not {type(self.prices).__name__} "
                "(M-SM's SmPrices ride on Cost.sm)")
        _predicate("CountedBudget.stop", self.stop)
        _predicate("CountedBudget.gate", self.gate)
        if self.gate is not None and self.prices is None:
            raise ValueError("a gate reads priced units: give CountedBudget.prices")


@dataclass(frozen=True, slots=True)
class SimBudget:
    """Fixed M-SM simulation count budget (the port's ``sims``)."""

    sims: int

    def __post_init__(self) -> None:
        if isinstance(self.sims, bool) or not isinstance(self.sims, int) or self.sims < 0:
            raise ValueError(f"SimBudget.sims is an int >= 0, not {self.sims!r}")


@dataclass(frozen=True, slots=True)
class EndlessBudget:
    """Run until an external ``stop`` predicate fires (the analysis mode), or ``cap_ms``
    milliseconds since ``start`` if set. Slices are wall time, or one step each when
    ``stepped`` (a read stopped after a count of steps: the same answer on any machine)."""

    stop: Callable[[], bool]
    cap_ms: float | None = None
    start: float | None = None
    stepped: bool = False

    def __post_init__(self) -> None:
        _predicate("EndlessBudget.stop", self.stop, required=True)
        if self.stepped and self.cap_ms is not None:
            raise ValueError("EndlessBudget.stepped is machine-independent and cannot set cap_ms")
        if self.cap_ms is not None:
            _amount("EndlessBudget.cap_ms", self.cap_ms)
        if isinstance(self.start, bool) or (self.start is not None and not math.isfinite(float(self.start))):
            raise ValueError(f"EndlessBudget.start is finite, not {self.start!r}")


#: A read's budget: which clock it reads and how much of it.
SearchBudget = WallBudget | CountedBudget | SimBudget | EndlessBudget


def is_wall_budget(b: SearchBudget) -> bool:
    """Whether the budget reads the wall clock (not a count: two runs may differ)."""
    return isinstance(b, WallBudget | EndlessBudget)


def budget_seconds(b: SearchBudget) -> float | None:
    """The wall seconds a budget allows, or None (counted, simulations, or endless uncapped)."""
    if isinstance(b, WallBudget):
        return b.ms / 1000.0
    if isinstance(b, EndlessBudget) and b.cap_ms is not None:
        return b.cap_ms / 1000.0
    return None


def from_legacy(cost: Cost | None, cells: float) -> CountedBudget:
    """Legacy compatibility shim: the old ``(cost, cells)`` pair of `engine_deepen.deepen_move`
    and `humanplay.solve_move` as a typed budget. Only a counted budget can be spelled so; a
    wall clock, a stop or a gate is a `SearchBudget` built by the caller."""
    if cost is not None and not isinstance(cost, Cost):
        raise TypeError(
            f"a legacy cost is a deepen.Cost or None, not {type(cost).__name__}: "
            "pass search_budget=WallBudget(...) / EndlessBudget(...) instead")
    return CountedBudget(cells=cells, prices=cost)


class _Meter:
    """What a deepening has spent, by kind, and its reading in units of one cell.

    Without a `Cost` the reading counts cells as IKA-33 did (a refined cell's own turn is
    one); with one, each fill and refinement is charged its price in cells as well.
    `engine_deepen` reads the port's counts into one before every step of a `CountedBudget`.
    """

    def __init__(self, cost: Cost | None) -> None:
        self.cost = cost
        self.fills = 0
        self.refines = 0
        self.cells = 0
        #: Of `cells`, the oracle's probes (IKA-322's fourth kind).
        self.probed = 0
        #: Inferences of the Q that narrows the probe. Counted, not charged to cells.
        self.qs = 0
        #: The refined cells' nodes' levels, summed (`Cost.level`'s count, IKA-342).
        self.levels = 0
        #: The root game's cells at each step that refined, summed (`Cost.root`'s count; at
        #: each refinement before IKA-467, when a step was one).
        self.roots = 0
        #: An M-SM read's work priced by `SmPrices` (milliseconds), in place of the kinds above;
        #: None: the deepening's kinds.
        self.sm_ms: float | None = None

    def refined(self, cells: int, fills: int, level: int = 0, root: int = 0) -> None:
        self.refines += 1
        self.cells += cells
        self.fills += fills
        self.levels += level
        self.roots += root

    @property
    def spent(self) -> float:
        if self.cost is None:
            return self.refines + self.cells
        if self.sm_ms is not None:
            ms = self.sm_ms
        else:
            ms = self.cost.ms(self.fills, self.refines, self.cells, self.probed, self.qs)
            if self.cost.level and self.levels:
                ms += self.cost.level * self.levels
            if self.cost.root and self.roots:
                ms += self.cost.root * self.roots
        return ms / self.cost.cell

    @property
    def work(self) -> int:
        """Counted work so far: fills, refinements and cells. Every step adds to it, so a
        budget's `Gate` keyed on it (a ponder's stop point) replays the same stop."""
        return self.fills + self.refines + self.cells


#: Why a deepened line stopped (`Deepened.lines`, in this order).
LINE_STOPS = ("ended", "decided", "guard", "budget")


@dataclass(frozen=True, slots=True)
class Deepened:
    """What one deepened move did, for the record of the decision it answered."""

    #: The budget asked for, in cells.
    budget: int
    #: Cells resolved beyond the depth-1 matrix: each refined cell's turn and every cell
    #: of the child matrices it opened. Can pass `budget` by the last step.
    cells: int
    #: Cells given a deeper value, at any level.
    expanded: int
    #: Plies the deepest refined cell looks: 1 when nothing was refined, 2 when only root
    #: cells were, 3 when a child's cell was, and so on.
    depth: int
    #: Cells found unrefinable (a turn that paused for a mid-turn switch, a child with no
    #: action on one side, a child the LP could not solve). They keep their value.
    refused: int = 0
    #: Whether the root's double oracle was asked. The three counts below are written only
    #: then.
    oracle: bool = False
    #: Cells the oracle's probes filled (outside actions against the other side's support).
    probed: int = 0
    #: Actions the oracle added to the root, both sides.
    widened: int = 0
    #: Fills this deepening made (children, probes, added rows and columns): `Cost.fill`'s count.
    fills: int = 0
    #: Whether the oracle swapped: each action it added pushed a weightless one out.
    swap: bool = False
    #: Actions it pushed out.
    swapped: int = 0
    #: Each side's single slot options the root's menu covered before and no longer does:
    #: what the swaps took out of `narrow`'s cover, said rather than dropped.
    uncovered: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    #: The completions of the other side's bench the root was solved over (IKA-294's
    #: Bayesian root), or 0: a node with no bench hidden, read as one game.
    classes: int = 0
    #: Whether a Q narrowed the oracle's probe (``q<k>``, IKA-322; the port's oracle does
    #: not). The two counts below are written only then.
    q_probe: bool = False
    #: Inferences of the Q: one for an open root, one per completion for a Bayesian one.
    q: int = 0
    #: Steps whose short list gained nothing, so every outside action was probed.
    qfull: int = 0
    #: The depth guard the caller set, or None. The four below are always counted and
    #: written only when it is set.
    levels: int | None = None
    #: Why the deepening ended: "budget" (spent), "exhausted" (nothing left worth a
    #: step, the guard included), or "" (it never stepped: a zero budget).
    stop: str = ""
    #: The deepened lines -- the branches the tree ends in -- by why each stopped:
    #: (a finished game, a node with nothing left worth a step, a node at the guard with
    #: cells still worth one, a node the budget stopped first).
    lines: tuple[int, int, int, int] = (0, 0, 0, 0)
    #: Steps where a cell past the guard was worth more than the ones taken (once a step,
    #: however many cells the step refined: IKA-467).
    guarded: int = 0
    #: Whether the children's menus came from a Q. The two below then.
    child_q: bool = False
    #: The Q's requests for the children (one a step that opened a child: a step of
    #: ``batch`` cells asks for all of them at once, IKA-467) and the child positions they
    #: ranked.
    child_passes: int = 0
    child_ranked: int = 0
    #: Actions the root was widened by mid-read (`grow`, IKA-354), both sides, and the
    #: cells that filled. Written only when an action was added.
    grown: int = 0
    grown_cells: int = 0
    #: Cells a step refined (IKA-467; 1 before it) and the steps taken (an oracle's widening
    #: is a step too). Written always.
    batch: int = 1
    steps: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "cells": self.cells,
            "expanded": self.expanded,
            "depth": self.depth,
            "batch": self.batch,
            "steps": self.steps,
            **({"classes": self.classes} if self.classes else {}),
            **({"refused": self.refused} if self.refused else {}),
            **(
                {"probed": self.probed, "widened": self.widened, "fills": self.fills}
                if self.oracle
                else {}
            ),
            **({"swapped": self.swapped} if self.swap else {}),
            **({"q": self.q, "qfull": self.qfull} if self.q_probe else {}),
            **(
                {"childQ": self.child_passes, "childRanked": self.child_ranked}
                if self.child_q
                else {}
            ),
            **(
                {
                    "levels": self.levels,
                    "stop": self.stop,
                    "lines": dict(zip(LINE_STOPS, self.lines, strict=True)),
                    "guarded": self.guarded,
                }
                if self.levels is not None
                else {}
            ),
            **(
                {"uncovered": [list(side) for side in self.uncovered]}
                if any(self.uncovered)
                else {}
            ),
            **(
                {"grown": self.grown, "grownCells": self.grown_cells}
                if self.grown
                else {}
            ),
        }


@dataclass
class Root:
    """A side's root as a page reads it (`progress.Reader`): the Bayesian game of
    `search.belief_solve` (an open node is one exact completion of weight 1).

    One row set (this side's actions, ``own``), a matrix per completion ``k`` of the other
    side's bench in this side's orientation (``prices``; side 1's is side 0's negated
    transpose), their weights ``w`` (summing to 1), and the Bayesian equilibrium over them.
    ``deep`` and ``refused`` are the root's cells ``(k, i, j)`` the deepening read deeper
    than the leaf, and the ones it could not. ``port`` is the port's snapshot it was read
    from (None at a depth-1 answer)."""

    side: int
    own: list[SideAction]
    other: list[SideAction]
    items: list[Any]
    w: np.ndarray
    prices: list[np.ndarray]
    equilibrium: Any  # BayesianEquilibrium
    deep: set[tuple[int, int, int]] = field(default_factory=set)
    refused: set[tuple[int, int, int]] = field(default_factory=set)
    port: dict[str, Any] | None = None

    @property
    def value(self) -> float:
        return float(self.equilibrium.value)


@dataclass(frozen=True, slots=True)
class Step:
    """One report of a deepening's progress (IKA-332), for a `progress` callback.

    The counts are the ones `Deepened` ends with, as they stand after this step. `root`
    is a `Root`: read it inside the callback, and never write to it.
    """

    #: 0 at the depth-1 answer, then 1, 2, ... per slice the port ran; ``done`` repeats
    #: the last.
    index: int
    #: ``start``, ``refine`` (a slice of the read) or ``done``.
    kind: str
    root: Any
    budget: int
    #: The budget's reading of the work so far (`_Meter.spent`): cells, or the cost's units.
    spent: float
    cells: int
    fills: int
    refines: int
    expanded: int
    depth: int
    refused: int
    probed: int = 0
    widened: int = 0
    swapped: int = 0
    #: Actions the root was widened by mid-read so far (`grow`, IKA-354).
    grown: int = 0


#: A progress callback: called with each `Step`, returns nothing, changes nothing.
Progress = Callable[[Step], None]

#: A widening of the root mid-read (IKA-354): called before each slice of the read with the
#: budget's reading so far (`_Meter.spent`), it returns each side's actions to add -- (side
#: 0's, side 1's) -- or None.
Grow = Callable[[float], "tuple[Sequence[SideAction], Sequence[SideAction]] | None"]


def announce_depth1(
    progress: Progress,
    side: int,
    own: Sequence[SideAction],
    other: Sequence[SideAction],
    items: Sequence[Any],
    weights: np.ndarray,
    prices: Sequence[np.ndarray],
    equilibrium: Any,  # noqa: ANN401 - BayesianEquilibrium
) -> None:
    """A side's node that is not deepened (`belief_solve`), reported as one: ``start`` and
    ``done`` at depth 1."""
    w = np.asarray(weights, dtype=np.float64)
    root = Root(side=side, own=list(own), other=list(other), items=list(items), w=w / w.sum(),
                prices=[np.asarray(p, dtype=np.float64) for p in prices], equilibrium=equilibrium)
    for kind in ("start", "done"):
        progress(Step(index=0, kind=kind, root=root, budget=0, spent=0.0, cells=0, fills=0,
                      refines=0, expanded=0, depth=1, refused=0))


def _lost_options(
    reg: Regulation, given: Sequence[SideAction], now: Sequence[SideAction]
) -> tuple[str, ...]:
    """Labels of the single slot options `given` covered and `now` does not."""
    before = slot_options(reg, given)
    after = slot_options(reg, now)
    return tuple(sorted(before[key] for key in set(before) - set(after)))


__all__ = [
    "ALL_ACTIONS",
    "COSTS",
    "DEFAULT_DEEPEN",
    "ENDLESS",
    "LINE_STOPS",
    "MAX_LEVELS",
    "SM_LOCAL_1",
    "Cost",
    "CountedBudget",
    "Deepened",
    "EndlessBudget",
    "Gate",
    "Grow",
    "Progress",
    "Root",
    "SearchBudget",
    "SimBudget",
    "SmPrices",
    "Step",
    "WallBudget",
    "announce_depth1",
    "budget_seconds",
    "cells_for_seconds",
    "from_legacy",
    "is_wall_budget",
]
