"""One game against a person, on a clock (IKA-330, stage 1).

A person plays one side at the terminal and the agent plays the other. The game is
advanced on the port the way self-play advances it -- the turn's outcome weights drawn
once from the game's generator, a mid-turn switch answered where the port pauses, the
replacement phase after the turn -- and the person is shown only what their side can see:
the open team sheets, their own side exactly, the opponent's active Pokemon with HP as
the game displays it (`hpdisplay`), and of the opponent's bench only the Pokemon it has
shown. Which four the opponent brought stays hidden until they come out.

**The agent** is the one that ships in M-C, with a clock instead of a fixed width:

- its leaf (the M-C ensemble when it is there, hp-share otherwise, said at the start),
- its menus ranked by the leaf (``rank_by_leaf``), filled by ``q-nocover`` when a Q is
  available (IKA-274 stage 2; the user's decision of 9/26 for boards and human play) and
  by the default fill otherwise, with a printed note,
- its selection solved on the spot from the two sheets (`selection.solve_selection`, as
  `poolplay` does), drawn from the pure equilibrium, and its belief about the person's
  bench taken from the same solve,
- the hidden bench, as everything M-C plays.

**The clock** (`plan_move`, the rule IKA-322 is to replace). Per move decision the budget
is ``seconds``. The records say where time is worth spending: at large budgets width beats
depth (IKA-293: deepening arms lose about -25 to width 40 at depth 1), deepening the nodes
where a bench is still hidden brought a deepened width-12 agent level with d1@40
(IKA-294, the ``h`` labels), and width 48 against 24 is +3.4 (IKA-12). So the rule is
width first, depth with what is left:

1. The widest menu in `WIDTHS` whose predicted depth-1 node fits in `WIDTH_SHARE` of the
   budget. The prediction is `NODE_TIME` (a fixed cost plus a price per resolved cell --
   rows x columns x completions of the person's bench), measured here (IKA-330) per core
   count; an unmeasured count uses the nearest measured one below it, which predicts
   slow and so errs narrow.
2. The rest of the budget deepens the root best first, hidden nodes included, in the port
   (`engine_deepen`, IKA-464; the children's menus by the Q's 8), with the root's swap oracle
   when ``Agent.oracle`` is set (IKA-307: at equal CPU, width alone beat width 12 +
   deepening at every budget it tried, and the oracle added +14 to +23 Elo to deepening;
   the tools set it, `PLAY_ORACLE`). The port's deepening was not weaker than Python's
   (`deepen.py`, the children by `narrow`'s damage order) at the same time: SPRT(-10, 0)
   H1 over 919 pairs, +12.5 Elo [-2.2, +27.2]; IKA-464 then removed Python's.

**The deadline.** Two clocks, ``wall`` (the default) and ``count``:

- ``wall`` stops the deepening at the budget by the wall clock: the budget is handed to
  the deepening as a `deepen.WallBudget` of milliseconds, read on the elapsed time where a
  `deepen.CountedBudget` would read the counted work. The deepening is anytime -- the root is re-solved after
  every step -- so the answer at the deadline is the last one solved, and the overrun is
  the last step. If the menus and the depth-1 node already used the budget, no step is
  taken. A game on this clock depends on the machine's speed and is not replayed by seed.
- ``count`` spends the rest of the budget as `deepen.cells_for_seconds` counts it, with
  the measured prices (`deepen.COSTS`, 1 core only today): the same seed and the same
  person play the same game, byte for byte, on any machine.

Both clocks use the same width rule, which reads counts only, so the width of every move
is a function of the position. What the prediction cannot bound is the depth-1 node
itself; its time is written per move beside the budget (`clock` below).

**Records.** One line per game, in the shape `pool_match` writes (`GameRecord.to_json`,
`provenance`, the pool and the picks): each decision's two menus, the agent's mixture and
the agent's model of the person's (the reply its solve holds, averaged over completions by
the belief's weights), what each side played, and per move decision its ``plan`` (budget,
width, deepening budget and what the deepening did). The person's inputs are written as
the lines a script would give (``human.inputs``), so a game with a person replays from its
own record. The wall clock (``searchSeconds``, and per decision the seconds against the
budget) goes to a second file beside it (``<out>.clock.jsonl``), so the game file is the
game alone and two replays compare as bytes.

**Watching** (IKA-332). A `listener` -- ``listener(kind, payload)``, Python objects, nothing
serialised -- hears the game as it goes: ``sheets`` and ``select`` before the selection,
``board`` (the board as the person sees it) before every decision, ``think`` when the agent
starts a move, ``step`` with a `progress.Snapshot` of its answer as it forms (the first and
the last of each move always, the ones between at most every ``interval_ms``), ``answer``
when it has one (its mixture and value -- not the action it drew, which the person sees in
``turn`` after they have chosen), ``prompt`` when the person is asked, ``turn`` and ``end``.
The snapshots only read the search's tree, so a game on the count clock is the same game,
byte for byte, with a listener and without (`liveview` is the listener that shows it).
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from . import engine, luck
from .action_filter import drop_dead_actions
from .actions import PassAction, SideAction, side_actions, switch_actions_after_faint, target_names
from .chance import ChanceConfig
from .deepen import ALL_ACTIONS, COSTS, CountedBudget, SearchBudget, WallBudget, cells_for_seconds
from .equilibrium import EquilibriumError
from .hidden import (
    DEFAULT_BENCH_DROP,
    Determinization,
    completions,
    identity,
    seen_identities,
    seen_slots,
    shown_species,
)
from .hpdisplay import displayed_percent, uses_floor_display
from .payoff import HP_SHARE, Objective
from .position import Position
from .priors import SampledSet
from .progress import Reader, Recorder, action_label, part_json, slot_part
from .regulation import Regulation
from .search import belief_solve
from .selection_cache import BenchPrior, BookEntry
from .selfplay import (
    MAX_TURNS,
    Decision,
    GameRecord,
    LeafEvaluator,
    _believed,
    _bench_weights,
    _close_record,
    _do_self_switch_node,
    _HiddenBench,
    _menus,
    _sample_index,
    _set_json,
    _shown_record,
    position_from_sets,
)
from .teams import Roster, pick_four_indices

# ----------------------------------------------------------------------------- the rule

#: The menu widths the rule chooses from, narrowest first. 48 is the human form IKA-32
#: timed; 64 is about every legal action of a doubles side (48 x 44 on average, IKA-293).
#: 18, 26 and 36 are IKA-307's width-only optima at its three budgets (1 game = 1.05, 1.7
#: and 2.65 CPU seconds a player): at equal CPU, width alone beat width 12 + deepening by
#: 16-32 Elo at each, so a small budget spends itself on the widest of these that fits.
WIDTHS = (8, 12, 16, 18, 24, 26, 32, 36, 48, 64)

#: The share of the budget the depth-1 node may be predicted to take. The rest deepens.
WIDTH_SHARE = 0.5

#: Below this many milliseconds left for it, a move does not deepen at all: one step of
#: the deepening is a fill of child matrices, a few to a few tens of milliseconds.
MIN_DEEPEN_MS = 20.0


@dataclass(frozen=True, slots=True)
class NodeTime:
    """What a depth-1 move node costs the agent, in wall milliseconds: its menus (the
    ranking included) and the fixed work of the node, plus a price per resolved cell."""

    fixed_ms: float
    cell_ms: float

    def ms(self, cells: int) -> float:
        return self.fixed_ms + self.cell_ms * cells


#: Measured (IKA-330 §3), by (machine form, port threads): least squares of each move
#: node's own time (menus through the depth-1 solve, no deepening: `--width-only`) on its
#: cells, M-C ensemble leaf on the local GPU, Q ranking.
NODE_TIME: dict[tuple[str, int], NodeTime] = {
    ("local", 1): NodeTime(fixed_ms=39.3, cell_ms=0.04176),
    ("local", 8): NodeTime(fixed_ms=13.9, cell_ms=0.02851),
}


def node_time(cores: int, form: str = "local") -> NodeTime:
    """`NODE_TIME` at ``cores``, or at the nearest measured count below it (slower: the
    rule then errs narrow). Below every measured count, the smallest."""
    measured = sorted(c for f, c in NODE_TIME if f == form)
    if not measured:
        raise ValueError(f"no node times for form {form!r}; measured: {sorted(NODE_TIME)}")
    below = [c for c in measured if c <= cores]
    return NODE_TIME[form, below[-1] if below else measured[0]]


@dataclass(frozen=True, slots=True)
class MovePlan:
    """How one move decision spends its budget."""

    budget_ms: float
    width: int
    #: Cells of the depth-1 node at that width: rows x columns x completions.
    cells: int
    predicted_ms: float
    #: What is left for the deepening, in milliseconds (0: no deepening).
    deepen_ms: float

    def to_json(self) -> dict[str, Any]:
        return {
            "budgetMs": round(self.budget_ms, 3),
            "width": self.width,
            "nodeCells": self.cells,
            "predictedMs": round(self.predicted_ms, 3),
            "deepenMs": round(self.deepen_ms, 3),
        }


def plan_move(
    seconds: float,
    cores: int,
    rows: int,
    cols: int,
    classes: int,
    *,
    form: str = "local",
    width_only: bool = False,
    share: float = WIDTH_SHARE,
    width: int | None = None,
) -> MovePlan:
    """Width first, depth with the rest (the module's docstring; IKA-322 replaces this).

    ``rows`` / ``cols`` are the agent's and the person's legal actions here, ``classes``
    the completions of the person's bench the agent believes (1 when nothing is hidden).
    The widest of `WIDTHS` whose node is predicted within `WIDTH_SHARE` of the budget, or
    the narrowest when none is; what the prediction leaves goes to the deepening, unless
    it is under `MIN_DEEPEN_MS` or ``width_only``. ``share`` replaces `WIDTH_SHARE` (the
    first width of an agent that widens mid-read, IKA-354). ``width`` fixes the width
    instead of the rule (a board's ``d1@W``: IKA-333's time match compares it with the
    rule); the rest of the budget is still the deepening's.
    """
    budget_ms = max(0.0, seconds * 1000.0)
    price = node_time(cores, form)
    fixed = width

    def cells_at(width: int) -> int:
        return min(width, rows) * min(width, cols) * max(classes, 1)

    width = WIDTHS[0]
    for candidate in WIDTHS:
        if price.ms(cells_at(candidate)) <= share * budget_ms:
            width = candidate
        # Past every legal action on both sides a wider menu is the same menu.
        if candidate >= rows and candidate >= cols:
            break
    if fixed is not None:
        width = fixed
    predicted = price.ms(cells_at(width))
    left = budget_ms - predicted
    deepen_ms = 0.0 if width_only or left < MIN_DEEPEN_MS else left
    return MovePlan(budget_ms, width, cells_at(width), predicted, deepen_ms)


class Halt:
    """The memory watch's brake on a move (IKA-343) as a budget's ``stop`` predicate
    (`deepen.WallBudget` / `CountedBudget`): true once ``event`` is set, and remembers that
    it was (`stopped`, the clock file says so). Unset, it changes no reading, so a game it
    never stops is the same game. A `MemoryBrake` measures this move's growth from here
    (IKA-355)."""

    def __init__(self, event: threading.Event) -> None:
        self.event = event
        #: Whether the brake was read as set.
        self.stopped = False
        if isinstance(event, MemoryBrake):
            event.begin()

    def __call__(self) -> bool:
        if self.event.is_set():
            self.stopped = True
            return True
        return False


class MemoryBrake(threading.Event):
    """The memory watch's brake on a person's game (IKA-355): an `Event` the watch sets
    and clears, which also hears when a move starts deepening (`Halt`), so the watch
    can tell this move's growth from other work's (``on_begin``), and keeps the watch's
    words for the stop (``why``, the page's)."""

    def __init__(self) -> None:
        super().__init__()
        self.on_begin: Any = None  # noqa: ANN401
        self.why = ""

    def begin(self) -> None:
        if self.on_begin is not None:
            self.on_begin()


class PonderGate:
    """A budget's gate (`deepen.Gate`) that keeps a move deepening past its own budget
    until the other side has chosen (IKA-344, ponder).

    Both sides choose at the same time, so the person is asked when the agent starts its
    move, and the agent deepens the same position until ``ready`` says the person has
    chosen -- its own budget read first in any case (the budget is a floor: a person who
    answers at once meets the same agent as without ponder), and ``cap`` units at most.
    The agent draws its action from the mixture it has then; the person's action is read
    only after that.

    ``ready(units, work)`` is asked at each reading of the budget: an `Event`'s
    ``is_set`` for a person (`HumanGame`), a count for a board. The first ``work``
    (`deepen._Meter.work`, which every step adds to) it was read true at is kept
    (`ready_work`); given back as ``stop_at`` with ``replay``, ready is ``work >=
    stop_at`` and the count clock deepens to the same step -- the same game, byte for byte.

    `floor` is set once the move's own budget has been read: the move could be played. A
    board where both sides ponder hands each side the other's `floor` as ``ready``.
    """

    def __init__(
        self,
        cells: float,
        cap: float,
        ready: Callable[[float, int], bool] | None = None,
        *,
        replay: bool = False,
        stop_at: int | None = None,
    ) -> None:
        #: The move's own budget, in the budget's units.
        self.cells = cells
        #: Past this many units the move stops, chosen or not.
        self.cap = max(float(cap), float(cells))
        self.ready = ready
        self.replay = replay
        self.stop_at = stop_at
        #: The first ``work`` read ready (None: never, the deepening ended first).
        self.ready_work: int | None = None
        #: Whether it held a reading at or past the budget: deepened past its own budget.
        self.held = False
        #: Whether the cap stopped it before the person had chosen.
        self.capped = False
        self.floor = threading.Event()
        self._hold = math.nextafter(float(cells), -math.inf)

    def _is_ready(self, units: float, work: int) -> bool:
        if self.replay:
            if self.stop_at is None or work < self.stop_at:
                return False
            # Written as it was when played: the replay's record is the game's.
            self.ready_work = self.stop_at
            return True
        if self.ready_work is not None:
            return True
        if self.ready is not None and self.ready(units, work):
            self.ready_work = work
            return True
        return False

    def __call__(self, units: float, work: int) -> float:
        if units >= self.cells:
            self.floor.set()
        if self._is_ready(units, work):
            return units
        if units >= self.cap:
            self.capped = True
            return units
        if units >= self.cells:
            self.held = True
            return self._hold
        return units


class Tally:
    """A budget's gate that keeps the last reading (`last`, in the budget's units: what a
    move spent when it stopped) and passes it to ``then`` (a `PonderGate`), or through."""

    def __init__(self, then: PonderGate | None = None) -> None:
        self.then = then
        self.last = 0.0

    def __call__(self, units: float, work: int) -> float:
        self.last = units
        return units if self.then is None else self.then(units, work)


CLOCKS = ("wall", "count")

# ----------------------------------------------------------------------------- defaults
# What `tools/play_human.py` and `tools/play.py` play with when no flag says otherwise
# (IKA-343): the allocation IKA-307 measured best, spread over the cores IKA-32 measured
# useful, under IKA-334's card cap and IKA-337's memory watch.

#: The root's swap oracle while deepening: every legal action (``sall``). IKA-307: at equal
#: CPU, the oracle added +14.6 / +13.9 / +22.5 Elo to deepening alone at its three budgets,
#: so "width first, the rest to deepening" became "the rest to deepening with the oracle"
#: (the ``s...h`` labels). With the menu already at every legal action (width 64 on most
#: turns) it asks nothing; it matters where the legal list is longer than the width.
PLAY_ORACLE = ALL_ACTIONS

#: The deepening's depth discount for a person's game, the analysis mode and the time match: a
#: cell below the root inherits its parent's priority times 0.3 a ply, so the read widens near
#: the root before it digs. IKA-477 (1 thread, 4 s a move): 0.3 against none +17.7 Elo
#: [+1.6, +33.9] over 646 pairs (SPRT(0, 10) undecided), 4 s against 1 s at 0.3 SPRT(0, 10) H1
#: (+33.3 [+13.1, +53.8]; at none -0.6), 0.5 against 0.3 -34.9 [-69.6, -0.8], 0.1 against 0.3
#: +2.9 [-31.9, +37.7] (count clock). The user's decision (11/29), on those numbers.
PLAY_DISCOUNT: float | None = 0.3

#: The deepening's depth guard for a person's game and the analysis mode (None would be
#: `deepen.MAX_LEVELS`, 8). IKA-342: 16, measured on Python's deepening. On 16 recorded
#: M-C positions read for 7.5 to 60 s of the count clock, the answer at guard 16 lost less
#: than guard 8's in the game of a long guard-32 read (15 s -0.003, 30 s -0.007 in 11 of 16,
#: 60 s -0.011), and sat nearer the long guard-8 read than guard 32 did: the middle of two
#: references that disagree. A read-only comparison with two references and no truth; the
#: board at equal time waits for IKA-333's tools.
PLAY_MAX_LEVELS: int | None = 16

#: Threads a move spreads over: the port's cell threads (`use_threads`). IKA-32 §12.5
#: measured 4 on Python's deepening (the port's cells, three worker processes expanding the
#: deepening's cells ahead, a big game's two LPs at once, the leaf's CUDA graphs): steps in
#: the same seconds were 1.41 / 1.34 / 1.15x at 4 threads and 1.33 / 1.28 / 1.12x at 8
#: (5 / 15 / 45 s a move), 16 slower still; 4 also leaves the other half of an 8-core
#: machine to the analysis mode. The port's deepening (IKA-464) was not measured again.
PLAY_THREADS = 4

#: Whether the agent reads on while the person chooses (IKA-344, ponder). Off until a
#: same-time board has shown it stronger (IKA-333's tool); ``--ponder on`` turns it on.
PLAY_PONDER = False

#: The longest a move reads when it ponders, in seconds from the start of the move: past
#: it the agent waits with the answer it has. IKA-337's 10-minute read of the shipped form
#: grew the process by 1.25 GB (4.96 -> 6.21 GB of the 10 GB watch), so a move this long
#: stays under the memory watch; the watch still brakes a move that nears it.
PLAY_PONDER_SECONDS = 600.0


#: A person's game (`tools/play_human.py`, IKA-392): the selection is read deeper than the
#: leaf's one estimate of each cell, for the wall clock's 90 s (IKA-30's budget for a
#: selection), on every core. The board that decided it: the reading of 65 cells beat the
#: leaf's selection by +23.2 Elo [+8.0, +38.6]. A count-clock game or one without a leaf keeps
#: the leaf's solve. Generation and `timematch` do not read it.
#:
#: Each cell is read at depth 1 (`L6@0`), not by a depth-2 stage of the ladder, so the same
#: seconds read about twice the cells (IKA-440 stage 3, the user's decision 10/8): at equal
#: cost (148.8 cells against 71.0, 82.7 s against 93.5 s a pair) this beat the depth-2
#: reading of 65 cells by +12.7 Elo [-0.1, +25.6] over 900 pairs. IKA-464 removed the ladder
#: and with it the depth-2 reading; a cell is the depth-1 node (`selection_deep.read_cell`).
#:
#: Pillar 1-a (2026-12-11): where a VPQ arm is served, each cell is read by M-SM instead
#: (``stage=sm``, 512 sims, width 16, the 8 then 11 rectangle, no widening): on 25 regmd-eval
#: pairs (md4 x2) it took 0.8 s a pair against d1's 5.8 s (14 workers) and was +1.5 Elo over
#: d1 inside a 16,384-sim M-SM reference (`records/2026-12-11-gamechanger-3pillar-diagnosis.md`).
#: Both were read without widening; the 90 s stays as the reading's cap. Without a VPQ arm the
#: default falls back to the d1 reading (`play_selection_reading`), which widens for the 90 s.
PLAY_SELECTION_READING_D1 = "rects=8-11,confirm=2,shift=add"
PLAY_SELECTION_READING_SM = "rects=8-11,confirm=2,shift=add,stage=sm,sims=512,width=16,fill=off"
#: The default reading when a VPQ arm is served (`play_selection_reading` picks per set-up).
PLAY_SELECTION_READING = PLAY_SELECTION_READING_SM
PLAY_SELECTION_SECONDS = 90.0
#: Short names a person's tool takes for a reading (``--selection-reading d1`` / ``sm``).
PLAY_SELECTION_ALIASES = {"d1": PLAY_SELECTION_READING_D1, "sm": PLAY_SELECTION_READING_SM}


def play_selection_reading(given: str | None = None, *, vpq: bool) -> str:
    """The selection reading a person's tool plays: ``given`` unset or ``default``, the M-SM
    reading (`PLAY_SELECTION_READING_SM`) when a VPQ arm is served, else the depth-1 reading
    (`PLAY_SELECTION_READING_D1`); ``d1`` / ``sm`` name those two; any other spec as written.
    ``none`` is the caller's to handle (the leaf's solve, no reading)."""
    if given is None or given == "default":
        return PLAY_SELECTION_READING_SM if vpq else PLAY_SELECTION_READING_D1
    return PLAY_SELECTION_ALIASES.get(given, given)


def physical_cores() -> int:
    """The machine's physical cores (``psutil``, a dev dependency), else half its logical ones
    (``os.cpu_count`` counts hyper-threads), at least 1."""
    try:
        import psutil  # noqa: PLC0415 - optional

        count = psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001 - absent or failing: the fallback
        count = None
    if not count:
        count = (os.cpu_count() or 2) // 2
    return max(1, int(count))


def thread_count(spec: int | str) -> int:
    """A thread count from ``N`` (1 or more), ``physical`` (`physical_cores`) or ``all`` (every
    logical core, ``os.cpu_count``). For argparse's ``type=`` and a condition's ``threads=``."""
    text = str(spec).strip().lower()
    if text == "physical":
        return physical_cores()
    if text == "all":
        return max(1, os.cpu_count() or 1)
    try:
        count = int(text)
    except ValueError:
        raise ValueError(f"threads is a count, physical or all, not {spec!r}") from None
    if count < 1:
        raise ValueError(f"threads must be >= 1, not {spec!r}")
    return count


def default_threads(cpus: int | None = None) -> int:
    """`PLAY_THREADS`, or fewer on a machine with fewer physical cores (half the logical
    ones, as ``os.cpu_count`` counts them with hyper-threading)."""

    logical = cpus if cpus is not None else (os.cpu_count() or 2)
    return max(1, min(PLAY_THREADS, logical // 2))


def inference_address(given: str | None = None) -> str | None:
    """The machine's inference server to send the reading's requests to (IKA-363), or None.

    ``given`` (a tool's ``--inference``) or else `inference.ENV_SERVER`
    (``POKEURAOU_INFERENCE=host:port``). A server that is named and does not answer stops the
    tool. ``local`` (the leaf in this process) is gone (IKA-460): every leaf is the server's.
    """
    import socket

    from .inference import ENV_SERVER

    address = given if given is not None else os.environ.get(ENV_SERVER, "")
    if address == "local":
        raise SystemExit(
            "--inference local is gone (IKA-460): a node's leaf is the inference server's. "
            "Leave --inference out to start the Rust server (it needs a CUDA card)"
        )
    if not address:
        return None
    host, _, port = address.rpartition(":")
    try:
        socket.create_connection((host, int(port)), timeout=5).close()
    except (OSError, ValueError) as problem:
        raise SystemExit(
            f"no inference server answers at {address!r} ({problem}); start one "
            f"(`pokeuraou-engine inference-server`, IKA-461) or leave --inference out"
        ) from None
    return address


def _vpq_paths(vpq_path: Path | str | Sequence[Path | str] | None) -> list[Path] | None:
    if vpq_path is None:
        return None
    if isinstance(vpq_path, (str, Path)):
        return [Path(vpq_path)]
    paths = [Path(p) for p in vpq_path]
    return paths or None


def inference_address_or_start(
    given: str | None, reg: Regulation, values: Sequence[Path | str] | None,
    q_path: Path | None, say: Any,  # noqa: ANN401 - a callable
    vpq_path: Path | str | Sequence[Path | str] | None = None,
) -> str:
    """`inference_address`, and where none is named, the Rust inference server started for
    this process (IKA-460): the value arm on ``values`` and the Q arm on ``q_path`` (when it
    exists), on the card. Stops with the process (`atexit`).

    A person's game and a reading need CUDA and the Rust server: without a leaf, a card or a
    net the server can take, the tool stops and says why (there is no leaf in this process).
    """
    import atexit

    from .inference import start_server

    named = inference_address(given)
    if named:
        return named
    if not values:
        raise SystemExit(
            "no leaf: --value names the model files the inference server loads (the hp-share leaf "
            "returns as an arm of the Rust server in IKA-460 step 4)"
        )
    from .regulation import repo_root

    arms_q = {"q": q_path} if q_path is not None and Path(q_path).exists() else None
    vpq_list = _vpq_paths(vpq_path)
    arms_vpq = {"vpq": vpq_list} if vpq_list is not None else None
    log = repo_root() / "data" / "human" / "server" / "inference.log"
    try:
        process, address = start_server(
            {"value": [Path(v) for v in values]}, q_arms=arms_q, vpq_arms=arms_vpq,
            regulation=reg.meta.format_id, log=log,
        )
    except (SystemExit, OSError, ImportError) as problem:
        raise SystemExit(
            f"the Rust inference server did not start ({problem}); it needs a CUDA card and "
            f"torch to write the .rnet files. Log: {log}"
        ) from None
    atexit.register(process.terminate)
    say(f"inference server {address} started (the Rust one, log {log})")
    return address


def served_leaf(
    reg: Regulation, address: str, values: Sequence[Path | str], *,
    arm: str = "value", q_path: Path | None = None, q_arm: str = "q",
    vpq_path: Path | str | Sequence[Path | str] | None = None, vpq_arm: str = "vpq",
) -> tuple[Any, Any]:
    """The agent's leaf on the machine's inference server (IKA-363): a `RemoteValue` on arm
    ``arm`` and its encoder, the server's Q arm installed when ``q_path`` is given, and its
    VPQ arm ``vpq_arm`` (M-SM's vp prior, Milestone 2A-1) when ``vpq_path`` is. This
    process imports no torch and holds no CUDA context.

    The server is asked what its arms are, and a server holding other files than
    ``values`` / ``q_path`` stops the tool: the arm's name is what this process was told,
    not what the server loaded.
    """
    from . import qrank
    from .encode import Encoder
    from .inference import RemoteValue

    encoder = Encoder(reg)
    leaf = RemoteValue(address, arm, encoder)
    # The Rust server holds the nets as `.rnet` files named for the `.pt` they came from
    # (IKA-461), so the files are told apart by stem.
    wanted = [Path(v).stem for v in values]
    have = [Path(h).stem for h in leaf.describe()]
    if sorted(have) != sorted(wanted):
        leaf.close()
        raise SystemExit(f"the inference server's arm {arm!r} holds {have}, not {wanted}")
    if q_path is not None:
        qrank.install(served_q(address, q_path, encoder, arm=q_arm))
    vpq_list = _vpq_paths(vpq_path)
    if vpq_list is not None:
        from . import vpq

        remote = vpq.RemoteVP(address, vpq_arm, encoder)
        wanted_vpq = [p.stem for p in vpq_list]
        have_vpq = [Path(f).stem for f in remote.describe()]
        if have_vpq != wanted_vpq:
            raise SystemExit(f"the inference server's VPQ arm {vpq_arm!r} holds {remote.describe()}, "
                             f"not {[p.name for p in vpq_list]}")
        vpq.install(remote)
    return leaf, encoder


def served_q(address: str, q_path: Path, encoder: Any, *, arm: str = "q") -> Any:  # noqa: ANN401
    """The server's Q arm ``arm`` as a `qrank.RemoteQ` (IKA-363), stopping when it holds
    another file than ``q_path``."""
    from . import qrank

    q = qrank.RemoteQ(address, arm, encoder)
    if [Path(f).stem for f in q.describe()] != [Path(q_path).stem]:
        raise SystemExit(
            f"the inference server's Q arm {arm!r} holds {q.describe()}, not {Path(q_path).name}"
        )
    return q


def worker_leaf(reg: Regulation, kind: str, *args: Any) -> Any:  # noqa: ANN401
    """A worker process's leaf (the selection reading's, `selection_deep.PoolReader`), with
    the Q its menus are ranked by installed (IKA-364). ``kind`` is ``served`` (address, arm,
    Q path or None, Q arm, and optionally the VPQ arm's address): the machine's inference
    server's arms; the worker imports no torch. With the VPQ arm's address (Phase S1) the
    arm ``vpq`` there is installed too (`vpq.install`), for a ``stage=sm`` reading."""
    from . import qrank
    from .encode import Encoder
    from .inference import RemoteValue

    if kind != "served":
        raise ValueError(f"a worker's leaf is the server's, not {kind!r}")
    address, arm, q_path, q_arm, *more = args
    encoder = Encoder(reg)
    leaf = RemoteValue(address, arm, encoder)
    if q_path is not None:
        qrank.install(qrank.RemoteQ(address, q_arm, encoder))
    if more and more[0] is not None:
        from . import vpq

        vpq.install(vpq.RemoteVP(more[0], "vpq", encoder))
    return leaf


def worker_spec(*, address: str, q_path: Any, vp_address: str | None = None) -> tuple[Any, ...]:  # noqa: ANN401
    """`worker_leaf`'s arguments for the server's arms and a Q path (None: no Q), and the VPQ
    arm's server (None: none, the spec as it was)."""
    spec = ("served", address, "value", None if q_path is None else str(q_path), "q")
    return spec if vp_address is None else (*spec, vp_address)


def use_threads(threads: int) -> None:
    """Spread one move over `threads` cores (IKA-32 stage 1): the port's cell pool, which
    resolves a read's turns and fills. It changes no move -- only how long it takes -- so a
    game on the count clock is the same game at any count. Python's deepening also expanded
    cells ahead in helper threads or worker processes and solved a big game's two LPs at once
    (IKA-32 stage 2); IKA-464 removed them with it."""
    from . import engine_client

    if threads < 1:
        raise ValueError(f"threads must be >= 1, not {threads}")
    if (engine_client.port_threads() or 1) != threads:
        engine_client.set_port_threads(threads)

# ----------------------------------------------------------------------------- the person


class Person:
    """Whoever plays the other side. Two questions: which four (ordered, the first two
    lead), and which of the legal actions. Each answer is also returned as the line a
    script would give, which the record keeps (`ScriptPerson` reads it back)."""

    kind = "person"

    def select(self, six: Sequence[SampledSet], size: int, text: str) -> tuple[int, ...]:
        raise NotImplementedError

    def choose(self, kind: str, legal: Sequence[SideAction], text: str) -> SideAction:
        raise NotImplementedError


def selection_line(pick: Sequence[int]) -> str:
    """A selection as a script line: the party numbers, 1-based, leads first."""
    return " ".join(str(i + 1) for i in pick)


def parse_selection(line: str, team_size: int, size: int) -> tuple[int, ...]:
    """``"3 1 5 6"`` -> (2, 0, 4, 5). Stops on anything but ``size`` distinct numbers."""
    parts = line.replace(",", " ").split()
    try:
        numbers = [int(p) for p in parts]
    except ValueError:
        raise ValueError(f"a selection is {size} party numbers, not {line!r}") from None
    if len(numbers) != size or len(set(numbers)) != size:
        raise ValueError(f"a selection is {size} different party numbers, not {line!r}")
    if any(n < 1 or n > team_size for n in numbers):
        raise ValueError(f"party numbers run from 1 to {team_size}: {line!r}")
    return tuple(n - 1 for n in numbers)


def parse_choice(line: str, legal: Sequence[SideAction]) -> SideAction:
    """A choice line: a number (1-based, into ``legal``) or the choice string itself
    (``"move 1 1, switch 3"``, as `SideAction.to_choice` writes it)."""
    text = line.strip()
    if text.isdigit():
        index = int(text) - 1
        if not 0 <= index < len(legal):
            raise ValueError(f"{text} is not one of 1..{len(legal)}")
        return legal[index]
    wanted = ", ".join(" ".join(part.split()) for part in text.split(","))
    for action in legal:
        if action.to_choice() == wanted:
            return action
    raise ValueError(
        f"{text!r} is not legal here; legal: {[a.to_choice() for a in legal]}"
    )


class ScriptPerson(Person):
    """Answers from lines, in order: a selection line, then one choice line per question.
    Blank lines and lines starting with ``#`` are skipped. Running out stops the game."""

    kind = "script"

    def __init__(self, lines: Sequence[str]) -> None:
        self.lines = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
        self.at = 0

    @classmethod
    def from_file(cls, path: Path) -> ScriptPerson:
        return cls(path.read_text(encoding="utf-8").splitlines())

    @classmethod
    def from_record(cls, path: Path, line: int = 0) -> ScriptPerson:
        """The inputs of the ``line``-th game of a record file: that person, again."""
        rows = [r for r in path.read_text(encoding="utf-8").splitlines() if r.strip()]
        game = json.loads(rows[line])
        person = cls(game["human"]["inputs"])
        # A pondering agent's stop points (IKA-344), one per move of the agent: a game
        # played with ponder replays only with them (`HumanGame.ponder_stops`).
        stops = [
            d["plan"]["ponder"]["ready"]
            for d in game.get("decisions", [])
            if "ponder" in d.get("plan", {})
        ]
        if stops:
            person.ponder = stops
        return person

    #: The recorded stop points of a pondering agent's moves, or None (`from_record`).
    ponder: list[int | None] | None = None

    def _next(self) -> str:
        if self.at >= len(self.lines):
            raise ValueError(f"the script ran out after {self.at} answers")
        self.at += 1
        return self.lines[self.at - 1]

    def select(self, six: Sequence[SampledSet], size: int, text: str) -> tuple[int, ...]:  # noqa: ARG002
        return parse_selection(self._next(), len(six), size)

    def choose(self, kind: str, legal: Sequence[SideAction], text: str) -> SideAction:  # noqa: ARG002
        return parse_choice(self._next(), legal)


class PolicyPerson(Person):
    """A stand-in for a person: ``first`` takes the first four and the first legal action,
    ``random`` draws from its own generator (so the game's own stream is untouched)."""

    def __init__(self, policy: str, seed: int = 0) -> None:
        if policy not in ("first", "random"):
            raise ValueError(f"a policy person is first or random, not {policy!r}")
        self.kind = policy
        self.rng = np.random.default_rng([seed, 330])

    def select(self, six: Sequence[SampledSet], size: int, text: str) -> tuple[int, ...]:  # noqa: ARG002
        if self.kind == "first":
            return tuple(range(size))
        return tuple(int(i) for i in self.rng.permutation(len(six))[:size])

    def choose(self, kind: str, legal: Sequence[SideAction], text: str) -> SideAction:  # noqa: ARG002
        if self.kind == "first":
            return legal[0]
        return legal[int(self.rng.integers(len(legal)))]


class TerminalPerson(Person):
    """A person at the terminal. A move is asked slot by slot; at any prompt a whole choice
    string (or ``#<n>`` for the n-th legal action) is taken too."""

    kind = "terminal"

    def __init__(
        self,
        reg: Regulation,
        loc: Any = None,  # noqa: ANN401 - names.Localiser or None
        *,
        read: Callable[[str], str] | None = None,
        out: TextIO | None = None,
    ) -> None:
        self.reg = reg
        self.loc = loc
        self.out = out or sys.stdout
        self._read = read

    def _ask(self, prompt: str) -> str:
        if self._read is not None:
            self.out.write(prompt)
            return self._read(prompt)
        return input(prompt)

    def select(self, six: Sequence[SampledSet], size: int, text: str) -> tuple[int, ...]:
        self.out.write(text + "\n")
        while True:
            line = self._ask(f"選出 {size} 体を番号で（先の 2 体が先発。例: 1 2 3 4）> ")
            try:
                return parse_selection(line, len(six), size)
            except ValueError as problem:
                self.out.write(f"  {problem}\n")

    def choose(self, kind: str, legal: Sequence[SideAction], text: str) -> SideAction:
        self.out.write(text + "\n")
        if len(legal) == 1:
            self.out.write(
                f"  選べるのは 1 つだけ: {legal[0].describe(self.reg, self.loc, self._targets)}\n"
            )
            return legal[0]
        remaining = list(legal)
        slots = len(legal[0].slots)
        for slot in range(slots):
            options: list[Any] = []
            for action in remaining:
                if all(action.slots[slot].to_choice() != o.to_choice() for o in options):
                    options.append(action.slots[slot])
            if len(options) == 1:
                continue
            for n, option in enumerate(options, 1):
                self.out.write(f"  {n:>2}. {option.describe(self.reg, self.loc, self._targets)}\n")
            while True:
                line = self._ask(f"{slot + 1} 体目の行動を番号で（行動の文字列・#n も可）> ").strip()
                if line.startswith("#") or not line.isdigit():
                    try:
                        return parse_choice(line.lstrip("#"), legal)
                    except ValueError as problem:
                        self.out.write(f"  {problem}\n")
                        continue
                index = int(line) - 1
                if 0 <= index < len(options):
                    picked = options[index].to_choice()
                    remaining = [a for a in remaining if a.slots[slot].to_choice() == picked]
                    break
                self.out.write(f"  1〜{len(options)} で\n")
        return remaining[0]

    #: Who each target number names, set by the game before each question.
    _targets: Any = None


# ----------------------------------------------------------------------------- the view


def _name(loc: Any, kind: str, value: str | None) -> str:  # noqa: ANN401
    if loc is None:
        return str(value)
    return getattr(loc, kind)(value)


def render_sheet(
    reg: Regulation, six: Sequence[SampledSet], loc: Any = None,  # noqa: ANN401
    *, hidden: str | None = None,
) -> str:
    """A team sheet: what M-C shows of both sides before the selection (spreads too).
    ``hidden`` (``sp`` / ``nature+sp``, `ots_belief.OTS_MODES`) shows an open sheet whose SP
    (and nature) the other side does not see as ``?``."""
    lines = []
    for n, s in enumerate(six, 1):
        moves = " / ".join(_name(loc, "move", m) for m in s.moves)
        sp = "?" if hidden else "-".join(
            str(s.sp.get(k, 0)) for k in ("hp", "atk", "def", "spa", "spd", "spe"))
        nature = "?" if hidden == "nature+sp" else _name(loc, "nature", s.nature)
        lines.append(
            f"  {n}. {_name(loc, 'species', s.species)} @ {_name(loc, 'item', s.item)}"
            f" / {_name(loc, 'ability', s.ability)} / {nature}"
            f" / SP {sp}\n       {moves}"
        )
    del reg
    return "\n".join(lines)


def _boosts(boosts: dict[str, int]) -> str:
    shown = [f"{k}{v:+d}" for k, v in boosts.items() if v]
    return f" [{' '.join(shown)}]" if shown else ""


def render_position(
    reg: Regulation,
    pos: Position,
    me: int,
    foe_seen: frozenset[str],
    loc: Any = None,  # noqa: ANN401
) -> str:
    """The board as side ``me`` sees it: its own side exactly, the other side's active
    Pokemon and the ones it has shown (`foe_seen`, identities) with HP as displayed, the
    rest of its four only as a count."""
    floor = uses_floor_display(reg)
    foe = 1 - me
    out = [f"=== ターン {pos.turn} ==="]
    field_bits = []
    if pos.field.weather:
        field_bits.append(f"天候 {pos.field.weather}")
    if pos.field.terrain:
        field_bits.append(f"フィールド {pos.field.terrain}")
    field_bits += [e.id for e in pos.field.pseudo_weather]
    if field_bits:
        out.append("  場: " + " / ".join(field_bits))

    def mon_line(mon: Any, exact: bool) -> str:  # noqa: ANN401
        name = _name(loc, "species", mon.species)
        if mon.fainted:
            return f"{name} ひんし"
        if exact:
            hp = f"HP {mon.hp}/{mon.maxhp}"
        else:
            hp = f"HP {displayed_percent(mon.hp, mon.maxhp, floor_rule=floor)}%"
        status = f" {_name(loc, 'status', mon.status)}" if mon.status else ""
        item = f" @ {_name(loc, 'item', mon.item)}" if mon.item else ""
        vol = [e.id for e in mon.volatiles]
        return f"{name} {hp}{status}{_boosts(mon.boosts)}{item}" + (
            f" ({', '.join(vol)})" if vol else ""
        )

    side = pos.sides[foe]
    conds = [e.id for e in side.side_conditions]
    out.append("相手" + (f"（{', '.join(conds)}）" if conds else "") + ":")
    for mon in side.active_pokemon():
        if mon is not None:
            out.append(f"  [場] {mon_line(mon, exact=False)}")
    hidden = 0
    for mon in side.pokemon:
        if mon.active_index is not None:
            continue
        if identity(mon) in foe_seen:
            out.append(f"  [控] {mon_line(mon, exact=False)}")
        else:
            hidden += 1
    if hidden:
        out.append(f"  [控] まだ見ていない {hidden} 体")
    side = pos.sides[me]
    conds = [e.id for e in side.side_conditions]
    out.append("自分" + (f"（{', '.join(conds)}）" if conds else "") + ":")
    for mon in side.active_pokemon():
        if mon is not None:
            moves = ", ".join(f"{_name(loc, 'move', m.id)} {m.pp}/{m.maxpp}" for m in mon.moves)
            out.append(f"  [場] {mon_line(mon, exact=True)}\n        {moves}")
    for mon in side.pokemon:
        if mon.active_index is None:
            out.append(f"  [控] {mon_line(mon, exact=True)}")
    return "\n".join(out)


def sprite_id(reg: Regulation, species: str) -> str:
    """Showdown's sprite id: the base species' id, and ``-`` and the forme's id if there is
    one (``urshifu-rapidstrike``, ``charizard-megay``)."""
    from .regulation import to_id

    found = reg.species.get(to_id(species))
    if found is None:
        return to_id(species)
    base = to_id(found.base_species)
    return f"{base}-{to_id(found.forme)}" if found.forme else base


def species_types(reg: Regulation, species: str, current: Sequence[str] = ()) -> list[str]:
    """The types as lower-case ids: ``current`` when a battle changed them, else the dex's."""
    from .regulation import to_id

    if current:
        return [to_id(t) for t in current]
    found = reg.species.get(to_id(species))
    return [to_id(t) for t in found.types] if found is not None else []


def sheet_view(
    six: Sequence[SampledSet], loc: Any = None, reg: Regulation | None = None,  # noqa: ANN401
    *, hidden: str | None = None,
) -> list[dict[str, Any]]:
    """A team sheet as plain values (what `render_sheet` prints), for a screen. ``hidden``
    (`render_sheet`'s) leaves the SP (and the nature) out: ``sp`` None, ``nature`` "?"."""
    if hidden:
        return [{**one, "sp": None, **({"nature": "?"} if hidden == "nature+sp" else {})}
                for one in sheet_view(six, loc, reg)]
    return [
        {
            "species": _name(loc, "species", s.species),
            **(
                {"id": sprite_id(reg, s.species), "types": species_types(reg, s.species)}
                if reg is not None else {}
            ),
            "item": _name(loc, "item", s.item),
            "ability": _name(loc, "ability", s.ability),
            "nature": _name(loc, "nature", s.nature),
            "sp": [int(s.sp.get(k, 0)) for k in ("hp", "atk", "def", "spa", "spd", "spe")],
            "moves": [_name(loc, "move", m) for m in s.moves],
        }
        for s in six
    ]


def _effect_name(loc: Any, effect: str) -> str:  # noqa: ANN401
    """A weather, terrain or condition by the move that makes it, where Showdown's text
    has one (its id is the move's), else its id."""
    if loc is None:
        return effect
    got = loc.move(effect)
    return got if got else effect


def board_view(
    reg: Regulation,
    pos: Position,
    viewer: int,
    foe_seen: frozenset[str],
    loc: Any = None,  # noqa: ANN401
    *,
    names: tuple[str, str] = ("側0", "側1"),
    seconds: float | None = None,
) -> dict[str, Any]:
    """`render_position` as plain values: the board as side ``viewer`` sees it -- its own
    side exactly, the other side's active Pokemon and the ones it has shown with HP as the
    game displays it, the rest only counted."""
    floor = uses_floor_display(reg)

    def mon_view(mon: Any, exact: bool) -> dict[str, Any]:  # noqa: ANN401
        view: dict[str, Any] = {
            "species": _name(loc, "species", mon.species),
            "id": sprite_id(reg, mon.species),
            "types": species_types(reg, mon.species, mon.types),
            "fainted": bool(mon.fainted),
            "percent": displayed_percent(mon.hp, mon.maxhp, floor_rule=floor),
            "status": _name(loc, "status", mon.status) if mon.status else None,
            "statusId": mon.status or None,
            "boosts": {k: v for k, v in mon.boosts.items() if v},
            "item": _name(loc, "item", mon.item) if mon.item else None,
            "volatiles": [e.id for e in mon.volatiles],
        }
        if exact:
            view["hp"] = [mon.hp, mon.maxhp]
            view["moves"] = [[_name(loc, "move", m.id), m.pp, m.maxpp] for m in mon.moves]
        return view

    sides = []
    for index in (0, 1):
        side = pos.sides[index]
        exact = index == viewer
        active = [
            None if mon is None else mon_view(mon, exact) for mon in side.active_pokemon()
        ]
        bench = []
        hidden = 0
        for mon in side.pokemon:
            if mon.active_index is not None:
                continue
            if exact or identity(mon) in foe_seen:
                bench.append(mon_view(mon, exact))
            else:
                hidden += 1
        sides.append({
            "name": names[index],
            "conditions": [_effect_name(loc, e.id) for e in side.side_conditions],
            "active": active,
            "bench": bench,
            "hidden": hidden,
        })
    field_bits = []
    if pos.field.weather:
        field_bits.append(_effect_name(loc, pos.field.weather))
    if pos.field.terrain:
        field_bits.append(_effect_name(loc, pos.field.terrain))
    field_bits += [_effect_name(loc, e.id) for e in pos.field.pseudo_weather]
    return {
        "turn": pos.turn,
        "viewer": viewer,
        "field": field_bits,
        "sides": sides,
        "ended": bool(pos.ended),
        "seconds": seconds,
    }


def turn_changes(
    reg: Regulation,
    before: Position,
    after: Position,
    viewer: int,
    loc: Any = None,  # noqa: ANN401
    *,
    names: tuple[str, str] = ("側0", "側1"),
) -> list[dict[str, Any]]:
    """What a turn did, as side ``viewer`` could see it: per Pokemon whose displayed HP,
    faint, status or place changed, the HP as displayed before and after (the other side's
    as the game shows it, a percentage), whether it fainted, a new status, and whether it
    came in. The other side's Pokemon it has not seen stay out unless they came in."""
    floor = uses_floor_display(reg)
    out = []
    for side in (0, 1):
        old = {identity(m): m for m in before.sides[side].pokemon}
        for mon in after.sides[side].pokemon:
            prev = old.get(identity(mon))
            if prev is None:
                continue
            came = mon.active_index is not None and prev.active_index is None
            if side != viewer and prev.active_index is None and not came:
                continue
            was = displayed_percent(prev.hp, prev.maxhp, floor_rule=floor)
            now = displayed_percent(mon.hp, mon.maxhp, floor_rule=floor)
            fainted = mon.fainted and not prev.fainted
            status = (
                mon.status
                if mon.status and mon.status != prev.status and not mon.fainted
                and mon.status != "fnt"
                else None
            )
            if was == now and not fainted and not status and not came:
                continue
            out.append({
                "side": side,
                "name": names[side],
                "species": _name(loc, "species", mon.species),
                "id": sprite_id(reg, mon.species),
                "from": was,
                "to": now,
                **({"hp": [prev.hp, mon.hp, mon.maxhp]} if side == viewer else {}),
                "fainted": fainted,
                "status": _name(loc, "status", status) if status else None,
                "statusId": status,
                "entered": came,
            })
    return out


# ----------------------------------------------------------------------------- the agent


@dataclass
class Agent:
    """The side the program plays: leaf, menus, belief and clock."""

    reg: Regulation
    evaluate: LeafEvaluator | None
    name: str
    seconds: float
    cores: int = 1
    clock: str = "wall"
    form: str = "local"
    rank_fill: str = "q-nocover"
    rank_by_leaf: bool = True
    bench_drop: str = DEFAULT_BENCH_DROP
    objective: Objective = HP_SHARE
    #: No deepening: the width rule alone (a baseline, and how `NODE_TIME` is measured).
    width_only: bool = False
    #: A fixed menu width in place of the width rule (a board's ``d1@W``, IKA-333), or
    #: None: the rule. The budget left after the predicted node still deepens.
    width: int | None = None
    #: The deepening's depth guard (IKA-307, a label's ``g<L>``), or None: `MAX_LEVELS`.
    #: Given, each move's record says why the deepening and its lines stopped.
    max_levels: int | None = None
    #: The root's swap oracle while deepening (a label's ``s<W>`` / ``sall``, IKA-293/310;
    #: IKA-307's allocation "width first, the rest to deepening with the swap oracle"):
    #: the width of the menu whose rest it asks (`deepen.ALL_ACTIONS`: every legal
    #: action), or None: no oracle.
    oracle: int | None = None
    #: A `threading.Event` the memory watch sets near a limit (IKA-343): while it is set, a
    #: move stops deepening at its next step (`Halt`) and plays the answer it has.
    #: None: no brake. Unset, it changes no move. A `MemoryBrake` also hears each move's
    #: start of deepening, so the watch measures that move's growth (IKA-355).
    halt: Any = None  # noqa: ANN401
    #: The selection read deeper than the value function's one estimate of each cell
    #: (`selection_deep`, IKA-392): a reading spec (``default``, or ``rects=8-16,..``)
    #: for the solve `play` makes when it is not handed one, over ``selection_seconds`` of wall
    #: time when that is given (else the stages the spec names). None: the leaf's solve, as
    #: every game has played.
    selection_reading: str | None = None
    selection_seconds: float | None = None
    #: Read on while the person chooses (IKA-344, `PonderGate`): the person is asked when
    #: the move starts, and the move deepens until they have chosen -- its budget first,
    #: `ponder_seconds` at most. False: the agent chooses first, then the person is asked.
    ponder: bool = False
    ponder_seconds: float = PLAY_PONDER_SECONDS
    #: The cells a step of the deepening refines (IKA-467), or None: `engine_deepen.BATCH`.
    batch: int | None = None
    #: The deepening's depth discount, a factor a ply (IKA-342's ``d<P>``), or None: none.
    discount: float | None = PLAY_DISCOUNT
    #: IKA-476: read a child that owes a replacement after it (None: `engine_deepen.REPLACE`).
    replace: bool | None = None
    #: IKA-477: split knock-outs in the deepening's refined turns (None: the node's budget).
    knockouts: bool | None = None
    #: IKA-477: the deepening's iterative reading (a level's share; None: off).
    iterative: float | None = None
    #: The deepening's decided-root threshold (None: `engine_deepen.DECIDED`; 0: off).
    decided: float | None = None
    #: H2: the deepening's eager child oracle (`engine_deepen.ChildOracle`; False: off; None:
    #: `engine_deepen.CHILD_ORACLE`, off).
    child_oracle: Any = None
    #: H5: the deepening's child cache (None: `engine_deepen.CHILD_CACHE`, off).
    child_cache: bool | None = None
    #: The search below the root (``deepen`` or ``sm``; None: `engine_deepen.SEARCH`, ``sm``).
    #: The tools name it (`agent_config.resolve_search`).
    search: str | None = None
    #: M-SM's descents per batch and first width (None: `engine_deepen.SM_BATCH`, `SM_K0`).
    sm_batch: int | None = None
    sm_k0: int | None = None
    #: M-SM's anchoring of the Q's first-play values to the leaf (None: `engine_deepen.SM_ANCHOR`).
    sm_anchor: bool | None = None
    #: M-SM's expansion prior, ``q`` or ``vp`` (None: `engine_deepen.SM_PRIOR`, ``q``; Milestone
    #: 2A-1). ``vp`` needs a served VPQ arm installed (`served_leaf`'s ``vpq_path``). The tools
    #: name ``vp`` where the regulation ships a VPQ (`agent_config.resolve_search`).
    sm_prior: str | None = None
    #: The vp prior's softmax temperature over the policy logits (None: the port's 1; Milestone
    #: 2A-2). Read only with ``sm_prior="vp"``.
    sm_vp_temp: float | None = None
    #: M-SM's information sets below a hidden root (None: `engine_deepen.SM_INFO_SET`, off;
    #: Milestone 3-A).
    sm_info_set: bool | None = None
    #: M-SM's batches overlapped, 1 or 2 (None: the port's 1, one batch at a time;
    #: `engine_deepen.SM_PIPES`).
    sm_pipe: int | None = None
    #: M-SM's swap-oracle clock in ms: on the batch schedule for the first ``sm_oracle_free_ms``,
    #: then at most once each ``sm_oracle_ms`` (None: `engine_deepen.SM_ORACLE_FREE_MS`,
    #: `SM_ORACLE_MS`, off). Wall-clock reads only.
    sm_oracle_free_ms: float | None = None
    sm_oracle_ms: float | None = None
    #: M-SM's endgame skip (None: `engine_deepen.SM_SKIP_DONE`, off).
    sm_skip_done: bool | None = None
    #: Root-parallel M-SM's trees (None: `engine_deepen.SM_TREES`, 1).
    sm_trees: int | None = None
    #: M-SM's async oracle (None: `engine_deepen.SM_ASYNC_ORACLE`, off). Wall-clock reads only.
    sm_async_oracle: bool | None = None
    #: M-SM's lanes, in-flight damping and the adaptive skip's floors (None:
    #: `engine_deepen.SM_LANES`, `SM_VLOSS`, `SM_SKIP_MIN_LIVE`, `SM_SKIP_MIN_STILL`: off).
    sm_lanes: int | None = None
    sm_vloss: float | None = None
    sm_skip_live: float | None = None
    sm_skip_still: float | None = None
    #: How the root menus are ranked (None: `engine_deepen.sm_root`'s default, ``vp`` on M-SM's
    #: vp prior, else ``q``): ``vp`` ranks them by the vp prior's VPQ arm (`rootmenus.vp_menus`),
    #: so the move asks no Q. Only with ``search="sm"`` and ``sm_prior="vp"``.
    sm_root: str | None = None

    def __post_init__(self) -> None:
        if self.clock not in CLOCKS:
            raise ValueError(f"clock is one of {CLOCKS}, not {self.clock!r}")
        from . import engine_deepen

        engine_deepen.sm_root(self.search, self.sm_prior, self.sm_root)
        if self.clock == "count" and not self.width_only and (self.form, self.cores) not in COSTS:
            raise ValueError(
                f"the count clock spends the budget at measured prices, and there are none "
                f"for {self.form!r} on {self.cores} core(s) (deepen.COSTS: {sorted(COSTS)}); "
                "use the wall clock there"
            )

    @property
    def leaf(self) -> LeafEvaluator:
        return self.evaluate if self.evaluate is not None else self.objective.batch


def vp_root_menus(
    reg: Regulation,
    pos: Position,
    spreads: dict[int, list] | None,
    limits: tuple[int, int],
    oracle: int | None,
) -> tuple[list[SideAction], list[SideAction], tuple[list[SideAction], list[SideAction]] | None]:
    """A move's menus by the installed VPQ arm (`rootmenus.vp_menus`, ``sm_root="vp"``), each
    side ranking from the view `_menus` ranks from (the heaviest completion of the other side's
    bench), and the swap oracle's candidates at width ``oracle`` (None: none) from the same one
    request: a vp menu of a width is the first actions of a wider one."""
    from . import rootmenus
    from .selfplay import ranking_view

    views = (ranking_view(pos, spreads, 0, "heaviest", None),
             ranking_view(pos, spreads, 1, "heaviest", None))
    wide = 0 if oracle is None else int(oracle)
    first, second = rootmenus.vp_menus(reg, pos, views, (max(limits[0], wide), max(limits[1], wide)))
    outside = None if oracle is None else (first[:wide], second[:wide])
    return first[:limits[0]], second[:limits[1]], outside


def legal_count(reg: Regulation, pos: Position, side: int) -> int:
    """The actions `narrow` ranks for that side: every legal one less the dead ones (the
    same list as `qhead.legal_pool`)."""
    return len(drop_dead_actions(reg, pos, side, side_actions(reg, pos, side)))


def _not_asked(positions: list[Position]) -> np.ndarray:  # pragma: no cover - never called
    raise AssertionError("the person's side is never solved")


#: M-SM's counts a move's clock row carries (`sm_counts`): the port's ``sm`` keys.
SM_COUNT_KEYS = ("sims", "batches", "leafEvals", "expansions", "leafRequests", "expandRequests",
                 "turns", "nodes", "overlapped", "vpLeafChecked", "vpLeafMaxDiff")
#: The read's own counts (the deepening's snapshot keys) a move's clock row carries beside them.
SM_READ_KEYS = ("elapsedMs", "cells", "fills", "refines", "probed", "steps")


def sm_counts(solved: Any) -> dict[str, Any] | None:  # noqa: ANN401
    """An M-SM read's counts for the move's clock row (None: the move was not read by M-SM)."""
    source = getattr(solved, "q_source", None)
    if not source or source[0] != "deepened":
        return None
    snap = source[1]
    sm = snap.get("sm") if isinstance(snap, dict) else None
    if not sm:
        return None
    out: dict[str, Any] = {k: sm[k] for k in SM_COUNT_KEYS if k in sm}
    out.update({k: snap[k] for k in SM_READ_KEYS if k in snap})
    phases = snap.get("phaseUs") or {}
    # Every phase of the port's read (`smmcts.rs` ``phaseUs``), in milliseconds.
    out["ms"] = {k: round(float(v) / 1000.0, 2) for k, v in phases.items()}
    return out


def open_spreads(pos: Position) -> dict[int, list[Determinization]]:
    """The open node as a belief node: each side's bench one exact completion of weight 1,
    the position itself (`hidden.completions` when every slot is seen)."""
    return {side: [Determinization(position=pos, species=(), slots=(), weight=1.0, exact=True)]
            for side in (0, 1)}


@dataclass
class SolvedMove:
    """One side's answer at a move decision (`solve_move`)."""

    #: That side's mixture over its menu (``ours`` when it is side 0, ``theirs`` when 1).
    strategy: np.ndarray
    #: The other side's mixture as this side models it (averaged over completions).
    model: list[float]
    ours: list[SideAction]
    theirs: list[SideAction]
    #: In side 0's units, as the record's ``searchValue``.
    value: float
    deepened: Any  # deepen.Deepened or None
    unmodelled: set[str]
    #: Per-action EV loss (equilibrium value minus action EV, >= 0) for this side's menu.
    ev_loss: list[float] | None = None
    #: Per-action EV loss for the opponent's menu (when available).
    foe_ev_loss: list[float] | None = None
    #: Expected win-rate payoff matrix (len(mine), len(other)) in `me`'s units [0, 1].
    payoff: np.ndarray | None = None
    #: The root matrix in side 0's units over (``ours`` x ``theirs``), weighted over the
    #: completions: filled by `fill_root_q` only (the AIVAT action term, `luck`), after the
    #: move's clock has stopped. None until then.
    root_q: np.ndarray | None = None
    #: What `fill_root_q` decodes: references to what the read already built (the deepened
    #: snapshot, or the depth-1 node's matrices), held at no cost. Not part of the answer.
    q_source: tuple[Any, ...] | None = None

    def fill_root_q(self) -> np.ndarray | None:
        """`root_q` from `q_source` (computed once), or None when there is none or its
        shape is not the answer's menus."""
        if self.root_q is not None or self.q_source is None:
            return self.root_q
        self.root_q = root_q_of(self.q_source, len(self.ours), len(self.theirs))
        return self.root_q


def root_q_of(source: tuple[Any, ...], rows: int, cols: int) -> np.ndarray | None:
    """Side 0's root matrix (``rows`` x ``cols``: side 0's menu by side 1's) from a read's
    `SolvedMove.q_source`.

    ``("node", built, weights)``: the depth-1 node's matrices, one a completion, already in
    side 0's units (`belief_solve`'s ``node_payoff``). ``("deepened", snapshot, weights,
    me)``: the deepened root's prices (`engine_deepen._equilibrium`), in the reading side's
    own orientation: side 0 reads them as they are; side 1's are the negated transpose of
    side 0's (its win probability is ``1 + p``), so side 0's matrix is ``-p.T``.
    Weighted by the completions' weights over their total."""
    kind = source[0]
    if kind == "node":
        _kind, built, weights = source
        mats = [np.asarray(m, dtype=np.float64) for m in built]
    elif kind == "deepened":
        from . import engine_deepen

        _kind, snapshot, weights, me = source
        if not snapshot or "prices" not in snapshot:
            return None
        m, n = (rows, cols) if me == 0 else (cols, rows)
        w0 = np.asarray(weights, dtype=np.float64)
        try:
            _eq, prices = engine_deepen._equilibrium(snapshot, w0, m, n)  # noqa: SLF001
        except ValueError:
            return None
        mats = [np.asarray(p, dtype=np.float64) if me == 0 else -np.asarray(p, dtype=np.float64).T
                for p in prices]
    else:
        raise ValueError(f"unknown root-matrix source {kind!r}")
    w = np.asarray(weights, dtype=np.float64)
    if not mats or len(mats) != len(w) or float(w.sum()) <= 0:
        return None
    if any(mat.shape != (rows, cols) for mat in mats):
        return None
    w = w / w.sum()
    out = np.zeros((rows, cols), dtype=np.float64)
    for wk, mat in zip(w, mats, strict=True):
        out += wk * mat
    return out


def solve_move(
    reg: Regulation,
    pos: Position,
    me: int,
    ours: list[SideAction],
    theirs: list[SideAction],
    spreads: dict[int, list] | None,
    leaf: LeafEvaluator,
    *,
    budget: ChanceConfig,
    exact: bool,
    cells: int = 0,
    cost: Any = None,  # noqa: ANN401 - legacy: a deepen.Cost read with ``cells``
    search_budget: SearchBudget | None = None,
    levels: int | None = None,
    outside: tuple[list[SideAction], list[SideAction]] | None = None,
    progress: Callable[[Any], None] | None = None,
    discount: float | None = None,
    grow: Any = None,  # noqa: ANN401 - deepen.Grow
    batch: int | None = None,
    replace: bool | None = None,
    knockouts: bool | None = None,
    iterative: float | None = None,
    include_payoff: bool = False,
    decided: float | None = None,
    child_oracle: Any = None,  # noqa: ANN401 - engine_deepen.ChildOracleSetting
    child_cache: bool | None = None,
    search: str | None = None,
    sm: dict[str, Any] | None = None,
    other_by_world: list[list[SideAction]] | None = None,
) -> SolvedMove:
    """Side ``me``'s answer on the menus ``ours`` (side 0's) x ``theirs`` (side 1's): the
    open game when ``exact`` (one exact completion a side, `open_spreads`), else the
    Bayesian game over the other side's completions in ``spreads``. At depth 1 the port's
    `beliefNode` (`belief_solve`, only ``me`` solved). ``search_budget`` (`deepen.SearchBudget`;
    legacy: ``cells`` > 0 read by ``cost``, `deepen.from_legacy`) deepens best first in the
    port (`engine_deepen`, IKA-464); ``outside`` adds the
    root's swap oracle; ``levels`` and ``discount`` are the depth guard and the depth
    discount (IKA-342); ``grow`` widens the root mid-read (`deepen.Grow`, IKA-354);
    ``batch`` is the cells a step refines (None: `engine_deepen.BATCH`, IKA-467);
    ``include_payoff`` computes per-action ``ev_loss`` / ``foe_ev_loss`` and the weighted
    ``payoff`` matrix in ``me``'s [0, 1] units (used by analysis mode; skipped by default
    so live play and timed matches pay no extra work). What `HumanGame` asks at each move,
    and what the analysis mode asks with no budget (IKA-337). Raises `EquilibriumError` as
    the solves do. ``other_by_world`` (Phase C-1, with ``search="sm"`` and ``cells`` > 0) is
    the other side's own menu in each completion of ``spreads`` (CTS worlds,
    `cts_belief.solve_cts_move`): the root's type k plays only its own menu."""
    you = 1 - me
    if exact:
        # IKA-463: the open node is the port's `beliefNode` on one exact completion a side
        # (fills, leaf and LP in one request), as the hidden one.
        spreads = open_spreads(pos)
    assert spreads is not None
    if search_budget is None and cells:
        from .deepen import from_legacy

        search_budget = from_legacy(cost, cells)
    elif search_budget is not None and (cells or cost is not None):
        raise ValueError("give search_budget or the legacy cells/cost, not both")
    if other_by_world is not None and search_budget is None:
        raise ValueError(
            "per-world menus (a CTS root) are read by M-SM: give search_budget (or legacy cells)"
        )
    if search_budget is not None:
        from . import engine_deepen

        items = list(spreads[you])
        got = engine_deepen.deepen_move(
            reg, pos, me, list(ours), list(theirs), items, leaf, budget=budget,
            search_budget=search_budget, levels=levels, discount=discount, outside=outside, progress=progress,
            hidden=not exact, grow=grow, batch=batch, replace=replace, knockouts=knockouts,
            iterative=iterative, decided=decided, child_oracle=child_oracle,
            child_cache=child_cache, search=search, sm=sm, other_by_world=other_by_world,
        )
        ev_loss: list[float] | None = None
        foe_ev_loss: list[float] | None = None
        payoff_me: np.ndarray | None = None
        if include_payoff:
            # The port's snapshot always carries the root's prices (`deepen.rs` `snapshot`).
            mine_now = got.ours if me == 0 else got.theirs
            other_now = got.theirs if me == 0 else got.ours
            w_arr = np.asarray([float(it.weight) for it in items], dtype=np.float64)
            if w_arr.sum() > 0:
                w_arr = w_arr / w_arr.sum()
            eq, prices = engine_deepen._equilibrium(  # noqa: SLF001
                got.snapshot, w_arr, len(mine_now), len(other_now),
            )
            ev_loss = [float(x) for x in eq.row_ev_loss]
            if eq.col_ev_loss:
                col_acc = np.zeros(len(other_now), dtype=np.float64)
                for k, arr in enumerate(eq.col_ev_loss):
                    col_acc += w_arr[k] * np.asarray(arr, dtype=np.float64)
                foe_ev_loss = [float(x) for x in col_acc]
            if prices:
                p_acc = np.zeros((len(mine_now), len(other_now)), dtype=np.float64)
                # A CTS root's column is the mixture of the worlds that play it (``avail``).
                avail = got.snapshot.get("avail")
                held = np.zeros(len(other_now), dtype=np.float64)
                for k, p_mat in enumerate(prices):
                    on = (np.asarray(avail[k], dtype=np.float64) if avail is not None
                          else np.ones(len(other_now), dtype=np.float64))
                    p_acc += w_arr[k] * on * np.asarray(p_mat, dtype=np.float64)
                    held += w_arr[k] * on
                if avail is not None:
                    p_acc = p_acc / np.maximum(held, 1e-12)
                payoff_me = p_acc if me == 0 else (1.0 + p_acc)
        return SolvedMove(
            strategy=got.strategy, model=_averaged(got.replies, [item.weight for item in items]),
            ours=got.ours, theirs=got.theirs,
            value=float(got.value) if me == 0 else -float(got.value),
            deepened=got.deepened, unmodelled=got.unmodelled,
            ev_loss=ev_loss, foe_ev_loss=foe_ev_loss, payoff=payoff_me,
            q_source=("deepened", got.snapshot, [float(it.weight) for it in items], me),
        )
    answers = belief_solve(
        reg, pos, ours, theirs, spreads,
        {me: leaf, you: _not_asked}, budget=budget, sides=(me,), progress=progress,
        want_payoff=include_payoff,
    )
    got = answers[me]
    p_mat = got.payoff
    return SolvedMove(
        strategy=np.asarray(got.strategy, dtype=np.float64),
        model=_averaged(got.replies, [item.weight for item in spreads[you]]),
        ours=got.ours, theirs=got.theirs,
        # Side 1 solved the negated transpose: its value back in side 0's units.
        value=float(got.value) if me == 0 else -float(got.value),
        deepened=None, unmodelled=set(got.unmodelled),
        ev_loss=[float(x) for x in got.ev_loss] if got.ev_loss is not None else None,
        foe_ev_loss=[float(x) for x in got.col_ev_loss] if got.col_ev_loss is not None else None,
        payoff=(p_mat if me == 0 else (1.0 - p_mat.T)) if p_mat is not None else None,
        # `node_payoff` is (rows, cols, side 0's matrices, weights), set on every answer.
        q_source=("node", got.node_payoff[2], got.node_payoff[3])
        if getattr(got, "node_payoff", None) is not None else None,
    )


_HEADINGS = {
    "move": "行動を選ぶ",
    "replacement": "交代先を選ぶ",
    "selfswitch": "交代先を選ぶ（技の効果）",
}


def replacement_options(
    reg: Regulation, pos: Position, owed: tuple[tuple[bool, ...], ...]
) -> list[list[SideAction]]:
    """Each side's options at a replacement phase: its replacements where it owes one,
    else its single pass."""
    options: list[list[SideAction]] = []
    for side_index in range(2):
        must = list(owed[side_index])
        found = switch_actions_after_faint(reg, pos, side_index, must) if any(must) else []
        if not found:
            found = [
                SideAction(
                    slots=tuple(
                        PassAction(slot=s) for s in range(len(pos.sides[side_index].active))
                    )
                )
            ]
        options.append(found)
    return options


def _averaged(replies: Sequence[np.ndarray], weights: Sequence[float]) -> list[float]:
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
    return [float(x) for x in sum(wk * np.asarray(r) for wk, r in zip(w, replies, strict=True))]


class _Asker:
    """The person's question asked on a thread of its own while the agent reads (ponder).
    `done` is set once they have answered; `result` waits for it and hands the answer --
    to be read only after the agent has drawn its own action."""

    def __init__(
        self, game: HumanGame, kind: str, legal: Sequence[SideAction], pos: Position,
        seen: Any,  # noqa: ANN401
    ) -> None:
        import threading

        self.game, self.kind, self.legal, self.pos, self.seen = game, kind, legal, pos, seen
        self.done = threading.Event()
        self.thread: Any = None
        self.action: SideAction | None = None
        self.error: BaseException | None = None
        self.took = 0.0

    def start(self) -> None:
        import threading

        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name="ponder-ask", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        started = time.perf_counter()
        try:
            self.action = self.game._ask(self.kind, self.legal, self.pos, self.seen)
        except BaseException as problem:  # noqa: BLE001 - handed to the game's thread
            self.error = problem
        finally:
            self.took = time.perf_counter() - started
            self.done.set()

    def result(self) -> SideAction:
        self.start()
        while not self.done.wait(0.25):
            pass
        self.thread.join()
        if self.error is not None:
            raise self.error
        assert self.action is not None
        return self.action


@dataclass(frozen=True)
class GameStart:
    """IKA-423: where a game begins when it does not begin at the selection.

    A recorded position (`position`), the identities each side has shown by then (`seen`,
    `hidden.identity`: carried across turns as the game carries them), and the sides' ordered
    four as indices into their six (`picks`; the order of the position's party slots, since
    the opening order is gone once a switch has renumbered them). The selection is not played
    or solved: both seats begin from this position, with the belief about the benches the
    game's own rule gives (`bench_prior` None: uniform). `tools/targeted_positions.py` builds
    only starts where each side has shown all four, so no belief is drawn at all.
    """

    name: str
    teams: tuple[str, str]
    position: Position
    seen: tuple[frozenset[str], frozenset[str]]
    picks: tuple[tuple[int, ...], tuple[int, ...]]

    @staticmethod
    def from_json(line: dict[str, Any]) -> GameStart:
        return GameStart(
            name=str(line["id"]),
            teams=(line["teams"][0], line["teams"][1]),
            position=Position.from_json(line["position"]),
            seen=(frozenset(line["seenIds"][0]), frozenset(line["seenIds"][1])),
            picks=(tuple(line["picks"][0]), tuple(line["picks"][1])),
        )


class HumanGame:
    """One game: the agent at side ``agent_side``, the person at the other."""

    def __init__(
        self,
        agent: Agent,
        person: Person,
        *,
        agent_side: int,
        sheets: tuple[Sequence[SampledSet], Sequence[SampledSet]],
        picks: tuple[tuple[int, ...], tuple[int, ...]],
        bench_prior: tuple[BenchPrior | None, BenchPrior | None] | None,
        rng: np.random.Generator,
        max_turns: int = MAX_TURNS,
        loc: Any = None,  # noqa: ANN401
        out: TextIO | None = None,
        listener: Callable[[str, Any], None] | None = None,
        interval_ms: float = 100.0,
        on_move: Callable[[Position, list[frozenset[str]], list[list[str]]], None] | None = None,
        start: GameStart | None = None,
        probe: bool = False,
    ) -> None:
        self.agent = agent
        #: IKA-423: begin at this position instead of the selection's (`GameStart`).
        self.start = start
        #: IKA-423: stop after the first move decision has been read and written (nobody
        #: plays it): a start's reads under a condition, for `tools/targeted_positions.py`.
        self.probe = probe
        self.reg = agent.reg
        self.person = person
        self.me = agent_side
        self.you = 1 - agent_side
        self.sheets = sheets
        self.picks = picks
        self.bench_prior = bench_prior
        self.rng = rng
        self.max_turns = max_turns
        self.loc = loc
        self.out = out
        self.inputs: list[str] = []
        self.clock: list[dict[str, Any]] = []
        self.extras: dict[int, dict[str, Any]] = {}
        self.drawn: tuple[int, bool] | None = None
        #: The weights the last turn was drawn from (branches, then pauses): read by the
        #: AIVAT ledger (`luck.saw_turn`); nothing in the game reads it.
        self.drawn_weights: np.ndarray | None = None
        self.last_read: tuple[Any, ...] | None = None
        #: The last read's `SolvedMove` (its root matrix for `luck`); nothing here reads it.
        self.last_solved: SolvedMove | None = None
        self.leaves = (agent.evaluate, agent.evaluate)
        self.listener = listener
        self.interval_ms = interval_ms
        #: Called with the position, the identities each side has shown and the leads
        #: before every move decision of the agent (``tools/play_human.py --current-out``
        #: writes it for the analysis mode, IKA-337). Reads only.
        self.on_move = on_move
        #: How the two sides are named on the screen, by side index.
        self.side_names = tuple("AI" if s == agent_side else "あなた" for s in (0, 1))
        #: A pondering agent's recorded stop points, one per move decision, to replay a
        #: game (`PonderGate`'s ``stop_at``; the person's `ponder` when read from a
        #: record), or None: a live game, stopped when the person chooses.
        stops = getattr(person, "ponder", None) if agent.ponder else None
        self.ponder_stops: list[int | None] | None = None if stops is None else list(stops)

    # -- whose leaf
    def _leaf_agent(self, side: int) -> Agent:  # noqa: ARG002
        """The agent whose leaf decides side ``side``'s replacement or mid-turn switch. A
        person's game has one (`timematch.TimedGame` has one a seat)."""
        return self.agent

    # -- output
    def say(self, text: str) -> None:
        if self.out is not None:
            self.out.write(text + "\n")
            self.out.flush()

    def emit(self, kind: str, payload: Any) -> None:  # noqa: ANN401
        if self.listener is not None:
            self.listener(kind, payload)

    def _ask(self, kind: str, legal: Sequence[SideAction], pos: Position, seen: Any) -> SideAction:  # noqa: ANN401
        text = render_position(self.reg, pos, self.you, seen[self.me], self.loc)
        if isinstance(self.person, TerminalPerson):
            self.person._targets = target_names(pos, self.you)
        if self.listener is not None:
            targets = target_names(pos, self.you)
            self.emit("prompt", {
                "kind": kind,
                "heading": _HEADINGS.get(kind, kind),
                "turn": pos.turn,
                "choices": [a.to_choice() for a in legal],
                # Slot k of every action is the person's k-th active Pokemon (None: empty).
                "actives": [
                    None if mon is None else {
                        "species": _name(self.loc, "species", mon.species),
                        "id": sprite_id(self.reg, mon.species),
                    }
                    for mon in pos.sides[self.you].active_pokemon()
                ],
                "slots": [
                    [
                        # [choice, words, the part drawn with icons (IKA-345)]
                        (s.to_choice(), s.describe(self.reg, self.loc, targets),
                         part_json(slot_part(self.reg, s, pos, self.you, self.loc)))
                        for s in a.slots
                    ]
                    for a in legal
                ],
            })
        got = self.person.choose(kind, legal, f"{text}\n-- {_HEADINGS.get(kind, kind)}")
        self.inputs.append(got.to_choice())
        return got

    # -- the game
    def adjudicate(self, pos: Position) -> float | None:  # noqa: ARG002
        """Side 0's result if the game is to stop at ``pos`` (None: play on; always None
        here -- a person's game is played out)."""
        return None

    def play(self) -> GameRecord:
        reg = self.reg
        four = [
            [self.sheets[side][i] for i in self.picks[side]] for side in (0, 1)
        ]
        record = GameRecord(
            own_team=[_set_json(reg, s) for s in four[0]],
            foe_team=[_set_json(reg, s) for s in four[1]],
            foe_archetype="human",
        )
        record.own_six = [s.species for s in self.sheets[0]]
        record.foe_six = [s.species for s in self.sheets[1]]
        record.own_pick = list(self.picks[0])
        record.foe_pick = list(self.picks[1])
        record.information = "hidden-bench"
        record.ranking = "leaf" if self.agent.rank_by_leaf else "damage"
        record.rank_fill = [self.agent.rank_fill, self.agent.rank_fill]
        record.bench_drop = [self.agent.bench_drop, self.agent.bench_drop]
        self.record = record
        if self.start is not None:
            # IKA-423: no opening, no lead draw: the recorded position as it is, and what
            # each side had shown by then. The leads' pair is the position's actives.
            pos = self.start.position
            seen = [frozenset(self.start.seen[0]), frozenset(self.start.seen[1])]
        else:
            pos = position_from_sets(reg, four[0], four[1], rng=self.rng)
            seen = [frozenset(), frozenset()]
        leads: list[frozenset[str] | None] = [
            frozenset(
                shown_species(
                    pos, i,
                    frozenset(m.slot for m in pos.sides[i].pokemon if m.active_index is not None),
                )
            )
            for i in (0, 1)
        ]
        record.leads = [
            [
                identity(m)
                for m in sorted(
                    (m for m in pos.sides[i].pokemon if m.active_index is not None),
                    key=lambda m: m.active_index,
                )
            ]
            for i in (0, 1)
        ]
        for _step in range(self.max_turns * 2):
            if pos.ended:
                break
            seen = [seen_identities(pos, i, seen[i]) for i in (0, 1)]
            shown = [seen_slots(pos, i, seen[i]) for i in (0, 1)]
            recorded_shown = _shown_record(pos, seen)
            if self.listener is not None:
                self.emit("board", board_view(
                    reg, pos, self.you, seen[self.me], self.loc, names=self.side_names,
                    seconds=self.agent.seconds,
                ))
            owed = engine.replacements_needed(reg, pos)
            if any(owed[0]) or any(owed[1]):
                pos = self._replacement(pos, owed, seen, shown, leads, recorded_shown)
                continue
            try:
                spreads = {
                    side: completions(
                        reg, pos, side, self.sheets[side], seen=shown[side],
                        weights=_bench_weights(
                            self.bench_prior, side, pos, shown[side], record, leads[side]
                        ),
                    )
                    for side in (0, 1)
                }
            except ValueError as problem:
                record.unmodelled.append(f"hidden bench: {problem}")
                break
            spreads = _believed(spreads, (self.agent.bench_drop, self.agent.bench_drop))
            if self.on_move is not None:
                self.on_move(pos, list(seen), record.leads)
            legal = side_actions(reg, pos, self.you)
            if self.agent.ponder:
                # Both choose at the same time: the person is asked as the move starts and
                # the agent reads on until they have chosen (`PonderGate`).
                asker = _Asker(self, "move", legal, pos, seen)
                replay = self.ponder_stops is not None
                stop_at = self.ponder_stops.pop(0) if replay and self.ponder_stops else None
                moved = self._agent_move(
                    pos, spreads, recorded_shown, asker=asker,
                    ready=lambda _units, _work, asker=asker: asker.done.is_set(),
                    replay=replay, stop_at=stop_at,
                )
                human_action = asker.result()
                if moved is None:
                    break
                agent_action, decision, extra = moved
                # Seconds go to the clock file only: the game file replays byte for byte.
                self.clock[-1]["personSeconds"] = round(asker.took, 4)
            else:
                moved = self._agent_move(pos, spreads, recorded_shown)
                if moved is None:
                    break
                agent_action, decision, extra = moved
                human_action = self._ask("move", legal, pos, seen)
            chosen = [agent_action, human_action] if self.me == 0 else [human_action, agent_action]
            human_menu = decision.foe_actions if self.you == 1 else decision.own_actions
            extra["humanOffMenu"] = human_action.to_choice() not in human_menu
            if self.you == 0:
                decision.own_chosen = human_action.to_choice()
            else:
                decision.foe_chosen = human_action.to_choice()
            record.decisions.append(decision)
            self.extras[len(record.decisions) - 1] = extra
            if self.probe:
                break
            self.say(
                "-- 相手の行動: "
                + agent_action.describe(reg, self.loc, target_names(pos, self.me))
            )
            advanced = self._advance_turn(
                pos, chosen, _HiddenBench(self.sheets, list(seen), self.bench_prior, list(leads))
            )
            if self.listener is not None:
                agent_label = action_label(reg, agent_action, pos, self.me, self.loc)
                person_label = action_label(reg, human_action, pos, self.you, self.loc)
                self.emit("turn", {
                    "turn": pos.turn,
                    "decision": len(record.decisions) - 1,
                    "agent": agent_label,
                    "person": person_label,
                    "agentSlots": [text for _slot, text in agent_label.parts],
                    "personSlots": [text for _slot, text in person_label.parts],
                    # Each part with the active slot it is for (IKA-345).
                    "agentParts": [part_json(part) for part in agent_label.rich],
                    "personParts": [part_json(part) for part in person_label.rich],
                    "offMenu": extra["humanOffMenu"],
                    "changes": [] if advanced is None else turn_changes(
                        reg, pos, advanced, self.you, self.loc, names=self.side_names
                    ),
                })
            if advanced is None:
                record.end_reason = "unresolved"
                break
            pos = advanced
            record.turns = pos.turn
            verdict = None if pos.ended else self.adjudicate(pos)
            if verdict is not None:
                # IKA-384: a match that stops a decided game early (`TimedGame.adjudicate`).
                record.end_reason = "adjudicated"
                record.outcome = verdict
                break
        if pos.ended and pos.winner is not None:
            record.outcome = 1.0 if pos.winner == pos.sides[0].id else 0.0
        _close_record(record, pos)
        self.final = pos
        if self.listener is not None:
            self.emit("board", board_view(
                reg, pos, self.you, seen[self.me], self.loc, names=self.side_names,
                seconds=self.agent.seconds,
            ))
            self.emit("end", {
                "outcome": record.outcome,
                "reason": record.end_reason,
                "turns": record.turns,
                "personSide": self.you,
            })
        return record

    def _agent_move(
        self,
        pos: Position,
        spreads: dict[int, list],
        recorded_shown: list[list[str]],
        *,
        asker: _Asker | None = None,
        ready: Callable[[float, int], bool] | None = None,
        replay: bool = False,
        stop_at: int | None = None,
    ) -> tuple[SideAction, Decision, dict[str, Any]] | None:
        """The agent's move. With ``agent.ponder``, ``ready`` (or ``replay`` and ``stop_at``)
        is `PonderGate`'s: the move deepens past its budget until it says the other side
        has chosen; ``asker`` is started once the move has its menus (the person is asked
        while it reads). A board passes ``ready`` without an asker (IKA-333)."""
        reg, agent, me, you = self.reg, self.agent, self.me, self.you
        started = time.perf_counter()
        exact = all(len(items) == 1 and items[0].exact for items in spreads.values())
        classes = len(spreads[you])
        counts = (legal_count(reg, pos, me), legal_count(reg, pos, you), classes)
        plan = plan_move(
            agent.seconds, agent.cores, *counts, form=agent.form, width_only=agent.width_only,
            width=agent.width,
        )
        budget = ChanceConfig.matrix()
        limits = (plan.width, plan.width)
        wider: dict[int, tuple[list[SideAction], list[SideAction]]] = {}
        wide = [agent.oracle] if agent.oracle is not None and plan.deepen_ms > 0 else []
        from . import engine_deepen

        if engine_deepen.sm_root(agent.search, agent.sm_prior, agent.sm_root) == "vp":
            ours, theirs, outside = vp_root_menus(reg, pos, spreads, limits, wide[0] if wide else None)
        else:
            ours, theirs = _menus(
                reg, pos, limits, agent.leaf, budget, agent.rank_by_leaf,
                spreads, rank_fill=agent.rank_fill, wide=wide, wider=wider,
            )
            outside = wider.get(agent.oracle) if agent.oracle is not None else None
        if not ours or not theirs:
            return None
        menu_seconds = time.perf_counter() - started
        progress = None
        if self.listener is not None:
            self.emit("think", {
                "decision": len(self.record.decisions), "turn": pos.turn, "plan": plan,
                "clock": agent.clock, "seconds": agent.seconds, "menuMs": menu_seconds * 1000.0,
                "classCount": classes, "exact": exact,
                **({"ponder": True} if agent.ponder else {}),
            })
            progress = Recorder(
                Reader(reg, pos, me, loc=self.loc, names=self.side_names),
                lambda snapshot: self.emit("step", snapshot),
                decision=len(self.record.decisions), turn=pos.turn, started=started,
                interval_ms=self.interval_ms,
            )
        cells = 0
        search_budget: SearchBudget | None = None
        pondering: PonderGate | None = None
        tally: Tally | None = None
        halt: Halt | None = None
        if plan.deepen_ms > 0:
            if agent.clock == "wall":
                cells = int(round(plan.budget_ms))
            else:
                cells = cells_for_seconds(plan.deepen_ms / 1000.0, agent.cores, form=agent.form)
            if agent.ponder and (ready is not None or replay):
                if agent.clock == "wall":
                    cap = agent.ponder_seconds * 1000.0
                else:
                    cap = cells_for_seconds(
                        max(0.0, agent.ponder_seconds - plan.predicted_ms / 1000.0),
                        agent.cores, form=agent.form,
                    )
                pondering = PonderGate(cells, cap, ready, replay=replay, stop_at=stop_at)
            tally = Tally(pondering)
            if agent.halt is not None:
                halt = Halt(agent.halt)
            if agent.clock == "wall":
                # The move's whole budget from its start (the menus' time included).
                search_budget = WallBudget(ms=float(cells), start=started, stop=halt, gate=tally)
            else:
                search_budget = CountedBudget(cells=cells, prices=COSTS[agent.form, agent.cores],
                                              stop=halt, gate=tally)
        if asker is not None:
            asker.start()
        try:
            solved = solve_move(
                reg, pos, me, ours, theirs, spreads, agent.leaf, budget=budget, exact=exact,
                search_budget=search_budget, levels=agent.max_levels,
                outside=outside, progress=progress, batch=agent.batch, discount=agent.discount,
                replace=agent.replace, knockouts=agent.knockouts, iterative=agent.iterative,
                decided=agent.decided, child_oracle=agent.child_oracle,
                child_cache=agent.child_cache, search=agent.search,
                sm={"batch": agent.sm_batch, "k0": agent.sm_k0, "anchor": agent.sm_anchor,
                    "prior": agent.sm_prior, "vp_temp": agent.sm_vp_temp,
                    "info_set": agent.sm_info_set, "pipe": agent.sm_pipe,
                    "oracle_free_ms": agent.sm_oracle_free_ms, "oracle_ms": agent.sm_oracle_ms,
                    "skip_done": agent.sm_skip_done, "trees": agent.sm_trees,
                    "async_oracle": agent.sm_async_oracle, "lanes": agent.sm_lanes,
                    "vloss": agent.sm_vloss, "skip_min_live": agent.sm_skip_live,
                    "skip_min_still": agent.sm_skip_still},
            )
        except EquilibriumError:
            return None
        finally:
            if pondering is not None:
                pondering.floor.set()
        self.last_solved = solved
        strategy, model, value = solved.strategy, solved.model, solved.value
        ours, theirs = solved.ours, solved.theirs
        deepened, unmodelled = solved.deepened, solved.unmodelled
        mine = ours if me == 0 else theirs
        index = _sample_index(self.rng, strategy)
        #: This read's answer as it stands (its menu, mixture, model of the other side; the sixth
        #: place held the ladder's reading, None since IKA-464 removed the ladder): a transcript
        #: reads it (`timematch.TimedGame`); nothing here does.
        self.last_read = (me, mine, theirs if me == 0 else ours, strategy, model, None, exact)
        took = time.perf_counter() - started
        braked = halt is not None and halt.stopped
        if self.listener is not None:
            self.emit("answer", {
                # IKA-355: the page says the memory stopped this move's reading, and why.
                **({"memoryStop": getattr(agent.halt, "why", "") or True} if braked else {}),
                "decision": len(self.record.decisions), "turn": pos.turn,
                "actions": list(mine), "strategy": strategy, "value0": value,
                "seconds": took, "deepened": deepened,
                "steps": None if progress is None else progress.calls,
                "sent": None if progress is None else progress.sent,
                **({"ponder": True} if agent.ponder else {}),
            })
        self.record.unmodelled.extend(unmodelled)
        self.record.search_seconds[me] += took
        report = None if deepened is None else deepened.to_json()
        extra = {
            "plan": {
                **plan.to_json(),
                "clock": agent.clock,
                "deepenBudget": cells,
                "exact": exact,
                "classes": classes,
                # The stop point replays the move (`PonderGate`): a count, not seconds.
                # One per move of a pondering agent, deepened or not, so a replay pairs
                # them with its moves in order (`ScriptPerson.from_record`).
                **(
                    {"ponder": {
                        "ready": None if pondering is None else pondering.ready_work,
                        "held": pondering is not None and pondering.held,
                        "capped": pondering is not None and pondering.capped,
                    }}
                    if agent.ponder else {}
                ),
            }
        }
        self.clock.append({
            "decision": len(self.record.decisions),
            "turn": pos.turn,
            "kind": "move",
            "budget": agent.seconds,
            "seconds": round(took, 4),
            "ratio": round(took / agent.seconds, 4) if agent.seconds > 0 else None,
            "menuSeconds": round(menu_seconds, 4),
            "width": plan.width,
            "rows": len(mine),
            "cols": len(theirs if me == 0 else ours),
            "classes": classes,
            "nodeCells": len(ours) * len(theirs) * max(classes, 1),
            "predictedMs": round(plan.predicted_ms, 3),
            "deepenBudget": cells,
            # The read's value in side 0's units (IKA-366: the turns' share of a result).
            "value0": round(float(value), 5),
            # The budget's reading when the move stopped, in its units (the wall clock's
            # milliseconds since the move started, or the count clock's cells): what a
            # board hands the other side's `PonderGate` (IKA-333).
            **({"spentUnits": round(tally.last, 3)} if tally is not None else {}),
            **({"deepened": report} if report is not None else {}),
            **({"sm": counts} if (counts := sm_counts(solved)) is not None else {}),
            **({"memoryStop": True} if braked else {}),
            **({"ponderHeld": pondering.held, "ponderCapped": pondering.capped}
               if pondering is not None else {}),
        })
        own_side = (mine, strategy.tolist()) if me == 0 else ((ours), model)
        foe_side = ((theirs), model) if me == 0 else (mine, strategy.tolist())
        decision = Decision(
            turn=pos.turn,
            kind="move",
            position=pos.to_json(),
            own_actions=[a.to_choice() for a in own_side[0]],
            own_policy=[float(x) for x in own_side[1]],
            foe_actions=[a.to_choice() for a in foe_side[0]],
            foe_policy=[float(x) for x in foe_side[1]],
            search_value=value,
            own_chosen=mine[index].to_choice() if me == 0 else None,
            foe_chosen=mine[index].to_choice() if me == 1 else None,
            shown=recorded_shown,
            deepened=(
                [report, None] if me == 0 else [None, report]
            ) if report is not None else None,
        )
        return mine[index], decision, extra

    def _replacement(
        self,
        pos: Position,
        owed: tuple[tuple[bool, ...], ...],
        seen: list[frozenset[str]],
        shown: list[frozenset[int]],
        leads: list[frozenset[str] | None],
        recorded_shown: list[list[str]],
    ) -> Position:
        """The replacement phase: the agent's side solved as its Bayesian game over the
        person's bench (`_replacement_mixture`, the port's `replacementNode` as the Rust
        worker asks it), the person asked."""
        reg, me, you, record = self.reg, self.me, self.you, self.record
        options = replacement_options(reg, pos, owed)
        started = time.perf_counter()
        mine = options[me]
        policy, model, value = self._replacement_mixture(pos, options, me, shown, leads)
        agent_action = mine[_sample_index(self.rng, np.array(policy))]
        took = time.perf_counter() - started
        self.clock.append({
            "decision": len(record.decisions), "turn": pos.turn, "kind": "replacement",
            "seconds": round(took, 4), "options": len(mine),
        })
        if len(options[you]) > 1:
            human_action = self._ask("replacement", options[you], pos, seen)
        else:
            human_action = options[you][0]
        chosen = [agent_action, human_action] if me == 0 else [human_action, agent_action]
        pairs = [(options[0], policy if me == 0 else model), (options[1], model if me == 0 else policy)]
        record.decisions.append(
            Decision(
                turn=pos.turn,
                kind="replacement",
                position=pos.to_json(),
                own_actions=[a.to_choice() for a in pairs[0][0]],
                own_policy=[float(x) for x in pairs[0][1]],
                foe_actions=[a.to_choice() for a in pairs[1][0]],
                foe_policy=[float(x) for x in pairs[1][1]],
                search_value=value,
                own_chosen=chosen[0].to_choice(),
                foe_chosen=chosen[1].to_choice(),
                shown=recorded_shown,
            )
        )
        outcome = engine.resolve_replacements(reg, pos, chosen, rng=self.rng)
        record.unmodelled.extend(outcome.unmodelled)
        return outcome.position

    def _replacement_mixture(
        self,
        pos: Position,
        options: list[list[SideAction]],
        side: int,
        shown: list[frozenset[int]],
        leads: list[frozenset[str] | None],
    ) -> tuple[list[float], list[float], float]:
        """Side ``side``'s answer at a replacement phase: its Bayesian game over the other
        side's bench completions, each cell valued by that side's agent's leaf
        (`_leaf_agent`) after both replacements. Returns its mixture over ``options[side]``,
        its model of the other side's (averaged over completions) and the value in side 0's
        units. What the agent plays at a replacement (`_replacement`), and what an agent in the person's seat
        plays there (`timematch`, IKA-333).

        IKA-463: the node is the port's `replacementNode` (`replacenode.solve`, the request
        the Rust worker asks): the fills, the leaf on the inference server, a phase that
        draws folded at its weights (IKA-352) and the LP. Only this side's game is asked.
        A leaf that is not the inference server's stops the game with
        `beliefnode.UnservedLeaf`, and a game the LP does not solve (or a matrix it refuses)
        stops it with `EquilibriumError` (a `RuntimeError`; a `ValueError` from the request
        is rebuilt as one, the original kept as its `__cause__`) naming the phase; neither
        falls back to a uniform mixture."""
        from . import replacenode

        reg, record = self.reg, self.record
        other = 1 - side
        mine = options[side]
        policy = [1.0]
        model = [1.0 / len(options[other])] * len(options[other])
        value = 0.5
        if len(mine) > 1 or len(options[other]) > 1:
            try:
                items = completions(
                    reg, pos, other, self.sheets[other], seen=shown[other],
                    weights=_bench_weights(
                        self.bench_prior, other, pos, shown[other], record, leads[other]
                    ),
                )
            except ValueError as problem:
                record.unmodelled.append(f"hidden bench at a replacement: {problem}")
                items = []
            if items:
                weights = [item.weight for item in items]
                leaf = self._leaf_agent(side).leaf
                try:
                    answers = replacenode.solve(
                        reg, options, {other: items}, (leaf, leaf), sides=(side,)
                    )
                except (EquilibriumError, ValueError) as problem:
                    # One type, the original joined by `from`: a subclass of ValueError that
                    # takes more than one argument (`json.JSONDecodeError`) cannot be rebuilt.
                    raise EquilibriumError(
                        f"side {side}'s replacement phase at turn {pos.turn} "
                        f"({len(mine)} x {len(options[other])}, {len(items)} completions of "
                        f"side {other}'s bench) was not solved: {problem}"
                    ) from problem
                strategy, own_value, replies = answers[side]
                policy = strategy
                model = _averaged(replies, weights)
                value = own_value if side == 0 else -own_value
            else:
                policy = [1.0 / len(mine)] * len(mine)
        return policy, model, value

    def _advance_turn(
        self, pos: Position, chosen: list[SideAction], hidden: _HiddenBench
    ) -> Position | None:
        """`selfplay._advance_turn`, with the person answering their own mid-turn switch."""
        reg, record = self.reg, self.record
        weights = engine.weights(reg, pos, chosen, ChanceConfig.exact())
        record.unmodelled.extend(weights.unmodelled)
        counts = np.array(weights.branches + weights.suspended, dtype=np.float64)
        if not counts.size or float(counts.sum()) <= 0:
            return None
        index = _sample_index(self.rng, counts)
        #: The outcome this turn drew (of the branches, then the pauses): read by a
        #: transcript (`timematch.TimedGame`); nothing in the game reads it.
        self.drawn = (index, index < len(weights.branches))
        self.drawn_weights = counts
        if index < len(weights.branches):
            return engine.branch(reg, pos, chosen, ChanceConfig.exact(), index)
        paused = engine.turn(reg, pos, chosen, ChanceConfig.exact(), select=index).pause
        if paused is None:
            raise engine.EngineRefused(f"the port gave no pause at index {index} of the turn")
        result = None
        pause = paused
        for attempt in range(5):
            if attempt:
                assert result is not None and result.outcomes is not None
                assert result.pauses is not None
                w = np.array(result.branches + result.suspended, dtype=np.float64)
                if not w.size or float(w.sum()) <= 0:
                    return None
                k = _sample_index(self.rng, w)
                luck.saw_resumed(result, k)  # the AIVAT ledger's; nothing outside one
                if k < len(result.branches):
                    return result.outcomes[k].position
                pause = result.pauses[k - len(result.branches)]
            result = self._self_switch(pause, hidden)
            if result is None:
                return None
        record.unmodelled.append("more than five mid-turn replacements in one turn")
        return None

    def _self_switch(self, pause: Any, hidden: _HiddenBench) -> Any:  # noqa: ANN401
        reg, record = self.reg, self.record
        probe = engine.alternatives_encoded(reg, pause, want=[])
        chooser = probe.chooser
        if chooser is None or not probe.options:
            return None
        if chooser == self.me:
            started = time.perf_counter()
            got = _do_self_switch_node(
                reg, pause, record, self.leaves, self.agent.objective, hidden=hidden
            )
            self.clock.append({
                "decision": len(record.decisions) - 1, "turn": pause.position.turn,
                "kind": "selfswitch", "seconds": round(time.perf_counter() - started, 4),
            })
            return got
        options = list(probe.options)
        seen = [seen_identities(pause.position, i, hidden.seen[i]) for i in (0, 1)]
        choice = (
            self._ask("selfswitch", options, pause.position, seen) if len(options) > 1 else options[0]
        )
        other = 1 - chooser
        passes = SideAction(
            slots=tuple(PassAction(slot=i) for i in range(len(pause.position.sides[other].active)))
        )
        names = [o.to_choice() for o in options]
        policy = [1.0 if n == choice.to_choice() else 0.0 for n in names]
        waiting = ["pass"]
        record.decisions.append(
            Decision(
                turn=pause.position.turn,
                kind="selfswitch",
                position=pause.position.to_json(),
                own_actions=names if chooser == 0 else waiting,
                own_policy=policy if chooser == 0 else [1.0],
                foe_actions=waiting if chooser == 0 else names,
                foe_policy=[1.0] if chooser == 0 else policy,
                # The person's choice has no search behind it.
                search_value=None,  # type: ignore[arg-type]
                own_chosen=choice.to_choice() if chooser == 0 else "pass",
                foe_chosen="pass" if chooser == 0 else choice.to_choice(),
                shown=_shown_record(pause.position, seen),
            )
        )
        self.extras[len(record.decisions) - 1] = {"humanPolicy": "chosen"}
        return engine.resume(reg, pause, [choice, passes] if chooser == 0 else [passes, choice])


# ----------------------------------------------------------------------------- selection


def solve_entry(  # noqa: PLR0913 - the leaf's solve, or the deeper one (IKA-392)
    reg: Regulation, teams: tuple[Roster, Roster], evaluate: LeafEvaluator, model: str,
    *, reading: str | None = None, reader: Any = None,  # noqa: ANN401
    seconds: float | None = None, report: list[Any] | None = None,
) -> BookEntry:
    """The selection game of the two sheets, with side 0's team as the row player (as
    `poolplay.SolvedSelections` solves a pair).

    ``reading`` (a `selection_deep` spec) reads the cells that matter deeper, on ``reader``
    (`selection_deep.SerialReader` here when None) for ``seconds`` of wall time (None: the
    stages the spec names); the entry's ``model`` then names the reading, so it is not the
    leaf's solve under another name. Without it the solve is `solve_selection`'s, unchanged.
    ``report`` collects the deep solve's `selection_deep.DeepReport`.
    """
    from .selection import SpreadClass, book_entry, solve_selection

    row, col = teams
    if reading is None:
        analysis = solve_selection(
            reg, row.sets, [SpreadClass(weight=1.0, sets=tuple(col.sets), label="sheet")], evaluate
        )
        return book_entry(analysis, key=f"{row.id}|{col.id}", player=col.name, model=model)
    from . import selection_deep

    parsed = selection_deep.parse_reading(reading)
    analysis, deep = selection_deep.solve_selection_deep(
        reg, row.sets, col.sets, evaluate, reader or selection_deep.SerialReader(reg, evaluate),
        parsed, deadline=None if seconds is None else time.perf_counter() + seconds,
    )
    if report is not None:
        report.append(deep)
    return book_entry(analysis, key=f"{row.id}|{col.id}", player=col.name,
                      model=f"{model}+selection[{parsed.label}]")


class _Asked:
    """``ask()`` running on a helper thread from now on; ``result()`` waits for it and
    raises what it raised. The thread is a daemon: a game that fails while the person
    is still choosing does not wait for them."""

    def __init__(self, ask: Callable[[], Any]) -> None:
        self._done = threading.Event()
        self._value: Any = None
        self._error: BaseException | None = None

        def run() -> None:
            try:
                self._value = ask()
            except BaseException as error:  # noqa: BLE001 - re-raised in result()
                self._error = error
            finally:
                self._done.set()

        threading.Thread(target=run, name="person-select", daemon=True).start()

    def result(self) -> Any:  # noqa: ANN401
        self._done.wait()
        if self._error is not None:
            raise self._error
        return self._value


def agent_pick(
    entry: BookEntry | None, side: int, six: Sequence[SampledSet], size: int,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    """The agent's ordered four: from its side of the solve (the pure equilibrium, as a
    board plays), or four of six uniformly without a leaf."""
    if entry is None:
        return tuple(pick_four_indices(rng, len(six), size=size))
    mixture = (
        entry.our_mixture(epsilon=0.0, temperature=1.0)
        if side == 0
        else entry.their_mixture(0, epsilon=0.0, temperature=1.0)
    )
    cumulative = np.cumsum(np.asarray(mixture, dtype=np.float64))
    cumulative /= cumulative[-1]
    index = min(int(np.searchsorted(cumulative, rng.random(), side="right")), len(cumulative) - 1)
    return tuple(entry.selections[index])


#: The belief about the person's four: the solve's mixture for that side, explored as
#: generation explores (epsilon 0.25), so a four off the equilibrium's support is still a
#: world the belief holds rather than one it cannot explain.
BELIEF_EPSILON = 0.25


def play(
    agent: Agent,
    person: Person,
    teams: tuple[Roster, Roster],
    *,
    agent_side: int,
    seed: int,
    game_index: int = 0,
    max_turns: int = MAX_TURNS,
    loc: Any = None,  # noqa: ANN401
    out: TextIO | None = None,
    belief_epsilon: float = BELIEF_EPSILON,
    listener: Callable[[str, Any], None] | None = None,
    interval_ms: float = 100.0,
    on_move: Callable[[Position, list[frozenset[str]], list[list[str]]], None] | None = None,
    entry: BookEntry | None = None,
    make_game: Callable[..., HumanGame] | None = None,
    priors: tuple[BenchPrior | None, BenchPrior | None] | None = None,
    start: GameStart | None = None,
    probe: bool = False,
    picks: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    agent_entry: BookEntry | None = None,
    hidden: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], HumanGame]:
    """Plays one game. ``teams`` are side 0's and side 1's sheets. Returns the game's
    record line, its clock line, and the game object (for a caller that wants the board).
    ``listener`` hears the game as it goes (the module's docstring, IKA-332).

    ``entry`` is the selection solve of these two sheets when the caller already has it
    (`solve_entry`; solved here when None). ``make_game`` builds the game in place of
    `HumanGame`, with its arguments (`timematch`'s agent in the person's seat, IKA-333).

    ``start`` (IKA-423) begins the game at a recorded position (`GameStart`): no selection is
    solved or asked, the picks are the start's, and the belief about a bench is the uniform one
    (``priors`` None). ``probe`` stops after the first move decision (`HumanGame.probe`).
    ``picks`` are both sides' ordered fours where the caller has chosen them (a closed-sheet
    match, `ctsmatch`): no selection is solved or asked.

    ``agent_entry`` is the agent's own selection solve, its team the row player, against
    sheets it believes in (an open sheet with the SP hidden: `ctsmatch.solve_selection_seat`
    over `ots_belief.OtsSeatBelief.sheets`): the agent draws its four from it and believes in
    the person's from it; the person is asked as usual. ``hidden`` (``sp`` / ``nature+sp``)
    shows the person the agent's sheet without its SP (and nature): `render_sheet`.
    """
    reg = agent.reg
    if agent_side not in (0, 1):
        raise ValueError(f"agent_side is 0 or 1, not {agent_side}")
    you = 1 - agent_side
    size = reg.meta.picked_team_size
    six = (list(teams[0].sets), list(teams[1].sets))
    species = ([s.species for s in six[0]], [s.species for s in six[1]])
    def sheets_event() -> None:
        listener("sheets", {  # type: ignore[misc]
            "agentSide": agent_side, "personSide": you, "seed": seed, "gameIndex": game_index,
            "agent": agent.name, "seconds": agent.seconds, "clock": agent.clock,
            "cores": agent.cores,
            "teams": [sheet_view(six[s], loc, reg, hidden=hidden if s == agent_side else None)
                      for s in (0, 1)],
            "statNames": {
                k: (loc.stat(k, short=True) if loc is not None else k)
                for k in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
            },
            "statusNames": {
                k: (loc.status(k) if loc is not None else k)
                for k in ("brn", "par", "psn", "tox", "slp", "frz")
            },
            "names": ["AI" if s == agent_side else "あなた" for s in (0, 1)],
        })

    started = time.perf_counter()
    deep_report: list[Any] = []
    sheets_sent = False
    selecting_person: _Asked | None = None
    if start is None and picks is None and entry is None and agent_entry is None \
            and agent.evaluate is not None:
        from . import selection_deep

        reader = None
        if agent.selection_reading is not None:
            reader = selection_deep.READER or selection_deep.SerialReader(
                reg, agent.evaluate, rank_fill=agent.rank_fill, rank_by_leaf=agent.rank_by_leaf)
            if listener is not None:
                # The page has its teams and says the AI is reading the selection, for as long
                # as that takes (a person's 90 s): the screen must not look stopped.
                sheets_event()
                sheets_sent = True
                listener("selecting", {"seconds": agent.selection_seconds,
                                       "reading": agent.selection_reading})
        if reader is not None and listener is not None:
            # The person picks while the AI reads (as in a real game, both take their time):
            # the solve uses both full sheets, never the person's four. The person's answer is
            # awaited on a helper thread (it runs no HiGHS; see
            # highs-thread-exit-hangs-thread-start), the reading on this one.
            listener("select", {"size": size, "team": len(six[you])})
            selecting_person = _Asked(lambda: person.select(six[you], size,
                                                            render_sheet(reg, six[you], loc)))
        entry = solve_entry(
            reg, teams, agent.evaluate, agent.name, reading=agent.selection_reading,
            reader=reader, seconds=agent.selection_seconds, report=deep_report,
        )
        if reader is not None and hasattr(reader, "release"):
            reader.release()
        if selecting_person is not None:
            # Not the AI's four: the page only learns that its reading is done.
            listener("selected", {})  # type: ignore[misc]
    selection_seconds = time.perf_counter() - started
    mine = (
        start.picks[agent_side] if start is not None
        else picks[agent_side] if picks is not None
        else agent_pick(agent_entry, 0, six[agent_side], size,
                        np.random.default_rng([seed, game_index, 1, agent_side]))
        if agent_entry is not None else agent_pick(
            entry, agent_side, six[agent_side], size,
            np.random.default_rng([seed, game_index, 1, agent_side]),
        )
    )
    if out is not None:
        out.write(f"\n相手のチーム（サイド {agent_side}）:\n"
                  f"{render_sheet(reg, six[agent_side], loc, hidden=hidden)}\n")
        out.write(f"\n自分のチーム（サイド {you}）:\n")
    if start is not None:
        yours = start.picks[you]
    elif picks is not None:
        yours = picks[you]
    elif selecting_person is not None:
        yours = selecting_person.result()
    else:
        if listener is not None:
            if not sheets_sent:
                sheets_event()
            listener("select", {"size": size, "team": len(six[you])})
        yours = person.select(six[you], size, render_sheet(reg, six[you], loc))
    inputs = [selection_line(yours)]
    given = picks is not None
    picks = (mine, yours) if agent_side == 0 else (yours, mine)
    if entry is not None and priors is None:
        priors = tuple(
            BenchPrior.of(entry, side, species[side], epsilon=belief_epsilon, temperature=1.0)
            for side in (0, 1)
        )
    elif agent_entry is not None and priors is None:
        # The agent's belief in the person's four (the solve's column player); the person's
        # side needs none.
        held: list[BenchPrior | None] = [None, None]
        held[you] = BenchPrior.of(agent_entry, 1, species[you], epsilon=belief_epsilon, temperature=1.0)
        priors = (held[0], held[1])
    game = (make_game or HumanGame)(
        agent, person, agent_side=agent_side, sheets=six, picks=picks, bench_prior=priors,
        rng=np.random.default_rng([seed, game_index, 2]), max_turns=max_turns, loc=loc, out=out,
        listener=listener, interval_ms=interval_ms, on_move=on_move,
        **({"start": start, "probe": probe} if start is not None else {}),
    )
    game.inputs = inputs
    record = game.play()
    record.selection_source = (
        "start" if start is not None else "solved" if entry is not None or agent_entry is not None
        else "given" if given else "uniform"
    )
    if entry is not None:
        record.selection_value = float(entry.value)
    elif agent_entry is not None:
        # In side 0's units, as an entry of the two sheets says it.
        record.selection_value = float(agent_entry.value if agent_side == 0 else 1.0 - agent_entry.value)
    widths = [row["width"] for row in game.clock if row["kind"] == "move"] or [0]
    payload = record.to_json(objective=agent.name, search_limit=(max(widths), max(widths)))
    search_seconds = payload.pop("searchSeconds")
    for index, extra in game.extras.items():
        payload["decisions"][index].update(extra)
    payload["provenance"] = {
        "kind": "human-play",
        "seat": f"agent = side {agent_side}",
        "leaves": [agent.name if s == agent_side else "person" for s in (0, 1)],
        "information": ["hidden-bench", "hidden-bench"],
        "rankFills": [agent.rank_fill if s == agent_side else "person" for s in (0, 1)],
        "benchDrops": [agent.bench_drop if s == agent_side else "person" for s in (0, 1)],
        "books": ["solved" if (entry is not None or agent_entry is not None) and s == agent_side else
                  "person" if s == you else "uniform" for s in (0, 1)],
    }
    if hidden:
        from .ots_belief import KNOWLEDGE

        # What the agent was shown of the person's sheet (and the person of the agent's).
        payload["format"] = KNOWLEDGE[hidden]
    payload["gameIndex"] = game_index
    payload["seed"] = seed
    payload["teams"] = [teams[0].id, teams[1].id]
    payload["picks"] = [list(picks[0]), list(picks[1])]
    payload["human"] = {
        "side": you,
        # Who answered is the clock file's (`person`): the same inputs are the same game,
        # whether a person typed them or a script read them back.
        "inputs": game.inputs,
        "beliefEpsilon": belief_epsilon,
    }
    from . import engine_deepen

    payload["clock"] = {
        "mode": agent.clock,
        "secondsPerMove": agent.seconds,
        "cores": agent.cores,
        "form": agent.form,
        "widthOnly": agent.width_only,
        # They change the game, so the game line names them -- only when set, so a game
        # without them keeps the bytes it had before IKA-343.
        **({"oracle": "sall" if agent.oracle >= ALL_ACTIONS else f"s{agent.oracle}"}
           if agent.oracle is not None else {}),
        **({"maxLevels": agent.max_levels} if agent.max_levels is not None else {}),
        **({"ponder": {"seconds": agent.ponder_seconds}} if agent.ponder else {}),
        # The cells a deepening step refines, as the game read them (IKA-467).
        "batch": engine_deepen.BATCH if agent.batch is None else agent.batch,
        **({"discount": agent.discount} if agent.discount is not None else {}),
        **({"replace": agent.replace} if agent.replace is not None else {}),
        **({"knockouts": agent.knockouts} if agent.knockouts is not None else {}),
        **({"iterative": agent.iterative} if agent.iterative is not None else {}),
        **({"decided": agent.decided} if agent.decided is not None else {}),
        **({"childOracle": "off" if agent.child_oracle is False else agent.child_oracle.label()}
           if agent.child_oracle is not None else {}),
        **({"childCache": agent.child_cache} if agent.child_cache is not None else {}),
        **({"search": agent.search} if agent.search is not None else {}),
        **({"smBatch": agent.sm_batch} if agent.sm_batch is not None else {}),
        **({"smK0": agent.sm_k0} if agent.sm_k0 is not None else {}),
        **({"smAnchor": agent.sm_anchor} if agent.sm_anchor is not None else {}),
        **({"smPrior": agent.sm_prior} if agent.sm_prior is not None else {}),
        **({"smVpTemp": agent.sm_vp_temp} if agent.sm_vp_temp is not None else {}),
        **({"smInfoSet": agent.sm_info_set} if agent.sm_info_set is not None else {}),
        **({"smPipe": agent.sm_pipe} if agent.sm_pipe is not None else {}),
        **({"smOracleFreeMs": agent.sm_oracle_free_ms} if agent.sm_oracle_free_ms is not None else {}),
        **({"smOracleMs": agent.sm_oracle_ms} if agent.sm_oracle_ms is not None else {}),
        **({"smSkipDone": agent.sm_skip_done} if agent.sm_skip_done is not None else {}),
        **({"smTrees": agent.sm_trees} if agent.sm_trees is not None else {}),
        **({"smAsyncOracle": agent.sm_async_oracle} if agent.sm_async_oracle is not None else {}),
        **({"smLanes": agent.sm_lanes} if agent.sm_lanes is not None else {}),
        **({"smVloss": agent.sm_vloss} if agent.sm_vloss is not None else {}),
        **({"smSkipLive": agent.sm_skip_live} if agent.sm_skip_live is not None else {}),
        **({"smSkipStill": agent.sm_skip_still} if agent.sm_skip_still is not None else {}),
        # The root menus' ranking (``vp``: the VPQ's, not the record's rank fill), when named.
        **({"smRoot": agent.sm_root} if agent.sm_root is not None else {}),
        "rule": {
            "widths": list(WIDTHS),
            "widthShare": WIDTH_SHARE,
            "minDeepenMs": MIN_DEEPEN_MS,
            "nodeTime": {"fixedMs": node_time(agent.cores, agent.form).fixed_ms,
                         "cellMs": node_time(agent.cores, agent.form).cell_ms},
        },
    }
    moves = [row for row in game.clock if row["kind"] == "move"]
    clock = {
        "gameIndex": game_index,
        "seed": seed,
        "person": person.kind,
        "mode": agent.clock,
        "cores": agent.cores,
        "secondsPerMove": agent.seconds,
        "searchSeconds": search_seconds,
        "selectionSeconds": round(selection_seconds, 4),
        # IKA-392: what a deeper selection read (only when it did).
        **({"selectionRead": {
            "reading": agent.selection_reading, "cells": deep_report[0].cells,
            "completed": deep_report[0].completed, "seconds": round(deep_report[0].seconds, 2),
            "value": round(deep_report[0].value, 5),
            "leafValue": round(deep_report[0].leaf_value, 5),
            "steps": deep_report[0].steps}} if deep_report else {}),
        "moves": len(moves),
        "meanRatio": round(float(np.mean([m["ratio"] for m in moves])), 4) if moves else None,
        "decisions": game.clock,
    }
    return payload, clock, game


def write_line(path: Path, payload: dict[str, Any]) -> None:
    """Appends one JSON line, LF, UTF-8 (bytes, so Windows writes no CR)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))


def clock_path(out: Path) -> Path:
    """The clock file beside a games file: ``games.jsonl`` -> ``games.clock.jsonl``."""
    return out.with_name(out.stem + ".clock" + (out.suffix or ".jsonl"))


__all__ = [
    "BELIEF_EPSILON",
    "CLOCKS",
    "MIN_DEEPEN_MS",
    "NODE_TIME",
    "PLAY_MAX_LEVELS",
    "PLAY_ORACLE",
    "PLAY_PONDER",
    "PLAY_PONDER_SECONDS",
    "PLAY_THREADS",
    "WIDTHS",
    "WIDTH_SHARE",
    "Agent",
    "Halt",
    "HumanGame",
    "MovePlan",
    "NodeTime",
    "Person",
    "PolicyPerson",
    "PonderGate",
    "ScriptPerson",
    "TerminalPerson",
    "Tally",
    "agent_pick",
    "board_view",
    "default_threads",
    "sprite_id",
    "species_types",
    "turn_changes",
    "clock_path",
    "node_time",
    "parse_choice",
    "parse_selection",
    "plan_move",
    "play",
    "render_position",
    "render_sheet",
    "selection_line",
    "sheet_view",
    "solve_entry",
    "write_line",
]
