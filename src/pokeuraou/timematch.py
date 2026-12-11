"""Two clocks against each other: the human-play agent on both seats (IKA-333).

`tools/pool_match.py` and `tools/match_queue.py` play agents of a fixed width and depth.
What a person meets is another agent: `humanplay`'s, which spends a number of seconds a
move (width first, the rest to the deepening, `humanplay.plan_move`). This module plays
that agent against itself under two *conditions* -- seconds a move, threads, the
deepening's guard, the swap oracle -- so a match can say what ten times the time is worth.

**The game** is `humanplay.play`'s, with the person's seat taken by a second agent
(`TimedGame`):

- *moves*: each seat reads the move from its own side with `HumanGame._agent_move` -- its
  own condition, its own belief about the other side's bench (the same public information
  a person's opponent has), its own threads. The two seats read **one after the other in
  one process**, so the seat reading has the process's cores to itself and the other
  waits: in a real game against a person the agent's cores are its own while it thinks.
  Reading both at once would not be fair on the wall clock: the seat with less time would
  share the cache, the memory bus and the card with the other for its whole read, and the
  seat with more time for only the start of its own;
- *replacements*: both seats solve their Bayesian game over the other side's bench
  (`HumanGame._replacement_mixture`, what the agent plays there), outside the clock;
- *mid-turn switches*: both seats choose as the agent does (`selfplay._do_self_switch_node`
  over the other side's bench), outside the clock. Both are scored by the choosing seat's
  own leaf;
- *selection*: the one solve of the two sheets (`humanplay.solve_entry`), each side drawing
  its ordered four from its own side's pure equilibrium, outside the clock. Both
  conditions get the same selection, whatever their seconds -- unless a condition names a
  ``selection=`` reading (IKA-392, `selection_deep`): then each seat plays its four, and
  believes in the other's, from the solve of its own condition (the pair solves once per
  reading), the leaf's solve for the one that names none.

**A pair** is two games on one pair of teams from the M-C pool (`pool.draw_pair`) with the
conditions swapped between the sides, the same seed and the same selection draws, so the
teams, the leads and the first chance draws cancel between them; a pair scores 0, 1/2 or
1 for the tested condition (`sprt`). Which seat is `HumanGame`'s own (it reads first)
alternates by pair.

**Threads.** A condition's ``threads`` are applied before each of its reads
(`spread_threads`): the port's cell threads, as `humanplay.use_threads` spreads them.

**Ponder** (IKA-344) is not a condition here: the user decided on 9/27 not to use it (a
game whose two clocks differ is rare in practice), so both seats play with it off, as
`tools/play_human.py` does by default.

**Closed team sheet** (``Match.cts``, ``time_match --cts``) is `ctsmatch`'s: the same
game and pairs, with each seat reading the other side through its own belief. So is an open
sheet with the SP hidden (``time_match --ots-hidden``, `CtsSettings.ots`): each seat reads the
other side's SP through `ots_belief.OtsSeatBelief`.

**Records.** One line per game (`game_line`): the conditions by side, the outcome, and
per move decision the clock row `HumanGame` writes (seconds against the budget, width,
cells of the depth-1 node, and what the deepening did: steps, depth, cells, the oracle's
probes, and with a guard why it stopped), tagged with the seat and its condition.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import engine_client, engine_deepen, humanplay, luck, selection_deep, vpq
from .deepen import ALL_ACTIONS, MAX_LEVELS
from .selfplay import _do_self_switch_node, _sample_index
from .sprt import CorrectedPair, corrected_pair, elo_of

# ----------------------------------------------------------------------------- conditions


@dataclass(frozen=True)
class Condition:
    """One side of the comparison: how the agent spends its move."""

    name: str
    seconds: float
    #: Threads a move spreads over (`humanplay.default_threads`: IKA-343's default, 4).
    threads: int = humanplay.default_threads()
    #: The cores the width rule prices a move at: None is ``threads`` on the wall clock
    #: and 1 on the count clock (`tools/play_human.py`'s `resolve_cores`).
    cores: int | None = None
    clock: str = "wall"
    #: The root's swap oracle (`humanplay.PLAY_ORACLE`, ``sall``), or None.
    oracle: int | None = humanplay.PLAY_ORACLE
    #: The deepening's guard (`humanplay.PLAY_MAX_LEVELS`): None is `deepen.MAX_LEVELS`,
    #: unrecorded; a number is that guard, and each move's record says why it stopped.
    max_levels: int | None = humanplay.PLAY_MAX_LEVELS
    width_only: bool = False
    #: A fixed menu width in place of the width rule (``width=W``; with ``width_only`` it
    #: is a board's ``d1@W``), or None: the rule.
    width: int | None = None
    #: The selection this side plays from (`selection_deep`, IKA-392): a reading spec (its
    #: commas written as semicolons), else the leaf's solve every game has played. Each side
    #: draws its four, and holds its belief about the other's, from the solve of its own
    #: condition; the two sides of a pair solve once each.
    selection: str | None = None
    #: The wall-clock seconds the selection reading runs (`humanplay.PLAY_SELECTION_SECONDS`
    #: is a person's game's 90); None: the stages the reading names.
    selection_seconds: float | None = None
    #: The cells a step of the deepening refines (IKA-467), or None: `engine_deepen.BATCH`.
    batch: int | None = None
    #: The deepening's depth discount a ply (``discount=P``, 0 < P < 1; ``discount=none``: none),
    #: by default a person's game's (`humanplay.PLAY_DISCOUNT`, IKA-477).
    discount: float | None = humanplay.PLAY_DISCOUNT
    #: IKA-476: ``replace=off`` reads a child with its fainted slot empty, as before IKA-476.
    replace: bool | None = None
    #: IKA-477: split knock-outs in the deepening's refined turns (``knockouts=on``).
    knockouts: bool | None = None
    #: IKA-477: the iterative reading (``iterative=0.01``), or None: off.
    iterative: float | None = None
    #: The deepening's decided-root threshold (``decided=0`` turns the stop off), or None:
    #: `engine_deepen.DECIDED`.
    decided: float | None = None
    #: H2: the deepening's eager child oracle (``coracle=6:12:1``, ``base:pool:rounds[:tol]``),
    #: False (``coracle=off``: off whatever `engine_deepen.CHILD_ORACLE` says), or None:
    #: `engine_deepen.CHILD_ORACLE`.
    child_oracle: engine_deepen.ChildOracleSetting = None
    #: H5: the deepening's child cache (``ccache=on``; ``ccache=off``), or None:
    #: `engine_deepen.CHILD_CACHE` (off).
    child_cache: bool | None = None
    #: The search below the root (``search=sm``: M-SM, Milestone 1A; ``search=deepen``), or
    #: None: `engine_deepen.SEARCH` (M-SM). `tools/time_match.py` names it (`default_search`).
    search: str | None = None
    #: M-SM's descents per batch (``sm_batch=B``) and first width (``sm_k0=K``), or None:
    #: `engine_deepen.SM_BATCH`, `engine_deepen.SM_K0`.
    sm_batch: int | None = None
    sm_k0: int | None = None
    #: M-SM's anchoring of the Q's first-play values (``sm_anchor=on|off``), or None:
    #: `engine_deepen.SM_ANCHOR` (on).
    sm_anchor: bool | None = None
    #: M-SM's expansion prior (``sm_prior=q|vp``, Milestone 2A-1), or None:
    #: `engine_deepen.SM_PRIOR` (q). ``vp`` reads the served VPQ arm (`time_match --vpq-model`);
    #: `tools/time_match.py` names ``vp`` where the condition reads a VPQ (`default_search`).
    sm_prior: str | None = None
    #: The vp prior's softmax temperature (``vp_temp=T``, T > 0; Milestone 2A-2), or None: the
    #: port's 1.
    vp_temp: float | None = None
    #: M-SM's information sets below a hidden root (``sm_is=on|off``, Milestone 3-A), or None:
    #: `engine_deepen.SM_INFO_SET` (off).
    sm_info_set: bool | None = None
    #: M-SM's batches overlapped (``sm_pipe=1|2``), or None: the port's 1 (one batch at a time).
    sm_pipe: int | None = None
    #: M-SM's swap-oracle clock (``sm_oracle_free_ms=500,sm_oracle_ms=250``: every 4 batches for
    #: the first 500 ms, then at most once each 250 ms; wall clock only), or None:
    #: `engine_deepen.SM_ORACLE_FREE_MS`, `SM_ORACLE_MS` (off).
    sm_oracle_free_ms: float | None = None
    sm_oracle_ms: float | None = None
    #: M-SM's endgame skip (``sm_skip_done=on|off``), or None: `engine_deepen.SM_SKIP_DONE` (off).
    sm_skip_done: bool | None = None
    #: Root-parallel M-SM's trees (``sm_trees=4``: four trees below one root, each on a thread of
    #: its own), or None: `engine_deepen.SM_TREES` (1).
    sm_trees: int | None = None
    #: M-SM's async oracle (``sm_async_oracle=on|off``: the swap oracle on a helper thread; wall
    #: clock only), or None: `engine_deepen.SM_ASYNC_ORACLE` (off).
    sm_async_oracle: bool | None = None
    #: M-SM's lanes (``sm_lanes=3``: three batches of the one tree in flight, each on a lane
    #: thread of its own), in-flight damping (``sm_vloss=1``) and the adaptive skip's floors
    #: (``sm_skip_live=0.25,sm_skip_still=0.5``, with ``sm_skip_done=on``), or None:
    #: `engine_deepen.SM_LANES`, `SM_VLOSS`, `SM_SKIP_MIN_LIVE`, `SM_SKIP_MIN_STILL` (off).
    sm_lanes: int | None = None
    sm_vloss: float | None = None
    sm_skip_live: float | None = None
    sm_skip_still: float | None = None
    #: How M-SM's root menus are ranked (``sm_root=q|vp``), or None: `engine_deepen.sm_root`'s
    #: default (vp on M-SM's vp prior, else q, the Q's ``q-nocover``). ``vp`` ranks them by the
    #: vp prior's VPQ arm, so a condition of
    #: ``search=sm,sm_prior=vp,sm_root=vp`` asks no Q (needs both).
    sm_root: str | None = None
    #: Closed team sheet only (``time_match --cts``): how the seat reads the other side's sets
    #: (``cts_belief=v1`` / ``v2`` / ``v3``; `cts_belief.belief_config`), or None: ``v3``.
    cts_belief: str | None = None
    #: Open sheet with the SP hidden only (``time_match --ots-hidden``): how the seat reads the
    #: other side's SP (``sp_belief=evidence`` / ``prior`` / ``oracle`` / ``neutral``,
    #: `ots_belief.sp_belief_config`), or None: ``evidence``.
    sp_belief: str | None = None

    def __post_init__(self) -> None:
        engine_deepen.sm_root(self.search, self.sm_prior, self.sm_root)

    @property
    def uses_q(self) -> bool:
        """Whether the condition's games ask the Q: its root menus (but ``sm_root=vp``), the
        deepening's children, M-SM's Q prior, and a selection read cell by cell at depth 1. A
        condition that does not can play on a server with no Q arm."""
        from .selection_deep import SM_STAGE, parse_reading

        if engine_deepen.sm_root(self.search, self.sm_prior, self.sm_root) != "vp":
            return True
        return self.selection is not None and parse_reading(self.selection).stage != SM_STAGE

    @property
    def price_cores(self) -> int:
        if self.cores is not None:
            return self.cores
        return self.threads if self.clock == "wall" else 1

    def oracle_label(self) -> str:
        if self.oracle is None:
            return "none"
        return "sall" if self.oracle >= ALL_ACTIONS else f"s{self.oracle}"

    def describe(self) -> str:
        """One line, every setting spelled out (the echo a run prints and writes)."""
        return (
            f"{self.name}: {self.seconds:g} s a move, {self.clock} clock, {self.threads} "
            f"thread(s) priced at {self.price_cores} core(s), oracle {self.oracle_label()}, "
            f"guard {self.max_levels if self.max_levels is not None else MAX_LEVELS}"
            f"{'' if self.max_levels is not None else ' (unrecorded)'}"
            + (" , width only" if self.width_only else "")
            + (f", width fixed at {self.width}" if self.width is not None else "")
            + (f", selection read {self.selection}" if self.selection is not None else "")
            + (f" for {self.selection_seconds:g} s" if self.selection_seconds is not None else "")
            + (f", {self.batch} cell(s) a step" if self.batch is not None else "")
            + (f", depth discount {self.discount:g}" if self.discount is not None else "")
            + (f", iterative reading {self.iterative:g}" if self.iterative is not None else "")
            + (f", decided below {self.decided:g}" if self.decided is not None else "")
            + (f", child oracle {engine_deepen.child_oracle_label(self.child_oracle)}"
               if self.child_oracle is not None else "")
            + (f", child cache {'on' if self.child_cache else 'off'}" if self.child_cache is not None else "")
            + (f", replace {'on' if self.replace else 'off'}" if self.replace is not None else "")
            + (f", knock-outs {'on' if self.knockouts else 'off'}" if self.knockouts is not None else "")
            + (f", search {self.search}" if self.search is not None else "")
            + (f", M-SM batch {self.sm_batch}" if self.sm_batch is not None else "")
            + (f", M-SM k0 {self.sm_k0}" if self.sm_k0 is not None else "")
            + (f", M-SM anchor {'on' if self.sm_anchor else 'off'}" if self.sm_anchor is not None else "")
            + (f", M-SM prior {self.sm_prior}" if self.sm_prior is not None else "")
            + (f", vp temperature {self.vp_temp:g}" if self.vp_temp is not None else "")
            + (f", M-SM information sets {'on' if self.sm_info_set else 'off'}"
               if self.sm_info_set is not None else "")
            + (f", M-SM root menus {self.sm_root}" if self.sm_root is not None else "")
            + (f", M-SM pipe {self.sm_pipe}" if self.sm_pipe is not None else "")
            + (f", M-SM oracle free {self.sm_oracle_free_ms:g} ms"
               if self.sm_oracle_free_ms is not None else "")
            + (f", M-SM oracle every {self.sm_oracle_ms:g} ms" if self.sm_oracle_ms is not None else "")
            + (f", M-SM skip done {'on' if self.sm_skip_done else 'off'}"
               if self.sm_skip_done is not None else "")
            + (f", M-SM trees {self.sm_trees}" if self.sm_trees is not None else "")
            + (f", M-SM async oracle {'on' if self.sm_async_oracle else 'off'}"
               if self.sm_async_oracle is not None else "")
            + (f", M-SM lanes {self.sm_lanes}" if self.sm_lanes is not None else "")
            + (f", M-SM vloss {self.sm_vloss:g}" if self.sm_vloss is not None else "")
            + (f", M-SM skip floors live {self.sm_skip_live:g}" if self.sm_skip_live is not None
               else "")
            + (f", M-SM skip floors still {self.sm_skip_still:g}" if self.sm_skip_still is not None
               else "")
            + (f", CTS belief {self.cts_belief}" if self.cts_belief is not None else "")
            + (f", SP belief {self.sp_belief}" if self.sp_belief is not None else "")
        )

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        for key in ("sm_root", "sm_pipe", "sm_oracle_free_ms", "sm_oracle_ms", "sm_skip_done",
                    "sm_trees", "sm_async_oracle", "sm_lanes", "sm_vloss", "sm_skip_live",
                    "sm_skip_still", "cts_belief", "sp_belief"):
            if out[key] is None:
                # Written only when named, so a run's settings from before it read the same.
                del out[key]
        out["oracle"] = self.oracle_label()
        out["priceCores"] = self.price_cores
        return out


#: The keys a condition is written with, and what each one parses.
CONDITION_KEYS = ("seconds", "threads", "cores", "clock", "oracle", "levels", "width_only",
                  "width", "selection",
                  "selection_seconds", "batch", "discount", "replace", "knockouts", "iterative",
                  "decided", "coracle", "ccache", "search", "sm_batch", "sm_k0", "sm_anchor",
                  "sm_prior", "vp_temp", "sm_is", "sm_root", "sm_pipe", "sm_oracle_free_ms",
                  "sm_oracle_ms", "sm_skip_done", "sm_trees", "sm_async_oracle", "sm_lanes",
                  "sm_vloss", "sm_skip_live", "sm_skip_still", "cts_belief", "sp_belief")


def _oracle(spec: str) -> int | None:
    if spec == "none":
        return None
    if spec == "sall":
        return ALL_ACTIONS
    if spec.startswith("s") and spec[1:].isdigit() and int(spec[1:]) > 0:
        return int(spec[1:])
    raise ValueError(f"oracle is s<W>, sall or none, not {spec!r}")


def _flag(spec: str) -> bool:
    if spec in ("1", "on", "true", "yes"):
        return True
    if spec in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"a switch is on or off, not {spec!r}")


def parse_condition(spec: str) -> Condition:
    """``name:key=value,key=value``. Every key left out is the human-play default
    (`Condition`'s, which reads `humanplay`'s), but for the threads on the count clock: 1,
    since a count-clock game is the same game at any number of threads (IKA-343) and one
    thread a game lets many games share the machine. ``levels=0`` is `deepen.MAX_LEVELS`
    unrecorded, as ``play_human --max-levels 0``.

        long:seconds=10
        g16:seconds=10,levels=16
        old:seconds=1,threads=1,oracle=none
        c10:seconds=10,clock=count
    """
    name, sep, rest = spec.partition(":")
    if not sep or not name or not rest:
        raise ValueError(f"a condition is name:key=value,..., not {spec!r}")
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"a condition's name is letters, digits, - and _, not {name!r}")
    got: dict[str, Any] = {}
    for item in rest.split(","):
        key, eq, value = item.partition("=")
        key = key.strip().replace("-", "_")
        if not eq or key not in CONDITION_KEYS:
            raise ValueError(f"unknown condition key in {item!r}; keys: {', '.join(CONDITION_KEYS)}")
        if key in got:
            raise ValueError(f"{key} given twice in {spec!r}")
        value = value.strip()
        if key == "seconds":
            got["seconds"] = float(value)
        elif key == "threads":
            got[key] = humanplay.thread_count(value)
        elif key == "cores":
            got[key] = int(value)
        elif key == "clock":
            if value not in humanplay.CLOCKS:
                raise ValueError(f"clock is one of {humanplay.CLOCKS}, not {value!r}")
            got["clock"] = value
        elif key == "oracle":
            got["oracle"] = _oracle(value)
        elif key == "levels":
            got["max_levels"] = int(value) or None
        elif key == "width":
            got[key] = int(value)
        elif key == "batch":
            if int(value) < 1:
                raise ValueError(f"batch is a count of cells, 1 or more, not {value!r}")
            got[key] = int(value)
        elif key == "decided":
            if not 0.0 <= float(value) < 0.25:
                raise ValueError(f"decided is a d(1 - d) threshold, 0 or more and under 0.25, not {value!r}")
            got[key] = float(value)
        elif key == "coracle":
            got["child_oracle"] = engine_deepen.ChildOracle.parse(value)
        elif key == "ccache":
            got["child_cache"] = _flag(value)
        elif key == "sm_anchor":
            got[key] = _flag(value)
        elif key == "sm_is":
            got["sm_info_set"] = _flag(value)
        elif key in ("sm_skip_done", "sm_async_oracle"):
            got[key] = _flag(value)
        elif key in ("sm_oracle_free_ms", "sm_oracle_ms"):
            if not (np.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f"{key} is a count of milliseconds, 0 or more, not {value!r}")
            got[key] = float(value)
        elif key == "sm_lanes":
            if not value.isdigit() or not 0 <= int(value) <= engine_deepen.SM_MAX_LANES:
                raise ValueError(f"sm_lanes is 0 to {engine_deepen.SM_MAX_LANES}, not {value!r}")
            got[key] = int(value)
        elif key == "sm_vloss":
            if not (np.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f"sm_vloss is a number, 0 or more, not {value!r}")
            got[key] = float(value)
        elif key in ("sm_skip_live", "sm_skip_still"):
            if not (np.isfinite(float(value)) and 0.0 <= float(value) <= 1.0):
                raise ValueError(f"{key} is a share, 0 to 1, not {value!r}")
            got[key] = float(value)
        elif key == "sm_trees":
            if not value.isdigit() or not 1 <= int(value) <= engine_deepen.SM_MAX_TREES:
                raise ValueError(f"sm_trees is 1 to {engine_deepen.SM_MAX_TREES}, not {value!r}")
            got[key] = int(value)
        elif key == "cts_belief":
            from .cts_belief import belief_config

            got[key] = belief_config(value).name  # refuses a belief it cannot read
        elif key == "sp_belief":
            from .ots_belief import sp_belief_config

            got[key] = sp_belief_config(value).name  # refuses a belief it cannot read
        elif key == "sm_pipe":
            if not value.isdigit() or int(value) not in engine_deepen.SM_PIPES:
                raise ValueError(f"sm_pipe is one of {engine_deepen.SM_PIPES}, not {value!r}")
            got[key] = int(value)
        elif key == "sm_root":
            if value not in engine_deepen.SM_ROOTS:
                raise ValueError(f"sm_root is one of {engine_deepen.SM_ROOTS}, not {value!r}")
            got[key] = value
        elif key == "sm_prior":
            if value not in engine_deepen.SM_PRIORS:
                raise ValueError(f"sm_prior is one of {engine_deepen.SM_PRIORS}, not {value!r}")
            got[key] = value
        elif key == "vp_temp":
            if not float(value) > 0.0 or not np.isfinite(float(value)):
                raise ValueError(f"vp_temp is a softmax temperature, above 0, not {value!r}")
            got[key] = float(value)
        elif key == "search":
            if value not in engine_deepen.SEARCHES:
                raise ValueError(f"search is one of {engine_deepen.SEARCHES}, not {value!r}")
            got[key] = value
        elif key in ("sm_batch", "sm_k0"):
            if int(value) < 1:
                raise ValueError(f"{key} is a count, 1 or more, not {value!r}")
            got[key] = int(value)
        elif key == "iterative":
            if not 0.0 < float(value) < 1.0:
                raise ValueError(f"iterative is a level's share, between 0 and 1, not {value!r}")
            got[key] = float(value)
        elif key == "discount" and value == "none":
            got[key] = None
        elif key == "discount":
            if not 0.0 < float(value) < 1.0:
                raise ValueError(f"discount is a factor a ply, between 0 and 1, not {value!r}")
            got[key] = float(value)
        elif key == "selection_seconds":
            got[key] = float(value)
        elif key == "selection":
            from .selection_deep import parse_reading

            parse_reading(value)  # refuses a reading it cannot parse, before a game starts
            got[key] = value
        else:
            got[key] = _flag(value)
    if "seconds" not in got:
        raise ValueError(f"a condition names its seconds a move: {spec!r}")
    if got.get("clock") == "count" and "threads" not in got:
        got["threads"] = 1
    condition = Condition(name=name, **got)
    if condition.seconds <= 0 or condition.threads < 1:
        raise ValueError(f"seconds must be > 0 and threads >= 1: {spec!r}")
    return condition


# ----------------------------------------------------------------------------- threads


#: The port's cell threads for every read, whatever the condition's threads (None: the
#: condition's). A node-time run's games do not depend on them (IKA-343), so a run fills
#: the machine's cores without more processes on the card (IKA-362, `--port-threads`).
PORT_THREADS: int | None = None


def spread_threads(reg: Any, threads: int) -> None:  # noqa: ANN401
    """`humanplay.use_threads` for a read: the port's cell threads for ``threads`` (or
    `PORT_THREADS` where it is set)."""
    del reg
    port = PORT_THREADS or threads
    if (engine_client.port_threads() or 1) != port:
        engine_client.set_port_threads(port)


# ----------------------------------------------------------------------------- the game


class SeatPerson(humanplay.Person):
    """The person's seat as an agent's: the selection from its own side of the solve.
    Everything else is answered by `TimedGame`."""

    kind = "agent"

    def __init__(self, entry: Any, side: int, rng: np.random.Generator) -> None:  # noqa: ANN401
        self.entry = entry
        self.side = side
        self.rng = rng

    def select(self, six, size, text):  # noqa: ANN001, ANN201, ARG002
        return humanplay.agent_pick(self.entry, self.side, six, size, self.rng)

    def choose(self, kind, legal, text):  # noqa: ANN001, ANN201, ARG002
        raise AssertionError("TimedGame answers the person's seat itself")


class TimedGame(humanplay.HumanGame):
    """`HumanGame` with an agent in the person's seat (the module's docstring)."""

    def __init__(
        self,
        *args: Any,  # noqa: ANN401
        seats: tuple[humanplay.Agent, humanplay.Agent],
        conditions: tuple[Condition, Condition],
        vpqs: tuple[Any, Any] = (None, None),
        adjudication: tuple[int, float] | None = None,
        transcript: bool = False,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(*args, **kwargs)
        #: `--transcript`: the port's account of each move turn's drawn outcome, by
        #: decision index (`_note_turn`); None: not asked for, nothing is done.
        self.turn_events: dict[int, dict[str, Any]] | None = {} if transcript else None
        #: `--transcript`: each seat's read of a move decision as a reader sees it
        #: (`read_summary`), by decision index and side.
        self.read_notes: dict[int, dict[int, dict[str, Any]]] | None = {} if transcript else None
        self.seats = seats
        self.conditions = conditions
        self.vpqs = vpqs
        #: Each side's own seat's leaf, by side: a mid-turn switch is scored with its
        #: chooser's (`HumanGame` holds the one agent's twice).
        self.leaves = (seats[0].evaluate, seats[1].evaluate)
        #: The person's seat's move this turn, read beside the agent's.
        self._answer: Any = None
        self._owed: Any = None
        self._context: Any = None
        #: Reads that gave no answer (no menu, an LP failure), by side: the person's seat
        #: then plays its first legal action, the agent's seat ends the game.
        self.fallbacks = [0, 0]
        #: IKA-423: each seat's last move read (`probe_of`), by side: what a probe keeps.
        self.reads: dict[int, dict[str, Any]] = {}
        #: IKA-384: ``(first turn, threshold)`` -- stop a game whose turn's two reads agree
        #: it is decided (`adjudicate`); None plays every game out.
        self.adjudication = adjudication
        #: Where the game was stopped, or None.
        self.adjudicated: dict[str, Any] | None = None
        #: AIVAT (`luck`): each seat's read of the current move decision as the action term
        #: needs it (`_aivat_read`), by side; filled only inside `luck.collecting`.
        self._aivat_reads: dict[int, dict[str, Any] | None] = {}

    def adjudicate(self, pos: Any) -> float | None:  # noqa: ANN401, ARG002
        """Side 0's result when the last turn's two reads (both seats, their values in side
        0's units) have a mean within ``threshold`` of a win or a loss, from turn
        ``first turn`` on: 1.0 or 0.0 by the side of one half. Measured on 3,118 recorded
        games (`records/IKA-384.md`): from turn 3 at 0.45 it stops 94% of games and
        1.6% of those on the wrong side."""
        if self.adjudication is None:
            return None
        first, threshold = self.adjudication
        moves = [r for r in self.clock if r["kind"] == "move" and "value0" in r]
        if len(moves) < 2 or moves[-1]["decision"] != moves[-2]["decision"]:
            return None
        last = moves[-2:]
        if last[0]["turn"] < first:
            return None
        value = (last[0]["value0"] + last[1]["value0"]) / 2.0
        if abs(value - 0.5) < threshold - 1e-12:
            return None
        self.adjudicated = {"turn": last[0]["turn"], "value": round(value, 5)}
        return 1.0 if value > 0.5 else 0.0

    def order(self) -> tuple[int, int]:
        """Which side reads first: `me` (the reads are independent; the order only has to
        be fixed)."""
        return self.me, 1 - self.me

    def _read(self, side: int, pos: Any, spreads: Any, shown: Any) -> Any:  # noqa: ANN401
        saved = (self.agent, self.me, self.you)
        condition = self.conditions[side]
        self.agent, self.me, self.you = self.seats[side], side, 1 - side
        spread_threads(self.reg, condition.threads)
        start = len(self.clock)
        decision = len(self.record.decisions)
        try:
            with self._vpq_of_seat(side):
                got = self._seat_move(pos, spreads, shown)
        finally:
            self.agent, self.me, self.you = saved
        if self.read_notes is not None and got is not None and self.last_read is not None:
            exact = self.last_read[6]
            weights = [1.0] if exact else [float(item.weight) for item in spreads[1 - side]]
            self.read_notes.setdefault(decision, {})[side] = read_summary(
                self.last_read, weights, got[0].to_choice()
            )
        for row in self.clock[start:]:
            row["side"] = side
            row["condition"] = condition.name
        if got is None:
            self.fallbacks[side] += 1
        elif self.last_read is not None:
            self.reads[side] = probe_of(self.last_read, [r for r in self.clock[start:]
                                                         if r["kind"] == "move"])
        if luck.active():
            # After the read's clock stopped: what the action term reads of it.
            began = time.perf_counter()
            self._aivat_reads[side] = None if got is None else self._aivat_read(got)
            luck.charge(time.perf_counter() - began)
        return got

    def _leaf_agent(self, side: int) -> humanplay.Agent:
        return self.seats[side]

    def _vpq_of_seat(self, side: int) -> Any:  # noqa: ANN401
        """Side ``side``'s VPQ arm bound for a block, or the process's where it has none."""
        model = self.vpqs[side]
        return vpq.using(model) if model is not None else contextlib.nullcontext()

    def _seat_move(self, pos: Any, spreads: Any, shown: Any) -> Any:  # noqa: ANN401
        """The read itself, with `self.me` the seat reading: the agent's of a person's game
        (`ctsmatch.CtsGame` reads under a closed sheet instead)."""
        return humanplay.HumanGame._agent_move(self, pos, spreads, shown)

    def _aivat_read(self, got: Any) -> dict[str, Any]:  # noqa: ANN401
        """One seat's read as `luck.saw_mixtures` takes it: its menu and mixture, the move
        it drew, and its root matrix in side 0's units over (side 0's menu x side 1's), or
        None when the read kept none (`SolvedMove.fill_root_q`)."""
        solved = self.last_solved
        assert self.last_read is not None and solved is not None
        mine, strategy = self.last_read[1], self.last_read[3]
        q = solved.fill_root_q()
        return {
            "menu": [a.to_choice() for a in mine],
            "p": np.asarray(strategy, dtype=np.float64),
            "drawn": got[0].to_choice(),
            "matrix": None if q is None else (
                [a.to_choice() for a in solved.ours], [b.to_choice() for b in solved.theirs], q),
        }

    def _agent_move(self, pos, spreads, recorded_shown, **_ponder):  # noqa: ANN001, ANN003, ANN202
        got: dict[int, Any] = {}
        self._aivat_reads = {}
        for side in self.order():
            got[side] = self._read(side, pos, spreads, recorded_shown)
        other = got[self.you]
        self._answer = None if other is None else other[0]
        if luck.active() and got[self.me] is not None:
            self._saw_mixtures(pos)
        return got[self.me]

    def _saw_mixtures(self, pos: Any) -> None:  # noqa: ANN401
        """The action term of this move decision (`luck.saw_mixtures`): side 0's mixture
        from seat 0's read, side 1's from seat 1's, Q from both reads' root matrices. A seat
        whose read gave no answer (it then plays its first legal action) leaves the decision
        uncorrected, which the read decides before any draw."""
        decision = len(self.record.decisions)
        reads = [self._aivat_reads.get(0), self._aivat_reads.get(1)]
        if reads[0] is None or reads[1] is None:
            luck.saw_mixtures(decision, pos.turn, [], [], [], [], ("", ""), [], status="fallback")
            return
        matrices = [r["matrix"] for r in reads if r["matrix"] is not None]
        luck.saw_mixtures(
            decision, pos.turn, reads[0]["menu"], reads[0]["p"], reads[1]["menu"], reads[1]["p"],
            (reads[0]["drawn"], reads[1]["drawn"]), matrices,
        )

    def _advance_turn(self, pos, chosen, hidden):  # noqa: ANN001, ANN202
        decision = len(self.record.decisions) - 1
        collecting = luck.active()
        if collecting:
            self.drawn_weights = None
        advanced = super()._advance_turn(pos, chosen, hidden)
        if collecting and self.drawn_weights is not None and self.drawn is not None:
            # After the draw: the turn's chance term, scored by the ledger's own leaf.
            index, is_branch = self.drawn
            luck.saw_turn(self.reg, pos, chosen, self.drawn_weights, index,
                          advanced if is_branch else None)
        if self.turn_events is not None:
            self._note_turn(decision, pos, chosen, advanced)
        return advanced

    def _note_turn(self, decision: int, pos: Any, chosen: Any, advanced: Any) -> None:  # noqa: ANN401
        """`--transcript`: what the drawn outcome of the turn did, as the port says it (its
        trace and the cut of it by action), asked for again by the outcome's index -- the
        game itself is not touched (the draw was made, and the game's rng is not read here).
        A turn that paused for a mid-turn switch has only the trace up to the pause; what
        the rest of it did is in the positions around it."""
        from .chance import ChanceConfig
        from .engine import turn as engine_turn

        if self.drawn is None:
            return
        index, is_branch = self.drawn
        answer = engine_turn(self.reg, pos, list(chosen), ChanceConfig.exact(), select=index, events=True)
        if is_branch:
            same = advanced is not None and answer.position is not None and (
                answer.position.to_json() == advanced.to_json()
            )
            self.turn_events[decision] = {
                "lines": list(answer.events), "acts": [[s, lbl] for s, lbl in answer.acts],
                "paused": False, "matched": bool(same),
            }
        elif answer.pause is not None:
            self.turn_events[decision] = {
                "lines": list(answer.pause.events),
                "acts": [[s, lbl] for s, lbl in answer.pause.acts],
                "paused": True, "matched": True,
            }

    def _replacement_mixture(self, pos, options, side, shown, leads):  # noqa: ANN001, ANN202
        with self._vpq_of_seat(side):
            return super()._replacement_mixture(pos, options, side, shown, leads)

    def _replacement(self, pos, owed, seen, shown, leads, recorded_shown):  # noqa: ANN001, ANN202
        self._owed = owed
        self._context = (shown, leads)
        return super()._replacement(pos, owed, seen, shown, leads, recorded_shown)

    def _ask(self, kind, legal, pos, seen):  # noqa: ANN001, ANN202, ARG002
        if kind == "move":
            choice = self._answer if self._answer is not None else legal[0]
            names = [a.to_choice() for a in legal]
            if choice.to_choice() not in names:
                self.fallbacks[self.you] += 1
                choice = legal[0]
            else:
                choice = legal[names.index(choice.to_choice())]
        elif kind == "replacement":
            started = time.perf_counter()
            options = humanplay.replacement_options(self.reg, pos, self._owed)
            shown, leads = self._context
            policy, _model, _value = self._replacement_mixture(pos, options, self.you, shown, leads)
            choice = options[self.you][_sample_index(self.rng, np.array(policy))]
            self.clock.append({
                "decision": len(self.record.decisions), "turn": pos.turn, "kind": "replacement",
                "seconds": round(time.perf_counter() - started, 4), "options": len(legal),
                "side": self.you,
            })
        else:
            raise AssertionError(f"TimedGame answers {kind!r} itself")
        self.inputs.append(choice.to_choice())
        return choice

    def _self_switch(self, pause, hidden):  # noqa: ANN001, ANN202
        """Either side's mid-turn switch, as the agent chooses its own: on the chooser's
        seat's leaf (`self.leaves`), objective and VPQ."""
        from . import engine

        probe = engine.alternatives_encoded(self.reg, pause, want=[])
        chooser = probe.chooser
        if chooser is None or not probe.options:
            return None
        started = time.perf_counter()
        with self._vpq_of_seat(chooser):
            got = _do_self_switch_node(
                self.reg, pause, self.record, self.leaves, self.seats[chooser].objective,
                hidden=hidden,
            )
        self.clock.append({
            "decision": len(self.record.decisions) - 1, "turn": pause.position.turn,
            "kind": "selfswitch", "seconds": round(time.perf_counter() - started, 4),
            "side": chooser,
        })
        return got


# ----------------------------------------------------------------------------- a pair


@dataclass
class Match:
    """What every game of a run shares."""

    reg: Any  # noqa: ANN401
    evaluate: Any  # noqa: ANN401
    leaf_name: str
    rank_fill: str
    bench_drop: str
    tested: Condition
    other: Condition
    seed: int
    max_turns: int
    halt: Any = None  # noqa: ANN401
    #: IKA-384: ``(first turn, threshold)`` of `TimedGame.adjudicate`; None: every game is
    #: played to its end.
    adjudication: tuple[int, float] | None = None
    #: A game's account for a reader (`transcript_of`, `--transcript`): each game line
    #: from `play_pair` then carries it under ``transcript``. Off: the game is played and
    #: written as it always was.
    transcript: bool = False
    #: Menus ranked by the leaf (the human-play agent's); False only for cheap tests.
    rank_by_leaf: bool = True
    loc: Any = None  # noqa: ANN401
    #: Extra fields written into every game line (the pool, the Q).
    stamp: dict[str, Any] = field(default_factory=dict)
    #: IKA-398: the other condition's own leaf, in place of ``evaluate`` (None: both
    #: conditions read ``evaluate``, as every run before it). Each condition's moves,
    #: replacements, mid-turn switches and selection solve read its leaf only.
    other_evaluate: Any = None  # noqa: ANN401
    other_leaf_name: str | None = None
    #: Per-condition VPQ models for VPQ-vs-VPQ matches (`--other-vpq-model`); when None,
    #: both conditions read whatever `vpq.install` bound globally.
    tested_vpq: Any = None  # noqa: ANN401
    other_vpq: Any = None  # noqa: ANN401
    #: AIVAT (`luck`, Phase 2-B): each game played inside `luck.collecting`, its line
    #: carrying the terms under ``aivat``. ``aivat_evaluate`` is the reference leaf: a
    #: client of its own (so the arms' leaves count no extra call), the same in every game
    #: and seat. Off: the games are played and written as they always were.
    aivat: bool = False
    aivat_evaluate: Any = None  # noqa: ANN401
    aivat_name: str | None = None
    #: Each line's ``aivat`` also carries the per-decision rows (``stages``, ``actions``).
    aivat_detail: bool = False
    #: Closed team sheet (``--cts``, `ctsmatch.CtsSettings`): each seat sees only the other's
    #: six species and reads it through its own belief. None: the open sheet.
    cts: Any = None  # noqa: ANN401

    def leaf_of(self, condition: Condition) -> tuple[Any, str]:
        """The leaf a condition reads and its name."""
        if self.other_evaluate is not None and condition is self.other:
            return self.other_evaluate, self.other_leaf_name or self.leaf_name
        return self.evaluate, self.leaf_name

    def vpq_of(self, condition: Condition) -> Any:  # noqa: ANN401
        """The VPQ arm a condition reads, or None to use the process-global one."""
        if self.other_vpq is not None and condition is self.other:
            return self.other_vpq
        return self.tested_vpq

    def solve_key(self, condition: Condition) -> tuple[str | None, bool]:
        """What a condition's selection solve depends on: its reading and whether it has a
        leaf or VPQ of its own. Conditions with the same key share one solve."""
        return condition.selection, (
            condition is self.other
            and (self.other_evaluate is not None or self.other_vpq is not None)
        )

    def agent(self, condition: Condition) -> humanplay.Agent:
        evaluate, leaf_name = self.leaf_of(condition)
        return humanplay.Agent(
            reg=self.reg, evaluate=evaluate, name=leaf_name,
            seconds=condition.seconds, cores=condition.price_cores, clock=condition.clock,
            rank_fill=self.rank_fill, rank_by_leaf=self.rank_by_leaf, bench_drop=self.bench_drop,
            width_only=condition.width_only, width=condition.width,
            selection_reading=condition.selection,
            # A board reads the stages a reading names, on the count clock (no seconds).
            selection_seconds=condition.selection_seconds, max_levels=condition.max_levels,
            oracle=condition.oracle, halt=self.halt,
            # Off, as a person's game plays by default (the module's docstring).
            ponder=False, ponder_seconds=humanplay.PLAY_PONDER_SECONDS,
            batch=condition.batch, discount=condition.discount,
            replace=condition.replace, knockouts=condition.knockouts, iterative=condition.iterative,
            decided=condition.decided, child_oracle=condition.child_oracle,
            child_cache=condition.child_cache, search=condition.search,
            sm_batch=condition.sm_batch, sm_k0=condition.sm_k0, sm_anchor=condition.sm_anchor,
            sm_prior=condition.sm_prior, sm_vp_temp=condition.vp_temp,
            sm_info_set=condition.sm_info_set, sm_root=condition.sm_root,
            sm_pipe=condition.sm_pipe, sm_oracle_free_ms=condition.sm_oracle_free_ms,
            sm_oracle_ms=condition.sm_oracle_ms, sm_skip_done=condition.sm_skip_done,
            sm_trees=condition.sm_trees, sm_async_oracle=condition.sm_async_oracle,
            sm_lanes=condition.sm_lanes, sm_vloss=condition.sm_vloss,
            sm_skip_live=condition.sm_skip_live, sm_skip_still=condition.sm_skip_still,
        )


def probe_of(last: tuple[Any, ...], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """IKA-423: what one seat's read of a move decision says, for a start's selection: the
    move its answer plays most (`SideAction.to_choice`; the first of equals), that move's
    probability, the menu's size, the answer's value in side 0's units and the stage it came
    from (the last stage of a staged read; None since IKA-464 removed the ladder, the one read
    with stages)."""
    me, mine, _other, strategy, _model, staged = last[:6]
    x = np.asarray(strategy, dtype=np.float64)
    top = int(np.argmax(x))
    row = rows[-1] if rows else {}
    rungs = None if staged is None else staged.to_json().get("rungs")
    return {
        "side": me, "top": mine[top].to_choice(), "topP": round(float(x[top]), 5),
        "menu": [a.to_choice() for a in mine], "p": [round(float(v), 6) for v in x],
        "value0": row.get("value0"), "stage": rungs[-1].get("stage") if rungs else None,
    }


def play_pair(match: Match, pair: int, teams: tuple[Any, Any],  # noqa: ANN401
              games: tuple[int, ...] = (0, 1), *, start: humanplay.GameStart | None = None,
              probe: bool = False) -> list[dict[str, Any]]:
    """The two games of ``pair`` on ``teams`` (side 0's, side 1's): the tested condition on
    side 0, then on side 1. Returns their lines (`game_line`). ``games`` names the ones to
    play (``(0,)``: one showcase game; the selection is solved once either way).

    ``start`` (IKA-423) begins both games at a recorded position (`humanplay.GameStart`; no
    selection is solved: the position is where the pair begins, and the two games differ only
    in which seat reads under which condition). With ``probe`` each game stops after its first
    move decision and its line carries both seats' reads (`probe_of`) under ``probe``: the
    two games together are the four reads (each condition on each seat) that choose a start."""
    if probe and start is None:
        raise ValueError("a probe reads a start's first move: it needs a start")
    if match.aivat and match.aivat_evaluate is None:
        raise ValueError("AIVAT scores the chance term with a reference leaf: aivat_evaluate")
    if match.cts is not None:
        if start is not None or probe:
            raise ValueError("a closed-sheet game begins at team preview: no start or probe")
        from . import ctsmatch

        return ctsmatch.play_pair(match, pair, teams, games)
    reg = match.reg
    started = time.perf_counter()
    # The selection of each condition (IKA-392): one solve per reading, however many sides
    # play from it. Both conditions on the same one (every run before it): the one solve,
    # one belief, exactly as they always were.
    reports: dict[Any, list[Any]] = {}
    entries: dict[Any, Any] = {}
    # Two readings of the pair read a cell once (IKA-416: a reading's first stages are often
    # another's whole). A cell is named by its leaf, so two leaves never share one.
    memo: dict = {}
    memos: dict[Any, selection_deep.MemoReader] = {}
    for condition in (match.tested, match.other):
        key = match.solve_key(condition)
        evaluate, leaf_name = match.leaf_of(condition)
        if key not in entries and start is not None:
            reports[key], entries[key] = [], None
        elif key not in entries:
            reports[key] = []
            vp_model = match.vpq_of(condition)
            if condition.selection is not None:
                own_leaf = condition is match.other and (
                    match.other_evaluate is not None or match.other_vpq is not None
                )
                if selection_deep.READER is not None and own_leaf:
                    # Phase S3: the reader's workers read the tested condition's leaf; a cell of
                    # the other's own leaf read there would be priced by the wrong one.
                    raise ValueError(
                        "selection_deep.READER reads the tested condition's leaf: the other "
                        "condition's selection reads its own leaf (IKA-398) and cannot share it")
                memo_tag = f"{leaf_name}|vpq:{id(vp_model)}" if vp_model is not None else leaf_name
                memos[key] = selection_deep.MemoReader(
                    selection_deep.READER or selection_deep.SerialReader(
                        reg, evaluate, rank_fill=match.rank_fill, rank_by_leaf=match.rank_by_leaf),
                    memo, tag=memo_tag)
            vp_ctx = vpq.using(vp_model) if vp_model is not None else contextlib.nullcontext()
            with vp_ctx:
                entries[key] = (
                    humanplay.solve_entry(reg, teams, evaluate, leaf_name,
                                          reading=condition.selection,
                                          seconds=condition.selection_seconds,
                                          reader=memos.get(key),
                                          report=reports[key])
                    if evaluate is not None else None
                )
    if selection_deep.READER is not None and hasattr(selection_deep.READER, "release"):
        selection_deep.READER.release()
    selection_seconds = time.perf_counter() - started
    split = match.solve_key(match.tested) != match.solve_key(match.other)
    selection_info = {
        condition.name: {
            "reading": condition.selection, "cells": reports[match.solve_key(condition)][0].cells,
            "seconds": round(reports[match.solve_key(condition)][0].seconds, 2),
            "value": round(reports[match.solve_key(condition)][0].value, 5),
            "leafValue": round(reports[match.solve_key(condition)][0].leaf_value, 5),
            "completed": reports[match.solve_key(condition)][0].completed,
            "memoHits": memos[match.solve_key(condition)].hits,
        }
        for condition in (match.tested, match.other)
        if reports.get(match.solve_key(condition))
    }
    agent_side = pair % 2
    lines = []
    for game in games:
        tested_side = game
        conditions = (
            (match.tested, match.other) if tested_side == 0 else (match.other, match.tested)
        )
        seats = (match.agent(conditions[0]), match.agent(conditions[1]))
        you = 1 - agent_side
        seat_entries = [entries[match.solve_key(c)] for c in conditions]
        entry = seat_entries[agent_side]
        person = SeatPerson(seat_entries[you], you,
                            np.random.default_rng([match.seed, pair, 1, you]))
        priors = None
        if split and entry is not None:
            # Each seat's belief about a side's four is its own solve's mixture for that
            # side: the belief about side s is held by seat 1 - s (`HumanGame` reads
            # `bench_prior[s]` for the seat opposite it).
            species = ([x.species for x in teams[0].sets], [x.species for x in teams[1].sets])
            priors = tuple(
                humanplay.BenchPrior.of(seat_entries[1 - side], side, species[side],
                                        epsilon=humanplay.BELIEF_EPSILON, temperature=1.0)
                for side in (0, 1)
            )

        seat_vpqs = (match.vpq_of(conditions[0]), match.vpq_of(conditions[1]))

        def make_game(
            *args: Any, seats=seats, conditions=conditions, vpqs=seat_vpqs, **kwargs: Any,  # noqa: ANN401
        ) -> TimedGame:
            return TimedGame(*args, seats=seats, conditions=conditions, vpqs=vpqs,
                             adjudication=match.adjudication, transcript=match.transcript,
                             **kwargs)

        began = time.perf_counter()
        ledgering = (luck.collecting(match.aivat_evaluate, match.aivat_name or "reference")
                     if match.aivat else contextlib.nullcontext())
        with ledgering as ledger:
            payload, clock, played = humanplay.play(
                seats[agent_side], person, teams, agent_side=agent_side, seed=match.seed,
                game_index=pair, max_turns=match.max_turns, loc=match.loc, entry=entry,
                make_game=make_game, priors=priors, start=start, probe=probe,
            )
        line = game_line(
            match, pair, game, teams, conditions, tested_side, payload, clock, played,
            seconds=time.perf_counter() - began, selection_seconds=selection_seconds,
            selection=selection_info or None,
        )
        if ledger is not None:
            line["aivat"] = ledger.to_json(detail=match.aivat_detail)
        if start is not None:
            line["start"] = start.name
        if probe:
            line["probe"] = {str(side): read for side, read in sorted(played.reads.items())}
        if match.transcript:
            line["transcript"] = transcript_of(payload, played)
            line["transcript"]["teamNames"] = [teams[0].name, teams[1].name]
        lines.append(line)
        del played
    return lines


def game_line(
    match: Match, pair: int, game: int, teams: tuple[Any, Any],
    conditions: tuple[Condition, Condition], tested_side: int, payload: dict[str, Any],
    clock: dict[str, Any], played: TimedGame, *, seconds: float, selection_seconds: float,
    selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    outcome = payload["outcome"]
    score = None if outcome is None else (outcome if tested_side == 0 else 1.0 - outcome)
    rows = clock["decisions"]
    return {
        "pair": pair,
        "game": game,
        "seed": match.seed,
        "teams": [teams[0].id, teams[1].id],
        "picks": payload["picks"],
        "conditions": [conditions[0].name, conditions[1].name],
        "tested": match.tested.name,
        "testedSide": tested_side,
        "agentSide": played.me,
        "outcome": outcome,
        "testedScore": score,
        "turns": payload["turns"],
        "endReason": payload["endReason"],
        "seconds": round(seconds, 3),
        "selectionSeconds": round(selection_seconds, 3),
        **({"selection": selection} if selection else {}),
        "fallbacks": list(played.fallbacks),
        **({"adjudicated": played.adjudicated} if played.adjudicated is not None else {}),
        "memoryStops": sum(1 for r in rows if r.get("memoryStop")),
        "unmodelled": len(payload.get("unmodelled") or []),
        "moves": [r for r in rows if r["kind"] == "move"],
        "others": [r for r in rows if r["kind"] != "move"],
        **match.stamp,
    }


def _top_mixture(actions: Sequence[str], policy: Sequence[float], top: int = 4) -> list[list[Any]]:
    """The heaviest rows of an equilibrium mixture: ``[choice, weight]``, at least 0.1%."""
    ranked = sorted(zip(actions, policy, strict=True), key=lambda pair: -pair[1])
    return [[a, round(float(w), 4)] for a, w in ranked[:top] if w >= 0.001]


#: Rows of a mixture a read summary keeps (the heaviest, at least 1%): the rest is one sum.
SUMMARY_ROWS = 8
SUMMARY_HARD = 3
#: A move is one the mixture plays (in its support) from this probability up (`read_summary`,
#: and what `tools/game_page.py` counts with).
SUPPORT_MIN = 0.005


def _mixture_top(choices: Sequence[str], p: np.ndarray, keep: int) -> tuple[list[list[Any]], list[Any]]:
    order = np.argsort(-p, kind="stable")
    shown = [int(i) for i in order[:keep] if p[i] >= 0.01]
    rest = [int(len(p) - len(shown)), round(float(1.0 - sum(p[i] for i in shown)), 4)]
    return [[choices[i], round(float(p[i]), 4)] for i in shown], rest


def _played(choices: Sequence[str], p: np.ndarray) -> list[list[Any]]:
    """The moves a mixture plays -- its support at `SUPPORT_MIN` -- with their probabilities."""
    order = np.argsort(-p, kind="stable")
    return [[choices[i], round(float(p[i]), 5)] for i in order if p[i] >= SUPPORT_MIN]


def read_summary(last: tuple[Any, ...], weights: Sequence[float], chosen: str) -> dict[str, Any]:
    """One seat's read of a move decision as a reader sees it (`--transcript`, and the page of
    a generated game read again, `tools/reread.py`): its mixture over its menu (the heaviest
    rows, and the sum of the rest), where the move it drew stands, the other side's mixture it
    modelled (weighted over the completions of the hidden bench), and -- when the read hands
    over the matrices at the prices in hand (``kept``: ``prices`` a completion, and ``value``
    and ``replies`` where it has them) -- the opponent's moves that took most from it against
    its own mixture, and the one that took most against the move drawn. Values are in the
    read: the seat's own win rate by the matrices' cells. Not the game's real value.

    `tools/reread.py` hands over the depth-1 node's matrices it solved again. The time match's
    reads hand over none since IKA-464 removed the ladder (`HumanGame.last_read`'s sixth place
    is None), so a transcript of a time match carries the mixtures only."""
    me, mine, other, strategy, model, kept = last[:6]
    x = np.asarray(strategy, dtype=np.float64)
    mine_names = [a.to_choice() for a in mine]
    other_names = [a.to_choice() for a in other]
    rows, rows_rest = _mixture_top(mine_names, x, SUMMARY_ROWS)
    y = np.asarray(model, dtype=np.float64)
    opp, opp_rest = _mixture_top(other_names, y, SUMMARY_ROWS)
    order = np.argsort(-x, kind="stable")
    index = mine_names.index(chosen) if chosen in mine_names else None
    out: dict[str, Any] = {
        "menu": [len(mine_names), len(other_names)],
        "rows": rows, "rowsRest": rows_rest, "chosen": chosen,
        "chosenP": None if index is None else round(float(x[index]), 4),
        "chosenRank": None if index is None else int(np.where(order == index)[0][0]) + 1,
        "opp": opp, "oppRest": opp_rest, "hard": None, "hardChosen": None,
        # The whole mixtures, in menu order: the page counts the moves it plays from them (the
        # support), whatever threshold it names.
        "p": [round(float(v), 5) for v in x], "q": [round(float(v), 5) for v in y],
        # Every move each mixture plays (probability at least SUPPORT_MIN), heaviest first.
        "supp": _played(mine_names, x), "oppSupp": _played(other_names, y),
    }
    prices = getattr(kept, "prices", None)
    if prices:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        offset = 0.0 if me == 0 else 1.0  # the matrices are side 0's, negated and turned for side 1
        shape = (len(mine_names), len(other_names))
        if all(np.asarray(p).shape == shape for p in prices) and len(prices) == len(w):
            by_col = offset + sum(wk * (x @ np.asarray(p)) for wk, p in zip(w, prices, strict=True))
            worst = np.argsort(by_col, kind="stable")[:SUMMARY_HARD]
            out["hard"] = [[other_names[j], round(float(by_col[j]), 6)] for j in worst]
            # What the read guarantees: each completion of the hidden bench has its own hardest
            # column (the opponent knows its own bench), weighted. `hard` above is by column over
            # all completions at once (the same move whatever its bench), which is never lower.
            exact = float(offset + sum(
                wk * float((x @ np.asarray(p)).min()) for wk, p in zip(w, prices, strict=True)))
            out["guarantee"] = round(exact, 6)
            # Against the read's own value for the answer (the same thing, in the seat's units):
            # the record's check that the matrices kept are the ones the answer was solved on.
            if hasattr(kept, "value"):
                out["guaranteeGap"] = abs(exact - (offset + float(kept.value)))
            replies = getattr(kept, "replies", None)
            if replies is not None and len(replies) == len(w):
                # The read's own value from the matrices: the seat's win rate at its answer.
                out["eq"] = round(float(offset + sum(
                    wk * float(x @ np.asarray(p) @ np.asarray(r))
                    for wk, p, r in zip(w, prices, replies, strict=True))), 6)
            if index is not None:
                against = offset + sum(wk * np.asarray(p)[index] for wk, p in zip(w, prices, strict=True))
                j = int(np.argmin(against))
                out["hardChosen"] = [other_names[j], round(float(against[j]), 6)]
                # Among the moves the other side plays in this read (its mixture at least
                # SUPPORT_MIN): the one that is hardest for the drawn move and the one it does best
                # against (the seat's own win rate, weighted over the completions).
                played = [k for k in range(len(other_names)) if y[k] >= SUPPORT_MIN] or list(
                    range(len(other_names))
                )
                low = min(played, key=lambda k: against[k])
                high = max(played, key=lambda k: against[k])
                # The drawn move's value against every column of the other side's menu, in menu
                # order (the page reads the value of the move the other side really played from
                # it), and against the other side's modelled mixture.
                out["cols"] = other_names
                out["vs"] = [round(float(v), 6) for v in against]
                replies = getattr(kept, "replies", None)
                if replies is not None and len(replies) == len(w):
                    out["chosenEv"] = round(float(offset + sum(
                        wk * float(np.asarray(p)[index] @ np.asarray(r))
                        for wk, p, r in zip(w, prices, replies, strict=True))), 6)
                out["hardIn"] = [other_names[low], round(float(against[low]), 6)]
                out["bestIn"] = [other_names[high], round(float(against[high]), 6)]
    return out


def transcript_of(payload: dict[str, Any], played: TimedGame) -> dict[str, Any]:
    """A game as `tools/show_game.py --transcript` reads it (`time_match --transcript`).

    Per decision the position it was made in (`Position.to_json`), the two choices as
    `SideAction.to_choice` writes them, the read's value in side 0's units and the heaviest
    rows of each side's mixture; per move decision, the port's account of the outcome the
    game drew (`TimedGame._note_turn`: its trace and where each action's part begins);
    the position the game stopped at. Nothing here is read back by a game. What the line
    does not carry is not made up: a turn that paused has the trace up to the pause only.
    The two reads of a move decision (each seat's value and clock) are the
    game line's ``moves`` rows, which the reader takes from there by ``decision``.
    """
    decisions = []
    for index, d in enumerate(payload["decisions"]):
        decisions.append({
            "kind": d["kind"], "turn": d["turn"], "position": d["position"],
            "ownChosen": d.get("ownChosen"), "foeChosen": d.get("foeChosen"),
            "value": d.get("searchValue"), "shown": d.get("shown"),
            "own": _top_mixture(d["ownActions"], d["ownPolicy"]),
            "foe": _top_mixture(d["foeActions"], d["foePolicy"]),
            "events": (played.turn_events or {}).get(index),
            "reads": {str(s): r for s, r in ((played.read_notes or {}).get(index) or {}).items()},
        })
    return {
        "version": 1,
        "ownSix": payload["ownSix"], "foeSix": payload["foeSix"],
        "ownPick": payload["ownPick"], "foePick": payload["foePick"],
        "ownTeam": payload["ownTeam"], "foeTeam": payload["foeTeam"],
        "decisions": decisions,
        "finalPosition": payload.get("finalPosition"),
    }


# ----------------------------------------------------------------------------- reading a run


def pair_scores(lines: Sequence[dict[str, Any]]) -> tuple[dict[int, float], dict[int, str]]:
    """The tested condition's score of each complete pair (both games in), and the pairs
    left out of it with why: a game with no winner (the turn cap) is nobody's win, and a
    pair holding one is not scored rather than scored as a loss for either side."""
    games: dict[int, dict[int, dict[str, Any]]] = {}
    for line in lines:
        games.setdefault(int(line["pair"]), {})[int(line["game"])] = line
    scores: dict[int, float] = {}
    left: dict[int, str] = {}
    for pair, both in games.items():
        if len(both) < 2:
            continue
        got = [both[g]["testedScore"] for g in (0, 1)]
        if any(s is None for s in got):
            left[pair] = "no winner in " + ", ".join(
                f"game {g} ({both[g]['endReason']})" for g in (0, 1) if got[g] is None)
            continue
        scores[pair] = (float(got[0] > 0.5) + float(got[1] > 0.5)) / 2.0
    return scores, left


def corrected_pair_scores(
    lines: Sequence[dict[str, Any]],
) -> tuple[dict[int, CorrectedPair], dict[int, str]]:
    """`pair_scores` with the AIVAT terms (``--aivat``): each complete pair raw and
    corrected (`sprt.corrected_pair`: a seat's ``won - sigma (C + A)``, sigma +1 where the
    tested condition sat on side 0; never clamped), and the pairs left out as `pair_scores`
    leaves them. A line without its ``aivat`` block stops the reading."""
    games: dict[int, dict[int, dict[str, Any]]] = {}
    for line in lines:
        games.setdefault(int(line["pair"]), {})[int(line["game"])] = line
    out: dict[int, CorrectedPair] = {}
    left: dict[int, str] = {}
    for pair, both in games.items():
        if len(both) < 2:
            continue
        got = [both[g]["testedScore"] for g in (0, 1)]
        if any(s is None for s in got):
            left[pair] = "no winner in " + ", ".join(
                f"game {g} ({both[g]['endReason']})" for g in (0, 1) if got[g] is None)
            continue
        seats: dict[int, tuple[float, dict[str, Any]]] = {}
        for g in (0, 1):
            block = both[g].get("aivat")
            if block is None:
                raise ValueError(f"pair {pair} game {g}: no `aivat` block -- was it run with --aivat?")
            seats[int(both[g]["testedSide"])] = (float(got[g] > 0.5), block)
        if sorted(seats) != [0, 1]:
            raise ValueError(f"pair {pair}: the tested condition did not sit on both sides")
        out[pair] = corrected_pair(pair, seats)
    return out, left


def prefix(scores: dict[int, float], left: dict[int, str], start: int = 0) -> list[float]:
    """The scores of the pairs from ``start`` on, up to the first one not yet finished --
    the order they were handed out, so a pair that takes longer is not left behind."""
    out = []
    pair = start
    while pair in scores or pair in left:
        if pair in scores:
            out.append(scores[pair])
        pair += 1
    return out


def elo_interval(scores: Sequence[float], z: float = 1.96) -> dict[str, Any]:
    """The tested condition's Elo from its pair scores, with a normal interval on the pair
    mean (the pair is the independent unit, `sprt`)."""
    n = len(scores)
    if not n:
        return {"pairs": 0}
    x = np.asarray(scores, dtype=np.float64)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    lo, hi = mean - z * se, mean + z * se
    return {
        "pairs": n,
        "score": round(mean, 4),
        "elo": round(elo_of(mean), 1),
        "low": round(elo_of(min(max(lo, 1e-9), 1 - 1e-9)), 1) if n > 1 else None,
        "high": round(elo_of(min(max(hi, 1e-9), 1 - 1e-9)), 1) if n > 1 else None,
        "counts": [int((x == v).sum()) for v in (0.0, 0.5, 1.0)],
    }


def _quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    x = np.asarray(values, dtype=np.float64)
    return {
        "n": len(x),
        "mean": round(float(x.mean()), 4),
        "p10": round(float(np.quantile(x, 0.1)), 4),
        "p50": round(float(np.quantile(x, 0.5)), 4),
        "p90": round(float(np.quantile(x, 0.9)), 4),
        "max": round(float(x.max()), 4),
    }


#: M-SM's counts a condition's profile gives quantiles of (`move_profile`).
SM_PROFILE_KEYS = ("batches", "sims", "leafEvals", "expansions", "leafRequests", "expandRequests")


def move_profile(lines: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    """What a condition's moves were: seconds against the budget, width, the depth-1
    node's cells, and the deepening's steps, depth and cells."""
    rows = [r for line in lines for r in line["moves"] if r.get("condition") == name]
    deep = [r.get("deepened") or {} for r in rows]
    widths: dict[int, int] = {}
    for r in rows:
        widths[r["width"]] = widths.get(r["width"], 0) + 1
    depths: dict[int, int] = {}
    for d in deep:
        depths[d.get("depth", 1)] = depths.get(d.get("depth", 1), 0) + 1
    stops: dict[str, int] = {}
    for d in deep:
        if "stop" in d:
            stops[d["stop"]] = stops.get(d["stop"], 0) + 1
    return {
        "moves": len(rows),
        "seconds": _quantiles([r["seconds"] for r in rows]),
        "ratio": _quantiles([r["ratio"] for r in rows if r.get("ratio") is not None]),
        "menuSeconds": _quantiles([r["menuSeconds"] for r in rows]),
        "width": dict(sorted(widths.items())),
        "nodeCells": _quantiles([r["nodeCells"] for r in rows]),
        "steps": _quantiles([d.get("expanded", 0) for d in deep]),
        "depth": dict(sorted(depths.items())),
        "deepCells": _quantiles([d.get("cells", 0) for d in deep]),
        "probed": _quantiles([d.get("probed", 0) for d in deep]),
        "guarded": sum(d.get("guarded", 0) for d in deep),
        "stops": stops,
        "memoryStops": sum(1 for r in rows if r.get("memoryStop")),
        # M-SM's counts a move (`humanplay.sm_counts`), where the condition read by M-SM.
        **({"sm": {k: _quantiles([s.get(k, 0) for s in sm]) for k in SM_PROFILE_KEYS}}
           if (sm := [r["sm"] for r in rows if r.get("sm")]) else {}),
    }


__all__ = [
    "CONDITION_KEYS",
    "Condition",
    "Match",
    "SeatPerson",
    "TimedGame",
    "corrected_pair_scores",
    "elo_interval",
    "game_line",
    "move_profile",
    "pair_scores",
    "parse_condition",
    "play_pair",
    "prefix",
    "spread_threads",
]
