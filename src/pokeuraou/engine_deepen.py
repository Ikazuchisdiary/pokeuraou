"""IKA-464: a move's best-first deepening, read in the port (`rust/src/deepen.rs`).

The only deepening there is (IKA-464 stage A3 removed Python's). The port holds the read:
`deepenStart` takes the `beliefNode` request of the root (`beliefnode.node_request`) with the
deepening's settings, `deepenRun` steps it for a slice of wall time or of counted cells,
`deepenEnd` lets it go. This module runs the slices, reads the move's budget between them
(a `deepen.SearchBudget`: `WallBudget`, `CountedBudget` read with `deepen._Meter`,
`SimBudget`, `EndlessBudget`), reports each slice to a `progress` callback as a
`deepen.Step`, and returns what `search.belief_solve` returns for a side that is not deepened.

The children's menus are each side's `CHILD_WIDTH` best by the Q (the root's `q-nocover`
without the cover), not `narrow`'s damage order: the port has no `narrow`. So the Q must be
the inference server's (`qrank.RemoteQ`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from . import engine, engine_client, engine_lp
from .actions import MoveAction, PassAction, SideAction, SwitchAction
from .chance import ChanceConfig
from .deepen import (
    ENDLESS,
    Cost,
    CountedBudget,
    Deepened,
    EndlessBudget,
    Root,
    SearchBudget,
    SimBudget,
    Step,
    WallBudget,
    _lost_options,
    _Meter,
    from_legacy,
)
from .equilibrium import BayesianEquilibrium
from .position import Position
from .regulation import Regulation


@dataclass(frozen=True)
class ChildOracle:
    """H2's eager child oracle (`deepen.rs`' ``childOracle``): a refined cell's child starts
    from each side's ``base`` best by the Q; up to ``rounds`` times, the actions the Q ranks
    ``base`` to ``pool`` are probed against the other side's support, and the row and the
    column that gain more than ``tol`` join the child. The Q's one ranking serves both (no
    request more); the read counts every cell it evaluated, probes included, each once.

    Written ``base:pool:rounds[:tol]`` (``6:12:1``, ``6:16:1:0.002``); ``off`` is False, the
    oracle turned off whatever `CHILD_ORACLE` says (None, a setting left out, reads it).
    """

    base: int
    pool: int
    rounds: int = 1
    tol: float = 1e-3

    def __post_init__(self) -> None:
        if self.base < 1 or self.pool < self.base or self.rounds < 1 or not self.tol >= 0.0:
            raise ValueError(
                "a child oracle wants base >= 1, pool >= base, rounds >= 1 and tol >= 0, not "
                f"{self.base}:{self.pool}:{self.rounds}:{self.tol}")

    @classmethod
    def parse(cls, spec: str) -> ChildOracle | Literal[False]:
        """``base:pool:rounds[:tol]``, or ``off`` (False: off, not left out)."""
        if spec.strip() == "off":
            return False
        parts = spec.strip().split(":")
        if len(parts) not in (3, 4):
            raise ValueError(f"a child oracle is base:pool:rounds[:tol] or off, not {spec!r}")
        try:
            base, pool, rounds = (int(p) for p in parts[:3])
            tol = float(parts[3]) if len(parts) == 4 else 1e-3
        except ValueError as e:
            raise ValueError(f"a child oracle is base:pool:rounds[:tol] or off, not {spec!r}") from e
        if not math.isfinite(tol):
            raise ValueError(f"a child oracle's tol is a finite number, not {spec!r}")
        return cls(base, pool, rounds, tol)

    def label(self) -> str:
        """The spec `parse` reads back."""
        return f"{self.base}:{self.pool}:{self.rounds}" + (f":{self.tol:g}" if self.tol != 1e-3 else "")

    def to_port(self) -> dict[str, Any]:
        return {"base": self.base, "pool": self.pool, "rounds": self.rounds, "tol": self.tol}

    def child_cells(self) -> int:
        """A child's cells at most, about: the final menus' matrix and one round's probes of
        a support of ``base`` (the first step's price, which has no refined cell to read)."""
        grown = self.base + self.rounds
        return grown * grown + 2 * (self.pool - self.base) * self.base * self.rounds


#: Each side's menu in a refined cell's child: the Q's best (IKA-322 §18 measured half the
#: NashConv of `narrow`'s 8 at the same width).
CHILD_WIDTH = 8
#: The branches a refined cell keeps (as the search's depth 2 kept, IKA-12).
BRANCHES = 3
#: Cells a step refines (IKA-467): the port picks this many best cells, fills their children
#: on its cell threads and solves the tree again once. The same at any thread count, so a read
#: on counted cells is the same read on 1 thread or 16; 1 is the read before IKA-467. At 8 the
#: analysis mode's 10 s read refined 1.5 to 4.1 times the cells of 1 on two recorded positions
#: (1, 4 and 16 threads), but at equal time (4 s a move, 1 thread) 8 against 1 was undecided
#: after 1,200 pairs: -7.5 Elo [-19.6, +4.5], SPRT(-10, 0) LLR -0.67.
#: The default is 8. The reason is the user's decision (11/28), made on that undecided result.
BATCH = 8
#: IKA-476: a refined cell's branch that owes a replacement (a faint at the end of the turn) is
#: read after the replacement node, solved on the leaf, as a game is played. False is the read
#: before IKA-476, whose child played its next turn with the fainted slot empty.
REPLACE = True
#: A root whose equilibrium plays only cells with d(1 - d) below this (d: side 0's value) is
#: decided, and the read stops there (`deepenStart`'s ``decided``; 0: never). Such a root's
#: equilibrium cells have priority about 0, so the read spent its budget off the equilibrium:
#: in 30 recorded positions read open at 16 s of counted cells, the two at a value of exactly 0
#: (the ones this threshold stops) refined 20% of all the refined cells (10,157 of 50,965). A
#: read that widens its root as it goes (``grow``, the analysis mode) does not stop: a row or
#: a column it adds may undo the decision.
DECIDED = 1e-6
#: H2's eager child oracle left out of a read (`ChildOracle`; None: a child is each side's
#: `CHILD_WIDTH` best by the Q, as before).
CHILD_ORACLE: ChildOracle | None = None
#: A read's own child oracle setting: an oracle, False (off, whatever `CHILD_ORACLE` says), or
#: None (left out: `CHILD_ORACLE`). As ``decided`` 0 turns the decided stop off and None reads
#: `DECIDED`, and as ``child_cache`` False turns the cache off and None reads `CHILD_CACHE`.
ChildOracleSetting = ChildOracle | Literal[False] | None


def child_oracle_label(setting: ChildOracle | Literal[False]) -> str:
    """A set child oracle as `ChildOracle.parse` reads it back: its spec, or ``off``."""
    return "off" if setting is False else setting.label()


def child_settings(child_oracle: ChildOracleSetting, child_cache: bool | None) -> dict[str, Any]:
    """`deepenStart`'s child oracle and child cache entries of a read's own settings: each
    left out (None) reads its module default (`CHILD_ORACLE`, `CHILD_CACHE`); an explicit off
    (False) is off whatever the default says. An oracle or cache that is off sends nothing."""
    oracle = CHILD_ORACLE if child_oracle is None else child_oracle
    cache = CHILD_CACHE if child_cache is None else child_cache
    out: dict[str, Any] = {}
    if isinstance(oracle, ChildOracle):
        out["childOracle"] = oracle.to_port()
    if cache:
        out["childCache"] = True
    return out
#: H5: a read's child cache (`deepen.rs`' ``childCache``): a child met again in the read, at a
#: position the read has already ranked and filled, is a copy of the first, at no cell. Off by
#: default (a read without it is the read before it, to the bit).
CHILD_CACHE = False
#: The search below the root: ``sm`` (M-SM, Milestone 1A: simultaneous-move MCTS with per-node
#: RM+ below the same root, `rust/src/smmcts.rs`; the root's fill, swap oracle and final LP are
#: the deepening's; the default since the M-SM + VPQ stack shipped) or ``deepen`` (the
#: best-first deepening, the default before it; kept for explicit comparisons).
SEARCHES = ("deepen", "sm")
SEARCH = "sm"
#: M-SM's descents per batch (one leaf request and one Q request a batch).
SM_BATCH = 16
#: M-SM's progressive widening starts each side at this many actions (Milestone 0: the Q's
#: policy is weaker than q-mc6 at 4 and level from 8).
SM_K0 = 6
#: M-SM anchors an expansion's first-play values (the Q's matrix) to the node's leaf: shifted
#: by the leaf less the Q game's value, clamped to [0, 1] (Milestone 1C).
SM_ANCHOR = True
#: How M-SM ranks an expanded node's pools (Milestone 2A-1): ``q`` (the Q's pairwise matrix and
#: its game, the library default: it needs no VPQ arm) or ``vp`` (a served VPQ arm's per-action
#: policy logits, no matrix and no LP; `vpq.install` names the arm). The tools that build a
#: person's agent default to ``vp`` where the regulation ships a VPQ (`agent_config.resolve_search`).
SM_PRIORS = ("q", "vp")
SM_PRIOR = "q"
#: M-SM's information sets below a hidden root (Milestone 3-A, `rust/src/smnode.rs`): the nodes
#: below the root that are one public state (the other side's unseen bench masked) share the
#: reading side's strategy, with a posterior over the completions. Off by default (each node
#: below the root is one completion's, read with full information); an open root reads the same
#: tree either way.
SM_INFO_SET = False
#: M-SM's batches overlapped (`rust/src/deepen/sm/pipe.rs`): 1, one batch at a time (the port's
#: own fallback), or 2, a batch's leaves and expansions with the server while the next batch is
#: selected and its turns resolved (the default: 2026-12-10 4 s wall SPRT(-10, 0) H1 at pair
#: 386, AIVAT +0.5 Elo [-7.8, +8.9], +28% median steps/move in 7-worker eval, +21% leaf/s on
#: dedicated GPU t8).
SM_PIPES = (1, 2)
SM_PIPE = 2
#: M-SM's swap-oracle clock (`rust/src/deepen/sm/mod.rs`): the root's swap oracle and LP sync
#: run every 4 batches for the read's first ``SM_ORACLE_FREE_MS`` of wall time, then at most once
#: each ``SM_ORACLE_MS``; each slice still ends with the root's LP. None: off (every 4 batches,
#: as before). A wall-clock schedule: a read on counted work leaves it off (`deepen_move`), so a
#: count-clock game is the same game with it named or not.
SM_ORACLE_FREE_MS: float | None = None
SM_ORACLE_MS: float | None = None
#: M-SM's endgame skip (`smnode::Params::skip_done`): a chance's stratified choice passes over
#: its finished games, decided and dead children while a live one is left. Unbiased under the
#: Nash backup (a cell's value is the chance's weighted mean of its children's values); the port
#: ignores it under the sample backup and with information sets. Off by default.
SM_SKIP_DONE = False
#: Root-parallel M-SM (`rust/src/deepen/sm/rootpar.rs`): ``SM_TREES`` independent trees below
#: one root filled once, each on a thread of its own with its own seed and a ``1 / trees`` share
#: of the node cap, their root cells merged by visits before the root's LP and the swap oracle.
#: 1: one tree (the port's default; written only when more). At most `SM_MAX_TREES`.
SM_TREES = 1
SM_MAX_TREES = 16
#: M-SM's async oracle (`rust/src/deepen/sm/asyncorc.rs`): the root's swap oracle and its LP on a
#: helper thread while the batches go on, a widening installed between batches. A wall-clock
#: road: a read on counted work leaves it off (`deepen_move`), so a count-clock game is the same
#: game with it named or not. ``"wait"`` waits for each job where the oracle would run on the
#: read's thread: the same tree to the bit (kept on counted work too; a check, not a setting to
#: play). On by default (2026-12-10 4 s wall SPRT(-10, 0) H1 at pair 262 with `SM_LANES=4`,
#: AIVAT +1.48 Elo [-7.53, +10.49], +37.9% median steps/move).
SM_ASYNC_ORACLE: bool | str = True
SM_ASYNC_ORACLES = (False, True, "wait")
#: M-SM's lanes (`rust/src/smnode/lanes.rs`, `rust/src/deepen/sm/lanes.rs`): up to ``SM_LANES``
#: batches of the one tree in flight at once, each batch's turns, leaves and expansions on a lane
#: thread of its own (its own connections and block), the tree selected, made and backed up on
#: the read's thread. The answers are read in the order sent, so a read on counted work is the
#: same tree on every run. 0: off (written only when on); at most `SM_MAX_LANES`; not with
#: ``trees`` above 1 nor information sets (an unset ``lanes`` drops to 0 when ``trees > 1``,
#: explicit ``lanes > 0`` with ``trees > 1`` is refused, and information sets ignore lanes).
#: Default 4 (2026-12-10 4 s wall SPRT(-10, 0) H1 at pair 262 with `SM_ASYNC_ORACLE=True`).
SM_LANES = 4
SM_MAX_LANES = 8
#: M-SM's in-flight damping (`smnode::Params::vloss`): a descent's draw at a node weighs each
#: action by ``1 / (1 + vloss * in_flight)``, both sides alike, the counts released when the
#: batch lands (the values and regrets are untouched). 0: off (written only when on).
SM_VLOSS = 0.0
#: Adaptive `SM_SKIP_DONE` (`smnode::Params::skip_min_live` / ``skip_min_still``): the skip acts
#: at a chance only where its live children weigh at least ``SM_SKIP_MIN_LIVE`` of it, and only
#: while the batches' running still share is at least ``SM_SKIP_MIN_STILL`` or the root is an
#: endgame (``skipDoneEndAlive`` standing Pokemon or fewer, the port's 4). 0: no floor (written
#: only when above). Read only with ``skip_done``.
SM_SKIP_MIN_LIVE = 0.0
SM_SKIP_MIN_STILL = 0.0
#: Phase C-2: an M-SM read on the wall clock caps its tree at its budget's seconds times
#: `SM_NODES_PER_SECOND` nodes, within [`SM_MIN_NODES`, `SM_MAX_NODES`] (`sm_max_nodes`); a read
#: on counted work keeps the port's conservative default (`SM_MIN_NODES`, 400k, ~4.3 GB) so
#: 14-parallel matches stay well within RAM. Measured on Reg M-D (md2 VPQ, 4 threads): up to
#: ~11,000 nodes/s and 10.7 KB/node; 30,000/s gives ~2.7x headroom for fast positions / faster
#: hardware. An explicit ``maxNodes`` in ``sm`` wins.
SM_NODES_PER_SECOND = 30_000
SM_MIN_NODES = 400_000
SM_MAX_NODES = 2_000_000


def sm_max_nodes(seconds: float) -> int:
    """The node cap of an M-SM read of ``seconds`` on the wall clock (`SM_NODES_PER_SECOND`)."""
    if math.isnan(seconds) or seconds <= 0:
        return SM_MIN_NODES
    if not math.isfinite(seconds):
        return SM_MAX_NODES
    return int(min(SM_MAX_NODES, max(SM_MIN_NODES, math.ceil(seconds * SM_NODES_PER_SECOND))))


#: How an M-SM read's root menus are ranked: ``q`` (the Q's ``q-nocover`` fill, the default,
#: every read before it) or ``vp`` (the VPQ arm's policy logits, `rootmenus.vp_menus`: the
#: ranking the vp prior expands with, so an M-SM read of the vp prior asks no Q at all). Read
#: only with ``search="sm"`` and the vp prior; it changes the root's menus, so the games.
SM_ROOTS = ("q", "vp")
SM_ROOT = "q"


def sm_root(search: str | None, prior: str | None, root: str | None) -> str:
    """The root menus' ranking a read plays (`SM_ROOTS`): defaults to ``vp`` when
    ``search="sm"`` and ``prior="vp"`` (2026-12-07 SPRT(-10, 0) H1: AIVAT +3.2 Elo, -144 MB
    VRAM, no Q required), and ``q`` otherwise; explicit ``root`` overrides the default."""
    is_sm_vp = (
        (SEARCH if search is None else search) == "sm"
        and (SM_PRIOR if prior is None else prior) == "vp"
    )
    chosen = ("vp" if is_sm_vp else SM_ROOT) if root is None else root
    if chosen not in SM_ROOTS:
        raise ValueError(f"M-SM's root menus are one of {SM_ROOTS}, not {chosen!r}")
    if chosen == "vp" and not is_sm_vp:
        raise ValueError("vp root menus rank by the vp prior's VPQ arm: they need search=sm and "
                         "sm_prior=vp")
    return chosen


def sm_settings(batch: int | None = None, k0: int | None = None, anchor: bool | None = None,
                prior: str | None = None, vp_temp: float | None = None,
                info_set: bool | None = None, pipe: int | None = None,
                oracle_free_ms: float | None = None, oracle_ms: float | None = None,
                skip_done: bool | None = None, trees: int | None = None,
                async_oracle: bool | str | None = None, lanes: int | None = None,
                vloss: float | None = None, skip_min_live: float | None = None,
                skip_min_still: float | None = None,
                **more: Any) -> dict[str, Any]:  # noqa: ANN401
    """`smStart`'s ``sm`` settings: the batch, k0 and the anchoring (None: `SM_BATCH`, `SM_K0`,
    `SM_ANCHOR`), the prior (None: `SM_PRIOR`; written only when it is not ``q``), the vp
    prior's softmax temperature ``vp_temp`` (``vpTemp``; None: the port's 1), the information
    sets ``info_set`` (``infoSet``; None: `SM_INFO_SET`; written only when on), the batches
    overlapped ``pipe`` (1 or 2; None: the port's 1, one batch at a time; written only when 2:
    `rust/src/deepen/sm/pipe.rs`), the swap oracle's clock ``oracle_free_ms`` / ``oracle_ms``
    (``oracleFreeMs`` / ``oracleMs``; None: `SM_ORACLE_FREE_MS`, `SM_ORACLE_MS`; written only
    when ``oracle_ms`` is named; a wall read's only, `deepen_move`), the endgame skip
    ``skip_done`` (``skipDone``; None: `SM_SKIP_DONE`; written only when on), the root-parallel
    trees ``trees`` (1 to `SM_MAX_TREES`; None: `SM_TREES`; written only when more than 1), the
    async oracle ``async_oracle`` (``asyncOracle``: True, False or ``"wait"``; None:
    `SM_ASYNC_ORACLE`; written only when on; a wall read's only but ``"wait"``, `deepen_move`), the
    lanes ``lanes`` (0 to `SM_MAX_LANES`; None: `SM_LANES`; written only when on), the in-flight
    damping ``vloss`` (0 or more; None: `SM_VLOSS`; written only when on), the adaptive skip's
    floors ``skip_min_live`` / ``skip_min_still`` (``skipDoneMinLive`` / ``skipDoneMinStill``,
    shares 0 to 1; None: `SM_SKIP_MIN_LIVE`, `SM_SKIP_MIN_STILL`; written only when above 0) and
    any of `rust/src/smmcts.rs`' other keys given by name (``seed``, ``rmIters``, ``tau``, ...)."""
    out: dict[str, Any] = {"batch": int(SM_BATCH if batch is None else batch),
                           "k0": int(SM_K0 if k0 is None else k0),
                           "anchorQ": bool(SM_ANCHOR if anchor is None else anchor)}
    chosen = SM_PRIOR if prior is None else prior
    if chosen not in SM_PRIORS:
        raise ValueError(f"M-SM's prior is one of {SM_PRIORS}, not {chosen!r}")
    if chosen != "q":
        out["prior"] = chosen
    if vp_temp is not None:
        if not (np.isfinite(vp_temp) and vp_temp > 0.0):
            raise ValueError(f"M-SM's vp_temp is a positive number, not {vp_temp!r}")
        out["vpTemp"] = float(vp_temp)
    if SM_INFO_SET if info_set is None else info_set:
        out["infoSet"] = True
    chosen_pipe = SM_PIPE if pipe is None else pipe
    if chosen_pipe not in SM_PIPES:
        raise ValueError(f"M-SM's pipe is one of {SM_PIPES}, not {chosen_pipe!r}")
    if chosen_pipe != 1:
        out["pipe"] = int(chosen_pipe)
    every = SM_ORACLE_MS if oracle_ms is None else oracle_ms
    free = SM_ORACLE_FREE_MS if oracle_free_ms is None else oracle_free_ms
    for name, ms in (("oracle_ms", every), ("oracle_free_ms", free)):
        if ms is not None and not (math.isfinite(ms) and ms >= 0.0):
            raise ValueError(f"M-SM's {name} is a count of milliseconds, 0 or more, not {ms!r}")
    if every is not None:
        if free is not None:
            out["oracleFreeMs"] = float(free)
        out["oracleMs"] = float(every)
    elif oracle_free_ms is not None:
        raise ValueError("M-SM's oracle_free_ms needs oracle_ms (the interval after it)")
    if SM_SKIP_DONE if skip_done is None else skip_done:
        out["skipDone"] = True
    chosen_trees = SM_TREES if trees is None else trees
    if isinstance(chosen_trees, bool) or not isinstance(chosen_trees, int) \
            or not 1 <= chosen_trees <= SM_MAX_TREES:
        raise ValueError(f"M-SM's trees is 1 to {SM_MAX_TREES}, not {chosen_trees!r}")
    if chosen_trees > 1:
        out["trees"] = int(chosen_trees)
    chosen_async = SM_ASYNC_ORACLE if async_oracle is None else async_oracle
    if not any(chosen_async is v or (isinstance(v, str) and chosen_async == v)
               for v in SM_ASYNC_ORACLES):
        raise ValueError(f"M-SM's async_oracle is one of {SM_ASYNC_ORACLES}, not {chosen_async!r}")
    if chosen_async:
        out["asyncOracle"] = chosen_async
    chosen_lanes = (0 if chosen_trees > 1 else SM_LANES) if lanes is None else lanes
    if isinstance(chosen_lanes, bool) or not isinstance(chosen_lanes, int) \
            or not 0 <= chosen_lanes <= SM_MAX_LANES:
        raise ValueError(f"M-SM's lanes is 0 to {SM_MAX_LANES}, not {chosen_lanes!r}")
    if chosen_lanes > 0:
        if chosen_trees > 1:
            raise ValueError("M-SM's lanes read one tree: not with trees above 1")
        out["lanes"] = int(chosen_lanes)
    chosen_vloss = SM_VLOSS if vloss is None else vloss
    if isinstance(chosen_vloss, bool) or not isinstance(chosen_vloss, (int, float)) \
            or not (math.isfinite(chosen_vloss) and chosen_vloss >= 0.0):
        raise ValueError(f"M-SM's vloss is a number, 0 or more, not {chosen_vloss!r}")
    if chosen_vloss > 0.0:
        out["vloss"] = float(chosen_vloss)
    for name, key, given, default in (("skip_min_live", "skipDoneMinLive", skip_min_live, SM_SKIP_MIN_LIVE),
                                      ("skip_min_still", "skipDoneMinStill", skip_min_still,
                                       SM_SKIP_MIN_STILL)):
        share = default if given is None else given
        if isinstance(share, bool) or not isinstance(share, (int, float)) \
                or not (math.isfinite(share) and 0.0 <= share <= 1.0):
            raise ValueError(f"M-SM's {name} is a share, 0 to 1, not {share!r}")
        if share > 0.0:
            out[key] = float(share)
    out.update({k: v for k, v in more.items() if v is not None})
    return out


def world_key(action: SideAction) -> tuple:
    """Phase C-1: an action's identity across CTS worlds (`rust/src/deepen.rs` ``world_key``):
    each slot's move by id, target and Mega (not by its move slot, which another world's set
    fills with another move), its switch by species, or its pass."""
    out = []
    for slot in action.slots:
        if isinstance(slot, MoveAction):
            out.append(("m", slot.slot, slot.move_id, slot.target, bool(slot.mega)))
        elif isinstance(slot, SwitchAction):
            out.append(("s", slot.slot, slot.species))
        else:
            out.append(("p", slot.slot))
    return tuple(out)


def union_menus(menus: Sequence[Sequence[SideAction]]) -> list[SideAction]:
    """Phase C-1: the union of per-world menus by `world_key`, first seen first: the column
    order of a CTS root (`rust/src/deepen.rs` ``union_menus``)."""
    out: list[SideAction] = []
    seen: set[tuple] = set()
    for menu in menus:
        for action in menu:
            key = world_key(action)
            if key not in seen:
                seen.add(key)
                out.append(action)
    return out


def _vp_server() -> dict[str, Any]:
    """The installed VPQ arm (`vpq.install`) as M-SM's vp prior reads it (`smmcts.rs`)."""
    from . import vpq

    model = vpq.installed()
    return {"vpServer": model.server_json(), "vpProperties": bool(model.properties)}


#: A slice of wall time between two readings of the move's budget, in milliseconds.
SLICE_MS = 250.0
#: Steps in a slice where the budget is read off counted work (a `deepen.Cost`).
SLICE_STEPS = 4
#: The shortest slice of wall time, in milliseconds.
SLICE_MIN_MS = 25.0

#: The least wall time between two walks of the tree for its lines (the guard's count a page
#: shows), in milliseconds; Python's deepening walked its tree no more often than once a
#: second either (`analysis.Session`'s ``guard_every_ms`` before IKA-464).
LINES_EVERY_MS = 1000.0

#: The process's reads and slices, and the walks asked for after a read's last slice: the
#: positive control a test reads.
COUNTS = {"reads": 0, "slices": 0, "walks": 0}


def _ask_run(reg: Regulation, run: dict[str, Any]) -> dict[str, Any]:
    """One `deepenRun` (or `smRun`) and its answer, a fault raised."""
    kind = str(run.get("kind", "deepenRun"))
    got = engine.ask(reg, lambda node: node._exchange(run))  # noqa: SLF001
    err = got.get("err") or {}
    if err.get("class") == "fault" and "no deepening is held" in str(err.get("msg", "")):
        raise engine_lp.EngineFault(
            kind, "the read was lost: the port was started again mid-read, and a "
            "read lives only in the process that began it", err=err)
    engine_client.raise_for_reply(got, kind)
    return got


def _code(action: SideAction) -> list:
    out = []
    for slot in action.slots:
        if isinstance(slot, MoveAction):
            out.append(["m", slot.slot, slot.move_index, slot.move_id, slot.target, bool(slot.mega)])
        elif isinstance(slot, SwitchAction):
            out.append(["s", slot.slot, slot.party_index, slot.species])
        elif isinstance(slot, PassAction):
            out.append(["p", slot.slot])
        else:
            raise TypeError(f"no port code for {slot!r}")
    return out


def _codes(actions: Sequence[SideAction]) -> list:
    return [_code(a) for a in actions]


def _installed_q(reg: Regulation) -> Any:  # noqa: ANN401 - the installed Q
    """The installed Q (the tests give a stand-in where none is installed)."""
    from . import qrank

    del reg
    return qrank._INSTALLED.get("")  # noqa: SLF001


def _q_server(reg: Regulation, *, vp: bool = False) -> dict[str, Any]:
    """The installed Q's server, as the port's Q menus read it (`qmenus.rs`). ``vp``: the read
    is M-SM's with the vp prior, which asks no Q; the VPQ arm's encoder always gives the arrays'
    rules (even when a Q is also installed for another arm) and no ``qServer`` is written."""
    if vp:
        from . import vpq

        arm = vpq.installed()
        return {"properties": bool(arm.properties),
                "megaFromSlots": bool(arm.encoder.rules.mega_from_slots)}
    from . import qrank

    model = _installed_q(reg)
    if type(model) is not qrank.RemoteQ:
        raise ValueError(
            "the port's deepening ranks the children's menus by the Q on the inference server "
            f"(qrank.RemoteQ); the installed Q is {type(model).__name__}"
        )
    return {
        "qServer": {
            "address": model.address,
            "model": model.model,
            "shm": model._block.name,  # noqa: SLF001 - the Q's own block, idle while the port asks
            "bytes": int(model.buffer_bytes),
        },
        "properties": bool(model.properties),
        "megaFromSlots": bool(model.encoder.rules.mega_from_slots),
    }


_BUDGETS = (WallBudget, CountedBudget, SimBudget, EndlessBudget)


def resolve_budget(
    search_budget: SearchBudget | None, cells: float | None, cost: Cost | None,
) -> SearchBudget:
    """The read's typed budget: ``search_budget``, or the legacy ``(cost, cells)`` pair
    (`deepen.from_legacy`), never both."""
    if search_budget is not None:
        if cells is not None or cost is not None:
            raise ValueError("give search_budget or the legacy cells/cost, not both")
        if not isinstance(search_budget, _BUDGETS):
            raise TypeError(f"search_budget is a deepen.SearchBudget, not {type(search_budget).__name__}")
        return search_budget
    if cells is None:
        raise ValueError("a deepened read needs a budget: search_budget=... (or the legacy cells=)")
    return from_legacy(cost, cells)


def budget_limit(sb: SearchBudget) -> float:
    """The budget in its own units, where the read stops: milliseconds (wall, a capped endless
    read), counted cells or units of one cell, simulations, or `deepen.ENDLESS`."""
    if isinstance(sb, WallBudget):
        return float(sb.ms)
    if isinstance(sb, CountedBudget):
        return float(sb.cells)
    if isinstance(sb, SimBudget):
        return float(sb.sims)
    return float(ENDLESS) if sb.cap_ms is None else float(sb.cap_ms)


def _wall_sliced(sb: SearchBudget) -> bool:
    """Whether the read runs slices of wall time (else counted steps, cells or simulations)."""
    return isinstance(sb, WallBudget) or (isinstance(sb, EndlessBudget) and not sb.stepped)


@dataclass
class Answer:
    """`search.BeliefAnswer`'s parts a deepened side reads, and the port's last snapshot."""

    strategy: np.ndarray
    replies: list[np.ndarray]
    value: float
    ours: list[SideAction]
    theirs: list[SideAction]
    deepened: Deepened
    unmodelled: set[str]
    snapshot: dict[str, Any]
    #: Phase C-1, a CTS root (`deepen_move`'s ``other_by_world``): the other side's reply in
    #: each world on that world's own menu, the menus, and the replies' weighted mixture over
    #: the union of the menus (the other side's list in ``ours``/``theirs``). None otherwise.
    replies_by_world: list[np.ndarray] | None = None
    other_by_world: list[list[SideAction]] | None = None
    other_marginal: np.ndarray | None = None


def _equilibrium(
    snap: dict[str, Any], weights: np.ndarray, m: int, n: int,
) -> tuple[BayesianEquilibrium, list[np.ndarray]]:
    """The snapshot's root: its Bayesian equilibrium and its prices (one matrix a completion,
    in the side's own orientation)."""
    import base64

    flat = np.frombuffer(base64.b64decode(snap["prices"]), dtype="<f8")
    prices = [flat[k * m * n:(k + 1) * m * n].reshape(m, n) for k in range(len(weights))]
    x = np.asarray(snap["x"], dtype=np.float64)
    ys = tuple(np.asarray(y, dtype=np.float64) for y in snap["ys"])
    value = float(snap["value"])
    row_ev = sum(w * (p @ y) for w, p, y in zip(weights, prices, ys, strict=True))
    # Phase C-1: a CTS root's completion k plays only its own menu's columns (``avail``).
    avail = snap.get("avail")
    col_loss = []
    for k, p in enumerate(prices):
        per = x @ p
        on = np.asarray(avail[k], dtype=bool) if avail is not None else np.ones(len(per), dtype=bool)
        low = per[on].min()
        col_loss.append(np.where(on, np.maximum(per - low, 0.0), 0.0))
    return BayesianEquilibrium(
        value=value, row_strategy=x, col_strategies=ys, col_marginal=None,
        row_ev=np.asarray(row_ev), row_ev_loss=np.maximum(value - np.asarray(row_ev), 0.0),
        col_ev_loss=tuple(col_loss), weights=weights, duality_gap=0.0,
    ), prices


def deepen_move(  # noqa: PLR0913, PLR0915, C901 - the node, the budget and the report
    reg: Regulation,
    pos: Position,
    me: int,
    ours: list[SideAction],
    theirs: list[SideAction],
    items: list[Any],
    leaf: Any,  # noqa: ANN401 - an inference.RemoteValue
    *,
    budget: ChanceConfig,
    cells: float | None = None,
    cost: Cost | None = None,
    search_budget: SearchBudget | None = None,
    levels: int | None = None,
    discount: float | None = None,
    replace: bool | None = None,
    knockouts: bool | None = None,
    iterative: float | None = None,
    decided: float | None = None,
    child_oracle: ChildOracleSetting = None,
    child_cache: bool | None = None,
    outside: tuple[Sequence[SideAction], Sequence[SideAction]] | None = None,
    progress: Callable[[Step], None] | None = None,
    hidden: bool = True,
    grow: Callable[[float], Any] | None = None,
    batch: int | None = None,
    search: str | None = None,
    sm: dict[str, Any] | None = None,
    other_by_world: Sequence[Sequence[SideAction]] | None = None,
) -> Answer:
    """Side ``me``'s deepened answer on the menus ``ours`` (side 0's) x ``theirs`` over the
    other side's completions ``items`` (one exact item for an open node), within
    ``search_budget`` (`deepen.SearchBudget`; the legacy ``cells`` read by ``cost`` is
    `deepen.from_legacy`'s `CountedBudget`; a `SimBudget` is M-SM's only). ``grow``
    (`deepen.Grow`, IKA-354) is asked before each slice for actions to add to the root.
    ``batch`` is the cells a step refines (None: `BATCH`). ``child_oracle`` is H2's eager
    child oracle (None: `CHILD_ORACLE`, off by default; False: off); ``child_cache`` H5's child
    cache (None: `CHILD_CACHE`, off by default; False: off). See `child_settings`.
    ``search`` is the search below the root (None: `SEARCH`, ``sm``); ``sm`` M-SM's
    settings (`sm_settings`; None: its defaults).

    Phase C-1, a CTS root: ``other_by_world`` gives the other side's menu in each completion
    (``items[k]``, a world of `cts_belief.build_cts_worlds`: its own position, item, ability,
    moves, nature and SP), M-SM only, no swap oracle, no ``grow``. The root is the Bayesian game
    whose type k plays its own menu (the port's ``theirsByWorld``); each world is filled on its
    own position (nothing borrowed from another world). The other side's list in the answer is
    the union of the menus (by choice text, first seen first; the side's menu in ``ours`` or
    ``theirs`` is ignored), and the answer carries each world's reply on its own menu."""
    from .beliefnode import _encoder_for, node_request, served_leaf  # noqa: PLC2701
    from .deepen import MAX_LEVELS
    from .encode import rules_of

    you = 1 - me
    begun = time.perf_counter()
    sb = resolve_budget(search_budget, cells, cost)
    search = SEARCH if search is None else search
    if search not in SEARCHES:
        raise ValueError(f"search is one of {SEARCHES}, not {search!r}")
    with_sm = search == "sm"
    if isinstance(sb, SimBudget) and not with_sm:
        raise ValueError("a SimBudget counts M-SM's simulations: search='sm'")
    if other_by_world is not None:
        if not with_sm:
            raise ValueError("per-world menus (a CTS root) are M-SM's: search='sm'")
        if outside is not None or grow is not None:
            raise ValueError("a CTS root has no swap oracle (outside) and does not grow")
        if len(other_by_world) != len(items) or any(not menu for menu in other_by_world):
            raise ValueError(f"{len(other_by_world)} per-world menus for {len(items)} worlds, each non-empty")
        union = union_menus(other_by_world)
        if me == 0:
            theirs = union
        else:
            ours = union
    served = served_leaf(leaf, "the port's deepening")
    rules = rules_of(served)
    encoder = getattr(served, "encoder", None) or _encoder_for(reg)
    spreads = {you: list(items)}
    slots = items[0].slots if items and not items[0].exact else ()
    request, _jobs, _asks = node_request(reg, served, pos, list(ours), list(theirs), budget, rules,
                                         {you: tuple(slots)}, spreads, (), encoder)
    weights = np.asarray([float(item.weight) for item in items], dtype=np.float64)
    guard = MAX_LEVELS if levels is None else int(levels)
    settings = sm_settings(**(sm or {})) if with_sm else None
    vp_prior = settings is not None and settings.get("prior") == "vp"
    # The node's request with the deepening's keys beside them: `RustNode._defined` defines the
    # held positions and actions a request names at its top level only.
    start = {
        **request, "kind": "smStart" if with_sm else "deepenStart", "side": me,
        "menus": [_codes(ours), _codes(theirs)],
        "weights": [float(w) for w in weights],
        "outside": None if outside is None else [_codes(outside[0]), _codes(outside[1])],
        "levels": guard, "discount": discount,
        "replace": bool(REPLACE if replace is None else replace),
        **({"knockouts": bool(knockouts)} if knockouts is not None else {}),
        **({"iterative": float(iterative)} if iterative is not None else {}),
        "branches": BRANCHES, "childWidth": CHILD_WIDTH,
        "decided": 0.0 if grow is not None else float(DECIDED if decided is None else decided),
        "batch": max(1, int(BATCH if batch is None else batch)),
        **_q_server(reg, vp=vp_prior),
    }
    if other_by_world is not None:
        start["theirsByWorld"] = [_codes(list(menu)) for menu in other_by_world]
    children = {} if with_sm else child_settings(child_oracle, child_cache)
    start.update(children)
    if settings is not None:
        if not (isinstance(sb, WallBudget) or (isinstance(sb, EndlessBudget) and not sb.stepped)):
            # The oracle's clock is wall time: a read on counted work keeps the batch schedule,
            # so a count-clock game does not follow the machine's speed.
            settings.pop("oracleMs", None)
            settings.pop("oracleFreeMs", None)
            if settings.get("asyncOracle") != "wait":
                # The async oracle's widenings land when the helper answers: wall time too.
                settings.pop("asyncOracle", None)
            if (sm or {}).get("lanes") is None:
                # Default multi-lane parallelism targets wall-clock multi-core reads; counted
                # reads keep `pipe` unless `lanes` was named explicitly.
                settings.pop("lanes", None)
        if "maxNodes" not in settings:
            # A wall read's tree is capped by its seconds; an endless one (analysis) by its cap,
            # or `SM_MAX_NODES`. A counted read (a stepped endless one too) keeps the port's cap.
            if isinstance(sb, WallBudget):
                settings["maxNodes"] = sm_max_nodes(sb.ms / 1000.0)
            elif isinstance(sb, EndlessBudget) and not sb.stepped:
                settings["maxNodes"] = sm_max_nodes(
                    math.inf if sb.cap_ms is None else sb.cap_ms / 1000.0)
        start["sm"] = settings
        if vp_prior:
            start["sm"].update(_vp_server())
    oracle = ChildOracle(**children["childOracle"]) if "childOracle" in children else None
    answer = engine.ask(reg, lambda node: node._exchange(start))  # noqa: SLF001
    engine_client.raise_for_reply(answer, str(start["kind"]))
    COUNTS["reads"] += 1
    ident = int(answer["id"])
    use_sm_prices = bool(
        with_sm and vp_prior
        and not (settings or {}).get("infoSet")
        and (settings or {}).get("overlap", True)
    )
    try:
        got = _run(reg, ident, answer, me, ours, theirs, items, weights, sb=sb, begun=begun,
                   levels=levels, outside=outside, progress=progress, hidden=hidden, grow=grow,
                   child_cells=CHILD_WIDTH ** 2 if oracle is None else oracle.child_cells(),
                   run_kind="smRun" if with_sm else "deepenRun",
                   use_sm_prices=use_sm_prices)
        if other_by_world is not None:
            snap = got.snapshot
            if "ysByWorld" not in snap:
                raise engine_lp.EngineFault(
                    "smRun", "a CTS root's snapshot has no ysByWorld (rebuild the port)")
            got.replies_by_world = [np.asarray(y, dtype=np.float64) for y in snap["ysByWorld"]]
            got.other_by_world = [list(menu) for menu in other_by_world]
            got.other_marginal = np.asarray(snap["otherMarginal"], dtype=np.float64)
        return got
    finally:
        # Whatever stopped the read, the port lets it go (`deepenCounts.held` back to 0).
        engine.ask(reg, lambda node: node._exchange({"kind": "deepenEnd", "id": ident}))  # noqa: SLF001


def _run(  # noqa: PLR0913, PLR0915, C901 - the read's slices and its report
    reg: Regulation, ident: int, answer: dict[str, Any], me: int, ours: list[SideAction],
    theirs: list[SideAction], items: list[Any], weights: np.ndarray, *, sb: SearchBudget,
    begun: float, levels: int | None, outside: Any, progress: Any, hidden: bool,  # noqa: ANN401
    grow: Any,  # noqa: ANN401
    child_cells: int = CHILD_WIDTH ** 2,
    run_kind: str = "deepenRun",
    use_sm_prices: bool = False,
) -> Answer:
    """`deepen_move`'s slices on the read ``ident`` the port holds, and its report."""
    from .engine_candidates import _action  # noqa: PLC2701

    prices = sb.prices if isinstance(sb, CountedBudget) else None
    #: An M-SM read (vp prior, overlap on, infoSet off) on a priced budget reads M-SM's fitted
    #: prices (`deepen.SmPrices`); other M-SM variants and wall clocks do not.
    sm_prices = prices.sm if use_sm_prices and prices is not None else None
    limit = budget_limit(sb)
    #: Where a wall reading starts: the budget's own start (a move's, menus included), or the read's.
    clock_start = sb.start if isinstance(sb, WallBudget | EndlessBudget) else None
    origin = begun if clock_start is None else float(clock_start)

    def counted(snap: dict[str, Any]) -> _Meter:
        """The port's counts as `deepen._Meter` reads them: the counted cells, or the prices'
        units of the work so far (fills, refinements, cells and probed cells, the levels at each
        refinement and the root's cells at each step, IKA-467; the port's probe asks no Q, so
        ``qs`` is 0)."""
        read = _Meter(prices)
        read.refines = int(snap["refines"])
        read.cells = int(snap["cells"]) - read.refines
        read.fills = int(snap["fills"])
        read.probed = int(snap["probed"])
        read.levels = int(snap["levelSum"])
        read.roots = int(snap["rootSum"])
        if sm_prices is not None:
            # M-SM's own kinds, its expansions among them (`deepen.SmPrices`).
            read.sm_ms = sm_prices.ms(snap)
        return read

    def meter(snap: dict[str, Any]) -> float:
        """The budget's reading of the work so far, in its units (`budget_limit`): past
        ``limit`` once a stop fires, else the clock or the counts through the budget's gate."""
        if isinstance(sb, SimBudget):
            return float(snap["sm"]["sims"])
        if isinstance(sb, EndlessBudget):
            if sb.stop():
                return limit
            ms = (time.perf_counter() - origin) * 1000.0
            return ms if sb.cap_ms is not None else min(ms, float(ENDLESS - 1))
        if sb.stop is not None and sb.stop():
            return limit + 1.0
        read = counted(snap)
        units = (time.perf_counter() - origin) * 1000.0 if isinstance(sb, WallBudget) else float(read.spent)
        # A gate may hold the reading back (IKA-344's ponder keeps a move deepening past its
        # budget until the person has chosen), keyed on the work so a stop point replays.
        return units if sb.gate is None else float(sb.gate(units, read.work))
    weights_n = weights / weights.sum()
    index = [0]

    def announce(kind: str, snap: dict[str, Any]) -> None:
        if progress is None:
            return
        own = [_action(a) for a in snap["own"]]
        other = [_action(a) for a in snap["other"]]
        eq, prices = _equilibrium(snap, weights_n, len(own), len(other))
        root = Root(side=me, own=own, other=other, items=list(items), w=weights_n,
                    prices=prices, equilibrium=eq,
                    deep={tuple(int(v) for v in c) for c in snap.get("deep", ())},
                    refused={tuple(int(v) for v in c) for c in snap.get("refusedCells", ())},
                    port=snap)
        if kind not in ("start", "done"):
            index[0] += 1
        progress(Step(
            index=index[0], kind=kind, root=root, budget=int(limit), spent=float(meter(snap)),
            cells=int(snap["cells"]), fills=int(snap["fills"]), refines=int(snap["refines"]),
            expanded=int(snap["expanded"]), depth=int(snap["depth"]), refused=int(snap["refused"]),
            probed=int(snap["probed"]), widened=int(snap["widened"]), swapped=int(snap["swapped"]),
            grown=int(snap["grown"]),
        ))

    wall = _wall_sliced(sb)
    #: The budget's reading and the refined cells at the last slice's start (a priced step's cap).
    last: list[float] = [0.0, 0]
    walked = [time.perf_counter()]
    snap = answer
    announce("start", snap)
    stop = ""
    while True:
        if snap.get("exhausted"):
            stop = "exhausted"
            break
        if meter(snap) >= limit:
            stop = "budget"
            break
        run: dict[str, Any] = {"kind": run_kind, "id": ident}
        if isinstance(sb, CountedBudget | SimBudget) and prices is None:
            # The port counts the budget itself: its cells, or M-SM's simulations.
            if isinstance(sb, SimBudget):
                run["sims"] = int(sb.sims)
            else:
                run["cells"] = int(sb.cells)
            if grow is not None or progress is not None:
                # Slices of a few steps, so the caller hears and widens as the read goes;
                # the steps are the same either way (the budget is read before each).
                run["steps"] = SLICE_STEPS
        elif wall:
            # The wall clock: this slice, or what is left of the budget, at least
            # `SLICE_MIN_MS` (a pondering move's gate reads just under its budget).
            run["ms"] = max(SLICE_MIN_MS, min(SLICE_MS, limit - meter(snap)))
        elif run_kind == "smRun" or isinstance(sb, EndlessBudget):
            # M-SM on a priced budget: one batch a slice, its units read before each
            # (`deepen.SmPrices` where the prices have them). A stepped endless read: one
            # step a slice, uncapped, so a count of steps stops it on any machine.
            run["steps"] = 1
        else:
            # A cost's units are read before every step, as `deepen._Meter` reads them. A
            # step of several cells (IKA-467) takes no more of them than what is left of the
            # budget pays for at the units a refined cell has cost: the larger of the read's
            # mean so far (the oracle's units in it) and the last step's, since a deeper tree's
            # cells cost more. The port cannot read these units between a step's cells.
            run["steps"] = 1
            refines = int(snap["refines"])
            spent = meter(snap)
            if refines:
                per = spent / refines
                if refines > last[1]:
                    per = max(per, (spent - last[0]) / (refines - last[1]))
                last[:] = [spent, refines]
            else:
                # The first step has no refined cell to read: one priced refinement of a full
                # child (a fill, its cells) and the root's cells solved again, in units, at
                # the budget's prices. A child is one fill under the child oracle too
                # (`deepen.rs` counts one a child, its probes in its cells), so ``child_cells``
                # alone carries the oracle.
                assert prices is not None  # a priced CountedBudget: the only one left here
                root_cells = len(snap["own"]) * len(snap["other"]) * max(1, int(snap["classes"]))
                ms = prices.ms(1, 1, 1 + child_cells) + prices.root * root_cells
                per = ms / prices.cell
            run["batch"] = max(1, math.ceil((limit - spent) / max(per, 1e-9)))
        wanted = None if grow is None else grow(meter(snap))
        if wanted is not None:
            run["grow"] = [_codes(wanted[0]), _codes(wanted[1])]
        # The lines are counted by walking the tree, at most every `LINES_EVERY_MS` (they
        # change nothing the read does; a page shows them).
        now = time.perf_counter()
        walk = (now - walked[0]) * 1000.0 >= LINES_EVERY_MS
        run["walk"] = walk
        if walk:
            walked[0] = now
        snap = _ask_run(reg, run)
        COUNTS["slices"] += 1
        announce("refine", snap)
    if snap.get("linesFresh") is False:
        # The report's lines are the tree's as it ended: one walk, no step.
        snap = _ask_run(reg, {"kind": run_kind, "id": ident, "steps": 0, "walk": True})
        COUNTS["walks"] += 1
    own = [_action(a) for a in snap["own"]]
    other = [_action(a) for a in snap["other"]]
    lines = tuple(int(v) for v in snap["lines"])
    uncovered: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    if int(snap["swapped"]):
        mine_before, theirs_before = (ours, theirs) if me == 0 else (theirs, ours)
        mine = _lost_options(reg, mine_before, own)
        others = _lost_options(reg, theirs_before, other)
        uncovered = (mine, others) if me == 0 else (others, mine)
    report = Deepened(
        budget=int(limit), cells=int(snap["cells"]), expanded=int(snap["expanded"]),
        depth=int(snap["depth"]), refused=int(snap["refused"]), oracle=outside is not None,
        probed=int(snap["probed"]), widened=int(snap["widened"]), fills=int(snap["fills"]),
        swap=outside is not None, swapped=int(snap["swapped"]), uncovered=uncovered,
        classes=len(items) if hidden else 0, levels=levels, stop=stop,
        lines=(lines[0], lines[1], lines[2], lines[3]), guarded=int(snap["guarded"]),
        child_q=True, child_passes=int(snap["childPasses"]), child_ranked=int(snap["childRanked"]),
        grown=int(snap["grown"]), grown_cells=int(snap["grownCells"]),
        batch=int(snap["batch"]), steps=int(snap["steps"]),
    )
    announce("done", snap)
    ours_now, theirs_now = (own, other) if me == 0 else (other, own)
    return Answer(
        strategy=np.asarray(snap["x"], dtype=np.float64),
        replies=[np.asarray(y, dtype=np.float64) for y in snap["ys"]],
        value=float(snap["value"]), ours=ours_now, theirs=theirs_now, deepened=report,
        unmodelled=set(snap["unmodelled"]), snapshot=snap,
    )


__all__ = ["BATCH", "BRANCHES", "CHILD_CACHE", "CHILD_ORACLE", "CHILD_WIDTH", "COUNTS", "SEARCH", "SEARCHES",
           "SLICE_MS", "SM_ANCHOR", "SM_BATCH", "SM_INFO_SET", "SM_K0", "SM_MAX_NODES", "SM_MIN_NODES",
           "SM_NODES_PER_SECOND", "SM_PIPE", "SM_PIPES", "SM_ROOT", "SM_ROOTS", "SM_TREES",
           "SM_ASYNC_ORACLE", "SM_ASYNC_ORACLES", "SM_LANES", "SM_MAX_LANES", "SM_VLOSS",
           "SM_SKIP_MIN_LIVE", "SM_SKIP_MIN_STILL",
           "SM_MAX_TREES", "Answer",
           "ChildOracle", "ChildOracleSetting", "budget_limit", "child_oracle_label", "child_settings",
           "deepen_move", "resolve_budget", "sm_max_nodes", "sm_root", "sm_settings", "union_menus",
           "world_key"]
