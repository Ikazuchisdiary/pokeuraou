"""AIVAT inside a game (IKA-193 stage 3, restored for `time_match` in Phase 2-B).

The luck of one game, taken out of its result from numbers the game already holds, so a
paired match can be judged on fewer pairs. Two terms, each a martingale difference (the
reference is fixed before the draw it corrects, so its expectation is zero whatever the
reference is; the reference's quality only decides how much variance goes):

* the chance term. `HumanGame._advance_turn` draws each turn from the exact weights
  (`engine.weights(..., ChanceConfig.exact())`) and knows the index it drew. `saw_turn`
  opens the same turn once more with ``full=True`` and scores its outcomes with the
  ledger's evaluator (one leaf call a turn). A turn stopped for a mid-turn replacement is
  scored neutrally (`neutral_correction`); the rest of the turn, which `_advance_turn`
  draws from the resumed turn it already holds, is its own stage (`saw_resumed`, no extra
  engine call). The weights must be the very vector the game drew from (checked to the
  bit), else the stage is left uncorrected (status ``weights``), which is decided before
  the draw.
* the action term. Q(a, b) is read off the two seats' own root matrices (`saw_mixtures`),
  side 0's win probability, averaged over the matrices holding the pair. A decision whose
  mixtures put weight on a pair no matrix holds is left uncorrected (``uncovered``,
  decided before the draw). No leaf is scored for it. The term is split in two summands
  for diagnostics: ``c0`` (side 0's draw) and ``c1`` (side 1's draw given side 0's).

Nothing is gathered outside `collecting`, and the hooks return at once there. Inside, the
hooks draw no random number and leave the game's leaves alone (the ledger scores through
its own evaluator), so a game is the same game with or without them.

The corrections are in side 0's units, like ``outcome``: a match subtracts them where the
tested arm sat on side 0 and adds them where it sat on side 1.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Any, NamedTuple

import numpy as np

from . import timing


def neutral_correction(
    values: Sequence[float],
    weights: Sequence[float],
    paused: Sequence[bool],
    landed: int | None,
) -> tuple[float, float]:
    """(c, E): one chance stage's correction and the expectation it subtracts.

    ``values[k]`` is V of outcome k (read only where ``paused[k]`` is False), ``weights``
    the engine's weights (normalised here, as `_sample_index` normalises them), ``landed``
    the index the game drew. A pause is scored at ``E``, the weighted mean of the non-pause
    outcomes, so the scoring is fixed before the draw and ``sum_k p_k c(k) = 0`` exactly: a
    pause landing corrects nothing, anything else corrects by ``V - E``.
    """
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    mask = ~np.asarray(paused, dtype=bool)
    total = float(w.sum())
    if total <= 0 or not mask.any():
        return 0.0, math.nan
    p = w / total
    kept = float(p[mask].sum())
    expected = float((p[mask] * v[mask]).sum() / kept) if kept > 0 else math.nan
    if landed is None or not mask[landed] or kept <= 0:
        return 0.0, expected
    return float(v[landed]) - expected, expected


class ActionTerm(NamedTuple):
    """`action_correction`'s answer: ``c == c0 + c1`` (up to rounding)."""

    status: str
    c: float
    pairs: int
    #: Side 0's draw: ``sum_b pi1(b) Q(a*, b) - sum_ab pi0 pi1 Q``.
    c0: float
    #: Side 1's draw given side 0's: ``Q(a*, b*) - sum_b pi1(b) Q(a*, b)``.
    c1: float


def _normalised(p: Sequence[float]) -> np.ndarray:
    """A mixture as `selfplay._sample_index` draws from it: over its total, uniform when the
    total is not positive."""
    x = np.asarray(p, dtype=np.float64)
    total = float(x.sum())
    if total <= 0:
        return np.full(len(x), 1.0 / max(len(x), 1))
    return x / total


def action_correction(
    rows: Sequence[str],
    own: Sequence[float],
    cols: Sequence[str],
    foe: Sequence[float],
    drawn: tuple[str, str],
    matrices: Sequence[tuple[Sequence[str], Sequence[str], np.ndarray]],
) -> ActionTerm:
    """The action term of one move decision.

    ``own`` is side 0's mixture over ``rows``, ``foe`` side 1's over ``cols``, ``drawn`` the
    pair the game played. ``matrices`` are (rows, columns, side 0's value); Q of a pair is
    the mean over those that hold it. Status ``pure`` (one support pair: nothing drawn),
    ``uncovered`` (a support pair is in no matrix: left at zero), ``undrawn`` (the drawn
    pair is not in the support: a sanity flag, never expected), ``corrected``.
    """
    pa_all, pb_all = _normalised(own), _normalised(foe)
    support_a = [(rows[i], float(p)) for i, p in enumerate(pa_all) if p > 0]
    support_b = [(cols[j], float(p)) for j, p in enumerate(pb_all) if p > 0]
    pairs = len(support_a) * len(support_b)
    if pairs <= 1:
        return ActionTerm("pure", 0.0, pairs, 0.0, 0.0)
    looked = [
        ({a: i for i, a in enumerate(r)}, {b: j for j, b in enumerate(c)}, np.asarray(m))
        for r, c, m in matrices
    ]
    q = np.zeros((len(support_a), len(support_b)), dtype=np.float64)
    for i, (a, _pa) in enumerate(support_a):
        for j, (b, _pb) in enumerate(support_b):
            found = [
                float(m[ri[a], ci[b]]) for ri, ci, m in looked if a in ri and b in ci
            ]
            if not found:
                return ActionTerm("uncovered", 0.0, pairs, 0.0, 0.0)
            q[i, j] = sum(found) / len(found)
    at_a = [i for i, (a, _p) in enumerate(support_a) if a == drawn[0]]
    at_b = [j for j, (b, _p) in enumerate(support_b) if b == drawn[1]]
    if len(at_a) != 1 or len(at_b) != 1:
        return ActionTerm("undrawn", 0.0, pairs, 0.0, 0.0)
    pa = np.asarray([p for _a, p in support_a])
    pb = np.asarray([p for _b, p in support_b])
    expected = float(pa @ q @ pb)
    row_mean = float(q[at_a[0]] @ pb)
    hit = float(q[at_a[0], at_b[0]])
    return ActionTerm("corrected", hit - expected, pairs, row_mean - expected, hit - row_mean)


#: Chance statuses: a stage-0 branch landing (``exact``), a pause landing (``paused``), a
#: resumed stage's branch landing (``resumed``), and the stages left at zero.
CHANCE_STATUSES = ("exact", "paused", "resumed", "weights", "refused", "empty", "mismatch")
#: Action statuses (`action_correction`, plus ``fallback``: a seat's read gave no answer,
#: and ``unplayed``: the pair played is not the pair drawn -- a sanity flag).
ACTION_STATUSES = ("corrected", "pure", "uncovered", "undrawn", "fallback", "unplayed")


class Ledger:
    """One game's luck, gathered while a game runs inside `collecting`."""

    def __init__(self, evaluate: Callable[[list[Any]], np.ndarray], name: str) -> None:
        self.evaluate = evaluate
        self.name = name
        self.stages: list[dict[str, Any]] = []
        self.actions: list[dict[str, Any]] = []
        self.decision = -1
        self.turn = 0
        self.stage = 0
        self.seconds = 0.0
        self.leaves = 0
        #: Extra engine turns opened (one a move decision).
        self.turns = 0
        #: Of ``seconds``: the extra engine turns, and the evaluator's calls.
        self.port_seconds = 0.0
        self.leaf_seconds = 0.0

    @property
    def chance(self) -> float:
        return float(sum(s["c"] for s in self.stages))

    @property
    def resumed(self) -> float:
        """The resumed stages' part of `chance`."""
        return float(sum(s["c"] for s in self.stages if s["st"] > 0))

    @property
    def action(self) -> float:
        return float(sum(a["c"] for a in self.actions))

    @property
    def action0(self) -> float:
        return float(sum(a["c0"] for a in self.actions))

    @property
    def action1(self) -> float:
        return float(sum(a["c1"] for a in self.actions))

    def status(self) -> dict[str, int]:
        counts = Counter(s["s"] for s in self.stages)
        counts.update(a["s"] for a in self.actions)
        return {k: int(counts[k]) for k in (*CHANCE_STATUSES, *ACTION_STATUSES) if counts[k]}

    def to_json(self, *, detail: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "evaluator": self.name,
            "C": self.chance,
            "CR": self.resumed,
            "A": self.action,
            "A0": self.action0,
            "A1": self.action1,
            "status": self.status(),
            "seconds": round(self.seconds, 4),
            "leaves": self.leaves,
            "turns": self.turns,
            "portSeconds": round(self.port_seconds, 4),
            "leafSeconds": round(self.leaf_seconds, 4),
        }
        if detail:
            out["stages"] = self.stages
            out["actions"] = self.actions
        return out

    def _score(self, positions: list[Any]) -> np.ndarray:
        self.leaves += len(positions)
        if not positions:
            return np.zeros(0, dtype=np.float64)
        started = perf_counter()
        values = np.asarray(self.evaluate(positions), dtype=np.float64).reshape(-1)
        self.leaf_seconds += perf_counter() - started
        return values

    def _row(self, status: str, stage: int, **more: Any) -> dict[str, Any]:  # noqa: ANN401
        return {"d": self.decision, "t": self.turn, "s": status, "st": stage, "c": 0.0, **more}

    def _stage(self, result: Any, landed: int, landed_position: Any, stage: int) -> None:  # noqa: ANN401
        """Scores one chance stage: ``result`` a full engine turn (`PortTurn` or a
        `ResumedTurn`), ``landed`` the index drawn over its branches then its pauses."""
        weights = [float(w) for w in [*result.branches, *result.suspended]]
        nb, npause = len(result.branches), len(result.suspended)
        if not weights or sum(weights) <= 0 or landed >= len(weights):
            self.stages.append(self._row("empty", stage, nb=nb, np=npause))
            return
        outcomes = list(result.outcomes or [])
        if len(outcomes) != nb:
            self.stages.append(self._row("empty", stage, nb=nb, np=npause))
            return
        if landed < nb and landed_position is not None and (
            outcomes[landed].position.to_json() != landed_position.to_json()
        ):
            # The index the game drew is not the branch it played: say so, correct nothing.
            self.stages.append(self._row("mismatch", stage, nb=nb, np=npause))
            return
        values = np.concatenate([self._score([o.position for o in outcomes]), np.zeros(npause)])
        paused = [False] * nb + [True] * npause
        c, expected = neutral_correction(values, weights, paused, landed)
        status = "paused" if landed >= nb else "exact" if stage == 0 else "resumed"
        row = self._row(status, stage, nb=nb, np=npause, x=bool(result.exact))
        row["c"] = c
        if landed < nb:
            row["v"] = float(values[landed])
        if not math.isnan(expected):
            row["e"] = expected
        row["p"] = weights[landed] / sum(weights)
        self.stages.append(row)


_SINK: ContextVar[Ledger | None] = ContextVar("pokeuraou_luck", default=None)


@contextmanager
def collecting(evaluate: Callable[[list[Any]], np.ndarray], name: str) -> Iterator[Ledger]:
    """Gathers one game's luck inside the block, scored by ``evaluate`` (side 0's win
    probability of a true position). Nothing is gathered outside one."""
    ledger = Ledger(evaluate, name)
    token = _SINK.set(ledger)
    try:
        yield ledger
    finally:
        _SINK.reset(token)


def active() -> bool:
    return _SINK.get() is not None


def charge(seconds: float) -> None:
    """Adds work done for the ledger outside its hooks (a read's root matrix decoded) to
    its ``seconds``."""
    ledger = _SINK.get()
    if ledger is not None:
        ledger.seconds += seconds


def saw_mixtures(
    decision: int,
    turn: int,
    rows: Sequence[str],
    own: Sequence[float],
    cols: Sequence[str],
    foe: Sequence[float],
    drawn: tuple[str, str],
    matrices: Sequence[tuple[Sequence[str], Sequence[str], np.ndarray]],
    *,
    status: str | None = None,
) -> None:
    """A move decision's two mixtures (side 0's over ``rows``, side 1's over ``cols``), the
    pair drawn and the matrices that price it (side 0's value). ``status`` set (``fallback``)
    leaves the decision uncorrected. Opens the decision's chance stages."""
    ledger = _SINK.get()
    if ledger is None:
        return
    started = perf_counter()
    ledger.decision, ledger.turn, ledger.stage = decision, turn, 0
    if status is not None:
        term = ActionTerm(status, 0.0, 0, 0.0, 0.0)
    else:
        term = action_correction(rows, own, cols, foe, drawn, matrices)
    ledger.actions.append({"d": decision, "s": term.status, "n": term.pairs, "c": term.c,
                           "c0": term.c0, "c1": term.c1, "drawn": list(drawn)})
    ledger.seconds += perf_counter() - started


def saw_turn(
    reg: Any,  # noqa: ANN401
    pos: Any,  # noqa: ANN401
    chosen: Sequence[Any],
    counts: np.ndarray,
    index: int,
    landed: Any = None,  # noqa: ANN401
) -> None:
    """The turn `_advance_turn` drew outcome ``index`` of, from the exact weights ``counts``;
    ``landed`` the position it played when that was a branch (a check on the index).
    ``chosen`` is the pair played; a pair other than the one `saw_mixtures` was told was
    drawn sets that decision's action term to zero (``unplayed``)."""
    ledger = _SINK.get()
    if ledger is None:
        # Counted under a profile only: the hook was reached and did nothing.
        timing.count("luck.off")
        return
    from . import engine
    from .chance import ChanceConfig

    started = perf_counter()
    played = [a.to_choice() for a in chosen]
    if ledger.actions and ledger.actions[-1]["d"] == ledger.decision and (
        ledger.actions[-1]["drawn"] != played and ledger.actions[-1]["s"] != "fallback"
    ):
        row = ledger.actions[-1]
        row.update({"s": "unplayed", "c": 0.0, "c0": 0.0, "c1": 0.0})
    ledger.turns += 1
    try:
        result = engine.turn(reg, pos, list(chosen), ChanceConfig.exact(), full=True)
    except engine.EngineRefused:
        ledger.stages.append(ledger._row("refused", 0, nb=0, np=0))  # noqa: SLF001
        ledger.port_seconds += perf_counter() - started
        ledger.seconds += perf_counter() - started
        return
    ledger.port_seconds += perf_counter() - started
    same = np.array_equal(
        np.asarray([*result.branches, *result.suspended], dtype=np.float64),
        np.asarray(counts, dtype=np.float64),
    )
    if not same:
        # Not the distribution the game drew from: leave it (decided before the draw).
        ledger.stages.append(ledger._row(  # noqa: SLF001
            "weights", 0, nb=len(result.branches), np=len(result.suspended)))
    else:
        ledger._stage(result, index, landed, 0)  # noqa: SLF001
    ledger.seconds += perf_counter() - started


def saw_resumed(result: Any, index: int) -> None:  # noqa: ANN401
    """`_advance_turn` drew outcome ``index`` of a turn resumed after a mid-turn
    replacement (its weights are the vector the draw read)."""
    ledger = _SINK.get()
    if ledger is None:
        return
    started = perf_counter()
    ledger.stage += 1
    ledger._stage(result, index, None, ledger.stage)  # noqa: SLF001
    ledger.seconds += perf_counter() - started


def game_terms(block: dict[str, Any]) -> tuple[float, float, float, float]:
    """(C, A, A0, A1) of a game's ``aivat`` block, in side 0's units."""
    return (float(block["C"]), float(block["A"]), float(block.get("A0", 0.0)),
            float(block.get("A1", 0.0)))


__all__ = [
    "ACTION_STATUSES",
    "CHANCE_STATUSES",
    "ActionTerm",
    "Ledger",
    "action_correction",
    "active",
    "charge",
    "collecting",
    "game_terms",
    "neutral_correction",
    "saw_mixtures",
    "saw_resumed",
    "saw_turn",
]
