"""Stopping a paired match as soon as it has answered, instead of at a fixed count.

Every judgement this project makes is a match, and a match is 12,000 games -- a couple of
hours of the whole machine -- whatever the answer turns out to be. Most of those games
confirm an answer that was already plain: IKA-66's width 48 against 24 came back +21.7 Elo,
and a difference that size is visible long before the 12,000th game. The number of changes
that can be tried is set by the price of a match, and the price is set by the worst case.

Stockfish's fishtest had the same problem and answers it with a sequential probability
ratio test. Two hypotheses are fixed before the first game -- H0: the change is worth
`elo0`, H1: it is worth `elo1` -- and after every game pair the log-likelihood ratio of the
two is compared with Wald's bounds, ln(beta / (1 - alpha)) and ln((1 - beta) / alpha). The
run stops the first time it leaves them. A change worth `elo0` or less is passed with
probability at most `alpha`, one worth `elo1` or more is failed with probability at most
`beta`, and in between either answer is allowed.

**The unit is the pair, not the game.** A queued match plays game k twice with the arms
swapped (`tools/paired_result.py`), so what is independent is a pair's score for the tested
arm: 0 (lost both seats), 1/2 (split) or 1 (won both). That is fishtest's pentanomial model
with the draws taken out -- two games without draws have three joint outcomes, not five --
and it is the same three-point distribution fishtest's own code handles as L/D/W. Counting
the 2N games as independent would overstate the variance of a design where most pairs
split and the pairing is the reason the interval is narrow.

**The ratio is the generalised one.** Neither hypothesis says what the three outcome
probabilities are, only what their mean is, so each is represented by the most likely
distribution with that mean given the pairs seen so far. That maximum has a closed form up
to one scalar, the root of a "secular equation" (fishtest's `LLRcalc.MLE_expected`, after
Proposition 1.1 of the note it cites). With three outcomes the equation is a quadratic, so
it is solved exactly here instead of by a root finder, and a whole run is one vectorised
call. An outcome not yet seen counts as 1e-3 of a pair, as fishtest regularises, so that
the first pairs do not produce infinities.

**What it does not give: a size.** A run stopped at the first crossing stops more often on
a lucky stretch, so the estimate it ends with is biased away from zero, the more so the
earlier it stopped. A decision -- ship it or not -- is what the test answers. Anything that
needs the number itself (a conversion rate such as IKA-66's +2.50 a doubling, or a triangle
closed from three matches) keeps the fixed count.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .atomicfile import json_bytes, write_bytes_atomic

#: What a pair can score for the tested arm: lost both seats, split them, won both.
PAIR_SCORES = (0.0, 0.5, 1.0)

#: fishtest's `LLRcalc.regularize`: an outcome never seen counts as this much of a pair.
REGULARIZE = 1e-3

#: The files a match writes its games to: `match_queue` workers, and the older seeded runs
#: `tools/paired_result.py` also reads.
GAME_FILES = ("games-*worker*.jsonl", "games-seed*.jsonl")


def expected_score(elo: float) -> float:
    """The logistic scale every Elo in this project is quoted on: +10 is 51.44%."""
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def elo_of(score: float) -> float:
    """The inverse of `expected_score`, infinite at 0 and 1."""
    if not 0.0 < score < 1.0:
        return math.copysign(math.inf, score - 0.5)
    return -400.0 * math.log10(1.0 / score - 1.0)


def bounds(alpha: float, beta: float) -> tuple[float, float]:
    """Wald's thresholds: at or below the first H0 is accepted, at or above the second H1."""
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def _regularised(counts: np.ndarray | Sequence[float]) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64)
    if c.shape[-1] != len(PAIR_SCORES):
        raise ValueError(f"counts must end in an axis of {len(PAIR_SCORES)}, got {c.shape}")
    return np.where(c == 0, REGULARIZE, c)


def _log_likelihood(freqs: np.ndarray, s: float) -> np.ndarray:
    """Per pair: the log-likelihood of the most likely distribution with mean `s`, less that
    of the empirical distribution `freqs` itself -- so never above zero, and zero exactly
    when the empirical mean already is `s`.

    The maximiser is `p_i = f_i / (1 + x d_i)` with `d_i = a_i - s`, where `x` is the root of
    `sum_i f_i d_i / (1 + x d_i) = 0` on the interval that keeps every `1 + x d_i` positive,
    `(-1 / d_2, -1 / d_0)`. The left side falls monotonically from +inf to -inf across that
    interval, so the root is unique; multiplied by the product of the (positive)
    denominators it is `a x^2 + b x + c = 0`, and the root is whichever of the two lies
    inside.
    """
    if not 0.0 < s < 1.0:
        raise ValueError(f"a mean score must lie strictly inside (0, 1), got {s}")
    d = np.asarray(PAIR_SCORES) - s
    f0, f1, f2 = freqs[..., 0], freqs[..., 1], freqs[..., 2]
    a = d[0] * d[1] * d[2]
    b = f0 * d[0] * (d[1] + d[2]) + f1 * d[1] * (d[0] + d[2]) + f2 * d[2] * (d[0] + d[1])
    c = f0 * d[0] + f1 * d[1] + f2 * d[2]
    if abs(a) < 1e-15:
        # s = 1/2, which is H0 whenever elo0 is 0: the middle outcome drops out and the
        # equation is linear. `b` is -(f_0 + f_2) / 4 there, never zero once regularised.
        x = -c / b
    else:
        root = np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))
        # The two roots without the cancellation of the textbook formula: q / a and c / q.
        q = -0.5 * (b + np.where(b >= 0.0, root, -root))
        with np.errstate(divide="ignore", invalid="ignore"):
            near = np.where(q != 0.0, c / np.where(q != 0.0, q, 1.0), 0.0)
            far = q / a
        lo, hi = -1.0 / d[2], -1.0 / d[0]
        x = np.where((near > lo) & (near < hi), near, far)
    # `1 + x d_i` is positive on the interval; the clip only keeps a rounding error at its
    # very edge (a regularised cell the root nearly empties) from reaching log(0).
    shifted = np.maximum(x[..., None] * d, np.nextafter(-1.0, 0.0))
    return -(freqs * np.log1p(shifted)).sum(axis=-1)


def llr(counts: np.ndarray | Sequence[float], elo0: float, elo1: float) -> np.ndarray:
    """The generalised log-likelihood ratio of H1 (mean score at `elo1`) over H0 (at `elo0`).

    `counts` is `(..., 3)`: pairs the tested arm lost, split and won. Vectorised over the
    leading axes, so a run's whole path -- the cumulative counts after each pair -- is one
    call. The same number fishtest's `LLR_logistic(elo0, elo1, [lost, split, won])` gives.
    """
    c = _regularised(counts)
    n = c.sum(axis=-1)
    f = c / n[..., None]
    return n * (
        _log_likelihood(f, expected_score(elo1)) - _log_likelihood(f, expected_score(elo0))
    )


def llr_normal(counts: np.ndarray | Sequence[float], elo0: float, elo1: float) -> np.ndarray:
    """fishtest's `LLR_alt2`: the same ratio to second order in the effect,
    `n (s1 - s0) (2 mean - s0 - s1) / (2 var)`. Kept as a check on `llr`, which it should
    shadow closely at the sizes this project tests."""
    c = _regularised(counts)
    n = c.sum(axis=-1)
    f = c / n[..., None]
    values = np.asarray(PAIR_SCORES)
    mean = (f * values).sum(axis=-1)
    var = (f * (values - mean[..., None]) ** 2).sum(axis=-1)
    s0, s1 = expected_score(elo0), expected_score(elo1)
    return n * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * var)


def slot(score: float) -> int:
    """Which of the three outcomes a pair score is."""
    for index, value in enumerate(PAIR_SCORES):
        if score == value:
            return index
    raise ValueError(f"a pair scores 0, 1/2 or 1 for the tested arm, not {score!r}")


def cumulative_counts(scores: Sequence[float]) -> np.ndarray:
    """`(n, 3)`: the lost / split / won counts after each pair, in the order given."""
    slots = np.fromiter((slot(s) for s in scores), dtype=np.int64, count=len(scores))
    return np.eye(len(PAIR_SCORES), dtype=np.int64)[slots].cumsum(axis=0)


@dataclass(frozen=True)
class Stop:
    """Where a sequence of pairs left the bounds, or where it ran out without doing so."""

    #: Pairs consumed: the one that crossed included, or every pair when none did.
    pairs: int
    #: "H1" (worth `elo1`), "H0" (worth `elo0`), or None when the pairs ran out first.
    decision: str | None
    llr: float


def first_crossing(path: np.ndarray, lower: float, upper: float) -> Stop:
    """The first index at which a log-likelihood path leaves `(lower, upper)`."""
    path = np.asarray(path, dtype=np.float64)
    if path.size == 0:
        return Stop(0, None, 0.0)
    crossed = np.flatnonzero((path >= upper) | (path <= lower))
    if crossed.size == 0:
        return Stop(int(path.size), None, float(path[-1]))
    at = int(crossed[0])
    return Stop(at + 1, "H1" if path[at] >= upper else "H0", float(path[at]))


def replay(
    scores: Sequence[float],
    elo0: float,
    elo1: float,
    *,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> Stop:
    """Where a test registered before the first pair would have stopped this sequence."""
    if not scores:
        return Stop(0, None, 0.0)
    lower, upper = bounds(alpha, beta)
    return first_crossing(llr(cumulative_counts(scores), elo0, elo1), lower, upper)


def simulate(
    probabilities: Sequence[float],
    elo0: float,
    elo1: float,
    *,
    alpha: float = 0.05,
    beta: float = 0.05,
    cap: int,
    runs: int,
    rng: np.random.Generator,
    block: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """`runs` independent tests on pairs drawn with `probabilities` (lost, split, won).

    Returns the pairs each consumed -- `cap` for one still undecided there -- and its
    decision: +1 for H1, -1 for H0, 0 for none. Paths are grown a block at a time and a run
    leaves as soon as it crosses, because the ratio is the expensive part and most runs
    stop long before the cap: evaluating every path to the end did four times the work for
    the same answer.
    """
    lower, upper = bounds(alpha, beta)
    eye = np.eye(len(PAIR_SCORES), dtype=np.int64)
    stops = np.full(runs, cap, dtype=np.int64)
    decisions = np.zeros(runs, dtype=np.int64)
    counts = np.zeros((runs, len(PAIR_SCORES)), dtype=np.int64)
    alive = np.arange(runs)
    step = 0
    while alive.size and step < cap:
        width = min(block, cap - step)
        draws = rng.choice(len(PAIR_SCORES), size=(alive.size, width), p=probabilities)
        path_counts = counts[alive][:, None, :] + eye[draws].cumsum(axis=1)
        path = llr(path_counts, elo0, elo1)
        crossed = (path >= upper) | (path <= lower)
        hit = crossed.any(axis=1)
        first = crossed.argmax(axis=1)
        done = alive[hit]
        stops[done] = step + first[hit] + 1
        decisions[done] = np.where(path[hit, first[hit]] >= upper, 1, -1)
        counts[alive] = path_counts[:, -1, :]
        alive = alive[~hit]
        step += width
    return stops, decisions


# -- the normal-approximation test on AIVAT-corrected pairs ---------------------------------

#: The burn-in of the normal GSPRT on corrected pair scores (IKA-193 §3.3): without one the
#: test stopped at the second pair as its variance estimate collapsed (alpha and beta 6-28%);
#: with 30 they were 4.1-5.7%. The 30 was chosen after looking at the data, which the record
#: says; it stays registered as it is.
AIVAT_BURN_IN = 30

#: A variance at or below this holds the ratio at zero (a run of identical scores).
VAR_FLOOR = 1e-12

#: The corrected variance the LLR reads is at least this share of the raw pairs' variance:
#: AIVAT may cut the variance at most 20x. Real matches cut it 2.5-6x (ratio 0.16-0.40), so
#: the floor never engages there; between near-identical arms the control variates cancel
#: almost everything (var ~1e-6 against ~0.15 raw) and, unfloored, one pair moved the LLR by
#: hundreds (match_queue: -431 at 30 pairs, calibrated alpha/beta 0%).
AIVAT_REL_VAR_FLOOR: float = 0.05


def _usable_raw(var_raw: float | None) -> bool:
    return var_raw is not None and math.isfinite(var_raw) and var_raw > 0.0


def effective_aivat_variance(
    var_corr: float, var_raw: float | None = None, *, rel_floor: float = AIVAT_REL_VAR_FLOOR,
    abs_floor: float = VAR_FLOOR,
) -> float:
    """The variance the normal LLR divides by: ``max(var_corr, rel_floor * var_raw,
    abs_floor)``, or ``max(var_corr, abs_floor)`` without a usable raw variance."""
    if _usable_raw(var_raw):
        assert var_raw is not None
        return max(float(var_corr), rel_floor * float(var_raw), abs_floor)
    return max(float(var_corr), abs_floor)


def aivat_variance_floored(
    var_corr: float, var_raw: float | None, *, rel_floor: float = AIVAT_REL_VAR_FLOOR,
) -> bool:
    """Whether the relative floor of `effective_aivat_variance` replaced ``var_corr``."""
    return _usable_raw(var_raw) and rel_floor * float(var_raw) > float(var_corr)  # type: ignore[arg-type]


def normal_llr(
    n: np.ndarray | float, mean: np.ndarray | float, var: np.ndarray | float,
    elo0: float, elo1: float, burn: int = AIVAT_BURN_IN,
    var_raw: np.ndarray | float | None = None, *, rel_floor: float = AIVAT_REL_VAR_FLOOR,
) -> np.ndarray:
    """fishtest's `LLR_alt2` on continuous pair scores: ``n (s1 - s0) (2 mean - s0 - s1) /
    (2 var)`` with the population variance, held at zero while ``n <= burn`` or the variance
    is at most `VAR_FLOOR`. With ``var_raw`` (the raw pairs' population variance) the
    variance is `effective_aivat_variance`'s, elementwise. The one formula the live test and
    a replay both use."""
    s0, s1 = expected_score(elo0), expected_score(elo1)
    n_arr = np.asarray(n, dtype=np.float64)
    var_arr = np.asarray(var, dtype=np.float64)
    if var_raw is not None:
        raw_arr = np.asarray(var_raw, dtype=np.float64)
        usable = np.isfinite(raw_arr) & (raw_arr > 0.0)
        var_arr = np.where(usable, np.maximum(var_arr, rel_floor * np.where(usable, raw_arr, 0.0)),
                           var_arr)
    held = (n_arr <= burn) | (var_arr <= VAR_FLOOR)
    safe = np.where(held, 1.0, var_arr)
    value = n_arr * (s1 - s0) * (2.0 * np.asarray(mean, dtype=np.float64) - s0 - s1) / (2.0 * safe)
    return np.where(held, 0.0, value)


def _running_mean_var(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, mean, population variance) after each element along the last axis, the sums
    taken about each path's first value (cancellation at rounding level)."""
    n = np.arange(1, values.shape[-1] + 1, dtype=np.float64)
    first = values[..., :1]
    d = values - first
    mean_d = np.cumsum(d, axis=-1) / n
    var = np.maximum(np.cumsum(d * d, axis=-1) / n - mean_d * mean_d, 0.0)
    return n, mean_d + first, var


def llr_normal_path(
    x: Sequence[float] | np.ndarray, elo0: float, elo1: float, burn: int = AIVAT_BURN_IN,
    raw: Sequence[float] | np.ndarray | None = None, *, rel_floor: float = AIVAT_REL_VAR_FLOOR,
) -> np.ndarray:
    """`normal_llr` after each pair of ``x``, in order: the whole path in one call (along the
    last axis, so many paths at once). The running sums are taken about each path's first
    score, which keeps the variance's cancellation at rounding level (the live test's
    Welford sums agree to about 1e-12). ``raw``, the same pairs' raw scores (same shape),
    turns on the relative variance floor."""
    values = np.asarray(x, dtype=np.float64)
    if values.shape[-1] == 0:
        return np.zeros(values.shape, dtype=np.float64)
    n, mean, var = _running_mean_var(values)
    var_raw = None
    if raw is not None:
        raw_values = np.asarray(raw, dtype=np.float64)
        if raw_values.shape != values.shape:
            raise ValueError(f"raw has shape {raw_values.shape}, the corrected {values.shape}")
        var_raw = _running_mean_var(raw_values)[2]
    return normal_llr(n, mean, var, elo0, elo1, burn, var_raw, rel_floor=rel_floor)


@dataclass
class NormalSprt:
    """The normal-approximation GSPRT on AIVAT-corrected pair scores, fed one pair at a time
    (Welford running sums), with its burn-in. A corrected score is not clamped to [0, 1]:
    clamping would bias the mean."""

    elo0: float
    elo1: float
    alpha: float = 0.05
    beta: float = 0.05
    burn: int = AIVAT_BURN_IN
    #: The leaf that scored the chance term's outcomes (its name), fixed before the run.
    reference_leaf: str | None = None
    #: Where the action term's Q came from (``search``: the two seats' own root matrices).
    q_source: str = "search"
    #: The chance term's expectation: ``exact`` (the enumerated weights) or a sample count.
    samples: str | int = "exact"
    #: `AIVAT_REL_VAR_FLOOR`; engages only while every pair came with its raw score.
    rel_floor: float = AIVAT_REL_VAR_FLOOR
    n: int = 0
    _mean: float = 0.0
    _m2: float = 0.0
    #: Pairs fed with their raw score, and the raw scores' Welford sums.
    _raw_n: int = 0
    _raw_mean: float = 0.0
    _raw_m2: float = 0.0

    def __post_init__(self) -> None:
        if not self.elo1 > self.elo0:
            raise ValueError(f"elo1 must exceed elo0, got ({self.elo0}, {self.elo1})")
        if not (0.0 < self.alpha < 0.5 and 0.0 < self.beta < 0.5):
            raise ValueError(f"alpha and beta are error rates below 1/2: {self.alpha}, {self.beta}")
        if not 0.0 <= self.rel_floor < 1.0:
            raise ValueError(f"rel_floor is a share of the raw variance in [0, 1): {self.rel_floor}")
        self.lower, self.upper = bounds(self.alpha, self.beta)

    @property
    def pairs(self) -> int:
        return self.n

    def add(self, score: float, raw: float | None = None) -> None:
        """One pair's corrected score, and its raw score when the caller has it (the
        relative variance floor needs the raw score of every pair)."""
        x = float(score)
        self.n += 1
        delta = x - self._mean
        self._mean += delta / self.n
        self._m2 += delta * (x - self._mean)
        if raw is not None:
            r = float(raw)
            self._raw_n += 1
            delta = r - self._raw_mean
            self._raw_mean += delta / self._raw_n
            self._raw_m2 += delta * (r - self._raw_mean)

    @property
    def mean(self) -> float:
        return self._mean if self.n else math.nan

    @property
    def var(self) -> float:
        """The population variance (ddof 0), as `LLR_alt2` reads it."""
        return max(self._m2 / self.n, 0.0) if self.n else math.nan

    @property
    def var_raw(self) -> float | None:
        """The raw pairs' population variance, or None unless every pair came with its raw
        score."""
        if not self.n or self._raw_n != self.n:
            return None
        return max(self._raw_m2 / self.n, 0.0)

    @property
    def var_eff(self) -> float:
        """The variance the LLR divides by (`effective_aivat_variance`)."""
        if not self.n:
            return math.nan
        return effective_aivat_variance(self.var, self.var_raw, rel_floor=self.rel_floor)

    @property
    def var_floored(self) -> bool:
        """Whether the relative floor replaced the corrected variance."""
        return bool(self.n) and aivat_variance_floored(self.var, self.var_raw,
                                                       rel_floor=self.rel_floor)

    @property
    def llr(self) -> float:
        if not self.n:
            return 0.0
        return float(normal_llr(self.n, self._mean, self.var, self.elo0, self.elo1, self.burn,
                                self.var_raw, rel_floor=self.rel_floor))

    @property
    def decision(self) -> str | None:
        if not self.n:
            return None
        value = self.llr
        if value >= self.upper:
            return "H1"
        if value <= self.lower:
            return "H0"
        return None

    def registration(self) -> dict[str, Any]:
        return {
            "rule": "normal-approximation GSPRT (fishtest LLR_alt2, population variance) on "
            "AIVAT-corrected pair scores, chance + action terms, unclamped",
            "elo0": self.elo0,
            "elo1": self.elo1,
            "alpha": self.alpha,
            "beta": self.beta,
            "bounds": [self.lower, self.upper],
            "burnIn": self.burn,
            "referenceLeaf": self.reference_leaf,
            "qSource": self.q_source,
            "samples": self.samples,
            "relVarFloor": self.rel_floor,
            "unit": "pair: the tested arm's corrected mean score over the two seats of one game",
        }


@dataclass(frozen=True)
class CorrectedPair:
    """One pair, raw and corrected, with what went into the correction.

    ``chance``, ``action0`` and ``action1`` are the pair's mean corrections in the tested
    arm's units (``corrected`` is ``raw`` less their sum, up to rounding). ``cluster`` holds
    the pair's terms summed over its two games in side 0's units (``C``, ``CR`` the resumed
    stages' part of ``C``, ``A0``, ``A1``): what the pair-clustered bias tests read."""

    index: int
    raw: float
    corrected: float
    chance: float
    action0: float
    action1: float
    cluster: dict[str, float]
    status: dict[str, int]


def corrected_seat(won: float, tested_at_side0: bool, block: dict[str, Any]) -> float:
    """One seat's corrected score: ``won - sigma (C + A)``, sigma +1 when the tested arm sat
    on side 0 (the terms are in side 0's units)."""
    total = float(block["C"]) + float(block["A"])
    return won - total if tested_at_side0 else won + total


def corrected_pair(index: int, seats: dict[int, tuple[float, dict[str, Any]]]) -> CorrectedPair:
    """A pair from its two seats: side the tested arm sat on -> (won, the game's ``aivat``
    block)."""
    corrected = [corrected_seat(seats[s][0], s == 0, seats[s][1]) for s in (0, 1)]
    sign = {0: 1.0, 1: -1.0}
    chance = sum(sign[s] * float(seats[s][1]["C"]) for s in (0, 1)) / 2.0
    a0 = sum(sign[s] * float(seats[s][1].get("A0", 0.0)) for s in (0, 1)) / 2.0
    a1 = sum(sign[s] * float(seats[s][1].get("A1", 0.0)) for s in (0, 1)) / 2.0
    cluster = {
        key: sum(float(seats[s][1].get(key, 0.0)) for s in (0, 1))
        for key in ("C", "CR", "A0", "A1")
    }
    status: dict[str, int] = defaultdict(int)
    for s in (0, 1):
        for k, v in (seats[s][1].get("status") or {}).items():
            status[k] += int(v)
    return CorrectedPair(
        index=index, raw=(seats[0][0] + seats[1][0]) / 2.0,
        corrected=(corrected[0] + corrected[1]) / 2.0, chance=chance, action0=a0, action1=a1,
        cluster=cluster, status=dict(status),
    )


#: Every coverage key a report names, zero where nothing had it (``mc`` is the Rust
#: worker's sampled chance term, Part 2).
COVERAGE_KEYS = ("exact", "resumed", "mc", "paused", "weights", "refused", "empty", "mismatch",
                 "corrected", "pure", "uncovered", "undrawn", "fallback", "unplayed", "forced")


def _z(values: np.ndarray) -> float | None:
    """The mean over its standard error (ddof 1), or None when it has no spread."""
    if values.size < 2:
        return None
    sd = float(values.std(ddof=1))
    if sd <= 0:
        return None
    return float(values.mean() / (sd / math.sqrt(values.size)))


def _var_ratio(x: np.ndarray, raw_var: float) -> float | None:
    return float(x.var(ddof=1) / raw_var) if raw_var > 0 else None


def _elo_interval(x: np.ndarray, z: float = 1.96) -> dict[str, Any]:
    n = x.size
    mean = float(x.mean())
    half = z * float(x.std(ddof=1)) / math.sqrt(n) if n > 1 else math.nan
    clip = lambda v: min(max(v, 1e-9), 1 - 1e-9)  # noqa: E731
    return {
        "mean": round(mean, 6),
        "elo": round(elo_of(clip(mean)), 2),
        "low": round(elo_of(clip(mean - half)), 2) if n > 1 else None,
        "high": round(elo_of(clip(mean + half)), 2) if n > 1 else None,
    }


def aivat_statistics(pairs: Sequence[CorrectedPair]) -> dict[str, Any]:
    """What corrected pairs say beside their raw scores (IKA-193 §0.2, the spec's §1.6):

    - the variance ratio ``var(corrected) / var(raw)`` (ddof 1; "pairs for the same
      interval" is that ratio, the effective-sample multiplier its inverse), and the same
      with the chance term only (``ratioC``) and the action term only (``ratioA``), and
      the correlation of the two terms (``corrCA``);
    - the bias tests: z of each term's pair-clustered sum in side 0's units (``zC``,
      ``zCResumed``, ``zA0``, ``zA1``). The two games of a pair share teams, seed and draws,
      so a pair is the independent unit; their terms are summed before the test;
    - the raw and corrected Elo, and the coverage counts by status;
    - ``varEff``, the corrected variance under `effective_aivat_variance`, and
      ``varFloored``, whether its relative floor engaged."""
    n = len(pairs)
    coverage = dict.fromkeys(COVERAGE_KEYS, 0)
    for p in pairs:
        for k, v in p.status.items():
            coverage[k] = coverage.get(k, 0) + int(v)
    out: dict[str, Any] = {"pairs": n, "coverage": coverage}
    if not n:
        return out
    raw = np.asarray([p.raw for p in pairs], dtype=np.float64)
    cor = np.asarray([p.corrected for p in pairs], dtype=np.float64)
    chance = np.asarray([p.chance for p in pairs], dtype=np.float64)
    action = np.asarray([p.action0 + p.action1 for p in pairs], dtype=np.float64)
    out["rawMean"] = float(raw.mean())
    out["correctedMean"] = float(cor.mean())
    out["rawElo"] = _elo_interval(raw)
    out["correctedElo"] = _elo_interval(cor)
    if n < 2:
        return out
    var_raw = float(raw.var(ddof=1))
    out["varRaw"] = var_raw
    out["varCorrected"] = float(cor.var(ddof=1))
    out["ratio"] = _var_ratio(cor, var_raw)
    out["varEff"] = effective_aivat_variance(out["varCorrected"], var_raw)
    out["varFloored"] = aivat_variance_floored(out["varCorrected"], var_raw)
    out["ratioC"] = _var_ratio(raw - chance, var_raw)
    out["ratioA"] = _var_ratio(raw - action, var_raw)
    corr = None
    if chance.std() > 0 and action.std() > 0:
        corr = float(np.corrcoef(chance, action)[0, 1])
    out["corrCA"] = corr
    for key, name in (("C", "zC"), ("CR", "zCResumed"), ("A0", "zA0"), ("A1", "zA1")):
        out[name] = _z(np.asarray([p.cluster.get(key, 0.0) for p in pairs], dtype=np.float64))
    return out


@dataclass
class Sprt:
    """A test registered before its first pair and fed one pair at a time."""

    elo0: float
    elo1: float
    alpha: float = 0.05
    beta: float = 0.05
    counts: list[int] = field(default_factory=lambda: [0, 0, 0])

    def __post_init__(self) -> None:
        if not self.elo1 > self.elo0:
            raise ValueError(f"elo1 must exceed elo0, got ({self.elo0}, {self.elo1})")
        if not (0.0 < self.alpha < 0.5 and 0.0 < self.beta < 0.5):
            raise ValueError(f"alpha and beta are error rates below 1/2: {self.alpha}, {self.beta}")
        self.lower, self.upper = bounds(self.alpha, self.beta)

    @property
    def pairs(self) -> int:
        return sum(self.counts)

    def add(self, score: float) -> None:
        self.counts[slot(score)] += 1

    @property
    def llr(self) -> float:
        return float(llr(self.counts, self.elo0, self.elo1)) if self.pairs else 0.0

    @property
    def decision(self) -> str | None:
        if not self.pairs:
            return None
        value = self.llr
        if value >= self.upper:
            return "H1"
        if value <= self.lower:
            return "H0"
        return None

    def registration(self) -> dict[str, Any]:
        """What was fixed before the first game, in the shape `sprt.json` keeps it."""
        return {
            "elo0": self.elo0,
            "elo1": self.elo1,
            "alpha": self.alpha,
            "beta": self.beta,
            "bounds": [self.lower, self.upper],
            "unit": "pair: the tested arm's mean score over the two seats of one game",
        }


# -- reading the pairs out of a match's records --------------------------------------------

_OUTCOME = re.compile(rb'"outcome":\s*(null|-?[0-9][0-9.eE+-]*)')
_PROVENANCE = b'"provenance":'

#: (outcome, gameIndex, provenance.seat, seatIndex) -- all a pair needs from a record.
Fields = tuple[Any, Any, Any, Any]


def fields_of_record(game: dict[str, Any]) -> Fields:
    """The reference reading: from a record parsed whole."""
    return (
        game.get("outcome"),
        game.get("gameIndex"),
        (game.get("provenance") or {}).get("seat"),
        game.get("seatIndex"),
    )


def fields_of_line(line: bytes) -> Fields:
    """The same four fields without parsing the record.

    A match record is about 120 KB and four fields of it matter here. `json.loads` on a
    12,000-game directory is 1.4 GB of Python objects: measured 4 MB/s at below-normal
    priority on a machine another match was saturating, against 245 MB/s for finding the
    fields directly. The layout is `write_game`'s: `outcome` is near the head, before the
    decisions, and `provenance` and the index come after everything else, so the tail from
    `"provenance":` is itself the end of a JSON object. `PairTail` checks the first record
    of every file against `fields_of_record`, so a change of layout fails loudly instead of
    pairing the wrong games. A line without that tail is parsed whole.
    """
    at = line.rfind(_PROVENANCE)
    head = _OUTCOME.search(line)
    if at < 0 or head is None:
        return fields_of_record(json.loads(line))
    try:
        # A `provenance` nested anywhere but at the end leaves unbalanced braces behind
        # it, so this fails loudly rather than reading the wrong seat.
        tail = json.loads(b"{" + line[at:])
    except json.JSONDecodeError as error:
        raise ValueError(
            "the record does not end with its provenance, so its fields cannot be read by "
            f"position ({error}): the record layout has changed"
        ) from error
    raw = head.group(1)
    return (
        None if raw == b"null" else float(raw),
        tail.get("gameIndex"),
        (tail.get("provenance") or {}).get("seat"),
        tail.get("seatIndex"),
    )


def aivat_of_line(line: bytes) -> dict[str, Any] | None:
    """A record's ``aivat`` block (the in-game AIVAT terms), or None. Read from the tail
    after ``"provenance":`` where the record has one (`fields_of_line`'s reading), else from
    the record parsed whole."""
    at = line.rfind(_PROVENANCE)
    if at >= 0:
        try:
            tail = json.loads(b"{" + line[at:])
        except json.JSONDecodeError:
            tail = {}
        if "aivat" in tail:
            return tail["aivat"]
    return json.loads(line).get("aivat")


def entry(fields: Fields) -> tuple[int, int, float] | None:
    """`tools/paired_result.py`'s reading of one record: the game index, the side the tested
    arm sat on, and 1.0 if it won that seat -- or None for a record with no index (a run from
    before 2026-09-19) or no outcome.

    `provenance.seat` names the side ("<arm> = side 0"). `outcome` is side 0's result, so it
    is flipped for side 1, and a tie is nobody's win, as the worker's own tally counts it.
    """
    outcome, index, seat_label, seat_index = fields
    if outcome is None or index is None:
        return None
    tested_at_side0 = str(seat_label or "").endswith("side 0")
    if seat_index is not None and (int(seat_index) == 0) != tested_at_side0:
        raise ValueError(
            f"game {index}: seatIndex {seat_index} but provenance.seat {seat_label!r}"
        )
    outcome = float(outcome)
    won = outcome > 0.5 if tested_at_side0 else outcome < 0.5
    return int(index), 0 if tested_at_side0 else 1, float(won)


class PairTail:
    """The pairs of a match directory, read incrementally.

    One reader for a finished run and a running one: a replay reads everything once, and
    `StopWhenDecided` calls `poll` while the workers are still appending. Only complete
    lines are consumed -- a worker may be half way through writing one -- and each file is
    resumed from where the last poll stopped.
    """

    def __init__(self, directory: Path, *, verify: bool = True, aivat: bool = False) -> None:
        self.directory = Path(directory)
        self.verify = verify
        #: Read each record's ``aivat`` block too (`aivat_of_line`); a record without one
        #: stops the reading.
        self.aivat = aivat
        #: game index -> {side the tested arm sat on: 1.0 if it won that seat}
        self.seats: dict[int, dict[int, float]] = defaultdict(dict)
        #: With ``aivat``: game index -> {side: (won, the record's ``aivat`` block)}
        self.terms: dict[int, dict[int, tuple[float, dict[str, Any]]]] = defaultdict(dict)
        self.records = 0
        self.unindexed = 0
        self.ties = 0
        self._offsets: dict[Path, int] = {}
        self._verified: set[Path] = set()

    def poll(self) -> int:
        """Reads whatever was appended since the last call. Returns how many records."""
        seen = 0
        for pattern in GAME_FILES:
            for path in sorted(self.directory.glob(pattern)):
                seen += self._read(path)
        return seen

    def _read(self, path: Path) -> int:
        offset = self._offsets.get(path, 0)
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read()
        end = chunk.rfind(b"\n")
        if end < 0:
            return 0
        seen = 0
        for line in chunk[:end].split(b"\n"):
            if not line.strip():
                continue
            fields = fields_of_line(line)
            if self.verify and path not in self._verified:
                reference = fields_of_record(json.loads(line))
                if fields != reference:
                    raise ValueError(
                        f"{path}: reading the fields directly gave {fields}, parsing the "
                        f"record gave {reference}. The record layout has changed; fix "
                        "`fields_of_line` before trusting any pair read from it."
                    )
                self._verified.add(path)
            seen += 1
            self.records += 1
            if fields[0] == 0.5:
                self.ties += 1
            found = entry(fields)
            if found is None:
                self.unindexed += 1
                continue
            index, side, won = found
            self.seats[index][side] = won
            if self.aivat:
                block = aivat_of_line(line)
                if block is None:
                    raise ValueError(
                        f"{path}: game {index} has no `aivat` block -- was the match run "
                        "with --aivat?"
                    )
                self.terms[index][side] = (won, block)
        self._offsets[path] = offset + end + 1
        return seen

    def corrected(self, index: int) -> CorrectedPair | None:
        """With ``aivat``: the pair of game ``index``, raw and corrected, or None while
        either seat is missing."""
        seats = self.terms.get(index)
        if not seats or len(seats) != 2:
            return None
        return corrected_pair(index, seats)

    def pair(self, index: int) -> float | None:
        """The pair score of game `index`, or None while either seat is missing."""
        seats = self.seats.get(index)
        if not seats or len(seats) != 2:
            return None
        return (seats[0] + seats[1]) / 2.0

    def complete(self) -> list[tuple[int, float]]:
        """Every complete pair, in game-index order -- the order a queue hands games out,
        which is also the order `StopWhenDecided` consumes them in. Completion order would
        put the long games last and make an early stop a verdict on the short ones."""
        return [
            (index, (seats[0] + seats[1]) / 2.0)
            for index, seats in sorted(self.seats.items())
            if len(seats) == 2
        ]


#: What decides a run's stop: the trinomial test on the raw pairs (every gate), or the
#: normal test on the AIVAT-corrected pairs (``--sprt-aivat``; not a promotion gate).
DRIVES = ("trinomial", "aivat")

#: The tools whose ``--sprt-aivat`` may drive a stop. time_match passed its calibration
#: (AGENTS.md, 2026-12-01); match_queue has not: one near-identical pair of arms collapsed
#: the corrected variance there (LLR -431 at 30 pairs, alpha/beta 0%).
AIVAT_DRIVE_ALLOWED: frozenset[str] = frozenset({"time_match"})


def validate_aivat_flags(
    tool: str, *, aivat: bool, sprt_aivat: bool, gate: str | None = None,
    registered: bool | None = None,
) -> None:
    """Refuses AIVAT flags ``tool`` may not take (ValueError). ``--sprt-aivat`` drives the
    stop only in `AIVAT_DRIVE_ALLOWED`; elsewhere ``--aivat`` (shadow) is the way. With
    ``registered`` given (a test is registered: ``--sprt`` or ``--gate``), ``--sprt-aivat``
    without one is refused too. ``--sprt-aivat`` implies ``--aivat``, so ``aivat`` False
    is not an error."""
    del aivat  # implied by sprt_aivat; kept so callers name what they pass
    if not sprt_aivat:
        return
    if tool not in AIVAT_DRIVE_ALLOWED:
        allowed = ", ".join(sorted(AIVAT_DRIVE_ALLOWED))
        raise ValueError(
            f"--sprt-aivat is not allowed in {tool}: an AIVAT-driven stop is unlocked only "
            f"for {allowed}. Use --aivat to record the AIVAT test as a shadow beside the "
            "trinomial test until its calibration passes (AGENTS.md, AIVAT)"
            + (f"; --gate {gate} stays on the trinomial test" if gate else "")
        )
    if registered is False:
        raise ValueError(
            "--sprt-aivat drives the stop of a registered test: it needs --sprt or --gate")


def aivat_state(
    shadow: NormalSprt, drive: str, stopped_at: int | None, trail: Sequence[float],
    pairs: Sequence[CorrectedPair],
) -> dict[str, Any]:
    """The ``aivat`` block of a ``sprt.json``: the normal test's registration and state,
    where it decided first, and `aivat_statistics` of the pairs it read."""
    stats = aivat_statistics(pairs)
    return {
        "registered": shadow.registration(),
        "drive": drive,
        "decision": shadow.decision,
        "shadowStoppedAtPair": stopped_at,
        "pairs": shadow.pairs,
        "llr": shadow.llr,
        "llrTrail": list(trail),
        # What the live LLR divided by (population variances): None before the first pair.
        "varEff": shadow.var_eff if shadow.pairs else None,
        "varFloored": shadow.var_floored,
        "varRawLive": shadow.var_raw,
        **{k: stats.get(k) for k in (
            "rawMean", "correctedMean", "varRaw", "varCorrected", "ratio", "ratioC", "ratioA",
            "corrCA", "zC", "zCResumed", "zA0", "zA1", "coverage", "rawElo", "correctedElo")},
    }


class StopWhenDecided:
    """A `run_workers` monitor that ends a match as soon as its registered test decides.

    It consumes pairs strictly in game-index order and only once both seats of a game have
    been *resolved by the queue* -- finished (written, or discarded at the turn cap) or
    abandoned. That is what makes a live run stop at exactly the pair a replay of its
    records would: the prefix it has read is the prefix a replay reads, whatever order the
    workers happened to finish in. A game resolved with a seat missing is skipped, as
    `tools/paired_result.py` skips it.

    The queue is asked what is resolved *before* the files are read, so every index it
    reports has already been flushed to its worker's file: a worker writes the record
    before it tells the queue the index is done.
    """

    def __init__(
        self, directory: Path, test: Sprt, *, record: Path | None = None,
        shadow: NormalSprt | None = None, drive: str = "trinomial",
    ) -> None:
        if drive not in DRIVES:
            raise ValueError(f"drive is one of {DRIVES}, not {drive!r}")
        if drive == "aivat" and shadow is None:
            raise ValueError("an AIVAT-driven stop needs its normal test (shadow)")
        self.tail = PairTail(directory, aivat=shadow is not None)
        self.test = test
        self.record = record
        #: The normal GSPRT on the AIVAT-corrected pairs, fed the same pairs in the same
        #: order. It stops the run only when ``drive`` is ``aivat``; otherwise it is a
        #: shadow, its decision recorded beside the trinomial test's.
        self.shadow = shadow
        self.drive = drive
        self.shadow_trail: list[float] = []
        self.shadow_stopped_at: int | None = None
        self.corrected_pairs: list[CorrectedPair] = []
        self.next_game = 0
        self.skipped = 0
        self.trail: list[float] = []
        self.stopped_at: int | None = None
        #: Seat indices an earlier run of the same match resolved (`consume_existing`): a
        #: resumed run's queue only knows the indices it hands out itself.
        self.prior_resolved: set[int] = set()
        #: The `configs/shipped.json` gate the test was registered from, if any.
        self.gate: str | None = None

    def __call__(self, queue: Any) -> str | None:  # noqa: ANN401 - a workqueue.WorkQueue
        if self.stopped_at is not None:
            return None
        resolved = queue.resolved()
        if self.prior_resolved:
            resolved = resolved | self.prior_resolved
        before = self.next_game
        reason = self._advance(resolved)
        if reason is None and self.next_game != before:
            # Live progress: sprt.json follows the run, not only its registration and end.
            self.save()
        return reason

    def _advance(self, resolved: set[int]) -> str | None:
        """Consumes every pair whose two seats are in `resolved`, in game-index order, up to
        the first decision. Returns the stop's reason, or None."""
        self.tail.poll()
        while 2 * self.next_game in resolved and 2 * self.next_game + 1 in resolved:
            index = self.next_game
            score = self.tail.pair(index)
            self.next_game += 1
            if score is None:
                self.skipped += 1
                continue
            self.test.add(score)
            self.trail.append(round(self.test.llr, 4))
            if self.shadow is not None:
                got = self.tail.corrected(index)
                if got is None:
                    raise ValueError(f"game {index}: both seats scored but no AIVAT pair")
                self.corrected_pairs.append(got)
                self.shadow.add(got.corrected, raw=got.raw)
                self.shadow_trail.append(round(self.shadow.llr, 4))
                if self.shadow_stopped_at is None and self.shadow.decision is not None:
                    self.shadow_stopped_at = self.shadow.pairs
            reason = self._stop_reason()
            if reason is not None:
                self.stopped_at = self.test.pairs
                self.save()
                return reason
        return None

    def _stop_reason(self) -> str | None:
        if self.drive == "aivat":
            assert self.shadow is not None
            decision = self.shadow.decision
            if decision is None:
                return None
            return (
                f"AIVAT normal SPRT({self.shadow.elo0:+g}, {self.shadow.elo1:+g}) accepted "
                f"{decision} after {self.shadow.pairs} pairs ({2 * self.shadow.pairs} games), "
                f"LLR {self.shadow.llr:+.3f} (trinomial on the raw pairs {self.test.llr:+.3f})"
            )
        decision = self.test.decision
        if decision is None:
            return None
        return (
            f"SPRT({self.test.elo0:+g}, {self.test.elo1:+g}) accepted {decision} "
            f"after {self.test.pairs} pairs ({2 * self.test.pairs} games), "
            f"LLR {self.test.llr:+.3f}"
        )

    def matches_registration(self, existing: dict[str, Any]) -> list[str]:
        """The registered parameters of an earlier `state()` that differ from this test's.
        Empty when the earlier run registered the same test."""
        registered = existing.get("registered") or {}
        mine = self.test.registration()
        return [
            f"{key}: registered {registered.get(key)!r}, now {mine[key]!r}"
            for key in ("elo0", "elo1", "alpha", "beta")
            if registered.get(key) is None
            or not math.isclose(float(registered[key]), float(mine[key]), rel_tol=0.0,
                                abs_tol=1e-12)
        ]

    def load_existing(self, existing: dict[str, Any]) -> None:
        """Checks that an earlier run's `sprt.json` registered this same test; raises
        ValueError otherwise. A test is fixed before its first game, so a resume may not
        change it."""
        differences = self.matches_registration(existing)
        earlier = existing.get("aivat")
        if self.shadow is None and earlier:
            differences.append("aivat: registered, now off")
        elif self.shadow is not None and not earlier:
            differences.append("aivat: not registered, now on")
        elif self.shadow is not None and earlier:
            if earlier.get("registered") != json.loads(json.dumps(self.shadow.registration())):
                differences.append(
                    f"aivat test: registered {earlier.get('registered')!r}, now "
                    f"{self.shadow.registration()!r}")
            if earlier.get("drive", "trinomial") != self.drive:
                differences.append(f"drive: registered {earlier.get('drive')!r}, now {self.drive!r}")
        if differences:
            raise ValueError(
                "the existing sprt.json registered another test ("
                + "; ".join(differences) + "): a resume continues the registered test"
            )

    def consume_existing(self, resolved: Iterable[int]) -> str | None:
        """Replays the pairs an earlier run of this match already resolved, in game-index
        order, before the resumed queue starts. `resolved` is the seat indices whose records
        are on disk. Returns the stop's reason if the replay already decides."""
        if self.stopped_at is not None:
            return None
        self.prior_resolved = set(resolved)
        reason = self._advance(self.prior_resolved)
        if reason is None:
            self.save()
        return reason

    def state(self) -> dict[str, Any]:
        lost, split, won = self.test.counts
        registered = self.test.registration()
        if self.gate is not None:
            registered["gate"] = self.gate
        out = {
            "registered": registered,
            "decision": self.test.decision,
            "pairs": self.test.pairs,
            "games": 2 * self.test.pairs,
            "counts": {"lost": lost, "split": split, "won": won},
            "llr": self.test.llr,
            "skippedGames": self.skipped,
            "stoppedEarly": self.stopped_at is not None,
            "llrTrail": self.trail,
            "caution": "a sequentially stopped run's win rate is biased away from 50%; "
            "quote the decision, and play a fixed count for a size",
        }
        if self.shadow is not None:
            out["aivat"] = aivat_state(self.shadow, self.drive, self.shadow_stopped_at,
                                       self.shadow_trail, self.corrected_pairs)
        return out

    def save(self) -> None:
        if self.record is not None:
            write_bytes_atomic(self.record, json_bytes(self.state(), indent=1))


__all__ = [
    "AIVAT_BURN_IN",
    "AIVAT_DRIVE_ALLOWED",
    "AIVAT_REL_VAR_FLOOR",
    "COVERAGE_KEYS",
    "DRIVES",
    "GAME_FILES",
    "PAIR_SCORES",
    "REGULARIZE",
    "VAR_FLOOR",
    "CorrectedPair",
    "NormalSprt",
    "PairTail",
    "Sprt",
    "Stop",
    "StopWhenDecided",
    "aivat_of_line",
    "aivat_state",
    "aivat_statistics",
    "aivat_variance_floored",
    "bounds",
    "corrected_pair",
    "corrected_seat",
    "cumulative_counts",
    "effective_aivat_variance",
    "elo_of",
    "entry",
    "expected_score",
    "fields_of_line",
    "fields_of_record",
    "first_crossing",
    "llr",
    "llr_normal",
    "llr_normal_path",
    "normal_llr",
    "replay",
    "simulate",
    "slot",
    "validate_aivat_flags",
]
