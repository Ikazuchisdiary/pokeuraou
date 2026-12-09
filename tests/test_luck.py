"""The AIVAT terms (`pokeuraou.luck`, IKA-193 restored for Phase 2-B) and the root matrix
they read (`humanplay.SolvedMove.root_q`).

Each term must average to zero over the draw it corrects -- that is the whole of its
unbiasedness -- and each check here has a positive control that breaks exactly the
property it names and must fail:

- the chance term over the engine's weights, pauses included (control: the pause weight
  left in the expectation's denominator);
- the action term over the two mixtures, and its two summands over their own draws
  (control: Q's expectation taken unweighted by the mixtures);
- the root matrix decoded from a deepened read's snapshot is `engine.batched_payoff`'s
  matrix in side 0's units for both reading sides (nothing refined at depth guard 1), and
  the depth-1 read's too (control: side 1's prices read without the transpose and sign);
- ``want_payoff`` leaves the depth-1 answer unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokeuraou import engine, humanplay, luck
from pokeuraou.action_filter import narrow
from pokeuraou.chance import ChanceConfig

from .test_humanplay import pool  # noqa: F401 - the fixture
from .test_portdeepen import _one_cell_a_step, _positions, served  # noqa: F401 - fixtures

# ------------------------------------------------------------------ the action term


def _random_decision(seed: int):  # noqa: ANN202
    rng = np.random.default_rng(seed)
    rows = [f"a{i}" for i in range(int(rng.integers(2, 6)))]
    cols = [f"b{j}" for j in range(int(rng.integers(2, 6)))]
    own = rng.random(len(rows)) * (rng.random(len(rows)) < 0.7)
    foe = rng.random(len(cols)) * (rng.random(len(cols)) < 0.7)
    own[0] = foe[0] = 0.3  # a support on both sides
    own[-1] = foe[-1] = 0.2
    # Two matrices, one of them missing a column: Q is their mean where both hold a pair.
    m0 = rng.random((len(rows), len(cols)))
    m1 = rng.random((len(rows), len(cols) - 1))
    return rows, cols, own, foe, [(rows, cols, m0), (rows, cols[:-1], m1)]


def _mean_over_draws(correction, seed: int) -> tuple[float, float, float]:  # noqa: ANN001
    """The mixtures' expectation of (c, c0, c1)."""
    rows, cols, own, foe, matrices = _random_decision(seed)
    pa, pb = own / own.sum(), foe / foe.sum()
    total = np.zeros(3)
    for i, a in enumerate(rows):
        for j, b in enumerate(cols):
            if pa[i] * pb[j] <= 0:
                continue
            term = correction(rows, own, cols, foe, (a, b), matrices)
            assert term.status == "corrected"
            assert term.c == pytest.approx(term.c0 + term.c1, abs=1e-14)
            total += pa[i] * pb[j] * np.array([term.c, term.c0, term.c1])
    return tuple(total)


@pytest.mark.parametrize("seed", range(10))
def test_the_action_term_averages_to_zero_over_the_two_mixtures(seed: int) -> None:
    c, c0, c1 = _mean_over_draws(luck.action_correction, seed)
    assert abs(c) < 1e-12 and abs(c0) < 1e-12 and abs(c1) < 1e-12


def test_each_summand_averages_to_zero_over_its_own_draw() -> None:
    """c0 over side 0's draw alone; c1 over side 1's draw for every side-0 draw."""
    rows, cols, own, foe, matrices = _random_decision(4)
    pa, pb = own / own.sum(), foe / foe.sum()
    for i, a in enumerate(rows):
        if pa[i] <= 0:
            continue
        inner = sum(pb[j] * luck.action_correction(rows, own, cols, foe, (a, b), matrices).c1
                    for j, b in enumerate(cols) if pb[j] > 0)
        assert abs(inner) < 1e-12
    j = int(np.flatnonzero(pb > 0)[0])
    outer = sum(pa[i] * luck.action_correction(rows, own, cols, foe, (a, cols[j]), matrices).c0
                for i, a in enumerate(rows) if pa[i] > 0)
    assert abs(outer) < 1e-12


def _unweighted(rows, own, cols, foe, drawn, matrices):  # noqa: ANN001, ANN202
    """The control: the expectation of Q taken as the plain mean over the support."""
    term = luck.action_correction(rows, own, cols, foe, drawn, matrices)
    pa, pb = luck._normalised(own), luck._normalised(foe)  # noqa: SLF001
    sa = [r for r, p in zip(rows, pa, strict=True) if p > 0]
    sb = [c for c, p in zip(cols, pb, strict=True) if p > 0]
    q = np.array([[np.mean([m[list(r).index(a), list(cc).index(b)] for r, cc, m in matrices
                            if a in r and b in cc]) for b in sb] for a in sa])
    hit = q[sa.index(drawn[0]), sb.index(drawn[1])]
    c = float(hit - q.mean())
    return luck.ActionTerm(term.status, c, term.pairs, c - term.c1, term.c1)


def test_an_unweighted_expectation_is_caught() -> None:
    biased = [abs(_mean_over_draws(_unweighted, seed)[0]) for seed in range(10)]
    assert max(biased) > 1e-3


def test_a_pair_no_matrix_holds_leaves_the_decision_uncorrected() -> None:
    rows, cols = ["a", "b"], ["x", "y"]
    term = luck.action_correction(
        rows, [0.5, 0.5], cols, [0.5, 0.5], ("a", "x"), [(rows, ["x"], np.ones((2, 1)))]
    )
    assert (term.status, term.c, term.pairs, term.c0, term.c1) == ("uncovered", 0.0, 4, 0.0, 0.0)
    term = luck.action_correction(
        rows, [1.0, 0.0], cols, [0.0, 1.0], ("a", "y"), [(rows, cols, np.eye(2))]
    )
    assert (term.status, term.c) == ("pure", 0.0)


def test_the_mean_of_two_matrices_is_what_is_read() -> None:
    rows, cols = ["a", "b"], ["x", "y"]
    m0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    m1 = np.array([[0.0, 0.0], [0.0, 0.0]])
    term = luck.action_correction(
        rows, [0.5, 0.5], cols, [0.5, 0.5], ("a", "x"), [(rows, cols, m0), (rows, cols, m1)]
    )
    # Q(a, x) = 0.5, the rest 0; the mixtures' mean of Q is 0.125, row a's 0.25.
    assert term.c == pytest.approx(0.5 - 0.125)
    assert term.c0 == pytest.approx(0.25 - 0.125)
    assert term.c1 == pytest.approx(0.5 - 0.25)


def test_a_mixture_that_sums_to_nothing_is_drawn_uniformly() -> None:
    np.testing.assert_array_equal(luck._normalised([0.0, 0.0]), [0.5, 0.5])  # noqa: SLF001


# ------------------------------------------------------------------ the chance term


def _over_outcomes(correction, values, weights, paused) -> float:  # noqa: ANN001
    p = np.asarray(weights, dtype=np.float64) / np.sum(weights)
    return float(sum(p[k] * correction(values, weights, paused, k)[0] for k in range(len(p))))


def _pause_in_denominator(values, weights, paused, landed):  # noqa: ANN001, ANN202
    """The control: E divided by every weight, the pauses' included."""
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    mask = ~np.asarray(paused, dtype=bool)
    expected = float((w[mask] * v[mask]).sum() / w.sum())
    return (0.0 if paused[landed] else float(v[landed]) - expected), expected


@pytest.mark.parametrize("seed", range(10))
def test_the_chance_term_averages_to_zero_with_pauses(seed: int) -> None:
    rng = np.random.default_rng(seed)
    nb, npause = int(rng.integers(1, 30)), int(rng.integers(1, 4))
    weights = rng.random(nb + npause)
    values = np.concatenate([rng.random(nb), np.zeros(npause)])
    paused = [False] * nb + [True] * npause
    assert abs(_over_outcomes(luck.neutral_correction, values, weights, paused)) < 1e-14
    assert abs(_over_outcomes(_pause_in_denominator, values, weights, paused)) > 1e-6


def test_nothing_is_gathered_outside_a_ledger() -> None:
    assert not luck.active()
    luck.saw_mixtures(0, 1, ["a"], [1.0], ["b"], [1.0], ("a", "b"), [])
    luck.saw_resumed(None, 0)
    with luck.collecting(lambda ps: np.zeros(len(ps)), "zero") as ledger:
        assert luck.active()
        luck.saw_mixtures(3, 2, ["a", "b"], [0.5, 0.5], ["x", "y"], [0.5, 0.5], ("a", "x"),
                          [(["a", "b"], ["x", "y"], np.array([[1.0, 0.0], [0.0, 0.0]]))])
    assert not luck.active()
    block = ledger.to_json()
    assert block["A"] == pytest.approx(0.75) and block["status"] == {"corrected": 1}
    assert "stages" not in block and "stages" in ledger.to_json(detail=True)


# ------------------------------------------------------------------ the root matrix


def _menus(pool, pos):  # noqa: ANN001, ANN202, F811
    return (list(narrow(pool.reg, pos, 0, limit=6).actions),
            list(narrow(pool.reg, pos, 1, limit=6).actions))


def _solve(pool, pos, me, leaf, cells, **kwargs):  # noqa: ANN001, ANN003, ANN202, F811
    ours, theirs = _menus(pool, pos)
    return humanplay.solve_move(pool.reg, pos, me, ours, theirs, None, leaf,
                                budget=ChanceConfig.matrix(), exact=True, cells=cells, **kwargs)


def test_the_root_matrix_is_side_zeros_for_both_readers(pool, served) -> None:  # noqa: ANN001, F811
    """Open bench: the depth-1 read's and the deepened read's (depth guard 1: nothing
    refined) root matrix is `engine.batched_payoff`'s, side 0's win probability over (side
    0's menu x side 1's), whichever side read it. The control: side 1's prices taken as
    they are (no ``-p.T``) are not."""
    checked = 0
    for pos in _positions(pool, 2, seed=11):
        ours, theirs = _menus(pool, pos)
        truth, _ = engine.batched_payoff(pool.reg, pos, ours, theirs, served,
                                         budget=ChanceConfig.matrix())
        for me in (0, 1):
            # The deepening by name (M-SM is the default): its guard 1 refines nothing.
            for cells, kwargs in ((0, {}), (1, {"levels": 1, "search": "deepen"})):
                got = _solve(pool, pos, me, served, cells, **kwargs)
                assert got.root_q is None, "filled before it was asked for"
                kind = got.q_source[0]
                assert kind == ("node" if cells == 0 else "deepened")
                q = got.fill_root_q()
                assert q is not None and q.shape == truth.shape
                # A read on cells refines the cells it expands even at guard 1 (as
                # `test_portdeepen` counts them); every other cell is the depth-1 price.
                refined = 0 if cells == 0 else got.deepened.expanded
                off = int((np.abs(q - truth) > 1e-7).sum())
                assert off <= refined, (me, cells, off, refined)
                assert off < truth.size // 4
                checked += 1
                if kind == "deepened" and me == 1:
                    _k, snap, weights, _me = got.q_source
                    wrong = humanplay.root_q_of(("deepened", snap, weights, 0),
                                                len(theirs), len(ours))
                    # Side 1's raw prices are -M.T, so read as side 0's they are nowhere near.
                    assert wrong is not None
                    assert int((np.abs(wrong - truth.T) > 1e-3).sum()) > truth.size // 2
                    assert int((np.abs(wrong + truth.T) > 1e-7).sum()) <= refined
    assert checked == 8


def test_a_refined_root_matrix_moves_off_the_depth_one_matrix(pool, served) -> None:  # noqa: ANN001, F811
    """Not vacuous: a deepening that refines cells changes some of the matrix (side 1
    reading, so the orientation is exercised on refined prices too), and the refined
    matrix prices the read's own value: x' Q y over the reader's mixture and model."""
    pos = _positions(pool, 1, seed=11)[0]
    ours, theirs = _menus(pool, pos)
    truth, _ = engine.batched_payoff(pool.reg, pos, ours, theirs, served,
                                     budget=ChanceConfig.matrix())
    got = _solve(pool, pos, 1, served, 120, levels=2)
    assert got.deepened.expanded > 0
    q = got.fill_root_q()
    assert q is not None and np.abs(q - truth).max() > 1e-4
    value0 = float(np.asarray(got.model) @ q @ got.strategy)
    assert value0 == pytest.approx(got.value, abs=1e-4)


def test_want_payoff_leaves_the_depth_one_answer_as_it_was(pool, served) -> None:  # noqa: ANN001, F811
    """`belief_solve(want_payoff=True)` solves the same game: the same mixtures and value,
    to the bit (the ledger reads ``node_payoff`` and asks for no payoff, but this says the
    flag could not move a move either way)."""
    from pokeuraou.search import belief_solve

    for pos in _positions(pool, 2, seed=13):
        ours, theirs = _menus(pool, pos)
        spreads = humanplay.open_spreads(pos)
        for me in (0, 1):
            leaves = {me: served, 1 - me: humanplay._not_asked}  # noqa: SLF001
            plain = belief_solve(pool.reg, pos, ours, theirs, spreads, leaves,
                                 budget=ChanceConfig.matrix(), sides=(me,))[me]
            asked = belief_solve(pool.reg, pos, ours, theirs, spreads, leaves,
                                 budget=ChanceConfig.matrix(), sides=(me,), want_payoff=True)[me]
            np.testing.assert_array_equal(plain.strategy, asked.strategy)
            assert plain.value == asked.value
            for a, b in zip(plain.replies, asked.replies, strict=True):
                np.testing.assert_array_equal(a, b)
            assert asked.payoff is not None and plain.payoff is None
