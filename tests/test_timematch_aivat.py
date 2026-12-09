"""Phase 2-B: AIVAT inside a time match (`luck`, `timematch`, ``time_match --aivat``).

What these hold, on the count clock (`test_timematch`'s pool and conditions):

- **the games are the games**: a pair played with the ledger is the pair played without
  it, to the byte, wall-clock fields and the ``aivat`` block aside -- on a deepened seat
  and a width-only seat alike. The control: a hook that draws one number from the game's
  rng breaks the identity;
- **the terms are what they say**: every stage's chance correction is recomputed offline
  from the same turn (`engine.turn(full=True)`, the branch the game drew, the reference
  leaf) to 1e-12, resumed stages included. Two controls must fail it: the resumed stages
  dropped, and the drawn index shifted by one;
- **an A/A pair is exactly a half**: identical conditions in both seats make the two games
  one game, so every corrected pair is 1/2 to 1e-9;
- **coverage**: no stage left at zero for a reason that would be a bug (weights, mismatch,
  refused) and no action left unplayed or undrawn.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pokeuraou import engine, luck, timematch
from pokeuraou.chance import ChanceConfig
from pokeuraou.payoff import HP_SHARE
from pokeuraou.timematch import Match

from .test_timematch import _cond, _match, _timeless, pool  # noqa: F401 - the fixture

#: The reference leaf: hp-share read in this process (a client of nobody's).
REFERENCE = HP_SHARE.batch


def _aivat_match(pool, tested, other, **kwargs) -> Match:  # noqa: ANN001, ANN003, F811
    match = _match(pool, tested, other, **kwargs)
    match.aivat = True
    match.aivat_evaluate = REFERENCE
    match.aivat_name = "hp-share"
    match.aivat_detail = True
    return match


def _stripped(lines: list[dict]) -> str:
    return json.dumps(_timeless([{k: v for k, v in ln.items() if k != "aivat"} for ln in lines]))


class _Spy:
    """What the ledger was handed, for the offline recomputation: each turn's (position,
    chosen, weights, index) and each resumed stage's (turn, index)."""

    def __init__(self, monkeypatch, *, drop_resumed: bool = False, shift: int = 0) -> None:  # noqa: ANN001
        self.turns: list[tuple] = []
        self.resumed: list[tuple] = []
        real_turn, real_resumed = luck.saw_turn, luck.saw_resumed

        def saw_turn(reg, pos, chosen, counts, index, landed=None):  # noqa: ANN001, ANN202
            self.turns.append((reg, pos, list(chosen), np.array(counts), index))
            # The control "shifted drawn index" hands the ledger the next outcome (and no
            # landed position, which would flag the shift as a mismatch by itself).
            if shift:
                return real_turn(reg, pos, chosen, counts, (index + shift) % len(counts), None)
            return real_turn(reg, pos, chosen, counts, index, landed)

        def saw_resumed(result, index):  # noqa: ANN001, ANN202
            self.resumed.append((result, index))
            if drop_resumed:
                return None
            return real_resumed(result, index)

        monkeypatch.setattr(luck, "saw_turn", saw_turn)
        monkeypatch.setattr(luck, "saw_resumed", saw_resumed)


def _offline_stage(values_of, weights, outcomes, index) -> float:  # noqa: ANN001
    """The chance correction recomputed without `luck`: V of the outcome drawn less the
    probability-weighted mean of V over the non-pause outcomes; zero on a pause."""
    w = np.asarray(weights, dtype=np.float64)
    nb = len(outcomes)
    if index >= nb:
        return 0.0
    v = np.asarray(values_of([o.position for o in outcomes]), dtype=np.float64)
    p = w[:nb] / w.sum()
    return float(v[index] - (p * v).sum() / p.sum())


def _offline_chance(spy: _Spy) -> float:
    total = 0.0
    for reg, pos, chosen, counts, index in spy.turns:
        result = engine.turn(reg, pos, chosen, ChanceConfig.exact(), full=True)
        assert np.array_equal(np.asarray([*result.branches, *result.suspended]), counts)
        total += _offline_stage(REFERENCE, counts, result.outcomes, index)
    for result, index in spy.resumed:
        weights = [*result.branches, *result.suspended]
        total += _offline_stage(REFERENCE, weights, result.outcomes, index)
    return total


#: Teams, seeds and turns that stop turns mid-way (Parting Shot / U-turn / Eject Button
#: among the six): found by `test_the_fixture_games_resume_a_turn`.
SEEDS = (3, 5, 8)
TURNS = 8


@pytest.fixture(scope="module")
def played(pool):  # noqa: ANN001, ANN201, F811
    """Pairs with the ledger on and off: (seed, on, off)."""
    a, b = _cond("a", 0.3), _cond("b", 0.2, width_only=True)
    teams = (pool.teams[0], pool.teams[1])
    out = []
    for seed in SEEDS:
        on = timematch.play_pair(_aivat_match(pool, a, b, seed=seed, turns=TURNS), 1, teams)
        off = timematch.play_pair(_match(pool, a, b, seed=seed, turns=TURNS), 1, teams)
        out.append((seed, on, off))
    return out


def test_the_ledger_leaves_the_games_as_they_were(played, pool, monkeypatch) -> None:  # noqa: ANN001, F811
    deepened = width = 0
    for _seed, on, off in played:
        assert all("aivat" not in ln for ln in off)
        assert all("aivat" in ln for ln in on)
        assert _stripped(on) == _stripped(off)
        for ln in on:
            for row in ln["moves"]:
                if row["condition"] == "a" and (row.get("deepened") or {}).get("expanded"):
                    deepened += 1
                if row["condition"] == "b":
                    width += 1
    assert deepened and width, "the identity did not cover both a deepened and a width-only read"
    # The two seeds are two different games (the comparison can tell games apart).
    assert _stripped(played[0][1]) != _stripped(played[1][1])
    # The control: a hook that draws from the game's rng is caught.
    original = timematch.TimedGame._saw_mixtures

    def touching(self, pos):  # noqa: ANN001, ANN202
        self.rng.random()
        return original(self, pos)

    monkeypatch.setattr(timematch.TimedGame, "_saw_mixtures", touching)
    seed, _on, off = played[0]
    a, b = _cond("a", 0.3), _cond("b", 0.2, width_only=True)
    broken = timematch.play_pair(_aivat_match(pool, a, b, seed=seed, turns=TURNS), 1,
                                 (pool.teams[0], pool.teams[1]))
    assert _stripped(broken) != _stripped(off)


def test_the_coverage_has_no_stage_left_for_a_bug(played) -> None:  # noqa: ANN001
    totals: dict[str, int] = {}
    for _seed, on, _off in played:
        for ln in on:
            block = ln["aivat"]
            for k, v in block["status"].items():
                totals[k] = totals.get(k, 0) + v
            assert block["C"] == pytest.approx(sum(s["c"] for s in block["stages"]), abs=1e-15)
            assert block["A"] == pytest.approx(block["A0"] + block["A1"], abs=1e-12)
            assert block["turns"] == sum(1 for s in block["stages"] if s["st"] == 0)
            for a in block["actions"]:
                assert a["c"] == pytest.approx(a["c0"] + a["c1"], abs=1e-12)
    for bad in ("weights", "mismatch", "refused", "empty", "undrawn", "unplayed", "fallback"):
        assert totals.get(bad, 0) == 0, totals
    assert totals.get("exact", 0) > 10 and totals.get("corrected", 0) > 0, totals


def test_the_fixture_games_resume_a_turn(played) -> None:  # noqa: ANN001
    resumed = sum(ln["aivat"]["status"].get("resumed", 0) + sum(
        1 for s in ln["aivat"]["stages"] if s["st"] > 0)
        for _seed, on, _off in played for ln in on)
    paused = sum(ln["aivat"]["status"].get("paused", 0) for _seed, on, _off in played for ln in on)
    assert paused and resumed, "no turn stopped mid-way: the resumed stage is not covered"


def _chance_against_offline(pool, monkeypatch, **spy_kwargs) -> list[tuple[float, float]]:  # noqa: ANN001, ANN003, F811
    """(ledger C, offline C) of each game of the fixture's pairs, replayed under a spy."""
    out = []
    a, b = _cond("a", 0.3), _cond("b", 0.2, width_only=True)
    with monkeypatch.context() as patch:
        for seed in SEEDS:
            match = _aivat_match(pool, a, b, seed=seed, turns=TURNS)
            for game in (0, 1):
                spy = _Spy(patch, **spy_kwargs)
                line = timematch.play_pair(match, 1, (pool.teams[0], pool.teams[1]),
                                           games=(game,))[0]
                out.append((line["aivat"]["C"], _offline_chance(spy)))
    return out


def test_the_chance_term_is_the_offline_one(pool, monkeypatch) -> None:  # noqa: ANN001, F811
    got = _chance_against_offline(pool, monkeypatch)
    assert any(abs(c) > 1e-6 for c, _ in got), "every game's chance term is zero"
    for ledger, offline in got:
        assert ledger == pytest.approx(offline, abs=1e-12)


def test_the_chance_term_averages_to_zero_over_the_engines_weights(pool, monkeypatch) -> None:  # noqa: ANN001, F811
    """Over every turn the fixture games drew (their exact weights, pauses included, the
    branches scored by the reference leaf): the stage's correction has mean zero to
    rounding. The control -- the pause weight left in the expectation's denominator -- does
    not, on the turns that hold a pause. The fixture's games are the deepening's (named: M-SM
    is the default), whose drawn turns hold the pause the control needs."""
    from .test_luck import _over_outcomes, _pause_in_denominator

    a, b = _cond("a", 0.3, search="deepen"), _cond("b", 0.2, width_only=True, search="deepen")
    paused_turns = 0
    broken = 0.0
    with monkeypatch.context() as patch:
        spy = _Spy(patch)
        for seed in SEEDS:
            timematch.play_pair(_aivat_match(pool, a, b, seed=seed, turns=TURNS), 1,
                                (pool.teams[0], pool.teams[1]))
    stages = [(engine.turn(reg, pos, chosen, ChanceConfig.exact(), full=True), None)
              for reg, pos, chosen, _counts, _index in spy.turns]
    stages += [(result, None) for result, _index in spy.resumed]
    for result, _ in stages:
        weights = [*result.branches, *result.suspended]
        values = np.concatenate([REFERENCE([o.position for o in result.outcomes]),
                                 np.zeros(len(result.suspended))])
        paused = [False] * len(result.branches) + [True] * len(result.suspended)
        assert abs(_over_outcomes(luck.neutral_correction, values, weights, paused)) < 1e-14
        if result.suspended:
            paused_turns += 1
            broken = max(broken, abs(_over_outcomes(_pause_in_denominator, values, weights, paused)))
    assert paused_turns, "no drawn turn held a pause: the control would be vacuous"
    assert broken > 1e-6


@pytest.mark.parametrize("control", [{"drop_resumed": True}, {"shift": 1}],
                         ids=["dropped-resumed-stage", "shifted-drawn-index"])
def test_a_broken_chance_term_fails_the_offline_check(pool, monkeypatch, control) -> None:  # noqa: ANN001, F811
    got = _chance_against_offline(pool, monkeypatch, **control)
    assert any(abs(ledger - offline) > 1e-9 for ledger, offline in got), control


def test_an_identical_pair_corrects_to_exactly_a_half(pool) -> None:  # noqa: ANN001, F811
    """A/A on the count clock: both games of a pair are one game with the seats' names
    swapped, so the corrections cancel between them and every pair is 1/2."""
    a, b = _cond("a", 0.3), _cond("b", 0.3)
    lines = []
    for pair in range(3):
        lines += timematch.play_pair(_aivat_match(pool, a, b, seed=11, turns=6), pair,
                                     (pool.teams[0], pool.teams[1]))
    pairs, left = timematch.corrected_pair_scores(lines)
    assert pairs, left
    for p in pairs.values():
        assert p.corrected == pytest.approx(0.5, abs=1e-9)
        assert p.raw == 0.5
        # Not vacuous: the games carried terms that the pair cancelled.
    assert any(abs(ln["aivat"]["C"]) + abs(ln["aivat"]["A"]) > 1e-6 for ln in lines)


def test_a_line_without_its_block_is_not_read_as_corrected() -> None:
    lines = [{"pair": 0, "game": g, "testedScore": 1.0, "testedSide": g, "endReason": "x"}
             for g in (0, 1)]
    with pytest.raises(ValueError, match="aivat"):
        timematch.corrected_pair_scores(lines)
