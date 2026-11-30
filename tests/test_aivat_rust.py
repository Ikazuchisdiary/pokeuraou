"""Phase 2-B Part 2: the Rust board worker's AIVAT chance term has mean zero on real turns.

Since IKA-469 a played turn is drawn chance point by chance point along one path
(`resolve::sample_turn`), so the worker's chance term (`rust/src/aivat.rs`) takes its expectation
from `K` paths drawn from the same turn with a generator of its own:
``c = 1[X not a pause and m >= 1] (V(X) - mean of V over the m non-pause samples)``. These hold
it on the move decisions of the Rust worker's games (`tests/_worker_games.py`), with the port's
diagnostic `aivatCheck` and V = hp-share (any V fixed before the draw gives a mean-zero term):

- **mean zero**: per decision, the mean of `REPS` replications (each its own landing and its own
  `K` samples) over its standard error; their squares summed over the decisions are not
  rejected as chi-square. The decisions include turns that can pause and turns whose exact
  enumeration exists;
- **the sampled mean is the exact mean**: where the turn's enumeration is exact (under the cap
  `test_sample_turn` uses), the samples' mean of V agrees with the branches' exact mean of V
  over the non-pause outcomes;
- **the samples move nothing of the game**: the landing drawn with the term's samples taken is the
  landing drawn without them, every replication.

The positive controls fail the same checks: samples drawn at their weights squared (as
`ika469-control` draws) are rejected as mean zero, and samples drawn from the game's own
generator before its draw change the landing.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from pokeuraou import engine
from pokeuraou.actions import side_actions
from pokeuraou.chance import ChanceConfig
from pokeuraou.engine_client import _candidates, _position, dump_budget
from pokeuraou.position import Position

from ._worker_games import worker_games

GAMES = 6
REPS = 200
SAMPLES = 8
#: The enumeration's branch cap for the exact mean (as `tests/test_sample_turn.py`).
ENUMERATION_CAP = 1 << 12


@pytest.fixture(scope="module")
def decisions(tmp_path_factory) -> tuple[Any, list[tuple[Position, list]]]:  # noqa: ANN001
    pool, games = worker_games(tmp_path_factory.mktemp("aivat"), GAMES)
    reg = pool.reg
    found = []
    for game in games:
        for decision in game["decisions"]:
            if decision["kind"] != "move":
                continue
            pos = Position.from_json(decision["position"])
            menus = [{a.to_choice(): a for a in side_actions(reg, pos, i)} for i in (0, 1)]
            found.append((pos, [menus[0][decision["ownChosen"]], menus[1][decision["foeChosen"]]]))
    return reg, found


def _check(reg, pos: Position, chosen: list, *, seed: int, control: str = "") -> dict:  # noqa: ANN001
    def call(node):  # noqa: ANN001, ANN202
        return node._exchange({
            "kind": "aivatCheck",
            "position": _position(pos),
            "actions": _candidates(chosen),
            "budget": dump_budget(replace(ChanceConfig.exact(), max_branches=ENUMERATION_CAP)),
            "sampleBudget": dump_budget(ChanceConfig.exact()),
            "reps": REPS,
            "samples": SAMPLES,
            "seed": seed,
            "control": control,
        })

    answer = engine.ask(reg, call)
    assert "fault" not in answer and "refused" not in answer, answer
    return answer


@pytest.fixture(scope="module")
def checked(decisions) -> dict[str, list[dict]]:  # noqa: ANN001
    reg, found = decisions
    return {
        control: [_check(reg, pos, chosen, seed=193 + k, control=control)
                  for k, (pos, chosen) in enumerate(found)]
        for control in ("", "squared", "shared")
    }


def _chi_square(answers: list[dict]) -> tuple[float, int, float]:
    """(sum of the squared per-decision z, decisions with spread, the largest |z|)."""
    total, n, worst = 0.0, 0, 0.0
    for answer in answers:
        c = np.asarray(answer["c"], dtype=np.float64)
        sd = float(c.std(ddof=1))
        if sd <= 1e-12:
            continue
        z = float(c.mean() / (sd / np.sqrt(c.size)))
        total += z * z
        n += 1
        worst = max(worst, abs(z))
    return total, n, worst


def test_the_chance_term_has_mean_zero(checked) -> None:  # noqa: ANN001
    from scipy.stats import chi2

    plain = checked[""]
    paused = sum(a["pauseMass"] is not None and a["pauseMass"] > 0 for a in plain)
    exact = sum(a["exact"] for a in plain)
    total, n, worst = _chi_square(plain)
    print(f"{len(plain)} decisions ({exact} exact, {paused} that can pause): chi2 {total:.1f} on {n}, "
          f"largest |z| {worst:.2f}")
    assert n >= 30 and paused >= 1 and exact >= 10, (n, paused, exact)
    assert chi2.sf(total, n) > 1e-4, (total, n)
    control, cn, _ = _chi_square(checked["squared"])
    print(f"weights squared (the control): chi2 {control:.1f} on {cn}")
    assert chi2.sf(control, cn) < 1e-4, (control, cn)


def test_the_sampled_mean_is_the_exact_mean(checked) -> None:  # noqa: ANN001
    from scipy.stats import chi2

    total, n = 0.0, 0
    for answer in checked[""]:
        if not answer["exact"] or answer["expected"] is None or len(answer["means"]) < 2:
            continue
        means = np.asarray(answer["means"], dtype=np.float64)
        se = float(means.std(ddof=1)) / np.sqrt(means.size)
        if se <= 1e-12:
            assert abs(float(means.mean()) - answer["expected"]) < 1e-9, answer
            continue
        total += ((float(means.mean()) - answer["expected"]) / se) ** 2
        n += 1
    print(f"sampled against exact means: chi2 {total:.1f} on {n}")
    assert n >= 10 and chi2.sf(total, n) > 1e-4, (total, n)


def test_the_samples_move_nothing_of_the_game(checked) -> None:  # noqa: ANN001
    assert all(a["identical"] == a["reps"] for a in checked[""])
    assert all(a["identical"] == a["reps"] for a in checked["squared"])
    # The control: samples drawn from the game's generator change where some turns land.
    moved = sum(a["reps"] - a["identical"] for a in checked["shared"])
    assert moved > 0, "the shared generator never moved a landing: the check could not fail"
