"""Sampling opponents from the usage statistics, and the reading of the table it rests on.

The opponent pool decides what the value function is calibrated for, so it belongs with
the other load-bearing pieces. `load_chaos` reads the undocumented `Teammates` field as
weighted counts of teams containing both Pokemon; if a future stats file stops satisfying
``sum(Teammates) / 5 / usage = const`` that reading is wrong, and the check below says so.

The rest of the tests are about the samplers obeying the rules of the format, and about the
one thing that must never happen quietly: a sampled Pokemon with no way to deal damage.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokeuraou.priors import (
    find_cached_chaos,
    load_chaos,
    sample_set,
    sample_team,
)
from pokeuraou.regulation import load_regulation


@pytest.fixture(scope="module")
def bundle():  # noqa: ANN201
    reg = load_regulation("gen9championsvgc2026regmb")
    cached = find_cached_chaos(reg.meta.format_id)
    if cached is None:
        pytest.skip("no cached usage stats")
    return reg, load_chaos(cached, reg)


def test_the_teammate_table_really_holds_counts(bundle) -> None:  # noqa: ANN001
    """The evidence for reading `Teammates` as co-occurrence counts.

    If the values were conditional shares instead, this ratio would not be constant.
    """
    _reg, prior = bundle
    assert prior.weighted_teams > 0
    # Measured at 6.66e-04 for the M-B 1760 file; anything of order 1 means the reading is
    # wrong rather than merely noisy.
    assert prior.weighted_teams_spread < 1e-2


def _sampled_sets(rng, reg, prior, count: int):  # noqa: ANN001, ANN202
    """``count`` sets, each species drawn by usage and its set from `sample_set`."""
    pool = prior.by_usage()
    probs = np.array([s.usage for s in pool], dtype=np.float64)
    probs /= probs.sum()
    return [sample_set(rng, reg, pool[int(i)]) for i in rng.choice(len(pool), size=count, p=probs)]


def test_sampled_teams_obey_species_clause(bundle) -> None:  # noqa: ANN001
    reg, prior = bundle
    rng = np.random.default_rng(1)
    for _ in range(60):
        team = sample_team(rng, reg, prior)
        assert len(team) == reg.meta.team_size
        bases = [reg.species[m.species].base_species for m in team]
        assert len(set(bases)) == len(bases)
        assert all(reg.species[m.species].team_legal for m in team)


def test_every_sampled_pokemon_can_deal_damage(bundle) -> None:  # noqa: ANN001
    """Marginal move sampling used to hand out sets that cannot win.

    2.3% of sampled Pokemon came out with four status moves -- Whimsicott with
    Charm/Encore/Protect/Tailwind was the most common -- and the opponent lost 12 points of
    win rate in the games where it happened, so the label recorded a loss that was really
    a broken set.

    The promise holds where the usage data offers a damaging move at all: Ditto's only
    recorded move is Transform, so it is the one species left out.
    """
    reg, prior = bundle

    def damaging(move_id: str) -> bool:
        raw = reg.moves[move_id].raw
        return raw.get("category") != "Status" and bool(
            raw.get("basePower") or raw.get("damageCallback") or raw.get("damage")
        )

    rng = np.random.default_rng(5)
    checked = 0
    skipped: set[str] = set()
    for member in _sampled_sets(rng, reg, prior, 120 * reg.meta.team_size):
        if not any(damaging(m) for m in prior.species[member.species].moves if m in reg.moves):
            skipped.add(member.species)
            continue
        checked += 1
        assert any(damaging(m) for m in member.moves), (
            f"{member.species} has no damaging move: {member.moves}"
        )
    assert skipped <= {"ditto"}, f"unexpected species without damaging moves in usage data: {skipped}"
    assert checked > 0.95 * 120 * reg.meta.team_size


def test_sampled_teams_obey_the_item_clause(bundle) -> None:  # noqa: ANN001
    reg, prior = bundle
    if reg.meta.item_clause is None:
        pytest.skip("this regulation has no item clause")
    rng = np.random.default_rng(6)
    for _ in range(60):
        team = sample_team(rng, reg, prior)
        items = [m.item for m in team if m.item]
        assert len(set(items)) == len(items)
        assert all(i in reg.items for i in items)


def test_a_mega_stone_only_lands_on_its_own_species(bundle) -> None:  # noqa: ANN001
    reg, prior = bundle
    rng = np.random.default_rng(7)
    sets = _sampled_sets(rng, reg, prior, 80 * reg.meta.team_size)
    sets += [m for _ in range(40) for m in sample_team(rng, reg, prior)]
    for member in sets:
        if member.item and reg.items[member.item].mega_stone:
            assert reg.mega_target(member.species, member.item) is not None, (
                f"{member.species} holding {member.item}"
            )
