"""An open-sheet time match whose two conditions read different leaves (``md4`` against
``md3``): every replacement and mid-turn switch of a seat is scored by that seat's leaf.

`TimedGame` took `HumanGame`'s one agent for both sides: a mid-turn switch of either seat read
`HumanGame.leaves` (the agent seat's leaf twice) and the other seat's replacement read the agent
seat's leaf. Here the two leaves are two served stand-ins that note when they are asked, so each
decision can be held to its own seat's -- whichever side is `HumanGame`'s own and whichever
condition sits where.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokeuraou import engine, timematch, vpq
from pokeuraou.actions import side_actions
from pokeuraou.encode import Encoder
from pokeuraou.hidden import DEFAULT_BENCH_DROP, seen_identities, seen_slots
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import GameRecord, _HiddenBench, position_from_sets
from pokeuraou.stubs import hp_share_model, leaf_of

from .test_timematch import pool  # noqa: F401 - the fixture

#: Stand-ins for the two conditions' VPQ arms: only which one is bound is read.
VPQS = ("vpq-tested", "vpq-other")


class _Tracking:
    """hp-share, noting each request it is asked and the VPQ arm bound while it is."""

    def __init__(self, encoder: Encoder) -> None:
        self.score = hp_share_model(encoder)
        self.asked: list[object] = []

    def from_encoded(self, encoded):  # noqa: ANN001, ANN201
        self.asked.append(vpq._INSTALLED.get(""))  # noqa: SLF001
        return self.score(encoded)


def _game(pool, agent_side: int, tested_side: int):  # noqa: ANN001, ANN202, F811
    """A `TimedGame` as `play_pair` seats it, and each side's (leaf's tracker, VPQ)."""
    encoders = (Encoder(pool.reg), Encoder(pool.reg))
    trackers = tuple(_Tracking(e) for e in encoders)
    leaves = tuple(leaf_of(t, e) for t, e in zip(trackers, encoders, strict=True))
    tested = timematch.Condition(name="md4", seconds=0.1, threads=1, clock="count")
    other = timematch.Condition(name="md3", seconds=0.1, threads=1, clock="count")
    match = timematch.Match(
        reg=pool.reg, evaluate=leaves[0], leaf_name="md4", rank_fill="refs2",
        bench_drop=DEFAULT_BENCH_DROP, tested=tested, other=other, seed=3, max_turns=3,
        rank_by_leaf=False, other_evaluate=leaves[1], other_leaf_name="md3",
        tested_vpq=VPQS[0], other_vpq=VPQS[1],
    )
    conditions = (tested, other) if tested_side == 0 else (other, tested)
    seats = tuple(match.agent(c) for c in conditions)
    six = (list(pool.teams[0].sets), list(pool.teams[0].sets))
    game = timematch.TimedGame(
        seats[agent_side], timematch.SeatPerson(None, 1 - agent_side, None),
        agent_side=agent_side, sheets=six, picks=((0, 1, 2, 3), (0, 1, 2, 3)), bench_prior=None,
        rng=np.random.default_rng(1), seats=seats, conditions=conditions,
        vpqs=tuple(match.vpq_of(c) for c in conditions),
    )
    game.record = GameRecord(own_team=[], foe_team=[], foe_archetype="test")
    by_condition = {"md4": (trackers[0], VPQS[0]), "md3": (trackers[1], VPQS[1])}
    return game, [by_condition[c.name] for c in conditions]


def _asked(sides) -> list[int]:  # noqa: ANN001
    return [len(tracker.asked) for tracker, _vpq in sides]


def _check_only(sides, side: int, before: list[int]) -> None:  # noqa: ANN001
    """Since ``before`` only side ``side``'s leaf was asked, under that side's VPQ."""
    tracker, model = sides[side]
    now = _asked(sides)
    assert now[side] > before[side], f"side {side}'s leaf was not asked at its own decision"
    assert now[1 - side] == before[1 - side], f"side {side}'s decision asked the other side's leaf"
    assert set(tracker.asked[before[side]:]) == {model}


def _lead(pool):  # noqa: ANN001, ANN202, F811
    by_species = {to_id(s.species): s for s in pool.teams[0].sets}
    return [by_species[s] for s in ("incineroar", "toxapex", "sylveon", "garchomp")]


def _action(reg, pos, side: int, *wanted: tuple[str, int | None]):  # noqa: ANN001, ANN202
    """The side's action whose slots use these moves (at these targets, where one is given)."""
    for action in side_actions(reg, pos, side, allow_mega=False, allow_switch=False):
        if all(
            getattr(slot, "move_id", None) == move and (target is None or slot.target == target)
            for slot, (move, target) in zip(action.slots, wanted, strict=True)
        ):
            return action
    raise AssertionError(f"side {side} cannot use {wanted}")


#: Parting Shot at the other side's Toxapex, which stands behind Wide Guard; and the quiet turn.
_SWITCHES = (("partingshot", 2), ("wideguard", None))
_QUIET = (("protect", None), ("wideguard", None))


@pytest.mark.parametrize("tested_side", [0, 1])
@pytest.mark.parametrize("agent_side", [0, 1])
def test_each_seats_mid_turn_switch_reads_its_own_leaf(  # noqa: ANN201
    pool, monkeypatch, agent_side: int, tested_side: int,  # noqa: ANN001, F811
):
    reg = pool.reg
    game, sides = _game(pool, agent_side, tested_side)
    pos = position_from_sets(reg, _lead(pool), _lead(pool))
    # Both sides switch mid-turn in the one turn: each of the two choices is held on its own.
    chosen = [_action(reg, pos, side, *_SWITCHES) for side in (0, 1)]
    original = timematch.TimedGame._self_switch
    choosers = []

    def checked(self, pause, hidden):  # noqa: ANN001, ANN202
        chooser = engine.alternatives_encoded(reg, pause, want=[]).chooser
        before = _asked(sides)
        got = original(self, pause, hidden)
        _check_only(sides, chooser, before)
        choosers.append(chooser)
        return got

    monkeypatch.setattr(timematch.TimedGame, "_self_switch", checked)
    seen = [seen_identities(pos, i, frozenset()) for i in (0, 1)]
    after = game._advance_turn(pos, chosen, _HiddenBench(game.sheets, seen, None, [None, None]))  # noqa: SLF001
    assert after is not None
    assert sorted(choosers) == [0, 1], "both seats have to have chosen a mid-turn switch"


@pytest.mark.parametrize("tested_side", [0, 1])
@pytest.mark.parametrize("agent_side", [0, 1])
def test_each_seats_replacement_reads_its_own_leaf(  # noqa: ANN201
    pool, monkeypatch, agent_side: int, tested_side: int,  # noqa: ANN001, F811
):
    reg = pool.reg
    game, sides = _game(pool, agent_side, tested_side)
    pos = position_from_sets(reg, _lead(pool), _lead(pool))
    for side in (0, 1):
        mon = pos.sides[side].active_pokemon()[0]
        mon.hp, mon.fainted = 0, True
    owed = engine.replacements_needed(reg, pos)
    assert any(owed[0]) and any(owed[1])
    original = timematch.TimedGame._replacement_mixture
    solved = []

    def checked(self, pos, options, side, shown, leads):  # noqa: ANN001, ANN202
        assert len(options[side]) > 1
        before = _asked(sides)
        got = original(self, pos, options, side, shown, leads)
        _check_only(sides, side, before)
        solved.append(side)
        return got

    monkeypatch.setattr(timematch.TimedGame, "_replacement_mixture", checked)
    seen = [seen_identities(pos, i, frozenset()) for i in (0, 1)]
    shown = [seen_slots(pos, i, seen[i]) for i in (0, 1)]
    game._replacement(pos, owed, seen, shown, [None, None], [sorted(s) for s in seen])  # noqa: SLF001
    assert solved == [agent_side, 1 - agent_side]
