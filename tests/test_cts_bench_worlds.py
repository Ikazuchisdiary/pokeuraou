"""The bench in a CTS seat's set worlds (`cts_belief.set_combos`, `ctsmatch.CtsSeat.set_worlds`).

What these hold (a synthetic field and synthetic beliefs; no ``data/``, no GPU):

- **the spec**: ``bench<N>``, ``benchu<N>``, ``bx<N>`` and ``worlds<N>`` parse, ``bx`` alone
  branches over `BENCH_EXTRA_DIMS` bench species, and v3 (the default) has none of them;
- **off is unchanged**: with no bench knob the seat's worlds are `set_combos` over the active
  Pokemon as before (the same choice, the same weights);
- **joint branching** (``bench<N>``) adds the bench species the read is least sure of, by
  P(on the bench) times one less its likeliest set's probability;
- **extra worlds** (``bx<N>``) keep each active choice at its own weight, worked by hand on
  the team-paste mixture, and add at most N worlds;
- **the bench is public**: a seen benched Pokemon is on the bench for sure, an unseen one by
  its share of the unseen slots, an active or fainted one never;
- **merged types**: worlds that differ only in a Pokemon a completion leaves out give one type.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from pokeuraou import cts_belief, ctsmatch
from pokeuraou.hidden import Determinization, identity
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import position_from_sets

from .test_cts_belief_v2 import _BY_HAND, A1, B1, B2, _read
from .test_cts_match import _field
from .test_timematch import pool  # noqa: F401 - the fixture


def test_the_spec() -> None:
    v3 = cts_belief.belief_config(None)
    assert (v3.bench, v3.bench_unseen, v3.bench_extra, v3.worlds) == (0, False, 0, None)
    one = cts_belief.belief_config("v3+benchu1+bx3+worlds6")
    assert (one.bench, one.bench_unseen, one.bench_extra, one.worlds) == (1, True, 3, 6)
    seen = cts_belief.belief_config("v3+bench2")
    assert (seen.bench, seen.bench_unseen, seen.bench_extra) == (2, False, 0)
    alone = cts_belief.belief_config("v3+bx2")
    assert (alone.bench, alone.bench_unseen, alone.bench_extra) == (cts_belief.BENCH_EXTRA_DIMS, False, 2)
    for bad in ("v3+worlds0", "v3+benchx", "v3+bx-1"):
        try:
            cts_belief.belief_config(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was read")


def _belief(*probs: float) -> SimpleNamespace:
    return SimpleNamespace(override_active=False, candidates=[
        SimpleNamespace(index=k, prob=p, sampled=f"set{k}") for k, p in enumerate(probs)])


def test_joint_branching_adds_the_least_certain_bench_species() -> None:
    beliefs = {"a": _belief(0.6, 0.4), "x": _belief(0.9, 0.1), "y": _belief(0.5, 0.5),
               "z": _belief(0.7, 0.3)}
    off = cts_belief.set_combos(["a"], beliefs, max_worlds=4)
    assert off == cts_belief.set_combos(["a"], beliefs, max_worlds=4, bench=[("y", 1.0)], bench_dims=0)
    assert all(set(m) == {"a"} for _w, m in off)
    # x is sure enough not to branch; y (wrong half the time) before z (0.3).
    got = cts_belief.set_combos(["a"], beliefs, max_worlds=4,
                                bench=[("x", 1.0), ("z", 1.0), ("y", 1.0)], bench_dims=1)
    assert all(set(m) == {"a", "y"} for _w, m in got)
    assert math.isclose(sum(w for w, _m in got), 1.0)
    # y unseen and seldom brought (0.2 * 0.5 < 1.0 * 0.3): z goes first.
    got = cts_belief.set_combos(["a"], beliefs, max_worlds=4, bench=[("z", 1.0), ("y", 0.2)], bench_dims=1)
    assert all(set(m) == {"a", "z"} for _w, m in got)


def test_extra_worlds_keep_the_active_weights_by_hand() -> None:
    joint = _read()
    beliefs = {"a": _belief(0.625, 0.375), "b": _belief(0.5, 0.5)}
    dims = [("a", beliefs["a"].candidates)]
    active_only = joint.combos(dims, 4)
    p_a = {m["a"].index: w for w, m in active_only}
    assert math.isclose(p_a[0], _BY_HAND[(A1, B1)] + _BY_HAND[(A1, B2)])
    got = cts_belief.set_combos(["a"], beliefs, max_worlds=4, joint=joint, bench=[("b", 1.0)],
                                bench_dims=1, bench_extra=1)
    pairs = {(m["a"].index, m["b"].index): w for w, m in got}
    # A1 keeps B1 (0.425) and gets the one extra world, B2 (0.2, heavier than A2's B1, 0.075);
    # A2 keeps its likeliest, B2, at A2's whole weight.
    assert set(pairs) == {(0, 0), (0, 1), (1, 1)}
    assert math.isclose(pairs[(0, 0)], _BY_HAND[(A1, B1)])
    assert math.isclose(pairs[(0, 1)], _BY_HAND[(A1, B2)])
    assert math.isclose(pairs[(1, 1)], p_a[1])
    assert math.isclose(sum(pairs.values()), 1.0)
    # The active marginal is the active-only read's, whatever the extra worlds.
    for extra in (1, 2, 5):
        got = cts_belief.set_combos(["a"], beliefs, max_worlds=4, joint=joint, bench=[("b", 1.0)],
                                    bench_dims=1, bench_extra=extra)
        assert len(got) <= len(active_only) + extra
        for k, want in p_a.items():
            assert math.isclose(sum(w for w, m in got if m["a"].index == k), want)


def _seat(pool, belief):  # noqa: ANN001, ANN202, F811
    settings = ctsmatch.CtsSettings(prior=_field(pool.reg, pool.teams), selection="d1")
    return ctsmatch.CtsSeat(pool.reg, 0, pool.teams[1].sets, settings, belief=belief)


def test_the_bench_is_what_is_public(pool) -> None:  # noqa: ANN001, F811
    reg = pool.reg
    theirs = pool.teams[1].sets
    pos = position_from_sets(reg, pool.teams[0].sets[:4], theirs[:4])
    six = [to_id(s.species) for s in theirs]
    seat = _seat(pool, "v3+benchu2")
    active = [identity(m) for m in pos.sides[1].active_pokemon()]
    seat.seen = frozenset(active)
    # Turn 1: two brought Pokemon unseen among four: each unseen one is there half the time.
    assert seat.bench_species(pos) == []
    got = dict(seat.bench_species(pos, unseen=True))
    assert set(got) == set(six) - set(active) and all(math.isclose(p, 0.5) for p in got.values())
    # A benched Pokemon once seen is there for sure; fainted, it is not.
    third = identity(pos.sides[1].pokemon[2])
    seat.seen = frozenset([*active, third])
    assert seat.bench_species(pos) == [(third, 1.0)]
    unseen = dict(seat.bench_species(pos, unseen=True))
    assert unseen[third] == 1.0 and all(math.isclose(unseen[s], 1 / 3) for s in set(six) - {*active, third})
    pos.sides[1].pokemon[2].fainted = True
    assert seat.bench_species(pos) == []


def test_off_is_the_active_choice_and_on_branches_the_bench(pool) -> None:  # noqa: ANN001, F811
    reg = pool.reg
    pos = position_from_sets(reg, pool.teams[0].sets[:4], pool.teams[1].sets[:4])
    seat = _seat(pool, None)
    seat.seen = frozenset(identity(m) for m in pos.sides[1].pokemon[:3])
    active = [identity(m) for m in pos.sides[1].active_pokemon()]
    plain = cts_belief.set_combos(active, seat.beliefs(), max_worlds=seat.settings.sheets, joint=seat.joint)
    assert seat.set_worlds(pos) == plain
    third = identity(pos.sides[1].pokemon[2])
    assert seat.beliefs()[third].candidates[0].prob < 0.85, "the field leaves the bench uncertain"
    for knob in ("bench1", "bx2"):
        got = seat.set_worlds(pos, cts_belief.belief_config(f"v3+{knob}"))
        assert any(third in m for _w, m in got), knob
        assert math.isclose(sum(w for w, _m in got), 1.0)
    extra = seat.set_worlds(pos, cts_belief.belief_config("v3+bx2"))
    assert len(plain) < len(extra) <= len(plain) + 2
    for _w, m in plain:
        key = tuple(m[s].index for s in active if s in m)
        want = sum(w for w, mm in plain if tuple(mm[s].index for s in active if s in mm) == key)
        assert math.isclose(sum(w for w, mm in extra if tuple(mm[s].index for s in active if s in mm) == key),
                            want)
    items = seat.worlds(pos, config=cts_belief.belief_config("v3+bx2"))
    assert math.isclose(sum(i.weight for i in items), 1.0)
    assert len({str(i.position.to_json()) for i in items}) == len(items)


def test_merged_types_sum_their_weights() -> None:
    def item(key: str, w: float) -> Determinization:
        return Determinization(SimpleNamespace(to_json=lambda key=key: {"k": key}), (key,), (), w, exact=True)

    got = ctsmatch.merge_same_positions([item("p", 0.3), item("q", 0.2), item("p", 0.4), item("r", 0.1)])
    assert [(i.species, round(i.weight, 12)) for i in got] == [(("p",), 0.7), (("q",), 0.2), (("r",), 0.1)]
