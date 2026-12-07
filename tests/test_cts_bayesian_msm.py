"""Phase C-1: a CTS move read as one Bayesian M-SM root, and the K-sheet selection.

What has to hold, each against the failure it prevents (synthetic fixtures, no ``data/``):

- **per-world menus become one root.** `engine_deepen.deepen_move` sends ``theirsByWorld``
  (each world's own menu) only on M-SM, refuses a swap oracle or a widening, and reads each
  world's reply on its own menu back; the union keys a move by its id, so two worlds whose sets
  put other moves in one move slot (the same choice text) stay two columns.
- **a world's column off its menu costs nothing.** The root's losses and the analysis payoff
  read column j only in the worlds that play it.
- **the worlds' menus are ranked on each world's own position**, ours on the heaviest's; one
  world is the plain read of that world.
- **the K-sheet selection is one port request.** Stage 2 (M-SM) is asked only with
  ``stage="sm"``; the answer's equilibrium and losses are read off the returned matrices; the
  ranked summary shows the other side's selections at the sheets' weights.
- **`FieldPrior.worlds` is the joint of the species' sets**, heaviest first, summing to 1,
  without a sheet the Item Clause forbids, a hand-given set fixed.
"""

from __future__ import annotations

import base64
import dataclasses
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pokeuraou import engine, engine_deepen, humanplay, selection
from pokeuraou.actions import MoveAction, PassAction, SideAction
from pokeuraou.priors import SampledSet
from pokeuraou.rankedentry import FieldPrior, RankedError, selection_summary
from pokeuraou.regulation import to_id
from pokeuraou.selection_cache import BookEntry
from pokeuraou.standings import Standings, TeamMember, TournamentTeam


def _move(move_id: str, index: int, target: int | None = 1) -> SideAction:
    return SideAction(
        slots=(MoveAction(slot=0, move_index=index, move_id=move_id, target=target), PassAction(slot=1))
    )


SCARF = [_move("earthpower", 1), _move("protect", 2, None)]
STONE = [_move("magmastorm", 1), _move("protect", 4, None)]
OURS = [_move("closecombat", 1), _move("protect", 2, None)]


# ------------------------------------------------------------------------------ the union


def test_the_union_keys_a_move_by_its_id_not_its_move_slot() -> None:
    assert SCARF[0].to_choice() == STONE[0].to_choice()  # the choice texts collide
    union = engine_deepen.union_menus([SCARF, STONE])
    assert [engine_deepen.world_key(a)[0][2] for a in union] == ["earthpower", "protect", "magmastorm"]
    # The control: one world's menu is itself.
    assert engine_deepen.union_menus([SCARF]) == SCARF


def test_per_world_menus_are_m_sms_and_take_no_oracle_or_widening() -> None:
    items = [
        SimpleNamespace(weight=0.5, exact=True, slots=()),
        SimpleNamespace(weight=0.5, exact=True, slots=()),
    ]
    common = {"budget": None, "cells": 1.0}
    with pytest.raises(ValueError, match="M-SM"):
        engine_deepen.deepen_move(
            None, None, 0, OURS, SCARF, items, None, search="deepen", other_by_world=[SCARF, STONE], **common
        )
    with pytest.raises(ValueError, match="oracle"):
        engine_deepen.deepen_move(
            None,
            None,
            0,
            OURS,
            SCARF,
            items,
            None,
            search="sm",
            other_by_world=[SCARF, STONE],
            outside=(OURS, SCARF),
            **common,
        )
    with pytest.raises(ValueError, match="per-world menus"):
        engine_deepen.deepen_move(
            None, None, 0, OURS, SCARF, items, None, search="sm", other_by_world=[SCARF], **common
        )
    with pytest.raises(ValueError, match="cells"):
        humanplay.solve_move(
            None,
            None,
            0,
            OURS,
            SCARF,
            {1: items},
            None,
            budget=None,
            exact=False,
            other_by_world=[SCARF, STONE],
        )


def _snapshot(
    own: list[SideAction],
    other: list[SideAction],
    avail: list[list[bool]],
    prices: list[np.ndarray],
    x: list[float],
    ys: list[list[float]],
    value: float,
) -> dict[str, Any]:
    flat = np.concatenate([p.reshape(-1) for p in prices]).astype("<f8")
    world_cols = [[j for j, on in enumerate(a) if on] for a in avail]
    return {
        "own": engine_deepen._codes(own),
        "other": engine_deepen._codes(other),  # noqa: SLF001
        "x": x,
        "ys": ys,
        "value": value,
        "prices": base64.b64encode(flat.tobytes()).decode(),
        "avail": avail,
        "worldCols": world_cols,
        "ysByWorld": [[ys[k][j] for j in c] for k, c in enumerate(world_cols)],
        "otherMarginal": list(0.5 * np.asarray(ys[0]) + 0.5 * np.asarray(ys[1])),
        "cells": 0,
        "refines": 0,
        "fills": 0,
        "probed": 0,
        "levelSum": 0,
        "rootSum": 0,
        "exhausted": True,
        "lines": [0, 0, 0, 0],
        "linesFresh": True,
        "swapped": 0,
        "expanded": 0,
        "depth": 1,
        "refused": 0,
        "widened": 0,
        "guarded": 0,
        "childPasses": 0,
        "childRanked": 0,
        "grown": 0,
        "grownCells": 0,
        "batch": 16,
        "steps": 0,
        "unmodelled": [],
        "classes": 2,
    }


def test_a_cts_root_is_sent_as_per_world_menus_and_read_back_per_world(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pokeuraou import beliefnode, encode

    union = engine_deepen.union_menus([SCARF, STONE])
    avail = [[True, True, False], [False, True, True]]
    prices = [np.array([[0.7, 0.4, 1.0], [0.5, 0.6, 1.0]]), np.array([[1.0, 0.3, 0.2], [1.0, 0.6, 0.6]])]
    ys = [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]
    sent: list[dict[str, Any]] = []

    class Port:
        def _exchange(self, request: dict[str, Any]) -> dict[str, Any]:
            sent.append(request)
            if request["kind"] == "smStart":
                return {**_snapshot(OURS, union, avail, prices, [0.5, 0.5], ys, 0.5), "id": 7}
            return {}

    monkeypatch.setattr(engine, "ask", lambda reg, fn: fn(Port()))
    monkeypatch.setattr(beliefnode, "served_leaf", lambda leaf, why: SimpleNamespace(encoder=None))
    monkeypatch.setattr(beliefnode, "_encoder_for", lambda reg: None)
    monkeypatch.setattr(beliefnode, "node_request", lambda *a, **k: ({"kind": "beliefNode"}, [], []))
    monkeypatch.setattr(encode, "rules_of", lambda served: None)
    monkeypatch.setattr(engine_deepen, "_q_server", lambda reg, vp=False: {})
    items = [
        SimpleNamespace(weight=0.5, exact=True, slots=()),
        SimpleNamespace(weight=0.5, exact=True, slots=()),
    ]
    got = engine_deepen.deepen_move(
        None,
        None,
        0,
        OURS,
        SCARF,
        items,
        None,
        budget=None,
        cells=1.0,
        search="sm",
        other_by_world=[SCARF, STONE],
    )
    start = sent[0]
    assert start["kind"] == "smStart"
    assert start["theirsByWorld"] == [engine_deepen._codes(SCARF), engine_deepen._codes(STONE)]  # noqa: SLF001
    assert start["menus"][1] == engine_deepen._codes(union)  # noqa: SLF001
    assert [len(y) for y in got.replies_by_world] == [2, 2]
    assert got.other_by_world == [SCARF, STONE]
    assert len(got.theirs) == 3 and got.other_marginal is not None
    assert sent[-1] == {"kind": "deepenEnd", "id": 7}
    # A column off a world's menu costs that world nothing (its price there is a placeholder).
    eq, _prices = engine_deepen._equilibrium(start | got.snapshot, np.array([0.5, 0.5]), 2, 3)  # noqa: SLF001
    assert eq.col_ev_loss[0][2] == 0.0 and eq.col_ev_loss[1][0] == 0.0
    # The control: without the mask the placeholder 1.0 reads as a large loss.
    unmasked = dict(got.snapshot)
    unmasked.pop("avail")
    eq2, _ = engine_deepen._equilibrium(unmasked, np.array([0.5, 0.5]), 2, 3)  # noqa: SLF001
    assert eq2.col_ev_loss[0][2] > 0.3


# ------------------------------------------------------------------------------ the worlds' menus


def _world(label: str, weight: float, tag: str) -> Any:  # noqa: ANN401
    return SimpleNamespace(label=label, weight=weight, position=SimpleNamespace(tag=tag), foe_roster=None)


def test_each_world_is_ranked_on_its_own_position(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokeuraou import cts_belief

    asked: list[str] = []

    def menus(pos: Any) -> tuple[list[SideAction], list[SideAction]]:  # noqa: ANN401
        asked.append(pos.tag)
        return (OURS, SCARF) if pos.tag == "scarf" else (OURS[::-1], STONE)

    worlds = [_world("scarf", 0.6, "scarf"), _world("stone", 0.4, "stone")]
    ours, other = cts_belief.world_menus(None, worlds, 0, menus=menus)
    assert asked == ["scarf", "stone"]
    assert ours == OURS and other == [SCARF, STONE]  # ours: the heaviest world's ranking

    seen: dict[str, Any] = {}
    monkeypatch.setattr(humanplay, "solve_move", lambda *a, **k: seen.update(args=a, kwargs=k) or "solved")
    assert (
        cts_belief.solve_cts_move(None, "pos", worlds, 0, "leaf", budget=None, cells=4000.0, menus=menus)
        == "solved"
    )
    assert seen["kwargs"]["other_by_world"] == [SCARF, STONE]
    assert seen["kwargs"]["search"] == "sm"
    items = seen["args"][5][1]
    assert [round(i.weight, 6) for i in items] == [0.6, 0.4]
    assert [i.position.tag for i in items] == ["scarf", "stone"]
    # One world: the plain read of that world (no per-world menus, its own position).
    cts_belief.solve_cts_move(None, "pos", worlds[:1], 0, "leaf", budget=None, cells=4000.0, menus=menus)
    assert seen["kwargs"]["other_by_world"] is None
    assert seen["args"][1].tag == "scarf"


# ------------------------------------------------------------------------------ K-sheet selection


def _answer(n: int, k: int, stage: str) -> dict[str, Any]:
    rng = np.random.default_rng(3)
    mats = [rng.random((n, n)) for _ in range(k)]
    flat = np.concatenate([m.reshape(-1) for m in mats]).astype("<f8")
    x = [1.0 / n] * n
    ys = [[1.0 / n] * n for _ in range(k)]
    return {
        "kind": "ctsSelectionSolve",
        "stage": stage,
        "matrices": base64.b64encode(flat.tobytes()).decode(),
        "x": x,
        "ys": ys,
        "value": 0.5,
        "stage1": {"value": 0.49, "x": x, "ys": ys},
        "read": {"cells": 12, "planned": 16, "branches": 13, "sims": 3000, "cut": True},
        "shift": [0.01] * k,
        "evaluated": 100,
        "antisymmetry": 0.0,
        "seconds": 1.5,
        "stage1Seconds": 0.5,
    }


def test_the_k_sheet_selection_is_one_port_request(monkeypatch: pytest.MonkeyPatch, reg) -> None:  # noqa: ANN001
    from pokeuraou import beliefnode, encode, rustworker, vpq

    n = 90
    sent: list[dict[str, Any]] = []

    class Port:
        def _exchange(self, request: dict[str, Any]) -> dict[str, Any]:
            sent.append(request)
            return _answer(n, len(request["classes"]), "sm" if "node" in request else "d1")

    owner = SimpleNamespace(
        address="h:1", model="value", _block=SimpleNamespace(name="b", size=64), batch_size=8, encoder=None
    )
    monkeypatch.setattr(engine, "ask", lambda reg, fn: fn(Port()))
    monkeypatch.setattr(beliefnode, "served_leaf", lambda leaf, why: owner)
    monkeypatch.setattr(encode, "rules_of", lambda served: SimpleNamespace(mega_from_slots=False))
    arm = SimpleNamespace(
        properties=True,
        encoder=SimpleNamespace(rules=SimpleNamespace(mega_from_slots=False)),
        server_json=lambda: {"address": "h:1", "model": "vpq"},
    )
    monkeypatch.setattr(vpq, "installed", lambda name="": arm)
    monkeypatch.setattr(rustworker, "static_node", lambda *a: {"widths": [16, 16]})
    six = [
        SampledSet(species=s.id, ability="", item=None, nature="Hardy", sp={}, moves=["protect"])
        for s in sorted(reg.team_legal_species, key=lambda s: s.id)[:6]
    ]
    sheets = [
        selection.SpreadClass(weight=0.7, sets=tuple(six), label="a"),
        selection.SpreadClass(weight=0.3, sets=tuple(six), label="b"),
    ]
    analysis, read = selection.solve_selection_cts(reg, six, sheets, "leaf", stage="d1")
    assert "node" not in sent[-1] and sent[-1]["rect"] == 0 and sent[-1]["weights"] == [0.7, 0.3]
    assert read.stage == "d1" and len(analysis.matrices) == 2
    analysis, read = selection.solve_selection_cts(reg, six, sheets, "leaf", stage="sm", seconds=30.0)
    request = sent[-1]
    assert request["kind"] == "ctsSelectionSolve" and request["sm"]["prior"] == "vp"
    assert request["deadlineMs"] == 30000.0 and request["rect"] == selection.CTS_RECT
    assert (read.stage, read.cells, read.planned, read.cut) == ("sm", 12, 16, True)
    eq = analysis.equilibrium
    assert np.allclose(eq.col_marginal, 0.7 * eq.col_strategies[0] + 0.3 * eq.col_strategies[1])
    row_ev = (
        0.7 * analysis.matrices[0] @ eq.col_strategies[0] + 0.3 * analysis.matrices[1] @ eq.col_strategies[1]
    )
    assert np.allclose(eq.row_ev, row_ev)
    with pytest.raises(ValueError, match="stage"):
        selection.solve_selection_cts(reg, six, sheets, "leaf", stage="d2")


def test_the_ranked_summary_shows_the_other_side_at_the_sheets_weights(reg) -> None:  # noqa: ANN001
    six = [
        SampledSet(species=s.id, ability="", item=None, nature="Hardy", sp={}, moves=["protect"])
        for s in sorted(reg.team_legal_species, key=lambda s: s.id)[:6]
    ]
    selections = ((0, 1, 2, 3), (2, 3, 4, 5))
    entry = BookEntry(
        key="k",
        player="",
        place=0,
        selections=selections,
        our_strategy=np.array([1.0, 0.0]),
        our_ev_loss=np.zeros(2),
        class_weights=np.array([0.75, 0.25]),
        class_sets=(tuple(six), tuple(six)),
        their_strategies=(np.array([1.0, 0.0]), np.array([0.0, 1.0])),
        their_ev_loss=(np.zeros(2), np.zeros(2)),
        value=0.5,
        duality_gap=0.0,
        antisymmetry_error=0.0,
        seconds=1.0,
        model="m",
        notes=(),
    )
    summary = selection_summary(entry, reg, six, six)
    probs = {tuple(s["indices"]): s["p"] for s in summary["theirs"]["selections"]}
    assert probs == {(0, 1, 2, 3): 0.75, (2, 3, 4, 5): 0.25}
    # The control: one sheet shows its own strategy.
    one = dataclasses.replace(
        entry,
        class_weights=np.array([1.0]),
        class_sets=(tuple(six),),
        their_strategies=(np.array([0.0, 1.0]),),
        their_ev_loss=(np.zeros(2),),
    )
    assert {tuple(s["indices"]) for s in selection_summary(one, reg, six, six)["theirs"]["selections"]} == {
        (2, 3, 4, 5)
    }


# ------------------------------------------------------------------------------ FieldPrior.worlds


def _member(reg, species: str, item: str | None, moves: list[str]) -> TeamMember:  # noqa: ANN001
    return TeamMember(
        species=species,
        ability=to_id(reg.species[species].abilities[0]),
        item=item,
        nature="Adamant",
        moves=tuple(moves),
    )


def _standings(teams: list[list[TeamMember]]) -> Standings:
    return Standings(
        event="Test Open",
        event_format="M-C",
        player_count=len(teams),
        teams=[
            TournamentTeam(
                player=f"p{i}",
                place=i,
                country="",
                wins=0,
                losses=0,
                made_cut=False,
                phase_two=False,
                members=tuple(t),
            )
            for i, t in enumerate(teams)
        ],
    )


def _two_species(reg) -> tuple[str, str]:  # noqa: ANN001
    out, bases = [], set()
    for found in sorted(reg.team_legal_species, key=lambda s: s.id):
        if found.is_mega or found.base_species in bases:
            continue
        bases.add(found.base_species)
        out.append(found.id)
        if len(out) == 2:
            return out[0], out[1]
    raise AssertionError("two species")


def test_field_worlds_are_the_joint_of_the_species_sets(reg) -> None:  # noqa: ANN001
    a, b = _two_species(reg)
    moves = ["protect", "fakeout", "earthquake", "closecombat"]
    teams = [
        [_member(reg, a, "choicescarf", moves), _member(reg, b, "leftovers", moves)] for _ in range(6)
    ] + [[_member(reg, a, "focussash", moves), _member(reg, b, "choicescarf", moves)] for _ in range(4)]
    prior = FieldPrior(reg, _standings(teams), None)
    sheets = prior.worlds([a, b], k=8, per_species=2)
    assert abs(sum(w for w, _ in sheets) - 1.0) < 1e-9
    assert [w for w, _ in sheets] == sorted((w for w, _ in sheets), reverse=True)
    items = [tuple(s.item for s in six) for _w, six in sheets]
    # The Item Clause leaves out the sheet with two Choice Scarves.
    assert ("choicescarf", "choicescarf") not in items
    assert items[0] == ("choicescarf", "leftovers")
    assert {("focussash", "choicescarf"), ("focussash", "leftovers")} <= set(items)
    # A set given by hand is its species' only set.
    hand = SampledSet(
        species=a,
        ability=to_id(reg.species[a].abilities[0]),
        item="lifeorb",
        nature="Modest",
        sp={},
        moves=["protect"],
    )
    fixed = prior.worlds([a, b], k=8, per_species=2, fixed={0: hand})
    assert all(six[0] is hand for _w, six in fixed)
    assert len(prior.worlds([a, b], k=1)) == 1
    # The control: a field where every sheet breaks the Item Clause has no world.
    clash = FieldPrior(
        reg,
        _standings(
            [[_member(reg, a, "choicescarf", moves), _member(reg, b, "choicescarf", moves)] for _ in range(5)]
        ),
        None,
    )
    if reg.meta.item_clause is not None:
        with pytest.raises(RankedError):
            clash.worlds([a, b], k=4, per_species=1)


def test_ranked_entry_cts_sheets_defaults_opt_in_and_stub_accepts_sheets(reg) -> None:  # noqa: ANN001
    """Must-Fix 1 & SF7: --cts-sheets defaults to 0 (opt-in) and stub_solver accepts sheets=."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "ranked_entry_tool", Path(__file__).resolve().parents[1] / "tools" / "ranked_entry.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # stub_solver must accept sheets= without TypeError.
    import inspect

    sig = inspect.signature(mod.stub_solver(reg))
    assert "sheets" in sig.parameters
    src = (Path(__file__).resolve().parents[1] / "tools" / "ranked_entry.py").read_text(encoding="utf-8")
    assert '"--cts-sheets", type=int, default=0' in src
