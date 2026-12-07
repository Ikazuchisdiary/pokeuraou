"""The port's roads are the only roads (IKA-460 stage 4).

A game's nodes (the hidden bench's node, the replacement node, the menus, the turn's advance)
are asked of the port on the inference server's leaf. What these hold, on `tests/_served.py`'s
stand-in server (no torch, no GPU):

- **a request the port faults on stops the game with its words** (`engine_lp.EngineFault`: the
  request's name and what the port said), and is not solved again in Python. The control that
  the check can fail: with nothing injected, nothing is raised and the node ran in the port.
- **a leaf held in the process is refused** (`beliefnode.UnservedLeaf`) with a sentence that
  says what to start, where the old road scored it here.
- **the roads ran**: `engine_lp.COUNTS` moves on a node, the positive control the old flag tests
  read.

What the old tests of each stage compared against the Python road (to the bit) is gone with the
road: records/IKA-460.md lists each and what replaced it.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokeuraou import beliefnode, engine, engine_client, engine_lp
from pokeuraou.action_filter import narrow
from pokeuraou.beliefnode import UnservedLeaf, belief_payoffs
from pokeuraou.chance import ChanceConfig
from pokeuraou.encode import Encoder
from pokeuraou.hidden import completions
from pokeuraou.payoff import HP_SHARE

from ._served import hp_share_leaf
from .test_beliefnode import setup  # noqa: F401 - fixture


def _node(setup):  # noqa: ANN001, ANN202, F811
    reg, sheet, position = setup
    ours = narrow(reg, position, 0, limit=6).actions
    theirs = narrow(reg, position, 1, limit=6).actions
    spreads = {s: completions(reg, position, s, sheet) for s in (0, 1)}
    return reg, position, ours, theirs, spreads


def test_the_node_is_the_ports(setup) -> None:  # noqa: ANN001, F811
    reg, position, ours, theirs, spreads = _node(setup)
    before = dict(engine_lp.COUNTS)
    got = belief_payoffs(
        reg, position, ours, theirs, hp_share_leaf(), budget=ChanceConfig.matrix(), spreads=spreads,
        solve=(0, 1),
    )
    assert engine_lp.COUNTS["nodes"] == before["nodes"] + 1
    assert engine_lp.COUNTS["crossings"] == before["crossings"] + 1
    assert set(got.solved) == {0, 1}


def test_a_fault_of_the_port_stops_with_its_words(setup, monkeypatch) -> None:  # noqa: ANN001, F811
    reg, position, ours, theirs, spreads = _node(setup)
    leaf = hp_share_leaf()
    # The control: nothing injected, nothing raised.
    belief_payoffs(reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix(), spreads=spreads)
    monkeypatch.setattr(engine_client.RustNode, "belief_node",
                        lambda self, request: {"err": {"class": "fault", "msg": "injected"}})
    with pytest.raises(engine_lp.EngineFault, match="beliefNode.*injected") as caught:
        belief_payoffs(reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix(), spreads=spreads)
    assert caught.value.where == "beliefNode" and caught.value.why == "injected"


def test_a_cell_refusal_is_booked_then_raised_with_its_cells(setup, monkeypatch) -> None:  # noqa: ANN001, F811
    """Protocol 3: a `beliefNode` refused cell by cell says so in its envelope alone (`err.cells`,
    no top-level `refused`); its fills are booked before the refusal is raised, and a server's
    OOM is raised as `ServerOutOfMemory` before anything is booked."""
    from pokeuraou.inference import ServerOutOfMemory

    reg, position, ours, theirs, spreads = _node(setup)
    leaf = hp_share_leaf()
    booked: list = []
    monkeypatch.setattr(beliefnode, "book_node", lambda answer, *_args: booked.append(answer["fills"]))
    cells = [[0, 1, "ability: iceface"]]
    reply: dict = {"err": {"class": "refused", "msg": "the port refused 1 cell(s)", "cells": cells},
                   "fills": ["booked"]}
    monkeypatch.setattr(engine_client.RustNode, "belief_node", lambda self, request: reply)
    with pytest.raises(engine.EngineRefused, match="iceface") as caught:
        belief_payoffs(reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix(), spreads=spreads)
    assert caught.value.cells == [(0, 1, "ability: iceface")]
    assert booked == [["booked"]]
    booked.clear()
    reply = {"err": {"class": "server", "msg": "cuda full", "oom": True, "capGb": 12.0}}
    with pytest.raises(ServerOutOfMemory, match="cuda full"):
        belief_payoffs(reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix(), spreads=spreads)
    assert booked == []


def test_the_lps_fault_stops_too(setup, monkeypatch) -> None:  # noqa: ANN001, F811
    reg, *_ = setup
    games = [np.array([[0.5, 0.2], [0.1, 0.4]])]
    assert not isinstance(engine_lp.solve_many(reg, games)[0], Exception)
    monkeypatch.setattr(engine_client.RustNode, "lp",
                        lambda self, request: {"err": {"class": "fault", "msg": "injected"}})
    with pytest.raises(engine_lp.EngineFault, match="`lp`.*injected"):
        engine_lp.solve_many(reg, games)


def test_the_advance_of_a_turn_stops_on_a_fault(setup, monkeypatch) -> None:  # noqa: ANN001, F811
    reg, position, ours, theirs, _spreads = _node(setup)
    rng = np.random.default_rng(1)
    chosen = [ours[0], theirs[0]]
    assert engine.advance(reg, position, chosen, ChanceConfig.exact(), rng).index is not None
    original = engine_client.RustNode._exchange  # noqa: SLF001

    def exchange(self: engine_client.RustNode, request: dict) -> dict:
        if request.get("kind") == "advanceTurn":
            return {"err": {"class": "fault", "msg": "injected"}}
        return original(self, request)

    monkeypatch.setattr(engine_client.RustNode, "_exchange", exchange)
    restarts = engine_client._RESTARTS  # noqa: SLF001
    with pytest.raises(engine_lp.EngineFault, match="advanceTurn.*injected"):
        engine.advance(reg, position, chosen, ChanceConfig.exact(), rng)
    # The port answered, so the process was not started again.
    assert restarts == engine_client._RESTARTS  # noqa: SLF001


@pytest.mark.unserved
def test_a_leaf_held_here_is_refused(setup) -> None:  # noqa: ANN001, F811
    reg, position, ours, theirs, spreads = _node(setup)
    with pytest.raises(UnservedLeaf, match="inference.RemoteValue"):
        belief_payoffs(
            reg, position, ours, theirs, HP_SHARE.batch, budget=ChanceConfig.matrix(), spreads=spreads
        )
    with pytest.raises(UnservedLeaf):
        beliefnode.served_leaf(lambda positions: np.zeros(len(positions)))
    # A served leaf is accepted as itself.
    leaf = hp_share_leaf()
    assert beliefnode.served_leaf(leaf) is leaf
    assert beliefnode.served_leaf(leaf.__call__) is leaf
    assert isinstance(leaf.encoder, Encoder)
