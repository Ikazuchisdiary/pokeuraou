"""The production roads have no Python resolver behind them (IKA-209): switched off, they stop.

`POKEURAOU_RUST_NODE=0` used to mean "resolve in Python". The roads generation, the analyser
and the selection solve take (`pokeuraou.engine`) have nothing to fall back to, so with the
bridge switched off they raise `EngineUnavailable` rather than quietly doing something else.
resolve.py's own `batched_payoffs` -- the tools' road -- honoured it until IKA-212 deleted it.
"""

from __future__ import annotations

import pytest

from pokeuraou import engine, engine_client
from pokeuraou.action_filter import narrow
from pokeuraou.chance import ChanceConfig
from pokeuraou.damage import register_mega_stones
from pokeuraou.payoff import HP_SHARE
from pokeuraou.regulation import load_regulation
from pokeuraou.selfplay import position_from_sets
from pokeuraou.teams import load_roster


@pytest.fixture()
def reg():  # noqa: ANN201
    loaded = load_regulation("gen9championsvgc2026regmb")
    register_mega_stones(loaded)
    return loaded


def _sets():  # noqa: ANN202
    sheet = {entry.species: entry for entry in load_roster("rizabanadohido").sets}
    own = [sheet[n] for n in ("venusaur", "sylveon", "charizard", "garchomp")]
    foe = [sheet[n] for n in ("incineroar", "toxapex", "garchomp", "venusaur")]
    return own, foe


def test_the_roads_answer_with_the_bridge_on(reg, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """The control: the same calls answer when the bridge is on (the default)."""
    if not engine_client.binary_path().exists():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}; `cargo build --release`")
    monkeypatch.delenv(engine_client.ENV_ENABLE, raising=False)
    engine_client.reset()
    pos = position_from_sets(reg, *_sets())
    row = narrow(reg, pos, 0, limit=2).actions
    col = narrow(reg, pos, 1, limit=2).actions
    payoff, _notes = engine.batched_payoff(reg, pos, row, col, HP_SHARE.batch, budget=ChanceConfig.matrix())
    assert payoff.shape == (len(row), len(col))
    engine_client.reset()


def test_switched_off_the_roads_stop(reg, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    if not engine_client.binary_path().exists():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}; `cargo build --release`")
    monkeypatch.delenv(engine_client.ENV_ENABLE, raising=False)
    engine_client.reset()
    pos = position_from_sets(reg, *_sets())
    row = narrow(reg, pos, 0, limit=2).actions
    col = narrow(reg, pos, 1, limit=2).actions
    engine_client.reset()
    monkeypatch.setenv(engine_client.ENV_ENABLE, "0")
    try:
        with pytest.raises(engine_client.EngineUnavailable):
            position_from_sets(reg, *_sets())
        with pytest.raises(engine_client.EngineUnavailable):
            engine.batched_payoff(reg, pos, row, col, HP_SHARE.batch, budget=ChanceConfig.matrix())
        with pytest.raises(engine_client.EngineUnavailable):
            engine.replacements_needed(reg, pos)
    finally:
        engine_client.reset()
