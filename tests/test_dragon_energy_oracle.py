"""Dragon Energy in the port, played against Showdown in Reg M-D.

Showdown 7aa073fb2, data/moves.ts (the champions mod does not override it)::

    dragonenergy: {
        basePower: 150,
        basePowerCallback(pokemon, target, move) {
            const bp = move.basePower * pokemon.hp / pokemon.maxhp;
            return bp;
        },
    },

-- Eruption's and Water Spout's formula. The bump to 7aa073fb2 put the move in the M-C and
M-D dumps (Regidrago's), and the port hit with the declared 150 at any HP. Each case plays in
Showdown and holds the port's one outcome to it. The positive control is the hurt case on the
exe before this change; the full-HP case agrees on both.
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from pokeuraou import engine_client
from pokeuraou.actions import side_actions
from pokeuraou.oracle import Oracle, RandomnessPolicy, TeamSet
from pokeuraou.position import Position
from pokeuraou.regulation import load_regulation

from ._port import ChanceConfig

pytestmark = pytest.mark.oracle

MD = "gen9championsvgc2026regmd"
BUDGET = replace(
    ChanceConfig.exact(), enumerate_crit=False, enumerate_secondary=False, enumerate_accuracy=False
).with_fixed_roll(0)


def _mon(species: str, ability: str, moves: list[str], spe: int, **sp: int) -> TeamSet:
    spread = {"hp": 20, "atk": 20, "def": 10, "spa": 20, "spd": 10, "spe": spe}
    spread.update(sp)
    return TeamSet(species=species, ability=ability, nature="Serious", moves=moves, sp=spread)


def _teams() -> tuple[list[TeamSet], list[TeamSet]]:
    mine = [
        # 1 Dragon Energy, 2 Protect, 3 Agility.
        _mon("Regidrago", "Dragon's Maw", ["dragonenergy", "protect", "agility"], 0, spa=32),
        # 1 Protect, 2 Earthquake, 3 Agility (the setup turn's, so the Protect is not a second).
        _mon("Swampert", "Damp", ["protect", "earthquake", "agility"], 20),
    ]
    theirs = [
        # 1 Reflect, 2 Dragon Claw, 3 Protect.
        _mon("Garchomp", "Rough Skin", ["reflect", "dragonclaw", "protect"], 10, atk=32),
        _mon("Incineroar", "Blaze", ["reflect", "lightscreen", "protect"], 10, hp=32),
        _mon("Milotic", "Marvel Scale", ["reflect", "protect"], 0),
    ]
    return mine, theirs


#: The compared turn: Dragon Energy beside a Protecting Swampert; Garchomp Protects and
#: Incineroar takes the hit.
COMPARED = ["move 1, move 1", "move 3, move 1"]
#: name -> setup turns. Hurt: Garchomp's Dragon Claw takes Regidrago's HP down first.
CASES: dict[str, list[list[str]]] = {
    "full-hp": [],
    "hurt": [["move 3, move 3", "move 2 1, move 3"]],
}


@pytest.fixture(scope="module")
def md():  # noqa: ANN201
    return load_regulation(MD)


@pytest.fixture()
def bridged(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    if not engine_client.binary_path().exists():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}; `cargo build --release`")
    monkeypatch.setenv(engine_client.ENV_ENABLE, "1")
    engine_client.reset()
    yield
    engine_client.reset()
    os.environ.pop(engine_client.ENV_ENABLE, None)


def _hp(pos: Position) -> dict[str, int]:
    return {f"p{i + 1}.{m.species}": m.hp for i, side in enumerate(pos.sides) for m in side.pokemon}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(md, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001
    mine, theirs = _teams()
    handle = oracle.create(MD, mine, theirs, policy=RandomnessPolicy())
    handle.step(["team 12", "team 12"])
    for turn in CASES[name]:
        handle.step(turn)
        assert handle.choice_errors == [], handle.choice_errors
    before = Position.from_json(handle.position)
    handle.step(COMPARED)
    assert handle.choice_errors == [], handle.choice_errors
    after = Position.from_json(handle.position)
    log = list(handle.log)
    handle.close()
    assert any("|move|p1a: Regidrago|Dragon Energy|" in line for line in log), log
    regidrago = before.sides[0].pokemon[before.sides[0].active[0]]
    assert (regidrago.hp < regidrago.maxhp) is (name == "hurt")
    for side in before.sides:
        for party in side.pokemon:
            party.stats_override = None
    actions = []
    for side, choice in enumerate(COMPARED):
        menu = {a.to_choice(): a for a in side_actions(md, before, side)}
        assert choice in menu, (choice, sorted(menu))
        actions.append(menu[choice])
    node = engine_client.node_for(md)
    assert node is not None
    there = node.resolve(before, actions, BUDGET)
    assert there is not None, "the port refused the turn"
    assert len(there.branches) == 1, there.branches
    picked = node.resolve(before, actions, BUDGET, select=0)
    assert picked is not None and picked.position is not None
    theirs_hp, ours_hp = _hp(after), _hp(picked.position)
    assert theirs_hp["p2.incineroar"] < before.sides[1].pokemon[1].hp, "the hit landed"
    assert ours_hp == theirs_hp, f"{name}: showdown {theirs_hp} != rust {ours_hp}"
    assert "damaging move: dragonenergy" not in there.unmodelled, there.unmodelled
