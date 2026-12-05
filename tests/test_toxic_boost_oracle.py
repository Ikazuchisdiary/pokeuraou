"""Toxic Boost in the port, played against Showdown in Reg M-D.

Showdown 7aa073fb2, data/mods/champions/abilities.ts::

    toxicboost: {
        inherit: true,
        onBasePower(basePower, attacker, defender, move) {
            if ((attacker.status === 'psn' || attacker.status === 'tox') && move.category === 'Physical') {
                return this.chainModify(2);
            }
        },
    },

-- double base power at the base game's `onBasePowerPriority: 19`, where the port had an
Attack 1.5. Zangoose, its holder, is legal from Reg M-D. The case is a poisoned Zangoose's
Close Combat; the control is the same hit unpoisoned. The positive control is the poisoned
case on the exe before this change.
"""

from __future__ import annotations

import pytest

from pokeuraou import engine_client
from pokeuraou.actions import side_actions
from pokeuraou.oracle import Oracle, RandomnessPolicy, TeamSet
from pokeuraou.position import Position

from .test_dragon_energy_oracle import BUDGET, MD, _hp, bridged, md  # noqa: F401

pytestmark = pytest.mark.oracle


def _mon(species: str, ability: str, moves: list[str], spe: int, **sp: int) -> TeamSet:
    spread = {"hp": 20, "atk": 20, "def": 10, "spa": 20, "spd": 10, "spe": spe}
    spread.update(sp)
    return TeamSet(species=species, ability=ability, nature="Serious", moves=moves, sp=spread)


def _teams() -> tuple[list[TeamSet], list[TeamSet]]:
    mine = [
        # 1 Close Combat, 2 Protect, 3 Agility.
        _mon("Zangoose", "Toxic Boost", ["closecombat", "protect", "agility"], 0, atk=32),
        _mon("Swampert", "Damp", ["protect", "earthquake", "agility"], 20),
    ]
    theirs = [
        # 1 Toxic, 2 Protect, 3 Light Screen.
        _mon("Garchomp", "Rough Skin", ["toxic", "protect", "lightscreen"], 10),
        # Fighting is resisted, so the hit is far from a knockout either way.
        _mon("Corviknight", "Pressure", ["lightscreen", "protect", "roost"], 10, hp=32),
        _mon("Milotic", "Marvel Scale", ["protect", "recover"], 0),
    ]
    return mine, theirs


#: The compared turn: Close Combat into Corviknight beside a Protecting Swampert; Garchomp
#: Protects, Corviknight puts up Light Screen.
COMPARED = ["move 1 2, move 1", "move 2, move 1"]
#: name -> setup turns. Poisoned: Garchomp's Toxic on Zangoose, which uses Agility.
CASES: dict[str, list[list[str]]] = {
    "poisoned": [["move 3, move 3", "move 1 1, move 1"]],
    "control-healthy": [["move 3, move 3", "move 3, move 1"]],
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(md, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001, F811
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
    handle.close()
    zangoose = before.sides[0].pokemon[before.sides[0].active[0]]
    assert (zangoose.status in ("psn", "tox")) is (name == "poisoned"), zangoose.status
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
    picked = node.resolve(before, actions, BUDGET, select=0)
    assert picked is not None and picked.position is not None
    theirs_hp, ours_hp = _hp(after), _hp(picked.position)
    assert 0 < theirs_hp["p2.corviknight"] < before.sides[1].pokemon[1].hp, "the hit landed"
    assert ours_hp == theirs_hp, f"{name}: showdown {theirs_hp} != rust {ours_hp}"
