"""Last Resort in the port, played against Showdown (IKA-208).

The port refused it ("item-swapping or history move"); Python has the rule. `data/moves.ts`:

    onTry(source) {
        if (source.moveSlots.length < 2) return false;
        let hasLastResort = false;
        for (const moveSlot of source.moveSlots) {
            if (moveSlot.id === 'lastresort') { hasLastResort = true; continue; }
            if (!moveSlot.used) return false;
        }
        return hasLastResort;
    },

`moveSlot.used` is set by `moveUsed` and cleared on a switch. The positive control is the
exe before this change, which refuses these turns.

Since Showdown 7aa073fb2 the champions mod also gives it an `onDisableMove` with the same
test, so before every other move has been used the request leaves it off the menu and the
choice is refused ("Last Resort is disabled") instead of failing in `onTry`. The menus here
(`actions.side_actions` and the port's legal pools) leave it off too; the control is the
same moveset once every other move has been used, where all three offer it.
"""

from __future__ import annotations

import pytest

from pokeuraou import engine_candidates, engine_client
from pokeuraou.actions import side_actions
from pokeuraou.oracle import Oracle, RandomnessPolicy, TeamSet
from pokeuraou.position import Position

from .conftest import FORMAT_ID
from .test_self_destruct_oracle import BUDGET, _actions, _state, bridged  # noqa: F401

pytestmark = pytest.mark.oracle

FILL = ["protect", "helpinghand", "substitute", "irondefense"]
USER = ["lastresort", "protect", "helpinghand", "irondefense"]


def _mon(species: str, ability: str, moves: list[str], spe: int) -> TeamSet:
    spread = {"hp": 32, "atk": 20, "def": 20, "spa": 20, "spd": 20, "spe": spe}
    return TeamSet(species=species, ability=ability, nature="Serious", moves=moves, sp=spread)


TEAMS = (
    [_mon("Kangaskhan", "Scrappy", USER, 20), _mon("Alakazam", "Inner Focus", FILL, 10)],
    [_mon("Garchomp", "Rough Skin", FILL, 2), _mon("Incineroar", "Blaze", FILL, 0)],
)
QUIET = "move 2 -2, move 2 -1"
MINE = "move 2 -1"
LAST_RESORT = [f"move 1 1, {MINE}", QUIET]
SETUP = [
    [f"move 2, {MINE}", QUIET],
    [f"move 3 -2, {MINE}", QUIET],
    [f"move 4, {MINE}", QUIET],
]

#: name -> (setup turns, a Showdown log line that shows the case).
CASES = {
    "last-resort-after-every-other-move": (SETUP, "|move|p1a: Kangaskhan|Last Resort|p2a: Garchomp"),
}
#: How many of the three other moves have been used: Last Resort is on offer only at 3.
USED = [0, 1, 2, 3]


def _play(oracle: Oracle, name: str) -> tuple[Position, dict]:
    setup, shown = CASES[name]
    handle = oracle.create(FORMAT_ID, *TEAMS, policy=RandomnessPolicy())
    handle.step(["team 12", "team 12"])
    for turn in setup:
        handle.step(turn)
        assert handle.choice_errors == [], handle.choice_errors
    before = Position.from_json(handle.position)
    handle.step(LAST_RESORT)
    assert handle.choice_errors == [], handle.choice_errors
    after = _state(Position.from_json(handle.position))
    log = list(handle.log)
    handle.close()
    assert any(line.startswith(shown) for line in log), f"Showdown did not do what {name} says: {log}"
    return before, after


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(reg, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001, F811
    before, theirs = _play(oracle, name)
    node = engine_client.node_for(reg)
    assert node is not None
    actions = _actions(reg, before, LAST_RESORT)
    there = node.resolve(before, actions, BUDGET)
    assert there is not None, "the port refused the turn"
    assert len(there.branches) == 1, there.branches
    picked = node.resolve(before, actions, BUDGET, select=0)
    assert picked is not None and picked.position is not None
    rust_now = _state(picked.position)
    assert rust_now == theirs, f"{name}: showdown {theirs} != rust {rust_now}"


def _offers_last_resort(choices: list[str]) -> bool:
    return any(c.startswith("move 1 ") for c in choices)


@pytest.mark.parametrize("used", USED)
def test_the_menu_offers_last_resort_once_every_other_move_is_used(
    reg, oracle: Oracle, bridged: None, used: int  # noqa: ANN001, F811
) -> None:
    handle = oracle.create(FORMAT_ID, *TEAMS, policy=RandomnessPolicy())
    handle.step(["team 12", "team 12"])
    for turn in SETUP[:used]:
        handle.step(turn)
        assert handle.choice_errors == [], handle.choice_errors
    before = Position.from_json(handle.position)
    request = handle.requests[0]["active"][0]
    showdown = not next(m for m in request["moves"] if m["id"] == "lastresort").get("disabled")
    handle.close()
    ours = [a.to_choice().split(",")[0] for a in side_actions(reg, before, 0)]
    pools = engine_client.require_node(reg).port_lists("legal", [before], each={"raw": True})["pools"][0]
    port = [engine_candidates._action(a).to_choice().split(",")[0] for a in pools[0]]  # noqa: SLF001
    assert showdown is (used == 3), request
    assert _offers_last_resort(ours) is showdown, ours
    assert _offers_last_resort(port) is showdown, port
