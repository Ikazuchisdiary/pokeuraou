"""The user's Electric Terrain and Baton Pass build (IKA-419), played against Showdown.

The build: Mega Raichu X (Electric Surge on the Mega Evolution) sets Electric Terrain,
Espathra (Speed Boost, Electric Seed) raises its stats with Calm Mind, the Seed and Speed
Boost, and Baton Pass hands them to a partner; Politoed's rain and Mega Charizard Y's sun
play into Solar Beam, Electro Shot and Weather Ball.

Showdown a5df827, the pieces each case looks at:

* data/pokedex.ts `raichumegax: abilities: { 0: "Electric Surge" }`; the Mega Evolution
  runs the new ability's `onStart`, which sets the terrain before any move.
* data/items.ts `electricseed`: `onStart` and `onTerrainChange` use the item under
  Electric Terrain, `boosts: { def: 1 }` (Defense, not Special Defense).
* data/abilities.ts `speedboost`: `onResidual(pokemon) { if (pokemon.activeTurns)
  this.boost({ spe: 1 }); }`.
* data/moves.ts `batonpass`: `selfSwitch: 'copyvolatile'`, so the replacement gets the
  user's boosts and its copyable volatiles (`Pokemon#copyVolatileFrom`).
* data/moves.ts `risingvoltage`: 140 power on a grounded target in Electric Terrain;
  `luminacrash`: a 100% `spd: -2` secondary.
* Solar Beam fires at once in the sun and charges (and hits at half power) in the rain;
  Electro Shot fires at once in the rain; Weather Ball is a 100-power Fire move in the sun.

Each case plays in Showdown and holds the port's one outcome (deterministic budget, a
paused turn resumed with Showdown's replacement) to it. Two of them diverged before
IKA-419's fixes, which is the positive control (`POKEURAOU_RUST_NODE_BIN=<old exe>`):
Baton Pass was a plain self-switch that left the boosts behind (with a "status move:
batonpass" note), and Rising Voltage doubled into a target that is not grounded (silently).
"""

from __future__ import annotations

import os

import pytest

from pokeuraou import engine_client
from pokeuraou.actions import ally_targets, side_actions, switch_actions_after_faint
from pokeuraou.oracle import Oracle, RandomnessPolicy, TeamSet
from pokeuraou.position import Position

from ._port import ChanceConfig, resolve_turn, resume_turn
from .conftest import FORMAT_ID

pytestmark = pytest.mark.oracle

BUDGET = ChanceConfig.deterministic(0)

#: The user's sets (examples/diag-team-ika419.json), with moves picked for the cases.
RAICHU = TeamSet(
    species="Raichu", ability="Lightning Rod", nature="Timid", item="Raichunite X",
    moves=["Fake Out", "Rising Voltage", "Reflect", "Protect"],
    sp={"hp": 29, "def": 5, "spe": 32},
)
ESPATHRA = TeamSet(
    species="Espathra", ability="Speed Boost", nature="Timid", item="Electric Seed",
    moves=["Lumina Crash", "Baton Pass", "Calm Mind", "Protect"],
    sp={"hp": 2, "spa": 32, "spe": 32},
)
CHARIZARD = TeamSet(
    species="Charizard", ability="Blaze", nature="Timid", item="Charizardite Y",
    moves=["Heat Wave", "Weather Ball", "Solar Beam", "Protect"],
    sp={"hp": 22, "def": 15, "spa": 11, "spd": 1, "spe": 17},
)
WHIMSICOTT = TeamSet(
    species="Whimsicott", ability="Chlorophyll", nature="Timid", item="Life Orb",
    moves=["Moonblast", "Solar Beam", "Psychic", "Protect"],
    sp={"hp": 2, "spa": 32, "spe": 32},
)
#: Whimsicott with Sunny Day (not the user's set: a weather move into its own weather).
SUNNY_WHIMSICOTT = TeamSet(
    species="Whimsicott", ability="Chlorophyll", nature="Timid", item="Life Orb",
    moves=["Moonblast", "Sunny Day", "Psychic", "Protect"],
    sp={"hp": 2, "spa": 32, "spe": 32},
)
POLITOED = TeamSet(
    species="Politoed", ability="Drizzle", nature="Calm", item="Sitrus Berry",
    moves=["Muddy Water", "Encore", "Rain Dance", "Psych Up"],
    sp={"hp": 32, "def": 24, "spd": 7, "spe": 3},
)
ARCHALUDON = TeamSet(
    species="Archaludon", ability="Stamina", nature="Bold", item="Leftovers",
    moves=["Electro Shot", "Dragon Pulse", "Snarl", "Protect"],
    sp={"hp": 32, "def": 10, "spa": 5, "spd": 18, "spe": 1},
)


def _foe(species: str, ability: str, moves: tuple[str, ...] = ()) -> TeamSet:
    """Bulky foes that Protect or Helping Hand (Splash is not in Reg M-C), so the user's
    side acts on a known board; a third and fourth move for the cases that need one."""
    return TeamSet(
        species=species, ability=ability, nature="Serious",
        moves=["Protect", "Helping Hand", *moves],
        sp={"hp": 32, "def": 16, "spd": 16},
    )


#: Incineroar is grounded and immune to Lumina Crash; Corviknight (Flying) is not grounded.
FOES = [_foe("Incineroar", "Blaze"), _foe("Corviknight", "Pressure"), _foe("Milotic", "Marvel Scale")]
#: Foes that put volatiles on the user's side for Baton Pass to carry or leave: Taunt and
#: Leech Seed have no `noCopy`, Yawn has (not legal sets: the bridge does not check
#: learnsets).
STATUSERS = [
    _foe("Incineroar", "Blaze", ("Taunt", "Yawn")),
    _foe("Corviknight", "Pressure", ("Leech Seed",)),
    _foe("Milotic", "Marvel Scale"),
]
#: Foe choice: both Helping Hand (nothing reaches my side).
IDLE = "move 2 -2, move 2 -1"

#: The volatiles a case compares (the charging turn's, and Baton Pass's copyable ones and
#: its left-behind Yawn), each with its duration, counter and extra fields.
VOLATILES = {
    "twoturnmove", "solarbeam", "electroshot", "focusenergy", "substitute", "taunt",
    "leechseed", "yawn", "confusion",
}

#: A Baton Pass user that also sets up Substitute and Focus Energy (not a legal set: the
#: bridge does not check learnsets).
PASSER = TeamSet(
    species="Espathra", ability="Speed Boost", nature="Timid", item="Sitrus Berry",
    moves=["Substitute", "Baton Pass", "Focus Energy", "Draco Meteor"],
    sp={"hp": 32, "spa": 32, "spe": 2},
)


def _case(mine, team, setup, turn, shown, replace=None, port_turn=None, foes=None, needs=None):  # noqa: ANN001, ANN202, PLR0913
    return (mine, team, setup, turn, shown, replace, port_turn or turn, foes or FOES, needs)


#: name -> (my six or fewer, team order, setup turns, compared turn, Showdown log line,
#: my replacement choice when the compared turn asks for one, the compared turn as the
#: port's menu names it when that differs: a charging move's second turn is Showdown's
#: only "move 1" but the port keeps the move's own index, the foes, and a (species,
#: volatile) my side must carry before the compared turn).
CASES: dict[str, tuple] = {
    # Mega Raichu X sets the terrain at the Mega Evolution; Espathra beside it eats its Seed
    # at once (Defense +1), and Speed Boost raises Speed at the end of the turn.
    "mega-raichu-x-surge-seed-speed-boost": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 3 mega, move 4", IDLE], "|-enditem|p1b: Espathra|Electric Seed",
    ),
    # Control: without the Mega Evolution there is no terrain and the Seed stays.
    "control-no-mega-no-terrain": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 3, move 4", IDLE], "|move|p1a: Raichu|Reflect",
    ),
    # Rising Voltage in the terrain into grounded Incineroar: 140 power.
    "rising-voltage-terrain-grounded": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 2 1 mega, move 4", IDLE], "|move|p1a: Raichu|Rising Voltage|p2a: Incineroar",
    ),
    # Rising Voltage in the terrain into Corviknight, which is not grounded: 70 power.
    "rising-voltage-terrain-ungrounded": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 2 2 mega, move 4", IDLE], "|move|p1a: Raichu|Rising Voltage|p2b: Corviknight",
    ),
    # Control: the same hit into Corviknight with no terrain (70 power in both engines).
    "control-rising-voltage-no-terrain-ungrounded": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 2 2, move 4", IDLE], "|move|p1a: Raichu|Rising Voltage|p2b: Corviknight",
    ),
    # Control: Rising Voltage with no terrain.
    "control-rising-voltage-no-terrain": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 2 1, move 4", IDLE], "|move|p1a: Raichu|Rising Voltage|p2a: Incineroar",
    ),
    # Lumina Crash into Corviknight: damage and Special Defense -2.
    "lumina-crash-lowers-spd": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 4, move 1 2", IDLE], "|-unboost|p2b: Corviknight|spd|2",
    ),
    # ... in the terrain the Mega just set, with the Seed and Speed Boost on the user.
    "lumina-crash-in-terrain": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 4 mega, move 1 2", IDLE], "|-unboost|p2b: Corviknight|spd|2",
    ),
    # Calm Mind (with Seed and Speed Boost) on turn 1, Baton Pass to Charizard on turn 2:
    # the boosts go with it.
    "baton-pass-hands-the-boosts-on": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [["move 3 mega, move 3", IDLE]],
        ["move 4, move 2", IDLE], "|switch|p1b: Charizard", replace="pass, switch 3",
    ),
    # Lowered stats go too: Draco Meteor's Special Attack -2 (and Speed Boost's +1).
    "baton-pass-hands-a-drop-on": _case(
        [RAICHU, PASSER, CHARIZARD], "team 123", [["move 4, move 4 1", IDLE]],
        ["move 4, move 2", IDLE], "|switch|p1b: Charizard", replace="pass, switch 3",
    ),
    # Substitute (with its HP) and Focus Energy go with the boosts.
    "baton-pass-hands-substitute-and-focus-energy": _case(
        [RAICHU, PASSER, CHARIZARD], "team 123",
        [["move 4, move 1", IDLE], ["move 4, move 3", IDLE]],
        ["move 3, move 2", IDLE], "|switch|p1b: Charizard", replace="pass, switch 3",
    ),
    # Leech Seed has no `noCopy`: Showdown hands it on, and it drains Charizard at the end
    # of the turn. (Taunt has none either, but a Taunted Pokemon cannot use Baton Pass.)
    "baton-pass-hands-leech-seed-on": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [["move 4, move 3", "move 2 -2, move 3 2"]],
        ["move 4, move 2", IDLE], "|switch|p1b: Charizard", replace="pass, switch 3",
        foes=STATUSERS, needs=("espathra", "leechseed"),
    ),
    # Yawn is `noCopy`: it stays with Espathra, so Charizard does not fall asleep.
    "baton-pass-leaves-yawn-behind": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [["move 4, move 3", "move 4 2, move 2 -1"]],
        ["move 4, move 2", IDLE], "|switch|p1b: Charizard", replace="pass, switch 3",
        foes=STATUSERS, needs=("espathra", "yawn"),
    ),
    # Baton Pass from the first slot, the partner's turn after it.
    "baton-pass-from-the-left-slot": _case(
        [ESPATHRA, RAICHU, CHARIZARD], "team 123", [["move 3, move 3 mega", IDLE]],
        ["move 2, move 2 1", IDLE], "|switch|p1a: Charizard", replace="switch 3, pass",
    ),
    # Baton Pass with an empty bench: nothing to pass to, the boosts stay on Espathra.
    "baton-pass-with-no-bench": _case(
        [RAICHU, ESPATHRA], "team 12", [["move 3 mega, move 3", IDLE]],
        ["move 4, move 2", IDLE], "|-fail|p1b: Espathra",
    ),
    # Control: the same switch by an ordinary switch action drops the boosts.
    "control-plain-switch-drops-the-boosts": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [["move 3 mega, move 3", IDLE]],
        ["move 4, switch 3", IDLE], "|switch|p1b: Charizard",
    ),
    # Baton Pass with no boosts: the same switch as any self-switch.
    "baton-pass-with-nothing-to-hand-on": _case(
        [RAICHU, ESPATHRA, CHARIZARD], "team 123", [],
        ["move 4, move 2", IDLE], "|switch|p1b: Charizard", replace="pass, switch 3",
    ),
    # Espathra comes in under the terrain: the Seed's onStart.
    "seed-on-switch-in-under-terrain": _case(
        [RAICHU, CHARIZARD, ESPATHRA], "team 123", [["move 3 mega, move 4", IDLE]],
        ["move 4, switch 3", IDLE], "|-enditem|p1b: Espathra|Electric Seed",
    ),
    # Politoed's Psych Up copies Espathra's boosts (the user's team has it). The menu lists
    # the ally target only under `ally_targets('all'|'benefit')`; the test asks for 'all'.
    "psych-up-copies-espathra": _case(
        [ESPATHRA, POLITOED, RAICHU], "team 123", [["move 3, move 3", IDLE]],
        ["move 4, move 4 -1", IDLE], "|-copyboost|p1b: Politoed|p1a: Espathra",
    ),
    # Mega Charizard Y's Drought, then Whimsicott's Solar Beam fires at once in the sun.
    "solar-beam-in-sun": _case(
        [CHARIZARD, WHIMSICOTT, RAICHU], "team 123", [],
        ["move 4 mega, move 2 2", IDLE], "|-anim|p1b: Whimsicott|Solar Beam|p2b: Corviknight",
    ),
    # Weather Ball in the sun: a 100-power Fire move.
    "weather-ball-in-sun": _case(
        [CHARIZARD, WHIMSICOTT, RAICHU], "team 123", [],
        ["move 2 2 mega, move 4", IDLE], "|move|p1a: Charizard|Weather Ball|p2b: Corviknight",
    ),
    # Weather Ball in the rain: a 100-power Water move (Politoed's Drizzle).
    "weather-ball-in-rain": _case(
        [POLITOED, CHARIZARD, RAICHU], "team 123", [],
        ["move 3, move 2 1", IDLE], "|move|p1b: Charizard|Weather Ball|p2a: Incineroar",
    ),
    # Solar Beam in the rain: the charging turn.
    "solar-beam-in-rain-charges": _case(
        [POLITOED, WHIMSICOTT, RAICHU], "team 123", [],
        ["move 3, move 2 1", IDLE], "|-prepare|p1b: Whimsicott|Solar Beam",
    ),
    # ... and the hit at half power on the next turn.
    "solar-beam-in-rain-half-power": _case(
        [POLITOED, WHIMSICOTT, RAICHU], "team 123", [["move 3, move 2 2", IDLE]],
        ["move 3, move 1", IDLE], "|move|p1b: Whimsicott|Solar Beam|p2b: Corviknight",
        port_turn=["move 3, move 2", IDLE],
    ),
    # Solar Beam in Electric Terrain and no weather: it charges; the terrain plays no part.
    "solar-beam-in-electric-terrain-charges": _case(
        [RAICHU, WHIMSICOTT, CHARIZARD], "team 123", [],
        ["move 3 mega, move 2 1", IDLE], "|-prepare|p1b: Whimsicott|Solar Beam",
    ),
    # Electro Shot in the rain: Special Attack +1 and the hit on the same turn.
    "electro-shot-in-rain": _case(
        [POLITOED, ARCHALUDON, RAICHU], "team 123", [],
        ["move 3, move 1 1", IDLE], "|-anim|p1b: Archaludon|Electro Shot|p2a: Incineroar",
    ),
    # Electro Shot in Electric Terrain and no rain: it charges (Special Attack +1).
    "electro-shot-in-terrain-charges": _case(
        [RAICHU, ARCHALUDON, ESPATHRA], "team 123", [],
        ["move 3 mega, move 1 1", IDLE], "|-prepare|p1b: Archaludon|Electro Shot",
    ),
    # Rain Dance in Drizzle's rain: `setWeather` returns false for the same weather, so the
    # rain keeps the turns it had (the port reset them to 5 before IKA-419).
    "rain-dance-in-rain-fails": _case(
        [POLITOED, RAICHU, CHARIZARD], "team 123", [["move 4 -2, move 4", IDLE]],
        ["move 3, move 4", IDLE], "|-fail|p1a: Politoed",
    ),
    # Sunny Day the turn after Mega Charizard Y's Drought set the sun.
    "sunny-day-in-sun-fails": _case(
        [CHARIZARD, SUNNY_WHIMSICOTT, RAICHU], "team 123", [["move 4 mega, move 4", IDLE]],
        ["move 2 1, move 2", IDLE], "|-fail|p1b: Whimsicott",
    ),
    # Control: Rain Dance in the sun replaces it with five turns of rain.
    "control-rain-dance-in-sun": _case(
        [CHARIZARD, POLITOED, RAICHU], "team 123", [],
        ["move 4 mega, move 3", IDLE], "|-weather|RainDance",
    ),
}


def _state(pos: Position) -> dict[str, object]:
    out: dict[str, object] = {
        "weather": pos.field.weather,
        "weather turns": pos.field.weather_duration,
        "terrain": pos.field.terrain,
    }
    for index, side in enumerate(pos.sides):
        out[f"p{index + 1}.active"] = tuple(
            side.pokemon[a].species if a is not None else None for a in side.active
        )
        for mon in side.pokemon:
            out[f"p{index + 1}.{mon.base_species}"] = (
                mon.species,
                mon.hp,
                mon.fainted,
                mon.item,
                tuple(sorted((k, v) for k, v in mon.boosts.items() if v)) if not mon.fainted else (),
                tuple(
                    sorted(
                        # Showdown's `name` in the extra fields is a label only.
                        (v.id, v.duration, v.counter,
                         tuple(sorted((k, x) for k, x in v.extra.items() if k != "name")))
                        for v in mon.volatiles
                        if v.id in VOLATILES
                    )
                ) if not mon.fainted else (),
                mon.status,
            )
    return out


def _actions(reg, pos: Position, choices: list[str]) -> list:  # noqa: ANN001
    out = []
    for side in (0, 1):
        with ally_targets("all"):
            menu = {a.to_choice(): a for a in side_actions(reg, pos, side)}
        assert choices[side] in menu, (choices[side], sorted(menu))
        out.append(menu[choices[side]])
    return out


@pytest.fixture()
def bridged(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    if not engine_client.binary_path().exists():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}; `cargo build --release`")
    monkeypatch.setenv(engine_client.ENV_ENABLE, "1")
    engine_client.reset()
    yield
    engine_client.reset()
    os.environ.pop(engine_client.ENV_ENABLE, None)


def play(reg, oracle: Oracle, name: str) -> tuple[dict, dict, tuple[str, ...]]:  # noqa: ANN001
    """Showdown's state after the compared turn, the port's, and the port's notes."""
    mine, team, setup, choices, shown, replace, port_choices, foes, needs = CASES[name]
    handle = oracle.create(FORMAT_ID, mine, foes, policy=RandomnessPolicy())
    handle.step([team, "team 123"])
    assert handle.choice_errors == [], handle.choice_errors
    for turn in setup:
        handle.step(turn)
        assert handle.choice_errors == [], handle.choice_errors
    before = Position.from_json(handle.position)
    if needs is not None:
        carrier = next(m for m in before.sides[0].pokemon if m.base_species == needs[0])
        assert needs[1] in {v.id for v in carrier.volatiles}, (name, carrier.volatiles)
    for side in before.sides:
        for party in side.pokemon:
            party.stats_override = None
    handle.step(choices)
    assert handle.choice_errors == [], handle.choice_errors
    log = list(handle.log)
    owed = (handle.requests[0] or {}).get("forceSwitch")
    if owed:
        assert replace is not None, f"{name}: Showdown asks for a replacement: {owed}"
        handle.step([replace, None])
        assert handle.choice_errors == [], handle.choice_errors
        log += handle.log
    theirs = _state(Position.from_json(handle.position))
    handle.close()
    assert any(shown in line for line in log), f"Showdown did not do what {name} says: {log}"

    result = resolve_turn(reg, before, _actions(reg, before, port_choices), budget=BUDGET)
    notes = tuple(result.unmodelled)
    if owed:
        assert len(result.suspended) == 1 and not result.branches, (result.branches, result.suspended)
        pause = result.suspended[0]
        pick = next(
            o
            for o in switch_actions_after_faint(reg, pause.position, 0, list(owed))
            if o.to_choice() == replace
        )
        foe_pass = next(iter(switch_actions_after_faint(reg, pause.position, 1, [False, False])))
        result = resume_turn(reg, pause, [pick, foe_pass])
        notes += tuple(result.unmodelled)
    assert len(result.branches) == 1 and not result.suspended, (result.branches, result.suspended)
    return theirs, _state(result.branches[0].position), notes


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(reg, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001
    theirs, ours, notes = play(reg, oracle, name)
    diff = {k: (theirs[k], ours.get(k)) for k in theirs if theirs[k] != ours.get(k)}
    assert not diff, f"{name}: (showdown, port) {diff}"
    # Baton Pass is modelled now: the port no longer reports it.
    assert not [n for n in notes if "batonpass" in n], notes


#: Python's calculator (narrowing's scores, `observe`'s reading of a hit) on Rising Voltage
#: from a Mega Raichu X already out: (setup turns, the hit, the target's party slot).
CALCULATOR_CASES = {
    "terrain-grounded": ([["move 3 mega, move 4", IDLE]], ["move 2 1, move 4", IDLE], 0),
    "terrain-ungrounded": ([["move 3 mega, move 4", IDLE]], ["move 2 2, move 4", IDLE], 1),
    "no-terrain-ungrounded": ([["move 3, move 4", IDLE]], ["move 2 2, move 4", IDLE], 1),
}


@pytest.mark.parametrize("name", sorted(CALCULATOR_CASES))
def test_the_python_calculator_matches_showdown_on_rising_voltage(reg, oracle: Oracle, name: str) -> None:  # noqa: ANN001
    from pokeuraou.damage import calculate, effective_damage, register_mega_stones
    from pokeuraou.moveinfo import MoveContext
    from pokeuraou.view import battler, field_state

    register_mega_stones(reg)
    setup, choices, target = CALCULATOR_CASES[name]
    handle = oracle.create(FORMAT_ID, [RAICHU, ESPATHRA, CHARIZARD], FOES, policy=RandomnessPolicy())
    handle.step(["team 123", "team 123"])
    for turn in setup:
        handle.step(turn)
        assert handle.choice_errors == [], handle.choice_errors
    before = Position.from_json(handle.position)
    handle.step(choices)
    assert handle.choice_errors == [], handle.choice_errors
    after = Position.from_json(handle.position)
    handle.close()
    lost = before.sides[1].pokemon[target].hp - after.sides[1].pokemon[target].hp
    assert lost > 0
    attacker = before.sides[0].pokemon[before.sides[0].active[0]]
    defender = before.sides[1].pokemon[target]
    dfn = battler(reg, defender)
    result = calculate(
        reg, battler(reg, attacker), dfn, "risingvoltage", field_state(before, reg), defender_side=1,
        move_ctx=MoveContext(weather=before.field.weather, terrain=before.field.terrain),
    )
    assert int(effective_damage(result, dfn)[0, 0]) == lost, (name, before.field.terrain)
