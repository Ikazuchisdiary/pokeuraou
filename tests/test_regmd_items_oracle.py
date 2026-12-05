"""Reg M-D's eight new non-mega items in the port, played against Showdown (Phase D2-a).

Showdown 7aa073fb2, data/items.ts (the champions mod overrides none of them):

* Choice Band / Choice Specs: `onModifyAtk` / `onModifySpA`, priority 1, 1.5x. The attacking
  event is the category's (`getDamage` resets `attackStat` before `runEvent('Modify' + ...)`),
  so Body Press's Def is boosted by the Band and Foul Play's borrowed Atk by the user's own.
* Assault Vest: `onModifySpD`, priority 1, 1.5x -- on SpD only, so Psyshock's Def is not --
  and `onDisableMove` for every Status move (the menu half is `test_port_menus.py`'s and the
  `assault-vest-refuses-status-moves` case below).
* Weakness Policy: `onDamagingHit`, `if (!move.damage && !move.damageCallback &&
  typeMod > 0) target.useItem()` with `boosts: {atk: 2, spa: 2}` -- per hit, under Sheer
  Force too, never through a Substitute.
* Flame Orb / Toxic Orb: `onResidualOrder: 28, onResidualSubOrder: 3`,
  `pokemon.trySetStatus(status, pokemon)` -- the holder is its own source, so per-status
  immunities and Misty Terrain stop it, and Immunity does not stop a burn.
* Adrenaline Orb: `onAfterBoost` from Intimidate, unless the drop was capped to 0 or Speed
  is +6 -- also when Clear Body deleted the drop; a Substitute means no `boost` at all.
* Mirror Herb: `onFoeAfterBoost` adds a foe's positive stages, spent at the next
  `onAnyAfterMove` / `onAnyAfterMega` / `onAnySwitchIn` / residual (order 29).

Each case is played by Showdown; the port resolves the compared turn from Showdown's
position and the two states are held equal (HP, status, item, boosts). `fires` names a
protocol line the compared turn must (or, with `!`, must not) hold in Showdown's log, so a
case cannot pass because the effect never came up. The positive control is the exe before
this change, which refused every position holding one of these items.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from pokeuraou import engine_client
from pokeuraou.actions import side_actions
from pokeuraou.oracle import Oracle, RandomnessPolicy, TeamSet
from pokeuraou.position import Position

from .test_dragon_energy_oracle import BUDGET, MD, bridged, md  # noqa: F401

pytestmark = pytest.mark.oracle


def mon(
    species: str, ability: str, moves: list[str], spe: int, item: str | None = None, **sp: int
) -> TeamSet:
    spread = {"hp": 20, "atk": 20, "def": 10, "spa": 20, "spd": 10, "spe": spe}
    spread.update(sp)
    return TeamSet(species=species, ability=ability, nature="Serious", moves=moves, item=item, sp=spread)


@dataclass(frozen=True)
class Case:
    mine: list[TeamSet]
    theirs: list[TeamSet]
    setup: list[list[str]]
    compared: list[str]
    #: A protocol fragment the compared turn's log holds in Showdown ("!" for must not).
    fires: list[str] = field(default_factory=list)


def state(pos: Position) -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    for index, side in enumerate(pos.sides):
        for party in side.pokemon:
            out[f"p{index + 1}.{party.species}"] = (
                party.hp,
                party.fainted,
                None if party.fainted else (party.status or None),
                party.item or None,
                tuple(sorted((k, v) for k, v in party.boosts.items() if v)) if not party.fainted else (),
            )
    out["terrain"] = (pos.field.terrain or None,)
    return out


def play(oracle: Oracle, case: Case) -> tuple[Position, Position, list[str]]:
    handle = oracle.create(MD, case.mine, case.theirs, policy=RandomnessPolicy())
    handle.step([f"team {''.join(str(i + 1) for i in range(len(case.mine)))}",
                 f"team {''.join(str(i + 1) for i in range(len(case.theirs)))}"])
    for turn in case.setup:
        handle.step(turn)
        assert handle.choice_errors == [], handle.choice_errors
    before = Position.from_json(handle.position)
    handle.step(case.compared)
    assert handle.choice_errors == [], handle.choice_errors
    after = Position.from_json(handle.position)
    log = list(handle.log)
    handle.close()
    for fragment in case.fires:
        if fragment.startswith("!"):
            assert not any(fragment[1:] in line for line in log), (fragment, log)
        else:
            assert any(fragment in line for line in log), (fragment, log)
    return before, after, log


def resolve(reg, before: Position, choices: list[str]) -> Position:  # noqa: ANN001
    for side in before.sides:
        for party in side.pokemon:
            party.stats_override = None
    actions = []
    for side, choice in enumerate(choices):
        menu = {a.to_choice(): a for a in side_actions(reg, before, side)}
        assert choice in menu, (choice, sorted(menu))
        actions.append(menu[choice])
    node = engine_client.node_for(reg)
    assert node is not None
    there = node.resolve(before, actions, BUDGET)
    assert there is not None, "the port refused the turn"
    assert len(there.branches) == 1, there.branches
    picked = node.resolve(before, actions, BUDGET, select=0)
    assert picked is not None and picked.position is not None
    return picked.position


def check(reg, oracle: Oracle, case: Case) -> None:  # noqa: ANN001
    before, after, log = play(oracle, case)
    ours = resolve(reg, before, case.compared)
    assert state(ours) == state(after), f"\nshowdown {state(after)}\nrust     {state(ours)}\n{log}"


# -- teams ------------------------------------------------------------------

#: Bystanders: Protect first, then moves that change nothing a state compares but boosts.
ZAM = mon("Alakazam", "Inner Focus", ["protect", "psyshock", "shadowball", "calmmind"], 10)
MILO = mon("Milotic", "Marvel Scale", ["protect", "recover", "scald", "calmmind"], 5, hp=32)


def lax(
    item: str | None = None, ability: str = "Thick Fat", moves: list[str] | None = None, **sp: int
) -> TeamSet:
    return mon("Snorlax", ability, moves or ["heavyslam", "protect", "amnesia", "rest"], 0, item, hp=32, **sp)


CHOMP = ["dragonclaw", "protect", "swordsdance", "ironhead"]
KELDEO = ["vacuumwave", "protect", "seismictoss", "ironhead"]
KELDEO_SUB = ["closecombat", "protect", "seismictoss", "ironhead"]
TOXIC_LAX = mon("Snorlax", "Thick Fat", ["protect", "heavyslam", "amnesia"], 20, "Toxic Orb")
HERB = mon("Gholdengo", "Good as Gold", ["protect", "shadowball"], 10, "Mirror Herb")
TATSUGIRI = mon(
    "Tatsugiri", "Storm Drain", ["protect", "muddywater", "dracometeor", "icywind"], 20, "Tatsugirinite"
)

CASES: dict[str, Case] = {
    # -- Choice Band / Choice Specs ----------------------------------------------------
    "choice-band-physical": Case(
        [mon("Garchomp", "Rough Skin", CHOMP, 32, "Choice Band", atk=32), ZAM], [lax(), MILO],
        [], ["move 1 1, move 1", "move 3, move 1"], ["|-damage|p2a: Snorlax|"],
    ),
    "choice-band-body-press": Case(
        [mon("Corviknight", "Pressure", ["bodypress", "protect"], 32, "Choice Band", **{"def": 32}), ZAM],
        [lax(), MILO], [], ["move 1 1, move 1", "move 3, move 1"], ["|Body Press|"],
    ),
    "choice-band-foul-play": Case(
        [mon("Kingambit", "Defiant", ["foulplay", "protect"], 32, "Choice Band"), ZAM],
        [lax(atk=32), MILO], [], ["move 1 1, move 1", "move 3, move 1"], ["|Foul Play|"],
    ),
    "choice-specs-special": Case(
        [mon("Alakazam", "Inner Focus", ["psyshock", "shadowball", "protect"], 32, "Choice Specs", spa=32),
         mon("Garchomp", "Rough Skin", CHOMP, 10)],
        [lax(), MILO], [], ["move 2 1, move 2", "move 3, move 1"], ["|Shadow Ball|"],
    ),
    "choice-specs-psyshock": Case(
        [mon("Alakazam", "Inner Focus", ["psyshock", "shadowball", "protect"], 32, "Choice Specs", spa=32),
         mon("Garchomp", "Rough Skin", CHOMP, 10)],
        [lax(), MILO], [], ["move 1 1, move 2", "move 3, move 1"], ["|Psyshock|"],
    ),
    # -- Assault Vest ------------------------------------------------------------------
    # Snorlax can only Heavy Slam; it slams the Protecting partner.
    "assault-vest-special": Case(
        [mon("Garchomp", "Rough Skin", CHOMP, 32), mon("Alakazam", "Inner Focus", ZAM.moves, 20, spa=32)],
        [lax("Assault Vest"), MILO], [], ["move 2, move 3 1", "move 1 1, move 1"], ["|Shadow Ball|"],
    ),
    "assault-vest-psyshock": Case(
        [mon("Garchomp", "Rough Skin", CHOMP, 32), mon("Alakazam", "Inner Focus", ZAM.moves, 20, spa=32)],
        [lax("Assault Vest"), MILO], [], ["move 2, move 2 1", "move 1 1, move 1"], ["|Psyshock|"],
    ),
    "assault-vest-physical": Case(
        [mon("Garchomp", "Rough Skin", CHOMP, 32, atk=32), ZAM],
        [lax("Assault Vest"), MILO], [], ["move 1 1, move 1", "move 1 2, move 1"], ["|Dragon Claw|"],
    ),
    # -- Weakness Policy -----------------------------------------------------------------
    "weakness-policy-super-effective": Case(
        [mon("Conkeldurr", "Guts", KELDEO, 20, atk=0), ZAM], [lax("Weakness Policy"), MILO],
        [], ["move 1 1, move 1", "move 3, move 1"], ["|-enditem|p2a: Snorlax|Weakness Policy"],
    ),
    "weakness-policy-neutral": Case(
        [mon("Conkeldurr", "Guts", KELDEO, 20, atk=0), ZAM], [lax("Weakness Policy"), MILO],
        [], ["move 4 1, move 1", "move 3, move 1"], ["!Weakness Policy"],
    ),
    "weakness-policy-fixed-damage": Case(
        [mon("Conkeldurr", "Guts", KELDEO, 20, atk=0), ZAM], [lax("Weakness Policy"), MILO],
        [], ["move 3 1, move 1", "move 3, move 1"], ["|Seismic Toss|", "!Weakness Policy"],
    ),
    "weakness-policy-sheer-force": Case(
        [mon("Conkeldurr", "Sheer Force", ["lowsweep", "protect"], 20), ZAM], [lax("Weakness Policy"), MILO],
        [], ["move 1 1, move 1", "move 3, move 1"], ["|-enditem|p2a: Snorlax|Weakness Policy"],
    ),
    "weakness-policy-multi-hit": Case(
        [mon("Dragonite", "Inner Focus", ["dualwingbeat", "protect"], 20), ZAM],
        [mon("Conkeldurr", "Guts", ["closecombat", "protect", "bulkup"], 0, "Weakness Policy", hp=32), MILO],
        [], ["move 1 1, move 1", "move 3, move 1"], ["|-enditem|p2a: Conkeldurr|Weakness Policy"],
    ),
    "weakness-policy-substitute": Case(
        [mon("Conkeldurr", "Guts", KELDEO_SUB, 20, atk=0), ZAM],
        [lax("Weakness Policy", moves=["substitute", "protect", "amnesia", "heavyslam"]), MILO],
        [["move 2, move 1", "move 1, move 1"]], ["move 1 1, move 4", "move 3, move 4"],
        ["|-end|p2a: Snorlax|Substitute", "!Weakness Policy"],
    ),
    # -- Flame Orb / Toxic Orb -----------------------------------------------------------
    "flame-orb": Case(
        [mon("Conkeldurr", "Guts", ["protect", "closecombat"], 20, "Flame Orb"), ZAM], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["|-status|p1a: Conkeldurr|brn|[from] item: Flame Orb"],
    ),
    "flame-orb-fire-type": Case(
        [mon("Arcanine", "Justified", ["protect", "flamethrower"], 20, "Flame Orb"), ZAM], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["!|-status|"],
    ),
    "flame-orb-water-veil": Case(
        [mon("Dondozo", "Water Veil", ["protect", "wavecrash"], 20, "Flame Orb"), ZAM], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["!|-status|"],
    ),
    # Immunity stops poison, not a burn: the port's `apply_status` blocks every status for it.
    "flame-orb-immunity-burns": Case(
        [mon("Snorlax", "Immunity", ["protect", "heavyslam"], 20, "Flame Orb"), ZAM], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["|-status|p1a: Snorlax|brn|[from] item: Flame Orb"],
    ),
    "flame-orb-misty-terrain": Case(
        [mon("Conkeldurr", "Guts", ["protect", "closecombat"], 20, "Flame Orb"),
         mon("Sylveon", "Pixilate", ["mistyterrain", "protect"], 10)], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["|-fieldstart|move: Misty Terrain", "!|-status|"],
    ),
    "toxic-orb": Case(
        [TOXIC_LAX, ZAM], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["|-status|p1a: Snorlax|tox|[from] item: Toxic Orb"],
    ),
    # The turn after: the first 1/16 of the badly-poisoned counter.
    "toxic-orb-next-turn": Case(
        [TOXIC_LAX, ZAM], [lax(), MILO],
        [["move 1, move 1", "move 2, move 1"]], ["move 3, move 4", "move 3, move 4"],
        ["|-damage|p1a: Snorlax|"],
    ),
    "toxic-orb-steel-type": Case(
        [mon("Corviknight", "Pressure", ["protect", "bravebird"], 20, "Toxic Orb"), ZAM], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["!|-status|"],
    ),
    "toxic-orb-immunity": Case(
        [mon("Snorlax", "Immunity", ["protect", "heavyslam"], 20, "Toxic Orb"), ZAM], [lax(), MILO],
        [], ["move 1, move 1", "move 2, move 1"], ["!|-status|"],
    ),
    # -- Adrenaline Orb ------------------------------------------------------------------
    "adrenaline-orb": Case(
        [ZAM, MILO, mon("Incineroar", "Intimidate", ["protect", "fakeout"], 10)],
        [mon("Garchomp", "Rough Skin", CHOMP, 20, "Adrenaline Orb"), lax()],
        [], ["switch 3, move 1", "move 2, move 2"], ["|-enditem|p2a: Garchomp|Adrenaline Orb"],
    ),
    "adrenaline-orb-clear-body": Case(
        [ZAM, MILO, mon("Incineroar", "Intimidate", ["protect", "fakeout"], 10)],
        [mon("Metagross", "Clear Body", ["protect", "ironhead"], 20, "Adrenaline Orb"), lax()],
        [], ["switch 3, move 1", "move 1, move 2"], ["|-enditem|p2a: Metagross|Adrenaline Orb"],
    ),
    "adrenaline-orb-substitute": Case(
        [ZAM, MILO, mon("Incineroar", "Intimidate", ["protect", "fakeout"], 10)],
        [mon("Garchomp", "Rough Skin", ["substitute", "protect", "dragonclaw"], 20, "Adrenaline Orb"), lax()],
        [["move 1, move 1", "move 1, move 2"]], ["switch 3, move 4", "move 2, move 3"], ["!Adrenaline Orb"],
    ),
    # -- Mirror Herb -----------------------------------------------------------------------
    "mirror-herb-dragon-dance": Case(
        [mon("Dragonite", "Inner Focus", ["dragondance", "protect"], 20), ZAM],
        [HERB, lax()],
        [], ["move 1, move 1", "move 1, move 2"], ["|-enditem|p2a: Gholdengo|Mirror Herb"],
    ),
    "mirror-herb-weakness-policy": Case(
        [lax("Weakness Policy"), ZAM],
        [mon("Conkeldurr", "Guts", KELDEO, 20, atk=0), HERB],
        [], ["move 3, move 1", "move 1 1, move 1"],
        ["|-enditem|p1a: Snorlax|Weakness Policy", "|-enditem|p2b: Gholdengo|Mirror Herb"],
    ),
    "mirror-herb-speed-boost": Case(
        [mon("Blaziken", "Speed Boost", ["protect", "flamethrower"], 20), ZAM],
        [HERB, lax()],
        [], ["move 1, move 1", "move 1, move 2"], ["|-enditem|p2a: Gholdengo|Mirror Herb"],
    ),
    "mirror-herb-special-order": Case(
        [TATSUGIRI, ZAM],
        [HERB, lax()],
        [], ["move 1 mega, move 1", "move 1, move 2"], ["|-enditem|p2a: Gholdengo|Mirror Herb"],
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(md, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001, F811
    check(md, oracle, CASES[name])


def test_assault_vest_refuses_status_moves(md, oracle: Oracle) -> None:  # noqa: ANN001, F811
    """`onDisableMove`: Showdown refuses an Assault Vest holder's Protect, and the menu
    (`actions._usable_move_slots`, which `legal.rs` is held to) never offers it."""
    case = CASES["assault-vest-physical"]
    handle = oracle.create(MD, case.mine, case.theirs, policy=RandomnessPolicy())
    handle.step(["team 12", "team 12"])
    pos = Position.from_json(handle.position)
    handle.step(["move 2, move 1", "move 2, move 1"])
    refused = list(handle.choice_errors)
    handle.close()
    assert refused, "Showdown took an Assault Vest holder's Protect"
    offered = {a.to_choice().split(",")[0] for a in side_actions(md, pos, 1)}
    assert offered and all(choice.startswith("move 1 ") for choice in offered), sorted(offered)
