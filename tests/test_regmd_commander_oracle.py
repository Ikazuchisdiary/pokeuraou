"""Commander, Order Up, Battle Bond, Costar, Download, Analytic, Slow Start and Crush Grip in
the port, played against Showdown (Reg M-D, Phase D2-b).

Showdown 7aa073fb2:

* Commander, data/abilities.ts: `onUpdate` (run by `onStart`, `onAnySwitchIn` and every
  `eachEvent('Update')`) puts a Tatsugiri beside a Dondozo into it: `queue.cancelAction`,
  `commanding` on Tatsugiri, `commanded` (+2 Atk/Def/SpA/SpD/Spe) on Dondozo; Tatsugiri
  leaves once Dondozo has fainted. data/conditions.ts: both trap, both refuse `DragOut`, and
  `commanding.onInvulnerability` is false (Perish Song). The champions mod's `getTarget`,
  `getRandomTarget`, `getSmartTargets` and `getMoveTargets` leave a commanding Tatsugiri out:
  a move aimed at it goes to Dondozo and a spread move hits Dondozo alone, unreduced.
  `selfSwitch` is refused to a commanded Dondozo (sim/battle-actions.ts) and Eject Button
  to either (the champions mod's).
* Order Up, data/mods/champions/moves.ts: `onAfterMoveSecondarySelf`, +1 Atk / Def / Spe by
  the commanding Tatsugiri's forme, and nothing once that Tatsugiri is gone.
* Battle Bond, data/abilities.ts: `onSourceAfterFaint`, once a battle (`bondTriggered`),
  only as `greninjabond`.
* Costar, Download (`getStat(stat, false, true)`, a tie raises SpA), Analytic
  (`queue.willMove` of every other active Pokemon), Slow Start (`abilityState.counter`,
  `activeTurns`) and Crush Grip's `basePowerCallback`.

Each case is played by Showdown and the port resolves the compared turn from Showdown's
position; the two states are held equal -- HP, status, item and boosts as in
`test_regmd_items_oracle`, and here also the Commander and Perish Song volatiles, Slow
Start's counter, `bondTriggered` and the species. A choice may aim at a commanding
Tatsugiri, which the menus leave out (its slot only repeats Dondozo's), so the compared
actions are built from the choice when the menu does not list it. The positive control is
the exe before this change, which refused every position holding one of these abilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from pokeuraou import engine_client
from pokeuraou.actions import MoveAction, SideAction, side_actions
from pokeuraou.oracle import Oracle, RandomnessPolicy, TeamSet
from pokeuraou.position import Position

from .test_dragon_energy_oracle import BUDGET, MD, bridged, md  # noqa: F401
from .test_regmd_items_oracle import mon

pytestmark = pytest.mark.oracle

#: The volatiles a state compares, beside the boosts.
VOLATILES = ("commanding", "commanded", "perishsong", "focusenergy", "dragoncheer")


@dataclass(frozen=True)
class Case:
    mine: list[TeamSet]
    theirs: list[TeamSet]
    #: Each turn's two choices; None for a side with nothing to choose (a replacement).
    setup: list[list[str | None]]
    compared: list[str]
    #: A protocol fragment the compared turn's log holds in Showdown ("!" for must not).
    fires: list[str] = field(default_factory=list)


def state(pos: Position) -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    for index, side in enumerate(pos.sides):
        for party in side.pokemon:
            alive = not party.fainted
            out[f"p{index + 1}.{party.base_species}"] = (
                party.species,
                party.hp,
                party.fainted,
                (party.status or None) if alive else None,
                party.item or None,
                tuple(sorted((k, v) for k, v in party.boosts.items() if v)) if alive else (),
                tuple(v for v in VOLATILES if party.has_volatile(v)) if alive else (),
                party.ability_state.get("counter") if party.ability == "slowstart" else None,
                party.bond_triggered,
            )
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


def action_for(reg, pos: Position, side: int, choice: str) -> SideAction:  # noqa: ANN001
    """The menu's action for `choice`, or -- for a move aimed at a commanding Tatsugiri, which
    the menu leaves out -- the same move with that target."""
    menu = list(side_actions(reg, pos, side))
    for action in menu:
        if action.to_choice() == choice:
            return action
    slots = []
    for k, part in enumerate(choice.split(", ")):
        listed = next((a.slots[k] for a in menu if a.slots[k].to_choice() == part), None)
        if listed is not None:
            slots.append(listed)
            continue
        words = part.split()
        assert words[0] == "move" and len(words) == 3, (choice, sorted(a.to_choice() for a in menu))
        named = next(
            a.slots[k] for a in menu
            if isinstance(a.slots[k], MoveAction) and a.slots[k].move_index == int(words[1])
        )
        slots.append(
            MoveAction(slot=k, move_index=named.move_index, move_id=named.move_id, target=int(words[2]))
        )
    return SideAction(tuple(slots))


def resolve(reg, before: Position, choices: list[str]) -> Position:  # noqa: ANN001
    for side in before.sides:
        for party in side.pokemon:
            party.stats_override = None
    actions = [action_for(reg, before, side, choice) for side, choice in enumerate(choices)]
    node = engine_client.node_for(reg)
    assert node is not None
    there = node.resolve(before, actions, BUDGET)
    assert there is not None, f"the port refused the turn: {getattr(node, 'refusal', None)}"
    assert len(there.branches) == 1, there.branches
    picked = node.resolve(before, actions, BUDGET, select=0)
    assert picked is not None and picked.position is not None
    return picked.position


def check(reg, oracle: Oracle, case: Case) -> None:  # noqa: ANN001
    before, after, log = play(oracle, case)
    ours = resolve(reg, before, case.compared)
    assert state(ours) == state(after), f"\nshowdown {state(after)}\nrust     {state(ours)}\n{log}"


# -- teams ------------------------------------------------------------------

TATSU_MOVES = ["muddywater", "dracometeor", "protect", "icywind"]
TATSU = mon("Tatsugiri", "Commander", TATSU_MOVES, 20)
DROOPY = mon("Tatsugiri-Droopy", "Commander", TATSU_MOVES, 20)
STRETCHY = mon("Tatsugiri-Stretchy", "Commander", TATSU_MOVES, 20)
DOZO_MOVES = ["orderup", "wavecrash", "protect", "earthquake"]


def dozo(moves: list[str] | None = None, item: str | None = None) -> TeamSet:
    return mon("Dondozo", "Oblivious", moves or DOZO_MOVES, 0, item, hp=32)


CHOMP = mon("Garchomp", "Rough Skin", ["dragonclaw", "protect", "rockslide", "earthquake"], 30)
LAX = mon("Snorlax", "Thick Fat", ["heavyslam", "protect", "amnesia", "rest"], 0, hp=32)
MILO = mon("Milotic", "Marvel Scale", ["protect", "recover", "scald", "calmmind"], 5, hp=32)
#: A foe's attacks: Rock Slide (`allAdjacentFoes`), Dragon Claw, Earthquake (`allAdjacent`).
FOE_CHOMP = mon("Garchomp", "Rough Skin", ["rockslide", "dragonclaw", "earthquake", "protect"], 30)

#: Both faster than any Porygon-Z here (160 and 131).
ANALYTIC_FOES = [
    mon("Gengar", "Cursed Body", ["protect", "shadowball", "nastyplot"], 30),
    mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 30, hp=32),
]

#: Tatsugiri and Dondozo lead: Commander is up from the battle's start.
PAIR = [TATSU, dozo(), CHOMP]

CASES: dict[str, Case] = {
    # -- Commander: activation ----------------------------------------------------------
    # Dondozo switches in beside Tatsugiri, whose Draco Meteor is cancelled.
    "commander-at-a-switch-in": Case(
        [TATSU, CHOMP, dozo()], [LAX, MILO], [],
        ["move 2 1, switch 3", "move 3, move 4"],
        ["|-activate|p1a: Tatsugiri|ability: Commander", "!|move|p1a: Tatsugiri|Draco Meteor"],
    ),
    # Tatsugiri switches in beside Dondozo.
    "commander-tatsugiri-switches-in": Case(
        [CHOMP, dozo(), TATSU], [LAX, MILO], [],
        ["switch 3, move 3", "move 3, move 4"],
        ["|-activate|p1a: Tatsugiri|ability: Commander"],
    ),
    "commander-at-the-start": Case(
        PAIR, [LAX, MILO], [],
        ["pass, move 3", "move 3, move 4"],
    ),
    # -- Commander: targets -------------------------------------------------------------
    # Rock Slide hits Dondozo alone, and at full strength (no 0.75).
    "commander-spread-hits-dondozo-alone": Case(
        PAIR, [FOE_CHOMP, MILO], [],
        ["pass, move 3", "move 1, move 4"],
        ["|Rock Slide|p1b: Dondozo"],
    ),
    # Dragon Claw aimed at Tatsugiri goes to Dondozo.
    "commander-single-target-goes-to-dondozo": Case(
        PAIR, [FOE_CHOMP, MILO], [],
        ["pass, move 3", "move 2 1, move 4"],
        ["|Dragon Claw|p1b: Dondozo"],
    ),
    # A foe's Earthquake hits its own partner and Dondozo: two targets, so spread.
    "commander-foe-earthquake": Case(
        PAIR, [FOE_CHOMP, MILO], [],
        ["pass, move 3", "move 3, move 4"],
        ["|Earthquake|"],
    ),
    # With its partner gone (Explosion into two Protects), a foe's Earthquake meets Dondozo
    # alone, and Dondozo's meets that foe alone: one target each, so no spread reduction
    # (`targets.length > 1`).
    "commander-lone-earthquakes": Case(
        PAIR, [FOE_CHOMP, mon("Gengar", "Cursed Body", ["protect", "explosion"], 30)],
        [["pass, move 3", "move 4, move 2"]],
        ["pass, move 4", "move 3, pass"],
        ["|move|p2a: Garchomp|Earthquake|p1b: Dondozo", "|move|p1b: Dondozo|Earthquake|p2a: Garchomp",
         "![spread]"],
    ),
    # Dondozo's Earthquake passes its Tatsugiri by.
    "commander-dondozo-earthquake": Case(
        PAIR, [LAX, MILO], [],
        ["pass, move 4", "move 3, move 4"],
        ["|move|p1b: Dondozo|Earthquake|p2a: Snorlax|[spread] p2a,p2b"],
    ),
    # Dragon Darts at Dondozo: Tatsugiri is no second target, so both darts hit Dondozo.
    "commander-dragon-darts": Case(
        PAIR, [mon("Dragapult", "Clear Body", ["dragondarts", "protect"], 30), MILO], [],
        ["pass, move 3", "move 1 2, move 4"],
        ["|Dragon Darts|p1b: Dondozo"],
    ),
    # Perish Song misses Tatsugiri (`onInvulnerability`).
    "commander-perish-song": Case(
        PAIR, [mon("Gengar", "Cursed Body", ["perishsong", "protect"], 30), MILO], [],
        ["pass, move 3", "move 1, move 4"],
        ["|Perish Song|"],
    ),
    # Dragon Tail damages Dondozo and drags nothing.
    "commander-dragon-tail-drags-nothing": Case(
        PAIR, [mon("Garchomp", "Rough Skin", ["dragontail", "protect"], 30), MILO], [],
        ["pass, move 3", "move 1 2, move 4"],
        ["|Dragon Tail|p1b: Dondozo", "!|drag|"],
    ),
    # Intimidate reaches the commanding Tatsugiri too (`adjacentFoes` keeps it).
    "commander-intimidate-reaches-both": Case(
        PAIR, [LAX, MILO, mon("Incineroar", "Intimidate", ["fakeout", "protect"], 10)], [],
        ["pass, move 3", "switch 3, move 4"],
        ["|-unboost|p1a: Tatsugiri|atk|1"],
    ),
    # Haze clears Dondozo's +2s.
    "commander-haze": Case(
        PAIR, [mon("Skarmory", "Sturdy", ["haze", "protect"], 30), MILO], [],
        ["pass, move 3", "move 1, move 4"],
        ["|Haze|"],
    ),
    # Dondozo's U-turn hits and stays (`selfSwitch` refused to a commanded Pokemon).
    "commander-dondozo-u-turn-stays": Case(
        [TATSU, dozo(["uturn", "protect", "orderup", "wavecrash"]), CHOMP], [LAX, MILO], [],
        ["pass, move 1 1", "move 3, move 4"],
        ["|move|p1b: Dondozo|U-turn|p2a: Snorlax", "!|switch|p1b"],
    ),
    # Dondozo's Eject Button stays in its bag.
    "commander-eject-button-unused": Case(
        [TATSU, dozo(item="Eject Button"), CHOMP], [FOE_CHOMP, MILO], [],
        ["pass, move 3", "move 2 2, move 4"],
        ["|Dragon Claw|p1b: Dondozo", "!|-enditem|p1b: Dondozo|Eject Button"],
    ),
    # Dondozo explodes (Ghost foes take nothing), Tatsugiri is out of it at the next Update,
    # and the Dragon Tail aimed at its slot then hits it.
    "commander-ends-when-dondozo-faints": Case(
        [TATSU, dozo(["explosion", "protect", "orderup", "wavecrash"]), CHOMP],
        [mon("Gengar", "Cursed Body", ["protect", "shadowball"], 30),
         mon("Banette", "Insomnia", ["dragontail", "protect"], 0)],
        [],
        ["pass, move 1", "move 1, move 1 1"],
        ["|Explosion|", "|Dragon Tail|p1a: Tatsugiri"],
    ),
    # -- Order Up -----------------------------------------------------------------------
    "order-up-curly-raises-atk": Case(
        PAIR, [LAX, MILO], [], ["pass, move 1 1", "move 3, move 4"], ["|Order Up|p2a: Snorlax"],
    ),
    "order-up-droopy-raises-def": Case(
        [DROOPY, dozo(), CHOMP], [LAX, MILO], [], ["pass, move 1 1", "move 3, move 4"],
        ["|-boost|p1b: Dondozo|def|1"],
    ),
    "order-up-stretchy-raises-spe": Case(
        [STRETCHY, dozo(), CHOMP], [LAX, MILO], [], ["pass, move 1 1", "move 3, move 4"],
        ["|-boost|p1b: Dondozo|spe|1"],
    ),
    "order-up-into-protect-raises-nothing": Case(
        PAIR, [LAX, MILO], [], ["pass, move 1 1", "move 2, move 4"],
        ["!|-boost|p1b: Dondozo|atk|1"],
    ),
    # Tatsugiri took Perish Song before Dondozo came; it faints inside Dondozo, which stays
    # commanded (and trapped), and its Order Up raises nothing (the champions mod).
    "order-up-after-tatsugiri-fainted": Case(
        [TATSU, CHOMP, dozo(), mon("Corviknight", "Pressure", ["protect", "bodypress"], 10)],
        [mon("Gengar", "Cursed Body", ["perishsong", "protect", "shadowball"], 30),
         mon("Milotic", "Soundproof", ["protect", "recover", "scald", "calmmind"], 5, hp=32),
         mon("Snorlax", "Thick Fat", ["heavyslam", "protect", "amnesia", "rest"], 0, hp=32)],
        [["move 3, move 2", "move 1, move 4"],
         ["move 4, switch 3", "switch 3, move 4"],
         ["pass, move 3", "move 3, move 1"],
         ["pass, move 4", "move 4, move 4"],
         ["switch 4", None]],
        ["move 1, move 1 1", "move 3, move 4"],
        ["|Order Up|", "!|-boost|p1b: Dondozo|atk|1"],
    ),
    # -- Battle Bond --------------------------------------------------------------------
    "battle-bond-on-a-knockout": Case(
        [mon("Greninja-Bond", "Battle Bond", ["darkpulse", "protect", "surf"], 30, spa=32), MILO],
        [mon("Gengar", "Cursed Body", ["protect", "shadowball"], 0, hp=0, spd=0), LAX,
         mon("Banette", "Insomnia", ["protect", "shadowball"], 0, hp=0, spd=0)],
        [], ["move 1 1, move 1", "move 2 1, move 3"],
        ["|-activate|p1a: Greninja|ability: Battle Bond"],
    ),
    "battle-bond-only-once": Case(
        [mon("Greninja-Bond", "Battle Bond", ["darkpulse", "protect", "surf"], 30, spa=32), MILO],
        [mon("Gengar", "Cursed Body", ["protect", "shadowball"], 0, hp=0, spd=0), LAX,
         mon("Banette", "Insomnia", ["protect", "shadowball"], 0, hp=0, spd=0)],
        [["move 1 1, move 1", "move 2 1, move 3"], [None, "switch 3"]],
        ["move 1 1, move 4", "move 2 1, move 3"],
        ["|Dark Pulse|p2a: Banette", "!ability: Battle Bond"],
    ),
    # Battle Bond is `greninjabond`'s alone.
    "battle-bond-needs-the-bond-forme": Case(
        [mon("Greninja", "Battle Bond", ["darkpulse", "protect", "surf"], 30, spa=32), MILO],
        [mon("Gengar", "Cursed Body", ["protect", "shadowball"], 0, hp=0, spd=0), LAX,
         mon("Banette", "Insomnia", ["protect", "shadowball"], 0, hp=0, spd=0)],
        [], ["move 1 1, move 1", "move 2 1, move 3"],
        ["|faint|p2a: Gengar", "!ability: Battle Bond"],
    ),
    "greninja-bond-mega-evolves": Case(
        [mon("Greninja-Bond", "Battle Bond", ["darkpulse", "protect", "surf"], 30, "Greninjite"), MILO],
        [LAX, mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 5, hp=32)],
        [], ["move 1 1 mega, move 1", "move 3, move 4"],
        ["|-mega|p1a: Greninja|"],
    ),
    # -- Costar -------------------------------------------------------------------------
    "costar-copies-stages-and-crit-volatiles": Case(
        [mon("Garchomp", "Rough Skin", ["swordsdance", "focusenergy", "protect", "dragonclaw"], 30),
         MILO, mon("Flamigo", "Costar", ["bravebird", "protect"], 20)],
        [LAX, mon("Milotic", "Marvel Scale", ["calmmind", "protect", "scald", "recover"], 5, hp=32)],
        [["move 1, move 4", "move 3, move 1"], ["move 2, move 4", "move 3, move 1"]],
        ["move 3, switch 3", "move 3, move 1"],
        ["|-copyboost|p1b: Flamigo|p1a: Garchomp|[from] ability: Costar"],
    ),
    # -- Download -----------------------------------------------------------------------
    # Snorlax and Milotic: SpD above Def, so Atk.
    "download-raises-atk": Case(
        [CHOMP, MILO, mon("Porygon-Z", "Download", ["triattack", "protect"], 20)],
        [LAX, MILO], [], ["move 2, switch 3", "move 3, move 4"],
        ["|-boost|p1b: Porygon-Z|atk|1"],
    ),
    # Skarmory and Corviknight: Def above SpD, so SpA.
    "download-raises-spa": Case(
        [CHOMP, MILO, mon("Porygon-Z", "Download", ["triattack", "protect"], 20)],
        [mon("Skarmory", "Sturdy", ["protect", "roost"], 10),
         mon("Corviknight", "Pressure", ["protect", "roost"], 10)],
        [], ["move 2, switch 3", "move 2, move 2"],
        ["|-boost|p1b: Porygon-Z|spa|1"],
    ),
    # Stages count: Snorlax's +2 Def... from Iron Defense turns Atk into SpA.
    "download-reads-the-stages": Case(
        [CHOMP, MILO, mon("Porygon-Z", "Download", ["triattack", "protect"], 20)],
        [mon("Snorlax", "Thick Fat", ["irondefense", "protect"], 0, hp=32), MILO],
        [["move 1 1, move 4", "move 1, move 2"]],
        ["move 2, switch 3", "move 2, move 4"],
        ["|-boost|p1b: Porygon-Z|spa|1"],
    ),
    # -- Analytic -----------------------------------------------------------------------
    # Porygon-Z (110) is the slowest on the field: boosted.
    "analytic-moving-last": Case(
        [mon("Porygon-Z", "Analytic", ["triattack", "protect"], 0),
         mon("Dragapult", "Clear Body", ["protect", "dragondarts"], 20)],
        ANALYTIC_FOES, [], ["move 1 2, move 1", "move 3, move 4"],
        ["|move|p1a: Porygon-Z|Tri Attack|p2b: Milotic"],
    ),
    # Its slower partner moves after it: not boosted.
    "analytic-partner-still-to-move": Case(
        [mon("Porygon-Z", "Analytic", ["triattack", "protect"], 10),
         mon("Snorlax", "Thick Fat", ["amnesia", "protect"], 0, hp=32)],
        ANALYTIC_FOES, [], ["move 1 2, move 1", "move 3, move 4"],
        ["|move|p1a: Porygon-Z|Tri Attack|p2b: Milotic"],
    ),
    # A partner that switches has no move to make: boosted.
    "analytic-partner-switching": Case(
        [mon("Porygon-Z", "Analytic", ["triattack", "protect"], 10),
         mon("Snorlax", "Thick Fat", ["amnesia", "protect"], 0, hp=32), MILO],
        ANALYTIC_FOES, [], ["move 1 2, switch 3", "move 3, move 4"],
        ["|move|p1a: Porygon-Z|Tri Attack|p2b: Milotic"],
    ),
    # -- Slow Start ---------------------------------------------------------------------
    # The counter runs from the start and the Atk is halved.
    "slow-start-halves-atk": Case(
        [mon("Regigigas", "Slow Start", ["bodyslam", "protect", "crushgrip"], 20), MILO],
        [LAX, mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 5, hp=32)],
        [], ["move 1 1, move 4", "move 3, move 4"],
        ["|Body Slam|p2a: Snorlax"],
    ),
    # Halved Speed: Regigigas (152 -> 76) is passed by an 82-Speed Snorlax, whose Rest then
    # fails at full HP instead of healing the Body Slam.
    "slow-start-halves-speed": Case(
        [mon("Regigigas", "Slow Start", ["bodyslam", "protect"], 32), MILO],
        [mon("Snorlax", "Thick Fat", ["rest", "protect"], 32, hp=32),
         mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 5, hp=32)],
        [], ["move 1 1, move 4", "move 1, move 4"],
        ["|Body Slam|p2a: Snorlax", "!|-status|p2a: Snorlax|slp"],
    ),
    # A Regigigas that came in this turn keeps its 5 (`activeTurns` is 0).
    "slow-start-switch-in-keeps-five": Case(
        [CHOMP, MILO, mon("Regigigas", "Slow Start", ["bodyslam", "protect"], 20)],
        [LAX, mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 5, hp=32)],
        [], ["move 2, switch 3", "move 3, move 4"],
        ["|-start|p1b: Regigigas|ability: Slow Start"],
    ),
    # Turn five ends it.
    "slow-start-ends": Case(
        [mon("Regigigas", "Slow Start", ["bodyslam", "protect", "bulkup"], 20), MILO],
        [mon("Snorlax", "Thick Fat", ["amnesia", "protect", "rest"], 0, hp=32),
         mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 5, hp=32)],
        [["move 2, move 2", "move 2, move 2"],
         ["move 3, move 4", "move 1, move 4"],
         ["move 2, move 2", "move 2, move 2"],
         ["move 3, move 4", "move 1, move 4"]],
        ["move 1 1, move 4", "move 2, move 4"],
        ["|-end|p1a: Regigigas|Slow Start"],
    ),
    # -- Crush Grip ---------------------------------------------------------------------
    "crush-grip-full-hp": Case(
        [mon("Regigigas", "Slow Start", ["crushgrip", "protect"], 20), MILO],
        [LAX, mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 5, hp=32)],
        [], ["move 1 1, move 4", "move 3, move 4"],
        ["|Crush Grip|p2a: Snorlax"],
    ),
    # A wounded target: Garchomp's Earthquake first, then the grip.
    "crush-grip-wounded": Case(
        [mon("Regigigas", "Slow Start", ["crushgrip", "protect"], 20),
         mon("Garchomp", "Rough Skin", ["dragonclaw", "protect"], 30, atk=32)],
        [LAX, mon("Milotic", "Marvel Scale", ["recover", "protect", "scald", "calmmind"], 5, hp=32)],
        [["move 2, move 1 1", "move 3, move 1"]],
        ["move 1 1, move 2", "move 3, move 2"],
        ["|Crush Grip|p2a: Snorlax"],
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(md, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001, F811
    check(md, oracle, CASES[name])


def test_a_commanding_tatsugiri_only_passes_and_both_are_trapped(md, oracle: Oracle, bridged: None) -> None:  # noqa: ANN001, F811
    """The menus: Showdown auto-passes a commanding Tatsugiri and traps the pair; a foe's
    single-target move lists Dondozo's slot only (Tatsugiri's would repeat it)."""
    handle = oracle.create(MD, PAIR, [FOE_CHOMP, MILO], policy=RandomnessPolicy())
    handle.step(["team 123", "team 12"])
    pos = Position.from_json(handle.position)
    request = handle.requests[0]
    handle.close()
    assert request["side"]["pokemon"][0]["commanding"] is True
    ours = side_actions(md, pos, 0)
    assert {a.slots[0].to_choice() for a in ours} == {"pass"}
    assert not any(a.slots[1].to_choice().startswith("switch") for a in ours)
    theirs = {a.slots[0].to_choice() for a in side_actions(md, pos, 1)}
    assert "move 2 2" in theirs and "move 2 1" not in theirs
