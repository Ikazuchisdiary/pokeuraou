"""Three rules the Phase D3-1 stress test caught on real Reg M-D teams, played against Showdown.

Showdown 7aa073fb2, data/abilities.ts (the champions mod overrides none of them):

* Water Compaction (and Justified, Rattled, Steam Engine): `onDamagingHit`,
  `if (move.type === 'Water') this.boost({def: 2})`. `move.type` is the active move's, after
  `ModifyType`: Liquid Voice's Hyper Voice and Weather Ball in the rain are Water. The port
  read the move's declared type, so Mega Heatran took neither +2.
* Weak Armor: `onDamagingHit`, `if (move.category === 'Physical') this.boost({def: -1,
  spe: 2}, target, target)`. The port fired it on any damaging hit, Psyshock (Special,
  against Def) included.
* Oblivious: `onTryHit`, `if (move.id === 'attract' || move.id === 'captivate' ||
  move.id === 'taunt') { this.add('-immune', ...); return null; }`, `flags: {breakable: 1}`.
  A Mold Breaker's Taunt passes the `TryHit` and lands, and the ability's `onUpdate` then
  removes it at the `eachEvent('Update')` that ends the action (`clearActiveMove` runs
  first, so the suppression is gone). An Ability Shield keeps the `TryHit`. The port let
  every Taunt land and stay.

Each case is played by Showdown and the port resolves the compared turn from Showdown's
position (`test_regmd_items_oracle.check`, plus the Taunt volatile here). The positive
control is the exe before this change (`POKEURAOU_RUST_NODE_BIN=<old exe>`); the controls
are a hit whose declared type or category already decided the ability.
"""

from __future__ import annotations

import pytest

from pokeuraou.oracle import Oracle, TeamSet
from pokeuraou.position import Position

from .test_dragon_energy_oracle import bridged, md  # noqa: F401
from .test_regmd_items_oracle import Case, mon, play, resolve, state

pytestmark = pytest.mark.oracle

ZAM = mon("Alakazam", "Inner Focus", ["protect", "psyshock", "shadowball", "calmmind"], 10)
MILO = mon("Milotic", "Marvel Scale", ["protect", "recover", "scald", "calmmind"], 5, hp=32)


def heatran() -> TeamSet:
    return mon("Heatran", "Flash Fire", ["flashcannon", "protect", "irondefense"], 0, "Heatranite", hp=32)


def lax(ability: str) -> TeamSet:
    return mon("Snorlax", ability, ["heavyslam", "protect", "amnesia", "rest"], 0, hp=32)


def dozo(item: str | None = None) -> TeamSet:
    return mon("Dondozo", "Oblivious", ["wavecrash", "protect", "irondefense"], 0, item, hp=32)


#: Setup: Heatran megas behind Protect while everything else Protects or sets up.
MEGA = [["move 2, move 4", "move 2 mega, move 1"]]
#: The compared turn on Heatran-Mega: it Flash Cannons the user, Milotic Calm Minds.
ON_HEATRAN = "move 1 1, move 4"
#: The compared turn under Taunt: Dondozo Iron Defends after the Taunt, Milotic Calm Minds.
UNDER_TAUNT = "move 3, move 4"


def taunter(ability: str) -> TeamSet:
    return mon("Excadrill", ability, ["taunt", "protect", "ironhead"], 20)


CASES: dict[str, Case] = {
    # -- Water Compaction reads the hit's type -----------------------------------------
    "water-compaction-liquid-voice": Case(
        [mon("Primarina", "Liquid Voice", ["hypervoice", "protect"], 20, spa=32), ZAM],
        [heatran(), MILO],
        MEGA,
        ["move 1, move 4", ON_HEATRAN],
        ["|-boost|p2a: Heatran|def|2"],
    ),
    "water-compaction-rain-weather-ball": Case(
        [mon("Pelipper", "Drizzle", ["weatherball", "protect"], 20, spa=32), ZAM],
        [heatran(), MILO],
        MEGA,
        ["move 1 1, move 4", ON_HEATRAN],
        ["|-boost|p2a: Heatran|def|2"],
    ),
    # Control: a Normal Hyper Voice leaves Def alone in both.
    "water-compaction-control-normal-hyper-voice": Case(
        [mon("Primarina", "Torrent", ["hypervoice", "protect"], 20, spa=32), ZAM],
        [heatran(), MILO],
        MEGA,
        ["move 1, move 4", ON_HEATRAN],
        ["|Hyper Voice|", "!|-boost|p2a: Heatran|def"],
    ),
    # -- Weak Armor is physical only ---------------------------------------------------
    # Psyshock is Special though it hits Def: no boost.
    "weak-armor-special-psyshock": Case(
        [ZAM, mon("Garchomp", "Rough Skin", ["dragonclaw", "protect"], 20)],
        [lax("Weak Armor"), MILO],
        [],
        ["move 2 1, move 2", "move 3, move 4"],
        ["|Psyshock|p2a: Snorlax", "!|-unboost|p2a: Snorlax|def"],
    ),
    # Control: a physical hit drops Def and raises Speed in both.
    "weak-armor-control-physical": Case(
        [mon("Garchomp", "Rough Skin", ["dragonclaw", "protect"], 20), ZAM],
        [lax("Weak Armor"), MILO],
        [],
        ["move 1 1, move 4", "move 3, move 4"],
        ["|-unboost|p2a: Snorlax|def|1", "|-boost|p2a: Snorlax|spe|2"],
    ),
    # -- Oblivious and Taunt -----------------------------------------------------------
    "oblivious-blocks-taunt": Case(
        [taunter("Sand Rush"), ZAM],
        [dozo(), MILO],
        [],
        ["move 1 1, move 4", UNDER_TAUNT],
        ["|-immune|p2a: Dondozo|[from] ability: Oblivious", "|-boost|p2a: Dondozo|def|2"],
    ),
    # Mold Breaker's Taunt lands; Oblivious takes it off as the action ends, and the
    # Iron Defense after it goes through.
    "oblivious-mold-breaker-taunt-lands-then-cured": Case(
        [taunter("Mold Breaker"), ZAM],
        [dozo(), MILO],
        [],
        ["move 1 1, move 4", UNDER_TAUNT],
        [
            "|-start|p2a: Dondozo|move: Taunt",
            "|-activate|p2a: Dondozo|ability: Oblivious",
            "|-boost|p2a: Dondozo|def|2",
        ],
    ),
    "oblivious-mold-breaker-ability-shield": Case(
        [taunter("Mold Breaker"), ZAM],
        [dozo("Ability Shield"), MILO],
        [],
        ["move 1 1, move 4", UNDER_TAUNT],
        ["|-immune|p2a: Dondozo|[from] ability: Oblivious", "!|-start|p2a: Dondozo|move: Taunt"],
    ),
}


def taunted(pos: Position) -> dict[str, bool]:
    return {
        f"p{index + 1}.{party.species}": any(v.id == "taunt" for v in party.volatiles)
        for index, side in enumerate(pos.sides)
        for party in side.pokemon
    }


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(md, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001, F811
    case = CASES[name]
    before, after, log = play(oracle, case)
    ours = resolve(md, before, case.compared)
    assert state(ours) == state(after), f"\nshowdown {state(after)}\nrust     {state(ours)}\n{log}"
    assert taunted(ours) == taunted(after), f"\nshowdown {taunted(after)}\nrust     {taunted(ours)}\n{log}"
