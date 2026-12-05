"""Flash Fire's boost, Unaware and Special Order in the port, played against Showdown (Phase D2-a).

Showdown 7aa073fb2:

* Flash Fire, data/mods/champions/abilities.ts: the `flashfire` condition's
  `onModifyAtk` / `onModifySpA` (priority 5, inherited) chain 1.5x for a Fire move with no
  `attacker.hasAbility('flashfire')` check, and the ability's `onEnd` is gone -- so a
  Heatran that absorbed a Fire move keeps the boost as Heatran-Mega (Water Compaction).
* Unaware, data/abilities.ts: `onAnyModifyBoost`, `flags: {breakable: 1}`. `calculateStat`
  runs `ModifyBoost` with `statUser` the user for the attacking stat (Foul Play's borrowed
  Atk too) and the target for the defending one. A user with Unaware zeroes the target's
  def/spd/evasion; a target with Unaware zeroes the user's atk/def/spa/accuracy -- Body
  Press's Def included -- unless the user is a Mold Breaker.
* Special Order, data/abilities.ts: `onStart`, `this.boost({spa: 1}, pokemon)` -- at the mega
  and at a later switch-in of Mega Tatsugiri.

Each case is played by Showdown and the port resolves the compared turn from Showdown's
position (`test_regmd_items_oracle.check`). The positive controls are the exe before this
change: it refused Special Order, dropped Flash Fire's 1.5x and ignored Unaware.
"""

from __future__ import annotations

import pytest

from pokeuraou.oracle import Oracle, TeamSet

from .test_dragon_energy_oracle import bridged, md  # noqa: F401
from .test_regmd_items_oracle import TATSUGIRI, Case, check, mon

pytestmark = pytest.mark.oracle

ZAM = mon("Alakazam", "Inner Focus", ["protect", "psyshock", "shadowball", "calmmind"], 10)
MILO = mon("Milotic", "Marvel Scale", ["protect", "recover", "scald", "calmmind"], 5, hp=32)


def lax(ability: str = "Immunity", **sp: int) -> TeamSet:
    return mon("Snorlax", ability, ["heavyslam", "protect", "amnesia", "irondefense"], 0, hp=32, **sp)


def dozo(**sp: int) -> TeamSet:
    return mon("Dondozo", "Unaware", ["protect", "wavecrash", "irondefense", "swordsdance"], 0, hp=32, **sp)


HEATRAN = ["flamethrower", "protect", "flashcannon", "irondefense"]
#: Setup: Arcanine's Flamethrower into its partner Heatran, which Iron Defends; the foes Protect.
LIGHT = [["move 4, move 1 -1", "move 2, move 1"]]

CASES: dict[str, Case] = {
    # -- Flash Fire --------------------------------------------------------------------
    "flash-fire-boost": Case(
        [mon("Heatran", "Flash Fire", HEATRAN, 20, spa=32),
         mon("Arcanine", "Justified", ["flamethrower", "protect"], 10)],
        [lax(), MILO], LIGHT, ["move 1 1, move 2", "move 3, move 4"],
        ["|Flamethrower|p2a: Snorlax"],
    ),
    # The volatile outlives the ability: Heatran-Mega has Water Compaction.
    "flash-fire-boost-kept-by-mega": Case(
        [mon("Heatran", "Flash Fire", HEATRAN, 20, "Heatranite", spa=32),
         mon("Arcanine", "Justified", ["flamethrower", "protect"], 10)],
        [lax(), MILO], LIGHT, ["move 1 1 mega, move 2", "move 3, move 4"],
        ["|-mega|p1a: Heatran|", "|Flamethrower|p2a: Snorlax"],
    ),
    "flash-fire-control-unlit": Case(
        [mon("Heatran", "Flash Fire", HEATRAN, 20, spa=32),
         mon("Arcanine", "Justified", ["flamethrower", "protect"], 10)],
        [lax(), MILO], [["move 4, move 1 1", "move 2, move 1"]], ["move 1 1, move 2", "move 3, move 4"],
        ["|Flamethrower|p2a: Snorlax"],
    ),
    # -- Unaware -----------------------------------------------------------------------
    # The user's Unaware: Snorlax's +2 SpD (Amnesia) is ignored; Clefable's own +1 SpA is not.
    "unaware-user-ignores-the-targets-boosts": Case(
        [mon("Clefable", "Unaware", ["moonblast", "protect", "calmmind"], 20), ZAM],
        [lax(), MILO], [["move 3, move 1", "move 3, move 1"]], ["move 1 1, move 4", "move 4, move 4"],
        ["|Moonblast|p2a: Snorlax"],
    ),
    "unaware-control-magic-guard": Case(
        [mon("Clefable", "Magic Guard", ["moonblast", "protect", "calmmind"], 20), ZAM],
        [lax(), MILO], [["move 3, move 1", "move 3, move 1"]], ["move 1 1, move 4", "move 4, move 4"],
        ["|Moonblast|p2a: Snorlax"],
    ),
    # The target's Unaware: Garchomp's +2 Atk (Swords Dance) is ignored; Dondozo's own +1
    # Def (Iron Defense) is not.
    "unaware-target-ignores-the-users-boosts": Case(
        [mon("Garchomp", "Rough Skin", ["dragonclaw", "protect", "swordsdance"], 20), ZAM],
        [dozo(), MILO], [["move 3, move 1", "move 3, move 1"]], ["move 1 1, move 4", "move 3, move 4"],
        ["|Dragon Claw|p2a: Dondozo"],
    ),
    # Body Press reads the user's Def, and the target's Unaware zeroes it too.
    "unaware-target-ignores-body-press-def": Case(
        [mon("Corviknight", "Pressure", ["bodypress", "protect", "irondefense"], 20), ZAM],
        [dozo(), MILO], [["move 3, move 1", "move 1, move 1"]], ["move 1 1, move 4", "move 3, move 4"],
        ["|Body Press|p2a: Dondozo"],
    ),
    # Foul Play borrows the target's Atk, and the target's Unaware zeroes its own +2.
    "unaware-target-ignores-its-atk-under-foul-play": Case(
        [mon("Kingambit", "Defiant", ["foulplay", "protect"], 20), ZAM],
        [dozo(atk=32), MILO], [["move 2, move 1", "move 4, move 1"]], ["move 1 1, move 4", "move 3, move 4"],
        ["|Foul Play|p2a: Dondozo"],
    ),
    # Mold Breaker's damaging move passes the target's Unaware: the +2 counts.
    "unaware-broken-by-mold-breaker": Case(
        [mon("Excadrill", "Mold Breaker", ["ironhead", "protect", "swordsdance"], 20), ZAM],
        [dozo(), MILO], [["move 3, move 1", "move 1, move 1"]], ["move 1 1, move 4", "move 3, move 4"],
        ["|Iron Head|p2a: Dondozo"],
    ),
    # -- Special Order -----------------------------------------------------------------
    "special-order-at-the-mega": Case(
        [TATSUGIRI, ZAM],
        [lax(), MILO], [], ["move 1 mega, move 1", "move 2, move 1"],
        ["|-boost|p1a: Tatsugiri|spa|1"],
    ),
    "special-order-at-a-switch-in": Case(
        [TATSUGIRI,
         ZAM, mon("Garchomp", "Rough Skin", ["dragonclaw", "protect"], 30)],
        [lax(), MILO],
        [["move 1 mega, move 1", "move 2, move 1"], ["switch 3, move 4", "move 3, move 4"]],
        ["switch 3, move 2 1", "move 4, move 2"],
        ["|-boost|p1a: Tatsugiri|spa|1"],
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_port_matches_showdown(md, oracle: Oracle, bridged: None, name: str) -> None:  # noqa: ANN001, F811
    check(md, oracle, CASES[name])
