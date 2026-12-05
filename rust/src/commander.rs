//! Reg M-D's last ability gimmicks (Phase D2-b), each a function its call sites ask, kept
//! out of moves.rs and resolve.rs so parallel work there merges.
//!
//! * Commander (data/abilities.ts `commander`, data/conditions.ts `commanding` /
//!   `commanded`, the champions mod's `getTarget` / `getMoveTargets` and
//!   `hitStepInvulnerabilityEvent`): `update` is the ability's `onUpdate`, which
//!   `onStart` and `onAnySwitchIn` call too; the rest of the port asks `is_commanding` /
//!   `is_commanded` where Showdown reads the volatiles (targets, the Invulnerability step,
//!   `DragOut`, `selfSwitch`, Eject Button, the request).
//! * Order Up's `onAfterMoveSecondarySelf` (the champions mod's: no boost once Tatsugiri
//!   has left the field), `order_up`.
//! * Battle Bond's `onSourceAfterFaint`, `battle_bond`.
//! * Costar's and Download's `onStart`, `costar` and `download`.
//! * Slow Start's `onStart` / `onResidual` (`abilityState.counter`), `slow_start_start` and
//!   `slow_start_residual`; its halved Atk and Speed are `effects` / `speed` reading
//!   `battler::V_SLOW_START`.

use crate::events::Name;
use crate::position::{Effect, Pokemon};
use crate::resolve::Turn;
use serde_json::Value;
use std::rc::Rc;

/// The crit volatiles Costar copies (and Psych Up, `moves::psych_up`).
const CRIT_VOLATILES: [&str; 4] = ["dragoncheer", "focusenergy", "gmaxchistrike", "laserfocus"];

/// Tatsugiri inside Dondozo (`commanding`): out of every move's reach, no choice of its own.
#[inline]
pub(crate) fn is_commanding(mon: &Pokemon) -> bool {
    !mon.volatiles.is_empty() && mon.has_volatile("commanding")
}

/// The Dondozo Tatsugiri commands (`commanded`): trapped, never dragged out, no self-switch.
#[inline]
pub(crate) fn is_commanded(mon: &Pokemon) -> bool {
    !mon.volatiles.is_empty() && mon.has_volatile("commanded")
}

/// `commanding.onDragOut` / `commanded.onDragOut`: `return false`.
#[inline]
pub(crate) fn stays_in(mon: &Pokemon) -> bool {
    !mon.volatiles.is_empty() && (mon.has_volatile("commanding") || mon.has_volatile("commanded"))
}

/// `pokemon.baseSpecies.baseSpecies === 'Tatsugiri'` (Curly, Droopy, Stretchy).
fn is_tatsugiri(mon: &Pokemon) -> bool {
    mon.base_species.as_str().starts_with("tatsugiri")
}

/// `ally.baseSpecies.baseSpecies === 'Dondozo'`.
fn is_dondozo(mon: &Pokemon) -> bool {
    mon.base_species.as_str() == "dondozo"
}

/// Commander's `onUpdate` for every holder on the field. Showdown runs it from `onStart`,
/// from `onAnySwitchIn` (priority -2) and from every `eachEvent('Update')` -- after each
/// action, and after the residual phase -- which is where this is called from
/// (`resolve::switched_in`, `resolve::execute`, `moves::residuals`):
///
/// ```text
/// if (this.gameType !== 'doubles') return;
/// if (this.queue.peek()?.choice === 'runSwitch') return;
/// const ally = pokemon.allies()[0];
/// if (pokemon.switchFlag || ally?.switchFlag) return;
/// if (!ally || pokemon.baseSpecies.baseSpecies !== 'Tatsugiri' || ally.baseSpecies.baseSpecies !== 'Dondozo') {
///     if (pokemon.getVolatile('commanding')) pokemon.removeVolatile('commanding');
///     return;
/// }
/// if (!pokemon.getVolatile('commanding')) {
///     if (ally.getVolatile('commanded')) return;
///     this.queue.cancelAction(pokemon);
///     pokemon.addVolatile('commanding');
///     ally.addVolatile('commanded', pokemon);   // onStart: boost {atk: 2, spa: 2, spe: 2, def: 2, spd: 2}
/// } else {
///     if (!ally.fainted) return;
///     pokemon.removeVolatile('commanding');
/// }
/// ```
///
/// `allies()` lists only Pokemon with HP, so a fainted Dondozo is no ally and Tatsugiri
/// leaves it at the next update. The `runSwitch` guard holds back a Pokemon between its
/// switch and its switch-in effects; the port runs those together, so it never meets one.
/// `cancelAction` is the slot marked acted (what a drag-in does too) -- `execute` skips the
/// mega and switch of a commanding Pokemon besides.
#[inline]
pub(crate) fn update(turn: &mut Turn) {
    let any = turn.pos.sides.iter().any(|s| {
        s.active.iter().any(|slot| {
            slot.and_then(|i| s.pokemon.get(i))
                .is_some_and(|m| !m.fainted && m.ability.as_str() == "commander")
        })
    });
    if !any {
        return;
    }
    update_all(turn);
}

#[inline(never)]
fn update_all(turn: &mut Turn) {
    for side in 0..turn.pos.sides.len() {
        for slot in 0..turn.pos.sides[side].active.len() {
            update_one(turn, side, slot);
        }
    }
}

fn update_one(turn: &mut Turn, side: usize, slot: usize) {
    let Some(mon) = turn.mon_at(side, slot) else { return };
    if mon.fainted || mon.hp <= 0 || mon.ability.as_str() != "commander" {
        return;
    }
    let ally_slot = 1 - slot;
    let ally = turn.mon_at(side, ally_slot).filter(|a| !a.fainted && a.hp > 0);
    let flagged = |m: &Pokemon| m.has_volatile("pendingselfswitch");
    if flagged(mon) || ally.is_some_and(flagged) {
        return;
    }
    let commanding = is_commanding(mon);
    let pair = is_tatsugiri(mon) && ally.is_some_and(is_dondozo);
    if !pair {
        if commanding {
            if let Some(mon) = turn.mon_at_mut(side, slot) {
                mon.volatiles.retain(|v| v.id.as_str() != "commanding");
            }
            log_event!(turn, "{} is out of its Dondozo (commander)", Name(side, slot));
        }
        return;
    }
    if commanding || ally.is_some_and(is_commanded) {
        return;
    }
    turn.acted[side][slot] = true;
    turn.add_volatile(side, slot, "commanding", None);
    turn.add_volatile(side, ally_slot, "commanded", None);
    log_event!(turn, "{} commands {} (commander)", Name(side, slot), Name(side, ally_slot));
    // `commanded.onStart`: `this.boost({...}, pokemon)` -- the Dondozo's own boost, so a
    // foe's Mirror Herb copies it and Contrary would invert it.
    turn.apply_boosts(
        side,
        ally_slot,
        &[("atk", 2), ("spa", 2), ("spe", 2), ("def", 2), ("spd", 2)],
        false,
        "commanded",
    );
}

/// Order Up's `onAfterMoveSecondarySelf`, the champions mod's (Showdown 7aa073fb2):
///
/// ```text
/// if (!pokemon.volatiles['commanded']) return;
/// const tatsugiri = pokemon.volatiles['commanded'].source;
/// if (!tatsugiri.isActive || tatsugiri.baseSpecies.baseSpecies !== 'Tatsugiri') return;
/// switch (tatsugiri.baseSpecies.forme) {
/// case 'Droopy': this.boost({def: 1}, pokemon, pokemon); break;
/// case 'Stretchy': this.boost({spe: 1}, pokemon, pokemon); break;
/// default: this.boost({atk: 1}, pokemon, pokemon); break;
/// }
/// ```
///
/// The commanding Tatsugiri can leave only by fainting (it is trapped, never dragged and
/// never chooses), which clears its volatiles, so the partner still `commanding` is the
/// source standing. `AfterMoveSecondarySelf` runs only when the move hit something, and
/// the champions mod runs it under Sheer Force too.
pub(crate) fn order_up(turn: &mut Turn, side: usize, slot: usize) {
    let Some(user) = turn.mon_at(side, slot) else { return };
    if user.fainted || !is_commanded(user) {
        return;
    }
    let forme = match turn.mon_at(side, 1 - slot) {
        Some(ally) if !ally.fainted && is_commanding(ally) && is_tatsugiri(ally) => ally.base_species,
        _ => return,
    };
    let stat = match forme.as_str() {
        "tatsugiridroopy" => "def",
        "tatsugiristretchy" => "spe",
        _ => "atk",
    };
    turn.apply_boosts(side, slot, &[(stat, 1)], false, "orderup");
}

/// Battle Bond's `onSourceAfterFaint`, after the move's hits (`resolveFaints` at the end of
/// `hitStepMoveHitLoop`, before recoil and `AfterMoveSecondarySelf`):
///
/// ```text
/// if (source.bondTriggered) return;
/// if (effect?.effectType !== 'Move') return;
/// if (source.species.id === 'greninjabond' && source.hp && !source.transformed &&
///     source.side.foePokemonLeft()) {
///     this.boost({atk: 1, spa: 1, spe: 1}, source, source, this.effect);
///     source.bondTriggered = true;
/// }
/// ```
///
/// Any Pokemon the move knocked out counts, the user's partner included (the handler never
/// asks whose it was); `foePokemonLeft` counts the foe's whole team still standing.
/// `fainted` is whether the move knocked anyone out: the caller reads it off the HP the
/// move started from (`move_start_hp`).
pub(crate) fn battle_bond(turn: &mut Turn, side: usize, slot: usize, fainted: bool) {
    if !fainted {
        return;
    }
    let fires = matches!(turn.mon_at(side, slot), Some(mon)
        if mon.ability.as_str() == "battlebond" && !mon.bond_triggered && mon.species.as_str() == "greninjabond"
            && !mon.fainted && mon.hp > 0 && !mon.transformed);
    if !fires || !turn.pos.sides[1 - side].pokemon.iter().any(|m| !m.fainted) {
        return;
    }
    turn.apply_boosts(side, slot, &[("atk", 1), ("spa", 1), ("spe", 1)], false, "battlebond");
    if let Some(mon) = turn.mon_at_mut(side, slot) {
        mon.bond_triggered = true;
    }
}

/// Costar's `onStart` (`onSwitchInPriority: -2`): the partner's stages as they are -- an
/// assignment, not a `boost`, so Contrary does nothing and no Mirror Herb sees it -- and its
/// crit volatiles, the holder's own removed first (the shape of Psych Up's `onHit`).
/// Nothing happens with no partner standing.
pub(crate) fn costar(turn: &mut Turn, side: usize, slot: usize) {
    let (boosts, copied) = match turn.mon_at(side, 1 - slot) {
        Some(ally) if !ally.fainted && ally.hp > 0 => (
            ally.boosts,
            ally.volatiles
                .iter()
                .filter(|v| CRIT_VOLATILES.contains(&v.id.as_str()))
                .cloned()
                .collect::<Vec<Effect>>(),
        ),
        _ => return,
    };
    let Some(mon) = turn.mon_at_mut(side, slot) else { return };
    mon.boosts = boosts;
    mon.volatiles.retain(|v| !CRIT_VOLATILES.contains(&v.id.as_str()));
    mon.volatiles.extend(copied);
    log_event!(turn, "{} copied {}'s stat changes (costar)", Name(side, slot), Name(side, 1 - slot));
}

/// Download's `onStart`:
///
/// ```text
/// for (const target of pokemon.foes()) {
///     totaldef += target.getStat('def', false, true);
///     totalspd += target.getStat('spd', false, true);
/// }
/// if (totaldef && totaldef >= totalspd) this.boost({spa: 1});
/// else if (totalspd) this.boost({atk: 1});
/// ```
///
/// `getStat(stat, false, true)`: the stored stat with its stages and nothing else -- no
/// `ModifyDef` / `ModifySpD` (Assault Vest, sandstorm), no `ModifyBoost` (Unaware) -- and
/// under Wonder Room the stages of the other stat. `foes()` is every foe with HP, a
/// commanding Tatsugiri included. A tie raises SpA.
pub(crate) fn download(turn: &mut Turn, side: usize, slot: usize) {
    let wonder = turn.pos.field.has_pseudo_weather("wonderroom");
    let (mut total_def, mut total_spd) = (0i64, 0i64);
    for foe_slot in 0..turn.pos.sides[1 - side].active.len() {
        let Ok(Some(foe)) = turn.battler_at(1 - side, foe_slot) else { continue };
        let staged = |stat: &str, stage_of: &str| {
            let raw = foe.stats[crate::position::stat_index(stat).unwrap_or(2)];
            match foe.boost(stage_of) {
                0 => raw,
                stage => crate::fixedpoint::apply_boost(raw, stage),
            }
        };
        let (def_stage, spd_stage) = if wonder { ("spd", "def") } else { ("def", "spd") };
        total_def += staged("def", def_stage);
        total_spd += staged("spd", spd_stage);
    }
    if total_def > 0 && total_def >= total_spd {
        turn.apply_boosts(side, slot, &[("spa", 1)], false, "download");
    } else if total_spd > 0 {
        turn.apply_boosts(side, slot, &[("atk", 1)], false, "download");
    }
}

/// Slow Start's `onStart`: `this.effectState.counter = 5`, on the fresh `abilityState` a
/// switch-in gives.
pub(crate) fn slow_start_start(turn: &mut Turn, side: usize, slot: usize) {
    let Some(mon) = turn.mon_at_mut(side, slot) else { return };
    Rc::make_mut(&mut mon.ability_state).insert("counter".into(), Value::from(5));
    log_event!(turn, "{} slow start", Name(side, slot));
}

/// Whether Slow Start is holding its holder back: `effectState.counter` is set and not 0.
pub(crate) fn slow_start_active(mon: &Pokemon) -> bool {
    mon.ability.as_str() == "slowstart"
        && mon.ability_state.get("counter").and_then(Value::as_i64).is_some_and(|c| c != 0)
}

/// Slow Start's `onResidual` (order 28, sub-order 2):
///
/// ```text
/// if (pokemon.activeTurns && this.effectState.counter) {
///     this.effectState.counter--;
///     if (!this.effectState.counter) { this.add('-end', pokemon, 'Slow Start'); delete this.effectState.counter; }
/// }
/// ```
///
/// `activeTurns` is 0 through the turn its holder came in, which is `newly_switched` (Speed
/// Boost's guard).
pub(crate) fn slow_start_residual(turn: &mut Turn, side: usize, slot: usize) {
    let ticks = matches!(turn.mon_at(side, slot), Some(mon)
        if !mon.fainted && !mon.newly_switched && slow_start_active(mon));
    if !ticks {
        return;
    }
    let Some(mon) = turn.mon_at_mut(side, slot) else { return };
    let state = Rc::make_mut(&mut mon.ability_state);
    let left = state.get("counter").and_then(Value::as_i64).unwrap_or(0) - 1;
    if left <= 0 {
        state.remove("counter");
        log_event!(turn, "{} slow start ended", Name(side, slot));
    } else {
        state.insert("counter".into(), Value::from(left));
    }
}

/// `queue.willMove(target)` for Analytic's `onBasePower`: whether a move action is still
/// queued for this slot (`Turn::will_move`, written from the queue before each action) and
/// its Pokemon has not been replaced since (`acted`, which a drag-in marks).
pub(crate) fn will_move(turn: &Turn, side: usize, slot: usize) -> bool {
    (turn.will_move & (1u8 << (side * 2 + slot))) != 0 && !turn.acted[side][slot]
}

/// Analytic's `onBasePower` (priority 21, 5325/4096):
///
/// ```text
/// for (const target of this.getAllActive()) {
///     if (target === pokemon) continue;
///     if (this.queue.willMove(target)) { boosted = false; break; }
/// }
/// ```
///
/// Every other Pokemon on the field with HP, the holder's partner included: boosted when
/// none of them has a move still to make this turn.
pub(crate) fn analytic_boosted(turn: &Turn, side: usize, slot: usize) -> bool {
    for other_side in 0..turn.pos.sides.len() {
        for other_slot in 0..turn.pos.sides[other_side].active.len() {
            if (other_side, other_slot) == (side, slot) {
                continue;
            }
            let standing = matches!(turn.mon_at(other_side, other_slot), Some(m) if !m.fainted && m.hp > 0);
            if standing && will_move(turn, other_side, other_slot) {
                return false;
            }
        }
    }
    true
}
