//! Per-candidate features for the candidate model Q(s, a, b) (IKA-274).
//!
//! The model learns the depth-1 matrix of every legal pair, and its input names each
//! candidate by the Pokemon and moves it involves. What the dex and the calculator already
//! know about a candidate -- how hard it hits each opposing Pokemon, whether it can knock
//! one out, whether it moves first -- is handed over as numbers here rather than left for
//! the model to rediscover from identities. One crossing per position and both sides'
//! pools, so the search can ask it at every node without a Python loop per candidate.
//!
//! Everything is read off `damage::calculate`, the calculator `score.rs` (the ranking's
//! damage score) already uses; nothing here changes what any other command answers.
//!
//! Per candidate, `WIDTH` numbers, side-relative ("foe k" is the opposing active position
//! k, as the choice's `target k + 1` names it):
//!
//! ```text
//!   per slot t (2), per foe position k (2):  eff_log2, fraction, ko, first, hits   (20)
//!   per slot t:                               ally_fraction                        (2)
//!   per slot t, per foe position k:           switch_threat, switch_reach           (8)
//!   per foe position k:                       combined_ko, both_hit                 (4)
//! ```
//!
//! * `eff_log2`: log2 of the move's type effectiveness on that foe (-3 for an immunity),
//!   0 for a status move or a slot that does not move
//! * `fraction`: the mean of the 16 rolls as a share of the foe's current HP (capped at 1),
//!   non-critical -- `score.rs`'s number
//! * `ko`: the chance the hit alone takes the foe's current HP: the 16 rolls, critical hits
//!   at the port's own `damage::crit_probability` mixed in. Accuracy is not in it (the
//!   model sees the move's accuracy in the dex table)
//! * `first`: 1 if this move acts before that foe's Pokemon would with a priority-0 move,
//!   0 if after, 0.5 on a speed tie; priority, Trick Room and the speed modifiers included.
//!   The foe's actual move is not known here, so its priority is taken as 0 (approximate)
//! * `hits`: 1 if the move lands on that foe (a spread move on every live foe)
//! * `ally_fraction`: the share of the partner's HP a spread move takes from it
//! * `switch_threat` / `switch_reach`: for a switch, the largest fraction of the incoming
//!   Pokemon's HP any of foe k's four moves takes, and the largest fraction of foe k's HP
//!   any of the incoming Pokemon's moves takes (both non-critical means)
//! * `combined_ko`: when both slots hit foe k, the chance the two hits together take its
//!   current HP -- the two roll distributions (critical hits mixed in) convolved. The order
//!   of the hits and what it changes (Focus Sash, Multiscale, Disguise, one of them fainting
//!   first) is not modelled: an approximation, and `both_hit` says where it applies
//!
//! A mega declared with a move is scored in the Pokemon's current form (as `score.rs` does).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::battler::{Battler, FieldState, N_ROLLS};
use crate::bind::WordBuild;
use crate::damage::{calculate, crit_probability, effective_damage};
use crate::id::Id;
use crate::moveinfo::MoveContext;
use crate::position::Position;
use crate::reg::Reg;
use crate::resolve::{field_state, SlotAction};
use crate::speed::{effective_speed, move_priority};

pub const WIDTH: usize = 34;
const PER_SLOT: usize = 10;

/// One damaging hit on one defender: the rolls as dealt, with and without a critical hit.
#[derive(Clone)]
struct Hit {
    eff_log2: f64,
    fraction: f64,
    ko: f64,
    first: f64,
    crit: f64,
    normal: [i64; N_ROLLS],
    critical: [i64; N_ROLLS],
    hp: i64,
}

/// Hits already priced in this search, under exact keys.
///
/// A position's features price each (attacker, defender, move) once (`side_features`' own
/// caches), but the positions of one search share most of them: about 60% of the hits of a
/// search repeat one an earlier position of it priced (`regmd-eval`, 12 positions). `hit` reads
/// nothing but its arguments (and the regulation), so a hit is kept under every one of them:
/// both `Battler`s, the `FieldState`, the `MoveContext`, the move, the defending side and the
/// spread flag (`first` is not read; it is the caller's). Each of the first four is named by a
/// number once per position (`name`), from its every field (`*_words`, which destructure without
/// `..`: a field added to one of them does not build until it is in the key). Numbers are never
/// reused, not even after the memory is emptied, so a key can only name what it was made for.
///
/// One per thread (the batch's threads price positions too). Emptied when a new search starts
/// (`new_search`), when the regulation changes, and when full; a kept hit is the one `hit`
/// computes, so what is kept changes no answer, only how fast it comes.
#[derive(Default)]
struct HitMemo {
    search: u64,
    reg: Option<(usize, String)>,
    names: HashMap<Box<[u64]>, u64, WordBuild>,
    hits: HashMap<[u64; 9], Hit, WordBuild>,
    words: Vec<u64>,
    next: u64,
}

/// Entries of either map before both are emptied (each hit about 400 bytes: some 26 MB).
const MEMO_LIMIT: usize = 1 << 16;

/// The search the memo belongs to: `new_search` moves it on, and each thread's memo empties
/// when it sees the move.
static SEARCH: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MEMO: RefCell<HitMemo> = RefCell::new(HitMemo::default());
}

/// A new search starts (M-SM's `smStart`): the hits kept for the last one are let go.
pub fn new_search() {
    SEARCH.fetch_add(1, Ordering::Relaxed);
}

/// Name tags: what a list of words names (a `Battler`, a `FieldState`, a `MoveContext`).
const TAG_BATTLER: u64 = 1;
const TAG_FIELD: u64 = 2;
const TAG_CONTEXT: u64 = 3;

#[inline]
fn id_words(out: &mut Vec<u64>, id: Id) {
    out.extend_from_slice(&id.words());
}

/// An absent id is one word that no id's first word can be (its first byte is the length, 31
/// at most).
#[inline]
fn opt_words(out: &mut Vec<u64>, id: Option<Id>) {
    match id {
        None => out.push(u64::MAX),
        Some(id) => id_words(out, id),
    }
}

#[inline]
fn list_words(out: &mut Vec<u64>, ids: &[Id]) {
    out.push(ids.len() as u64);
    for id in ids {
        id_words(out, *id);
    }
}

/// Every field of a `Battler`.
fn battler_words(out: &mut Vec<u64>, b: &Battler) {
    let Battler { species, types, ability, item, level, stats, hp, maxhp, boosts, status, volatiles, gender, protean_fired, fallen } = *b;
    out.push(TAG_BATTLER);
    id_words(out, species);
    list_words(out, types.as_slice());
    id_words(out, ability);
    opt_words(out, item);
    out.push(level as u64);
    out.extend(stats.iter().map(|s| *s as u64));
    out.push(hp as u64);
    out.push(maxhp as u64);
    out.push(boosts.iter().enumerate().fold(0u64, |w, (k, b)| w | (u64::from(*b as u8) << (8 * k))));
    opt_words(out, status);
    out.push(u64::from(volatiles.bits()));
    id_words(out, gender);
    out.push(u64::from(protean_fired));
    out.push(fallen as u64);
}

/// Every field of a `FieldState`.
fn field_words(out: &mut Vec<u64>, f: &FieldState) {
    let FieldState { weather, terrain, pseudo_weather, side_conditions, active_abilities, shielded_abilities, active_per_half } = f;
    out.push(TAG_FIELD);
    opt_words(out, *weather);
    opt_words(out, *terrain);
    list_words(out, pseudo_weather);
    for list in side_conditions {
        list_words(out, list);
    }
    for list in active_abilities.iter().chain(shielded_abilities) {
        list_words(out, list);
    }
    out.push(*active_per_half as u64);
}

/// Every field of a `MoveContext`.
fn context_words(out: &mut Vec<u64>, c: &MoveContext) {
    let MoveContext {
        weather,
        terrain,
        side_total_fainted,
        times_attacked,
        target_hurt_this_turn,
        damaged_by_target,
        previous_move_failed,
        hit_index,
        moving_last,
        ally_used_same_move,
        reply_damage,
    } = *c;
    out.push(TAG_CONTEXT);
    opt_words(out, weather);
    opt_words(out, terrain);
    out.push(side_total_fainted as u64);
    out.push(times_attacked as u64);
    let flags = [target_hurt_this_turn, damaged_by_target, previous_move_failed, moving_last, ally_used_same_move];
    out.push(flags.iter().enumerate().fold(0u64, |w, (k, f)| w | (u64::from(*f) << k)));
    out.push(hit_index as u64);
    out.push(reply_damage as u64);
}

impl HitMemo {
    /// Ready for a position of `reg`: emptied if the search or the regulation is another, or
    /// it is full.
    fn begin(&mut self, reg: &Reg) {
        let search = SEARCH.load(Ordering::Relaxed);
        let same_reg = self.reg.as_ref().is_some_and(|(at, format)| *at == reg as *const Reg as usize && *format == reg.format_id);
        if self.search != search || !same_reg || self.hits.len() >= MEMO_LIMIT || self.names.len() >= MEMO_LIMIT {
            self.names.clear();
            self.hits.clear();
            self.search = search;
            self.reg = Some((reg as *const Reg as usize, reg.format_id.clone()));
        }
    }

    /// The number of the words `fill` writes: the one they were given before, or a new one.
    fn name(&mut self, fill: impl FnOnce(&mut Vec<u64>)) -> u64 {
        self.words.clear();
        fill(&mut self.words);
        if let Some(&n) = self.names.get(self.words.as_slice()) {
            return n;
        }
        self.next += 1;
        self.names.insert(self.words.as_slice().into(), self.next);
        self.next
    }

    fn battler(&mut self, b: &Battler) -> u64 {
        self.name(|out| battler_words(out, b))
    }

    fn field(&mut self, f: &FieldState) -> u64 {
        self.name(|out| field_words(out, f))
    }

    fn context(&mut self, c: &MoveContext) -> u64 {
        self.name(|out| context_words(out, c))
    }
}

/// What a position's hits read, and the numbers the memo gave them (0 without a memo).
struct Pricer<'m> {
    memo: Option<&'m mut HitMemo>,
    field: u64,
}

impl Pricer<'_> {
    fn battler(&mut self, b: &Battler) -> u64 {
        self.memo.as_mut().map_or(0, |m| m.battler(b))
    }

    fn context(&mut self, c: &MoveContext) -> u64 {
        self.memo.as_mut().map_or(0, |m| m.context(c))
    }

    /// `hit`, or the kept one of the same key. `att`, `def` and `ctx` are the numbers of
    /// `attacker`, `defender` and `ctx` (`battler`, `context`).
    #[allow(clippy::too_many_arguments)]
    fn hit(
        &mut self,
        reg: &Reg,
        (attacker, att): (&Battler, u64),
        (defender, def): (&Battler, u64),
        move_id: Id,
        field: &FieldState,
        defender_side: usize,
        spread: bool,
        (ctx, ctx_id): (&MoveContext, u64),
        first: f64,
    ) -> Hit {
        let Some(memo) = self.memo.as_mut() else {
            return hit(reg, attacker, defender, move_id.as_str(), field, defender_side, spread, ctx, first);
        };
        let w = move_id.words();
        let key = [att, def, self.field, ctx_id, w[0], w[1], w[2], w[3], ((defender_side as u64) << 1) | u64::from(spread)];
        let mut got = memo
            .hits
            .entry(key)
            .or_insert_with(|| hit(reg, attacker, defender, move_id.as_str(), field, defender_side, spread, ctx, 0.0))
            .clone();
        got.first = first;
        got
    }
}

fn move_context(pos: &Position, side: usize, slot: usize) -> MoveContext {
    let mon = pos.mon_at(side, slot);
    MoveContext {
        weather: pos.field.weather,
        terrain: pos.field.terrain,
        side_total_fainted: pos.sides[side].pokemon.iter().filter(|m| m.fainted).count() as i64,
        times_attacked: mon.map(|m| m.times_attacked).unwrap_or(0),
        previous_move_failed: mon.map(|m| m.move_last_turn_failed).unwrap_or(false),
        hit_index: 1,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn hit(
    reg: &Reg,
    attacker: &Battler,
    defender: &Battler,
    move_id: &str,
    field: &FieldState,
    defender_side: usize,
    spread: bool,
    ctx: &MoveContext,
    first: f64,
) -> Hit {
    let normal = calculate(
        reg, attacker, defender, move_id, field, defender_side, spread, false, Some(ctx), None,
        false,
    );
    let eff_log2 = if normal.immune {
        -3.0
    } else if normal.effectiveness > 0.0 {
        normal.effectiveness.log2()
    } else {
        -3.0
    };
    let critical_result = calculate(
        reg, attacker, defender, move_id, field, defender_side, spread, true, Some(ctx), None,
        false,
    );
    let (normal_rolls, critical_rolls) = if normal.immune {
        ([0i64; N_ROLLS], [0i64; N_ROLLS])
    } else {
        (
            effective_damage(&normal.rolls, defender),
            effective_damage(&critical_result.rolls, defender),
        )
    };
    let hp = defender.hp.max(1);
    let mean: f64 = normal_rolls.iter().map(|d| *d as f64).sum::<f64>() / N_ROLLS as f64;
    let c = crit_probability(reg, attacker, defender, move_id);
    let share = |rolls: &[i64; N_ROLLS]| {
        rolls.iter().filter(|d| **d >= hp).count() as f64 / N_ROLLS as f64
    };
    let ko = (1.0 - c) * share(&normal_rolls) + c * share(&critical_rolls);
    Hit {
        eff_log2,
        fraction: (mean / hp as f64).min(1.0),
        ko,
        first,
        crit: c,
        // Uncapped, for the convolution: a second hit lands on a Pokemon no longer at full.
        normal: if normal.immune { [0; N_ROLLS] } else { normal.rolls },
        critical: if normal.immune { [0; N_ROLLS] } else { critical_result.rolls },
        hp,
    }
}

/// P(first + second >= hp), each hit's rolls uniform with its critical hits mixed in.
fn combined_ko(a: &Hit, b: &Hit) -> f64 {
    let hp = a.hp;
    let mut total = 0.0;
    for (wa, rolls_a) in [(1.0 - a.crit, &a.normal), (a.crit, &a.critical)] {
        if wa == 0.0 {
            continue;
        }
        for (wb, rolls_b) in [(1.0 - b.crit, &b.normal), (b.crit, &b.critical)] {
            if wb == 0.0 {
                continue;
            }
            let mut count = 0usize;
            for x in rolls_a.iter() {
                for y in rolls_b.iter() {
                    if x + y >= hp {
                        count += 1;
                    }
                }
            }
            total += wa * wb * count as f64 / (N_ROLLS * N_ROLLS) as f64;
        }
    }
    total
}

fn first_against(
    reg: &Reg,
    pos: &Position,
    field: &FieldState,
    side: usize,
    attacker: &Battler,
    move_id: &str,
    foe: &Battler,
) -> f64 {
    let priority = move_priority(reg, move_id, attacker, field);
    if priority > 0 {
        return 1.0;
    }
    if priority < 0 {
        return 0.0;
    }
    let mine = effective_speed(attacker, field, &pos.sides[side].side_conditions);
    let theirs = effective_speed(foe, field, &pos.sides[1 - side].side_conditions);
    let (mine, theirs) = if field.trick_room() { (theirs, mine) } else { (mine, theirs) };
    if mine > theirs {
        1.0
    } else if mine < theirs {
        0.0
    } else {
        0.5
    }
}

/// Every candidate's features for one side, `WIDTH` numbers each.
pub fn side_features(
    reg: &Reg,
    pos: &Position,
    side: usize,
    candidates: &[Vec<SlotAction>],
) -> Result<Vec<[f64; WIDTH]>, String> {
    MEMO.with(|cell| match cell.try_borrow_mut() {
        Ok(mut memo) => {
            memo.begin(reg);
            side_features_in(reg, pos, side, candidates, Some(&mut memo))
        }
        Err(_) => side_features_in(reg, pos, side, candidates, None),
    })
}

/// The battlers of the active Pokemon, by side and slot, and their numbers (`Pricer::battler`).
type Actives = [[Option<(Battler, u64)>; 2]; 2];

/// A slot's priced move: its key (slot, move, target), each foe position's hit and the
/// partner's fraction.
type PricedMove = ((usize, Id, Option<i64>), [Option<Hit>; 2], f64);

/// `side_features`, with or without the search's memory of hits (the answer is the same).
fn side_features_in(
    reg: &Reg,
    pos: &Position,
    side: usize,
    candidates: &[Vec<SlotAction>],
    memo: Option<&mut HitMemo>,
) -> Result<Vec<[f64; WIDTH]>, String> {
    crate::score::check_scorable(pos)?;
    let field = field_state(pos);
    let mut pricer = Pricer { field: 0, memo };
    if let Some(m) = pricer.memo.as_mut() {
        pricer.field = m.field(&field);
    }
    let foe_side = 1 - side;
    let actives = pos.sides[side].active.len().min(2);
    let foes = pos.sides[foe_side].active.len().min(2);
    let mut battlers: Actives = [[None, None], [None, None]];
    for (s, one_side) in pos.sides.iter().enumerate() {
        for slot in 0..one_side.active.len().min(2) {
            if let Some(mon) = pos.mon_at(s, slot) {
                if !mon.fainted {
                    let b = Battler::from_pokemon(reg, mon)?;
                    let n = pricer.battler(&b);
                    battlers[s][slot] = Some((b, n));
                }
            }
        }
    }
    let mut live_foes = [0usize; 2];
    let mut n_live = 0;
    for k in 0..foes {
        if battlers[foe_side][k].is_some() {
            live_foes[n_live] = k;
            n_live += 1;
        }
    }
    let live_foes = &live_foes[..n_live];
    let mut contexts: [(MoveContext, u64); 2] = Default::default();
    for (s, slot) in contexts.iter_mut().enumerate().take(actives) {
        let c = move_context(pos, side, s);
        let n = pricer.context(&c);
        *slot = (c, n);
    }

    // A slot's move choice recurs across many candidates; each is priced once (a few per
    // slot: found by a scan, no key built).
    let mut moves: Vec<PricedMove> = Vec::new();
    let mut switches: Vec<(usize, [f64; 4])> = Vec::new();

    let mut out = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let mut row = [0.0f64; WIDTH];
        // Each slot's priced move (its place in `moves`), for the foes both hit.
        let mut priced: [Option<usize>; 2] = [None, None];
        for (t, slot_action) in candidate.iter().enumerate().take(2) {
            match slot_action {
                SlotAction::Move { move_id, target, .. } => {
                    let Some(attacker) = battlers[side][t].as_ref() else { continue };
                    let key = (t, *move_id, *target);
                    let at = match moves.iter().position(|m| m.0 == key) {
                        Some(at) => at,
                        None => {
                            let (per_foe, ally) = price_move(
                                reg, pos, &field, side, t, attacker, *move_id, *target, &battlers, live_foes,
                                (&contexts[t].0, contexts[t].1), &mut pricer,
                            );
                            moves.push((key, per_foe, ally));
                            moves.len() - 1
                        }
                    };
                    let (_, per_foe, ally) = &moves[at];
                    for (k, h) in per_foe.iter().enumerate() {
                        if let Some(h) = h {
                            let at = t * PER_SLOT + k * 5;
                            row[at] = h.eff_log2;
                            row[at + 1] = h.fraction;
                            row[at + 2] = h.ko;
                            row[at + 3] = h.first;
                            row[at + 4] = 1.0;
                        }
                    }
                    priced[t] = Some(at);
                    row[20 + t] = *ally;
                }
                SlotAction::Switch { party_index, .. } => {
                    let index = *party_index;
                    let got = match switches.iter().find(|(i, _)| *i == index) {
                        Some((_, got)) => *got,
                        None => {
                            let got = price_switch(reg, pos, &field, side, index, &battlers, &contexts[..actives], &mut pricer)?;
                            switches.push((index, got));
                            got
                        }
                    };
                    row[22 + t * 4..22 + t * 4 + 4].copy_from_slice(&got);
                }
                SlotAction::Pass { .. } => {}
            }
        }
        if let (Some(a), Some(b)) = (priced[0], priced[1]) {
            for k in 0..2 {
                if let (Some(a), Some(b)) = (&moves[a].1[k], &moves[b].1[k]) {
                    row[30 + k * 2] = combined_ko(a, b);
                    row[30 + k * 2 + 1] = 1.0;
                }
            }
        }
        out.push(row);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn price_move(
    reg: &Reg,
    pos: &Position,
    field: &FieldState,
    side: usize,
    slot: usize,
    (attacker, att): &(Battler, u64),
    move_id: Id,
    target: Option<i64>,
    battlers: &Actives,
    live_foes: &[usize],
    ctx: (&MoveContext, u64),
    pricer: &mut Pricer,
) -> ([Option<Hit>; 2], f64) {
    let mut per_foe: [Option<Hit>; 2] = [None, None];
    let Some(mv) = reg.moves.get(move_id.as_str()) else { return (per_foe, 0.0) };
    if mv.category == "Status" {
        return (per_foe, 0.0);
    }
    let foe_side = 1 - side;
    let mut one = [0usize; 1];
    let (foe_targets, ally_hit): (&[usize], bool) = match mv.target.as_str() {
        "allAdjacentFoes" | "foeSide" => (live_foes, false),
        "allAdjacent" => (live_foes, true),
        _ => match target {
            Some(t) if t > 0 => {
                one[0] = (t - 1) as usize;
                (&one[..], false)
            }
            _ => (&[], false),
        },
    };
    let ally = if ally_hit { battlers[side].get(1 - slot).and_then(|b| b.as_ref()) } else { None };
    let spread = foe_targets.len() + usize::from(ally.is_some()) > 1;
    for &k in foe_targets {
        let Some((defender, def)) = battlers[foe_side].get(k).and_then(|b| b.as_ref()) else { continue };
        let first = first_against(reg, pos, field, side, attacker, move_id.as_str(), defender);
        per_foe[k] = Some(pricer.hit(reg, (attacker, *att), (defender, *def), move_id, field, foe_side, spread, ctx, first));
    }
    let ally_fraction = match ally {
        Some((partner, n)) => pricer.hit(reg, (attacker, *att), (partner, *n), move_id, field, side, spread, ctx, 0.0).fraction,
        None => 0.0,
    };
    (per_foe, ally_fraction)
}

#[allow(clippy::too_many_arguments)]
fn price_switch(
    reg: &Reg,
    pos: &Position,
    field: &FieldState,
    side: usize,
    party_index: usize,
    battlers: &Actives,
    contexts: &[(MoveContext, u64)],
    pricer: &mut Pricer,
) -> Result<[f64; 4], String> {
    let mut out = [0.0f64; 4];
    let Some(mon) = pos.sides[side].pokemon.iter().find(|m| m.slot + 1 == party_index) else {
        return Ok(out);
    };
    let incoming = Battler::from_pokemon(reg, mon)?;
    let inc = pricer.battler(&incoming);
    let foe_side = 1 - side;
    let blank = MoveContext::default();
    for k in 0..2 {
        let Some((foe, foe_n)) = battlers[foe_side].get(k).and_then(|b| b.as_ref()) else { continue };
        let Some(foe_mon) = pos.mon_at(foe_side, k) else { continue };
        let foe_ctx = move_context(pos, foe_side, k);
        let foe_ctx_n = pricer.context(&foe_ctx);
        let mut threat = 0.0f64;
        for slot in foe_mon.moves.iter() {
            let id = slot.id.as_str();
            if reg.moves.get(id).map(|m| m.category == "Status").unwrap_or(true) {
                continue;
            }
            let h = pricer.hit(reg, (foe, *foe_n), (&incoming, inc), slot.id, field, side, false, (&foe_ctx, foe_ctx_n), 0.0);
            threat = threat.max(h.fraction);
        }
        let mut reach = 0.0f64;
        let ctx = match contexts.first() {
            Some((c, n)) => (c, *n),
            None => {
                let n = pricer.context(&blank);
                (&blank, n)
            }
        };
        for slot in mon.moves.iter() {
            let id = slot.id.as_str();
            if reg.moves.get(id).map(|m| m.category == "Status").unwrap_or(true) {
                continue;
            }
            let h = pricer.hit(reg, (&incoming, inc), (foe, *foe_n), slot.id, field, foe_side, false, ctx, 0.0);
            reach = reach.max(h.fraction);
        }
        out[k * 2] = threat;
        out[k * 2 + 1] = reach;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(value: i64, crit: f64, critical: i64, hp: i64) -> Hit {
        Hit {
            eff_log2: 0.0,
            fraction: 0.0,
            ko: 0.0,
            first: 0.0,
            crit,
            normal: [value; N_ROLLS],
            critical: [critical; N_ROLLS],
            hp,
        }
    }

    fn load_reg() -> Reg {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/regulations/gen9championsvgc2026regmc.json");
        Reg::load(path).expect("the committed M-C regulation dump")
    }

    /// A leaf of a recorded fill (`encode-dump`, IKA-472).
    fn leaf() -> Position {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/ika472-leaf.json");
        let text = std::fs::read_to_string(path).expect("the recorded leaf");
        Position::from_json(&serde_json::from_str(&text).expect("the recorded leaf's JSON"))
    }

    fn candidates(reg: &Reg, pos: &Position, side: usize) -> Vec<Vec<SlotAction>> {
        crate::legal::legal_pool(reg, pos, side).iter().map(|a| a.iter().map(crate::legal::Act::slot_action).collect()).collect()
    }

    fn bits(rows: &[[f64; WIDTH]]) -> Vec<u64> {
        rows.iter().flatten().map(|v| v.to_bits()).collect()
    }

    /// The leaf and positions one field away from it, each a key the memory must tell apart:
    /// HP (fraction, ko), boosts, a status, the weather, a fainted count (context).
    fn variants() -> Vec<Position> {
        use std::rc::Rc;
        let base = leaf();
        let mut out = vec![base.clone()];
        for (side, k) in [(0usize, 0usize), (1, 0), (1, 1)] {
            let mut p = base.clone();
            let mon = Rc::make_mut(&mut p.sides[side].pokemon[k]);
            mon.hp = (mon.hp / 3).max(1);
            out.push(p);
        }
        let mut p = base.clone();
        Rc::make_mut(&mut p.sides[0].pokemon[0]).boosts[1] = 2;
        out.push(p);
        let mut p = base.clone();
        Rc::make_mut(&mut p.sides[1].pokemon[0]).boosts[2] = -1;
        out.push(p);
        let mut p = base.clone();
        Rc::make_mut(&mut p.sides[0].pokemon[0]).status = Some(Id::new("brn"));
        out.push(p);
        let mut p = base.clone();
        p.field.weather = Some(Id::new(if base.field.weather.is_some_and(|w| w.as_str() == "raindance") { "sunnyday" } else { "raindance" }));
        out.push(p);
        out
    }

    /// The search's memory of hits answers every position as pricing each hit afresh does, to the
    /// bit, cold and warm, in either order; and it does keep hits across positions.
    #[test]
    fn the_memory_of_hits_answers_as_pricing_afresh() {
        let reg = load_reg();
        let positions = variants();
        let fresh: Vec<[Vec<u64>; 2]> = positions
            .iter()
            .map(|p| [0, 1].map(|s| bits(&side_features_in(&reg, p, s, &candidates(&reg, p, s), None).expect("scorable"))))
            .collect();
        // A positive control: each variant moves some feature, so a key that missed what it
        // changed would be caught below.
        for (i, f) in fresh.iter().enumerate().skip(1) {
            assert!(f != &fresh[0], "variant {i} changes no feature");
        }
        for order in [false, true] {
            let mut memo = HitMemo::default();
            memo.begin(&reg);
            let mut kept_after_first = 0;
            let idx: Vec<usize> = if order { (0..positions.len()).rev().collect() } else { (0..positions.len()).collect() };
            for (n, &i) in idx.iter().enumerate() {
                for s in 0..2 {
                    let p = &positions[i];
                    let got = side_features_in(&reg, p, s, &candidates(&reg, p, s), Some(&mut memo)).expect("scorable");
                    assert_eq!(bits(&got), fresh[i][s], "position {i} side {s} (order reversed: {order})");
                }
                if n == 0 {
                    kept_after_first = memo.hits.len();
                }
            }
            assert!(kept_after_first > 0, "the memory kept nothing");
            // Each position alone prices its own hits; together, the ones they share are priced once.
            let alone: usize = positions
                .iter()
                .map(|p| {
                    let mut own = HitMemo::default();
                    own.begin(&reg);
                    for s in 0..2 {
                        side_features_in(&reg, p, s, &candidates(&reg, p, s), Some(&mut own)).expect("scorable");
                    }
                    own.hits.len()
                })
                .sum();
            assert!(memo.hits.len() * 4 < alone * 3, "{} hits kept against {} alone: few were reused", memo.hits.len(), alone);
            // Warm: every position again, answered from the memory alone.
            let before = memo.hits.len();
            for (i, p) in positions.iter().enumerate() {
                for s in 0..2 {
                    let got = side_features_in(&reg, p, s, &candidates(&reg, p, s), Some(&mut memo)).expect("scorable");
                    assert_eq!(bits(&got), fresh[i][s]);
                }
            }
            assert_eq!(memo.hits.len(), before, "a warm pass priced a hit again");
        }
        // The thread's own memory (`side_features`) too, twice over.
        for _ in 0..2 {
            for (i, p) in positions.iter().enumerate() {
                for s in 0..2 {
                    assert_eq!(bits(&side_features(&reg, p, s, &candidates(&reg, p, s)).expect("scorable")), fresh[i][s]);
                }
            }
        }
    }

    /// A new search, or another regulation, empties the memory; numbers are never reused.
    #[test]
    fn a_new_search_empties_the_memory() {
        let reg = load_reg();
        let p = leaf();
        let mut memo = HitMemo::default();
        memo.begin(&reg);
        side_features_in(&reg, &p, 0, &candidates(&reg, &p, 0), Some(&mut memo)).expect("scorable");
        assert!(!memo.hits.is_empty());
        let next = memo.next;
        new_search();
        memo.begin(&reg);
        assert!(memo.hits.is_empty() && memo.names.is_empty());
        side_features_in(&reg, &p, 0, &candidates(&reg, &p, 0), Some(&mut memo)).expect("scorable");
        assert!(memo.names.values().all(|n| *n > next), "a number was given twice");
        let other = load_reg();
        memo.begin(&other);
        assert!(memo.hits.is_empty(), "another regulation kept the hits");
    }

    /// Each field of what `hit` reads moves its key words (`*_words`; a field added to one of the
    /// three structs does not build until its words take it in).
    #[test]
    fn every_field_of_a_hit_is_in_its_key() {
        let reg = load_reg();
        let pos = leaf();
        let mon = pos.mon_at(0, 0).expect("an active Pokemon");
        let base = Battler::from_pokemon(&reg, mon).expect("a battler");
        let words = |b: &Battler| {
            let mut out = Vec::new();
            battler_words(&mut out, b);
            out
        };
        let id = |s: &str| Id::new(s);
        let changes: Vec<(&str, Box<dyn Fn(&mut Battler)>)> = vec![
            ("species", Box::new(move |b| b.species = id("ika0species"))),
            ("types", Box::new(move |b| b.types = crate::position::Types::from_slice(&[id("ghost"), id("fairy"), id("ice")]))),
            ("ability", Box::new(move |b| b.ability = id("ika0ability"))),
            ("item", Box::new(move |b| b.item = if b.item.is_some() { None } else { Some(id("leftovers")) })),
            ("level", Box::new(|b| b.level += 1)),
            ("stats", Box::new(|b| b.stats[5] += 1)),
            ("hp", Box::new(|b| b.hp -= 1)),
            ("maxhp", Box::new(|b| b.maxhp += 1)),
            ("boosts", Box::new(|b| b.boosts[6] = b.boosts[6].wrapping_add(1))),
            ("status", Box::new(move |b| b.status = if b.status.is_some() { None } else { Some(id("par")) })),
            ("volatiles", Box::new(|b| b.volatiles.add("helpinghand"))),
            ("gender", Box::new(move |b| b.gender = id("ika0gender"))),
            ("protean_fired", Box::new(|b| b.protean_fired = !b.protean_fired)),
            ("fallen", Box::new(|b| b.fallen += 1)),
        ];
        for (name, change) in &changes {
            let mut b = base;
            change(&mut b);
            assert_ne!(words(&b), words(&base), "Battler::{name}");
        }
        let field = field_state(&pos);
        let fwords = |f: &FieldState| {
            let mut out = Vec::new();
            field_words(&mut out, f);
            out
        };
        let fchanges: Vec<(&str, Box<dyn Fn(&mut FieldState)>)> = vec![
            ("weather", Box::new(move |f| f.weather = Some(id("ika0weather")))),
            ("terrain", Box::new(move |f| f.terrain = Some(id("ika0terrain")))),
            ("pseudo_weather", Box::new(move |f| f.pseudo_weather.push(id("trickroom")))),
            ("side_conditions[1]", Box::new(move |f| f.side_conditions[1].push(id("tailwind")))),
            ("active_abilities[0]", Box::new(move |f| f.active_abilities[0].push(id("ika0ability")))),
            ("shielded_abilities[1]", Box::new(move |f| f.shielded_abilities[1].push(id("ika0ability")))),
            ("active_per_half", Box::new(|f| f.active_per_half += 1)),
        ];
        for (name, change) in &fchanges {
            let mut f = field.clone();
            change(&mut f);
            assert_ne!(fwords(&f), fwords(&field), "FieldState::{name}");
        }
        // The same ids on the other side's list are another field.
        let mut a = field.clone();
        a.side_conditions[0].push(id("tailwind"));
        let mut b = field.clone();
        b.side_conditions[1].push(id("tailwind"));
        assert_ne!(fwords(&a), fwords(&b));
        let ctx = move_context(&pos, 0, 0);
        let cwords = |c: &MoveContext| {
            let mut out = Vec::new();
            context_words(&mut out, c);
            out
        };
        let cchanges: Vec<(&str, Box<dyn Fn(&mut MoveContext)>)> = vec![
            ("weather", Box::new(move |c| c.weather = Some(id("ika0weather")))),
            ("terrain", Box::new(move |c| c.terrain = Some(id("ika0terrain")))),
            ("side_total_fainted", Box::new(|c| c.side_total_fainted += 1)),
            ("times_attacked", Box::new(|c| c.times_attacked += 1)),
            ("target_hurt_this_turn", Box::new(|c| c.target_hurt_this_turn = !c.target_hurt_this_turn)),
            ("damaged_by_target", Box::new(|c| c.damaged_by_target = !c.damaged_by_target)),
            ("previous_move_failed", Box::new(|c| c.previous_move_failed = !c.previous_move_failed)),
            ("hit_index", Box::new(|c| c.hit_index += 1)),
            ("moving_last", Box::new(|c| c.moving_last = !c.moving_last)),
            ("ally_used_same_move", Box::new(|c| c.ally_used_same_move = !c.ally_used_same_move)),
            ("reply_damage", Box::new(|c| c.reply_damage += 1)),
        ];
        for (name, change) in &cchanges {
            let mut c = ctx.clone();
            change(&mut c);
            assert_ne!(cwords(&c), cwords(&ctx), "MoveContext::{name}");
        }
        // The three kinds never name one another.
        assert_ne!(words(&base)[0], fwords(&field)[0]);
        assert_ne!(fwords(&field)[0], cwords(&ctx)[0]);
    }

    #[test]
    fn two_hits_that_each_fall_short_knock_out_together() {
        let a = flat(60, 0.0, 90, 100);
        let b = flat(50, 0.0, 75, 100);
        assert_eq!(combined_ko(&a, &b), 1.0);
        let c = flat(30, 0.0, 45, 100);
        assert_eq!(combined_ko(&a, &c), 0.0);
    }

    #[test]
    fn a_critical_hit_counts_at_its_chance() {
        // 60 + 30 falls short; a critical first hit (90) makes it.
        let a = flat(60, 0.25, 90, 100);
        let c = flat(30, 0.0, 45, 100);
        assert!((combined_ko(&a, &c) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn rolls_split_the_chance() {
        let mut a = flat(0, 0.0, 0, 100);
        for (i, r) in a.normal.iter_mut().enumerate() {
            *r = 40 + i as i64; // 40..55
        }
        let b = flat(50, 0.0, 50, 100);
        // 40 + i + 50 >= 100 when i >= 10: six of sixteen rolls.
        assert!((combined_ko(&a, &b) - 6.0 / 16.0).abs() < 1e-12);
    }
}
