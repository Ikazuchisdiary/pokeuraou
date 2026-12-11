//! CTS likelihoods: how well each candidate set of one hidden Pokemon explains what a turn
//! showed -- who moved first, and how much a hit took off.
//!
//! The candidate sets differ only in item, ability, nature and SP, and every number here is
//! the engine's own: `speed::effective_speed`, `speed::move_priority`,
//! `speed::fractional_priority`, `damage::calculate`, `damage::effective_damage` and
//! `damage::crit_probability`. Python sends a position, the hidden Pokemon's party index,
//! the candidates and the observations; it gets back one probability per (observation,
//! candidate) and never computes a Speed or a damage roll itself.
//!
//! Each probability is that of the observation given the candidate, before any noise floor
//! (the floor is the caller's prior, applied in `cts_likelihood.py`):
//!
//! * **order** -- the exact chance the first actor acts before the second: priority (with the
//!   candidate's Prankster / Gale Wings / Triage), the fractional priority outcomes (Quick
//!   Claw, Quick Draw, Lagging Tail), then Speed (reversed under Trick Room); a Speed tie
//!   is a coin flip, 0.5.
//! * **hit** -- the share of the 16 damage rolls (and of the HP values a displayed per cent
//!   allows) consistent with what was seen: an exact HP loss for a Pokemon whose HP is
//!   known, or a displayed per cent before and after for one whose HP is a band. An
//!   unknown critical hit is mixed in at the move's own crit chance. Focus Sash and Sturdy
//!   cap the rolls through `effective_damage`, per candidate.

use crate::battler::{Battler, FieldState};
use crate::damage::{calculate, crit_probability, effective_damage};
use crate::id::Id;
use crate::position::Position;
use crate::reg::Reg;
use crate::resolve::field_state;
use crate::speed::{effective_speed, fractional_priority, move_priority};
use serde_json::{json, Value};

/// One candidate set of the hidden Pokemon.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// None: no item.
    pub item: Option<Id>,
    /// Empty: keep the position's.
    pub ability: Id,
    pub nature: Id,
    pub sp: [i64; 6],
}

fn read_sp(value: &Value) -> Option<[i64; 6]> {
    const KEYS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];
    let mut out = [0i64; 6];
    if let Some(list) = value.as_array() {
        if list.len() != 6 {
            return None;
        }
        for (k, v) in list.iter().enumerate() {
            out[k] = v.as_i64()?;
        }
        return Some(out);
    }
    let map = value.as_object()?;
    for (k, key) in KEYS.iter().enumerate() {
        out[k] = map.get(*key).and_then(Value::as_i64).unwrap_or(0);
    }
    Some(out)
}

pub fn parse_candidate(value: &Value) -> Result<Candidate, String> {
    Ok(Candidate {
        item: value.get("item").and_then(Value::as_str).filter(|s| !s.is_empty()).map(Id::new),
        ability: Id::new(value.get("ability").and_then(Value::as_str).unwrap_or_default()),
        nature: Id::new(value.get("nature").and_then(Value::as_str).unwrap_or("Serious")),
        sp: read_sp(&value["sp"]).ok_or_else(|| "a candidate without a six-stat `sp`".to_string())?,
    })
}

/// What the observation says the hidden Pokemon holds right now, over the candidate's item.
#[derive(Clone, Copy, Debug)]
pub enum ItemOverride {
    /// The candidate's own item (it has not changed since team preview).
    Candidate,
    /// A known item, or none (knocked off, consumed).
    Known(Option<Id>),
}

fn item_override(value: &Value) -> ItemOverride {
    match value.get("itemOverride") {
        None => ItemOverride::Candidate,
        Some(Value::Null) => ItemOverride::Known(None),
        Some(v) => ItemOverride::Known(v.as_str().filter(|s| !s.is_empty()).map(Id::new)),
    }
}

/// The position with the hidden Pokemon (`side`, party index `party`) given the candidate's
/// set. A Mega keeps its forme's ability and its stone. Its HP keeps the same share of the
/// new max HP (full stays full). A candidate with Unburden whose item the record says is
/// gone (`ItemOverride::Known(None)`) carries Unburden's boost (`moves::take_item`), and one
/// without Unburden none (the position's volatile is the world's guess's).
pub fn with_candidate(
    reg: &Reg,
    pos: &Position,
    side: usize,
    party: usize,
    cand: &Candidate,
    item: ItemOverride,
) -> Result<Position, String> {
    let mut out = pos.clone();
    let shared = out
        .sides
        .get_mut(side)
        .and_then(|s| s.pokemon.get_mut(party))
        .ok_or_else(|| format!("no Pokemon at side {side} party {party}"))?;
    let mon = std::rc::Rc::make_mut(shared);
    let species = reg
        .species
        .get(mon.species.as_str())
        .ok_or_else(|| format!("unknown species {}", mon.species))?;
    if mon.transformed {
        return Err("transformed Pokemon cannot be scored".to_string());
    }
    let stats = reg.stats_from_sp(species, cand.nature.as_str(), &cand.sp)?;
    if !mon.is_mega {
        if !cand.ability.as_str().is_empty() {
            mon.ability = cand.ability;
        }
        match item {
            ItemOverride::Candidate => {
                mon.item = cand.item;
                mon.base_item = cand.item;
            }
            ItemOverride::Known(held) => mon.item = held,
        }
    } else if let ItemOverride::Known(held) = item {
        mon.item = held;
    }
    let lost = matches!(item, ItemOverride::Known(None));
    if mon.ability == "unburden" && mon.item.is_none() && lost {
        if !mon.has_volatile("unburden") {
            mon.volatiles.push(crate::position::Effect::new(Id::new("unburden")));
        }
    } else if mon.ability != "unburden" && mon.has_volatile("unburden") {
        mon.volatiles.retain(|v| v.id.as_str() != "unburden");
    }
    let new_max = stats[0];
    if !mon.fainted {
        mon.hp = if mon.hp >= mon.maxhp || mon.maxhp <= 0 {
            new_max
        } else {
            let cap = new_max.saturating_sub(1).max(1);
            ((mon.hp as f64 / mon.maxhp as f64 * new_max as f64).round() as i64).clamp(1, cap)
        };
    } else {
        mon.hp = 0;
    }
    mon.maxhp = new_max;
    mon.nature = cand.nature;
    mon.sp = Some(cand.sp);
    mon.stats_override = None;
    Ok(out)
}

fn slot_of(value: &Value, key: &str) -> Result<(usize, usize), String> {
    let pair = value
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("`{key}` is not [side, slot]"))?;
    let side = pair.first().and_then(Value::as_u64).ok_or_else(|| format!("`{key}` side"))? as usize;
    let slot = pair.get(1).and_then(Value::as_u64).ok_or_else(|| format!("`{key}` slot"))? as usize;
    if side > 1 {
        return Err(format!("`{key}` side {side}"));
    }
    Ok((side, slot))
}

fn battler_at(reg: &Reg, pos: &Position, at: (usize, usize)) -> Result<Battler, String> {
    let mon = pos
        .mon_at(at.0, at.1)
        .ok_or_else(|| format!("no active Pokemon at {at:?}"))?;
    if mon.fainted {
        return Err(format!("the Pokemon at {at:?} has fainted"));
    }
    Battler::from_pokemon(reg, mon)
}

fn move_known(reg: &Reg, value: &Value, key: &str) -> Result<Option<String>, String> {
    match value.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(id) if reg.moves.contains_key(id) => Ok(Some(id.to_string())),
        Some(id) => Err(format!("unknown move {id}")),
    }
}

/// The sort key's priority column for one fractional outcome, as `speed::sort_key` reads it.
fn priority_key(priority: i64, fractional: f64) -> i64 {
    ((priority as f64 + fractional) * 10.0).round() as i64
}

/// P(the first acts before the second), with both actions moves at the same `order`.
#[allow(clippy::too_many_arguments)]
fn order_probability(
    reg: &Reg,
    first: &Battler,
    second: &Battler,
    first_move: Option<&str>,
    second_move: Option<&str>,
    field: &FieldState,
    first_speed: i64,
    second_speed: i64,
) -> f64 {
    let trick_room = field.trick_room();
    let (p1, f1) = match first_move {
        Some(m) => (move_priority(reg, m, first, field), fractional_priority(reg, m, first)),
        None => (0, vec![(0.0, 1.0)]),
    };
    let (p2, f2) = match second_move {
        Some(m) => (move_priority(reg, m, second, field), fractional_priority(reg, m, second)),
        None => (0, vec![(0.0, 1.0)]),
    };
    let (s1, s2) = if trick_room { (-first_speed, -second_speed) } else { (first_speed, second_speed) };
    let mut total = 0.0;
    for (fa, pa) in &f1 {
        for (fb, pb) in &f2 {
            let ka = priority_key(p1, *fa);
            let kb = priority_key(p2, *fb);
            let won = if ka != kb {
                if ka > kb { 1.0 } else { 0.0 }
            } else if s1 != s2 {
                if s1 > s2 { 1.0 } else { 0.0 }
            } else {
                0.5
            };
            total += pa * pb * won;
        }
    }
    total
}

/// One order observation for one candidate position: (probability, first speed, second speed).
fn order_one(reg: &Reg, pos: &Position, obs: &Value) -> Result<(f64, i64, i64), String> {
    let first_at = slot_of(obs, "first")?;
    let second_at = slot_of(obs, "second")?;
    let first = battler_at(reg, pos, first_at)?;
    let second = battler_at(reg, pos, second_at)?;
    let field = field_state(pos);
    let s1 = effective_speed(&first, &field, &pos.sides[first_at.0].side_conditions);
    let s2 = effective_speed(&second, &field, &pos.sides[second_at.0].side_conditions);
    let m1 = move_known(reg, obs, "firstMove")?;
    let m2 = move_known(reg, obs, "secondMove")?;
    let p = order_probability(reg, &first, &second, m1.as_deref(), m2.as_deref(), &field, s1, s2);
    Ok((p, s1, s2))
}

/// The percentage the opponent sees (`hpdisplay.displayed_percent`): 0 only when fainted.
pub fn displayed_percent(hp: i64, maxhp: i64, floor_rule: bool) -> i64 {
    if maxhp <= 0 || hp <= 0 {
        return 0;
    }
    if floor_rule {
        let p = 100 * hp / maxhp;
        return if p == 0 { 1 } else { p };
    }
    let p = (100 * hp + maxhp - 1) / maxhp;
    if p == 100 && hp < maxhp { 99 } else { p }
}

/// The share of rolls (and of the before-band's HP values) that give what was seen.
fn hit_share(
    reg: &Reg,
    attacker: &Battler,
    defender: &Battler,
    move_id: &str,
    field: &FieldState,
    defender_side: usize,
    spread: bool,
    crit: bool,
    ctx: &crate::moveinfo::MoveContext,
    obs: &Value,
) -> Result<f64, String> {
    let roll = |def: &Battler| {
        let result = calculate(reg, attacker, def, move_id, field, defender_side, spread, crit, Some(ctx), None, false);
        effective_damage(&result.rolls, def)
    };
    let n = crate::battler::N_ROLLS as f64;
    if let Some(dealt) = obs.get("dealt").and_then(Value::as_i64) {
        let before = obs.get("hpBefore").and_then(Value::as_i64).unwrap_or(defender.hp);
        if before <= 0 {
            return Err("the defender had no HP before the hit".into());
        }
        let mut def = *defender;
        def.hp = before;
        let ko = obs.get("ko").and_then(Value::as_bool).unwrap_or(false);
        let hits = roll(&def)
            .iter()
            .filter(|d| if ko { **d >= before } else { **d == dealt })
            .count();
        return Ok(hits as f64 / n);
    }
    let before_pct = obs
        .get("pctBefore")
        .and_then(Value::as_i64)
        .ok_or_else(|| "a hit needs `dealt` or `pctBefore` / `pctAfter`".to_string())?;
    let after_pct = obs
        .get("pctAfter")
        .and_then(Value::as_i64)
        .ok_or_else(|| "a hit needs `pctAfter`".to_string())?;
    let floor_rule = obs.get("floor").and_then(Value::as_bool).unwrap_or(true);
    let maxhp = defender.maxhp;
    let band: Vec<i64> =
        (1..=maxhp).filter(|h| displayed_percent(*h, maxhp, floor_rule) == before_pct).collect();
    if band.is_empty() {
        return Err(format!("no HP of {maxhp} shows {before_pct}%"));
    }
    let mut hits = 0usize;
    for h in &band {
        let mut def = *defender;
        def.hp = *h;
        hits += roll(&def)
            .iter()
            .filter(|d| displayed_percent(h - **d, maxhp, floor_rule) == after_pct)
            .count();
    }
    Ok(hits as f64 / (n * band.len() as f64))
}

/// One hit observation for one candidate position: (probability, unmodelled notes).
fn hit_one(reg: &Reg, pos: &Position, obs: &Value) -> Result<(f64, Vec<String>), String> {
    let attacker_at = slot_of(obs, "attacker")?;
    let defender_at = slot_of(obs, "defender")?;
    let move_id = move_known(reg, obs, "move")?.ok_or_else(|| "a hit without a move".to_string())?;
    let mut attacker = battler_at(reg, pos, attacker_at)?;
    let defender = battler_at(reg, pos, defender_at)?;
    // Volatiles the turn gave the attacker before it moved (Helping Hand), by name.
    if let Some(list) = obs.get("attackerVolatiles").and_then(Value::as_array) {
        for name in list.iter().filter_map(Value::as_str) {
            attacker.volatiles.add(name);
        }
    }
    let field = field_state(pos);
    let ctx = crate::score::move_context(pos, attacker_at.0, attacker_at.1);
    let spread = obs.get("spread").and_then(Value::as_bool).unwrap_or(false);
    let probe = calculate(reg, &attacker, &defender, &move_id, &field, defender_at.0, spread, false, Some(&ctx), None, false);
    let notes = probe.unmodelled.clone();
    let share = |crit: bool| {
        hit_share(reg, &attacker, &defender, &move_id, &field, defender_at.0, spread, crit, &ctx, obs)
    };
    let p = match obs.get("crit").and_then(Value::as_bool) {
        Some(crit) => share(crit)?,
        None => {
            let chance = crit_probability(reg, &attacker, &defender, &move_id);
            if chance <= 0.0 {
                share(false)?
            } else if chance >= 1.0 {
                share(true)?
            } else {
                (1.0 - chance) * share(false)? + chance * share(true)?
            }
        }
    };
    Ok((p, notes))
}

/// `{"kind": "ctsLikelihood", "position", "unknown": [side, party], "candidates": [...],
/// "speed": [...], "damage": [...], "itemOverride"?}`.
///
/// Answers `speed` and `damage`, one row per observation with one probability per
/// candidate (null when the observation could not be read for that candidate), `errors`
/// (one per observation: the first reason it could not be read, else null), `speeds` (each
/// order observation's two Speeds per candidate) and `unmodelled` (what the calculator
/// named on each hit).
pub fn cts_likelihood(reg: &Reg, value: &Value) -> Value {
    let pos = crate::held::position(&value["position"]);
    if &*pos.format != reg.format_id.as_str() {
        return json!({ "invalid": format!("position is {} but the regulation is {}", pos.format, reg.format_id) });
    }
    let Some(unknown) = value.get("unknown").and_then(Value::as_array) else {
        return json!({ "invalid": "`ctsLikelihood` needs `unknown`: [side, party]" });
    };
    let side = unknown.first().and_then(Value::as_u64).unwrap_or(9) as usize;
    let party = unknown.get(1).and_then(Value::as_u64).unwrap_or(99) as usize;
    let candidates: Result<Vec<Candidate>, String> = value["candidates"]
        .as_array()
        .map(|list| list.iter().map(parse_candidate).collect())
        .unwrap_or_else(|| Ok(Vec::new()));
    let candidates = match candidates {
        Ok(c) => c,
        Err(reason) => return json!({ "invalid": reason }),
    };
    let item = item_override(value);
    let positions: Vec<Result<Position, String>> =
        candidates.iter().map(|c| with_candidate(reg, &pos, side, party, c, item)).collect();
    let empty = Vec::new();
    let speed_obs = value["speed"].as_array().unwrap_or(&empty);
    let damage_obs = value["damage"].as_array().unwrap_or(&empty);

    let mut errors: Vec<Value> = Vec::new();
    let mut speed_rows: Vec<Value> = Vec::new();
    let mut speeds: Vec<Value> = Vec::new();
    for obs in speed_obs {
        let mut row = Vec::with_capacity(positions.len());
        let mut pair = Vec::with_capacity(positions.len());
        let mut error: Option<String> = None;
        for one in &positions {
            match one.as_ref().map_err(Clone::clone).and_then(|p| order_one(reg, p, obs)) {
                Ok((p, s1, s2)) => {
                    row.push(json!(p));
                    pair.push(json!([s1, s2]));
                }
                Err(reason) => {
                    error.get_or_insert(reason);
                    row.push(Value::Null);
                    pair.push(Value::Null);
                }
            }
        }
        errors.push(error.map_or(Value::Null, Value::from));
        speed_rows.push(Value::Array(row));
        speeds.push(Value::Array(pair));
    }
    let mut damage_rows: Vec<Value> = Vec::new();
    let mut unmodelled: Vec<Value> = Vec::new();
    for obs in damage_obs {
        let mut row = Vec::with_capacity(positions.len());
        let mut named: Vec<String> = Vec::new();
        let mut error: Option<String> = None;
        for one in &positions {
            match one.as_ref().map_err(Clone::clone).and_then(|p| hit_one(reg, p, obs)) {
                Ok((p, notes)) => {
                    row.push(json!(p));
                    for note in notes {
                        if !named.contains(&note) {
                            named.push(note);
                        }
                    }
                }
                Err(reason) => {
                    error.get_or_insert(reason);
                    row.push(Value::Null);
                }
            }
        }
        errors.push(error.map_or(Value::Null, Value::from));
        damage_rows.push(Value::Array(row));
        unmodelled.push(json!(named));
    }
    json!({
        "kind": "ctsLikelihood",
        "speed": speed_rows,
        "damage": damage_rows,
        "errors": errors,
        "speeds": speeds,
        "unmodelled": unmodelled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reg() -> Reg {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../configs/regulations/gen9championsvgc2026regmd.json"
        );
        Reg::load(path).expect("the committed M-D regulation dump")
    }

    fn mon(species: &str, ability: &str, item: Option<&str>, nature: &str, sp: [i64; 6], moves: &[&str]) -> Value {
        json!({
            "species": species, "ability": ability, "item": item, "nature": nature,
            "sp": {"hp": sp[0], "atk": sp[1], "def": sp[2], "spa": sp[3], "spd": sp[4], "spe": sp[5]},
            "moves": moves.iter().map(|m| json!({"id": m, "pp": 8, "maxpp": 8})).collect::<Vec<_>>(),
            "hp": 1, "maxhp": 1, "level": 50,
        })
    }

    /// Two vs two, every max HP fixed from its own set and everyone at full HP.
    fn position(reg: &Reg, ours: Vec<Value>, theirs: Vec<Value>, pseudo: &[&str]) -> Value {
        let fix = |mut m: Value| {
            let species = &reg.species[m["species"].as_str().unwrap()];
            let sp = read_sp(&m["sp"]).unwrap();
            let max = reg.stats_from_sp(species, m["nature"].as_str().unwrap(), &sp).unwrap()[0];
            m["hp"] = json!(max);
            m["maxhp"] = json!(max);
            m
        };
        json!({
            "format": reg.format_id.as_str(),
            "turn": 2,
            "field": {"weather": null, "terrain": null,
                      "pseudoWeather": pseudo.iter().map(|p| json!({"id": p})).collect::<Vec<_>>()},
            "sides": [
                {"id": "p1", "active": [0, 1], "pokemon": ours.into_iter().map(fix).collect::<Vec<_>>()},
                {"id": "p2", "active": [0, 1], "pokemon": theirs.into_iter().map(fix).collect::<Vec<_>>()},
            ],
        })
    }

    fn cand(item: Option<&str>, ability: &str, nature: &str, sp: [i64; 6]) -> Value {
        json!({"item": item, "ability": ability, "nature": nature, "sp": sp})
    }

    fn row(answer: &Value, key: &str, index: usize) -> Vec<f64> {
        answer[key][index].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    }

    fn rilla_vs_tatsugiri(reg: &Reg, pseudo: &[&str]) -> Value {
        position(
            reg,
            vec![
                mon("garchomp", "roughskin", Some("lifeorb"), "Jolly", [2, 32, 0, 0, 0, 32], &["earthquake"]),
                mon("incineroar", "intimidate", Some("sitrusberry"), "Careful", [32, 0, 2, 0, 32, 0], &["fakeout"]),
            ],
            vec![
                mon("tatsugiri", "commander", Some("focussash"), "Timid", [2, 0, 0, 32, 0, 32], &["dracometeor"]),
                mon("rillaboom", "grassysurge", Some("miracleseed"), "Adamant", [32, 32, 0, 0, 2, 0], &["woodhammer"]),
            ],
            pseudo,
        )
    }

    /// A Scarf or a Speed nature changes who outspeeds; Trick Room turns the answer round.
    #[test]
    fn order_reads_speed_through_the_engine() {
        let reg = reg();
        let request = |pseudo: &[&str], first: [usize; 2], second: [usize; 2]| {
            json!({
                "kind": "ctsLikelihood",
                "position": rilla_vs_tatsugiri(&reg, pseudo),
                "unknown": [1, 1],
                "candidates": [
                    cand(Some("miracleseed"), "grassysurge", "Adamant", [32, 32, 0, 0, 2, 0]),
                    cand(Some("choicescarf"), "grassysurge", "Jolly", [2, 32, 0, 0, 0, 32]),
                ],
                "speed": [{"first": first, "second": second, "firstMove": "woodhammer", "secondMove": "earthquake"}],
                "damage": [],
            })
        };
        // Rillaboom (side 1 slot 1) moved before Garchomp (side 0 slot 0).
        let answer = cts_likelihood(&reg, &request(&[], [1, 1], [0, 0]));
        assert_eq!(row(&answer, "speed", 0), vec![0.0, 1.0], "{answer}");
        let answer = cts_likelihood(&reg, &request(&["trickroom"], [1, 1], [0, 0]));
        assert_eq!(row(&answer, "speed", 0), vec![1.0, 0.0], "{answer}");
    }

    /// Grassy Glide in Grassy Terrain is +1: the order says nothing of Speed then, and the
    /// probability is 1 for every candidate.
    #[test]
    fn priority_decides_before_speed() {
        let reg = reg();
        let mut pos = rilla_vs_tatsugiri(&reg, &[]);
        pos["field"]["terrain"] = json!("grassyterrain");
        let answer = cts_likelihood(
            &reg,
            &json!({
                "position": pos, "unknown": [1, 1],
                "candidates": [cand(Some("miracleseed"), "grassysurge", "Adamant", [32, 32, 0, 0, 2, 0])],
                "speed": [{"first": [1, 1], "second": [0, 0], "firstMove": "grassyglide", "secondMove": "earthquake"}],
            }),
        );
        assert_eq!(row(&answer, "speed", 0), vec![1.0], "{answer}");
    }

    /// Exact damage taken by a known Pokemon: the attacker's Band raises the rolls, so a
    /// number only the Band reaches is explained by the Band candidate alone.
    #[test]
    fn a_hit_on_a_known_pokemon_reads_the_attackers_item() {
        let reg = reg();
        let pos = rilla_vs_tatsugiri(&reg, &[]);
        let plain = cand(Some("miracleseed"), "grassysurge", "Adamant", [32, 32, 0, 0, 2, 0]);
        let band = cand(Some("choiceband"), "grassysurge", "Adamant", [32, 32, 0, 0, 2, 0]);
        // Ask the engine for the Band's top roll on Incineroar via a probe: the share that
        // matches its own maximum is positive for the Band and zero for the Miracle Seed.
        let parsed = crate::held::position(&pos);
        let band_pos = with_candidate(&reg, &parsed, 1, 1, &parse_candidate(&band).unwrap(), ItemOverride::Candidate).unwrap();
        let att = battler_at(&reg, &band_pos, (1, 1)).unwrap();
        let def = battler_at(&reg, &band_pos, (0, 1)).unwrap();
        let ctx = crate::score::move_context(&band_pos, 1, 1);
        let field = field_state(&band_pos);
        let top = calculate(&reg, &att, &def, "woodhammer", &field, 0, false, false, Some(&ctx), None, false).rolls[15];
        let answer = cts_likelihood(
            &reg,
            &json!({
                "position": pos, "unknown": [1, 1], "candidates": [plain, band],
                "damage": [{"attacker": [1, 1], "defender": [0, 1], "move": "woodhammer", "dealt": top, "crit": false}],
            }),
        );
        let got = row(&answer, "damage", 0);
        assert_eq!(got[0], 0.0, "{answer}");
        assert!(got[1] > 0.0, "{answer}");
    }

    /// A displayed per cent on the hidden defender: an Assault Vest takes less, and Focus
    /// Sash at full HP caps a would-be KO at 1 HP (shown as 1%).
    #[test]
    fn a_hit_on_the_hidden_pokemon_reads_its_bulk_and_sash() {
        let reg = reg();
        let pos = rilla_vs_tatsugiri(&reg, &[]);
        let sash = cand(Some("focussash"), "commander", "Timid", [2, 0, 0, 32, 0, 32]);
        let scarf = cand(Some("choicescarf"), "commander", "Timid", [2, 0, 0, 32, 0, 32]);
        let answer = cts_likelihood(
            &reg,
            &json!({
                "position": pos, "unknown": [1, 0], "candidates": [sash, scarf],
                "damage": [
                    {"attacker": [0, 0], "defender": [1, 0], "move": "earthquake", "spread": false,
                     "pctBefore": 100, "pctAfter": 1, "crit": false},
                    {"attacker": [0, 0], "defender": [1, 0], "move": "earthquake", "spread": false,
                     "pctBefore": 100, "pctAfter": 0, "crit": false},
                ],
            }),
        );
        let survived = row(&answer, "damage", 0);
        let fainted = row(&answer, "damage", 1);
        assert!(survived[0] > 0.9 && survived[1] == 0.0, "{answer}");
        assert!(fainted[0] == 0.0 && fainted[1] > 0.9, "{answer}");
    }

    /// Unburden doubles Speed once the record says the item is gone: the order an Unburden
    /// Sneasler that lost its White Herb won is explained by the Unburden candidate alone,
    /// and with its item still held (the candidate's own) by neither.
    #[test]
    fn unburden_reads_an_item_the_record_says_is_gone() {
        let reg = reg();
        let pos = position(
            &reg,
            vec![
                mon("garchomp", "roughskin", Some("choicescarf"), "Jolly", [2, 32, 0, 0, 0, 32], &["earthquake"]),
                mon("incineroar", "intimidate", Some("sitrusberry"), "Careful", [32, 0, 2, 0, 32, 0], &["fakeout"]),
            ],
            vec![
                mon("sneasler", "poisontouch", Some("whiteherb"), "Adamant", [2, 32, 0, 0, 0, 32], &["direclaw"]),
                mon("rillaboom", "grassysurge", Some("miracleseed"), "Adamant", [32, 32, 0, 0, 2, 0], &["woodhammer"]),
            ],
            &[],
        );
        let request = |over: Option<Value>| {
            let mut r = json!({
                "position": pos, "unknown": [1, 0],
                "candidates": [
                    cand(Some("whiteherb"), "unburden", "Adamant", [2, 32, 0, 0, 0, 32]),
                    cand(Some("whiteherb"), "poisontouch", "Adamant", [2, 32, 0, 0, 0, 32]),
                ],
                "speed": [{"first": [1, 0], "second": [0, 0], "firstMove": "direclaw", "secondMove": "earthquake"}],
            });
            if let Some(v) = over {
                r["itemOverride"] = v;
            }
            r
        };
        let gone = cts_likelihood(&reg, &request(Some(Value::Null)));
        assert_eq!(row(&gone, "speed", 0), vec![1.0, 0.0], "{gone}");
        let held = cts_likelihood(&reg, &request(None));
        assert_eq!(row(&held, "speed", 0), vec![0.0, 0.0], "{held}");
    }

    #[test]
    fn the_floor_display_matches_hpdisplay() {
        assert_eq!(displayed_percent(1, 200, true), 1);
        assert_eq!(displayed_percent(199, 200, true), 99);
        assert_eq!(displayed_percent(200, 200, true), 100);
        assert_eq!(displayed_percent(0, 200, true), 0);
        assert_eq!(displayed_percent(199, 200, false), 99);
        assert_eq!(displayed_percent(1, 200, false), 1);
    }
}
