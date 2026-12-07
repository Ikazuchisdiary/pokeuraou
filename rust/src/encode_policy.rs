//! Phase D-1: the M-SM policy views (`tools/encode_sm_policy.py`) built in the same pass
//! `encode-games` reads the records in, and written as one memory-mappable file.
//!
//! Per full search's move decision with a `policyTarget` (the Python's rules, which this is
//! held to bit for bit, `tests/test_encode_vpq.py`):
//!
//! - each side's menu is the legal actions (`actions.side_actions`, `legal::side_actions`)
//!   its `choices` texts name, in that order; with `full_legal` every other legal action
//!   follows as a zero-strategy row whose regret is `unsearched_regret`;
//! - the menu's `qhead.encode_actions` codes (int16), and with `properties` the port's 34
//!   `qfeatures` per action (zeros on both sides where the port refuses the position);
//! - the strategies, regrets and values read from their text (Python's `float`);
//! - the position's encoder rows, copied from the value rows the same pass encodes.
//!
//! The file (`.vpqp`): the magic `PKVPQPOL`, a little-endian u64 header length, the header
//! (UTF-8 JSON: `format`, `version`, `arrays` with each one's dtype, shape and byte offset
//! from the data start, and `meta`), then the arrays, each starting on a 64-byte boundary
//! counted from the data start, which is the header's end rounded up to 64.
//! `pokeuraou.policy_file` reads it with `numpy.memmap`.

use crate::encode::{Encoded, Encoder, VOLATILES};
use crate::legal::{self, SideAct};
use crate::position::Position;
use crate::reg::Reg;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;

pub const MAGIC: &[u8; 8] = b"PKVPQPOL";
pub const VERSION: u64 = 1;
const FEATURES: usize = crate::qfeatures::WIDTH;

/// What the policy views are built with (`encode_sm_policy.py`'s flags).
#[derive(Clone, Copy)]
pub struct Options {
    pub properties: bool,
    pub full_legal: bool,
    pub unsearched_regret: f64,
}

#[derive(Deserialize)]
struct SideTarget<'a> {
    choices: Vec<String>,
    #[serde(borrow)]
    strategy: Vec<&'a RawValue>,
    #[serde(borrow)]
    regret: Vec<&'a RawValue>,
    #[serde(borrow)]
    value: &'a RawValue,
}

#[derive(Deserialize)]
struct Target<'a> {
    #[serde(borrow)]
    side0: SideTarget<'a>,
    #[serde(borrow)]
    side1: SideTarget<'a>,
    #[serde(default)]
    shared: Option<Value>,
}

/// Counts keyed by a string, listed in the order first met.
#[derive(Default)]
pub struct OrderedCounts {
    index: HashMap<String, usize>,
    pub items: Vec<(String, u64)>,
}

impl OrderedCounts {
    pub fn add(&mut self, key: &str, count: u64) {
        match self.index.get(key) {
            Some(&at) => self.items[at].1 += count,
            None => {
                self.index.insert(key.to_string(), self.items.len());
                self.items.push((key.to_string(), count));
            }
        }
    }
}

/// One file's views, with game numbers and value rows local to the file.
#[derive(Default)]
pub struct PolicyPart {
    pub views: usize,
    pub full_moves: usize,
    pub refused: usize,
    pub shared_count: usize,
    species: Vec<i32>,
    ability: Vec<i32>,
    item: Vec<i32>,
    moves: Vec<i32>,
    mon: Vec<f32>,
    mask: Vec<f32>,
    side: Vec<f32>,
    field: Vec<f32>,
    acts: [Vec<i16>; 2],
    feats: [Vec<f32>; 2],
    strategy: [Vec<f64>; 2],
    regret: [Vec<f64>; 2],
    counts: [Vec<i32>; 2],
    value: [Vec<f64>; 2],
    shared: Vec<u8>,
    game: Vec<i64>,
    turn: Vec<i16>,
    row: Vec<i64>,
    pub unknown: OrderedCounts,
}

/// One view waiting for its game's position rows: its decision's index in the game.
pub struct Pending {
    decision: usize,
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn number(raw: &RawValue, what: &str, at: &str) -> Result<f64, String> {
    raw.get().trim().parse::<f64>().map_err(|_| format!("{at}: {what} is {} and not a number", raw.get()))
}

/// `encode_sm_policy.menu_actions`: the legal actions the texts name, in their order, then
/// (with `full_legal`) every legal action whose text is not among them. The Python's dict keeps
/// the last action of a text, and its "remaining" test is against the texts alone.
fn menu(reg: &Reg, pos: &Position, side: usize, choices: &[String], full_legal: bool, at: &str) -> Result<Vec<SideAct>, String> {
    let legal_list = legal::side_actions(reg, pos, side);
    let texts: Vec<String> = legal_list.iter().map(legal::choice).collect();
    let mut by_text: HashMap<&str, usize> = HashMap::with_capacity(texts.len());
    for (i, t) in texts.iter().enumerate() {
        by_text.insert(t.as_str(), i);
    }
    let missing: Vec<&String> = choices.iter().filter(|c| !by_text.contains_key(c.as_str())).collect();
    if !missing.is_empty() {
        return Err(format!("{at}: side {side}'s menu names actions that are not legal: {missing:?}"));
    }
    let mut out: Vec<SideAct> = choices.iter().map(|c| legal_list[by_text[c.as_str()]].clone()).collect();
    if full_legal {
        let seen: std::collections::HashSet<&str> = choices.iter().map(String::as_str).collect();
        for (a, t) in legal_list.iter().zip(&texts) {
            if !seen.contains(t.as_str()) {
                out.push(a.clone());
            }
        }
    }
    Ok(out)
}

/// The unknown volatiles of `pos` in the order `encode_mon` meets them (`encode-games`' walk).
pub fn walk_unknown(pos: &Position, mons_per_side: usize, into: &mut OrderedCounts) {
    for one_side in &pos.sides {
        for mon in one_side.pokemon.iter().take(mons_per_side) {
            for volatile in &mon.volatiles {
                if !VOLATILES.contains(&volatile.id.as_str()) {
                    into.add(volatile.id.as_str(), 1);
                }
            }
            for vid in &mon.unmodelled_volatiles {
                into.add(vid.as_str(), 1);
            }
        }
    }
}

impl PolicyPart {
    /// One decision. `full` is `bool(decision.get("fullSearch", False))`; a full search's move
    /// with a target becomes a view (its position rows come with `finish_game`).
    #[allow(clippy::too_many_arguments)]
    pub fn decision(
        &mut self,
        reg: &Reg,
        encoder: &Encoder,
        options: Options,
        pos: &Position,
        is_move: bool,
        full: bool,
        target: Option<&RawValue>,
        turn: i16,
        game: i64,
        row: i64,
        decision: usize,
        at: &str,
        pending: &mut Vec<Pending>,
    ) -> Result<(), String> {
        if !is_move || !full {
            return Ok(());
        }
        self.full_moves += 1;
        let Some(raw) = target else { return Ok(()) };
        if raw.get().trim() == "null" {
            return Ok(());
        }
        let target: Target = serde_json::from_str(raw.get()).map_err(|e| format!("{at}: policyTarget: {e}"))?;
        let mut menus: Vec<Vec<SideAct>> = Vec::with_capacity(2);
        for (side, one) in [&target.side0, &target.side1].into_iter().enumerate() {
            let actions = menu(reg, pos, side, &one.choices, options.full_legal, at)?;
            let searched = one.choices.len();
            if one.strategy.len() != searched || one.regret.len() != searched {
                return Err(format!("{at}: side {side}'s strategy / regret do not match its menu"));
            }
            for raw in &one.strategy {
                self.strategy[side].push(number(raw, "strategy", at)?);
            }
            for raw in &one.regret {
                self.regret[side].push(number(raw, "regret", at)?);
            }
            for _ in searched..actions.len() {
                self.strategy[side].push(0.0);
                self.regret[side].push(options.unsearched_regret);
            }
            let codes = legal::encode_actions(&encoder.vocab, pos, side, &actions).map_err(|e| format!("{at}: {e}"))?;
            // numpy's `astype(np.int16)`: the low 16 bits.
            self.acts[side].extend(codes.iter().map(|c| *c as i16));
            self.value[side].push(number(one.value, "value", at)?);
            self.counts[side].push(actions.len() as i32);
            menus.push(actions);
        }
        if options.properties {
            // `qhead.port_features` through the node: the regulation's format first (an error,
            // not a refusal), then side 0's and side 1's rows; a refusal zeroes both sides.
            if &*pos.format != reg.format_id.as_str() {
                return Err(format!("{at}: position is {} but the regulation is {}", pos.format, reg.format_id));
            }
            let mut rows: Vec<Vec<[f64; FEATURES]>> = Vec::with_capacity(2);
            for (side, actions) in menus.iter().enumerate() {
                let candidates: Vec<Vec<crate::resolve::SlotAction>> =
                    actions.iter().map(|a| a.iter().map(legal::Act::slot_action).collect()).collect();
                match crate::qfeatures::side_features(reg, pos, side, &candidates) {
                    Ok(got) => rows.push(got),
                    Err(_) => {
                        rows.clear();
                        break;
                    }
                }
            }
            if rows.len() != 2 {
                self.refused += 1;
                rows = vec![vec![[0.0; FEATURES]; menus[0].len()], vec![[0.0; FEATURES]; menus[1].len()]];
            }
            for (side, one) in rows.iter().enumerate() {
                self.feats[side].extend(one.iter().flatten().map(|v| *v as f32));
            }
        }
        let shared = target.shared.as_ref().is_some_and(truthy);
        self.shared.push(u8::from(shared));
        self.shared_count += usize::from(shared);
        self.game.push(game);
        self.turn.push(turn);
        self.row.push(row);
        self.views += 1;
        walk_unknown(pos, encoder.widths.mons_per_side, &mut self.unknown);
        pending.push(Pending { decision });
        Ok(())
    }

    /// The game's views get their position rows from the game's encoding.
    pub fn finish_game(&mut self, encoder: &Encoder, encoded: &Encoded, pending: &mut Vec<Pending>) {
        let w = &encoder.widths;
        let m = w.mons_per_side;
        for p in pending.drain(..) {
            let d = p.decision;
            let ids = 2 * m;
            self.species.extend_from_slice(&encoded.species[d * ids..(d + 1) * ids]);
            self.ability.extend_from_slice(&encoded.ability[d * ids..(d + 1) * ids]);
            self.item.extend_from_slice(&encoded.item[d * ids..(d + 1) * ids]);
            self.moves.extend_from_slice(&encoded.moves[d * ids * 4..(d + 1) * ids * 4]);
            self.mon.extend_from_slice(&encoded.mon[d * ids * w.mon..(d + 1) * ids * w.mon]);
            self.mask.extend_from_slice(&encoded.mask[d * ids..(d + 1) * ids]);
            self.side.extend_from_slice(&encoded.side[d * 2 * w.side..(d + 1) * 2 * w.side]);
            self.field.extend_from_slice(&encoded.field[d * w.field..(d + 1) * w.field]);
        }
    }
}

fn align(offset: usize) -> usize {
    (offset + 63) & !63
}

/// One array of the file: name, dtype, shape, bytes per element, and its writer over the parts.
struct Column<'a> {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<usize>,
    size: usize,
    write: Box<dyn Fn(&mut dyn Write) -> std::io::Result<()> + 'a>,
}

fn le_all<T: Copy, const N: usize>(out: &mut dyn Write, values: &[T], bytes: fn(T) -> [u8; N]) -> std::io::Result<()> {
    let mut buffer = Vec::with_capacity(values.len().min(1 << 16) * N);
    for chunk in values.chunks(1 << 16) {
        buffer.clear();
        for value in chunk {
            buffer.extend_from_slice(&bytes(*value));
        }
        out.write_all(&buffer)?;
    }
    Ok(())
}

fn wide(value: i32) -> [u8; 8] {
    i64::from(value).to_le_bytes()
}

/// Write the parts joined (game numbers offset by `game_offsets`, value rows by `row_offsets`)
/// to `path` (through `path.tmp`, renamed when complete). `meta` is the caller's object, to
/// which the counts are added.
pub fn write(
    path: &str,
    parts: &[&PolicyPart],
    game_offsets: &[i64],
    row_offsets: &[i64],
    widths: &crate::encode::Widths,
    options: Options,
    mut meta: serde_json::Map<String, Value>,
) -> std::io::Result<()> {
    let n: usize = parts.iter().map(|p| p.views).sum();
    let totals = [0usize, 1].map(|s| parts.iter().map(|p| p.acts[s].len() / (legal::SLOTS * legal::ACTION_FIELDS)).sum::<usize>());
    let m = widths.mons_per_side;
    let mut columns: Vec<Column> = Vec::new();
    macro_rules! column {
        ($name:expr, $dtype:expr, $shape:expr, $size:expr, $field:ident, $conv:expr) => {
            columns.push(Column {
                name: $name,
                dtype: $dtype,
                shape: $shape,
                size: $size,
                write: Box::new(move |out: &mut dyn Write| {
                    for p in parts {
                        le_all(out, &p.$field, $conv)?;
                    }
                    Ok(())
                }),
            });
        };
    }
    column!("species", "<i8", vec![n, 2, m], 8, species, wide);
    column!("ability", "<i8", vec![n, 2, m], 8, ability, wide);
    column!("item", "<i8", vec![n, 2, m], 8, item, wide);
    column!("moves", "<i8", vec![n, 2, m, 4], 8, moves, wide);
    column!("mon", "<f4", vec![n, 2, m, widths.mon], 4, mon, f32::to_le_bytes);
    column!("mask", "<f4", vec![n, 2, m], 4, mask, f32::to_le_bytes);
    column!("side", "<f4", vec![n, 2, widths.side], 4, side, f32::to_le_bytes);
    column!("field", "<f4", vec![n, widths.field], 4, field, f32::to_le_bytes);
    for (s, (acts, feats, strat, regret, count, value)) in [
        ("acts0", "feats0", "x", "r0", "n0", "v0"),
        ("acts1", "feats1", "y", "r1", "n1", "v1"),
    ]
    .into_iter()
    .enumerate()
    {
        columns.push(Column {
            name: acts,
            dtype: "<i2",
            shape: vec![totals[s], legal::SLOTS, legal::ACTION_FIELDS],
            size: 2,
            write: Box::new(move |out: &mut dyn Write| {
                for p in parts {
                    le_all(out, &p.acts[s], i16::to_le_bytes)?;
                }
                Ok(())
            }),
        });
        if options.properties {
            columns.push(Column {
                name: feats,
                dtype: "<f4",
                shape: vec![totals[s], FEATURES],
                size: 4,
                write: Box::new(move |out: &mut dyn Write| {
                    for p in parts {
                        le_all(out, &p.feats[s], f32::to_le_bytes)?;
                    }
                    Ok(())
                }),
            });
        }
        for (name, pick) in [(strat, 0usize), (regret, 1usize)] {
            columns.push(Column {
                name,
                dtype: "<f8",
                shape: vec![totals[s]],
                size: 8,
                write: Box::new(move |out: &mut dyn Write| {
                    for p in parts {
                        let values = if pick == 0 { &p.strategy[s] } else { &p.regret[s] };
                        le_all(out, values, f64::to_le_bytes)?;
                    }
                    Ok(())
                }),
            });
        }
        columns.push(Column {
            name: count,
            dtype: "<i4",
            shape: vec![n],
            size: 4,
            write: Box::new(move |out: &mut dyn Write| {
                for p in parts {
                    le_all(out, &p.counts[s], i32::to_le_bytes)?;
                }
                Ok(())
            }),
        });
        columns.push(Column {
            name: value,
            dtype: "<f8",
            shape: vec![n],
            size: 8,
            write: Box::new(move |out: &mut dyn Write| {
                for p in parts {
                    le_all(out, &p.value[s], f64::to_le_bytes)?;
                }
                Ok(())
            }),
        });
    }
    column!("shared", "|b1", vec![n], 1, shared, u8::to_le_bytes);
    columns.push(Column {
        name: "game_id",
        dtype: "<i8",
        shape: vec![n],
        size: 8,
        write: Box::new(move |out: &mut dyn Write| {
            for (p, offset) in parts.iter().zip(game_offsets) {
                let shifted: Vec<i64> = p.game.iter().map(|g| g + offset).collect();
                le_all(out, &shifted, i64::to_le_bytes)?;
            }
            Ok(())
        }),
    });
    column!("turn", "<i2", vec![n], 2, turn, i16::to_le_bytes);
    columns.push(Column {
        name: "value_row",
        dtype: "<i8",
        shape: vec![n],
        size: 8,
        write: Box::new(move |out: &mut dyn Write| {
            for (p, offset) in parts.iter().zip(row_offsets) {
                let shifted: Vec<i64> = p.row.iter().map(|r| r + offset).collect();
                le_all(out, &shifted, i64::to_le_bytes)?;
            }
            Ok(())
        }),
    });

    let mut unknown = OrderedCounts::default();
    for p in parts {
        for (k, c) in &p.unknown.items {
            unknown.add(k, *c);
        }
    }
    let shared: usize = parts.iter().map(|p| p.shared_count).sum();
    meta.insert("views".into(), json!(n));
    meta.insert("fullSearchMoves".into(), json!(parts.iter().map(|p| p.full_moves).sum::<usize>()));
    meta.insert("shared".into(), json!(shared));
    meta.insert("featuresRefused".into(), json!(parts.iter().map(|p| p.refused).sum::<usize>()));
    meta.insert(
        "unknown_volatiles".into(),
        Value::Object(unknown.items.iter().map(|(k, c)| (k.clone(), json!(c))).collect()),
    );
    meta.insert("fullLegal".into(), json!(options.full_legal));
    meta.insert(
        "unsearchedRegret".into(),
        if options.full_legal { json!(options.unsearched_regret) } else { Value::Null },
    );
    meta.insert("properties".into(), json!(options.properties));
    meta.insert("rows".into(), json!(totals));

    let mut offset = 0usize;
    let mut listed = Vec::with_capacity(columns.len());
    let mut offsets = Vec::with_capacity(columns.len());
    for c in &columns {
        offset = align(offset);
        offsets.push(offset);
        let bytes = c.shape.iter().product::<usize>() * c.size;
        listed.push(json!({ "name": c.name, "dtype": c.dtype, "shape": c.shape, "offset": offset, "bytes": bytes }));
        offset += bytes;
    }
    let header = json!({
        "format": "pokeuraou-vpq-policy",
        "version": VERSION,
        "arrays": listed,
        "meta": Value::Object(meta),
    })
    .to_string();
    let data_start = align(16 + header.len());

    let tmp = format!("{path}.tmp");
    let res: std::io::Result<()> = (|| {
        let file = std::fs::File::create(&tmp)?;
        let mut out = std::io::BufWriter::with_capacity(1 << 22, file);
        out.write_all(MAGIC)?;
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(header.as_bytes())?;
        out.write_all(&vec![0u8; data_start - 16 - header.len()])?;
        let mut at = 0usize;
        for (c, start) in columns.iter().zip(&offsets) {
            out.write_all(&vec![0u8; start - at])?;
            let expected = c.shape.iter().product::<usize>() * c.size;
            (c.write)(&mut out)?;
            out.flush()?;
            let pos = std::io::Seek::stream_position(&mut out)? as usize;
            let want_pos = data_start + start + expected;
            if pos != want_pos {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("policy column {} wrote to byte {pos}, expected {want_pos}", c.name),
                ));
            }
            at = start + expected;
        }
        out.flush()?;
        let file = out.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}
