//! Unit tests of the encoder's copied rows (IKA-472).
//!
//! `encode_positions_with` writes a Pokemon row once a call and copies it to every later row of
//! the same `Rc` or of an equal Pokemon. A copy must give the arrays and the unknown-volatile
//! counts that writing every row gives; the reference here is each position encoded in a call of
//! its own, where nothing can be copied from another position.
//!
//!     cargo test --release --manifest-path rust/Cargo.toml

use super::*;
use crate::id::Id;
use crate::position::Effect;
use std::rc::Rc;

fn reg() -> Reg {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../configs/regulations/gen9championsvgc2026regmc.json"
    );
    Reg::load(path).expect("the committed M-C regulation dump")
}

/// A leaf of a recorded fill (`encode-dump`, IKA-472).
fn leaf() -> Position {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/ika472-leaf.json");
    let text = std::fs::read_to_string(path).expect("the recorded leaf");
    Position::from_json(&serde_json::from_str(&text).expect("the recorded leaf's JSON"))
}

/// The leaf with its first Pokemon of side 0 given a volatile the encoder does not know.
fn with_unknown() -> Position {
    let mut pos = leaf();
    let mon = Rc::make_mut(&mut pos.sides[0].pokemon[0]);
    mon.volatiles.push(Effect::new(Id::new("ika472unknown")));
    pos
}

/// Each position in a call of its own, the arrays laid end to end and the counts added.
fn one_by_one(encoder: &Encoder, positions: &[&Position]) -> Encoded {
    let mut out = Encoded::default();
    for pos in positions {
        let one = encoder.encode_positions_with(&[pos], EncodeRules::default());
        out.species.extend(one.species);
        out.ability.extend(one.ability);
        out.item.extend(one.item);
        out.moves.extend(one.moves);
        out.mon.extend(one.mon);
        out.mask.extend(one.mask);
        out.side.extend(one.side);
        out.field.extend(one.field);
        for (name, count) in one.unknown_volatiles {
            *out.unknown_volatiles.entry(name).or_insert(0) += count;
        }
    }
    out
}

fn assert_same(got: &Encoded, want: &Encoded) {
    assert_eq!(got.species, want.species);
    assert_eq!(got.ability, want.ability);
    assert_eq!(got.item, want.item);
    assert_eq!(got.moves, want.moves);
    assert_eq!(got.mask, want.mask);
    assert_eq!(got.side, want.side);
    assert_eq!(got.field, want.field);
    assert_eq!(got.mon.len(), want.mon.len());
    for (k, (a, b)) in got.mon.iter().zip(&want.mon).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "mon[{k}]");
    }
    assert_eq!(got.unknown_volatiles, want.unknown_volatiles);
}

/// The same `Rc` twice (a clone shares its Pokemon) and an equal Pokemon from a second read,
/// with one Pokemon that counts an unknown volatile: its row is written, and counted, each time.
#[test]
fn copied_rows_match_rows_written_one_by_one() {
    let reg = reg();
    let encoder = Encoder::new(&reg);
    let first = with_unknown();
    let shared = first.clone();
    let reread = with_unknown();
    let positions = [&first, &shared, &reread];
    let together = encoder.encode_positions_with(&positions, EncodeRules::default());
    let [by_address, by_content, written] = encoder.row_counts();
    // Every Pokemon of the clone is the first's `Rc`; every Pokemon of the second read is an
    // equal Pokemon of another `Rc`. The one with the unknown volatile is written all three times.
    let rows = positions.len() * 2 * encoder.widths.mons_per_side;
    assert!(by_address > 0 && by_content > 0, "the copies did not run: {by_address} {by_content}");
    assert_eq!(by_address + by_content + written, rows);
    assert_eq!(together.unknown_volatiles.get("ika472unknown"), Some(&3));
    assert_same(&together, &one_by_one(&Encoder::new(&reg), &positions));
}

/// Revision 1 of the rule reads the side's `mega_capable_slots`, so it copies nothing.
#[test]
fn revision_one_copies_no_row() {
    let reg = reg();
    let encoder = Encoder::new(&reg);
    let first = leaf();
    let shared = first.clone();
    let rules = EncodeRules { mega_from_slots: true };
    let together = encoder.encode_positions_with(&[&first, &shared], rules);
    let [by_address, by_content, written] = encoder.row_counts();
    assert_eq!((by_address, by_content), (0, 0));
    assert_eq!(written, 2 * 2 * encoder.widths.mons_per_side);
    let alone = encoder.encode_positions_with(&[&first], rules);
    assert_eq!(together.mon[..alone.mon.len()], alone.mon[..]);
    assert_eq!(together.mon[alone.mon.len()..], alone.mon[..]);
}
