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

/// Leaves of one fill, as `encode_on` meets them: clones sharing their Pokemon, Pokemon at other
/// HP, and some with a volatile the encoder does not know.
fn many_leaves(n: usize) -> Vec<Position> {
    let base = leaf();
    (0..n)
        .map(|k| {
            let mut pos = if k % 7 == 3 { with_unknown() } else { base.clone() };
            if k % 3 != 0 {
                let side = k % 2;
                let slot = (k / 2) % pos.sides[side].pokemon.len();
                let mon = Rc::make_mut(&mut pos.sides[side].pokemon[slot]);
                mon.hp = mon.hp.saturating_sub((k % 50) as i64 + 1).max(1);
            }
            pos
        })
        .collect()
}

/// `encode_on`: blocks encoded on a pool's threads, each by its own encoder, straight into one
/// set of arrays, are the bytes one call on one thread writes, at any thread count.
#[test]
fn blocks_on_the_pool_are_the_bytes_of_one_call() {
    let reg = reg();
    let encoder = Encoder::new(&reg);
    let leaves = many_leaves(301);
    let refs: Vec<&Position> = leaves.iter().collect();
    let rules = EncodeRules::default();
    let whole = encoder.encode_positions_with(&refs, rules);
    assert_eq!(whole.unknown_volatiles.get("ika472unknown"), Some(&43));
    let before = crate::par::PARALLEL_MAPS.load(std::sync::atomic::Ordering::Relaxed);
    for threads in [1, 2, 4, 8] {
        let pool = crate::par::Pool::leaked(threads);
        for n in [1, 2, 15, 64, 301] {
            let part = encode_on(Some(pool), &encoder, &refs[..n], rules, 2);
            let want = encoder.encode_positions_with(&refs[..n], rules);
            assert_same(&part, &want);
        }
    }
    // The positive control: the pool's road was taken.
    assert!(crate::par::PARALLEL_MAPS.load(std::sync::atomic::Ordering::Relaxed) > before);
    // Below `min`, one call on this thread.
    assert_same(&encode_on(Some(crate::par::Pool::leaked(4)), &encoder, &refs, rules, 1000), &whole);
    // And the check is a check: blocks laid down out of place are told apart.
    let mut swapped = encoder.encode_positions_with(&refs, rules);
    let per = 2 * encoder.widths.mons_per_side * encoder.widths.mon;
    let (head, tail) = swapped.mon.split_at_mut(per);
    head.swap_with_slice(&mut tail[per..2 * per]);
    assert_ne!(swapped.mon, whole.mon);
}

/// Timing, not a check (`cargo test --release leaf_encode_timing -- --ignored --nocapture`): a
/// batch's leaves encoded on one thread and in one block a thread (`sm::env::encode_leaves`).
#[test]
#[ignore]
fn leaf_encode_timing() {
    let reg = reg();
    let encoder = Encoder::new(&reg);
    // Every Pokemon of every leaf at its own HP, so no row is copied (a real batch's leaves
    // are positions after different turns).
    let leaves: Vec<Position> = (0..64)
        .map(|k| {
            let mut pos = leaf().detached();
            for side in 0..2 {
                for slot in 0..pos.sides[side].pokemon.len() {
                    let mon = Rc::make_mut(&mut pos.sides[side].pokemon[slot]);
                    mon.hp = (mon.hp - (k * 3 + slot + side) as i64).max(1);
                }
            }
            pos
        })
        .collect();
    let refs: Vec<&Position> = leaves.iter().collect();
    let rules = EncodeRules::default();
    for threads in [4, 8] {
        let pool = crate::par::Pool::leaked(threads);
        for n in [4, 6, 8, 12, 16, 24, 32, 48] {
            let reps = 400;
            let started = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(encoder.encode_positions_with(&refs[..n], rules));
            }
            let serial = started.elapsed().as_secs_f64() / reps as f64 * 1e6;
            let parts = pool.threads().min(n);
            let size = n.div_ceil(parts);
            let cuts: Vec<(usize, usize)> = (0..n).step_by(size).map(|s| (s, (s + size).min(n))).collect();
            let lent = LentPositions(&refs[..n]);
            let started = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(pool.map_with(cuts.len(), || ThreadEncoder::of(&reg), |own, c| {
                    let (a, b) = cuts[c];
                    let copies: Vec<Position> = lent.get()[a..b].iter().map(|p| p.detached()).collect();
                    let r: Vec<&Position> = copies.iter().collect();
                    own.get().encode_positions_with(&r, rules)
                }));
            }
            let par = started.elapsed().as_secs_f64() / reps as f64 * 1e6;
            println!("t{threads} n{n:3}: serial {serial:7.1} us, pool {par:7.1} us, x{:.2}", serial / par);
        }
    }
}
