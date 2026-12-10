//! M-SM's unit tests (public states, replacement nodes, the root's regrets, CTS worlds).

use super::decide::root_regrets;
use super::*;

/// A Pokemon of party index `slot` (on the field at `active`), at full HP and nothing on
/// it: a bench Pokemon shows nothing of itself.
fn mon(slot: usize, species: &str, active: Option<usize>) -> Value {
    json!({
        "slot": slot, "species": species, "types": ["water"], "ability": "intimidate",
        "item": "sitrusberry", "nature": "Adamant", "hp": 150, "maxhp": 150, "level": 50,
        "moves": [{ "id": "protect", "pp": 16, "maxpp": 16 }], "status": null, "activeIndex": active,
    })
}

/// A position of side 0's party `ours` and side 1's `theirs` (field positions 0 and 1 hold
/// party indices 0 and 1).
fn two_sides(ours: Vec<Value>, theirs: Vec<Value>) -> Position {
    let side = |id: &str, pokemon: Vec<Value>| {
        json!({ "id": id, "active": [0, 1], "pokemon": pokemon, "sideConditions": [],
                "slotConditions": [[], []], "megaUsed": false, "megaCapableSlots": [] })
    };
    Position::from_json(&json!({ "format": "f", "turn": 3, "sides": [side("p1", ours), side("p2", theirs)], "field": {} }))
}

fn mon_mut(p: &mut Position, side: usize, i: usize) -> &mut crate::position::Pokemon {
    std::rc::Rc::make_mut(&mut p.sides[side].pokemon[i])
}

/// `do_switch`'s party swap: party index `from` to field position 0.
fn switch_in(p: &mut Position, side: usize, from: usize) {
    p.sides[side].pokemon.swap(0, from);
    let came = mon_mut(p, side, 0);
    came.slot = 0;
    came.active_index = Some(0);
    let left = mon_mut(p, side, from);
    left.slot = from;
    left.active_index = None;
}

/// Milestone 3-B: two completions that hold the shared hidden Pokemon `k` at party index 2
/// and 3 (and another hidden one beside it) are one public state through `Hidden`'s marks
/// and masks: at first, after `k` switches in (its mark cleared in both, the Pokemon it
/// replaced benched at another index in each), and after a field Pokemon faints. The
/// controls: their structural keys differ, and a public difference still parts them.
#[test]
fn a_hidden_pokemon_at_another_party_index_is_one_public_state() {
    let ours = || vec![mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None)];
    let theirs = |bench: [&str; 2]| vec![mon(0, "x", Some(0)), mon(1, "y", Some(1)), mon(2, bench[0], None), mon(3, bench[1], None)];
    let (mut a, mut b) = (two_sides(ours(), theirs(["k", "u"])), two_sides(ours(), theirs(["v", "k"])));
    let h = Hidden::of(&[a.clone(), b.clone()], 0).expect("two completions");
    assert_eq!(h.species[0].iter().map(|s| s.as_str()).collect::<Vec<_>>(), ["k", "u"]);
    assert_eq!(h.species[1].iter().map(|s| s.as_str()).collect::<Vec<_>>(), ["v", "k"]);
    let one = |a: &Position, ma: u64, b: &Position, mb: u64| {
        let (xa, xb) = (h.masked(0, ma, a), h.masked(1, mb, b));
        a.public_hash(1, &xa) == b.public_hash(1, &xb) && a.public_same(&xa, b, &xb, 1)
    };
    let (ma, mb) = (h.reveal(0, !0, &a), h.reveal(1, !0, &b));
    assert_eq!((ma, mb), (0b11, 0b11));
    assert_ne!(a.structural_hash(), b.structural_hash());
    assert!(one(&a, ma, &b, mb));
    switch_in(&mut a, 1, 2);
    switch_in(&mut b, 1, 3);
    let (ma, mb) = (h.reveal(0, ma, &a), h.reveal(1, mb, &b));
    // `k` is seen in both (its bit cleared wherever it sits in the list); `u` and `v` are not.
    assert_eq!((ma, mb), (0b10, 0b01));
    assert!(one(&a, ma, &b, mb));
    for p in [&mut a, &mut b] {
        let y = mon_mut(p, 1, 1);
        y.hp = 0;
        y.fainted = true;
    }
    let (ma, mb) = (h.reveal(0, ma, &a), h.reveal(1, mb, &b));
    assert!(one(&a, ma, &b, mb));
    // The controls: the benched `x` (index 2 in one, 3 in the other) hurt in one is public.
    let mut c = b.clone();
    mon_mut(&mut c, 1, 3).hp -= 1;
    assert!(!one(&a, ma, &c, mb));
    assert_ne!(a.structural_hash(), b.structural_hash());
}

/// Milestone 3-B: a post-faint replacement is a node of the tree (`reader_replaces`) when the
/// reading side chooses among two options or more, and folded into the turn otherwise: one
/// benched Pokemon left, nothing to replace, only the other side replacing, a finished game.
#[test]
fn a_replacement_is_a_node_when_the_reading_side_chooses() {
    let fainted = |mut p: Position, side: usize| {
        let m = mon_mut(&mut p, side, 0);
        m.hp = 0;
        m.fainted = true;
        p
    };
    let full = || vec![mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None), mon(3, "d", None)];
    let short = || vec![mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None)];
    let two = fainted(two_sides(full(), full()), 0);
    assert!(reader_replaces(&two, 0), "two benched Pokemon: a choice");
    assert!(!reader_replaces(&two, 1), "the other side owes nothing: its one option is to pass");
    assert!(!reader_replaces(&fainted(two_sides(short(), full()), 0), 0), "one benched Pokemon: no choice");
    assert!(!reader_replaces(&two_sides(full(), full()), 0), "nothing to replace");
    assert!(!reader_replaces(&fainted(two_sides(full(), full()), 1), 0), "only the other side replaces");
    let mut ended = two.clone();
    ended.ended = true;
    assert!(!reader_replaces(&ended, 0));
    // The keys of a replacement option name the species, not the party index.
    let options = crate::replacephase::options_of(&two, 0, &crate::resolve::commands::replacements_needed(&two)[0]);
    let texts: Vec<String> = options.iter().map(|o| replace_text(o)).collect();
    assert!(texts.iter().any(|t| t.contains(" c;")) && texts.iter().any(|t| t.contains(" d;")), "{texts:?}");
}

/// `root_regrets`' row losses written out once more, term by term: `max(v - sum_k w_k M_k y_k, 0)`.
fn row_loss_by_hand(prices: &[Vec<f64>], m: usize, n: usize, w: &[f64], ys: &[Vec<f64>], value: f64) -> Vec<f64> {
    (0..m)
        .map(|i| {
            let mut ev = 0.0;
            for k in 0..prices.len() {
                for j in 0..n {
                    ev += w[k] * prices[k][i * n + j] * ys[k][j];
                }
            }
            (value - ev).max(0.0)
        })
        .collect()
}

/// A 4 x 3 game of side 0's win probabilities: a cyclic 3 x 3 core (one fully mixed
/// equilibrium) and a dominated fourth row.
fn cyclic() -> Vec<f64> {
    vec![0.5, 0.3, 0.8, 0.75, 0.5, 0.2, 0.25, 0.7, 0.5, 0.3, 0.3, 0.3]
}

/// Milestone 2B-1: with one completion the reading side's losses are `max(v - M y, 0)` and
/// the other side's `max(x M - v, 0)`, to 1e-9; both 0 on the support and the dominated row's
/// positive. Read from side 1 (its prices side 0's negated, transposed: `Read::root_fill`),
/// the game's value is side 0's negated and side 1's own losses are the column losses side
/// 0's read gave.
#[test]
fn root_regrets_of_one_completion_from_either_side() {
    let (m, n) = (4, 3);
    let a = cyclic();
    let eq = solve_bayes(&[a.clone()], m, n, &[1.0]).expect("solved");
    let (row, col) = root_regrets(&[a.clone()], m, n, &[1.0], &eq.x, &eq.ys, eq.value);
    let by_hand = row_loss_by_hand(&[a.clone()], m, n, &[1.0], &eq.ys, eq.value);
    for i in 0..m {
        assert!((row[i] - by_hand[i]).abs() < 1e-9, "{row:?} {by_hand:?}");
    }
    for j in 0..n {
        let xm: f64 = (0..m).map(|i| eq.x[i] * a[i * n + j]).sum();
        assert!((col[0][j] - (xm - eq.value).max(0.0)).abs() < 1e-9, "{col:?}");
    }
    assert!(row.iter().chain(&col[0]).all(|r| *r >= 0.0));
    for i in 0..m {
        if eq.x[i] > 1e-6 {
            assert!(row[i] < 1e-7, "a support row's loss {row:?} {:?}", eq.x);
        }
    }
    assert!(eq.x[3] < 1e-9 && row[3] > 0.05, "the dominated row: {row:?} {:?}", eq.x);
    // Side 1 reads the same game: its rows are side 0's columns.
    let flipped: Vec<f64> = (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| -a[i * n + j]).collect();
    let eq1 = solve_bayes(&[flipped.clone()], n, m, &[1.0]).expect("solved");
    assert!((eq1.value + eq.value).abs() < 1e-7, "{} {}", eq1.value, eq.value);
    let (row1, col1) = root_regrets(&[flipped.clone()], n, m, &[1.0], &eq1.x, &eq1.ys, eq1.value);
    let by_hand1 = row_loss_by_hand(&[flipped], n, m, &[1.0], &eq1.ys, eq1.value);
    for j in 0..n {
        assert!((row1[j] - by_hand1[j]).abs() < 1e-9);
        assert!((row1[j] - col[0][j]).abs() < 1e-7, "side 1's own {row1:?} against side 0's columns {col:?}");
    }
    for i in 0..m {
        assert!((col1[0][i] - row[i]).abs() < 1e-7, "{col1:?} {row:?}");
    }
}

/// Milestone 2B-1: a Bayesian root of two completions: the reading side's losses are
/// `max(v - sum_k w_k M_k y_k, 0)` to 1e-9, 0 on its support, and each completion's column
/// losses 0 on that completion's support. Side 1's prices are its own win probability less 1:
/// its losses are those of its own win probabilities, the value shifted by the same 1.
#[test]
fn root_regrets_of_a_bayesian_root_from_either_side() {
    let (m, n) = (3, 2);
    let w = [0.3, 0.7];
    let prices = vec![vec![0.9, 0.2, 0.4, 0.6, 0.1, 0.45], vec![0.3, 0.7, 0.65, 0.35, 0.5, 0.52]];
    let eq = solve_bayes(&prices, m, n, &w).expect("solved");
    let (row, col) = root_regrets(&prices, m, n, &w, &eq.x, &eq.ys, eq.value);
    let by_hand = row_loss_by_hand(&prices, m, n, &w, &eq.ys, eq.value);
    for i in 0..m {
        assert!((row[i] - by_hand[i]).abs() < 1e-9);
        if eq.x[i] > 1e-6 {
            assert!(row[i] < 1e-7, "{row:?} {:?}", eq.x);
        }
    }
    for (k, c) in col.iter().enumerate() {
        for j in 0..n {
            assert!(c[j] >= 0.0);
            if eq.ys[k][j] > 1e-6 {
                assert!(c[j] < 1e-7, "completion {k}: {c:?} {:?}", eq.ys[k]);
            }
        }
    }
    // Side 1 reading: own win probabilities `u`, prices `u - 1`.
    let own: Vec<Vec<f64>> = prices.iter().map(|p| p.iter().map(|v| 1.0 - v).collect()).collect();
    let shifted: Vec<Vec<f64>> = own.iter().map(|p| p.iter().map(|v| v - 1.0).collect()).collect();
    let eq1 = solve_bayes(&shifted, m, n, &w).expect("solved");
    let (row1, col1) = root_regrets(&shifted, m, n, &w, &eq1.x, &eq1.ys, eq1.value);
    let (row_own, col_own) = root_regrets(&own, m, n, &w, &eq1.x, &eq1.ys, eq1.value + 1.0);
    let by_hand1 = row_loss_by_hand(&shifted, m, n, &w, &eq1.ys, eq1.value);
    for i in 0..m {
        assert!((row1[i] - by_hand1[i]).abs() < 1e-9);
        assert!((row1[i] - row_own[i]).abs() < 1e-12, "{row1:?} {row_own:?}");
    }
    for k in 0..2 {
        for j in 0..n {
            assert!((col1[k][j] - col_own[k][j]).abs() < 1e-12);
        }
    }
    assert!(eq1.value < 0.0 && eq1.value > -1.0, "side 1's prices are its win probability less 1");
}

/// Milestone 1A's key: the `Debug` text hashed as it is written (for the timing below).
struct DebugHash(u64);

impl std::fmt::Write for DebugHash {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let mut h = self.0;
        let mut chunks = s.as_bytes().chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes(c.try_into().expect("8 bytes"));
            h = (h.rotate_left(5) ^ w).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
        self.0 = h;
        Ok(())
    }
}

/// The transposition key's cost on recorded positions, Milestone 1A's `Debug` text against
/// the structural hash, and a copy for a batch thread (`detached`) against the wire's round
/// trip. `SM_KEY_BENCH=<positions.jsonl> cargo test --release key_cost -- --ignored --nocapture`
#[test]
#[ignore]
fn key_cost() {
    use std::fmt::Write as _;
    let Ok(path) = std::env::var("SM_KEY_BENCH") else { return };
    let text = std::fs::read_to_string(path).unwrap();
    let positions: Vec<Position> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|e| e["turn"].as_i64().unwrap_or(0) >= 2)
        .take(2000)
        .map(|e| Position::from_json(&e["position"]))
        .collect();
    let n = positions.len();
    let reps = 20;
    let time = |f: &dyn Fn(&Position) -> u64| {
        let clock = Instant::now();
        let mut acc = 0u64;
        for _ in 0..reps {
            for p in &positions {
                acc = acc.wrapping_add(f(p));
            }
        }
        std::hint::black_box(acc);
        clock.elapsed().as_secs_f64() * 1e9 / (reps * n) as f64
    };
    let debug = time(&|p| {
        let mut w = DebugHash(0xcbf2_9ce4_8422_2325);
        let _ = write!(w, "{p:?}");
        w.0
    });
    let structural = time(&|p| p.structural_hash());
    let detached = time(&|p| p.detached().turn as u64);
    let wire = time(&|p| Position::from_json(&p.to_json()).turn as u64);
    eprintln!("{n} positions: debug key {debug:.0} ns, structural key {structural:.0} ns ({:.1}x), detached copy {detached:.0} ns, wire round trip {wire:.0} ns", debug / structural);
}

fn md() -> Reg {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/regulations/gen9championsvgc2026regmd.json");
    Reg::load(path).expect("the committed M-D regulation dump")
}

/// Phase C-1: a CTS world of Reg M-D: our Garchomp and Incineroar against Tatsugiri holding
/// `item` and Rillaboom, everyone at full HP (each max HP from its own set).
fn cts_world(reg: &Reg, item: &str) -> Position {
    let mon = |slot: usize, species: &str, ability: &str, item: &str, nature: &str, sp: [i64; 6], moves: &[&str]| {
        let spec = &reg.species[species];
        let max = reg.stats_from_sp(spec, nature, &sp).unwrap()[0];
        json!({
            "slot": slot, "species": species, "ability": ability, "item": item, "nature": nature,
            "sp": {"hp": sp[0], "atk": sp[1], "def": sp[2], "spa": sp[3], "spd": sp[4], "spe": sp[5]},
            "moves": moves.iter().map(|m| json!({"id": m, "pp": 8, "maxpp": 8})).collect::<Vec<_>>(),
            "hp": max, "maxhp": max, "level": 50, "activeIndex": slot,
        })
    };
    let side = |id: &str, pokemon: Vec<Value>| json!({ "id": id, "active": [0, 1], "pokemon": pokemon });
    Position::from_json(&json!({
        "format": reg.format_id.as_str(), "turn": 2, "field": {},
        "sides": [
            side("p1", vec![
                mon(0, "garchomp", "roughskin", "lifeorb", "Jolly", [2, 32, 0, 0, 0, 32], &["dragonclaw"]),
                mon(1, "incineroar", "intimidate", "sitrusberry", "Careful", [32, 0, 2, 0, 32, 0], &["fakeout"]),
            ]),
            side("p2", vec![
                mon(0, "tatsugiri", "commander", item, "Timid", [2, 0, 0, 32, 0, 32], &["dracometeor"]),
                mon(1, "rillaboom", "grassysurge", "miracleseed", "Adamant", [32, 32, 0, 0, 2, 0], &["woodhammer"]),
            ]),
        ],
    }))
}

/// The probability each of side 1's Pokemon has fainted after the turn of side 0's Dragon Claw
/// on `target` (1: Tatsugiri, 2: Rillaboom) and Fake Out on Rillaboom.
fn fainted_after(reg: &Reg, pos: &Position, target: i64) -> [f64; 2] {
    let mv = |slot: usize, id: &str, target: i64| SlotAction::Move { slot, move_id: crate::id::Id::new(id), target: Some(target), mega: false };
    let actions = [vec![mv(0, "dragonclaw", target), mv(1, "fakeout", 2)], vec![mv(0, "dracometeor", 1), mv(1, "woodhammer", 1)]];
    let got = resolve_turn(reg, pos, &actions, Budget::from_json(&json!({}))).expect("the turn resolves");
    assert!(got.suspended.is_empty());
    let mut out = [0.0; 2];
    for b in &got.branches {
        for (i, o) in out.iter_mut().enumerate() {
            if b.position.sides[1].pokemon[i].fainted {
                *o += b.probability;
            }
        }
    }
    out
}

/// Phase C-1: two CTS worlds with the same species and everything else alike but the active
/// Tatsugiri's item (Focus Sash or Life Orb) are two positions: their keys differ (no child
/// is shared), the root node's guard refuses to read one off the other's fill, and each
/// world's turn resolves on its own item -- Dragon Claw knocks the Life Orb Tatsugiri out and
/// the Focus Sash one survives -- so the two worlds' payoffs and best rows differ, and the
/// Bayesian root over them hedges as neither world alone does.
#[test]
fn cts_worlds_that_differ_in_an_active_item_resolve_apart() {
    use crate::position::{set_fields_differ, HIDE_ITEM};
    let reg = md();
    let (sash, orb) = (cts_world(&reg, "focussash"), cts_world(&reg, "lifeorb"));
    assert_eq!(set_fields_differ(&sash.sides[1].pokemon[0], &orb.sides[1].pokemon[0]), HIDE_ITEM);
    assert_eq!(sash.sides[0], orb.sides[0]);
    assert_ne!(position_key(&sash), position_key(&orb));
    let (on_sash, on_orb) = (fainted_after(&reg, &sash, 1), fainted_after(&reg, &orb, 1));
    eprintln!("Dragon Claw on Tatsugiri: fainted {on_sash:?} (sash) vs {on_orb:?} (life orb)");
    assert!(on_sash[0] < 0.01, "Focus Sash holds at full HP: {on_sash:?}");
    assert!(on_orb[0] > 0.9, "Life Orb Tatsugiri falls to Dragon Claw: {on_orb:?}");
    // Prices: side 0's expected knock-outs, rows Dragon Claw on Tatsugiri or on Rillaboom; world
    // k's columns its own menu (the Focus Sash world has a second column the other lacks).
    let price = |pos: &Position| {
        let (t, r) = (fainted_after(&reg, pos, 1), fainted_after(&reg, pos, 2));
        [t[0] + t[1], r[0] + r[1]]
    };
    let (ps, po) = (price(&sash), price(&orb));
    eprintln!("rows (KOs): sash {ps:?}, life orb {po:?}");
    assert!(ps[1] > ps[0], "in the Focus Sash world Rillaboom is the better target: {ps:?}");
    assert!(po[0] > po[1], "in the Life Orb world Tatsugiri is: {po:?}");
    let codes = |list: Value| read_codes(&list, "t").unwrap();
    let worlds = vec![
        codes(json!([[["m", 0, 0, "dracometeor", 1, false], ["m", 1, 0, "woodhammer", 1, false]], [["p", 0], ["p", 1]]])),
        codes(json!([[["m", 0, 0, "dracometeor", 1, false], ["m", 1, 0, "woodhammer", 1, false]]])),
    ];
    let (union, avail, cols) = union_menus(&worlds);
    assert_eq!((union.len(), avail.clone(), cols.clone()), (2, vec![vec![true, true], vec![true, false]], vec![vec![0, 1], vec![0]]));
    // Column 1 (the Sash world's own) is no better for side 1 there; off the Life Orb world's
    // menu it holds side 0's best, 1, which the masked LP never lets that world play.
    let prices = vec![vec![ps[0], ps[0] + 0.1, ps[1], ps[1] + 0.1], vec![po[0], 1.0, po[1], 1.0]];
    let solve = |w: &[f64]| solve_bayes_masked(&prices, 2, 2, w, &avail).expect("solved");
    let (alone_sash, alone_orb, both) = (solve(&[1.0, 0.0]), solve(&[0.0, 1.0]), solve(&[0.5, 0.5]));
    assert!(alone_sash.x[1] > 0.99 && alone_orb.x[0] > 0.99, "{:?} {:?}", alone_sash.x, alone_orb.x);
    assert_eq!(both.ys[1][1], 0.0, "the Life Orb world never plays the Sash world's column");
    assert!((both.value - (0.5 * ps[0] + 0.5 * po[0]).max(0.5 * ps[1] + 0.5 * po[1])).abs() < 1e-6, "{}", both.value);
    // The root node's guard: a world is not read off another's fill (the control: a
    // completion that differs only in a hidden slot is).
    assert!(crate::beliefplan::differs_outside(&sash, &orb, 1, &[]).is_some());
    assert!(crate::beliefplan::differs_outside(&sash, &orb, 1, &[0]).is_none());
}

/// Phase C-1: CTS public states. Two worlds that differ only in Tatsugiri's unseen item are
/// one public state under `Hidden::of_cts` (its item masked), and two once it is seen (used
/// up). The control: `Hidden::of`, the bench masking, keeps them apart from the first.
#[test]
fn cts_public_states_mask_an_unseen_item_until_it_shows() {
    use crate::position::HIDE_ITEM;
    let reg = md();
    let (sash, orb) = (cts_world(&reg, "focussash"), cts_world(&reg, "lifeorb"));
    let comps = [sash.clone(), orb.clone()];
    let h = Hidden::of_cts(&comps, 0).expect("two worlds");
    assert!(h.species.iter().all(Vec::is_empty), "no Pokemon is hidden whole");
    assert_eq!(h.fields.as_deref().unwrap().iter().map(|(s, f)| (s.as_str().to_string(), *f)).collect::<Vec<_>>(), vec![("tatsugiri".to_string(), HIDE_ITEM)]);
    let key = |k: usize, mark: u64, s: &Position| s.public_view(h.opp, &h.hide(k, mark, s)).public_hash(h.opp, &h.masked(k, mark, s));
    let same = |a: (&Position, usize, u64), b: (&Position, usize, u64)| {
        let va = a.0.public_view(h.opp, &h.hide(a.1, a.2, a.0));
        let vb = b.0.public_view(h.opp, &h.hide(b.1, b.2, b.0));
        va.public_same(&h.masked(a.1, a.2, a.0), &vb, &h.masked(b.1, b.2, b.0), h.opp)
    };
    let (ma, mb) = (h.reveal(0, !0, &sash), h.reveal(1, !0, &orb));
    assert_eq!((ma, mb), (1, 1));
    assert_eq!(key(0, ma, &sash), key(1, mb, &orb));
    assert!(same((&sash, 0, ma), (&orb, 1, mb)));
    // The Focus Sash used up: seen, so the states part.
    let mut used = sash.clone();
    {
        let t = mon_mut(&mut used, 1, 0);
        t.base_item = Some(crate::id::Id::new("focussash"));
        t.item = None;
        t.hp = 1;
    }
    let mu = h.reveal(0, ma, &used);
    assert_eq!(mu, 0);
    let mut hurt = orb.clone();
    mon_mut(&mut hurt, 1, 0).hp = 1;
    assert_ne!(key(0, mu, &used), key(1, mb, &hurt));
    assert!(!same((&used, 0, mu), (&hurt, 1, mb)));
    // The control: the bench masking sees two different Pokemon on the field.
    let old = Hidden::of(&comps, 0).expect("two");
    let (oa, ob) = (old.reveal(0, !0, &sash), old.reveal(1, !0, &orb));
    assert_ne!(sash.public_hash(1, &old.masked(0, oa, &sash)), orb.public_hash(1, &old.masked(1, ob, &orb)));
}

/// Phase C-1: two worlds whose sets put other moves in move slot 1 offer two columns, not
/// one: the union keys an action by its move, not its move slot (whose choice text,
/// `move 1 1`, the two share). One move in two slots is one column.
#[test]
fn a_cts_union_keys_moves_by_id_not_by_move_slot() {
    let codes = |list: Value| read_codes(&list, "t").unwrap();
    let scarf = codes(json!([[["m", 0, 1, "earthpower", 1, false], ["p", 1]], [["m", 0, 2, "protect", null, false], ["p", 1]]]));
    let stone = codes(json!([[["m", 0, 1, "magmastorm", 1, false], ["p", 1]], [["m", 0, 4, "protect", null, false], ["p", 1]]]));
    assert_eq!(choice(&scarf[0][..].to_vec()), choice(&stone[0][..].to_vec()), "the choice texts collide");
    let (union, avail, cols) = union_menus(&[scarf, stone]);
    assert_eq!(union.len(), 3, "Earth Power, Protect, Magma Storm");
    assert_eq!(cols, vec![vec![0, 1], vec![2, 1]]);
    assert_eq!(avail, vec![vec![true, true, false], vec![false, true, true]]);
}

/// `smStart`'s `pipe`: 1 when absent or null, 1 or 2 when given, anything else refused.
#[test]
fn the_pipe_setting_is_one_or_two() {
    assert_eq!(pipe_of(&json!({})), Ok(1));
    assert_eq!(pipe_of(&json!({ "pipe": null })), Ok(1));
    assert_eq!(pipe_of(&json!({ "pipe": 1 })), Ok(1));
    assert_eq!(pipe_of(&json!({ "pipe": 2 })), Ok(2));
    for bad in [json!(0), json!(3), json!(-1), json!(1.5), json!("2"), json!(true)] {
        assert!(pipe_of(&json!({ "pipe": bad.clone() })).is_err(), "{bad}");
    }
}

/// `oracleFreeMs` / `oracleMs`: left out, no clock (the batch schedule, as before); `oracleMs`
/// alone throttles from the start; `oracleFreeMs` alone, a negative or a non-number is refused.
/// `skipDone` reaches the tree's `Params` (off by default).
#[test]
fn the_oracle_clock_and_skip_done_are_read_off_sm() {
    assert_eq!(oracle_clock_of(&json!({})).unwrap(), None);
    assert_eq!(oracle_clock_of(&json!({"oracleMs": null, "oracleFreeMs": null})).unwrap(), None);
    assert_eq!(
        oracle_clock_of(&json!({"oracleFreeMs": 500, "oracleMs": 250})).unwrap(),
        Some(OracleClock { free_ms: 500.0, every_ms: 250.0 })
    );
    assert_eq!(oracle_clock_of(&json!({"oracleMs": 100})).unwrap(), Some(OracleClock { free_ms: 0.0, every_ms: 100.0 }));
    assert!(oracle_clock_of(&json!({"oracleFreeMs": 500})).is_err());
    assert!(oracle_clock_of(&json!({"oracleMs": -1})).is_err());
    assert!(oracle_clock_of(&json!({"oracleMs": "250"})).is_err());
    let (plain, ..) = params_of(&json!({})).unwrap();
    assert!(!plain.skip_done);
    let (on, ..) = params_of(&json!({"skipDone": true})).unwrap();
    assert!(on.skip_done);
    assert!(params_of(&json!({"skipDone": 1})).is_err());
}

/// `lanes`, `vloss` and the adaptive `skipDone` floors: left out, off (0); in range, read as
/// given; out of range or not a number, refused.
#[test]
fn the_lanes_vloss_and_skip_floors_are_read_off_sm() {
    assert_eq!(super::lanes::lanes_of(&json!({})), Ok(0));
    assert_eq!(super::lanes::lanes_of(&json!({ "lanes": null })), Ok(0));
    assert_eq!(super::lanes::lanes_of(&json!({ "lanes": 3 })), Ok(3));
    for bad in [json!(9), json!(-1), json!(1.5), json!("2")] {
        assert!(super::lanes::lanes_of(&json!({ "lanes": bad.clone() })).is_err(), "{bad}");
    }
    let (plain, ..) = params_of(&json!({})).unwrap();
    assert_eq!((plain.vloss, plain.skip_min_live, plain.skip_min_still), (0.0, 0.0, 0.0));
    let (on, ..) = params_of(&json!({"vloss": 1.5, "skipDoneMinLive": 0.25, "skipDoneMinStill": 0.5})).unwrap();
    assert_eq!((on.vloss, on.skip_min_live, on.skip_min_still), (1.5, 0.25, 0.5));
    for bad in [json!({"vloss": -0.1}), json!({"vloss": "1"}), json!({"skipDoneMinLive": 1.5}), json!({"skipDoneMinStill": -0.5})] {
        assert!(params_of(&bad).is_err(), "{bad}");
    }
}

/// The oracle's clock: inside the free window it runs on the batch schedule (`due`), whatever
/// the time since it last ran; after it, on the clock alone -- once `every_ms` has passed since
/// it last ran (or at once if it never ran), whatever the batch schedule says.
#[test]
fn the_oracle_clock_runs_freely_then_once_an_interval() {
    let clock = OracleClock { free_ms: 500.0, every_ms: 250.0 };
    // The free window: the batch schedule's answer, even right after a run.
    assert!(clock.go(true, 10.0, Some(9.9)));
    assert!(!clock.go(false, 10.0, None));
    assert!(clock.go(true, 499.9, Some(499.0)));
    // After it: the interval.
    assert!(!clock.go(true, 600.0, Some(499.0)), "ran before 250 ms had passed");
    assert!(clock.go(false, 749.0, Some(499.0)), "the batch schedule held back a run that was due by the clock");
    assert!(clock.go(true, 500.0, None));
    // A whole simulated read: 4 s of batches 2 ms apart, every 4th due by the batches.
    let (mut last, mut runs_free, mut runs_after) = (None, 0, 0);
    for batch in 0..2000u64 {
        let now = batch as f64 * 2.0;
        if clock.go(batch % 4 == 0, now, last) {
            last = Some(now);
            if now < 500.0 {
                runs_free += 1;
            } else {
                runs_after += 1;
            }
        }
    }
    assert_eq!(runs_free, 63, "the free window runs every 4th batch");
    assert_eq!(runs_after, 14, "then once each 250 ms ({runs_after})");
}
