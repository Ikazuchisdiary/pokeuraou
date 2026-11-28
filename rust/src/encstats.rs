//! IKA-472: counts and clocks inside the encoder (feature `encode-count`). Off by default.
//!
//! What it answers: how many of a fill's Pokemon rows are the same `Rc` or the same content,
//! how many of its leaves give the bind columns the same input, and where the encoder's time
//! goes. The selfplay worker prints the totals when it ends.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use crate::position::Position;

pub const NAMES: [&str; 13] = [
    "calls",
    "positions",
    "mon_rows",
    "mon_distinct_rc",
    "mon_distinct_content",
    "bind_inputs",
    "bind_distinct_in_call",
    "bind_distinct_window8",
    "active_rows",
    "active_distinct_rc",
    "active_distinct_content",
    "pair_misses",
    "pair_lookups",
];
pub static COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

pub const CLOCKS: [&str; 11] = [
    "alloc",
    "field_side",
    "ids",
    "mon_row",
    "bind_total",
    "bind_mons",
    "bind_field",
    "bind_speed",
    "bind_pairs",
    "bind_sides",
    "bind_make",
];
pub static NS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

#[inline]
pub fn add(k: usize, ns: u64) {
    NS[k].fetch_add(ns, Relaxed);
}

static WINDOW: Mutex<VecDeque<HashSet<String>>> = Mutex::new(VecDeque::new());

/// The bind columns' input, written out: every active Pokemon whole, the field and the side
/// conditions, and the fainted counts. More than `bind` reads, so the count of distinct inputs
/// is an upper bound.
fn bind_input(pos: &Position) -> String {
    let mut out = String::new();
    for side in &pos.sides {
        for index in side.active.iter().flatten() {
            if let Some(mon) = side.pokemon.get(*index) {
                out.push_str(&format!("{:?}", &**mon));
            }
        }
        out.push_str(&format!("{:?}", side.side_conditions));
        out.push_str(&format!("{}", side.pokemon.iter().filter(|m| m.fainted).count()));
    }
    out.push_str(&format!("{:?}", pos.field));
    out
}

pub fn count_call(positions: &[&Position], m: usize) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(positions.len() as u64, Relaxed);
    let mut rc: HashSet<*const crate::position::Pokemon> = HashSet::new();
    let mut content: HashSet<String> = HashSet::new();
    let mut active_rc: HashSet<*const crate::position::Pokemon> = HashSet::new();
    let mut active_content: HashSet<String> = HashSet::new();
    let mut rows = 0u64;
    let mut active_rows = 0u64;
    for pos in positions {
        for side in &pos.sides {
            for mon in side.pokemon.iter().take(m) {
                rows += 1;
                rc.insert(std::rc::Rc::as_ptr(mon));
                content.insert(format!("{}{:?}", side.mega_used, &**mon));
            }
            for index in side.active.iter().flatten() {
                if let Some(mon) = side.pokemon.get(*index) {
                    active_rows += 1;
                    active_rc.insert(std::rc::Rc::as_ptr(mon));
                    active_content.insert(format!("{:?}", &**mon));
                }
            }
        }
    }
    COUNTS[2].fetch_add(rows, Relaxed);
    COUNTS[3].fetch_add(rc.len() as u64, Relaxed);
    COUNTS[4].fetch_add(content.len() as u64, Relaxed);
    COUNTS[8].fetch_add(active_rows, Relaxed);
    COUNTS[9].fetch_add(active_rc.len() as u64, Relaxed);
    COUNTS[10].fetch_add(active_content.len() as u64, Relaxed);
    let inputs: HashSet<String> = positions.iter().map(|p| bind_input(p)).collect();
    COUNTS[5].fetch_add(positions.len() as u64, Relaxed);
    COUNTS[6].fetch_add(inputs.len() as u64, Relaxed);
    let mut window = WINDOW.lock().unwrap();
    let fresh = inputs.iter().filter(|k| !window.iter().any(|seen| seen.contains(*k))).count();
    COUNTS[7].fetch_add(fresh as u64, Relaxed);
    window.push_back(inputs);
    while window.len() > 8 {
        window.pop_front();
    }
}

pub fn report(games: f64) {
    let mut line = String::from("ENCODE-COUNT per game:");
    for (k, name) in NAMES.iter().enumerate() {
        line.push_str(&format!(" {name} {:.1}", COUNTS[k].load(Relaxed) as f64 / games));
    }
    line.push_str(" | misses:");
    for (k, name) in MISS_KINDS.iter().enumerate() {
        line.push_str(&format!(" {name} {:.1}", MISSES[k].load(Relaxed) as f64 / games));
    }
    line.push_str(" | us/game:");
    for (k, name) in CLOCKS.iter().enumerate() {
        line.push_str(&format!(" {name} {:.0}", NS[k].load(Relaxed) as f64 / 1e3 / games));
    }
    eprintln!("{line}");
}

thread_local! {
    static SEEN: std::cell::RefCell<[HashSet<Vec<u64>>; 5]> = Default::default();
}

pub const MISS_KINDS: [&str; 6] =
    ["new_field", "new_attacker", "new_defender", "new_pair", "pair_under_other_field", "same_pair_other_hp"];
pub static MISSES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Which part of a missed pair key (`bind.rs`) was new, the first that applies: the field, the
/// attacker, the defender, the pair (both seen apart), the pair under this field (seen under
/// another), else only the HPs or the fainted count.
pub fn classify_miss(key: &[u64; 7]) {
    SEEN.with(|seen| {
        let mut seen = seen.borrow_mut();
        let parts: [Vec<u64>; 5] = [
            vec![key[0]],
            vec![key[2]],
            vec![key[3]],
            vec![key[1], key[2], key[3]],
            vec![key[0], key[1], key[2], key[3]],
        ];
        let kind = (0..5).find(|k| !seen[*k].contains(&parts[*k])).unwrap_or(5);
        MISSES[kind].fetch_add(1, Relaxed);
        for (k, part) in parts.into_iter().enumerate() {
            seen[k].insert(part);
        }
    });
}
