//! IKA-472: the encoder on the leaves of recorded fills.
//!
//! A build with the feature `encode-dump` writes every fill's leaves, as positions, to
//! `$POKEURAOU_ENCODE_DUMP/fills-<pid>.jsonl` (one line a fill: the rule and the leaves).
//! `encode-bench <regulation.json> <fills.jsonl> [--write <file> | --check <file>]
//! [--repeat N]` encodes the fills in their order through one encoder, as a worker does, and
//! writes the arrays' bytes or compares them with a file an earlier build wrote. Then it
//! times `--repeat` more passes, each through a new encoder.

use std::io::{BufRead, Read, Write};
use std::time::Instant;

#[cfg(feature = "encode-dump")]
use serde_json::json;
use serde_json::Value;

use crate::encode::{EncodeRules, Encoder};
use crate::position::Position;
use crate::reg::Reg;

#[cfg(feature = "encode-dump")]
pub fn dump(leaves: &[Position], rules: EncodeRules) {
    use std::sync::Mutex;
    static FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);
    let Ok(dir) = std::env::var("POKEURAOU_ENCODE_DUMP") else { return };
    let mut file = FILE.lock().unwrap();
    if file.is_none() {
        let path = format!("{dir}/fills-{}.jsonl", std::process::id());
        *file = Some(std::fs::File::create(path).expect("the dump file"));
    }
    // Which Pokemon of the fill are one `Rc`: a number per Pokemon, the same for the same address.
    let mut numbers: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let shared: Vec<Value> = leaves
        .iter()
        .map(|leaf| {
            json!(leaf
                .sides
                .iter()
                .map(|side| {
                    side.pokemon
                        .iter()
                        .map(|mon| {
                            let next = numbers.len();
                            *numbers.entry(std::rc::Rc::as_ptr(mon) as usize).or_insert(next)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>())
        })
        .collect();
    let line = json!({
        "megaFromSlots": rules.mega_from_slots,
        "leaves": leaves.iter().map(Position::to_json).collect::<Vec<_>>(),
        "shared": shared,
    });
    let out = file.as_mut().unwrap();
    writeln!(out, "{line}").expect("the dump file");
}

fn bytes_of(encoded: &crate::encode::Encoded, out: &mut Vec<u8>) {
    for v in &encoded.species {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &encoded.ability {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &encoded.item {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &encoded.moves {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in encoded.mon.iter().chain(&encoded.mask).chain(&encoded.side).chain(&encoded.field) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut unknown: Vec<(&String, &usize)> = encoded.unknown_volatiles.iter().collect();
    unknown.sort();
    out.extend_from_slice(format!("{unknown:?}").as_bytes());
}

/// The process's private bytes and its peak working set, in MB (Windows only; zeros elsewhere).
fn memory_mb() -> (f64, f64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut std::ffi::c_void, counters: *mut Counters, cb: u32) -> i32;
        }
        let mut counters = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
        // Safe: the counters are ours and sized as the call is told.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        if ok != 0 {
            return (counters.pagefile_usage as f64 / 1e6, counters.peak_working_set_size as f64 / 1e6);
        }
    }
    (0.0, 0.0)
}

pub fn main(args: &[String]) {
    let reg = Reg::load(&args[0]).unwrap_or_else(|e| {
        eprintln!("regulation: {e}");
        std::process::exit(1);
    });
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|at| args.get(at + 1)).cloned();
    let repeat: usize = flag("--repeat").and_then(|s| s.parse().ok()).unwrap_or(3);
    let file = std::fs::File::open(&args[1]).expect("the fills");
    let mut fills: Vec<(EncodeRules, Vec<Position>)> = Vec::new();
    for line in std::io::BufReader::new(file).lines() {
        let line = line.expect("a line");
        let value: Value = serde_json::from_str(&line).expect("a fill");
        let rules = EncodeRules { mega_from_slots: value["megaFromSlots"].as_bool().unwrap_or(false) };
        let mut leaves: Vec<Position> =
            value["leaves"].as_array().expect("leaves").iter().map(Position::from_json).collect();
        // The fill's Pokemon shared as the worker shared them (`shared`), when the dump says.
        if let Some(shared) = value.get("shared").and_then(Value::as_array) {
            let mut first: std::collections::HashMap<u64, std::rc::Rc<crate::position::Pokemon>> =
                std::collections::HashMap::new();
            for (leaf, numbers) in leaves.iter_mut().zip(shared) {
                for (side, row) in leaf.sides.iter_mut().zip(numbers.as_array().expect("sides")) {
                    for (mon, number) in side.pokemon.iter_mut().zip(row.as_array().expect("mons")) {
                        let number = number.as_u64().expect("a number");
                        match first.get(&number) {
                            Some(kept) => {
                                assert!(**kept == **mon, "a shared Pokemon read back different");
                                *mon = kept.clone();
                            }
                            None => {
                                first.insert(number, mon.clone());
                            }
                        }
                    }
                }
            }
        }
        fills.push((rules, leaves));
    }
    let positions: usize = fills.iter().map(|(_, l)| l.len()).sum();

    // The bytes, through one encoder over the fills in order.
    let encoder = Encoder::new(&reg);
    let mut bytes: Vec<u8> = Vec::new();
    let mut ends: Vec<usize> = Vec::new();
    let mut misses_by_quarter = [0usize; 4];
    for (k, (rules, leaves)) in fills.iter().enumerate() {
        let borrowed: Vec<&Position> = leaves.iter().collect();
        let before = encoder.bind_cache.borrow().misses;
        bytes_of(&encoder.encode_positions_with(&borrowed, *rules), &mut bytes);
        misses_by_quarter[(4 * k / fills.len().max(1)).min(3)] += encoder.bind_cache.borrow().misses - before;
        ends.push(bytes.len());
    }
    println!("pair cache misses by quarter of the fills: {misses_by_quarter:?}");
    {
        let cache = encoder.bind_cache.borrow();
        println!(
            "pair cache over the fills: hits {} misses {}; entries (fields, Pokemon, pairs) {:?}",
            cache.hits,
            cache.misses,
            cache.sizes()
        );
        println!("Pokemon rows over the fills (row_counts): {:?}", encoder.row_counts());
    }
    if let Some(path) = flag("--write") {
        std::fs::write(&path, &bytes).expect("the reference");
        println!("wrote {} bytes of {} fills, {} positions", bytes.len(), fills.len(), positions);
    }
    if let Some(path) = flag("--check") {
        let mut reference = Vec::new();
        std::fs::File::open(&path).expect("the reference").read_to_end(&mut reference).expect("read");
        if reference == bytes {
            println!("identical: {} bytes, {} fills, {} positions", bytes.len(), fills.len(), positions);
        } else {
            let at = reference.iter().zip(&bytes).position(|(a, b)| a != b).unwrap_or(reference.len().min(bytes.len()));
            let fill = ends.iter().position(|end| *end > at).unwrap_or(ends.len());
            println!(
                "DIFFERENT: reference {} bytes, this build {} bytes, first difference at byte {at} (fill {fill})",
                reference.len(),
                bytes.len()
            );
            std::process::exit(1);
        }
    }

    for round in 0..repeat {
        let (private_before, _) = memory_mb();
        let encoder = Encoder::new(&reg);
        let started = Instant::now();
        for (rules, leaves) in &fills {
            let borrowed: Vec<&Position> = leaves.iter().collect();
            std::hint::black_box(encoder.encode_positions_with(&borrowed, *rules));
        }
        let seconds = started.elapsed().as_secs_f64();
        let bind = encoder.take_bind_us() / 1e6;
        // What the encoder still holds after the fills (its caches), as the process's private
        // bytes grew over the round.
        let (private_after, peak) = memory_mb();
        println!(
            "round {round}: {:.3} us/position ({:.3} s), bind {:.3} us/position, private bytes +{:.1} MB, peak working set {:.0} MB",
            seconds / positions as f64 * 1e6,
            seconds,
            bind / positions as f64 * 1e6,
            private_after - private_before,
            peak
        );
    }
    if args.iter().any(|a| a == "--parts") {
        for round in 0..repeat.max(1) {
            let encoder = Encoder::new(&reg);
            let mut sums = [0.0f64; 5];
            for (rules, leaves) in &fills {
                let borrowed: Vec<&Position> = leaves.iter().collect();
                let parts = encoder.part_seconds(&borrowed, *rules);
                for k in 0..5 {
                    sums[k] += parts[k];
                }
            }
            let per = |s: f64| s / positions as f64 * 1e6;
            println!(
                "parts {round} (us/position): field {:.3} sides {:.3} ids {:.3} rows {:.3} bind {:.3}",
                per(sums[0]),
                per(sums[1]),
                per(sums[2]),
                per(sums[3]),
                per(sums[4])
            );
        }
    }
    #[cfg(feature = "encode-count")]
    crate::encstats::report((repeat + 1) as f64);
    let _ = std::io::stdout().flush();
}
