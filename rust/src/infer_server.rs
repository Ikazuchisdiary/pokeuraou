//! IKA-461: the inference server in Rust (`pokeuraou-engine inference-server`).
//!
//! It answers the protocol of `tools/inference_server.py` / `src/pokeuraou/inference.py`:
//! one JSON line per request over a socket, the arrays and the answers in a named shared
//! block (`RemoteValue._block`, `served.rs`). The ops it knows are `ping`, `describe`,
//! `score` (and `score_segments`, scored as one block: the rows are the same and the order
//! is the same), and `stages` (for the tests: every step of the first net's forward pass).
//! A Q arm's ops (`q`, `q_many`, `q_batch`, `describe_q`) are passed on, line for line, to
//! the Python server named by `--q-forward` until the Q arm is moved here.
//!
//! A VPQ arm (`--vpq-arm NAME FILE.rnet ...`, Milestone 2A-1) is two things under one name: a
//! value arm (its files' trunks and value heads, on the leaf's own slots and graphs: `score`
//! answers exactly as a value arm of those nets) and a policy arm (`vp` / `vp_batch`: each
//! position's V and both pools' policy logits in one pass, `infer_gpu::VpSlot`;
//! `describe_vp`).
//!
//! One thread a connection. A request takes a free slot (`infer_gpu::Slot`), copies its rows
//! into the slot's pinned memory, replays a CUDA Graph and sleeps until the card is done.
//!
//! IKA-FJ: one server holds every arm a run needs (one CUDA context: on Windows the card
//! time-slices between contexts). The value, VP and Q requests have pools of their own
//! (`--slots`, `--vp-slots`, `--q-slots`). A value arm whose files are another arm's nets bit for
//! bit (`rnet::same_value_net`: a `-value.pt` exported from a VPQ arm's trunks) rides that arm's
//! *road* -- its graphs and weights -- and `describe` names its own files and, under `shared`,
//! whose road it rides. An ensemble's members run at once on each slot's side streams
//! (`infer_gpu::ForkJoin`). Op `stats` returns the counters, the pools and each arm's share.

use crate::encode::Encoder;
use crate::infer_gpu::{
    self, ForkJoin, GemmMode, GemmModes, Geometry, Gpu, Net, NetWidths, QItem, QMode, QNet, QSlot, Slot, VpNet, VpSizes,
    VpSlot, FORK_MAX_ROWS, FORK_MIN_ROWS, MAX_ROWS, Q_ARRAYS, VP_ACTS, VP_FORK_MAX_ACTS, VP_ITEMS,
};
use crate::reg::Reg;
use crate::rnet;
use crate::shm::Shared;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const ARRAYS: [&str; 8] = ["species", "ability", "item", "moves", "mon", "mask", "side", "field"];

/// A value arm: a name the requests use and the files `describe` reports, scored on a road.
struct Arm {
    name: String,
    files: Vec<String>,
    /// Index into `Server::roads` (and each slot's graphs).
    road: usize,
    /// IKA-FJ: the arm whose road this one rides because its nets are the same bits
    /// (`rnet::same_value_net`), e.g. a `-value.pt` exported from a VPQ arm's trunks.
    shares: Option<String>,
    stats: ArmStats,
}

/// IKA-FJ: the nets one set of captured graphs runs, and the precision of their products
/// (`GemmModes`). Arms with the same nets bit for bit and the same mode share one.
struct Road {
    nets: Vec<Net>,
    gemm: GemmMode,
}

/// IKA-FJ: one arm's share of the server's work, for the report and op `stats`.
#[derive(Default)]
struct ArmStats {
    requests: AtomicU64,
    rows: AtomicU64,
    slot_wait_ns: AtomicU64,
    gpu_ns: AtomicU64,
}

impl ArmStats {
    fn json(&self) -> Value {
        json!({
            "requests": self.requests.load(Relaxed), "rows": self.rows.load(Relaxed),
            "slotWaitMs": self.slot_wait_ns.load(Relaxed) as f64 / 1e6,
            "gpuMs": self.gpu_ns.load(Relaxed) as f64 / 1e6,
        })
    }
}

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    rows: AtomicU64,
    /// Nanoseconds: in `score` altogether, waiting for a slot, in the copy into pinned memory,
    /// in the graph launch and the wait for the card.
    handled_ns: AtomicU64,
    slot_wait_ns: AtomicU64,
    copy_ns: AtomicU64,
    gpu_ns: AtomicU64,
    q_forwarded: AtomicU64,
    /// Items answered by a Q arm of this server.
    q_served: AtomicU64,
    /// IKA-473: Q requests answered here, and their nanoseconds in the copy and on the card
    /// (kept apart from the leaf's, which the report divides by the leaf's requests).
    q_requests: AtomicU64,
    q_copy_ns: AtomicU64,
    q_gpu_ns: AtomicU64,
    /// IKA-FJ: nanoseconds the Q requests waited for a Q slot.
    q_slot_wait_ns: AtomicU64,
    /// IKA-473 (`POKEURAOU_Q_GRAPHS=check`): cells compared, and cells whose bits differed.
    q_checked: AtomicU64,
    q_differ: AtomicU64,
    /// IKA-473: Q requests the eager road answered after the graph road failed.
    q_fallbacks: AtomicU64,
    /// Milestone 2A-1: VP requests, their positions and actions, and their nanoseconds in the
    /// copy and on the card.
    vp_requests: AtomicU64,
    vp_items: AtomicU64,
    vp_acts: AtomicU64,
    vp_copy_ns: AtomicU64,
    vp_gpu_ns: AtomicU64,
    vp_slot_wait_ns: AtomicU64,
}

/// A VPQ arm's policy road (its value road is an `Arm` of the same name).
struct VpArm {
    name: String,
    files: Vec<String>,
    net: VpNet,
    gemm: GemmMode,
    stats: ArmStats,
}

struct QArm {
    name: String,
    file: String,
    net: QNet,
}

struct Server {
    gpu: Gpu,
    arms: Vec<Arm>,
    roads: Vec<Road>,
    q_arms: Vec<QArm>,
    /// Arms with no net (`--hp-share-arm NAME`): `payoff.HP_SHARE` read off the encoding.
    hp_arms: Vec<String>,
    q_slots: Mutex<Vec<QSlot>>,
    q_free: Condvar,
    geometry: Geometry,
    slots: Mutex<Vec<Slot>>,
    free: Condvar,
    q_forward: Option<String>,
    stats: Stats,
    /// IKA-473: how the Q is run (`POKEURAOU_Q_GRAPHS`).
    q_mode: QMode,
    vp_arms: Vec<VpArm>,
    vp_slots: Mutex<Vec<VpSlot>>,
    vp_free: Condvar,
    /// `POKEURAOU_VP_GRAPHS`: graphs (unset or `1`) or eager (`0`), both at the bucket's shapes.
    vp_graphs: bool,
    /// IKA-FJ: the slots of each pool, and when ensembles run at once (`POKEURAOU_FORK_JOIN`).
    pools: [usize; 3],
    fork_join: ForkJoin,
}

impl Server {
    fn take_slot(&self) -> Slot {
        let mut slots = self.slots.lock().unwrap();
        loop {
            if let Some(slot) = slots.pop() {
                return slot;
            }
            slots = self.free.wait(slots).unwrap();
        }
    }

    fn give_slot(&self, slot: Slot) {
        self.slots.lock().unwrap().push(slot);
        self.free.notify_one();
    }

    fn take_q_slot(&self) -> QSlot {
        let mut slots = self.q_slots.lock().unwrap();
        loop {
            if let Some(slot) = slots.pop() {
                return slot;
            }
            slots = self.q_free.wait(slots).unwrap();
        }
    }

    fn give_q_slot(&self, slot: QSlot) {
        self.q_slots.lock().unwrap().push(slot);
        self.q_free.notify_one();
    }

    fn take_vp_slot(&self) -> VpSlot {
        let mut slots = self.vp_slots.lock().unwrap();
        loop {
            if let Some(slot) = slots.pop() {
                return slot;
            }
            slots = self.vp_free.wait(slots).unwrap();
        }
    }

    fn give_vp_slot(&self, slot: VpSlot) {
        self.vp_slots.lock().unwrap().push(slot);
        self.vp_free.notify_one();
    }
}

/// Where one VP item's answer lies: its position's row and its actions' first rows.
struct VpPlace {
    row: usize,
    first: [usize; 2],
    n: [usize; 2],
    result_offset: usize,
}

/// A VP request's items staged into the slot: each position's eight arrays at its row, its two
/// pools' actions (and features) one after another with their owners (row * 2 + side). The
/// positions, the actions and where each item's answer goes.
fn stage_vp(
    slot: &mut VpSlot,
    shared: &mut Shared,
    feats: usize,
    items: &[&Value],
) -> Result<(usize, usize, Vec<VpPlace>), String> {
    let geom = slot.geometry();
    let row_bytes = geom.row_bytes();
    let layout = slot.layout;
    let act_bytes = crate::legal::SLOTS * crate::legal::ACTION_FIELDS * 4;
    if items.len() > VP_ITEMS {
        return Err(format!("a VP request of {} positions is over {VP_ITEMS}", items.len()));
    }
    let names: &[&str] = if feats > 0 { &Q_ARRAYS } else { &Q_ARRAYS[..10] };
    let mut places = Vec::with_capacity(items.len());
    let mut acts = 0usize;
    for (row, item) in items.iter().enumerate() {
        let entries = item["layout"].as_array().ok_or("a VP item without `layout`")?;
        let mut first = [0usize; 2];
        let mut n = [0usize; 2];
        for (k, name) in names.iter().enumerate() {
            let entry = entries
                .iter()
                .find(|e| e["name"].as_str() == Some(name))
                .ok_or(format!("a VP item without `{name}`"))?;
            let shape: Vec<usize> =
                entry["shape"].as_array().ok_or("layout `shape`")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            let count: usize = shape.iter().product();
            let dtype = entry["dtype"].as_str().unwrap_or("");
            let src = entry["offset"].as_u64().ok_or("layout `offset`")? as usize;
            let ints = k < 4 || (8..10).contains(&k);
            let dst_at = match k {
                0..=7 => {
                    if shape.first() != Some(&1) || count * 4 != row_bytes[k] {
                        return Err(format!("`{name}` is not one row of this server's encoder"));
                    }
                    layout.pos[k] + row * row_bytes[k]
                }
                8 | 9 => {
                    let side = k - 8;
                    first[side] = acts;
                    n[side] = shape[0];
                    if count != shape[0] * crate::legal::SLOTS * crate::legal::ACTION_FIELDS {
                        return Err(format!("`{name}` is not ({}, 2, 7)", shape[0]));
                    }
                    if acts + shape[0] > VP_ACTS {
                        return Err(format!("a VP request of more than {VP_ACTS} actions"));
                    }
                    acts += shape[0];
                    layout.acts + first[side] * act_bytes
                }
                _ => {
                    let side = k - 10;
                    if shape.first() != Some(&n[side]) || count != n[side] * feats {
                        return Err(format!("`{name}` is not ({}, {feats})", n[side]));
                    }
                    layout.feats + first[side] * feats * 4
                }
            };
            let dst = slot.stage_mut(dst_at, count * 4)?;
            match (ints, dtype) {
                (true, "<i4") | (false, "<f4") => shared.read_at(src, dst).map_err(|e| e.to_string())?,
                (true, "<i8") => {
                    let mut raw = vec![0u8; count * 8];
                    shared.read_at(src, &mut raw).map_err(|e| e.to_string())?;
                    for (d, s) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(8)) {
                        let v = i64::from_le_bytes(s.try_into().unwrap());
                        d.copy_from_slice(&(v as i32).to_le_bytes());
                    }
                }
                _ => return Err(format!("`{name}` has dtype {dtype}")),
            }
        }
        let asked = item["shape"].as_array().map(|s| (s[0].as_u64().unwrap_or(0) as usize, s[1].as_u64().unwrap_or(0) as usize));
        if asked != Some((n[0], n[1])) {
            return Err(format!("a VP item's pools are {} x {} and its shape says {asked:?}", n[0], n[1]));
        }
        for side in 0..2 {
            let owner = ((row * 2 + side) as i32).to_le_bytes();
            let at = layout.owner + first[side] * 4;
            let dst = slot.stage_mut(at, n[side] * 4)?;
            for d in dst.chunks_exact_mut(4) {
                d.copy_from_slice(&owner);
            }
        }
        let result_offset = item["result_offset"].as_u64().ok_or("`result_offset` is missing")? as usize;
        places.push(VpPlace { row, first, n, result_offset });
    }
    Ok((items.len(), acts, places))
}

fn vp_request(server: &Server, req: &Value, attached: &mut HashMap<String, Shared>) -> Result<Value, String> {
    let name = req["model"].as_str().ok_or("`model` is missing")?;
    let arm = server
        .vp_arms
        .iter()
        .find(|a| a.name == name)
        .ok_or(format!("no VPQ arm named {name:?}; have {:?}", server.vp_arms.iter().map(|a| &a.name).collect::<Vec<_>>()))?;
    if req["op"].as_str() == Some("describe_vp") {
        return Ok(json!({
            "ok": true, "files": arm.files, "fingerprint": arm.net.fingerprint,
            "properties": arm.net.properties, "sha256": arm.net.sha256, "members": arm.net.members.len(),
            "maxItems": VP_ITEMS, "maxActions": VP_ACTS,
        }));
    }
    let items: Vec<&Value> = match req["items"].as_array() {
        Some(list) => list.iter().collect(),
        None => vec![req],
    };
    if items.is_empty() {
        return Ok(json!({ "ok": true }));
    }
    let mut needed = 0usize;
    for item in &items {
        let n = item["shape"].as_array().map(|s| s[0].as_u64().unwrap_or(0) + s[1].as_u64().unwrap_or(0)).unwrap_or(0);
        needed = needed.max(item["result_offset"].as_u64().unwrap_or(0) as usize + (1 + n as usize) * 8);
        for e in item["layout"].as_array().into_iter().flatten() {
            needed = needed.max(e["offset"].as_u64().unwrap_or(0) as usize + e["nbytes"].as_u64().unwrap_or(0) as usize);
        }
    }
    let shared = attach(attached, req["shm"].as_str().ok_or("`shm` is missing")?, needed)?;
    let waiting = Instant::now();
    let mut slot = server.take_vp_slot();
    let waited = waiting.elapsed().as_nanos() as u64;
    server.stats.vp_slot_wait_ns.fetch_add(waited, Relaxed);
    arm.stats.slot_wait_ns.fetch_add(waited, Relaxed);
    let mut note: Option<String> = None;
    let result = (|| -> Result<usize, String> {
        let started = Instant::now();
        let (count, acts, places) = stage_vp(&mut slot, shared, arm.net.feats(), &items)?;
        server.stats.vp_copy_ns.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        let on_card = Instant::now();
        let (values, rows, failed) = slot.answer(&server.gpu, &arm.net, arm.gemm, count, acts, server.vp_graphs)?;
        let card = on_card.elapsed().as_nanos() as u64;
        server.stats.vp_gpu_ns.fetch_add(card, Relaxed);
        arm.stats.gpu_ns.fetch_add(card, Relaxed);
        if let Some(why) = failed {
            note = Some(format!("a VP graph capture failed and the request was answered eagerly: {why}"));
        }
        for place in &places {
            let mut out = Vec::with_capacity((1 + place.n[0] + place.n[1]) * 8);
            out.extend_from_slice(&values[place.row].to_le_bytes());
            for side in 0..2 {
                for v in &values[rows + place.first[side]..rows + place.first[side] + place.n[side]] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            shared.write_at(place.result_offset, &out).map_err(|e| e.to_string())?;
        }
        Ok(acts)
    })();
    server.give_vp_slot(slot);
    let acts = result?;
    server.stats.vp_requests.fetch_add(1, Relaxed);
    arm.stats.requests.fetch_add(1, Relaxed);
    arm.stats.rows.fetch_add(items.len() as u64, Relaxed);
    server.stats.vp_items.fetch_add(items.len() as u64, Relaxed);
    server.stats.vp_acts.fetch_add(acts as u64, Relaxed);
    Ok(match note {
        Some(note) => json!({ "ok": true, "note": note }),
        None => json!({ "ok": true }),
    })
}

/// A Q request's items (`q`: the request itself; `q_many`, `q_batch`: its `items`): their
/// arrays staged into the slot, and where each answer goes.
fn stage_q(
    slot: &mut QSlot,
    shared: &mut Shared,
    geom: Geometry,
    items: &[&Value],
) -> Result<(Vec<QItem>, Vec<usize>, usize, usize), String> {
    let row_bytes = geom.row_bytes();
    let mut staged = Vec::new();
    let mut result_offsets = Vec::new();
    let (mut at, mut cells) = (0usize, 0usize);
    for item in items {
        let layout = item["layout"].as_array().ok_or("a Q item without `layout`")?;
        let mut offsets = [0usize; 12];
        let mut counts = [0usize; 12];
        for (k, name) in Q_ARRAYS.iter().enumerate() {
            let entry = layout
                .iter()
                .find(|e| e["name"].as_str() == Some(name))
                .ok_or(format!("a Q item without `{name}`"))?;
            let shape: Vec<usize> =
                entry["shape"].as_array().ok_or("layout `shape`")?.iter().map(|n| n.as_u64().unwrap_or(0) as usize).collect();
            let count: usize = shape.iter().product();
            let dtype = entry["dtype"].as_str().unwrap_or("");
            let src = entry["offset"].as_u64().ok_or("layout `offset`")? as usize;
            let ints = k < 4 || (8..10).contains(&k);
            at = (at + 63) & !63;
            let dst = slot.stage_mut(at, count * 4)?;
            match (ints, dtype) {
                (true, "<i4") | (false, "<f4") => shared.read_at(src, dst).map_err(|e| e.to_string())?,
                (true, "<i8") => {
                    let mut raw = vec![0u8; count * 8];
                    shared.read_at(src, &mut raw).map_err(|e| e.to_string())?;
                    for (d, s) in dst.chunks_exact_mut(4).zip(raw.chunks_exact(8)) {
                        let v = i64::from_le_bytes(s.try_into().unwrap());
                        d.copy_from_slice(&(v as i32).to_le_bytes());
                    }
                }
                _ => return Err(format!("`{name}` has dtype {dtype}")),
            }
            if k < 8 && (shape[0] != 1 || count * 4 != row_bytes[k]) {
                return Err(format!("`{name}` is not one row of this server's encoder"));
            }
            offsets[k] = at;
            counts[k] = shape[0];
            at += count * 4;
        }
        let (n0, n1) = (counts[8], counts[9]);
        let asked = item["shape"].as_array().map(|s| (s[0].as_u64().unwrap_or(0) as usize, s[1].as_u64().unwrap_or(0) as usize));
        if asked != Some((n0, n1)) || counts[10] != n0 || counts[11] != n1 {
            return Err(format!("a Q item's pools are {n0} x {n1} and its shape says {asked:?}"));
        }
        staged.push(QItem { offsets, n0, n1, cells_at: cells });
        result_offsets.push(item["result_offset"].as_u64().ok_or("`result_offset` is missing")? as usize);
        cells += n0 * n1;
    }
    Ok((staged, result_offsets, at, cells))
}

fn q_request(server: &Server, req: &Value, attached: &mut HashMap<String, Shared>) -> Result<Value, String> {
    let name = req["model"].as_str().ok_or("`model` is missing")?;
    let arm = server
        .q_arms
        .iter()
        .find(|a| a.name == name)
        .ok_or(format!("no Q arm named {name:?}; have {:?}", server.q_arms.iter().map(|a| &a.name).collect::<Vec<_>>()))?;
    if req["op"].as_str() == Some("describe_q") {
        return Ok(json!({
            "ok": true, "files": [arm.file], "fingerprint": arm.net.fingerprint,
            "properties": arm.net.properties, "sha256": [arm.net.sha256],
        }));
    }
    let items: Vec<&Value> = match req["items"].as_array() {
        Some(list) => list.iter().collect(),
        None => vec![req],
    };
    let mut needed = 0usize;
    for item in &items {
        let rows = item["shape"].as_array().map(|s| s[0].as_u64().unwrap_or(0) * s[1].as_u64().unwrap_or(0)).unwrap_or(0);
        needed = needed.max(item["result_offset"].as_u64().unwrap_or(0) as usize + rows as usize * 8);
        for e in item["layout"].as_array().into_iter().flatten() {
            needed = needed.max(e["offset"].as_u64().unwrap_or(0) as usize + e["nbytes"].as_u64().unwrap_or(0) as usize);
        }
    }
    let shared = attach(attached, req["shm"].as_str().ok_or("`shm` is missing")?, needed)?;
    let geom = server.geometry;
    let waiting = Instant::now();
    let mut slot = server.take_q_slot();
    server.stats.q_slot_wait_ns.fetch_add(waiting.elapsed().as_nanos() as u64, Relaxed);
    let mut note: Option<String> = None;
    let result = (|| -> Result<(), String> {
        let started = Instant::now();
        let (staged, result_offsets, used, cells) = stage_q(&mut slot, shared, geom, &items)?;
        server.stats.q_copy_ns.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        let on_card = Instant::now();
        let graphs = server.q_mode != QMode::Eager;
        let (got, fell_back) = slot.matrices(&server.gpu, &arm.net, &staged, used, cells, graphs)?;
        let mut values = got.to_vec();
        server.stats.q_gpu_ns.fetch_add(on_card.elapsed().as_nanos() as u64, Relaxed);
        if let Some(why) = fell_back {
            // IKA-473: the graph road failed and the eager road answered; said in the reply and,
            // for the first few, in the log.
            if server.stats.q_fallbacks.fetch_add(1, Relaxed) < 5 {
                eprintln!("  Q graphs failed, answered eagerly: {why}");
            }
            note = Some(format!("the Q graphs failed and the request was answered eagerly: {why}"));
        }
        // IKA-473's control (the counting build only, `POKEURAOU_Q_GRAPH_FAULT=ulp`): one ULP on
        // the first cell of the graph road's answer. The games see it; the check does not, because
        // it hands back the eager road's answer.
        #[cfg(feature = "served-report")]
        if graphs && std::env::var("POKEURAOU_Q_GRAPH_FAULT").as_deref() == Ok("ulp") && !values.is_empty() {
            values[0] = f64::from_bits(values[0].to_bits() + 1);
        }
        if server.q_mode == QMode::Check {
            // IKA-473: the eager road on the same staged arrays, every cell compared bit for bit.
            let (eager, _) = slot.matrices(&server.gpu, &arm.net, &staged, used, cells, false)?;
            let differ = values.iter().zip(eager).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            server.stats.q_checked.fetch_add(cells as u64, Relaxed);
            server.stats.q_differ.fetch_add(differ as u64, Relaxed);
            values = eager.to_vec();
        }
        for (item, at) in staged.iter().zip(&result_offsets) {
            let bytes: Vec<u8> =
                values[item.cells_at..item.cells_at + item.n0 * item.n1].iter().flat_map(|v| v.to_le_bytes()).collect();
            shared.write_at(*at, &bytes).map_err(|e| e.to_string())?;
        }
        Ok(())
    })();
    server.give_q_slot(slot);
    result?;
    server.stats.q_served.fetch_add(items.len() as u64, Relaxed);
    server.stats.q_requests.fetch_add(1, Relaxed);
    Ok(match note {
        Some(note) => json!({ "ok": true, "note": note }),
        None => json!({ "ok": true }),
    })
}

fn error_reply(message: impl std::fmt::Display) -> Value {
    json!({ "ok": false, "error": message.to_string() })
}

struct Item {
    offset: usize,
    dtype: String,
    shape: Vec<usize>,
}

fn layout_of(req: &Value) -> Result<(Vec<Item>, usize), String> {
    let layout = req["layout"].as_array().ok_or("`layout` is missing")?;
    let mut items: Vec<Option<Item>> = (0..8).map(|_| None).collect();
    let mut needed = 0usize;
    for entry in layout {
        let name = entry["name"].as_str().ok_or("a layout entry without a name")?;
        let Some(k) = ARRAYS.iter().position(|a| *a == name) else { continue };
        let offset = entry["offset"].as_u64().ok_or("layout `offset`")? as usize;
        let nbytes = entry["nbytes"].as_u64().ok_or("layout `nbytes`")? as usize;
        let shape = entry["shape"]
            .as_array()
            .ok_or("layout `shape`")?
            .iter()
            .map(|n| n.as_u64().unwrap_or(0) as usize)
            .collect();
        let dtype = entry["dtype"].as_str().ok_or("layout `dtype`")?.to_string();
        needed = needed.max(offset + nbytes);
        items[k] = Some(Item { offset, dtype, shape });
    }
    let items = items
        .into_iter()
        .enumerate()
        .map(|(k, i)| i.ok_or(format!("the layout has no `{}`", ARRAYS[k])))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((items, needed))
}

/// Rows [first, first + n) of every array into the slot's pinned inputs.
fn fill(slot: &mut Slot, shared: &mut Shared, items: &[Item], first: usize, n: usize) -> Result<(), String> {
    let geom = slot.geometry();
    let row_bytes = geom.row_bytes();
    for (k, item) in items.iter().enumerate() {
        let ints = k < 4;
        let wide = match (ints, item.dtype.as_str()) {
            (true, "<i4") | (false, "<f4") => false,
            (true, "<i8") => true,
            (_, other) => return Err(format!("`{}` has dtype {other}", ARRAYS[k])),
        };
        let per_row: usize = item.shape.iter().skip(1).product();
        let elem = if wide { 8 } else { 4 };
        if per_row * 4 != row_bytes[k] {
            return Err(format!(
                "`{}` has rows of {per_row} values; this server's encoder has {}",
                ARRAYS[k],
                row_bytes[k] / 4
            ));
        }
        let at = item.offset + first * per_row * elem;
        if wide {
            let mut raw = vec![0u8; n * per_row * 8];
            shared.read_at(at, &mut raw).map_err(|e| e.to_string())?;
            let out = slot.input(k, 0, n);
            for (dst, src) in out.chunks_exact_mut(4).zip(raw.chunks_exact(8)) {
                let v = i64::from_le_bytes(src.try_into().unwrap());
                dst.copy_from_slice(&(v as i32).to_le_bytes());
            }
        } else {
            shared.read_at(at, slot.input(k, 0, n)).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn attach<'a>(
    attached: &'a mut HashMap<String, Shared>,
    name: &str,
    needed: usize,
) -> Result<&'a mut Shared, String> {
    let stale = attached.get(name).is_none_or(|s| s.capacity() < needed);
    if stale {
        attached.remove(name);
        let block = Shared::attach(name, needed).ok_or(format!("no shared block named {name}"))?;
        attached.insert(name.to_string(), block);
    }
    Ok(attached.get_mut(name).unwrap())
}

/// `payoff.HP_SHARE` of one row, from the encoding (IKA-460 step 4): each side's remaining HP
/// (the live members' HP, each rounded as `encode.py` rounds it) over its total, side 0's share
/// of the two; 1/2 when neither has any. `mon` is the row's `[2][m][wm]` floats, `mask` its
/// `[2][m]`.
fn hp_share_row(mon: &[f32], mask: &[f32], m: usize, wm: usize) -> f64 {
    use crate::encode::{MON_FAINTED, MON_HP_FRACTION, MON_HP_SCALE, MON_MAXHP_SCALED};
    let mut remaining = [0.0f64; 2];
    for (side, share) in remaining.iter_mut().enumerate() {
        let (mut live, mut total) = (0.0f64, 0.0f64);
        for k in 0..m {
            if mask[side * m + k] <= 0.0 {
                continue;
            }
            let row = &mon[(side * m + k) * wm..(side * m + k + 1) * wm];
            let maxhp = (row[MON_MAXHP_SCALED] as f64 * MON_HP_SCALE).round_ties_even();
            let hp = (row[MON_HP_FRACTION] as f64 * maxhp).round_ties_even();
            total += maxhp;
            if row[MON_FAINTED] <= 0.0 {
                live += hp;
            }
        }
        *share = if total > 0.0 { live / total } else { 0.0 };
    }
    let both = remaining[0] + remaining[1];
    if both > 0.0 { remaining[0] / both } else { 0.5 }
}

/// Op `score` on an hp-share arm: no net, the answer is read off the shared block's `mon` and
/// `mask` arrays (rows of `<f4`), on the CPU.
fn score_hp_share(
    server: &Server,
    req: &Value,
    attached: &mut HashMap<String, Shared>,
) -> Result<Value, String> {
    let rows = req["rows"].as_u64().ok_or("`rows` is missing")? as usize;
    let result_offset = req["result_offset"].as_u64().ok_or("`result_offset` is missing")? as usize;
    let (items, needed) = layout_of(req)?;
    let needed = needed.max(result_offset + rows * 8);
    let shared = attach(attached, req["shm"].as_str().ok_or("`shm` is missing")?, needed)?;
    let (m, wm) = (server.geometry.m, server.geometry.wm);
    let (mon_item, mask_item) = (&items[4], &items[5]);
    if mon_item.dtype != "<f4" || mask_item.dtype != "<f4" {
        return Err(format!("hp-share reads `<f4` mon and mask, not {} and {}", mon_item.dtype, mask_item.dtype));
    }
    if mon_item.shape.iter().skip(1).product::<usize>() != 2 * m * wm {
        return Err(format!("`mon` has rows of {} values; this server's encoder has {}",
                           mon_item.shape.iter().skip(1).product::<usize>(), 2 * m * wm));
    }
    let mut mon_bytes = vec![0u8; rows * 2 * m * wm * 4];
    let mut mask_bytes = vec![0u8; rows * 2 * m * 4];
    shared.read_at(mon_item.offset, &mut mon_bytes).map_err(|e| e.to_string())?;
    shared.read_at(mask_item.offset, &mut mask_bytes).map_err(|e| e.to_string())?;
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    };
    let (mon, mask) = (floats(&mon_bytes), floats(&mask_bytes));
    let mut out = Vec::with_capacity(rows * 8);
    for r in 0..rows {
        let value = hp_share_row(
            &mon[r * 2 * m * wm..(r + 1) * 2 * m * wm],
            &mask[r * 2 * m..(r + 1) * 2 * m],
            m,
            wm,
        );
        out.extend_from_slice(&value.to_le_bytes());
    }
    shared.write_at(result_offset, &out).map_err(|e| e.to_string())?;
    server.stats.requests.fetch_add(1, Relaxed);
    server.stats.rows.fetch_add(rows as u64, Relaxed);
    Ok(json!({ "ok": true, "rows": rows }))
}

fn score(server: &Server, req: &Value, attached: &mut HashMap<String, Shared>) -> Result<Value, String> {
    let started = Instant::now();
    let name = req["model"].as_str().ok_or("`model` is missing")?;
    if server.hp_arms.iter().any(|a| a == name) {
        return score_hp_share(server, req, attached);
    }
    let arm = server
        .arms
        .iter()
        .find(|a| a.name == name)
        .ok_or(format!("no model named {name:?}; have {:?}", server.arms.iter().map(|a| &a.name).collect::<Vec<_>>()))?;
    let rows = req["rows"].as_u64().ok_or("`rows` is missing")? as usize;
    let result_offset = req["result_offset"].as_u64().ok_or("`result_offset` is missing")? as usize;
    let (items, needed) = layout_of(req)?;
    let needed = needed.max(result_offset + rows * 8);
    let shared = attach(attached, req["shm"].as_str().ok_or("`shm` is missing")?, needed)?;
    if rows == 0 {
        return Ok(json!({ "ok": true, "rows": 0 }));
    }
    let waiting = Instant::now();
    let mut slot = server.take_slot();
    let waited = waiting.elapsed().as_nanos() as u64;
    server.stats.slot_wait_ns.fetch_add(waited, Relaxed);
    arm.stats.slot_wait_ns.fetch_add(waited, Relaxed);
    let done = (|| -> Result<(), String> {
        let mut first = 0;
        while first < rows {
            let n = (rows - first).min(MAX_ROWS);
            let copied = Instant::now();
            fill(&mut slot, shared, &items, first, n)?;
            server.stats.copy_ns.fetch_add(copied.elapsed().as_nanos() as u64, Relaxed);
            let on_card = Instant::now();
            let values = slot.score(arm.road, n)?;
            let card = on_card.elapsed().as_nanos() as u64;
            server.stats.gpu_ns.fetch_add(card, Relaxed);
            arm.stats.gpu_ns.fetch_add(card, Relaxed);
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            shared.write_at(result_offset + first * 8, &bytes).map_err(|e| e.to_string())?;
            first += n;
        }
        Ok(())
    })();
    server.give_slot(slot);
    done?;
    server.stats.requests.fetch_add(1, Relaxed);
    server.stats.rows.fetch_add(rows as u64, Relaxed);
    arm.stats.requests.fetch_add(1, Relaxed);
    arm.stats.rows.fetch_add(rows as u64, Relaxed);
    server.stats.handled_ns.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    Ok(json!({ "ok": true, "rows": rows }))
}

/// Op "stages": the same request as `score` (at most MAX_ROWS rows) plus `stage_offset`;
/// the first net's every step is written there as float32, each at a 64-byte boundary.
fn stages(server: &Server, req: &Value, attached: &mut HashMap<String, Shared>) -> Result<Value, String> {
    let name = req["model"].as_str().ok_or("`model` is missing")?;
    let arm = server.arms.iter().find(|a| a.name == name).ok_or(format!("no model named {name:?}"))?;
    let rows = req["rows"].as_u64().ok_or("`rows` is missing")? as usize;
    if rows == 0 || rows > MAX_ROWS {
        return Err(format!("stages takes 1..={MAX_ROWS} rows"));
    }
    let mut at = req["stage_offset"].as_u64().ok_or("`stage_offset` is missing")? as usize;
    let (items, needed) = layout_of(req)?;
    let capacity = req["stage_bytes"].as_u64().unwrap_or(0) as usize;
    let shared = attach(attached, req["shm"].as_str().ok_or("`shm` is missing")?, needed.max(at + capacity))?;
    let mut slot = server.take_slot();
    let result = (|| {
        fill(&mut slot, shared, &items, 0, rows)?;
        let road = &server.roads[arm.road];
        slot.stages(&server.gpu, &road.nets, rows, road.gemm)
    })();
    server.give_slot(slot);
    let mut listed = Vec::new();
    for (stage, width, values) in result? {
        at = (at + 63) & !63;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        shared.write_at(at, &bytes).map_err(|e| e.to_string())?;
        listed.push(json!({ "name": stage, "width": width, "offset": at, "count": values.len() }));
        at += bytes.len();
    }
    Ok(json!({ "ok": true, "stages": listed }))
}

fn handle(server: Arc<Server>, stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let Ok(writer_half) = stream.try_clone() else { return };
    let mut reader = BufReader::new(stream);
    let mut writer = writer_half;
    let mut attached: HashMap<String, Shared> = HashMap::new();
    let mut q: Option<(BufReader<TcpStream>, TcpStream)> = None;
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(writer, "{}", error_reply(format!("bad request: {e}")));
                continue;
            }
        };
        let op = request["op"].as_str().unwrap_or("").to_string();
        let reply = match op.as_str() {
            "ping" => Ok(json!({ "ok": true, "models": server.arms.iter().map(|a| a.name.clone())
                .chain(server.hp_arms.iter().cloned()).collect::<Vec<_>>() })),
            // IKA-473: the Q road's counters, for a test that runs the server with
            // POKEURAOU_Q_GRAPHS=check.
            "q_stats" => Ok(json!({
                "ok": true,
                "mode": format!("{:?}", server.q_mode),
                "checked": server.stats.q_checked.load(Relaxed),
                "differ": server.stats.q_differ.load(Relaxed),
                "fallbacks": server.stats.q_fallbacks.load(Relaxed),
                "captured": infer_gpu::Q_CAPTURED.load(Relaxed),
                "captureFailed": infer_gpu::Q_CAPTURE_FAILED.load(Relaxed),
                "requests": server.stats.q_requests.load(Relaxed),
            })),
            "describe" => {
                let mut arms: serde_json::Map<String, Value> =
                    server.arms.iter().map(|a| (a.name.clone(), json!(a.files))).collect();
                for name in &server.hp_arms {
                    arms.insert(name.clone(), json!(["hp-share"]));
                }
                // IKA-FJ: arms that ride another arm's road (the same nets bit for bit).
                let shared: serde_json::Map<String, Value> = server
                    .arms
                    .iter()
                    .filter_map(|a| a.shares.as_ref().map(|s| (a.name.clone(), json!(s))))
                    .collect();
                Ok(json!({ "ok": true, "arms": arms, "shared": shared }))
            }
            "stats" => Ok(stats_json(&server)),
            "score" | "score_segments" => score(&server, &request, &mut attached),
            "stages" => stages(&server, &request, &mut attached),
            "q" | "q_many" | "q_batch" | "describe_q" if !server.q_arms.is_empty() => {
                q_request(&server, &request, &mut attached)
            }
            "q" | "q_many" | "q_batch" | "describe_q" => forward_q(&server, &mut q, line.trim_end()),
            "vp" | "vp_batch" | "describe_vp" => vp_request(&server, &request, &mut attached),
            "vp_stats" => Ok(json!({
                "ok": true,
                "graphs": server.vp_graphs,
                "captured": infer_gpu::VP_CAPTURED.load(Relaxed),
                "captureFailed": infer_gpu::VP_CAPTURE_FAILED.load(Relaxed),
                "requests": server.stats.vp_requests.load(Relaxed),
                "items": server.stats.vp_items.load(Relaxed),
                "actions": server.stats.vp_acts.load(Relaxed),
            })),
            other => Err(format!("unknown op {other:?}")),
        };
        let reply = reply.unwrap_or_else(error_reply);
        let mut text = reply.to_string();
        text.push('\n');
        if writer.write_all(text.as_bytes()).and_then(|_| writer.flush()).is_err() {
            break;
        }
    }
}

/// A Q request, line for line, to the Python server and its answer back.
fn forward_q(
    server: &Server,
    link: &mut Option<(BufReader<TcpStream>, TcpStream)>,
    line: &str,
) -> Result<Value, String> {
    let Some(address) = &server.q_forward else {
        return Err("this server has no Q arm (start it with --q-forward ADDRESS)".into());
    };
    if link.is_none() {
        let stream = TcpStream::connect(address).map_err(|e| format!("Q server at {address}: {e}"))?;
        let _ = stream.set_nodelay(true);
        let writer = stream.try_clone().map_err(|e| e.to_string())?;
        *link = Some((BufReader::new(stream), writer));
    }
    let (reader, writer) = link.as_mut().unwrap();
    let outcome = (|| {
        writer.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        let mut reply = String::new();
        if reader.read_line(&mut reply).map_err(|e| e.to_string())? == 0 {
            return Err("the Q server closed the connection".to_string());
        }
        serde_json::from_str::<Value>(reply.trim()).map_err(|e| e.to_string())
    })();
    if outcome.is_err() {
        *link = None;
    } else {
        server.stats.q_forwarded.fetch_add(1, Relaxed);
    }
    outcome
}

#[cfg(windows)]
pub(crate) fn process_cpu_seconds() -> f64 {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(p: *mut std::ffi::c_void, c: *mut FileTime, e: *mut FileTime, k: *mut FileTime, u: *mut FileTime) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
    // SAFETY: the pseudo-handle is always valid and the four structs are ours.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    let ticks = |t: &FileTime| ((t.high as u64) << 32 | t.low as u64) as f64 * 1e-7;
    ticks(&k) + ticks(&u)
}

#[cfg(not(windows))]
pub(crate) fn process_cpu_seconds() -> f64 {
    0.0
}

/// IKA-FJ: one arm's counters as the report line shows them: requests, on-card ms a request,
/// slot-wait ms a request.
fn arm_line(name: &str, s: &ArmStats) -> String {
    let req = s.requests.load(Relaxed);
    let per = |ns: &AtomicU64| ns.load(Relaxed) as f64 / 1e6 / req.max(1) as f64;
    format!("{name} {req} ({:.2} ms on the card, {:.2} ms waiting)", per(&s.gpu_ns), per(&s.slot_wait_ns))
}

/// IKA-FJ: op `stats`: the server's counters, its pools and each arm's share.
fn stats_json(server: &Server) -> Value {
    let s = &server.stats;
    let ms = |ns: &AtomicU64| ns.load(Relaxed) as f64 / 1e6;
    let arms: serde_json::Map<String, Value> = server.arms.iter().map(|a| (a.name.clone(), a.stats.json())).collect();
    let vp: serde_json::Map<String, Value> = server.vp_arms.iter().map(|a| (a.name.clone(), a.stats.json())).collect();
    json!({
        "ok": true,
        "slots": server.pools[0], "vpSlots": server.pools[1], "qSlots": server.pools[2],
        "forkJoin": format!("{:?}", server.fork_join).to_lowercase(), "roads": server.roads.len(),
        "requests": s.requests.load(Relaxed), "rows": s.rows.load(Relaxed),
        "handledMs": ms(&s.handled_ns), "slotWaitMs": ms(&s.slot_wait_ns), "copyMs": ms(&s.copy_ns),
        "gpuMs": ms(&s.gpu_ns),
        "vpRequests": s.vp_requests.load(Relaxed), "vpGpuMs": ms(&s.vp_gpu_ns), "vpSlotWaitMs": ms(&s.vp_slot_wait_ns),
        "qRequests": s.q_requests.load(Relaxed), "qGpuMs": ms(&s.q_gpu_ns), "qSlotWaitMs": ms(&s.q_slot_wait_ns),
        "arms": arms, "vpArms": vp,
    })
}

/// IKA-FJ: slots a pool holds where `--slots` is not given. Each value+VP slot pair holds its
/// buffers and graphs on the card (about 0.56 GB together for a 2-net VPQ-Base arm with
/// fork-join), so a launcher passes the concurrency it expects; this is the bound for one that
/// does not.
const DEFAULT_SLOTS: usize = 4;
/// The most slots a pool may hold: 12 GB is about 16 value+VP slot pairs of a 2-net VPQ-Base arm.
const MAX_SLOTS: usize = 16;

fn usage() -> ! {
    eprintln!(
        "usage: inference-server --regulation <regulation.json> --arm NAME FILE.rnet [FILE.rnet ...] \
         [--arm ...] [--vpq-arm NAME FILE.rnet [FILE.rnet ...]] [--hp-share-arm NAME] [--q-forward HOST:PORT] \
         [--host H] [--port P] [--slots N] [--vp-slots N] [--q-slots N] [--dll-dir DIR] \
         [--report-every SECONDS]"
    );
    std::process::exit(2);
}

pub fn main(args: &[String]) {
    let mut regulation = None;
    let mut arm_specs: Vec<(String, Vec<String>)> = Vec::new();
    let mut hp_specs: Vec<String> = Vec::new();
    // POKEURAOU_RUST_SERVER_REPORT: seconds between the report lines, for a run that is shorter
    // than a minute (a launcher does not pass --report-every).
    let every = std::env::var("POKEURAOU_RUST_SERVER_REPORT").ok().and_then(|s| s.parse().ok());
    // IKA-473 (the counting build only): POKEURAOU_RUST_SERVER_SLOTS sets the slots where a
    // launcher does not pass --slots, 1 to 8 (every slot holds graphs and buffers on the card).
    #[cfg(feature = "served-report")]
    let slots_env: Option<usize> = std::env::var("POKEURAOU_RUST_SERVER_SLOTS").ok().map(|s| {
        s.parse().ok().filter(|n| (1..=8).contains(n)).unwrap_or_else(|| {
            eprintln!("POKEURAOU_RUST_SERVER_SLOTS is {s:?}; it takes 1 to 8");
            std::process::exit(2)
        })
    });
    #[cfg(not(feature = "served-report"))]
    let slots_env: Option<usize> = None;
    let (mut host, mut port, mut slots, mut report) =
        ("127.0.0.1".to_string(), 0u16, slots_env.unwrap_or(DEFAULT_SLOTS), every.unwrap_or(60.0f64));
    // IKA-FJ: the VP and Q pools default to the value pool's size and to at most 4 (a Q request
    // is rare: one a menu).
    let (mut vp_slots, mut q_slots): (Option<usize>, Option<usize>) = (None, None);
    let mut q_forward = None;
    let mut q_specs: Vec<(String, String)> = Vec::new();
    let mut vpq_specs: Vec<(String, Vec<String>)> = Vec::new();
    let mut dll_dir = None;
    let mut i = 0;
    let value = |i: usize| args.get(i + 1).cloned().unwrap_or_else(|| usage());
    while i < args.len() {
        match args[i].as_str() {
            "--regulation" => {
                regulation = Some(value(i));
                i += 2;
            }
            "--arm" => {
                let name = value(i);
                let mut files = Vec::new();
                i += 2;
                while i < args.len() && !args[i].starts_with("--") {
                    files.push(args[i].clone());
                    i += 1;
                }
                if files.is_empty() {
                    usage();
                }
                arm_specs.push((name, files));
            }
            "--vpq-arm" => {
                let name = value(i);
                let mut files = Vec::new();
                i += 2;
                while i < args.len() && !args[i].starts_with("--") {
                    files.push(args[i].clone());
                    i += 1;
                }
                if files.is_empty() {
                    usage();
                }
                vpq_specs.push((name, files));
            }
            "--hp-share-arm" => {
                hp_specs.push(value(i));
                i += 2;
            }
            "--q-forward" => {
                q_forward = Some(value(i));
                i += 2;
            }
            "--q-arm" => {
                let file = args.get(i + 2).cloned().unwrap_or_else(|| usage());
                q_specs.push((value(i), file));
                i += 3;
            }
            "--host" => {
                host = value(i);
                i += 2;
            }
            "--port" => {
                port = value(i).parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            "--slots" => {
                slots = value(i).parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            "--vp-slots" => {
                vp_slots = Some(value(i).parse().unwrap_or_else(|_| usage()));
                i += 2;
            }
            "--q-slots" => {
                q_slots = Some(value(i).parse().unwrap_or_else(|_| usage()));
                i += 2;
            }
            "--dll-dir" => {
                dll_dir = Some(value(i));
                i += 2;
            }
            "--report-every" => {
                report = value(i).parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            _ => usage(),
        }
    }
    let (Some(regulation), false) = (regulation, arm_specs.is_empty() && hp_specs.is_empty() && vpq_specs.is_empty()) else {
        usage()
    };
    // Where CUDA 12's DLLs are: --dll-dir, else POKEURAOU_CUDA_DLLS, else the bin folder of an
    // installed CUDA 12 Toolkit (`CUDA_PATH_V12_*`), else whatever PATH already holds.
    let toolkit = || {
        let named = std::env::vars()
            .filter(|(k, _)| k.starts_with("CUDA_PATH_V12"))
            .map(|(_, v)| format!("{v}{}bin", std::path::MAIN_SEPARATOR))
            .next();
        // A shell opened before the Toolkit was installed has no such variable: look where
        // its installer puts it.
        named.or_else(|| {
            let root = std::path::Path::new(&std::env::var("ProgramFiles").ok()?)
                .join("NVIDIA GPU Computing Toolkit")
                .join("CUDA");
            let mut found: Vec<_> = std::fs::read_dir(root)
                .ok()?
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("v12"))
                .map(|e| e.path().join("bin"))
                .filter(|p| p.is_dir())
                .collect();
            found.sort();
            found.pop().map(|p| p.to_string_lossy().into_owned())
        })
    };
    if let Some(dir) = dll_dir.or_else(|| std::env::var("POKEURAOU_CUDA_DLLS").ok()).or_else(toolkit) {
        let path = std::env::var("PATH").unwrap_or_default();
        let sep = if cfg!(windows) { ";" } else { ":" };
        std::env::set_var("PATH", format!("{dir}{sep}{path}"));
    }
    let started = Instant::now();
    let reg = Reg::load(&regulation).unwrap_or_else(|e| {
        eprintln!("regulation: {e}");
        std::process::exit(1);
    });
    let widths = Encoder::new(&reg).widths;
    let geom = Geometry { m: widths.mons_per_side, wm: widths.mon, ws: widths.side, wf: widths.field };
    // cudarc panics when a library is not found; say what to do about it instead.
    let gpu = std::panic::catch_unwind(|| Gpu::new(0)).unwrap_or_else(|_| {
        Err("CUDA 12's DLLs (nvrtc64_120_0, cublas64_12) were not found: pass --dll-dir, or set \
             POKEURAOU_CUDA_DLLS, or install the CUDA 12 Toolkit"
            .to_string())
    });
    let gpu = gpu.unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let v = &gpu.versions;
    eprintln!(
        "  GPU {} (compute {}.{}), driver {}.{}, NVRTC {}.{}, cuBLAS {}.{}.{}",
        v.device,
        v.capability.0,
        v.capability.1,
        v.driver / 1000,
        (v.driver % 1000) / 10,
        v.nvrtc.0,
        v.nvrtc.1,
        v.cublas / 10000,
        (v.cublas % 10000) / 100,
        v.cublas % 100
    );
    // The precision of the matrix products (`GemmModes`: POKEURAOU_GEMM, POKEURAOU_GEMM_Q and
    // POKEURAOU_GEMM_ARMS; fp32 unless set).
    let gemm = GemmModes::from_env().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    for (name, _) in &gemm.arms {
        if !arm_specs.iter().chain(&vpq_specs).any(|(a, _)| a == name) {
            eprintln!("POKEURAOU_GEMM_ARMS names {name:?}, which is not a value arm of this server");
            std::process::exit(2)
        }
    }
    let stream = gpu.ctx.new_stream().expect("a stream");
    // IKA-FJ: when an ensemble's members run at once on each slot's side streams
    // (`POKEURAOU_FORK_JOIN`, `ForkJoin`; the same bits either way, `Slot::run_arm`).
    let fork_join = ForkJoin::from_env().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    for (what, n) in [("--slots", Some(slots)), ("--vp-slots", vp_slots), ("--q-slots", q_slots)] {
        if n.is_some_and(|n| n == 0 || n > MAX_SLOTS) {
            eprintln!("{what} takes 1 to {MAX_SLOTS}");
            std::process::exit(2)
        }
    }
    let vp_slots = vp_slots.unwrap_or(slots);
    let q_slots = q_slots.unwrap_or(slots.min(4));
    // VPQ arms first: the files' trunks are a value arm of the same name (the leaf's road), and
    // the whole nets a policy arm. Their files are kept to tell a value arm of the same nets.
    let mut roads: Vec<Road> = Vec::new();
    let mut road_files: Vec<(String, Vec<rnet::RNet>)> = Vec::new();
    let mut widths = NetWidths::default();
    let mut vp_arms: Vec<VpArm> = Vec::new();
    let mut vpq_arms: Vec<Arm> = Vec::new();
    for (name, files) in &vpq_specs {
        let rnets: Vec<rnet::RNet> = files
            .iter()
            .map(|f| rnet::read(f))
            .collect::<Result<_, _>>()
            .unwrap_or_else(|e| {
                eprintln!("VPQ arm {name}: {e}");
                std::process::exit(1);
            });
        let mut nets = Vec::new();
        for r in &rnets {
            let net = Net::upload(&stream, r).unwrap_or_else(|e| {
                eprintln!("VPQ arm {name}: {e}");
                std::process::exit(1);
            });
            widths = widths.max(NetWidths::of(&net));
            nets.push(net);
        }
        let vp = VpNet::upload(&stream, &rnets).unwrap_or_else(|e| {
            eprintln!("VPQ arm {name}: {e}");
            std::process::exit(1);
        });
        let sources: Vec<String> = nets.iter().map(|n| n.source.clone()).collect();
        let mode = gemm.of_arm(name);
        vpq_arms.push(Arm { name: name.clone(), files: sources.clone(), road: roads.len(), shares: None, stats: ArmStats::default() });
        roads.push(Road { nets, gemm: mode });
        road_files.push((name.clone(), rnets));
        vp_arms.push(VpArm { name: name.clone(), files: sources, net: vp, gemm: mode, stats: ArmStats::default() });
    }
    // Value arms: one whose files are an existing road's nets bit for bit, in the same order and
    // with the same products, rides that road (no graphs or weights of its own); `describe` still
    // names its own files.
    let mut arms: Vec<Arm> = Vec::new();
    for (name, files) in &arm_specs {
        let rnets: Vec<rnet::RNet> = files
            .iter()
            .map(|f| rnet::read(f))
            .collect::<Result<_, _>>()
            .unwrap_or_else(|e| {
                eprintln!("arm {name}: {e}");
                std::process::exit(1);
            });
        let mode = gemm.of_arm(name);
        let same = road_files.iter().position(|(_, held)| {
            held.len() == rnets.len() && held.iter().zip(&rnets).all(|(a, b)| rnet::same_value_net(a, b))
        });
        let sources: Vec<String> = rnets.iter().map(|r| r.source.clone()).collect();
        if let Some(road) = same.filter(|&r| roads[r].gemm == mode) {
            let owner = road_files[road].0.clone();
            arms.push(Arm { name: name.clone(), files: sources, road, shares: Some(owner), stats: ArmStats::default() });
            continue;
        }
        let mut nets = Vec::new();
        for r in &rnets {
            let net = Net::upload(&stream, r).unwrap_or_else(|e| {
                eprintln!("arm {name}: {e}");
                std::process::exit(1);
            });
            widths = widths.max(NetWidths::of(&net));
            nets.push(net);
        }
        arms.push(Arm { name: name.clone(), files: sources, road: roads.len(), shares: None, stats: ArmStats::default() });
        roads.push(Road { nets, gemm: mode });
        road_files.push((name.clone(), rnets));
    }
    drop(road_files);
    // `describe`, `ping` and the log list the value arms, then the VPQ arms, as before.
    arms.extend(vpq_arms);
    stream.synchronize().expect("weights uploaded");
    let members = if fork_join == ForkJoin::Off { 1 } else { roads.iter().map(|r| r.nets.len()).max().unwrap_or(1) };
    let mut pool = Vec::new();
    // A server of hp-share arms alone has no net to score on the card: no slots.
    for _ in 0..(if roads.is_empty() { 0 } else { slots }) {
        let mut slot = Slot::new(&gpu, geom, roads.len(), widths, members, fork_join.value_min_rows()).unwrap_or_else(|e| {
            eprintln!("slot: {e}");
            std::process::exit(1);
        });
        for road in &roads {
            slot.capture_arm(&gpu, &road.nets, road.gemm).unwrap_or_else(|e| {
                eprintln!("capture: {e}");
                std::process::exit(1);
            });
        }
        pool.push(slot);
    }
    // Q arms (--q-arm NAME FILE.rnet): the net on the card, and slots of their own.
    let mut q_arms: Vec<QArm> = Vec::new();
    for (name, file) in &q_specs {
        let r = rnet::read(file).unwrap_or_else(|e| {
            eprintln!("Q arm {name}: {e}");
            std::process::exit(1);
        });
        let shown = if !r.source.is_empty() {
            r.source.clone()
        } else {
            Path::new(file).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
        };
        let net = QNet::upload(&stream, &r).unwrap_or_else(|e| {
            eprintln!("Q arm {name}: {e}");
            std::process::exit(1);
        });
        q_arms.push(QArm { name: name.clone(), file: shown, net });
    }
    stream.synchronize().expect("Q weights uploaded");
    let mut q_pool = Vec::new();
    if let Some(first) = q_arms.first() {
        for _ in 0..q_slots {
            q_pool.push(QSlot::new(&gpu, geom, &first.net, gemm.q).unwrap_or_else(|e| {
                eprintln!("Q slot: {e}");
                std::process::exit(1);
            }));
        }
        for arm in &q_arms {
            if arm.net.widths() != first.net.widths() {
                eprintln!("Q arms {} and {} differ in width; one server holds Q arms of one shape", first.name, arm.name);
                std::process::exit(1);
            }
        }
    }
    let mut vp_pool = Vec::new();
    if !vp_arms.is_empty() {
        let sizes = vp_arms.iter().fold(VpSizes::default(), |a, arm| a.max(arm.net.sizes()));
        for _ in 0..vp_slots {
            vp_pool.push(VpSlot::new(&gpu, geom, sizes, fork_join.vp()).unwrap_or_else(|e| {
                eprintln!("VP slot: {e}");
                std::process::exit(1);
            }));
        }
    }
    let vp_graphs = match std::env::var("POKEURAOU_VP_GRAPHS").as_deref() {
        Err(_) | Ok("1") => true,
        Ok("0") => false,
        Ok(other) => {
            eprintln!("POKEURAOU_VP_GRAPHS is {other:?}; it takes 0 or 1");
            std::process::exit(2)
        }
    };
    let pools = [pool.len(), vp_pool.len(), q_pool.len()];
    let server = Arc::new(Server {
        vp_arms,
        vp_slots: Mutex::new(vp_pool),
        vp_free: Condvar::new(),
        vp_graphs,
        gpu,
        arms,
        roads,
        q_arms,
        hp_arms: hp_specs,
        q_slots: Mutex::new(q_pool),
        q_free: Condvar::new(),
        geometry: geom,
        slots: Mutex::new(pool),
        free: Condvar::new(),
        q_forward,
        stats: Stats::default(),
        q_mode: QMode::from_env().unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        }),
        pools,
        fork_join,
    });
    let listener = TcpListener::bind((host.as_str(), port)).unwrap_or_else(|e| {
        eprintln!("bind: {e}");
        std::process::exit(1);
    });
    let address = listener.local_addr().expect("address");
    // First line of stdout, as the Python server does.
    println!("{address}");
    let _ = std::io::stdout().flush();
    for arm in &server.arms {
        let road = &server.roads[arm.road];
        eprintln!(
            "  arm {}: {}{}{}{}",
            arm.name,
            arm.files.join(", "),
            if road.nets.len() > 1 { " (ensemble, logits averaged)" } else { "" },
            if road.gemm == GemmMode::Fp32 { String::new() } else { format!("; products {:?}", road.gemm) },
            match &arm.shares {
                Some(owner) => format!("; the same nets bit for bit as arm {owner}'s, scored on its graphs"),
                None => String::new(),
            }
        );
    }
    for name in &server.hp_arms {
        eprintln!("  arm {name}: hp-share (read off the encoding, no net)");
    }
    for arm in &server.vp_arms {
        eprintln!(
            "  VPQ arm {}: {} ({}; V and every action's policy logit the members' mean logits){}",
            arm.name,
            arm.files.join(", "),
            if arm.net.properties { "properties" } else { "no properties" },
            if server.vp_graphs { "" } else { "; eager (POKEURAOU_VP_GRAPHS=0)" }
        );
    }
    for arm in &server.q_arms {
        eprintln!(
            "  Q arm {}: {} (sha256 {}){}",
            arm.name,
            arm.file,
            &arm.net.sha256.chars().take(12).collect::<String>(),
            if gemm.q == GemmMode::Fp32 { String::new() } else { format!("; products {:?}", gemm.q) }
        );
    }
    eprintln!(
        "  {} slots x {} graphs a net-set ({} net-sets), {} VP slots, {} Q slots; ensembles {}; ready in {:.1} s; Q requests {}",
        pools[0],
        infer_gpu::BUCKETS,
        server.roads.len(),
        pools[1],
        pools[2],
        match fork_join {
            ForkJoin::Off => "one net after another (POKEURAOU_FORK_JOIN=0)".to_string(),
            ForkJoin::On => format!(
                "at once (fork-join) in value graphs of up to {FORK_MAX_ROWS} rows and VP graphs of up to {VP_FORK_MAX_ACTS} actions"
            ),
            ForkJoin::Auto => format!(
                "at once (fork-join) in value graphs of {FORK_MIN_ROWS} to {FORK_MAX_ROWS} rows and VP graphs of up to \
                 {VP_FORK_MAX_ACTS} actions"
            ),
        },
        started.elapsed().as_secs_f64(),
        if !server.q_arms.is_empty() {
            "answered here".to_string()
        } else {
            server.q_forward.as_deref().map(|a| format!("forwarded to {a}")).unwrap_or("refused".into())
        }
    );
    if report > 0.0 {
        let server = server.clone();
        std::thread::spawn(move || {
            let mut last = (0u64, 0u64, 0.0f64);
            loop {
                std::thread::sleep(Duration::from_secs_f64(report));
                let s = &server.stats;
                let (req, rows) = (s.requests.load(Relaxed), s.rows.load(Relaxed));
                let cpu = process_cpu_seconds();
                let per = |ns: &AtomicU64| ns.load(Relaxed) as f64 / 1e6 / req.max(1) as f64;
                let q_req = s.q_requests.load(Relaxed);
                let per_q = |ns: &AtomicU64| ns.load(Relaxed) as f64 / 1e6 / q_req.max(1) as f64;
                eprintln!(
                    "  {req} requests, {rows} rows ({} since the last line); per request {:.2} ms in all, \
                     {:.2} ms waiting for a slot, {:.2} ms copying, {:.2} ms on the card; Q items {}; \
                     Q requests {}, per Q request {:.2} ms copying, {:.2} ms on the card; \
                     Q {:?}, cells checked {}, differing {}, answered eagerly after a graph failed {}; \
                     VP requests {}, positions {}, actions {}, per VP request {:.2} ms copying, {:.2} ms on the card; \
                     process CPU {:.1} s (+{:.1})",
                    req - last.0,
                    per(&s.handled_ns),
                    per(&s.slot_wait_ns),
                    per(&s.copy_ns),
                    per(&s.gpu_ns),
                    s.q_forwarded.load(Relaxed) + s.q_served.load(Relaxed),
                    q_req,
                    per_q(&s.q_copy_ns),
                    per_q(&s.q_gpu_ns),
                    server.q_mode,
                    s.q_checked.load(Relaxed),
                    s.q_differ.load(Relaxed),
                    s.q_fallbacks.load(Relaxed),
                    s.vp_requests.load(Relaxed),
                    s.vp_items.load(Relaxed),
                    s.vp_acts.load(Relaxed),
                    s.vp_copy_ns.load(Relaxed) as f64 / 1e6 / s.vp_requests.load(Relaxed).max(1) as f64,
                    s.vp_gpu_ns.load(Relaxed) as f64 / 1e6 / s.vp_requests.load(Relaxed).max(1) as f64,
                    cpu,
                    cpu - last.2
                );
                // IKA-FJ: each arm's share, and the VP and Q pools' waits.
                let named = |list: Vec<String>| if list.is_empty() { "none".to_string() } else { list.join(", ") };
                let value_arms = server.arms.iter().map(|a| arm_line(&a.name, &a.stats)).collect();
                let vp_arms = server.vp_arms.iter().map(|a| arm_line(&a.name, &a.stats)).collect();
                let vp_req = s.vp_requests.load(Relaxed).max(1) as f64;
                eprintln!(
                    "  value arms: {}; VP arms: {}; per VP request {:.2} ms waiting for a VP slot; per Q request \
                     {:.2} ms waiting for a Q slot",
                    named(value_arms),
                    named(vp_arms),
                    s.vp_slot_wait_ns.load(Relaxed) as f64 / 1e6 / vp_req,
                    per_q(&s.q_slot_wait_ns)
                );
                last = (req, rows, cpu);
            }
        });
    }
    for stream in listener.incoming().flatten() {
        let server = server.clone();
        std::thread::spawn(move || {
            handle(server, stream);
            crate::thread_done();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::hp_share_row;
    use crate::encode::{MON_FAINTED, MON_HP_FRACTION, MON_HP_SCALE, MON_MAXHP_SCALED};

    const WM: usize = MON_FAINTED + 2;

    /// One row of `m` members a side: `(hp fraction, max HP, fainted)` per member.
    fn row(sides: [&[(f32, f64, bool)]; 2], m: usize) -> (Vec<f32>, Vec<f32>) {
        let mut mon = vec![0.0f32; 2 * m * WM];
        let mut mask = vec![0.0f32; 2 * m];
        for (s, members) in sides.iter().enumerate() {
            for (k, (fraction, maxhp, fainted)) in members.iter().enumerate() {
                let at = (s * m + k) * WM;
                mon[at + MON_HP_FRACTION] = *fraction;
                mon[at + MON_MAXHP_SCALED] = (*maxhp / MON_HP_SCALE) as f32;
                mon[at + MON_FAINTED] = if *fainted { 1.0 } else { 0.0 };
                mask[s * m + k] = 1.0;
            }
        }
        (mon, mask)
    }

    #[test]
    fn the_share_is_the_live_hp_over_the_total_hp_of_each_side() {
        // Side 0: 100 of 100 and a fainted 200; side 1: half of 200 and 100 of 100.
        let (mon, mask) = row(
            [&[(1.0, 100.0, false), (0.0, 200.0, true)], &[(0.5, 200.0, false), (1.0, 100.0, false)]],
            4,
        );
        let got = hp_share_row(&mon, &mask, 4, WM);
        let (a, b) = (100.0 / 300.0, 200.0 / 300.0);
        assert!((got - a / (a + b)).abs() < 1e-12, "{got}");
        // The control that can fail: the fainted member's HP does not count, a live one's does.
        let (mon, mask) = row([&[(1.0, 100.0, false)], &[(1.0, 100.0, false)]], 4);
        assert_eq!(hp_share_row(&mon, &mask, 4, WM), 0.5);
        let (mon, mask) = row([&[(0.5, 100.0, false)], &[(1.0, 100.0, false)]], 4);
        assert!(hp_share_row(&mon, &mask, 4, WM) < 0.5);
    }

    #[test]
    fn nothing_alive_on_either_side_is_one_half() {
        let (mon, mask) = row([&[(0.0, 100.0, true)], &[(0.0, 100.0, true)]], 4);
        assert_eq!(hp_share_row(&mon, &mask, 4, WM), 0.5);
    }
}
