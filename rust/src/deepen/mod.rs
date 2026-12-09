//! IKA-464: a move's best-first deepening, in the port (`deepen.py`'s ``m...sallh`` reading).
//!
//! A person's move (`humanplay.solve_move`) and the analysis mode read the depth-1 node and
//! then spend the rest of the budget a step at a time (the `batch` best cells, eight by default),
//! best first, re-solving the tree once after every step, so that wherever the budget stops the last equilibrium is an answer. Here the
//! whole read is the port's: the root's matrices (`beliefplan::belief_node`), the tree, the
//! priorities, the turns of the refined cells, the children's menus by the Q
//! (`qmenus::menus_of`), the children's matrices on the inference server, every LP (`lp.rs`)
//! and the root's swap oracle. The caller starts a read, runs it in slices of wall time or of
//! counted cells, and ends it:
//!
//! ```text
//! { "kind": "deepenStart",
//!   "node": B,                       // a `beliefNode` request (positions, jobs, server, ...)
//!   "side": s,                       // whose game is read
//!   "menus": [A0, A1],               // the root's menus, side 0's and side 1's (`Act` codes)
//!   "weights": [w..],                // the other side's completions (its jobs, in order)
//!   "outside": [A0, A1] | null,      // the swap oracle's candidates (`sall`: every legal action)
//!   "levels": L, "discount": d | null, "branches": 3, "childWidth": 8, "batch": K,
//!   "replace": bool,                // IKA-476: a branch owing a replacement read after it (default true)
//!   "decided": t,                   // stop on a decided root: every equilibrium cell's d(1 - d) < t
//!                                   // (default `DECIDED`, 1e-6; 0: off); the snapshot's `decided`
//!   "childOracle": { "base", "pool", "rounds", "tol"? } | null,  // H2's eager child oracle (off)
//!   "childCache": bool,             // H5: a child met again in the read is copied (default false)
//!   "qServer": S, "properties": bool, "megaFromSlots": bool }
//! { "kind": "deepenRun", "id": n, "ms": t?, "cells": c?, "steps": k?, "grow": [A0, A1]?,
//!   "walk": bool?,                   // false: the lines of the last walk (default true)
//!   "batch": k? }                    // this slice's steps refine at most k cells
//! { "kind": "deepenEnd", "id": n }
//! ```
//!
//! `deepenStart` and `deepenRun` answer the read as it stands (`snapshot`; `leafRequests` and
//! `qRequests` count the requests the read made of the two servers). `cells` is the
//! read's whole budget in counted cells (a refined cell's turn, each child matrix's cells and
//! each cell the oracle fills), so a read on counted cells is the same read on any machine;
//! `ms` is this slice's wall time; `steps` caps the steps of this slice.
//!
//! **The root** is the side's Bayesian game over the other side's completions (an open root is
//! one completion of weight 1): one row set, a matrix per completion in this side's own
//! orientation (side 1's is side 0's negated transpose). Its cells are (completion, row,
//! column); refining one resolves the turn in that completion's position and reads the
//! branches as if the bench were known (IKA-111's determinization).
//!
//! **One step** (`deepen._expand`): the turn resolved with every branch, the `branches`
//! likeliest kept (IKA-477: with the branches tied with the last kept, and every finished game)
//! and renormalised; a mid-turn replacement read on with the option the owing side's leaf values
//! best (IKA-477); a branch that owes a replacement after a faint replaced by the positions its
//! replacement node's equilibrium plays, solved on the leaf, at its whole probability (IKA-476,
//! IKA-477: no second cut, every draw of the phase); each live branch a child node: each side's `childWidth`
//! best by the Q (the root's `q-nocover` without the cover, IKA-307's ``c<k>``; `deepen.py`'s
//! default was `narrow`'s damage order, which is not in the port), the child's matrix on the
//! inference server and its zero-sum LP. A finished branch is its result. The cell's value is
//! its branches' values, weighted, and every node up to the root is solved again.
//!
//! **A batch** (IKA-467, `batch` K, default 8): a step refines the K best cells, each picked
//! as the best with the ones picked before it in this step set aside. Their turns are resolved
//! one after another, the children's menus of all of them are one `menus_of`, and the
//! children are filled together (`fill_children`): each child's fills are a machine of stages
//! (`ChildRun`: the menus, or under the child oracle the base, the probes and the grown menus),
//! every child's rectangles of a stage resolved and encoded (on the port's cell threads,
//! `par::Pool`, each thread with its own encoder, or on one thread in order) and scored in one
//! request to the leaf's server, so a step asks the server once a stage, not once a fill. They
//! are applied in the order picked, and the tree is solved again once: each node on a refined
//! cell's path, deepest first, once, and the root once. A step's answer is the same at any
//! thread count; K = 1 is the read before IKA-467. Counted once a step: `rootSum` (the root's
//! cells), `childPasses` (one Q request), `guarded` (the first pick's guard). Counted once a
//! refined cell: `refines`, `levelSum`, `expanded`, `refused`. On a budget of counted cells a
//! step adopts its picked cells until the budget is spent and leaves the rest (`cutSteps`), so
//! it passes the budget by one refined cell at most, as a step of one cell does; on a priced
//! budget the caller caps a slice's cells (`deepenRun`'s `batch`).
//!
//! **The priority** is `deepen.py`'s ``bern/gap`` (d(1 - d) over the two actions' regrets plus
//! `GAP_FLOOR`), times the completion's weight at the root; below it a node's cells inherit
//! the parent cell's priority times the branch's weight (times `discount`), scaled by their
//! own signal over the node's best. A node `levels` plies down opens no cell.
//!
//! **The swap oracle** (`deepen._BeliefOracle` with ``swap``): before every step the outside
//! actions are asked against the other side's support; the one that gains most joins the root
//! (its line filled in every completion) and a weightless action of the same side, with no
//! refined cell, leaves.
//!
//! **The child cache** (H5, `childCache`, off by default): a child node is its position's: the
//! Q's menus of the position and the fill on them (under the child oracle, the oracle's too)
//! are the same wherever in the read the position is met. With the cache a step ranks and
//! fills each position the read has not met yet once (two branches of one step that end in the
//! same position share one), and a child met again is a copy of the first, its own node in the
//! tree. The first child of a position the read adopts pays its cells; a copy pays none
//! (`childCache` in the snapshot: `hits`, `misses`, `savedCells`). The key is the position
//! written out (`Position::to_json`, what a cell thread reads its own copy from).
//!
//! **A decided root**: when the oracle has added nothing and every cell the root's equilibrium
//! plays has d(1 - d) below `decided`, the read ends there (`exhausted`, and `decided` in the
//! snapshot): those cells' priority is about 0, and the read would spend its budget off the
//! equilibrium.
//!
//! **Files**: `mod.rs` the read's state (`Read`), its start and the entry points; `solve.rs`
//! the LPs; `tree.rs` the tree, its cells and the values carried up it; `resume.rs` a cell's
//! turn, its replacements and mid-turn pauses; `childfill.rs` the children's fills on the
//! leaf's server (with the child oracle and the cache); `step.rs` a step and the loop;
//! `oracle.rs` the root's swap oracle; `snapshot.rs` the snapshot and the debug answers;
//! `sm/` M-SM below the root.

use crate::legal::{Act, SideAct};
use crate::lp::{self, f64s, f64s_text};
use crate::position::Position;
use crate::reg::Reg;
use crate::resolve::{resolve_turn, Budget, SlotAction};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

mod childfill;
mod oracle;
mod resume;
/// M-SM below the root (Milestone 1A): `smStart`, `smRun`, `smEnd`.
mod sm;
mod snapshot;
mod solve;
mod step;
#[cfg(test)]
mod tests;
mod tree;

use childfill::*;
use resume::*;
use solve::*;
use tree::*;
pub use sm::{sm_run, sm_start};
pub(crate) use sm::sm_decide;

/// `deepen.GAP_FLOOR`.
const GAP_FLOOR: f64 = 1e-3;
/// `deepen.WEIGHTLESS`.
const WEIGHTLESS: f64 = 1e-12;
/// `deepen.ORACLE_TOLERANCE`.
const ORACLE_TOLERANCE: f64 = 1e-6;
/// The strategies' cleaning threshold (`equilibrium.solve`'s).
const EPS: f64 = 1e-9;
/// A support's threshold (`deepen._Oracle._rows`).
const SUPPORT: f64 = 1e-9;
/// Children's Q menus per server request.
const Q_CHUNK: usize = 16;
/// The default of `deepenStart`'s `decided`: a root whose equilibrium plays only cells with
/// d(1 - d) below it is read no further (the game is decided there; every such cell's
/// priority is about 0, and the read spent its budget on cells off the equilibrium).
const DECIDED: f64 = 1e-6;

/// One read: the root, the tree, the oracle, what the caller asked for and what was spent.
struct Read {
    base: Value,
    child_base: Value,
    budget: Budget,
    root: Root,
    nodes: Vec<Child>,
    oracle: Option<Oracle>,
    levels: usize,
    discount: Option<f64>,
    branches: usize,
    child_width: usize,
    q_server: Value,
    properties: bool,
    rules: crate::encode::EncodeRules,
    notes: BTreeSet<String>,
    spent: u64,
    refines: u64,
    fills: u64,
    expanded: u64,
    deepest: usize,
    refused_count: u64,
    guarded: u64,
    /// The lines as the last walk of the tree counted them (`lines`): a snapshot asked not
    /// to walk (`"walk": false`) answers these.
    lines_seen: [u64; 4],
    steps: u64,
    exhausted: bool,
    child_passes: u64,
    child_ranked: u64,
    wait_us: f64,
    grown: u64,
    grown_cells: u64,
    /// The refined cells' nodes' levels, summed per refined cell, and the root's cells, summed
    /// once a step that refined (the step solves the root once: IKA-467; before it a step was
    /// one refined cell) -- `deepen._Meter`'s `levels` and `roots`, which a `Cost` prices.
    level_sum: u64,
    root_sum: u64,
    elapsed: std::time::Duration,
    /// Cells refined in a step (IKA-467).
    batch: usize,
    /// Microseconds in each of `PHASES`.
    phase_us: [f64; 6],
    /// Children filled on the cell threads (`parallelFills`, the positive control).
    parallel_fills: u64,
    /// Steps the budget of counted cells stopped before their last picked cell (`cutSteps`).
    cut: u64,
    /// IKA-476: the live branches the adopted cells kept (`liveBranches`), and those of them
    /// still owing a replacement (`owedBranches`: with `replace` on, only a branch whose
    /// replacement fainted again on entering, as hazards can do; the positive control).
    live_branches: u64,
    owed_branches: u64,
    /// IKA-476: read a branch that owes a replacement after it (`replace`, default on).
    replace: bool,
    /// Branches read after their replacement (`replaced`).
    replaced_count: u64,
    /// IKA-477: mid-turn replacements read on (`resumed`).
    resumed_count: u64,
    /// IKA-477: the root's position, kept once for the read (`held::keep_once`) and let go
    /// at `deepenEnd`.
    root_id: u64,
    /// IKA-477: the iterative reading (`iterative`: the share of a level's first priority below
    /// which the level is spent), the level reached, that level's first priority, and the best
    /// priority the guard held back at the last pick.
    iterative: Option<f64>,
    iter_levels: usize,
    iter_ref: Option<f64>,
    last_blocked: f64,
    /// IKA-477: the notes `resumed` and `replaced` met (the resumed turns' unmodelled effects,
    /// the replacement phases' notes), handed to the cell's notes by `prepare`.
    side_notes: Vec<String>,
    /// The threshold of `decided` (`deepenStart`'s `decided`, default `DECIDED`; 0: off), and
    /// whether the read stopped on a decided root (`decided` in the snapshot).
    decided_below: f64,
    decided: bool,
    /// H2: the eager child oracle (`childOracle`; None: off), and what it did in the adopted
    /// children (`childOracle` in the snapshot).
    child_oracle: Option<ChildOracle>,
    child_oracle_count: ChildOracleCount,
    /// The children's fills' budget and encoding rule (the node's `budget` and `encoding`, as a
    /// child's `beliefNode` request reads them).
    child_budget: Budget,
    child_rules: crate::encode::EncodeRules,
    /// Requests made of the leaf's server (`leafRequests`) and of the Q's (`qRequests`).
    leaf_requests: u64,
    q_requests: u64,
    /// H5: the child cache (`childCache`; None: off).
    child_cache: Option<ChildCache>,
    /// The adopted children's cells folded from a paused turn's tree (`foldedCells`): the
    /// positive control of a test that holds `RectLeaves::matrix` to the `beliefNode` road.
    folded_cells: u64,
    /// M-SM below the root (`smStart`; None: the best-first deepening's tree).
    sm: Option<Box<sm::Sm>>,
}

thread_local! {
    static READS: RefCell<HashMap<u64, Read>> = RefCell::new(HashMap::new());
    static NEXT: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

/// The process's reads started and steps taken: the positive control a test reads.
pub static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn codes(list: &[SideAct]) -> Value {
    Value::Array(list.iter().map(|a| Value::Array(a.iter().map(Act::to_json).collect())).collect())
}

fn read_codes(v: &Value, what: &str) -> Result<Vec<SideAct>, String> {
    v.as_array()
        .ok_or_else(|| format!("{what} is not a list"))?
        .iter()
        .map(|a| {
            a.as_array()
                .ok_or_else(|| format!("{what}: an action is not a list"))?
                .iter()
                .map(|c| Act::from_json(c).ok_or_else(|| format!("{what}: an unreadable slot action {c}")))
                .collect()
        })
        .collect()
}

fn choice(a: &SideAct) -> String {
    crate::legal::choice(a)
}

fn request_actions(list: &[SideAct]) -> Value {
    Value::Array(list.iter().map(|a| Value::Array(a.iter().map(crate::qmenus::act_json).collect())).collect())
}

fn slot_actions(a: &SideAct) -> Vec<SlotAction> {
    a.iter().map(Act::slot_action).collect()
}

/// IKA-477: a position `held::keep_once` kept, let go when this is dropped unless the read
/// that needs it took it over (`take`): a `deepenStart` that fails after keeping its root's
/// position leaves nothing in the store.
struct KeptOnce(Option<u64>);

impl KeptOnce {
    fn take(&mut self) -> u64 {
        self.0.take().expect("a kept position")
    }
}

impl Drop for KeptOnce {
    fn drop(&mut self) {
        if let Some(id) = self.0 {
            crate::held::drop_kept(&[id]);
        }
    }
}

fn start(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value) -> Result<Value, Value> {
    start_with(reg, encoder, value, false)
}

/// `deepenStart`, or with `with_sm` `smStart` (M-SM below the same root).
fn start_with(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value, with_sm: bool) -> Result<Value, Value> {
    let mut read = make_read(reg, encoder, value, with_sm)?;
    let id = NEXT.with(|next| {
        let id = next.get();
        next.set(id + 1);
        id
    });
    let mut answer = if with_sm { sm::first_snapshot(&mut read) } else { read.snapshot(true) };
    answer["id"] = json!(id);
    READS.with(|reads| reads.borrow_mut().insert(id, read));
    STARTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(answer)
}

/// A read as `deepenStart` (or with `with_sm` `smStart`) begins it: the root filled and solved,
/// its position kept under `root_id` (`held::drop_kept` lets it go). Not held in `READS`: the
/// caller holds it (`start_with`, or Milestone 2B-1's self-play read, `sm::sm_decide`).
fn make_read(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value, with_sm: bool) -> Result<Read, Value> {
    let fault = |e: String| json!({ "fault": e });
    let node = value;
    if node["netScoresEnds"].as_bool().unwrap_or(false) {
        return Err(fault("the port's deepening scores a finished game by its result; not with netScoresEnds".into()));
    }
    let side = value["side"].as_u64().filter(|s| *s < 2).ok_or_else(|| fault("deepenStart without a side".into()))? as usize;
    let other_side = 1 - side;
    let menus = value["menus"].as_array().filter(|m| m.len() == 2).ok_or_else(|| fault("deepenStart without two menus".into()))?;
    let lists = [read_codes(&menus[0], "menus[0]").map_err(fault)?, read_codes(&menus[1], "menus[1]").map_err(fault)?];
    if lists[0].is_empty() || lists[1].is_empty() {
        return Err(fault("deepenStart: a menu is empty".into()));
    }
    // The other side's completions: its jobs, renumbered from p0, and nothing of this side's.
    let jobs = node["jobs"].as_array().ok_or_else(|| fault("deepenStart: the node has no jobs".into()))?;
    let mut base = node.clone();
    let mut kept_jobs = Vec::new();
    let mut comps = Vec::new();
    for (idx, job) in jobs.iter().enumerate() {
        if job["side"].as_u64() != Some(other_side as u64) {
            continue;
        }
        comps.push(crate::held::position(&node[format!("p{idx}")]));
        kept_jobs.push(job.clone());
    }
    if comps.is_empty() {
        return Err(fault("deepenStart: no completion of the other side".into()));
    }
    if let Some(map) = base.as_object_mut() {
        map.retain(|k, _| {
            let completion = k.len() > 1 && k.starts_with('p') && k[1..].chars().all(|c| c.is_ascii_digit());
            !completion && !matches!(k.as_str(), "menus" | "outside" | "weights" | "qServer")
        });
    }
    base["jobs"] = Value::Array(kept_jobs);
    base["hidden"][side] = json!([]);
    let root_pos = crate::held::position(&node["position"]);
    let mut root_kept = KeptOnce(Some(crate::held::keep_once(&root_pos)));
    base["position"] = json!({ "held": root_kept.0 });
    let weights: Vec<f64> = value["weights"]
        .as_array()
        .ok_or_else(|| fault("deepenStart without weights".into()))?
        .iter()
        .map(|w| w.as_f64().ok_or_else(|| fault("a weight is not a number".into())))
        .collect::<Result<_, _>>()?;
    if weights.len() != comps.len() {
        return Err(fault(format!("{} weights for {} completions", weights.len(), comps.len())));
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return Err(fault("the completions' weights sum to 0".into()));
    }
    let mut child_base = json!({
        "kind": "beliefNode",
        "budget": node["budget"],
        "hidden": [[], []],
        "carded": [false, false],
        "jobs": [{ "side": 1, "slots": [], "exact": true, "root": true, "pk": [] }],
        "server": node["server"],
        "netScoresEnds": false,
        "patch": node["patch"],
    });
    if let Some(e) = node.get("encoding").filter(|e| !e.is_null()) {
        child_base["encoding"] = e.clone();
    }
    let [l0, l1] = lists;
    let (own, mut other) = if side == 0 { (l0, l1) } else { (l1, l0) };
    // Phase C-1: per-world menus of the other side (a CTS root). Without them every completion
    // plays `other`, as before.
    let (avail, world_cols) = match value.get("theirsByWorld").filter(|t| !t.is_null()) {
        None => (None, None),
        Some(given) => {
            if !with_sm {
                return Err(fault("theirsByWorld is M-SM's (smStart), not deepenStart's".into()));
            }
            if value.get("outside").is_some_and(|o| !o.is_null()) {
                return Err(fault("a CTS root (theirsByWorld) has no swap oracle (outside)".into()));
            }
            let lists = given.as_array().ok_or_else(|| fault("theirsByWorld is a list of menus".into()))?;
            if lists.len() != comps.len() {
                return Err(fault(format!("{} menus in theirsByWorld for {} completions", lists.len(), comps.len())));
            }
            let worlds: Vec<Vec<SideAct>> = lists
                .iter()
                .enumerate()
                .map(|(k, l)| read_codes(l, &format!("theirsByWorld[{k}]")))
                .collect::<Result<_, _>>()
                .map_err(fault)?;
            if worlds.iter().any(Vec::is_empty) {
                return Err(fault("a world's menu in theirsByWorld is empty".into()));
            }
            let (union, avail, world_cols) = union_menus(&worlds);
            // Keep each world's menu 1:1 with `world_cols[k]` (first action per key wins) so
            // `Root::pair_for(k, i, j)` indexes the exact action even if a caller passes duplicates.
            let dedup_worlds: Vec<Vec<SideAct>> = worlds
                .into_iter()
                .map(|list| {
                    let mut seen = HashSet::new();
                    list.into_iter().filter(|a| seen.insert(world_key(a))).collect()
                })
                .collect();
            other = union;
            (Some(avail), Some((world_cols, dedup_worlds)))
        }
    };
    let (world_cols, world_menus) = match world_cols {
        Some((c, m)) => (Some(c), Some(m)),
        None => (None, None),
    };
    let oracle = match value.get("outside").filter(|o| !o.is_null()) {
        None => None,
        Some(outside) => {
            let given = outside.as_array().filter(|o| o.len() == 2).ok_or_else(|| fault("outside is two lists".into()))?;
            let out = [read_codes(&given[0], "outside[0]").map_err(fault)?, read_codes(&given[1], "outside[1]").map_err(fault)?];
            let roles = if side == 0 { [&out[0], &out[1]] } else { [&out[1], &out[0]] };
            let mut candidates: [Vec<SideAct>; 2] = [Vec::new(), Vec::new()];
            for (role, menu) in [(0, &own), (1, &other)] {
                let mut seen = HashSet::new();
                for a in roles[role].iter().chain(menu.iter()) {
                    if seen.insert(choice(a)) {
                        candidates[role].push(a.clone());
                    }
                }
            }
            let cap = 4 * (candidates[0].len() + candidates[1].len()) + 4;
            Some(Oracle {
                candidates,
                ids: HashMap::new(),
                known: HashMap::new(),
                dropped: [HashSet::new(), HashSet::new()],
                left: HashSet::new(),
                cap,
                stalled: false,
                probes: 0,
                probed: 0,
                widened: 0,
                swapped: 0,
            })
        }
    };
    let child_oracle = ChildOracle::from_json(value.get("childOracle")).map_err(fault)?;
    let started = Instant::now();
    let mut read = Read {
        base,
        child_base,
        budget: {
            // IKA-477: a refined cell's turn may split a knock-out a high damage roll makes
            // (`knockouts`): the median roll alone reads such a Pokemon as surviving. The
            // children's matrices are filled at the node's own budget.
            let mut budget = Budget::from_json(&node["budget"]);
            if let Some(k) = value["knockouts"].as_bool() {
                budget.enumerate_knockouts = k;
            }
            budget
        },
        root: Root {
            side,
            own,
            other,
            comps,
            w: weights.iter().map(|w| w / total).collect(),
            prices: Vec::new(),
            eq: Eq { value: 0.0, x: Vec::new(), ys: Vec::new(), row_loss: Vec::new(), col_loss: Vec::new() },
            children: BTreeMap::new(),
            refused: BTreeSet::new(),
            solves: 0,
            avail,
            world_cols,
            world_menus,
        },
        nodes: Vec::new(),
        oracle,
        levels: value["levels"].as_u64().unwrap_or(8) as usize,
        discount: value["discount"].as_f64(),
        branches: value["branches"].as_u64().unwrap_or(3).max(1) as usize,
        child_width: value["childWidth"].as_u64().unwrap_or(8).max(1) as usize,
        q_server: value["qServer"].clone(),
        properties: value["properties"].as_bool().unwrap_or(true),
        rules: crate::encode::EncodeRules { mega_from_slots: value["megaFromSlots"].as_bool().unwrap_or(false) },
        notes: BTreeSet::new(),
        spent: 0,
        refines: 0,
        fills: 0,
        expanded: 0,
        deepest: 0,
        refused_count: 0,
        guarded: 0,
        lines_seen: [0; 4],
        steps: 0,
        exhausted: false,
        child_passes: 0,
        child_ranked: 0,
        wait_us: 0.0,
        grown: 0,
        grown_cells: 0,
        level_sum: 0,
        root_sum: 0,
        elapsed: std::time::Duration::ZERO,
        batch: value["batch"].as_u64().unwrap_or(8).max(1) as usize,
        phase_us: [0.0; 6],
        parallel_fills: 0,
        cut: 0,
        live_branches: 0,
        owed_branches: 0,
        replace: value["replace"].as_bool().unwrap_or(true),
        replaced_count: 0,
        resumed_count: 0,
        root_id: 0,
        iterative: value["iterative"].as_f64().filter(|f| *f > 0.0 && *f < 1.0),
        iter_levels: 1,
        iter_ref: None,
        last_blocked: 0.0,
        side_notes: Vec::new(),
        decided_below: value["decided"].as_f64().filter(|d| d.is_finite() && *d >= 0.0).unwrap_or(DECIDED),
        decided: false,
        child_oracle,
        child_oracle_count: ChildOracleCount::default(),
        child_budget: Budget::from_json(&node["budget"]),
        child_rules: crate::encode::EncodeRules {
            mega_from_slots: node
                .get("encoding")
                .and_then(|e| e.get("megaFromSlots"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        },
        leaf_requests: 0,
        q_requests: 0,
        child_cache: value["childCache"].as_bool().unwrap_or(false).then(ChildCache::default),
        folded_cells: 0,
        sm: None,
    };
    let (own, other) = (read.root.own.clone(), read.root.other.clone());
    read.root.prices = read.root_fill(reg, encoder, &own, &other)?;
    read.fills = 0;
    if !read.root.solve() {
        return Err(fault("the depth-1 game was not solved".into()));
    }
    if with_sm {
        sm::attach(&mut read, value)?;
    }
    read.elapsed = started.elapsed();
    read.root_id = root_kept.take();
    Ok(read)
}

/// `deepenStart`.
pub fn deepen_start(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value) -> Value {
    start(reg, encoder, value).unwrap_or_else(|failed| failed)
}

/// `deepenRun`.
pub fn deepen_run(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value) -> Value {
    let Some(id) = value["id"].as_u64() else {
        return json!({ "fault": "deepenRun without an id" });
    };
    let Some(mut read) = READS.with(|reads| reads.borrow_mut().remove(&id)) else {
        return json!({ "fault": format!("no deepening is held under {id} (the port restarted?)") });
    };
    if read.sm.is_some() {
        READS.with(|reads| reads.borrow_mut().insert(id, read));
        return json!({ "fault": "deepenRun on an M-SM read (smStart): run it with smRun" });
    }
    // IKA-354's widening of the root, asked before the slice (the analysis mode's `grow`).
    let grown = match value.get("grow").and_then(Value::as_array).filter(|g| g.len() == 2) {
        None => Ok(0),
        Some(lists) => match (read_codes(&lists[0], "grow[0]"), read_codes(&lists[1], "grow[1]")) {
            (Ok(a), Ok(b)) => read.grow(reg, encoder, [a, b]),
            (Err(e), _) | (_, Err(e)) => Err(json!({ "fault": e })),
        },
    };
    // IKA-477 (a debugging aid): refine the named root cells first, one step, whatever their
    // priority (`deepenRun`'s `refine`: [[k, i, j], ...]); cells already refined are left.
    let grown = match (grown, value.get("refine").and_then(Value::as_array)) {
        (Ok(g), Some(cells)) => {
            let named: BTreeSet<(usize, usize, usize)> = cells
                .iter()
                .filter_map(|c| c.as_array().filter(|c| c.len() == 3))
                .map(|c| (c[0].as_u64().unwrap_or(0) as usize, c[1].as_u64().unwrap_or(0) as usize, c[2].as_u64().unwrap_or(0) as usize))
                .filter(|cell| {
                    cell.0 < read.root.comps.len()
                        && cell.1 < read.root.m()
                        && cell.2 < read.root.n()
                        && !read.root.children.contains_key(cell)
                        && !read.root.refused.contains(cell)
                })
                .collect();
            let targets: Vec<Target> = named.into_iter().map(Target::Root).collect();
            if targets.is_empty() {
                Ok(g)
            } else {
                read.step(reg, encoder, targets, None).map(|_| g)
            }
        }
        (other, _) => other,
    };
    let got = match grown {
        Ok(_) => read.run(
            reg,
            encoder,
            value["cells"].as_u64(),
            value["ms"].as_f64(),
            value["steps"].as_u64(),
            value["batch"].as_u64().map(|b| b.max(1) as usize),
        ),
        Err(failed) => Err(failed),
    };
    let answer = match got {
        Ok(why) => {
            let mut answer = read.snapshot(value["walk"].as_bool().unwrap_or(true));
            answer["id"] = json!(id);
            answer["stopped"] = json!(why);
            if let Some(cells) = value.get("dump").and_then(Value::as_array) {
                answer["dump"] = Value::Array(cells.iter().map(|c| read.dump(c)).collect());
            }
            if let Some(asks) = value.get("fill").and_then(Value::as_array) {
                answer["fill"] = Value::Array(asks.iter().map(|a| read.fill_check(reg, encoder, a)).collect());
            }
            answer
        }
        Err(failed) => failed,
    };
    READS.with(|reads| reads.borrow_mut().insert(id, read));
    answer
}

/// `deepenEnd`.
pub fn deepen_end(value: &Value) -> Value {
    let id = value["id"].as_u64().unwrap_or(0);
    let had = READS.with(|reads| reads.borrow_mut().remove(&id));
    if let Some(read) = &had {
        crate::held::drop_kept(&[read.root_id]);
    }
    json!({ "ended": had.is_some() })
}

/// `deepenCounts`: the positive control.
pub fn counts() -> Value {
    json!({
        "started": STARTED.load(std::sync::atomic::Ordering::Relaxed),
        "steps": STEPS.load(std::sync::atomic::Ordering::Relaxed),
        "held": READS.with(|reads| reads.borrow().len()),
        // IKA-477: the positions this thread holds by number (a read's own are let go).
        "heldPositions": crate::held::held_count(),
    })
}
