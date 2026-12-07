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

/// M-SM below the root (Milestone 1A): `smStart`, `smRun`, `smEnd`.
#[path = "smmcts.rs"]
mod sm;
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

/// An equilibrium as the tree reads it: the value, the row strategy, each completion's reply,
/// and the regrets the priority divides by.
#[derive(Clone)]
struct Eq {
    value: f64,
    x: Vec<f64>,
    ys: Vec<Vec<f64>>,
    row_loss: Vec<f64>,
    col_loss: Vec<Vec<f64>>,
}

/// `equilibrium.solve` of an m x n matrix (row-major), or None where the LP fails.
fn solve_zero(p: &[f64], m: usize, n: usize) -> Option<Eq> {
    let s = lp::solve(p, m, n, EPS).ok()?;
    let value = s.value();
    let y = s.ys[0].clone();
    let row_ev: Vec<f64> = (0..m).map(|i| (0..n).map(|j| p[i * n + j] * y[j]).sum()).collect();
    let col_ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| s.x[i] * p[i * n + j]).sum()).collect();
    Some(Eq {
        value,
        row_loss: row_ev.iter().map(|r| (value - r).max(0.0)).collect(),
        col_loss: vec![col_ev.iter().map(|c| (c - value).max(0.0)).collect()],
        x: s.x,
        ys: vec![y],
    })
}

/// `equilibrium.solve_bayesian` over the completions' m x n matrices, or None.
fn solve_bayes(prices: &[Vec<f64>], m: usize, n: usize, w: &[f64]) -> Option<Eq> {
    let mats: Vec<(Vec<f64>, usize, usize)> = prices.iter().map(|p| (p.clone(), m, n)).collect();
    let s = lp::solve_bayesian(&mats, w, EPS).ok()?;
    let value = s.value();
    let mut row_ev = vec![0.0; m];
    for (k, p) in prices.iter().enumerate() {
        for (i, r) in row_ev.iter_mut().enumerate() {
            *r += w[k] * (0..n).map(|j| p[i * n + j] * s.ys[k][j]).sum::<f64>();
        }
    }
    let col_loss = prices
        .iter()
        .map(|p| {
            let ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| s.x[i] * p[i * n + j]).sum()).collect();
            let low = ev.iter().cloned().fold(f64::INFINITY, f64::min);
            ev.iter().map(|c| (c - low).max(0.0)).collect()
        })
        .collect();
    Some(Eq { value, row_loss: row_ev.iter().map(|r| (value - r).max(0.0)).collect(), col_loss, x: s.x, ys: s.ys })
}

/// Phase C-1: `solve_bayes` where completion k plays only the columns `avail[k]` marks (its own
/// menu): each completion's game is its own m x n_k matrix, and its reply is put back on the
/// union's columns (0 off its menu, where its column loss is 0 too).
fn solve_bayes_masked(prices: &[Vec<f64>], m: usize, n: usize, w: &[f64], avail: &[Vec<bool>]) -> Option<Eq> {
    let cols: Vec<Vec<usize>> = avail.iter().map(|a| (0..n).filter(|&j| a[j]).collect()).collect();
    if cols.iter().any(Vec::is_empty) {
        return None;
    }
    let mats: Vec<(Vec<f64>, usize, usize)> = prices
        .iter()
        .zip(&cols)
        .map(|(p, c)| ((0..m).flat_map(|i| c.iter().map(move |&j| p[i * n + j])).collect(), m, c.len()))
        .collect();
    let s = lp::solve_bayesian(&mats, w, EPS).ok()?;
    let value = s.value();
    let ys: Vec<Vec<f64>> = s
        .ys
        .iter()
        .zip(&cols)
        .map(|(y, c)| {
            let mut full = vec![0.0; n];
            for (q, &j) in y.iter().zip(c) {
                full[j] = *q;
            }
            full
        })
        .collect();
    let mut row_ev = vec![0.0; m];
    for (k, p) in prices.iter().enumerate() {
        for (i, r) in row_ev.iter_mut().enumerate() {
            *r += w[k] * cols[k].iter().map(|&j| p[i * n + j] * ys[k][j]).sum::<f64>();
        }
    }
    let col_loss = prices
        .iter()
        .zip(&cols)
        .map(|(p, c)| {
            let ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| s.x[i] * p[i * n + j]).sum()).collect();
            let low = c.iter().map(|&j| ev[j]).fold(f64::INFINITY, f64::min);
            let mut loss = vec![0.0; n];
            for &j in c {
                loss[j] = (ev[j] - low).max(0.0);
            }
            loss
        })
        .collect();
    Some(Eq { value, row_loss: row_ev.iter().map(|r| (value - r).max(0.0)).collect(), col_loss, x: s.x, ys })
}

/// Phase C-1: an action's identity across CTS worlds: each slot's move by id (not by its move
/// slot, which another world's set fills with another move), target and Mega, its switch by
/// species, or its pass. Two worlds' actions of one key are one column of a CTS root.
fn world_key(a: &SideAct) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for act in a {
        let _ = match act {
            Act::Move { slot, move_id, target, mega, .. } => write!(out, "m{slot} {} {target:?} {mega};", move_id.as_str()),
            Act::Switch { slot, species, .. } => write!(out, "s{slot} {};", species.as_str()),
            Act::Pass { slot } => write!(out, "p{slot};"),
        };
    }
    out
}

/// Phase C-1: the union of the worlds' menus (`theirsByWorld`, by `world_key`, first seen
/// first), each column's availability per world, and each world's menu as union columns.
fn union_menus(worlds: &[Vec<SideAct>]) -> (Vec<SideAct>, Vec<Vec<bool>>, Vec<Vec<usize>>) {
    let mut union: Vec<SideAct> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut world_cols = Vec::with_capacity(worlds.len());
    for list in worlds {
        let mut mine = Vec::with_capacity(list.len());
        for a in list {
            let key = world_key(a);
            let j = *at.entry(key).or_insert_with(|| {
                union.push(a.clone());
                union.len() - 1
            });
            if !mine.contains(&j) {
                mine.push(j);
            }
        }
        world_cols.push(mine);
    }
    let avail = world_cols
        .iter()
        .map(|c| {
            let mut a = vec![false; union.len()];
            for &j in c {
                a[j] = true;
            }
            a
        })
        .collect();
    (union, avail, world_cols)
}

/// A branch of a refined cell: a child node (its index), or a finished game's value.
#[derive(Clone, Copy)]
enum Kid {
    Node(usize),
    Done(f64),
}

type Branches = Vec<(f64, Kid)>;

/// Where a child node hangs: a root cell, or a cell of another node.
#[derive(Clone, Copy)]
enum Up {
    Root((usize, usize, usize)),
    Node(usize, (usize, usize)),
}

/// A node below the root: an open position's matrix in side 0's orientation.
struct Child {
    pos: Position,
    rows: Vec<SideAct>,
    cols: Vec<SideAct>,
    payoff: Vec<f64>,
    eq: Eq,
    level: usize,
    up: Up,
    children: BTreeMap<(usize, usize), Branches>,
    refused: BTreeSet<(usize, usize)>,
}

impl Child {
    fn n(&self) -> usize {
        self.cols.len()
    }

    /// ``bern/gap`` of every cell.
    fn signal(&self) -> Vec<f64> {
        let n = self.n();
        self.payoff
            .iter()
            .enumerate()
            .map(|(c, v)| v * (1.0 - v) / (self.eq.row_loss[c / n] + self.eq.col_loss[0][c % n] + GAP_FLOOR))
            .collect()
    }
}

/// The root: this side's Bayesian game over the other side's completions.
struct Root {
    side: usize,
    own: Vec<SideAct>,
    other: Vec<SideAct>,
    comps: Vec<Position>,
    w: Vec<f64>,
    /// Completion k's matrix, own.len() x other.len(), in this side's orientation.
    prices: Vec<Vec<f64>>,
    eq: Eq,
    children: BTreeMap<(usize, usize, usize), Branches>,
    refused: BTreeSet<(usize, usize, usize)>,
    /// The root's LPs solved (`rootSolves`, IKA-467's positive control).
    solves: u64,
    /// Phase C-1, a CTS root (`theirsByWorld`): `other` is the union of the worlds' own menus
    /// (by choice text), `avail[k][j]` whether column j is in world k's menu, and `world_cols[k]`
    /// world k's menu as union columns, in its own order. None: one menu for every completion.
    avail: Option<Vec<Vec<bool>>>,
    world_cols: Option<Vec<Vec<usize>>>,
    /// Each world's own menu as given (its move slots its own set's): what its fill reads.
    world_menus: Option<Vec<Vec<SideAct>>>,
}

impl Root {
    fn m(&self) -> usize {
        self.own.len()
    }
    fn n(&self) -> usize {
        self.other.len()
    }

    /// Row `i` and column `j` as the turn's two actions, side 0's first.
    fn pair(&self, i: usize, j: usize) -> [SideAct; 2] {
        if self.side == 0 {
            [self.own[i].clone(), self.other[j].clone()]
        } else {
            [self.other[j].clone(), self.own[i].clone()]
        }
    }

    /// World `k`'s own actions for row `i` and union column `j`, side 0's first.
    /// Uses `world_menus[k]` when a CTS root has per-world opponent menus so switches carry
    /// world `k`'s own party index even if party order differs across worlds.
    fn pair_for(&self, k: usize, i: usize, j: usize) -> [SideAct; 2] {
        let other = match (&self.world_cols, &self.world_menus) {
            (Some(wc), Some(wm)) => wc
                .get(k)
                .and_then(|cols| cols.iter().position(|&col| col == j))
                .and_then(|idx| wm.get(k).and_then(|m| m.get(idx)))
                .unwrap_or(&self.other[j]),
            _ => &self.other[j],
        };
        if self.side == 0 {
            [self.own[i].clone(), other.clone()]
        } else {
            [other.clone(), self.own[i].clone()]
        }
    }

    /// Whether column j is in completion k's menu (always, without per-world menus).
    fn has(&self, k: usize, j: usize) -> bool {
        self.avail.as_ref().is_none_or(|a| a[k][j])
    }

    /// ``bern/gap`` of every cell (k, i, j), times w_k, flat in that order (0 where column j
    /// is not in completion k's menu).
    fn signal(&self) -> Vec<f64> {
        let (m, n) = (self.m(), self.n());
        let mut out = Vec::with_capacity(self.prices.len() * m * n);
        for (k, p) in self.prices.iter().enumerate() {
            for i in 0..m {
                for j in 0..n {
                    if !self.has(k, j) {
                        out.push(0.0);
                        continue;
                    }
                    let won = if self.side == 0 { p[i * n + j] } else { -p[i * n + j] };
                    let gap = self.eq.row_loss[i] + self.eq.col_loss[k][j] + GAP_FLOOR;
                    out.push(won * (1.0 - won) / gap * self.w[k]);
                }
            }
        }
        out
    }

    /// Re-solve at today's prices; the last answer stands where the LP fails.
    fn solve(&mut self) -> bool {
        self.solves += 1;
        let solved = match &self.avail {
            None => solve_bayes(&self.prices, self.m(), self.n(), &self.w),
            Some(avail) => solve_bayes_masked(&self.prices, self.m(), self.n(), &self.w, avail),
        };
        match solved {
            Some(eq) => {
                self.eq = eq;
                true
            }
            None => false,
        }
    }
}

/// The swap oracle's state (`deepen._BeliefOracle`).
struct Oracle {
    candidates: [Vec<SideAct>; 2],
    known: HashMap<(String, String), Vec<f64>>,
    dropped: [HashSet<String>; 2],
    left: HashSet<String>,
    cap: usize,
    stalled: bool,
    probes: u64,
    probed: u64,
    widened: u64,
    swapped: u64,
}

/// Where the best cell is.
#[derive(Clone, Copy)]
enum Target {
    Root((usize, usize, usize)),
    Node(usize, (usize, usize)),
}

/// The cells picked so far in a step (IKA-467): the next pick sets them aside, as it sets
/// aside the refined and the refused ones.
#[derive(Default)]
struct Pending {
    root: HashSet<(usize, usize, usize)>,
    nodes: HashSet<(usize, (usize, usize))>,
}

impl Pending {
    fn add(&mut self, target: Target) {
        match target {
            Target::Root(cell) => {
                self.root.insert(cell);
            }
            Target::Node(at, cell) => {
                self.nodes.insert((at, cell));
            }
        }
    }
}

/// IKA-476: why a branch's replacement node gave no branches: the port refused it (the cell is
/// refused, as a refused turn is), or the server failed (a fault: the read stops).
enum Replacing {
    Refused(String),
    Fault(Value),
}

/// A replacement node's job (`Read::replace_job`): each side's options and every pair's phase
/// encoded, waiting for the server's values.
struct ReplaceJob {
    options: [Vec<Vec<crate::resolve::SlotAction>>; 2],
    job: crate::replacenode::EncodedJob,
}

/// Phase C-2: a turn's mid-turn replacements, resumed but not scored yet (`resume_build`): its
/// pauses in the order `Read::resumed` meets them, the first refusal met ending the list.
struct ResumeLevel {
    pauses: Vec<ResumePause>,
    /// Refused before any pause (more than four deep).
    refused: Option<String>,
}

enum ResumePause {
    /// The pause offered no option, or the port refused to resume it.
    Refused(String),
    /// Each option's own branches and the pauses inside it; `id` indexes the values its live
    /// positions are scored to. An option whose inner pauses were refused is the last built.
    Built { id: usize, probability: f64, chooser: usize, options: Vec<ResumeOption> },
}

struct ResumeOption {
    notes: Vec<String>,
    branches: Vec<(f64, Position)>,
    inner: Option<ResumeLevel>,
}

/// A pause whose live positions a round scores.
struct ResumeNeed {
    id: usize,
    rows: usize,
    encoded: crate::encode::Encoded,
}

/// A collecting walk's requests and how it encodes them.
struct ResumeCollect<'e, 'r> {
    needs: Vec<ResumeNeed>,
    encoder: &'e crate::encode::Encoder<'r>,
    rules: crate::encode::EncodeRules,
}

enum Walked {
    /// A pause it reached has no values yet.
    Waiting,
    Done(Result<(Vec<(f64, Position)>, u64), String>),
}

/// Phase C-2: `pauses` resumed (`Read::resumed`'s traversal without the server): each pause's
/// options, a pause inside an option built first, until the first refusal. Pause ids are taken
/// from `ids`.
fn resume_build(reg: &Reg, pauses: &[crate::resolve::Suspended<'_>], depth: usize, ids: &mut usize) -> ResumeLevel {
    let mut level = ResumeLevel { pauses: Vec::new(), refused: None };
    if depth >= 4 {
        level.refused = Some("more than four mid-turn replacements in one turn".into());
        return level;
    }
    for pause in pauses {
        let shared = crate::resolve::sharing_budget(pause, pauses.len());
        let (chooser, options) = match crate::resolve::commands::alternatives_wanted(reg, shared.as_ref().unwrap_or(pause), None) {
            Ok(Some(got)) => got,
            Ok(None) => {
                level.pauses.push(ResumePause::Refused("a suspended turn offered no replacement".into()));
                return level;
            }
            Err(why) => {
                level.pauses.push(ResumePause::Refused(why));
                return level;
            }
        };
        let mut built = Vec::with_capacity(options.len());
        let mut stopped = false;
        for (_, result) in &options {
            let inner = (!result.suspended.is_empty()).then(|| resume_build(reg, &result.suspended, depth + 1, ids));
            stopped = inner.as_ref().is_some_and(ResumeLevel::stops);
            built.push(ResumeOption {
                notes: result.unmodelled.iter().cloned().collect(),
                branches: result.branches.iter().map(|b| (b.probability, b.position.clone())).collect(),
                inner,
            });
            if stopped {
                break;
            }
        }
        let id = *ids;
        *ids += 1;
        level.pauses.push(ResumePause::Built { id, probability: pause.probability, chooser, options: built });
        if stopped {
            return level;
        }
    }
    level
}

impl ResumeLevel {
    /// Whether a refusal ended it (nothing after it was built).
    fn stops(&self) -> bool {
        if self.refused.is_some() {
            return true;
        }
        match self.pauses.last() {
            Some(ResumePause::Refused(_)) => true,
            Some(ResumePause::Built { options, .. }) => {
                options.last().and_then(|o| o.inner.as_ref()).is_some_and(ResumeLevel::stops)
            }
            None => false,
        }
    }
}

/// Phase C-2: `level` read on `values`, in `Read::resumed`'s order (its notes into `notes`,
/// when given). With `collect`, a settled pause without values is encoded into its requests and
/// the walk goes on to every other pause it can reach (a refusal past a waiting pause waits:
/// the read in order may refuse before it).
fn resume_walk(
    level: &ResumeLevel,
    values: &[Option<Vec<f64>>],
    mut notes: Option<&mut Vec<String>>,
    mut collect: Option<&mut ResumeCollect<'_, '_>>,
) -> Walked {
    let mut waiting = false;
    let stop = |waiting: bool, why: String| if waiting { Walked::Waiting } else { Walked::Done(Err(why)) };
    let mut out = Vec::new();
    let mut scored = 0u64;
    for pause in &level.pauses {
        let (id, probability, chooser, options) = match pause {
            ResumePause::Refused(why) => return stop(waiting, why.clone()),
            ResumePause::Built { id, probability, chooser, options } => (*id, *probability, *chooser, options),
        };
        // Each option's branches, a pause inside it read on first.
        let mut opened: Vec<Vec<(f64, Position)>> = Vec::with_capacity(options.len());
        let mut settled = true;
        for option in options {
            if let Some(n) = notes.as_deref_mut() {
                n.extend(option.notes.iter().cloned());
            }
            let mut list = option.branches.clone();
            if let Some(inner) = &option.inner {
                match resume_walk(inner, values, notes.as_deref_mut(), collect.as_deref_mut()) {
                    Walked::Waiting => settled = false,
                    Walked::Done(Err(why)) => return stop(waiting || !settled, why),
                    Walked::Done(Ok((more, cells))) => {
                        scored += cells;
                        list.extend(more);
                    }
                }
            }
            opened.push(list);
        }
        if !settled {
            waiting = true;
            continue;
        }
        let live: Vec<&Position> = opened.iter().flatten().filter(|b| !b.1.ended).map(|b| &b.1).collect();
        let got: &[f64] = if live.is_empty() {
            &[]
        } else {
            match &values[id] {
                Some(v) => {
                    scored += live.len() as u64;
                    v
                }
                None => {
                    if let Some(c) = collect.as_deref_mut() {
                        let encoded = c.encoder.encode_positions_with(&live, c.rules);
                        c.needs.push(ResumeNeed { id, rows: live.len(), encoded });
                    }
                    waiting = true;
                    continue;
                }
            }
        };
        let mut next = got.iter().copied();
        let mut best: Option<(f64, usize)> = None;
        for (k, list) in opened.iter().enumerate() {
            let total: f64 = list.iter().map(|b| b.0).sum();
            if list.is_empty() || total <= 0.0 {
                // An option's positions are scored in order: skip its values too.
                for _ in list.iter().filter(|b| !b.1.ended) {
                    next.next();
                }
                continue;
            }
            let mut expected = 0.0;
            for (p, position) in list {
                let v = if position.ended {
                    match crate::objective::decided(position) {
                        Some(v) => v,
                        None => return stop(waiting, "a finished branch has no result".into()),
                    }
                } else {
                    match next.next() {
                        Some(v) => v,
                        None => return stop(waiting, "a resumed branch was not scored".into()),
                    }
                };
                expected += p * v;
            }
            let value = expected / total;
            let mine = if chooser == 0 { value } else { -value };
            if best.is_none_or(|(b, _)| mine > b) {
                best = Some((mine, k));
            }
        }
        let Some((_, k)) = best else {
            return stop(waiting, "no option of a mid-turn replacement has a branch".into());
        };
        let list = &opened[k];
        let total: f64 = list.iter().map(|b| b.0).sum();
        out.extend(list.iter().map(|(p, position)| (probability * p / total, position.clone())));
    }
    if waiting {
        return Walked::Waiting;
    }
    match &level.refused {
        Some(why) => Walked::Done(Err(why.clone())),
        None => Walked::Done(Ok((out, scored))),
    }
}

/// Phase C-2: `level` read in order on its scored `values` (every pause it reaches has them),
/// its notes into `notes`: `Read::resumed`'s answer.
fn resume_read(
    level: &ResumeLevel,
    values: &[Option<Vec<f64>>],
    notes: &mut Vec<String>,
) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
    match resume_walk(level, values, Some(notes), None) {
        Walked::Done(Ok(got)) => Ok(got),
        Walked::Done(Err(why)) => Err(Replacing::Refused(why)),
        Walked::Waiting => Err(Replacing::Fault(json!({ "fault": "a mid-turn replacement was read before it was scored" }))),
    }
}

/// A `beliefNode` answer as the tree reads it: its notes, its wait on the server, the requests it
/// made of the server, and the matrices, a refusal (`Ok(Err)`) or a fault (`Err`).
#[derive(Clone)]
struct Filled {
    notes: Vec<String>,
    wait_us: f64,
    served: u64,
    got: Result<Result<Vec<f64>, String>, Value>,
}

/// A child's fill and its LP: what a cell thread hands back (IKA-467).
#[derive(Clone)]
struct ChildFill {
    filled: Filled,
    eq: Option<Eq>,
    /// H2: the child's menus as the child oracle left them (side 0's, side 1's), or None: the
    /// menus the fill was asked for.
    menus: Option<[Vec<SideAct>; 2]>,
    /// The cells evaluated, each (row, column) once: the matrix's own without the oracle.
    cells: u64,
    /// The rectangles filled (one without the oracle; the base, the probes and the grown
    /// menus' under it; none for a cache's copy). The read counts one fill a child that has any.
    requests: u64,
    /// Of the cells, those whose turn paused mid-turn and were folded from a tree
    /// (`RectLeaves::matrix`'s `folds`; `foldedCells` in the snapshot, a test's positive control).
    folded: u64,
    /// H2: what the child oracle did (zero without it).
    oracle: ChildOracleCount,
}

/// H2's eager child oracle (`deepenStart`'s `childOracle`): a child's menus start from each
/// side's `base` best by the Q, and up to `rounds` times the actions ranked `base` to `pool`
/// are asked against the other side's support (`probe`); the row and the column that gain
/// most, by more than `tol`, join the child, filled against the rest of its menus, and the
/// child is solved again. The Q's ranking is the menus' own (`qmenus::menus_of` at `pool`):
/// no Q request more. A read counts the cells it evaluated, each once.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ChildOracle {
    base: usize,
    pool: usize,
    rounds: usize,
    tol: f64,
}

/// `childOracle`'s `tol` left out.
const CHILD_ORACLE_TOL: f64 = 1e-3;

impl ChildOracle {
    /// `childOracle` as `deepenStart` reads it: null or absent is off.
    fn from_json(value: Option<&Value>) -> Result<Option<ChildOracle>, String> {
        let Some(value) = value.filter(|v| !v.is_null()) else { return Ok(None) };
        let count = |key: &str| -> Result<usize, String> {
            value[key].as_u64().map(|n| n as usize).ok_or_else(|| format!("childOracle's {key} is not a count"))
        };
        let (base, pool, rounds) = (count("base")?, count("pool")?, count("rounds")?);
        let tol = match value.get("tol").filter(|t| !t.is_null()) {
            None => CHILD_ORACLE_TOL,
            Some(t) => t.as_f64().ok_or("childOracle's tol is not a number")?,
        };
        if base < 1 || pool < base || rounds < 1 || !tol.is_finite() || tol < 0.0 {
            return Err(format!(
                "childOracle wants base >= 1, pool >= base, rounds >= 1 and tol >= 0, not {base}, {pool}, {rounds}, {tol}"
            ));
        }
        Ok(Some(ChildOracle { base, pool, rounds, tol }))
    }
}

/// What the child oracle did in one child, or summed over a read (`childOracle` in the snapshot).
#[derive(Clone, Copy, Default)]
struct ChildOracleCount {
    /// Children the oracle read (a child with a pool no wider than its base on both sides is
    /// not read; a side of `base` actions or fewer is not probed, the other side is).
    nodes: u64,
    /// Of the cells, the probes' (candidates against the other side's support).
    probe_cells: u64,
    /// Rows and columns added.
    added: u64,
    /// Children whose oracle stopped on a refused fill (the child kept its menus before it).
    refused: u64,
    /// Rounds that added nothing (the oracle stopped there) or whose game was not solved.
    still: u64,
    /// The rectangles the children asked for (the base, the probes, the grown menus' missing
    /// cells). A diagnostic only: a step sends every child's rectangles of a stage in one
    /// request (`leafRequests` counts those), and the read's `fills` counts one a child.
    rects: u64,
}

impl ChildOracleCount {
    fn add(&mut self, other: &ChildOracleCount) {
        self.nodes += other.nodes;
        self.probe_cells += other.probe_cells;
        self.added += other.added;
        self.refused += other.refused;
        self.still += other.still;
        self.rects += other.rects;
    }
}

/// H5: a child's key in the cache, the position written out (`text`), and the same JSON for a
/// cell thread to read its own copy from (`json`): written once a position, shared by count.
#[derive(Clone)]
struct ChildKey {
    text: Arc<str>,
    json: Arc<Value>,
}

impl ChildKey {
    fn of(pos: &Position) -> ChildKey {
        let json = pos.to_json();
        ChildKey { text: Arc::from(json.to_string()), json: Arc::new(json) }
    }
}

/// H5's child cache (`childCache`): each position's menus by the Q and its fill, by the
/// position written out, and what it saved.
#[derive(Default)]
struct ChildCache {
    menus: HashMap<Arc<str>, [Vec<SideAct>; 2]>,
    fills: HashMap<Arc<str>, ChildFill>,
    hits: u64,
    misses: u64,
    /// The cells the copies did not pay: a copy of a refused fill saves none (the read never
    /// charges a refused child's cells).
    saved_cells: u64,
}

impl ChildCache {
    /// The fill of the child keyed `key` as the read adopts it: a copy of the one the read
    /// adopted first, at no cost (no cell, no request, nothing the oracle did); or `made`, kept
    /// (a fault is not kept: the read stops on it).
    fn adopt(&mut self, key: Arc<str>, made: Option<ChildFill>) -> ChildFill {
        if let Some(kept) = self.fills.get(&key) {
            self.hits += 1;
            if matches!(kept.filled.got, Ok(Ok(_))) {
                self.saved_cells += kept.cells;
            }
            return ChildFill { cells: 0, requests: 0, folded: 0, oracle: ChildOracleCount::default(), ..kept.clone() };
        }
        let made = made.expect("a fill made for a child the cache has not met");
        self.misses += 1;
        if made.filled.got.is_ok() {
            self.fills.insert(key, made.clone());
        }
        made
    }
}

/// A child's fill as a step hands it to adoption: made in this step, and (H5) the child's key,
/// read from the cache when the read adopted the position before.
struct Ready {
    key: Option<Arc<str>>,
    made: Option<ChildFill>,
}

/// A rectangle of a child's ranked lists to fill: rows x columns, as indices of the lists.
#[derive(Clone, Debug, PartialEq)]
struct Rect {
    rows: Vec<usize>,
    cols: Vec<usize>,
}

/// A rectangle's fill as a child reads it: its matrix (row-major) and notes, a refusal
/// (`Ok(Err)`) or a fault (`Err`).
type RectGot = Result<Result<(Vec<f64>, Vec<String>), String>, Value>;

/// Where a child's fills stand (`ChildRun`): its first matrix, a round's probes, a round's
/// grown menus, or done.
enum Stage {
    Base,
    Probe { sx: Vec<(usize, f64)>, sy: Vec<(usize, f64)>, cand_rows: Vec<usize>, cand_cols: Vec<usize>, before: u64 },
    Grow { rows: Vec<usize>, cols: Vec<usize> },
    Done,
}

/// One child's fills as a machine of stages (H2, batched): each stage names the rectangles of
/// the ranked lists it wants (`asks`), and `take` reads their fills in that order, as one
/// request after another would have been answered, up to the first refusal or fault. A step
/// runs every child's stage at once, so the children's rectangles of a stage go to the server
/// in one request (`Read::fill_children`). Without the oracle a child is its menus filled in
/// one rectangle (the `Base` stage alone). With it (`oracle_core` before): the first `base` of
/// each side filled and solved; then up to `rounds` times the candidates (ranked `base` to
/// `pool`) probed against the other side's support, the row and the column that gain most, by
/// more than `tol`, added and the grown menus' missing cells filled. A refused probe or fill
/// ends the oracle with the child as it was before that round (a note says so); a round whose
/// game the LP cannot solve is put back the same way. A refusal or a fault of the base is the
/// child's. The cells known so far are kept by (row, column) of the ranked lists, so no cell
/// is asked twice.
struct ChildRun {
    oracle: Option<ChildOracle>,
    lens: [usize; 2],
    rows: Vec<usize>,
    cols: Vec<usize>,
    payoff: Vec<f64>,
    eq: Option<Eq>,
    known: HashMap<(usize, usize), f64>,
    notes: Vec<String>,
    /// The cells evaluated, each (row, column) once, and the rectangles asked.
    cells: u64,
    requests: u64,
    /// Of the cells, those folded from a paused turn's tree (`fill_children` adds them).
    folded: u64,
    count: ChildOracleCount,
    round: usize,
    stage: Stage,
    /// The rectangles this stage wants filled, in order (none once done).
    asks: Vec<Rect>,
    /// Once done: matrices (`Ok(Ok)`), a refusal of the base, or a fault.
    got: Option<Result<Result<(), String>, Value>>,
}

impl ChildRun {
    /// A child of ranked lists `lens` long: under `oracle` from the first `base` of each side
    /// (the lists are cut at its `pool`), else the whole lists.
    fn new(lens: [usize; 2], oracle: Option<ChildOracle>) -> ChildRun {
        let lens = match &oracle {
            Some(o) => [lens[0].min(o.pool), lens[1].min(o.pool)],
            None => lens,
        };
        let start = |len: usize| -> Vec<usize> { (0..oracle.map_or(len, |o| o.base.min(len))).collect() };
        let (rows, cols) = (start(lens[0]), start(lens[1]));
        ChildRun {
            oracle,
            lens,
            asks: vec![Rect { rows: rows.clone(), cols: cols.clone() }],
            rows,
            cols,
            payoff: Vec::new(),
            eq: None,
            known: HashMap::new(),
            notes: Vec::new(),
            cells: 0,
            requests: 0,
            folded: 0,
            count: ChildOracleCount::default(),
            round: 0,
            stage: Stage::Base,
            got: None,
        }
    }

    /// The matrix of `rs` x `cs`, row-major, every cell known.
    fn matrix(&self, rs: &[usize], cs: &[usize]) -> Vec<f64> {
        rs.iter().flat_map(|&i| cs.iter().map(move |&j| self.known[&(i, j)])).collect()
    }

    /// The cells of `rs` x `cs` not known yet, as few rectangles as rows share the columns
    /// they miss (in the rows' order): no cell is evaluated twice.
    fn missing(&self, rs: &[usize], cs: &[usize]) -> Vec<Rect> {
        let mut groups: Vec<Rect> = Vec::new();
        for &i in rs {
            let missing: Vec<usize> = cs.iter().copied().filter(|&j| !self.known.contains_key(&(i, j))).collect();
            if missing.is_empty() {
                continue;
            }
            match groups.iter_mut().find(|g| g.cols == missing) {
                Some(g) => g.rows.push(i),
                None => groups.push(Rect { rows: vec![i], cols: missing }),
            }
        }
        groups
    }

    fn finish(&mut self, got: Result<Result<(), String>, Value>) {
        if got.is_err() {
            self.eq = None;
        }
        self.got = Some(got);
        self.stage = Stage::Done;
        self.asks.clear();
    }

    /// A round's probes: the candidates against the other side's support. The row probes
    /// (candidate rows x the columns' support) and the column probes (the rows' support x
    /// candidate columns) share no cell, so both are asked in the one stage.
    fn probe(&mut self) {
        let eq = self.eq.as_ref().expect("a solved child before its probes");
        let sx: Vec<(usize, f64)> =
            (0..self.rows.len()).filter(|&k| eq.x[k] > SUPPORT).map(|k| (self.rows[k], eq.x[k])).collect();
        let sy: Vec<(usize, f64)> =
            (0..self.cols.len()).filter(|&k| eq.ys[0][k] > SUPPORT).map(|k| (self.cols[k], eq.ys[0][k])).collect();
        let cand_rows: Vec<usize> = (0..self.lens[0]).filter(|i| !self.rows.contains(i)).collect();
        let cand_cols: Vec<usize> = (0..self.lens[1]).filter(|j| !self.cols.contains(j)).collect();
        let sx_rows: Vec<usize> = sx.iter().map(|(i, _)| *i).collect();
        let sy_cols: Vec<usize> = sy.iter().map(|(j, _)| *j).collect();
        let mut asks = self.missing(&cand_rows, &sy_cols);
        asks.extend(self.missing(&sx_rows, &cand_cols));
        self.asks = asks;
        self.stage = Stage::Probe { sx, sy, cand_rows, cand_cols, before: self.cells };
    }

    /// The fills of this stage's rectangles, in order, up to the first refusal or fault (or
    /// every one): the next stage set up. A stage that asks nothing is taken at once.
    fn take(&mut self, answers: Vec<RectGot>) {
        let asks = std::mem::take(&mut self.asks);
        let mut outcome: Result<Result<(), String>, Value> = Ok(Ok(()));
        for (rect, got) in asks.iter().zip(answers) {
            self.requests += 1;
            match got {
                Err(fault) => {
                    outcome = Err(fault);
                    break;
                }
                Ok(Err(why)) => {
                    outcome = Ok(Err(why));
                    break;
                }
                Ok(Ok((flat, notes))) => {
                    if flat.len() != rect.rows.len() * rect.cols.len() {
                        outcome = Err(json!({ "fault": "a child's fill answered another size" }));
                        break;
                    }
                    self.notes.extend(notes);
                    for (a, &i) in rect.rows.iter().enumerate() {
                        for (b, &j) in rect.cols.iter().enumerate() {
                            self.known.insert((i, j), flat[a * rect.cols.len() + b]);
                        }
                    }
                    self.cells += flat.len() as u64;
                }
            }
        }
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Done => {}
            Stage::Base => {
                if let Err(fault) = outcome {
                    return self.finish(Err(fault));
                }
                if let Ok(Err(why)) = outcome {
                    return self.finish(Ok(Err(why)));
                }
                self.payoff = self.matrix(&self.rows, &self.cols);
                self.eq = solve_zero(&self.payoff, self.rows.len(), self.cols.len());
                // A side with candidates past its base is probed even when the other side has
                // none (a child of one row and twelve columns probes the six columns ranked past
                // the base against its row); a side without any asks no probe (`probe`).
                let wider = self.lens[0] > self.rows.len() || self.lens[1] > self.cols.len();
                if self.oracle.is_some() && self.eq.is_some() && wider {
                    self.count.nodes = 1;
                    self.probe();
                } else {
                    self.finish(Ok(Ok(())));
                }
            }
            Stage::Probe { sx, sy, cand_rows, cand_cols, before } => {
                self.count.probe_cells += self.cells - before;
                match outcome {
                    Err(fault) => return self.finish(Err(fault)),
                    Ok(Err(why)) => {
                        self.notes.push(format!("a child oracle kept the child's menus: a probe was refused ({why})"));
                        self.count.refused += 1;
                        return self.finish(Ok(Ok(())));
                    }
                    Ok(Ok(())) => {}
                }
                let (eq, tol) = (self.eq.as_ref().expect("a solved child"), self.oracle.expect("an oracle").tol);
                // The best row and column, by more than `tol`; the first in the Q's order on a tie.
                let mut best_row: Option<(f64, usize)> = None;
                for &i in &cand_rows {
                    let got: f64 = sy.iter().map(|&(j, y)| y * self.known[&(i, j)]).sum();
                    let gain = got - eq.value;
                    if gain > tol && best_row.is_none_or(|(g, _)| gain > g) {
                        best_row = Some((gain, i));
                    }
                }
                let mut best_col: Option<(f64, usize)> = None;
                for &j in &cand_cols {
                    let got: f64 = sx.iter().map(|&(i, x)| x * self.known[&(i, j)]).sum();
                    let gain = eq.value - got;
                    if gain > tol && best_col.is_none_or(|(g, _)| gain > g) {
                        best_col = Some((gain, j));
                    }
                }
                if best_row.is_none() && best_col.is_none() {
                    self.count.still += 1;
                    return self.finish(Ok(Ok(())));
                }
                let mut rows = self.rows.clone();
                let mut cols = self.cols.clone();
                rows.extend(best_row.map(|(_, i)| i));
                cols.extend(best_col.map(|(_, j)| j));
                self.asks = self.missing(&rows, &cols);
                self.stage = Stage::Grow { rows, cols };
            }
            Stage::Grow { rows, cols } => {
                match outcome {
                    Err(fault) => return self.finish(Err(fault)),
                    Ok(Err(why)) => {
                        self.notes.push(format!("a child oracle kept the child's menus: a fill was refused ({why})"));
                        self.count.refused += 1;
                        return self.finish(Ok(Ok(())));
                    }
                    Ok(Ok(())) => {}
                }
                let grown = self.matrix(&rows, &cols);
                let Some(solved) = solve_zero(&grown, rows.len(), cols.len()) else {
                    self.count.still += 1;
                    return self.finish(Ok(Ok(())));
                };
                self.count.added += (rows.len() - self.rows.len() + cols.len() - self.cols.len()) as u64;
                (self.rows, self.cols, self.payoff, self.eq) = (rows, cols, grown, Some(solved));
                self.round += 1;
                if self.round < self.oracle.expect("an oracle").rounds {
                    self.probe();
                } else {
                    self.finish(Ok(Ok(())));
                }
            }
        }
        // A stage with nothing to ask (every cell known already) is taken at once.
        if self.got.is_none() && self.asks.is_empty() {
            self.take(Vec::new());
        }
    }

    /// The child's fill: its matrix (or refusal, or fault), LP and menus (picked out of
    /// `ranked` under the oracle; None without it: the menus asked for).
    fn into_fill(self, ranked: [&[SideAct]; 2]) -> ChildFill {
        let got = match self.got.expect("a child filled to the end") {
            Err(fault) => Err(fault),
            Ok(Err(why)) => Ok(Err(why)),
            Ok(Ok(())) => Ok(Ok(self.payoff)),
        };
        let pick = |side: usize, idx: &[usize]| -> Vec<SideAct> { idx.iter().map(|&i| ranked[side][i].clone()).collect() };
        let mut oracle = self.count;
        if self.oracle.is_some() {
            oracle.rects = self.requests;
        }
        ChildFill {
            menus: self.oracle.map(|_| [pick(0, &self.rows), pick(1, &self.cols)]),
            filled: Filled { notes: self.notes, wait_us: 0.0, served: 0, got },
            eq: self.eq,
            cells: self.cells,
            requests: self.requests,
            folded: self.folded,
            oracle,
        }
    }
}

/// A stage's one request (H2, batched): of each child's rectangles, those up to its first
/// refusal or fault (a machine reads no rectangle after it), in order; each one's place among
/// the values, (start, rows).
fn stage_places<L>(prepped: &[Vec<Result<Result<L, String>, Value>>], rows: impl Fn(&L) -> usize) -> Vec<Vec<(usize, usize)>> {
    let mut at = 0usize;
    prepped
        .iter()
        .map(|preps| {
            let mut mine = Vec::new();
            for prep in preps {
                let Ok(Ok(leaves)) = prep else { break };
                let n = rows(leaves);
                mine.push((at, n));
                at += n;
            }
            mine
        })
        .collect()
}

/// Each child's answers to a stage, in its rectangles' order up to its first refusal or fault:
/// a served rectangle folded (`fold`) from its place among `values`, or the request's fault.
/// One child's refusal or fault ends that child's answers alone.
fn stage_answers<L>(
    prepped: Vec<Vec<Result<Result<L, String>, Value>>>,
    places: Vec<Vec<(usize, usize)>>,
    values: &Result<Vec<f64>, Value>,
    fold: impl Fn(L, &[f64]) -> RectGot,
) -> Vec<Vec<RectGot>> {
    prepped
        .into_iter()
        .zip(places)
        .map(|(preps, mine)| {
            let mut answers: Vec<RectGot> = Vec::with_capacity(preps.len());
            let mut mine = mine.into_iter();
            for prep in preps {
                let got = match prep {
                    Err(fault) => Err(fault),
                    Ok(Err(why)) => Ok(Err(why)),
                    Ok(Ok(leaves)) => {
                        let (start, n) = mine.next().expect("a place per rectangle served");
                        match values {
                            Err(fault) => Err(fault.clone()),
                            Ok(values) => fold(leaves, &values[start..start + n]),
                        }
                    }
                };
                let stop = !matches!(got, Ok(Ok(_)));
                answers.push(got);
                if stop {
                    break;
                }
            }
            answers
        })
        .collect()
}

/// A rectangle's cells resolved and encoded (`encoded_node::fill`, as a child's `beliefNode`
/// fills them), waiting for the server's values: the leaves' arrays, which of them ended, the
/// cells' spans and fold trees, and the notes.
struct RectLeaves {
    encoded: crate::encode::Encoded,
    decided: Vec<f64>,
    spans: crate::beliefnode::Spans,
    folds: Vec<(usize, usize, crate::lp::FoldTree)>,
    notes: Vec<String>,
    m: usize,
    n: usize,
}

/// A rectangle resolved and encoded, or the port's refusal of a cell (the text a `beliefNode`
/// refusal gives), or a fault.
type RectPrep = Result<Result<RectLeaves, String>, Value>;

/// The rows-by-columns rectangle `rect` of `ranked` in `pos` resolved and encoded, as a child's
/// `beliefNode` request (one exact completion, nothing hidden) fills it, without the request.
fn rect_leaves(
    reg: &Reg,
    encoder: &crate::encode::Encoder,
    pos: &Position,
    ranked: [&[SideAct]; 2],
    rect: &Rect,
    budget: Budget,
    encoding: crate::encode::EncodeRules,
) -> RectPrep {
    let fault = |e: String| json!({ "fault": e });
    let request = crate::node::Request {
        position: pos.clone(),
        ours: rect.rows.iter().map(|&i| slot_actions(&ranked[0][i])).collect(),
        theirs: rect.cols.iter().map(|&j| slot_actions(&ranked[1][j])).collect(),
        budget,
        objectives: Vec::new(),
        encode: true,
        cells: None,
        shm: None,
        encoding,
        position_json: Value::Null,
        json_spans: false,
    };
    let (header, encoded, _values, bytes) = crate::encoded_node::fill(reg, encoder, &request);
    if header["refused"].as_array().is_some_and(|r| !r.is_empty()) {
        return Ok(Err(format!("the port refused a cell: {}", header["refused"])));
    }
    let count = header["spanCount"].as_u64().unwrap_or(0) as usize;
    let total = header["spanLeaves"].as_u64().unwrap_or(0) as usize;
    let spans = crate::beliefnode::Spans::read(&bytes, count, total).map_err(fault)?;
    let mut folds = Vec::new();
    for cell in header["folded"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let p = cell.as_array().filter(|p| p.len() == 3).ok_or_else(|| fault("a folded cell is not [row, column, tree]".into()))?;
        let (i, j) = (p[0].as_u64().unwrap_or(u64::MAX) as usize, p[1].as_u64().unwrap_or(u64::MAX) as usize);
        folds.push((i, j, crate::lp::fold_tree_from_value(&p[2]).map_err(fault)?));
    }
    let notes = header["unmodelled"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(String::from)).collect();
    Ok(Ok(RectLeaves {
        decided: crate::beliefnode::decided_of(&header),
        encoded,
        spans,
        folds,
        notes,
        m: rect.rows.len(),
        n: rect.cols.len(),
    }))
}

impl RectLeaves {
    /// Leaves: the rows this rectangle lays in the server's request.
    fn rows(&self, widths: &crate::encode::Widths) -> usize {
        self.encoded.species.len() / (2 * widths.mons_per_side).max(1)
    }

    /// The rectangle's matrix, row-major, from its leaves' `values` (`beliefFold`'s on a child:
    /// an ended leaf is its result; a cell is its span's dot or its tree's fold, an empty one 0).
    fn matrix(&self, values: &[f64]) -> Result<Vec<f64>, String> {
        if values.len() != self.decided.len() {
            return Err(format!("the server answered {} values for {} leaves", values.len(), self.decided.len()));
        }
        let settled: Vec<f64> = values.iter().zip(&self.decided).map(|(v, d)| if d.is_nan() { *v } else { *d }).collect();
        let (m, n) = (self.m, self.n);
        let mut out = vec![0.0; m * n];
        let spans = &self.spans;
        for s in 0..spans.rows.len() {
            let (i, j) = (spans.rows[s], spans.cols[s]);
            if i >= m || j >= n {
                return Err("a span outside its node".into());
            }
            if spans.lengths[s] > 0 {
                out[i * n + j] = spans.dot(s, &settled)?;
            }
        }
        for (i, j, tree) in &self.folds {
            if *i >= m || *j >= n {
                return Err("a folded cell outside its node".into());
            }
            out[i * n + j] = crate::lp::fold_value(tree, &settled)?;
        }
        Ok(out)
    }
}

/// A picked cell's turn (IKA-467): its kept branches and their total, or None where the cell
/// is refused before its children (its turn refused or suspended, no branch, a menu empty),
/// and the notes its turn gave. The read takes the notes, and counts the cell, when it adopts
/// the cell: a step stopped by its budget leaves the rest as they were.
struct Prep {
    target: Target,
    level: usize,
    branches: Option<(Vec<(f64, Position)>, f64)>,
    notes: Vec<String>,
    /// IKA-476: what the cell's replacements cost and counted, added when the cell is adopted
    /// (a step cut by its budget counts none of the cells it left): the replacement nodes'
    /// cells, the live branches kept, those still owing a replacement, the branches replaced.
    replace_cells: u64,
    live: u64,
    owed: u64,
    replaced: u64,
    /// Mid-turn replacements read on (IKA-477).
    resumed: u64,
    /// A fault met while replacing (the server failed): the read stops on it.
    fault: Option<Value>,
}

/// The step's phases, in microseconds (`phaseUs`): picking, the turns, the children's menus,
/// the children's fills and LPs with their adoption, solving the tree again, and the oracle.
const PHASES: [&str; 6] = ["pick", "turns", "menus", "fills", "solve", "oracle"];

/// A node met while looking for the best cell: its bound, the order it was met, what it
/// inherited (None at the root).
struct Open {
    bound: f64,
    order: u64,
    at: Option<usize>,
    inherited: Option<f64>,
}

impl PartialEq for Open {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl std::cmp::Eq for Open {}
impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Open {
    /// The largest bound first, then the first met.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.bound.total_cmp(&other.bound).then_with(|| other.order.cmp(&self.order))
    }
}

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
    /// A cell thread's encoder between steps (IKA-467), without its regulation, beside the
    /// regulation it was built for (its address and format): its vocabulary and its caches stay.
    static OWN_ENCODER: RefCell<Option<((usize, String), crate::encode::EncoderParts)>> = const { RefCell::new(None) };
}

/// A cell thread's encoder for one map: built on the parts the thread kept, if they are this
/// regulation's, and given back to the thread when the map lets it go.
struct ThreadEncoder<'a> {
    key: (usize, String),
    encoder: Option<crate::encode::Encoder<'a>>,
}

impl<'a> ThreadEncoder<'a> {
    fn of(reg: &'a Reg) -> ThreadEncoder<'a> {
        let key = (reg as *const Reg as usize, reg.format_id.clone());
        let kept = OWN_ENCODER.with(|own| own.borrow_mut().take()).filter(|(of, _)| *of == key);
        let encoder = match kept {
            Some((_, parts)) => crate::encode::Encoder::from_parts(reg, parts),
            None => crate::encode::Encoder::new(reg),
        };
        ThreadEncoder { key, encoder: Some(encoder) }
    }

    fn get(&self) -> &crate::encode::Encoder<'a> {
        self.encoder.as_ref().expect("an encoder until dropped")
    }
}

impl Drop for ThreadEncoder<'_> {
    fn drop(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            let parts = encoder.into_parts();
            let key = std::mem::take(&mut self.key);
            OWN_ENCODER.with(|own| *own.borrow_mut() = Some((key, parts)));
        }
    }
}

/// `request` (a `beliefNode`'s) with the two lists (side 0's, side 1's) and their features.
fn fill_request(reg: &Reg, mut request: Value, ours: &[SideAct], theirs: &[SideAct]) -> Value {
    request["ours"] = request_actions(ours);
    request["theirs"] = request_actions(theirs);
    request["rows"] = json!(ours.len());
    request["cols"] = json!(theirs.len());
    request["rowFeat"] = Value::Array(ours.iter().map(|a| crate::qmenus::action_feature(reg, a)).collect());
    request["colFeat"] = Value::Array(theirs.iter().map(|a| crate::qmenus::action_feature(reg, a)).collect());
    request["solve"] = json!([]);
    request
}

/// `beliefNode` on `request`, read as a `Filled`.
fn filled(reg: &Reg, encoder: &crate::encode::Encoder, request: &Value) -> Filled {
    let answer = crate::beliefplan::belief_node(reg, encoder, request);
    if let Some(bad) = failed(&answer) {
        return Filled { notes: Vec::new(), wait_us: 0.0, served: 0, got: Err(bad) };
    }
    let notes = answer["unmodelled"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(String::from)).collect();
    let wait_us = answer["served"]["waitUs"].as_f64().unwrap_or(0.0);
    let served = answer["served"]["requests"].as_u64().unwrap_or(0);
    let got = if let Some(cells) = crate::protocol::refused_cells_of(&answer) {
        Ok(Err(format!("the port refused a cell: {}", json!(cells))))
    } else if let Some(("refused", msg)) = crate::protocol::error_of(&answer) {
        Ok(Err(format!("the port refused a cell: {}", json!(msg))))
    } else {
        f64s(&answer["matrices"]).map(Ok).map_err(|e| json!({ "fault": e }))
    };
    Filled { notes, wait_us, served, got }
}

/// A child's request: `base` (the read's `child_base`) on the position, held by number for
/// this thread or written out for a cell thread, with the two lists.
fn child_request(base: &Value, reg: &Reg, pos: &Position, rows: &[SideAct], cols: &[SideAct], held: bool) -> Value {
    let mut request = base.clone();
    let id = if held { json!({ "held": crate::held::keep_once(pos) }) } else { pos.to_json() };
    request["position"] = id.clone();
    request["p0"] = id;
    request["jobs"][0]["pk"] = json!(pos.sides[1]
        .pokemon
        .iter()
        .map(|m| json!([crate::reg::to_id(m.species.as_str()), crate::reg::to_id(m.base_species.as_str()), m.slot]))
        .collect::<Vec<_>>());
    fill_request(reg, request, rows, cols)
}

/// A child's fill on its menus as a `beliefNode` request, and, where it has matrices, its
/// zero-sum LP: `deepenRun`'s `fill` check, a road apart from the read's (`fill_children`).
fn child_fill(reg: &Reg, encoder: &crate::encode::Encoder, request: &Value, rows: usize, cols: usize) -> ChildFill {
    let filled = filled(reg, encoder, request);
    let eq = match &filled.got {
        Ok(Ok(payoff)) => solve_zero(payoff, rows, cols),
        _ => None,
    };
    ChildFill { filled, eq, menus: None, cells: (rows * cols) as u64, requests: 1, folded: 0, oracle: ChildOracleCount::default() }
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

/// The fault answer of a `beliefNode` answer that is not matrices, if it is one: any error
/// but a refusal (which `filled` reads as the cell's own).
fn failed(answer: &Value) -> Option<Value> {
    match crate::protocol::error_of(answer) {
        Some((class, _)) if class != "refused" => Some(answer.clone()),
        _ => None,
    }
}

impl Read {
    /// `beliefNode` on `request` with the two lists (side 0's, side 1's): the flat matrices.
    fn node_fill(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        request: Value,
        ours: &[SideAct],
        theirs: &[SideAct],
    ) -> Result<Result<Vec<f64>, String>, Value> {
        let request = fill_request(reg, request, ours, theirs);
        let got = filled(reg, encoder, &request);
        self.absorb(got)
    }

    /// A fill's notes and wait taken in; its matrices, refusal or fault.
    fn absorb(&mut self, filled: Filled) -> Result<Result<Vec<f64>, String>, Value> {
        let Filled { notes, wait_us, served, got } = filled;
        self.leaf_requests += served;
        if got.is_err() {
            return got;
        }
        self.notes.extend(notes);
        self.wait_us += wait_us;
        got
    }

    /// This side's prices of `rows` x `cols` in every completion, in its orientation.
    fn root_fill(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        rows: &[SideAct],
        cols: &[SideAct],
    ) -> Result<Vec<Vec<f64>>, Value> {
        if self.root.world_cols.is_some() {
            return self.root_fill_worlds(reg, encoder, rows, cols);
        }
        let side = self.root.side;
        let (ours, theirs) = if side == 0 { (rows, cols) } else { (cols, rows) };
        let mut request = self.base.clone();
        let mut kept: Vec<u64> = Vec::with_capacity(self.root.comps.len());
        for (k, pos) in self.root.comps.iter().enumerate() {
            let id = crate::held::keep_once(pos);
            kept.push(id);
            request[format!("p{k}")] = json!({ "held": id });
        }
        let filled = self.node_fill(reg, encoder, request, ours, theirs);
        crate::held::drop_kept(&kept);
        let flat = match filled? {
            Ok(flat) => flat,
            Err(why) => return Err(json!({ "fault": format!("the root's fill: {why}") })),
        };
        let (a, b) = (ours.len(), theirs.len());
        if flat.len() != a * b * self.root.comps.len() {
            return Err(json!({ "fault": "the root's fill answered another size" }));
        }
        Ok((0..self.root.comps.len())
            .map(|k| {
                let mat = &flat[k * a * b..(k + 1) * a * b];
                if side == 0 {
                    mat.to_vec()
                } else {
                    (0..b).flat_map(|j| (0..a).map(move |i| -mat[i * b + j])).collect()
                }
            })
            .collect())
    }

    /// Phase C-1, a CTS root: each world filled on its own position as an open node (one exact
    /// completion, nothing borrowed from another world: worlds differ in the active Pokemon's
    /// item, ability, moves, nature or SP), on its own menu `world_cols[k]` of the union's
    /// `cols`, and put on the union's columns. A cell off world k's menu holds the reading side's
    /// best price (1 for side 0, 0 for side 1): never played (the LP and M-SM mask it), and a
    /// column no reply would pick wherever it is read unmasked.
    fn root_fill_worlds(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        rows: &[SideAct],
        cols: &[SideAct],
    ) -> Result<Vec<Vec<f64>>, Value> {
        let side = self.root.side;
        let world_cols = self.root.world_cols.clone().expect("a CTS root");
        let world_menus = self.root.world_menus.clone().expect("a CTS root");
        let (m, n) = (rows.len(), cols.len());
        let best = if side == 0 { 1.0 } else { 0.0 };
        let mut out = Vec::with_capacity(world_cols.len());
        for (k, mine) in world_cols.iter().enumerate() {
            // The world's own actions (its move slots), one per union column of its menu.
            let mut own: HashMap<usize, SideAct> = HashMap::new();
            for a in &world_menus[k] {
                if let Some(j) = cols.iter().position(|c| world_key(c) == world_key(a)) {
                    own.entry(j).or_insert_with(|| a.clone());
                }
            }
            let theirs: Vec<SideAct> = mine.iter().map(|&j| own.get(&j).cloned().unwrap_or_else(|| cols[j].clone())).collect();
            let (ours0, theirs1) = if side == 0 { (rows, theirs.as_slice()) } else { (theirs.as_slice(), rows) };
            let pos = self.root.comps[k].clone();
            let request = child_request(&self.child_base, reg, &pos, ours0, theirs1, true);
            let held = crate::held::held_id(&request["position"]);
            let got = self.absorb(filled(reg, encoder, &request));
            if let Some(id) = held {
                crate::held::drop_kept(&[id]);
            }
            let flat = match got? {
                Ok(flat) => flat,
                Err(why) => return Err(json!({ "fault": format!("world {k}'s root fill: {why}") })),
            };
            let (a, b) = (ours0.len(), theirs1.len());
            if flat.len() != a * b {
                return Err(json!({ "fault": format!("world {k}'s root fill answered another size") }));
            }
            let mut p = vec![best; m * n];
            for (c, &j) in mine.iter().enumerate() {
                for i in 0..m {
                    // Side 0's matrix is ours (rows) x theirs; side 1's reads it transposed, negated.
                    p[i * n + j] = if side == 0 { flat[i * b + c] } else { -flat[c * b + i] };
                }
            }
            out.push(p);
        }
        Ok(out)
    }

    /// The depth guard the read opens cells under: `levels`, or under the iterative reading
    /// (IKA-477) the level it has reached so far.
    fn guard(&self) -> usize {
        if self.iterative.is_some() {
            self.iter_levels.min(self.levels)
        } else {
            self.levels
        }
    }

    /// The best unrefined cell with a positive priority and that priority, or None
    /// (`deepen._best`); the cells in `pending` are set aside. `last_blocked` keeps the best
    /// priority the guard held back.
    fn best_scored(&mut self, pending: &Pending) -> Option<(f64, Target)> {
        let guard = self.guard();
        let mut best: Option<(f64, Target)> = None;
        let mut blocked: f64 = 0.0;
        let mut met = 0u64;
        let mut heap = BinaryHeap::new();
        heap.push(Open { bound: f64::INFINITY, order: 0, at: None, inherited: None });
        while let Some(open) = heap.pop() {
            if let Some((score, _)) = best {
                if open.bound <= score {
                    break;
                }
            }
            match open.at {
                None => {
                    let root = &self.root;
                    let (m, n) = (root.m(), root.n());
                    let scores = root.signal();
                    let mut top: Option<(f64, usize)> = None;
                    for (c, s) in scores.iter().enumerate() {
                        let cell = (c / (m * n), (c / n) % m, c % n);
                        if root.children.contains_key(&cell) || root.refused.contains(&cell) || pending.root.contains(&cell) {
                            continue;
                        }
                        if top.is_none_or(|(t, _)| *s > t) {
                            top = Some((*s, c));
                        }
                    }
                    if let Some((s, c)) = top {
                        if s > 0.0 {
                            best = Some((s, Target::Root((c / (m * n), (c / n) % m, c % n))));
                        }
                    }
                    for (cell, kids) in &root.children {
                        let s = scores[cell.0 * m * n + cell.1 * n + cell.2];
                        for (weight, kid) in kids {
                            if let Kid::Node(at) = kid {
                                let passed = s * weight * self.discount.unwrap_or(1.0);
                                if passed > 0.0 {
                                    met += 1;
                                    heap.push(Open { bound: passed, order: met, at: Some(*at), inherited: Some(passed) });
                                }
                            }
                        }
                    }
                }
                Some(at) => {
                    let node = &self.nodes[at];
                    let n = node.n();
                    let signal = node.signal();
                    let live_top = signal
                        .iter()
                        .enumerate()
                        .filter(|(c, _)| !node.refused.contains(&(c / n, c % n)))
                        .map(|(_, s)| *s)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let inherited = open.inherited.unwrap_or(0.0);
                    let scores: Vec<f64> = if live_top > 0.0 {
                        signal.iter().map(|s| inherited * s / live_top).collect()
                    } else {
                        vec![0.0; signal.len()]
                    };
                    let mut top: Option<(f64, usize)> = None;
                    for (c, s) in scores.iter().enumerate() {
                        let cell = (c / n, c % n);
                        if node.children.contains_key(&cell)
                            || node.refused.contains(&cell)
                            || pending.nodes.contains(&(at, cell))
                        {
                            continue;
                        }
                        if top.is_none_or(|(t, _)| *s > t) {
                            top = Some((*s, c));
                        }
                    }
                    if node.level < guard {
                        if let Some((s, c)) = top {
                            if s > 0.0 && best.is_none_or(|(b, _)| s > b) {
                                best = Some((s, Target::Node(at, (c / n, c % n))));
                            }
                        }
                    } else if let Some((s, _)) = top {
                        blocked = blocked.max(s);
                    }
                    for (cell, kids) in &node.children {
                        let s = scores[cell.0 * n + cell.1];
                        for (weight, kid) in kids {
                            if let Kid::Node(child) = kid {
                                let passed = s * weight * self.discount.unwrap_or(1.0);
                                if passed > 0.0 {
                                    met += 1;
                                    heap.push(Open { bound: passed, order: met, at: Some(*child), inherited: Some(passed) });
                                }
                            }
                        }
                    }
                }
            }
        }
        // Counted for a step's first pick only (IKA-467): `guarded` stays a count of steps.
        let first = pending.root.is_empty() && pending.nodes.is_empty();
        if first && blocked > best.map_or(0.0, |(s, _)| s) {
            self.guarded += 1;
        }
        self.last_blocked = blocked;
        best
    }

    /// A picked cell's turn (`deepen._expand`'s first half): its branches, the likeliest
    /// `branches` of them, or None where the cell is refused before its children.
    fn prepare(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, target: Target) -> Prep {
        let (pos, pair, level) = match target {
            Target::Root((k, i, j)) => (self.root.comps[k].clone(), self.root.pair(i, j), 0),
            Target::Node(at, (i, j)) => {
                let node = &self.nodes[at];
                (node.pos.clone(), [node.rows[i].clone(), node.cols[j].clone()], node.level)
            }
        };
        let prep = Prep {
            target,
            level,
            branches: None,
            notes: Vec::new(),
            replace_cells: 0,
            live: 0,
            owed: 0,
            replaced: 0,
            resumed: 0,
            fault: None,
        };
        self.turn_prep(reg, encoder, &pos, &pair, prep)
    }

    /// `prepare`'s turn at `pos` on `pair` (side 0's action, side 1's), into `prep`: the
    /// branches kept, the mid-turn and post-faint replacements read on (IKA-476, IKA-477). M-SM's
    /// cells (`smmcts.rs`) resolve their turns here too.
    fn turn_prep(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pos: &Position,
        pair: &[SideAct; 2],
        prep: Prep,
    ) -> Prep {
        match self.turn_cut(reg, encoder, pos, pair, prep) {
            (prep, None) => prep,
            (prep, Some(branches)) => self.turn_replace(reg, encoder, prep, branches),
        }
    }

    /// `turn_prep`'s first half: the turn resolved, a mid-turn replacement read on, and the
    /// likeliest branches kept; None where the cell stops here (`prep` says why).
    fn turn_cut(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pos: &Position,
        pair: &[SideAct; 2],
        prep: Prep,
    ) -> (Prep, Option<Vec<(f64, Position)>>) {
        let actions = [slot_actions(&pair[0]), slot_actions(&pair[1])];
        let result = resolve_turn(reg, pos, &actions, self.budget);
        self.turn_cut_after(reg, encoder, result, prep)
    }

    /// `turn_cut` on its turn already resolved. M-SM (`smmcts.rs`) runs its two halves itself
    /// (`turn_cut_head`, `turn_cut_tail`), scoring a whole batch's pauses together between them.
    fn turn_cut_after(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        result: Result<crate::resolve::TurnResult<'_>, String>,
        prep: Prep,
    ) -> (Prep, Option<Vec<(f64, Position)>>) {
        match self.turn_cut_head(result, prep) {
            Err(prep) => (prep, None),
            Ok((mut prep, branches, suspended)) => {
                let got = if suspended.is_empty() {
                    None
                } else {
                    let got = self.resumed(reg, encoder, &suspended, 0);
                    prep.notes.append(&mut self.side_notes);
                    Some(got)
                };
                self.turn_cut_tail(prep, branches, got)
            }
        }
    }

    /// `turn_cut_after`'s first half: the turn's own branches and its mid-turn pauses, or the
    /// cell stopped here (`prep` says why).
    #[allow(clippy::type_complexity)]
    fn turn_cut_head<'t>(
        &self,
        result: Result<crate::resolve::TurnResult<'t>, String>,
        mut prep: Prep,
    ) -> Result<(Prep, Vec<(f64, Position)>, Vec<crate::resolve::Suspended<'t>>), Prep> {
        let result = match result {
            Ok(result) => result,
            Err(reason) => {
                prep.notes.push(format!("the port refused a deepened cell's turn: {reason}"));
                return Err(prep);
            }
        };
        prep.notes.extend(result.unmodelled.iter().cloned());
        if result.branches.is_empty() && result.suspended.is_empty() {
            return Err(prep);
        }
        // IKA-477: a turn that pauses for a mid-turn replacement (a self-switching move, an Eject
        // Button) is read on as a game is: the side that owes it sends in the option whose rest of
        // the turn the leaf values best for it, as the depth-1 fill folds it (`Best`). Before,
        // such a cell was refused and kept its depth-1 value.
        if !result.suspended.is_empty() && !self.replace {
            return Err(prep);
        }
        let branches: Vec<(f64, Position)> = result.branches.into_iter().map(|b| (b.probability, b.position)).collect();
        Ok((prep, branches, result.suspended))
    }

    /// `turn_cut_after`'s second half: the pauses' branches (`resumed`'s answer, None where the
    /// turn did not pause) added, and the likeliest branches kept.
    fn turn_cut_tail(
        &mut self,
        mut prep: Prep,
        mut branches: Vec<(f64, Position)>,
        resumed: Option<Result<(Vec<(f64, Position)>, u64), Replacing>>,
    ) -> (Prep, Option<Vec<(f64, Position)>>) {
        if let Some(got) = resumed {
            match got {
                Ok((list, cells)) => {
                    prep.resumed += 1;
                    prep.replace_cells += cells;
                    branches.extend(list);
                }
                Err(Replacing::Refused(why)) => {
                    prep.notes.push(format!("a deepened cell's mid-turn replacement was refused: {why}"));
                    return (prep, None);
                }
                Err(Replacing::Fault(fault)) => {
                    prep.fault = Some(fault);
                    return (prep, None);
                }
            }
        }
        branches.sort_by(|a, b| b.0.total_cmp(&a.0));
        if branches.len() > self.branches {
            // IKA-477: the likeliest `branches`, and every branch tied with the last of them (a
            // speed tie's two sides weigh the same; keeping one by the resolver's order breaks
            // the mirror), and every finished game (it needs no child, and dropping it moves the
            // cell's value). With `replace` off, the likeliest `branches` alone, as before.
            let last = branches[self.branches - 1].0;
            let tied = |p: f64| (p - last).abs() <= 1e-12 * p.abs().max(last.abs());
            let mut k = 0usize;
            let wide = self.replace;
            branches.retain(|(p, b)| {
                k += 1;
                k <= self.branches || (wide && (tied(*p) || b.ended))
            });
            prep.notes.push(format!("depth-2 kept the {} likeliest branches of a refined cell", self.branches));
        }
        (prep, Some(branches))
    }

    /// `turn_prep`'s second half: the kept branches that owe a replacement read after it
    /// (with `replace`), and the cell's branches closed (`turn_close`).
    fn turn_replace(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        mut prep: Prep,
        mut branches: Vec<(f64, Position)>,
    ) -> Prep {
        // IKA-476: a branch that owes a replacement (a faint at the end of the turn) is read after
        // the replacement, as a game is played: the replacement node solved on the leaf, each
        // pair of replacements a branch at the product of the two strategies' weights. Before,
        // the child played its next turn with the fainted slot empty, and so did every node
        // below it.
        // IKA-477: no second cut after the replacements: a kept branch keeps its whole
        // probability, however its replacement node splits it (a cut there dropped the split
        // faint branches against the unsplit ones). A replacement whose newcomer faints on
        // entering is replaced again, as the game does at its next step (three times at most).
        if self.replace {
            let mut out: Vec<(f64, Position)> = Vec::with_capacity(branches.len());
            let mut work: Vec<(f64, Position, usize)> = branches.into_iter().map(|(p, b)| (p, b, 0)).collect();
            while let Some((p, b, depth)) = work.pop() {
                if b.ended || depth >= 3 || !crate::resolve::commands::replacements_needed(&b).iter().flatten().any(|o| *o) {
                    out.push((p, b));
                    continue;
                }
                let got = self.replaced(reg, encoder, &b);
                prep.notes.append(&mut self.side_notes);
                match got {
                    Ok((list, cells)) => {
                        prep.replaced += 1;
                        prep.replace_cells += cells;
                        work.extend(list.into_iter().map(|(w, after)| (p * w, after, depth + 1)));
                    }
                    Err(Replacing::Refused(why)) => {
                        prep.notes.push(format!("a deepened cell's replacement was refused: {why}"));
                        return prep;
                    }
                    Err(Replacing::Fault(fault)) => {
                        prep.fault = Some(fault);
                        return prep;
                    }
                }
            }
            out.sort_by(|a, b| b.0.total_cmp(&a.0));
            branches = out;
        }
        Self::turn_close(prep, branches)
    }

    /// A cell's branches as its `Prep` keeps them: their total, and the live ones and those
    /// still owing a replacement counted.
    fn turn_close(mut prep: Prep, branches: Vec<(f64, Position)>) -> Prep {
        let total: f64 = branches.iter().map(|b| b.0).sum();
        if total <= 0.0 {
            return prep;
        }
        for (_, b) in &branches {
            if b.ended {
                continue;
            }
            prep.live += 1;
            if crate::resolve::commands::replacements_needed(b).iter().flatten().any(|o| *o) {
                prep.owed += 1;
            }
        }
        prep.branches = Some((branches, total));
        prep
    }

    /// IKA-476: the replacement node of `pos` (an open position that owes a replacement) on the
    /// leaf: each side's options (`replacephase::options_of`), every pair's phase scored on the
    /// children's server, the zero-sum game solved, and each pair the equilibrium plays as the
    /// position its phase ends in (a draw the phase opens read at its likeliest), at its weight;
    /// and the node's cells (the caller counts them when it adopts the cell). The port refusing
    /// a phase is a refusal; the server failing is a fault.
    fn replaced(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pos: &Position,
    ) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
        let server = crate::served::Server::from_json(&self.child_base["server"])
            .map_err(|e| Replacing::Fault(json!({ "fault": e })))?;
        let job = self.replace_job(reg, encoder, pos)?;
        let mut stats = crate::served::Stats::default();
        let values = crate::replacenode::score_jobs(&server, &encoder.widths, &[&job.job], &mut stats)
            .map_err(Replacing::Fault)?
            .pop()
            .ok_or_else(|| Replacing::Fault(json!({ "fault": "the replacement node was not scored" })))?;
        self.wait_us += stats.wait_ns as f64 / 1e3;
        self.leaf_requests += stats.requests;
        self.replace_finish(reg, pos, &job, values)
    }

    /// `replaced`'s first half: each side's options and every pair's phase encoded (M-SM
    /// scores a batch's jobs in one request, `smmcts.rs`).
    fn replace_job(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, pos: &Position) -> Result<ReplaceJob, Replacing> {
        let needed = crate::resolve::commands::replacements_needed(pos);
        let options = [crate::replacephase::options_of(pos, 0, &needed[0]), crate::replacephase::options_of(pos, 1, &needed[1])];
        let pairs: Vec<[Vec<crate::resolve::SlotAction>; 2]> =
            options[0].iter().flat_map(|a| options[1].iter().map(move |b| [a.clone(), b.clone()])).collect();
        let job = crate::replacenode::encode_job(reg, encoder, pos, &pairs, self.rules)
            .map_err(|v| Replacing::Refused(v.to_string()))?;
        Ok(ReplaceJob { options, job })
    }

    /// `replaced`'s second half on the job's scored `values`: the game solved and each pair it
    /// plays read to the positions its phase ends in, at its weight; and the node's cells.
    fn replace_finish(
        &mut self,
        reg: &Reg,
        pos: &Position,
        job: &ReplaceJob,
        values: Vec<f64>,
    ) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
        let refused = Replacing::Refused;
        let options = &job.options;
        let (m, n) = (options[0].len(), options[1].len());
        let mut ended = 0u64;
        let (cells, _) = crate::replacenode::job_matrix(&job.job, values, false, &mut ended, m, n)
            .map_err(|v| refused(v.to_string()))?;
        let eq = solve_zero(&cells, m, n).ok_or_else(|| refused("the replacement node's game was not solved".into()))?;
        let mut out = Vec::new();
        for (a, xa) in eq.x.iter().enumerate() {
            for (b, yb) in eq.ys[0].iter().enumerate() {
                let w = xa * yb;
                if w <= SUPPORT {
                    continue;
                }
                let chosen = [options[0][a].clone(), options[1][b].clone()];
                for (weight, after) in self.phase_branches(reg, pos, chosen).map_err(refused)? {
                    out.push((w * weight, after));
                }
            }
        }
        if out.is_empty() {
            return Err(refused("the replacement node's game has no support".into()));
        }
        Ok((out, (m * n) as u64))
    }

    /// One pair of replacements (`chosen`, each side's) played on `pos`: the positions its phase
    /// ends in, at their weights. IKA-477: every draw the phase opens, at its weight
    /// (`commands::lead_branches`' breadth-first replay), not its likeliest alone. The port
    /// refusing the phase, or a draw of no weight, is an error.
    fn phase_branches(
        &mut self,
        reg: &Reg,
        pos: &Position,
        chosen: [Vec<SlotAction>; 2],
    ) -> Result<Vec<(f64, Position)>, String> {
        let mut out = Vec::new();
        let mut pending: std::collections::VecDeque<(Vec<usize>, f64)> = std::collections::VecDeque::new();
        pending.push_back((Vec::new(), 1.0));
        while let Some((presets, weight)) = pending.pop_front() {
            let mut at = 0usize;
            let mut opened: Option<Vec<f64>> = None;
            let (after, notes) = crate::resolve::commands::replacement_phase_drawn(reg, pos, chosen.clone(), |weights| {
                if at < presets.len() {
                    at += 1;
                    return Ok(presets[at - 1]);
                }
                if opened.is_none() {
                    opened = Some(weights.to_vec());
                }
                Ok(0)
            })?;
            self.side_notes.extend(notes);
            match opened {
                None => out.push((weight, after)),
                Some(weights) => {
                    let total: f64 = weights.iter().sum();
                    if total <= 0.0 || presets.len() >= 8 {
                        return Err("a replacement phase's draw has no weight".into());
                    }
                    for (i, x) in weights.iter().enumerate() {
                        if *x > 0.0 {
                            let mut next = presets.clone();
                            next.push(i);
                            pending.push_back((next, weight * x / total));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// IKA-477: a root cell's subtree for inspection (`deepenRun`'s `dump`, a debugging aid): the
    /// completion's position, the pair, and each branch's weight with its finished result or its
    /// child node (position, menus, matrix, value, strategies, refined cells).
    fn dump(&self, cell: &Value) -> Value {
        let Some(c) = cell.as_array().filter(|c| c.len() == 3) else {
            return json!({ "fault": "a dumped cell is [k, i, j]" });
        };
        let key = (c[0].as_u64().unwrap_or(0) as usize, c[1].as_u64().unwrap_or(0) as usize, c[2].as_u64().unwrap_or(0) as usize);
        if key.0 >= self.root.comps.len() || key.1 >= self.root.m() || key.2 >= self.root.n() {
            return json!({ "fault": "a dumped cell is outside the root" });
        }
        let node = |at: usize| -> Value {
            let n = &self.nodes[at];
            json!({
                "position": n.pos.to_json(),
                "rows": codes(&n.rows),
                "cols": codes(&n.cols),
                "payoff": n.payoff,
                "value": n.eq.value,
                "x": n.eq.x,
                "y": n.eq.ys[0],
                "refined": n.children.keys().map(|&(i, j)| [i, j]).collect::<Vec<_>>(),
            })
        };
        let pair = self.root.pair(key.1, key.2);
        json!({
            "cell": [key.0, key.1, key.2],
            "position": self.root.comps[key.0].to_json(),
            "pair": [codes(std::slice::from_ref(&pair[0])), codes(std::slice::from_ref(&pair[1]))],
            "price": self.root.prices[key.0][key.1 * self.root.n() + key.2],
            "branches": self.root.children.get(&key).map(|kids| kids.iter().map(|(w, kid)| match kid {
                Kid::Done(v) => json!({ "weight": w, "done": v }),
                Kid::Node(at) => json!({ "weight": w, "node": node(*at) }),
            }).collect::<Vec<_>>()),
        })
    }

    /// H2, a test and debug hook (as `dump` is; nothing on the production roads asks for it):
    /// the matrix a child without the oracle is filled with on
    /// `{"position": P, "rows": [A..], "cols": [A..]}` (side 0's, side 1's), and its value; the
    /// read is left as it was (`deepenRun`'s `fill`). A malformed ask answers a fault rather
    /// than a panic, which would lose the read (`deepen_run` holds it out of `READS` until
    /// the answer is made).
    fn fill_check(&self, reg: &Reg, encoder: &crate::encode::Encoder, ask: &Value) -> Value {
        let position = &ask["position"];
        if crate::held::held_id(position).is_none() && position["sides"].as_array().is_none_or(|s| s.len() != 2) {
            return json!({ "fault": "fill's position is neither a position of two sides nor a held one" });
        }
        let (rows, cols) = match (read_codes(&ask["rows"], "fill's rows"), read_codes(&ask["cols"], "fill's cols")) {
            (Ok(rows), Ok(cols)) => (rows, cols),
            (Err(e), _) | (_, Err(e)) => return json!({ "fault": e }),
        };
        // What the shape check above cannot see (a held number the port does not hold, a side
        // that does not read) panics deeper down: caught here, a fault.
        let filled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let pos = crate::held::position(position);
            let request = child_request(&self.child_base, reg, &pos, &rows, &cols, false);
            child_fill(reg, encoder, &request, rows.len(), cols.len())
        }));
        let Ok(got) = filled else {
            return json!({ "fault": "fill's ask could not be filled (a malformed position?)" });
        };
        match got.filled.got {
            Ok(Ok(payoff)) => json!({ "payoff": payoff, "value": got.eq.map(|e| e.value) }),
            Ok(Err(why)) => json!({ "refused": why }),
            Err(fault) => fault,
        }
    }

    /// IKA-477: the branches of a turn's mid-turn replacements (`pauses`): for each pause, every
    /// option of the side that owes it resumed (`commands::alternatives_wanted`, the pauses
    /// sharing the turn's budget as the fill's fold does), each option's positions scored on the
    /// children's server (a finished game at its result), and the option whose expected value is
    /// best for that side kept, its branches at the pause's probability times theirs; and the
    /// positions scored (the caller counts them when it adopts the cell). A pause inside an
    /// option is read on the same way first, four deep at most (as `commands::flatten` folds it).
    ///
    /// Phase C-2: the pauses are built first (`resume_build`), scored in rounds (`score_resume`:
    /// each round every pause whose options are settled, packed by graph bucket) and read in the
    /// order they were met (`resume_walk`): the same values, notes and refusals as one request a
    /// pause.
    fn resumed(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pauses: &[crate::resolve::Suspended<'_>],
        depth: usize,
    ) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
        let mut ids = 0usize;
        let plan = resume_build(reg, pauses, depth, &mut ids);
        let mut values: Vec<Option<Vec<f64>>> = vec![None; ids];
        self.score_resume(encoder, &[&plan], &mut values).map_err(Replacing::Fault)?;
        let mut notes = Vec::new();
        let got = resume_read(&plan, &values, &mut notes);
        self.side_notes.extend(notes);
        got
    }

    /// Phase C-2: the pauses of `plans` scored on the children's server, round by round until
    /// every pause a walk reaches has its values (`values`, by pause id). A round's pauses are
    /// sent together, consecutive ones in one request while they and their sum share a graph
    /// bucket (`replacenode::packs`; `POKEURAOU_REPLACEMENT_PACK=0`: one request a pause). A
    /// row's value depends only on its inputs within a bucket's graph, so each pause gets the
    /// values its own request gave. A server failure is a fault.
    fn score_resume(
        &mut self,
        encoder: &crate::encode::Encoder,
        plans: &[&ResumeLevel],
        values: &mut [Option<Vec<f64>>],
    ) -> Result<(), Value> {
        let mut server: Option<crate::served::Server> = None;
        loop {
            let mut collect = ResumeCollect { needs: Vec::new(), encoder, rules: self.rules };
            let mut waiting = false;
            for plan in plans {
                if matches!(resume_walk(plan, values, None, Some(&mut collect)), Walked::Waiting) {
                    waiting = true;
                }
            }
            let needs = collect.needs;
            if needs.is_empty() {
                if waiting {
                    return Err(json!({ "fault": "a mid-turn replacement waits on no request" }));
                }
                return Ok(());
            }
            if server.is_none() {
                server = Some(crate::served::Server::from_json(&self.child_base["server"]).map_err(|e| json!({ "fault": e }))?);
            }
            let server = server.as_ref().expect("a server");
            let rows: Vec<usize> = needs.iter().map(|n| n.rows).collect();
            let groups = if crate::replacenode::packing().map_err(|e| json!({ "fault": e }))? {
                crate::replacenode::packs(&rows)
            } else {
                (0..rows.len()).map(|j| j..j + 1).collect()
            };
            let mut stats = crate::served::Stats::default();
            for group in groups {
                let blocks: Vec<&crate::encode::Encoded> = needs[group.clone()].iter().map(|n| &n.encoded).collect();
                let counts: Vec<usize> = rows[group.clone()].to_vec();
                let batch = crate::served::begin(server, &encoder.widths, &blocks, &counts, &mut stats)
                    .map_err(crate::beliefnode::server_failed)?;
                let got = crate::served::finish(server, batch, &mut stats).map_err(crate::beliefnode::server_failed)?;
                let mut at = 0usize;
                for need in &needs[group] {
                    values[need.id] = Some(got[at..at + need.rows].to_vec());
                    at += need.rows;
                }
            }
            self.wait_us += stats.wait_ns as f64 / 1e3;
            self.leaf_requests += stats.requests;
        }
    }

    /// One step's picked cells refined (IKA-467): their turns, the children's menus in one
    /// request, the children's fills and LPs (on the cell threads where there are several and
    /// a pool), adopted in the order picked until the counted `cells` are spent, and the tree
    /// solved again once.
    fn step(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        targets: Vec<Target>,
        cells: Option<u64>,
    ) -> Result<(), Value> {
        let clock = Instant::now();
        let mut preps: Vec<Prep> = targets.into_iter().map(|t| self.prepare(reg, encoder, t)).collect();
        // The root's cells once a step: the step solves the root once (`Cost.root`).
        self.root_sum += (self.root.comps.len() * self.root.m() * self.root.n()) as u64;
        let mut clock = self.phase(1, clock);
        // The children's menus by the Q: every live branch of every picked cell, in order. H5:
        // with the cache, each position the read has no menus for yet, once.
        let positions: Vec<Position> = preps
            .iter()
            .filter_map(|p| p.branches.as_ref())
            .flat_map(|(branches, _)| branches.iter().filter(|b| !b.1.ended).map(|b| b.1.clone()))
            .collect();
        // H5: each position written out once (`ChildKey`), its text the cache's key and its JSON
        // what a cell thread reads its copy from; both shared by count from here on.
        let keys: Option<Vec<ChildKey>> = self.child_cache.as_ref().map(|_| positions.iter().map(ChildKey::of).collect());
        let mut menus = match &keys {
            None => self.rank(reg, encoder, &positions)?,
            Some(keys) => {
                let mut first: HashSet<&str> = HashSet::new();
                let mut wanted: Vec<Position> = Vec::new();
                let mut wanted_keys: Vec<Arc<str>> = Vec::new();
                let cache = self.child_cache.as_ref().expect("a cache with keys");
                for (pos, key) in positions.iter().zip(keys) {
                    if !cache.menus.contains_key(&*key.text) && first.insert(&key.text) {
                        wanted.push(pos.clone());
                        wanted_keys.push(Arc::clone(&key.text));
                    }
                }
                let ranked = self.rank(reg, encoder, &wanted)?;
                let cache = self.child_cache.as_mut().expect("a cache with keys");
                for (key, menus) in wanted_keys.into_iter().zip(ranked) {
                    cache.menus.insert(key, menus);
                }
                keys.iter().map(|key| cache.menus[&*key.text].clone()).collect::<Vec<_>>()
            }
        }
        .into_iter();
        drop(positions);
        let mut keys = keys.map(Vec::into_iter);
        let mut menus_of: Vec<Vec<[Vec<SideAct>; 2]>> = Vec::with_capacity(preps.len());
        let mut keys_of: Vec<Vec<ChildKey>> = Vec::with_capacity(preps.len());
        for prep in preps.iter_mut() {
            let live = prep.branches.as_ref().map_or(0, |(b, _)| b.iter().filter(|x| !x.1.ended).count());
            let mine: Vec<[Vec<SideAct>; 2]> = (0..live).map(|_| menus.next().expect("a menu per live branch")).collect();
            if mine.iter().any(|[a, b]| a.is_empty() || b.is_empty()) {
                prep.branches = None;
            }
            menus_of.push(mine);
            if let Some(keys) = keys.as_mut() {
                keys_of.push((0..live).map(|_| keys.next().expect("a key per live branch")).collect());
            }
        }
        clock = self.phase(2, clock);
        // The children's fills (H2, batched): every live branch's child of every picked cell at
        // once, their stages together (`fill_children`), each stage one request to the server.
        // A child after the budget, or after a refused sibling, is filled and not adopted.
        // H5: with the cache, a position the read has adopted is not filled again, and two
        // children of the step at one position are filled once.
        let mut children: Vec<(usize, &Position, &[SideAct], &[SideAct])> = Vec::new();
        let mut child_keys: Vec<ChildKey> = Vec::new();
        for (p, prep) in preps.iter().enumerate() {
            let Some((branches, _)) = &prep.branches else { continue };
            let mut mine = menus_of[p].iter();
            for (b, (_, pos)) in branches.iter().filter(|b| !b.1.ended).enumerate() {
                let [rows, cols] = mine.next().expect("a menu per live branch");
                children.push((p, pos, rows, cols));
                if let Some(keys) = keys_of.get(p) {
                    child_keys.push(keys[b].clone());
                }
            }
        }
        drop(keys_of);
        let mut each: Vec<Vec<Ready>> = (0..preps.len()).map(|_| Vec::new()).collect();
        match self.child_cache.as_ref() {
            None => {
                let done = self.fill_children(reg, encoder, &children, None);
                for ((p, ..), made) in children.iter().zip(done) {
                    each[*p].push(Ready { key: None, made: Some(made) });
                }
            }
            Some(cache) => {
                let mut first: HashMap<&str, usize> = HashMap::new();
                let mut todo: Vec<(usize, &Position, &[SideAct], &[SideAct])> = Vec::new();
                let mut written: Vec<Arc<Value>> = Vec::new();
                for (child, key) in children.iter().zip(&child_keys) {
                    if !cache.fills.contains_key(&*key.text) && !first.contains_key(&*key.text) {
                        first.insert(&key.text, todo.len());
                        todo.push(*child);
                        written.push(Arc::clone(&key.json));
                    }
                }
                let done = self.fill_children(reg, encoder, &todo, Some(&written));
                for ((p, ..), key) in children.iter().zip(&child_keys) {
                    let made = first.get(&*key.text).map(|&k| done[k].clone());
                    each[*p].push(Ready { key: Some(Arc::clone(&key.text)), made });
                }
            }
        }
        drop(children);
        let ready: Vec<std::vec::IntoIter<Ready>> = each.into_iter().map(Vec::into_iter).collect();
        let mut refined: Vec<Target> = Vec::with_capacity(preps.len());
        let mut cache = self.child_cache.take();
        let adopted = self.adopt_all(preps, menus_of, ready, cells, cache.as_mut(), &mut refined);
        self.child_cache = cache;
        adopted?;
        clock = self.phase(3, clock);
        self.propagate(&refined);
        self.phase(4, clock);
        Ok(())
    }

    /// The step's picked cells adopted in the order picked (`step`'s second half), each with its
    /// children's fills (`ready`, read through `cache` where the read keeps one), until the
    /// counted `cells` are spent; the cells that took a deeper value pushed on `refined`.
    fn adopt_all(
        &mut self,
        preps: Vec<Prep>,
        menus_of: Vec<Vec<[Vec<SideAct>; 2]>>,
        mut ready: Vec<std::vec::IntoIter<Ready>>,
        cells: Option<u64>,
        mut cache: Option<&mut ChildCache>,
        refined: &mut Vec<Target>,
    ) -> Result<(), Value> {
        for (k, ((prep, menus), ready)) in preps.into_iter().zip(menus_of).zip(ready.iter_mut()).enumerate() {
            // On a budget of counted cells a step stops where a step of one cell would: the
            // cells after the budget is spent are left as they were, not counted, and their
            // fills (made at once on the cell threads) go unused.
            if k > 0 && cells.is_some_and(|c| self.spent >= c) {
                self.cut += 1;
                break;
            }
            if let Some(fault) = prep.fault {
                return Err(fault);
            }
            let target = prep.target;
            self.spent += 1 + prep.replace_cells;
            self.live_branches += prep.live;
            self.owed_branches += prep.owed;
            self.replaced_count += prep.replaced;
            self.resumed_count += prep.resumed;
            self.refines += 1;
            self.level_sum += prep.level as u64;
            self.notes.extend(prep.notes);
            let took = match prep.branches {
                None => false,
                Some((branches, total)) => {
                    let mut fill = |_: &Position, _: &[SideAct], _: &[SideAct]| -> ChildFill {
                        let Ready { key, made } = ready.next().expect("a fill per live branch");
                        match (key, cache.as_deref_mut()) {
                            (Some(key), Some(cache)) => cache.adopt(key, made),
                            _ => made.expect("a fill made for a child without the cache"),
                        }
                    };
                    self.adopt(target, prep.level, branches, total, menus, &mut fill)?
                }
            };
            if took {
                self.expanded += 1;
                refined.push(target);
            } else {
                self.refused_count += 1;
                match target {
                    Target::Root(cell) => {
                        self.root.refused.insert(cell);
                    }
                    Target::Node(at, cell) => {
                        self.nodes[at].refused.insert(cell);
                    }
                }
            }
        }
        Ok(())
    }

    /// The Q's menus of `positions` (`menus_of`, one pass), in order; none asked for none.
    fn rank(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        positions: &[Position],
    ) -> Result<Vec<[Vec<SideAct>; 2]>, Value> {
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        let server = crate::served::Server::from_json(&self.q_server).map_err(|e| json!({ "fault": e }))?;
        let got = crate::qmenus::menus_of(
            reg, encoder, positions, self.menu_width(), &server, self.rules, self.properties, EPS, Q_CHUNK,
        )?;
        self.wait_us += got.stats.wait_ns as f64 / 1e3;
        self.q_requests += got.stats.requests;
        self.child_passes += 1;
        self.child_ranked += positions.len() as u64;
        Ok(got.menus)
    }

    /// The children's fills (H2, batched): each child (its prep, position and two menus) a
    /// `ChildRun`; stage by stage, every child's rectangles resolved and encoded (on the cell
    /// threads where there are several children and a pool, each thread with its own encoder and
    /// its own copy of the position), all of them scored in one request to the leaf's server
    /// from this thread, and each child's matrices folded and handed back to its machine. A
    /// child's answer is the one its rectangles asked one request at a time give: the server
    /// scores a row by the row alone (the stand-in leaf; a GPU's sums may move in their last bit
    /// with the batch). A failed request is a fault of every child that asked in it.
    fn fill_children(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        children: &[(usize, &Position, &[SideAct], &[SideAct])],
        written: Option<&[Arc<Value>]>,
    ) -> Vec<ChildFill> {
        let mut runs: Vec<ChildRun> =
            children.iter().map(|(_, _, r, c)| ChildRun::new([r.len(), c.len()], self.child_oracle)).collect();
        let ranked: Vec<[&[SideAct]; 2]> = children.iter().map(|(_, _, r, c)| [*r, *c]).collect();
        let pool = crate::par::Pool::global().filter(|_| children.len() > 1);
        // The cell threads' copies of the positions: the cache's JSON where the read keeps one
        // (`written`, aligned with `children`), else each written out here.
        let written: Vec<Arc<Value>> = match (pool, written) {
            (None, _) => Vec::new(),
            (Some(_), Some(written)) => written.to_vec(),
            (Some(_), None) => children.iter().map(|c| Arc::new(c.1.to_json())).collect(),
        };
        if pool.is_some() {
            self.parallel_fills += children.len() as u64;
        }
        let (budget, encoding) = (self.child_budget, self.child_rules);
        let server = crate::served::Server::from_json(&self.child_base["server"]);
        let widths = &encoder.widths;
        loop {
            let active: Vec<usize> = (0..runs.len()).filter(|&k| !runs[k].asks.is_empty()).collect();
            if active.is_empty() {
                break;
            }
            let prepped: Vec<Vec<RectPrep>> = match pool {
                Some(pool) => {
                    let (runs, ranked, written, active) = (&runs, &ranked, &written, &active);
                    pool.map_with(
                        active.len(),
                        || ThreadEncoder::of(reg),
                        |own, a| {
                            let k = active[a];
                            let pos = Position::from_json(&written[k]);
                            runs[k].asks.iter().map(|rect| rect_leaves(reg, own.get(), &pos, ranked[k], rect, budget, encoding)).collect()
                        },
                    )
                }
                None => active
                    .iter()
                    .map(|&k| {
                        runs[k].asks.iter().map(|rect| rect_leaves(reg, encoder, children[k].1, ranked[k], rect, budget, encoding)).collect()
                    })
                    .collect(),
            };
            // Every rectangle a machine will read (each child's up to its first refusal), one
            // request.
            let places = stage_places(&prepped, |leaves| leaves.rows(widths));
            let mut blocks: Vec<&crate::encode::Encoded> = Vec::new();
            let mut rows: Vec<usize> = Vec::new();
            for (preps, mine) in prepped.iter().zip(&places) {
                for (prep, &(_, n)) in preps.iter().zip(mine) {
                    let Ok(Ok(leaves)) = prep else { unreachable!("a place is a filled rectangle's") };
                    blocks.push(&leaves.encoded);
                    rows.push(n);
                }
            }
            let values: Result<Vec<f64>, Value> = match (&server, blocks.is_empty()) {
                (_, true) => Ok(Vec::new()),
                (Err(e), false) => Err(json!({ "fault": e })),
                (Ok(server), false) => {
                    let mut stats = crate::served::Stats::default();
                    let got = crate::served::begin(server, widths, &blocks, &rows, &mut stats)
                        .and_then(|batch| crate::served::finish(server, batch, &mut stats))
                        .map_err(crate::beliefnode::server_failed);
                    self.wait_us += stats.wait_ns as f64 / 1e3;
                    self.leaf_requests += stats.requests;
                    got
                }
            };
            drop(blocks);
            // The folded cells of each child's served rectangles (`foldedCells`).
            for ((&k, preps), mine) in active.iter().zip(&prepped).zip(&places) {
                let folded: usize = preps.iter().take(mine.len()).filter_map(|p| p.as_ref().ok()?.as_ref().ok()).map(|l| l.folds.len()).sum();
                runs[k].folded += folded as u64;
            }
            let answers = stage_answers(prepped, places, &values, |leaves, values| match leaves.matrix(values) {
                Ok(matrix) => Ok(Ok((matrix, leaves.notes))),
                Err(e) => Err(json!({ "fault": e })),
            });
            for (&k, answers) in active.iter().zip(answers) {
                runs[k].take(answers);
            }
        }
        runs.into_iter().zip(&ranked).map(|(run, r)| run.into_fill(*r)).collect()
    }

    /// Adds the time since `since` to phase `k`; now.
    fn phase(&mut self, k: usize, since: Instant) -> Instant {
        let now = Instant::now();
        self.phase_us[k] += (now - since).as_secs_f64() * 1e6;
        now
    }

    /// A picked cell's children made of its fills (`deepen._expand`'s second half): Ok(true)
    /// when it took a deeper value. `fill` answers each live branch's fill, in order.
    fn adopt(
        &mut self,
        target: Target,
        level: usize,
        branches: Vec<(f64, Position)>,
        total: f64,
        menus: Vec<[Vec<SideAct>; 2]>,
        fill: &mut dyn FnMut(&Position, &[SideAct], &[SideAct]) -> ChildFill,
    ) -> Result<bool, Value> {
        let mut made: Vec<(f64, Result<Child, f64>)> = Vec::with_capacity(branches.len());
        let mut menus = menus.into_iter();
        for (probability, child_pos) in branches {
            let weight = probability / total;
            if child_pos.ended {
                let Some(value) = crate::objective::decided(&child_pos) else {
                    return Err(json!({ "fault": "a finished branch has no result" }));
                };
                made.push((weight, Err(value)));
                continue;
            }
            let [rows, cols] = menus.next().expect("a menu per live branch");
            let ChildFill { filled, eq, menus: grown, cells, requests, folded, oracle } = fill(&child_pos, &rows, &cols);
            let payoff = match self.absorb(filled)? {
                Ok(flat) => flat,
                Err(why) => {
                    self.notes.insert(why);
                    return Ok(false);
                }
            };
            // H2: the child's menus as its oracle left them, and the cells it evaluated (each
            // once), not the final matrix's: the probes are paid for too.
            let [rows, cols] = grown.unwrap_or([rows, cols]);
            // One fill a child, however many rectangles its oracle asked: `fills` is what a
            // `deepen.Cost` prices at `fill` (one crossing and one call into the leaf, about
            // 5 ms), and since a step sends every child's rectangles of a stage in one request
            // (`fill_children`) a rectangle is not a crossing. The probes' cells are charged in
            // `spent` (at `Cost.cell`), the rectangles counted in `childOracle.rects`, the
            // crossings in `leafRequests`. A cache's copy (no rectangle) is no fill. Without
            // the oracle a child is one rectangle, so this is the count before H2, to the bit.
            self.fills += requests.min(1);
            self.spent += cells;
            self.folded_cells += folded;
            self.child_oracle_count.add(&oracle);
            let Some(eq) = eq else {
                return Ok(false);
            };
            made.push((
                weight,
                Ok(Child {
                    pos: child_pos,
                    rows,
                    cols,
                    payoff,
                    eq,
                    level: level + 1,
                    up: match target {
                        Target::Root(cell) => Up::Root(cell),
                        Target::Node(at, cell) => Up::Node(at, cell),
                    },
                    children: BTreeMap::new(),
                    refused: BTreeSet::new(),
                }),
            ));
        }
        let mut kept: Branches = Vec::with_capacity(made.len());
        for (weight, got) in made {
            match got {
                Err(value) => kept.push((weight, Kid::Done(value))),
                Ok(child) => {
                    self.nodes.push(child);
                    kept.push((weight, Kid::Node(self.nodes.len() - 1)));
                }
            }
        }
        match target {
            Target::Root(cell) => {
                self.root.children.insert(cell, kept);
            }
            Target::Node(at, cell) => {
                self.nodes[at].children.insert(cell, kept);
            }
        }
        self.deepest = self.deepest.max(level + 1);
        Ok(true)
    }

    fn kid_value(&self, kid: &Kid) -> f64 {
        match kid {
            Kid::Done(v) => *v,
            Kid::Node(at) => self.nodes[*at].eq.value,
        }
    }

    fn cell_value(&self, kids: &Branches) -> f64 {
        kids.iter().map(|(w, k)| w * self.kid_value(k)).sum()
    }

    /// Write the refined cells' values and re-solve every node on their paths up to the root
    /// (`deepen._propagate`), each once (IKA-467): the deepest first, so a node reads its
    /// children's new answers, and the root last. A node whose LP fails keeps its last answer,
    /// and its path stops there: its parent is solved again only for another of its cells.
    fn propagate(&mut self, refined: &[Target]) {
        // The cells to write again, by node (the deepest, then the first made, first).
        let mut below: BTreeMap<(std::cmp::Reverse<usize>, usize), BTreeSet<(usize, usize)>> = BTreeMap::new();
        let mut root: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
        for target in refined {
            match *target {
                Target::Root(cell) => {
                    root.insert(cell);
                }
                Target::Node(at, cell) => {
                    below.entry((std::cmp::Reverse(self.nodes[at].level), at)).or_default().insert(cell);
                }
            }
        }
        while let Some(((_, at), cells)) = below.pop_first() {
            let values: Vec<((usize, usize), f64)> =
                cells.iter().map(|cell| (*cell, self.cell_value(&self.nodes[at].children[cell]))).collect();
            let node = &mut self.nodes[at];
            let n = node.n();
            for (cell, value) in values {
                node.payoff[cell.0 * n + cell.1] = value;
            }
            match solve_zero(&node.payoff, node.rows.len(), n) {
                Some(eq) => node.eq = eq,
                None => continue,
            }
            match node.up {
                Up::Root(cell) => {
                    root.insert(cell);
                }
                Up::Node(parent, cell) => {
                    let level = self.nodes[parent].level;
                    below.entry((std::cmp::Reverse(level), parent)).or_default().insert(cell);
                }
            }
        }
        if root.is_empty() {
            return;
        }
        let n = self.root.n();
        for (k, i, j) in root {
            let value = self.cell_value(&self.root.children[&(k, i, j)]);
            self.root.prices[k][i * n + j] = if self.root.side == 0 { value } else { -value };
        }
        self.root.solve();
    }

    fn support_rows(&self) -> Vec<usize> {
        (0..self.root.m()).filter(|&i| self.root.eq.x[i] > SUPPORT).collect()
    }

    fn support_cols(&self) -> Vec<Vec<usize>> {
        self.root.eq.ys.iter().map(|y| (0..y.len()).filter(|&j| y[j] > SUPPORT).collect()).collect()
    }

    fn outside(&self, role: usize) -> Vec<SideAct> {
        let Some(oracle) = &self.oracle else { return Vec::new() };
        let menu = if role == 0 { &self.root.own } else { &self.root.other };
        let on: HashSet<String> = menu.iter().map(choice).collect();
        oracle.candidates[role]
            .iter()
            .filter(|a| {
                let c = choice(a);
                !on.contains(&c) && !oracle.dropped[role].contains(&c)
            })
            .cloned()
            .collect()
    }

    fn known(&self, a: &SideAct, b: &SideAct) -> bool {
        self.oracle.as_ref().is_some_and(|o| o.known.contains_key(&(choice(a), choice(b))))
    }

    /// Fill `rows` x `cols` in every completion and remember each cell (`_BeliefOracle._ask`).
    fn ask(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, rows: &[SideAct], cols: &[SideAct]) -> Result<(), Value> {
        if rows.is_empty() || cols.is_empty() {
            return Ok(());
        }
        let prices = self.root_fill(reg, encoder, rows, cols)?;
        let k = prices.len();
        let oracle = self.oracle.as_mut().expect("an oracle");
        for (r, a) in rows.iter().enumerate() {
            for (c, b) in cols.iter().enumerate() {
                oracle.known.insert((choice(a), choice(b)), prices.iter().map(|p| p[r * cols.len() + c]).collect());
            }
        }
        let cells = (rows.len() * cols.len() * k) as u64;
        oracle.probed += cells;
        self.spent += cells;
        self.fills += 1;
        Ok(())
    }

    /// `_BeliefOracle.probe`: the outside actions against the other side's support.
    fn probe(&mut self, reg: &Reg, encoder: &crate::encode::Encoder) -> Result<(), Value> {
        let union: BTreeSet<usize> = self.support_cols().into_iter().flatten().collect();
        let support = self.support_rows();
        let (out_rows, out_cols) = (self.outside(0), self.outside(1));
        let rows: Vec<SideAct> = out_rows
            .into_iter()
            .filter(|a| union.iter().any(|&j| !self.known(a, &self.root.other[j])))
            .collect();
        let cols_needed: Vec<SideAct> = union
            .iter()
            .filter(|&&j| rows.iter().any(|a| !self.known(a, &self.root.other[j])))
            .map(|&j| self.root.other[j].clone())
            .collect();
        let outside_cols: Vec<SideAct> = out_cols
            .into_iter()
            .filter(|b| support.iter().any(|&i| !self.known(&self.root.own[i], b)))
            .collect();
        let rows_needed: Vec<SideAct> = support
            .iter()
            .filter(|&&i| outside_cols.iter().any(|b| !self.known(&self.root.own[i], b)))
            .map(|&i| self.root.own[i].clone())
            .collect();
        if (rows.is_empty() || cols_needed.is_empty()) && (outside_cols.is_empty() || rows_needed.is_empty()) {
            return Ok(());
        }
        self.ask(reg, encoder, &rows, &cols_needed)?;
        self.ask(reg, encoder, &rows_needed, &outside_cols)?;
        self.oracle.as_mut().expect("an oracle").probes += 1;
        Ok(())
    }

    /// `_BeliefOracle.widen`: the outside action that gains most joins, if one gains.
    fn widen(&mut self, reg: &Reg, encoder: &crate::encode::Encoder) -> Result<bool, Value> {
        if self.oracle.as_ref().is_none_or(|o| o.stalled) {
            return Ok(false);
        }
        let root = &self.root;
        let (m, n) = (root.m(), root.n());
        let value = root.eq.value;
        let support = self.support_rows();
        let cols = self.support_cols();
        let earned: Vec<f64> = (0..root.prices.len())
            .map(|k| {
                let p = &root.prices[k];
                (0..m).map(|i| root.eq.x[i] * (0..n).map(|j| p[i * n + j] * root.eq.ys[k][j]).sum::<f64>()).sum()
            })
            .collect();
        let oracle = self.oracle.as_ref().expect("an oracle");
        let mut best: Option<(f64, usize, SideAct)> = None;
        for role in 0..2 {
            for action in self.outside(role) {
                let key = choice(&action);
                let gain = if role == 0 {
                    let mut got = 0.0;
                    for k in 0..root.prices.len() {
                        for &j in &cols[k] {
                            got += root.w[k] * root.eq.ys[k][j] * oracle.known[&(key.clone(), choice(&root.other[j]))][k];
                        }
                    }
                    got - value
                } else {
                    let mut gain = 0.0;
                    for k in 0..root.prices.len() {
                        let cost: f64 =
                            support.iter().map(|&i| root.eq.x[i] * oracle.known[&(choice(&root.own[i]), key.clone())][k]).sum();
                        gain += root.w[k] * (earned[k] - cost).max(0.0);
                    }
                    gain
                };
                if gain > ORACLE_TOLERANCE && best.as_ref().is_none_or(|(b, _, _)| gain > *b) {
                    best = Some((gain, role, action));
                }
            }
        }
        let Some((_, role, action)) = best else { return Ok(false) };
        let key = choice(&action);
        let others: Vec<SideAct> = if role == 0 { self.root.other.clone() } else { self.root.own.clone() };
        let pair = |o: &SideAct| if role == 0 { (key.clone(), choice(o)) } else { (choice(o), key.clone()) };
        let missing: Vec<SideAct> = others.iter().filter(|o| !self.known_pair(&pair(o))).cloned().collect();
        if role == 0 {
            self.ask(reg, encoder, std::slice::from_ref(&action), &missing)?;
        } else {
            self.ask(reg, encoder, &missing, std::slice::from_ref(&action))?;
        }
        let oracle = self.oracle.as_ref().expect("an oracle");
        let lines: Vec<&Vec<f64>> = others.iter().map(|o| &oracle.known[&pair(o)]).collect();
        let before = (self.root.prices.clone(), self.root.eq.clone());
        for (k, p) in self.root.prices.iter_mut().enumerate() {
            if role == 0 {
                p.extend(lines.iter().map(|l| l[k]));
            } else {
                let mut grown = Vec::with_capacity(m * (n + 1));
                for i in 0..m {
                    grown.extend_from_slice(&p[i * n..(i + 1) * n]);
                    grown.push(lines[i][k]);
                }
                *p = grown;
            }
        }
        if role == 0 {
            self.root.own.push(action);
        } else {
            self.root.other.push(action);
        }
        if !self.root.solve() {
            (self.root.prices, self.root.eq) = before;
            if role == 0 {
                self.root.own.pop();
            } else {
                self.root.other.pop();
            }
            self.oracle.as_mut().expect("an oracle").dropped[role].insert(key);
            return Ok(false);
        }
        self.oracle.as_mut().expect("an oracle").widened += 1;
        self.swap_out(role, &key);
        let oracle = self.oracle.as_mut().expect("an oracle");
        if oracle.widened as usize >= oracle.cap {
            oracle.stalled = true;
        }
        Ok(true)
    }

    /// Widen the root mid-read (`deepen._grow_belief`, IKA-354): `add` is side 0's and side 1's
    /// actions; those not on the root's menus yet are appended (this side's as rows, the other
    /// side's as columns) and filled at depth 1 in every completion, and the root is solved
    /// again. Every refined cell keeps its index and its tree. A root the LP cannot solve is put
    /// back whole. Returns the actions added.
    fn grow(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, add: [Vec<SideAct>; 2]) -> Result<usize, Value> {
        if self.root.avail.is_some() {
            return Err(json!({ "fault": "a CTS root (theirsByWorld) does not grow its menus" }));
        }
        let [a0, a1] = add;
        let (mine, theirs) = if self.root.side == 0 { (a0, a1) } else { (a1, a0) };
        let fresh = |list: Vec<SideAct>, menu: &[SideAct]| -> Vec<SideAct> {
            let mut seen: HashSet<String> = menu.iter().map(choice).collect();
            list.into_iter().filter(|a| seen.insert(choice(a))).collect()
        };
        let rows = fresh(mine, &self.root.own);
        let cols = fresh(theirs, &self.root.other);
        if rows.is_empty() && cols.is_empty() {
            return Ok(0);
        }
        let before = (self.root.prices.clone(), self.root.eq.clone(), self.root.own.clone(), self.root.other.clone());
        let spent = self.spent;
        // Both lines are filled before the root is touched: a fill that fails leaves the read
        // as it was.
        let other = self.root.other.clone();
        let mut own = self.root.own.clone();
        own.extend(rows.iter().cloned());
        let row_lines = if rows.is_empty() { None } else { Some(self.root_fill(reg, encoder, &rows, &other)?) };
        let col_lines = if cols.is_empty() { None } else { Some(self.root_fill(reg, encoder, &own, &cols)?) };
        if let Some(lines) = row_lines {
            for (p, line) in self.root.prices.iter_mut().zip(lines) {
                p.extend(line);
            }
            self.root.own.extend(rows.iter().cloned());
            self.spent += (rows.len() * other.len() * self.root.comps.len()) as u64;
            self.fills += 1;
        }
        if let Some(lines) = col_lines {
            let (m, n, c) = (own.len(), self.root.other.len(), cols.len());
            for (p, line) in self.root.prices.iter_mut().zip(lines) {
                let mut grown = Vec::with_capacity(m * (n + c));
                for i in 0..m {
                    grown.extend_from_slice(&p[i * n..(i + 1) * n]);
                    grown.extend_from_slice(&line[i * c..(i + 1) * c]);
                }
                *p = grown;
            }
            self.root.other.extend(cols.iter().cloned());
            self.spent += (m * c * self.root.comps.len()) as u64;
            self.fills += 1;
        }
        if !self.root.solve() {
            (self.root.prices, self.root.eq, self.root.own, self.root.other) = before;
            self.grown_cells += self.spent - spent;
            return Ok(0);
        }
        if let Some(oracle) = self.oracle.as_mut() {
            for (role, list) in [(0, &rows), (1, &cols)] {
                let known: HashSet<String> = oracle.candidates[role].iter().map(choice).collect();
                oracle.candidates[role].extend(list.iter().filter(|a| !known.contains(&choice(a))).cloned());
            }
        }
        self.grown += (rows.len() + cols.len()) as u64;
        self.grown_cells += self.spent - spent;
        Ok(rows.len() + cols.len())
    }

    fn known_pair(&self, pair: &(String, String)) -> bool {
        self.oracle.as_ref().is_some_and(|o| o.known.contains_key(pair))
    }

    /// `_BeliefOracle._swap_out`: a weightless action of the role, with no refined or refused
    /// cell, leaves -- the one that loses most.
    fn swap_out(&mut self, role: usize, added: &str) {
        let root = &self.root;
        let (m, n) = (root.m(), root.n());
        let (weightless, loss): (Vec<bool>, Vec<f64>) = if role == 0 {
            (root.eq.x.iter().map(|v| *v <= WEIGHTLESS).collect(), root.eq.row_loss.clone())
        } else {
            (
                (0..n).map(|j| root.eq.ys.iter().all(|y| y[j] <= WEIGHTLESS)).collect(),
                (0..n).map(|j| (0..root.prices.len()).map(|k| root.w[k] * root.eq.col_loss[k][j]).sum()).collect(),
            )
        };
        let busy: HashSet<usize> = root
            .children
            .keys()
            .chain(root.refused.iter())
            .map(|c| if role == 0 { c.1 } else { c.2 })
            .collect();
        let menu = if role == 0 { &root.own } else { &root.other };
        let left = &self.oracle.as_ref().expect("an oracle").left;
        let free: Vec<usize> = (0..menu.len())
            .filter(|&i| weightless[i] && !busy.contains(&i) && choice(&menu[i]) != added && !left.contains(&choice(&menu[i])))
            .collect();
        let Some(&out) = free.iter().max_by(|a, b| loss[**a].total_cmp(&loss[**b]).then(a.cmp(b))) else {
            return;
        };
        let before = (self.root.prices.clone(), self.root.eq.clone(), self.root.own.clone(), self.root.other.clone());
        for p in self.root.prices.iter_mut() {
            *p = if role == 0 {
                (0..m).filter(|&i| i != out).flat_map(|i| p[i * n..(i + 1) * n].to_vec()).collect()
            } else {
                (0..m).flat_map(|i| (0..n).filter(|&j| j != out).map(move |j| (i, j))).map(|(i, j)| p[i * n + j]).collect()
            };
        }
        let gone = if role == 0 { self.root.own.remove(out) } else { self.root.other.remove(out) };
        if !self.root.solve() {
            (self.root.prices, self.root.eq, self.root.own, self.root.other) = before;
            return;
        }
        let moved = |c: (usize, usize, usize)| -> (usize, usize, usize) {
            match role {
                0 if c.1 > out => (c.0, c.1 - 1, c.2),
                1 if c.2 > out => (c.0, c.1, c.2 - 1),
                _ => c,
            }
        };
        let children = std::mem::take(&mut self.root.children);
        self.root.children = children.into_iter().map(|(c, kids)| (moved(c), kids)).collect();
        self.root.refused = std::mem::take(&mut self.root.refused).into_iter().map(moved).collect();
        for (cell, kids) in &self.root.children {
            for (_, kid) in kids {
                if let Kid::Node(at) = kid {
                    self.nodes[*at].up = Up::Root(*cell);
                }
            }
        }
        let oracle = self.oracle.as_mut().expect("an oracle");
        oracle.left.insert(choice(&gone));
        oracle.swapped += 1;
    }

    /// Why each deepened line stopped: (finished game, nothing worth a step, at the guard,
    /// the budget stopped first) -- `deepen._Watch`.
    fn lines(&self) -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut stack: Vec<&Branches> = self.root.children.values().collect();
        while let Some(kids) = stack.pop() {
            for (_, kid) in kids {
                match kid {
                    Kid::Done(_) => out[0] += 1,
                    Kid::Node(at) => {
                        let node = &self.nodes[*at];
                        if !node.children.is_empty() {
                            stack.extend(node.children.values());
                            continue;
                        }
                        let n = node.n();
                        let worth = node
                            .signal()
                            .iter()
                            .enumerate()
                            .any(|(c, s)| *s > 0.0 && !node.refused.contains(&(c / n, c % n)));
                        out[if !worth {
                            1
                        } else if node.level >= self.levels {
                            2
                        } else {
                            3
                        }] += 1;
                    }
                }
            }
        }
        out
    }

    /// The read as it stands. ``walk`` false answers the lines of the last walk
    /// (`lines_seen`, ``linesFresh`` false) instead of walking the tree again: a walk costs
    /// the tree's size, and a long read is asked for a snapshot several times a second.
    fn snapshot(&mut self, walk: bool) -> Value {
        if walk {
            self.lines_seen = self.lines();
        }
        let root = &self.root;
        let flat: Vec<f64> = root.prices.iter().flatten().copied().collect();
        let oracle = self.oracle.as_ref();
        let mut out = json!({
            "own": codes(&root.own),
            "other": codes(&root.other),
            "x": root.eq.x,
            "ys": root.eq.ys,
            "value": root.eq.value,
            "prices": f64s_text(&flat),
            "cells": self.spent,
            "refines": self.refines,
            "fills": self.fills,
            "expanded": self.expanded,
            "depth": 1 + self.deepest,
            "refused": self.refused_count,
            "oracle": oracle.is_some(),
            "probed": oracle.map_or(0, |o| o.probed),
            "probes": oracle.map_or(0, |o| o.probes),
            "widened": oracle.map_or(0, |o| o.widened),
            "swapped": oracle.map_or(0, |o| o.swapped),
            "classes": root.prices.len(),
            "steps": self.steps,
            "exhausted": self.exhausted,
            "levels": self.levels,
            "lines": self.lines_seen,
            "linesFresh": walk,
            "guarded": self.guarded,
            "nodes": self.nodes.len(),
            "childPasses": self.child_passes,
            "childRanked": self.child_ranked,
            "waitUs": self.wait_us,
            "grown": self.grown,
            "grownCells": self.grown_cells,
            "levelSum": self.level_sum,
            "rootSum": self.root_sum,
            "batch": self.batch,
            "rootSolves": root.solves,
            "parallelFills": self.parallel_fills,
            "cutSteps": self.cut,
            "phaseUs": PHASES.iter().zip(self.phase_us).map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "elapsedMs": self.elapsed.as_secs_f64() * 1e3,
            "unmodelled": self.notes.iter().collect::<Vec<_>>(),
            // The root's cells read deeper than the leaf, and the ones refused: (k, i, j),
            // what a page marks as a pair's reading (`progress.Reader`).
            "deep": root.children.keys().map(|&(k, i, j)| [k, i, j]).collect::<Vec<_>>(),
            "refusedCells": root.refused.iter().map(|&(k, i, j)| [k, i, j]).collect::<Vec<_>>(),
        });
        if let (Some(avail), Some(world_cols)) = (&root.avail, &root.world_cols) {
            // Phase C-1: each world's reply on its own menu (its order), and the replies' mixture
            // over the union's columns (`other`) at the worlds' weights.
            let by_world: Vec<Vec<f64>> = world_cols
                .iter()
                .enumerate()
                .map(|(k, c)| c.iter().map(|&j| root.eq.ys.get(k).and_then(|y| y.get(j)).copied().unwrap_or(0.0)).collect())
                .collect();
            let n = root.n();
            let mut marginal = vec![0.0; n];
            for (k, y) in root.eq.ys.iter().enumerate() {
                for (m, q) in marginal.iter_mut().zip(y) {
                    *m += root.w[k] * q;
                }
            }
            out["avail"] = json!(avail);
            out["worldCols"] = json!(world_cols);
            out["ysByWorld"] = json!(by_world);
            out["otherMarginal"] = json!(marginal);
        }
        out["liveBranches"] = json!(self.live_branches);
        out["owedBranches"] = json!(self.owed_branches);
        out["replaced"] = json!(self.replaced_count);
        out["resumed"] = json!(self.resumed_count);
        out["iterLevels"] = json!(self.iterative.map(|_| self.iter_levels));
        out["decided"] = json!(self.decided);
        out["leafRequests"] = json!(self.leaf_requests);
        out["qRequests"] = json!(self.q_requests);
        out["foldedCells"] = json!(self.folded_cells);
        if let Some(cache) = &self.child_cache {
            out["childCache"] = json!({
                "hits": cache.hits, "misses": cache.misses, "savedCells": cache.saved_cells,
                "positions": cache.fills.len(),
            });
        }
        if let Some(oracle) = &self.child_oracle {
            let c = &self.child_oracle_count;
            out["childOracle"] = json!({
                "base": oracle.base, "pool": oracle.pool, "rounds": oracle.rounds, "tol": oracle.tol,
                "nodes": c.nodes, "probeCells": c.probe_cells, "added": c.added, "refused": c.refused,
                "still": c.still, "rects": c.rects,
            });
        }
        out
    }

    /// Steps until the budget, the slice or the tree runs out, or the root is decided: why it
    /// stopped.
    fn run(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        cells: Option<u64>,
        ms: Option<f64>,
        steps: Option<u64>,
        cap: Option<usize>,
    ) -> Result<&'static str, Value> {
        let started = Instant::now();
        let mut taken = 0u64;
        let why = loop {
            if self.exhausted {
                break "exhausted";
            }
            if cells.is_some_and(|c| self.spent >= c) {
                break "budget";
            }
            if ms.is_some_and(|t| started.elapsed().as_secs_f64() * 1e3 >= t) {
                break "slice";
            }
            if steps.is_some_and(|s| taken >= s) {
                break "steps";
            }
            taken += 1;
            self.steps += 1;
            STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.oracle.is_some() {
                let clock = Instant::now();
                self.probe(reg, encoder)?;
                let widened = self.widen(reg, encoder)?;
                self.phase(5, clock);
                if widened {
                    continue;
                }
            }
            // A decided root (after the oracle has had its say): no cell the equilibrium plays
            // can move, so the read ends here, as an exhausted one does. Not a step.
            if self.root_decided() {
                self.steps -= 1;
                STEPS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                self.decided = true;
                self.exhausted = true;
                break "decided";
            }
            let clock = Instant::now();
            let picked = self.best_scored(&Pending::default());
            // IKA-477's iterative reading: the guard starts at the root's cells alone and goes
            // one level deeper once this level has no cell left whose priority is at least
            // `iterative` times the first one it opened with (or none at all under the guard
            // while deeper ones wait), so wherever the read stops its tree is even to a depth.
            if let Some(frac) = self.iterative {
                let spent_level = match picked {
                    None => self.last_blocked > 0.0,
                    Some((s, _)) => self.iter_ref.is_some_and(|r| s < frac * r),
                };
                if spent_level && self.iter_levels < self.levels {
                    // Raising the guard refines nothing: it is not a step of the read.
                    self.iter_levels += 1;
                    self.iter_ref = None;
                    taken -= 1;
                    self.steps -= 1;
                    STEPS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    self.phase(0, clock);
                    continue;
                }
                if self.iter_ref.is_none() {
                    self.iter_ref = picked.map(|(s, _)| s);
                }
            }
            let Some((_, first)) = picked else {
                self.phase(0, clock);
                self.exhausted = true;
                break "exhausted";
            };
            let want = self.step_size(cap);
            let floor = match (self.iterative, self.iter_ref) {
                (Some(frac), Some(r)) if self.iter_levels < self.levels => frac * r,
                _ => 0.0,
            };
            let mut pending = Pending::default();
            pending.add(first);
            let mut targets = vec![first];
            while targets.len() < want {
                let Some((s, next)) = self.best_scored(&pending) else { break };
                if s < floor {
                    break;
                }
                pending.add(next);
                targets.push(next);
            }
            self.phase(0, clock);
            self.step(reg, encoder, targets, cells)?;
        };
        self.elapsed += started.elapsed();
        Ok(why)
    }

    /// Whether the root is decided: every cell its equilibrium plays (a row and, in a
    /// completion of positive weight, a column above `SUPPORT`) has d(1 - d) below
    /// `decided_below`, d being side 0's value of the cell.
    fn root_decided(&self) -> bool {
        let root = &self.root;
        let n = root.n();
        if self.decided_below <= 0.0 || root.eq.x.len() != root.m() || root.eq.ys.len() != root.prices.len() {
            return false;
        }
        let rows: Vec<usize> = (0..root.m()).filter(|&i| root.eq.x[i] > SUPPORT).collect();
        if rows.is_empty() {
            return false;
        }
        for (k, p) in root.prices.iter().enumerate() {
            if root.w[k] <= 0.0 {
                continue;
            }
            for j in (0..n).filter(|&j| root.eq.ys[k][j] > SUPPORT) {
                for &i in &rows {
                    let won = if root.side == 0 { p[i * n + j] } else { -p[i * n + j] };
                    if won * (1.0 - won) >= self.decided_below {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The width of each side's menu the children are ranked to: `childWidth`, or under the
    /// child oracle its `pool` (its children start from the first `base`).
    fn menu_width(&self) -> usize {
        self.child_oracle.map_or(self.child_width, |o| o.pool)
    }

    /// The cells this step picks: `batch`, at most the slice's `cap` (the caller's reading of
    /// a priced budget, which the port does not know). A budget of counted cells is read
    /// between the picked cells as they are adopted (`step`).
    fn step_size(&self, cap: Option<usize>) -> usize {
        self.batch.min(cap.unwrap_or(usize::MAX)).max(1)
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bayesian_game_of_one_completion_is_the_zero_sum_game() {
        let p = vec![0.2, 0.7, 0.6, 0.3];
        let zero = solve_zero(&p, 2, 2).unwrap();
        let bayes = solve_bayes(&[p.clone()], 2, 2, &[1.0]).unwrap();
        assert!((zero.value - bayes.value).abs() < 1e-9);
        assert!((zero.value - 0.45).abs() < 1e-9, "{}", zero.value);
        for (a, b) in zero.x.iter().zip(&bayes.x) {
            assert!((a - b).abs() < 1e-9);
        }
        // Mixed: no action loses at equilibrium.
        assert!(zero.row_loss.iter().all(|l| l.abs() < 1e-9));
    }

    /// A child's machine run to its end, its fills in its rows and columns and what it spent.
    struct OracleOut {
        filled: Filled,
        eq: Option<Eq>,
        rows: Vec<usize>,
        cols: Vec<usize>,
        cells: u64,
        requests: u64,
        count: ChildOracleCount,
    }

    /// A game of `m` x `n` actions in the Q's order whose cells are `cell(i, j)`, read by a
    /// `ChildRun` under `oracle` whose rectangles are answered one at a time, as requests in
    /// order, up to the first refusal; every cell asked is recorded, and asking one twice fails.
    fn read_oracle(
        m: usize,
        n: usize,
        oracle: ChildOracle,
        cell: &dyn Fn(usize, usize) -> f64,
        refuse: &dyn Fn(usize, usize) -> bool,
    ) -> (OracleOut, Vec<(usize, usize)>) {
        let mut asked: Vec<(usize, usize)> = Vec::new();
        let mut run = ChildRun::new([m, n], Some(oracle));
        while run.got.is_none() {
            let mut answers: Vec<RectGot> = Vec::new();
            for rect in &run.asks {
                for &i in &rect.rows {
                    for &j in &rect.cols {
                        assert!(!asked.contains(&(i, j)), "({i}, {j}) asked twice");
                        asked.push((i, j));
                    }
                }
                if rect.rows.iter().any(|&i| rect.cols.iter().any(|&j| refuse(i, j))) {
                    answers.push(Ok(Err("refused".into())));
                    break;
                }
                let flat = rect.rows.iter().flat_map(|&i| rect.cols.iter().map(move |&j| cell(i, j))).collect();
                answers.push(Ok(Ok((flat, Vec::new()))));
            }
            run.take(answers);
        }
        let got = match run.got.take().expect("done") {
            Err(fault) => Err(fault),
            Ok(Err(why)) => Ok(Err(why)),
            Ok(Ok(())) => Ok(Ok(run.payoff.clone())),
        };
        let filled = Filled { notes: run.notes, wait_us: 0.0, served: 0, got };
        let out = OracleOut {
            filled,
            eq: run.eq,
            rows: run.rows,
            cols: run.cols,
            cells: run.cells,
            requests: run.requests,
            count: run.count,
        };
        (out, asked)
    }

    /// A smooth game in (0, 1) with no action far ahead of another.
    fn plain(i: usize, j: usize) -> f64 {
        0.5 + 0.2 * ((i as f64 * 1.7 + j as f64 * 0.9).sin() * (j as f64 * 1.3 - i as f64 * 0.4).cos())
    }

    #[test]
    fn the_child_oracle_finds_a_reply_the_q_ranked_past_its_base() {
        // Row 9 (the Q's tenth) beats every column the first six play; column 7 holds row 9
        // to 0.3. A base of 6 misses both.
        let cell = |i: usize, j: usize| match (i, j) {
            (9, 7) => 0.3,
            (9, _) => 0.95,
            _ => plain(i, j),
        };
        let oracle = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
        let (out, asked) = read_oracle(12, 12, oracle, &cell, &|_, _| false);
        assert!(out.rows.contains(&9), "{:?}", out.rows);
        assert_eq!(&out.rows[..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&out.cols[..6], &[0, 1, 2, 3, 4, 5]);
        assert!(out.count.added >= 2 && out.count.nodes == 1 && out.count.refused == 0);
        // The matrix is the game's own cells, and every cell was counted once.
        let flat = out.filled.got.as_ref().unwrap().as_ref().unwrap();
        let want: Vec<f64> = out.rows.iter().flat_map(|&i| out.cols.iter().map(move |&j| cell(i, j))).collect();
        assert_eq!(flat, &want);
        assert_eq!(out.cells as usize, asked.len());
        // One round's probes: the six candidates of each side against the other side's support.
        let base: Vec<f64> = (0..6).flat_map(|i| (0..6).map(move |j| cell(i, j))).collect();
        let six = solve_zero(&base, 6, 6).unwrap();
        let sx = six.x.iter().filter(|v| **v > SUPPORT).count() as u64;
        let sy = six.ys[0].iter().filter(|v| **v > SUPPORT).count() as u64;
        assert_eq!(out.count.probe_cells, 6 * sy + sx * 6);
        // The 6 x 6 game alone is worth more to the rows than the grown one.
        let grown = out.eq.as_ref().unwrap();
        assert!((grown.value - six.value).abs() > 1e-3, "{} {}", grown.value, six.value);
    }

    #[test]
    fn a_pool_no_wider_than_the_base_is_the_plain_fill() {
        let oracle = ChildOracle { base: 6, pool: 6, rounds: 1, tol: 1e-3 };
        let (out, asked) = read_oracle(12, 12, oracle, &plain, &|_, _| false);
        assert_eq!((out.rows.len(), out.cols.len(), out.cells, out.requests), (6, 6, 36, 1));
        assert_eq!(asked.len(), 36);
        assert_eq!(out.count.nodes, 0);
        // Nor is a child whose two sides both fit in the base.
        let wide = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
        let (small, asked) = read_oracle(4, 6, wide, &plain, &|_, _| false);
        assert_eq!((small.rows.len(), small.cols.len(), small.cells, small.requests, small.count.nodes), (4, 6, 24, 1, 0));
        assert_eq!(asked.len(), 24);
    }

    #[test]
    fn a_side_of_one_action_still_has_the_other_side_probed() {
        // One row against twelve columns: the base is 1 x 6; the six columns ranked past it are
        // probed against the row (six cells, one rectangle), and column 9, which holds the row
        // to 0.1 where the base's best holds it to 0.4 or more, joins the child.
        let cell = |_: usize, j: usize| match j {
            9 => 0.1,
            j => 0.4 + 0.05 * j as f64,
        };
        let oracle = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
        let (out, asked) = read_oracle(1, 12, oracle, &cell, &|_, _| false);
        assert_eq!(out.rows, vec![0]);
        assert_eq!(out.cols, vec![0, 1, 2, 3, 4, 5, 9]);
        assert_eq!((out.count.nodes, out.count.added, out.count.probe_cells), (1, 1, 6));
        // The base's six cells and the six probes, each once; the grown menus ask nothing more.
        assert_eq!((out.cells, asked.len()), (12, 12));
        assert_eq!(out.requests, 2);
        let eq = out.eq.as_ref().unwrap();
        assert!((eq.value - 0.1).abs() < 1e-9, "{}", eq.value);
        assert!(eq.ys[0][6] > 1.0 - 1e-9, "{:?}", eq.ys[0]);
        // And the rows' side the same way: twelve rows against one column.
        let (rows, _) = read_oracle(12, 1, oracle, &|i, _| if i == 8 { 0.9 } else { 0.2 + 0.01 * i as f64 }, &|_, _| false);
        assert_eq!((rows.rows.clone(), rows.cols.clone()), (vec![0, 1, 2, 3, 4, 5, 8], vec![0]));
        assert!((rows.eq.as_ref().unwrap().value - 0.9).abs() < 1e-9);
    }

    #[test]
    fn a_refused_probe_keeps_the_childs_menus() {
        let oracle = ChildOracle { base: 4, pool: 10, rounds: 1, tol: 1e-3 };
        let (out, asked) = read_oracle(10, 10, oracle, &plain, &|i, _| i == 7);
        assert_eq!((out.rows.clone(), out.cols.clone()), ((0..4).collect(), (0..4).collect()));
        assert_eq!(out.count.refused, 1);
        assert!(out.filled.notes.iter().any(|n| n.contains("probe was refused")));
        let flat = out.filled.got.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(flat.len(), 16);
        // The refused request's cells were asked but not counted.
        assert!(out.cells < asked.len() as u64);
        assert!(out.eq.is_some());
    }

    #[test]
    fn rounds_never_ask_a_cell_twice() {
        // `read_oracle` fails on a cell asked twice; three rounds over a game that keeps moving.
        let cell = |i: usize, j: usize| match (i, j) {
            (8, 9) | (10, 11) => 0.1,
            (8, _) | (10, _) => 0.9,
            _ => plain(i, j),
        };
        let oracle = ChildOracle { base: 5, pool: 12, rounds: 3, tol: 1e-3 };
        let (out, asked) = read_oracle(12, 12, oracle, &cell, &|_, _| false);
        assert_eq!(out.cells as usize, asked.len());
        assert!(out.count.added >= 2);
        let flat = out.filled.got.as_ref().unwrap().as_ref().unwrap();
        let want: Vec<f64> = out.rows.iter().flat_map(|&i| out.cols.iter().map(move |&j| cell(i, j))).collect();
        assert_eq!(flat, &want);
    }

    #[test]
    fn a_child_refused_in_a_stage_leaves_the_others_their_values() {
        // Four children's rectangles in one request (each "leaves" its own values): B's second is
        // refused, C's first is a fault. A and D read their own places; B reads its first and
        // stops at the refusal (its third is not served); C stops at once.
        type P = Result<Result<Vec<f64>, String>, Value>;
        let ok = |v: &[f64]| -> P { Ok(Ok(v.to_vec())) };
        let prepped: Vec<Vec<P>> = vec![
            vec![ok(&[0.0, 0.0]), ok(&[0.0, 0.0, 0.0])],
            vec![ok(&[0.0]), Ok(Err("no".into())), ok(&[0.0; 4])],
            vec![Err(json!({ "fault": "c" })), ok(&[0.0])],
            vec![ok(&[0.0, 0.0])],
        ];
        let places = stage_places(&prepped, |l| l.len());
        assert_eq!(places, vec![vec![(0, 2), (2, 3)], vec![(5, 1)], vec![], vec![(6, 2)]]);
        let fold = |_: Vec<f64>, v: &[f64]| -> RectGot { Ok(Ok((v.to_vec(), Vec::new()))) };
        let values: Result<Vec<f64>, Value> = Ok((0..8).map(f64::from).collect());
        let got = stage_answers(prepped.clone(), places.clone(), &values, fold);
        let flat = |a: &RectGot| a.as_ref().ok().and_then(|r| r.as_ref().ok()).map(|(m, _)| m.clone());
        assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 2, 1, 1]);
        assert_eq!((flat(&got[0][0]), flat(&got[0][1])), (Some(vec![0.0, 1.0]), Some(vec![2.0, 3.0, 4.0])));
        assert_eq!(flat(&got[1][0]), Some(vec![5.0]));
        assert!(matches!(&got[1][1], Ok(Err(why)) if why == "no"));
        assert!(matches!(&got[2][0], Err(f) if f["fault"] == "c"));
        assert_eq!(flat(&got[3][0]), Some(vec![6.0, 7.0]));
        // A failed request is a fault of every child that asked in it; C's own fault stands.
        let failed: Result<Vec<f64>, Value> = Err(json!({ "fault": "server" }));
        let got = stage_answers(prepped, places, &failed, fold);
        assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), vec![1, 1, 1, 1]);
        for (k, want) in ["server", "server", "c", "server"].iter().enumerate() {
            assert!(matches!(&got[k][0], Err(f) if f["fault"] == *want), "{k}");
        }
        // The machines read their own answers: a child whose grown menus' fill is refused (row 9
        // against a column past the base) keeps its base, while the one beside it in the same
        // stages grows.
        let cell = |i: usize, j: usize| match (i, j) {
            (9, 7) => 0.3,
            (9, _) => 0.95,
            _ => plain(i, j),
        };
        let oracle = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
        let mut runs = [ChildRun::new([12, 12], Some(oracle)), ChildRun::new([12, 12], Some(oracle))];
        while runs.iter().any(|r| r.got.is_none()) {
            let prepped: Vec<Vec<P>> = runs
                .iter()
                .enumerate()
                .map(|(k, run)| {
                    run.asks
                        .iter()
                        .map(|rect| {
                            if k == 0 && rect.rows.contains(&9) && !rect.cols.iter().all(|&j| j < 6) {
                                return Ok(Err("refused".into()));
                            }
                            Ok(Ok(rect.rows.iter().flat_map(|&i| rect.cols.iter().map(move |&j| cell(i, j))).collect()))
                        })
                        .collect()
                })
                .collect();
            let places = stage_places(&prepped, |l| l.len());
            let values: Vec<f64> = prepped.iter().zip(&places).flat_map(|(p, m)| {
                p.iter().take(m.len()).flat_map(|x| x.as_ref().unwrap().as_ref().unwrap().clone())
            }).collect();
            let answers = stage_answers(prepped, places, &Ok(values), fold);
            for (run, answers) in runs.iter_mut().zip(answers) {
                if run.got.is_none() {
                    run.take(answers);
                }
            }
        }
        let (refused, grown) = (&runs[0], &runs[1]);
        assert!(matches!(refused.got, Some(Ok(Ok(())))));
        assert_eq!(refused.count.refused, 1);
        assert_eq!(refused.rows, (0..6).collect::<Vec<_>>());
        assert_eq!(grown.count.refused, 0);
        assert!(grown.rows.contains(&9) && grown.count.added >= 2);
    }

    #[test]
    fn a_cached_child_is_charged_once_and_a_fault_is_not_kept() {
        let fill = |cells: u64, got: Result<Result<Vec<f64>, String>, Value>| ChildFill {
            filled: Filled { notes: vec!["n".into()], wait_us: 0.0, served: 0, got },
            eq: solve_zero(&[0.5], 1, 1),
            menus: None,
            cells,
            requests: 2,
            folded: 1,
            oracle: ChildOracleCount { nodes: 1, probe_cells: 3, added: 1, refused: 0, still: 0, rects: 2 },
        };
        let mut cache = ChildCache::default();
        // The first adopted pays; a copy pays nothing and is the first one's matrix and LP.
        let first = cache.adopt("a".into(), Some(fill(9, Ok(Ok(vec![0.5])))));
        assert_eq!((first.cells, first.requests, first.oracle.added), (9, 2, 1));
        let copy = cache.adopt("a".into(), Some(fill(7, Ok(Ok(vec![0.25])))));
        assert_eq!((copy.cells, copy.requests, copy.folded, copy.oracle.nodes, copy.oracle.probe_cells), (0, 0, 0, 0, 0));
        assert_eq!(copy.oracle.rects, 0);
        assert_eq!(copy.filled.got.as_ref().unwrap().as_ref().unwrap(), &vec![0.5]);
        assert_eq!(copy.eq.as_ref().map(|e| e.value), first.eq.as_ref().map(|e| e.value));
        let again = cache.adopt("a".into(), None);
        assert_eq!(again.cells, 0);
        assert_eq!(cache.saved_cells, 9 + 9);
        // A refusal is kept (the copy is refused too) and saves nothing: the read never charges
        // a refused child's cells. A fault is not kept.
        cache.adopt("r".into(), Some(fill(4, Ok(Err("no".into())))));
        assert!(matches!(cache.adopt("r".into(), None).filled.got, Ok(Err(_))));
        cache.adopt("f".into(), Some(fill(4, Err(json!({ "fault": "x" })))));
        assert!(!cache.fills.contains_key("f"));
        assert_eq!((cache.hits, cache.misses, cache.saved_cells), (3, 3, 9 + 9));
    }

    #[test]
    fn the_child_oracle_reads_its_settings() {
        assert_eq!(ChildOracle::from_json(None).unwrap(), None);
        assert_eq!(ChildOracle::from_json(Some(&Value::Null)).unwrap(), None);
        let got = ChildOracle::from_json(Some(&json!({ "base": 6, "pool": 12, "rounds": 1 }))).unwrap().unwrap();
        assert_eq!(got, ChildOracle { base: 6, pool: 12, rounds: 1, tol: CHILD_ORACLE_TOL });
        for bad in [
            json!({ "base": 0, "pool": 12, "rounds": 1 }),
            json!({ "base": 6, "pool": 5, "rounds": 1 }),
            json!({ "base": 6, "pool": 12, "rounds": 0 }),
            json!({ "base": 6, "pool": 12, "rounds": 1, "tol": -1.0 }),
            json!({ "base": 6, "pool": 12 }),
        ] {
            assert!(ChildOracle::from_json(Some(&bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_heap_opens_the_largest_bound_first_and_the_first_met_on_a_tie() {
        let mut heap = BinaryHeap::new();
        heap.push(Open { bound: 0.5, order: 2, at: Some(2), inherited: None });
        heap.push(Open { bound: 0.9, order: 3, at: Some(3), inherited: None });
        heap.push(Open { bound: 0.5, order: 1, at: Some(1), inherited: None });
        let order: Vec<usize> = std::iter::from_fn(|| heap.pop()).map(|o| o.at.unwrap()).collect();
        assert_eq!(order, vec![3, 1, 2]);
    }

    #[test]
    fn root_pair_for_uses_each_worlds_own_action_slots() {
        use crate::id::Id;
        let mv = |id: &str, idx: usize| -> SideAct {
            vec![
                Act::Move { slot: 0, index: idx, move_id: Id::new(id), target: Some(1), mega: false },
                Act::Pass { slot: 1 },
            ]
        };
        let sw = |party_slot: usize| -> SideAct {
            vec![
                Act::Switch { slot: 0, party: party_slot, species: Id::new("incineroar") },
                Act::Pass { slot: 1 },
            ]
        };
        let w0 = vec![mv("earthpower", 1), mv("protect", 2), sw(2)];
        let w1 = vec![mv("magmastorm", 1), mv("protect", 4), sw(3)];
        let (union, avail, world_cols) = union_menus(&[w0.clone(), w1.clone()]);
        assert_eq!(union.len(), 4); // earthpower, protect, switch(incineroar), magmastorm
        let root = Root {
            side: 0,
            own: vec![mv("closecombat", 1)],
            other: union,
            comps: Vec::new(),
            w: vec![0.5, 0.5],
            prices: Vec::new(),
            eq: Eq { value: 0.5, row_loss: vec![0.0], col_loss: vec![], x: vec![1.0], ys: vec![] },
            children: BTreeMap::new(),
            refused: BTreeSet::new(),
            solves: 0,
            avail: Some(avail),
            world_cols: Some(world_cols),
            world_menus: Some(vec![w0, w1]),
        };
        // Union col 1 is `protect`: world 0 uses index 2, world 1 uses index 4.
        let p0 = root.pair_for(0, 0, 1);
        let p1 = root.pair_for(1, 0, 1);
        assert!(matches!(&p0[1][0], Act::Move { index: 2, .. }));
        assert!(matches!(&p1[1][0], Act::Move { index: 4, .. }));
        // Union col 2 is switch to incineroar: world 0 uses party slot 2, world 1 uses party slot 3.
        let s0 = root.pair_for(0, 0, 2);
        let s1 = root.pair_for(1, 0, 2);
        assert!(matches!(&s0[1][0], Act::Switch { party: 2, .. }));
        assert!(matches!(&s1[1][0], Act::Switch { party: 3, .. }));
    }
}
