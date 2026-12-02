//! M-SM below the deepening's root (Milestone 1A): `smStart`, `smRun`, `smEnd`.
//!
//! The root is `deepen.rs`' own: the Bayesian game over the other side's completions, filled at
//! depth 1 by the root's `beliefNode` fill, the swap oracle (`outside`, `sall`), and the HiGHS
//! LP on the root's matrix that answers the move. Below it the tree is M-SM (`smnode.rs`)
//! instead of the best-first refinement: the root is an M-SM node of K types (its first-play
//! values the depth-1 prices, its rows the reading side's), each child a node of one
//! position. A cell's turn is `Read::turn_prep`'s (the `branches` likeliest kept with their
//! ties and every finished game, the mid-turn and post-faint replacements read on), a leaf is
//! the value server's, an expansion is the Q's ranking of both legal pools (`qmenus::ranked_of`:
//! the priors a softmax of the Q's scores, the first-play values the Q's matrix).
//!
//! ```text
//! { "kind": "smStart", ...deepenStart's keys...,
//!   "sm": { "batch": B, "k0": 6, "widenC": 1, "widenAlpha": 0.5, "rmIters": 2, "gammaC": 1,
//!           "gammaMax": 0.4, "gammaFloor": 0.02, "nMin": 2, "seed": s, "tau": 0.05,
//!           "attempts": 4, "avgPower": 2,
//!           "qWidth": 48, "qFirst": true, "oracleEvery": 4, "maxDepth": 64,
//!           "maxNodes": 400000, "backup": "nash" | "sample", "decidedNode": 1e-6 } }
//! { "kind": "smRun", "id": n, "ms": t?, "cells": c?, "sims": s?, "steps": k?, "grow": [A0, A1]?,
//!   "walk": bool? }
//! { "kind": "smEnd", "id": n }
//! ```
//!
//! A snapshot is `deepenRun`'s (the root's prices are the resolved root cells' values, the
//! others their depth-1 values, and the LP's answer on them), its counts M-SM's: `cells` the
//! counted cells (leaves evaluated, turns resolved and the replacement nodes' cells), `refines`
//! and `expanded` the cells resolved, `fills` the leaf requests, `steps` the batches, `depth`
//! one more than the deepest descent; and `sm`: the simulations, evaluations, expansions,
//! nodes, the depths reached, and `phaseUs` by M-SM's phases.

use super::*;
use crate::smnode::{self, Branches, Env, Expansion, Next, Params, Tree, Turn};
use std::fmt::Write as _;

/// A node's menus: the root's are the read's own (`Read::root`), a child's its two ranked lists.
pub(super) enum Menu {
    Root,
    Child { rows: Vec<SideAct>, cols: Vec<SideAct> },
}

/// The phases outside the tree's own (`smnode::Clock`), in microseconds.
#[derive(Clone, Copy, Default)]
struct Phases {
    encode: f64,
    leaf_wait: f64,
    /// The post-faint replacement nodes' server wait (`Env::finish`).
    replace_wait: f64,
    q_wait: f64,
    solve: f64,
    oracle: f64,
}

/// M-SM's state in a read.
pub(super) struct Sm {
    tree: Tree<Position, Menu>,
    leaf_server: crate::served::Server,
    q_server: crate::served::Server,
    /// The ranked pool's cap per side.
    q_width: usize,
    tau: f64,
    q_first: bool,
    oracle_every: u64,
    phases: Phases,
    /// Consecutive batches that did nothing.
    idle_run: u64,
    resolved_turns: u64,
}

/// The first-play values `first[k][i][j]` this many actions per side keep at most.
const FIRST_CAP: usize = 48;

/// A hasher written to through `fmt::Write`: a position's `Debug` text hashed without
/// building it.
struct HashWriter(u64);

impl std::fmt::Write for HashWriter {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let mut h = self.0;
        let bytes = s.as_bytes();
        let mut chunks = bytes.chunks_exact(8);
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

fn position_key(pos: &Position) -> u64 {
    let mut w = HashWriter(0xcbf2_9ce4_8422_2325);
    let _ = write!(w, "{pos:?}");
    w.0
}

/// The softmax of `scores / tau`.
fn softmax(scores: &[f64], tau: f64) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let raw: Vec<f64> = scores.iter().map(|s| ((s - top) / tau.max(1e-9)).exp()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|r| r / total).collect()
}

/// A cell whose kept branches owe replacements: finished with the batch's others (`finish`).
pub(super) struct Held {
    prep: Prep,
    branches: Vec<(f64, Position)>,
    depth: usize,
}

fn owes(pos: &Position) -> bool {
    crate::resolve::commands::replacements_needed(pos).iter().flatten().any(|o| *o)
}

/// The tree's environment of real positions, on the read it hangs below.
struct Real<'a, 'r> {
    reg: &'a Reg,
    encoder: &'a crate::encode::Encoder<'r>,
    read: &'a mut Read,
    leaf_server: &'a crate::served::Server,
    q_server: &'a crate::served::Server,
    q_width: usize,
    tau: f64,
    q_first: bool,
    phases: &'a mut Phases,
    resolved: &'a mut u64,
}

impl Real<'_, '_> {
    /// A cell's `Prep` closed: counted in the read, and its branches as the tree reads them.
    fn close(&mut self, prep: Prep, depth: usize) -> Result<Branches<Position>, smnode::Fault> {
        *self.resolved += 1;
        let read = &mut *self.read;
        read.spent += 1 + prep.replace_cells;
        read.live_branches += prep.live;
        read.owed_branches += prep.owed;
        read.replaced_count += prep.replaced;
        read.resumed_count += prep.resumed;
        read.refines += 1;
        read.level_sum += depth as u64;
        read.notes.extend(prep.notes);
        let Some((branches, total)) = prep.branches else {
            read.refused_count += 1;
            return Ok(None);
        };
        read.expanded += 1;
        read.deepest = read.deepest.max(depth + 1);
        let mut out = Vec::with_capacity(branches.len());
        for (p, child) in branches {
            let w = p / total;
            if child.ended {
                let v = crate::objective::decided(&child).ok_or_else(|| json!({ "fault": "a finished branch has no result" }))?;
                out.push((w, Next::Done(v)));
            } else {
                out.push((w, Next::State(child)));
            }
        }
        Ok(Some(out))
    }
}

impl Env for Real<'_, '_> {
    type State = Position;
    type Menu = Menu;
    type Pending = Box<Held>;

    fn key(&mut self, s: &Position) -> u64 {
        position_key(s)
    }

    fn same(&self, a: &Position, b: &Position) -> bool {
        a == b
    }

    fn leaves(&mut self, states: &[&Position]) -> Result<Vec<f64>, smnode::Fault> {
        let clock = Instant::now();
        let encoded = self.encoder.encode_positions_with(states, self.read.child_rules);
        self.phases.encode += clock.elapsed().as_secs_f64() * 1e6;
        let mut stats = crate::served::Stats::default();
        let batch = crate::served::begin(self.leaf_server, &self.encoder.widths, &[&encoded], &[states.len()], &mut stats)
            .map_err(crate::beliefnode::server_failed)?;
        let values = crate::served::finish(self.leaf_server, batch, &mut stats).map_err(crate::beliefnode::server_failed)?;
        let wait = stats.wait_ns as f64 / 1e3;
        self.phases.leaf_wait += wait;
        self.read.wait_us += wait;
        self.read.leaf_requests += stats.requests;
        self.read.fills += 1;
        self.read.spent += states.len() as u64;
        Ok(values)
    }

    fn expand(&mut self, states: &[&Position]) -> Result<Vec<Option<Expansion<Menu>>>, smnode::Fault> {
        let (ranked, stats) = crate::qmenus::ranked_of(
            self.reg,
            self.encoder,
            states,
            self.q_width,
            self.q_server,
            self.read.rules,
            self.read.properties,
            EPS,
            Q_CHUNK,
        )?;
        let wait = stats.wait_ns as f64 / 1e3;
        self.phases.q_wait += wait;
        self.read.wait_us += wait;
        self.read.q_requests += stats.requests;
        self.read.child_passes += 1;
        self.read.child_ranked += states.len() as u64;
        Ok(ranked
            .into_iter()
            .map(|r| {
                let r = r?;
                let [rows, cols] = r.menus;
                let n = [rows.len(), cols.len()];
                let prior = [softmax(&r.scores[0], self.tau), softmax(&r.scores[1], self.tau)];
                let (first_dims, first) = if self.q_first {
                    let dims = [n[0].min(FIRST_CAP), n[1].min(FIRST_CAP)];
                    let first = (0..dims[0]).flat_map(|i| (0..dims[1]).map(move |j| (i, j))).map(|(i, j)| r.q[i * n[1] + j] as f32).collect();
                    (dims, first)
                } else {
                    ([0, 0], Vec::new())
                };
                Some(Expansion { menu: Menu::Child { rows, cols }, n, prior, first_dims, first })
            })
            .collect())
    }

    fn turn(
        &mut self,
        s: &Position,
        menu: &Menu,
        depth: usize,
        k: usize,
        a: usize,
        b: usize,
    ) -> Result<Turn<Position, Box<Held>>, smnode::Fault> {
        let (pos, pair, target) = match menu {
            Menu::Root => (self.read.root.comps[k].clone(), self.read.root.pair(a, b), Target::Root((k, a, b))),
            Menu::Child { rows, cols } => (s.clone(), [rows[a].clone(), cols[b].clone()], Target::Node(0, (a, b))),
        };
        let prep = Prep {
            target,
            level: depth,
            branches: None,
            notes: Vec::new(),
            replace_cells: 0,
            live: 0,
            owed: 0,
            replaced: 0,
            resumed: 0,
            fault: None,
        };
        let (prep, cut) = self.read.turn_cut(self.reg, self.encoder, &pos, &pair, prep);
        if let Some(fault) = prep.fault {
            return Err(fault);
        }
        let Some(mut branches) = cut else {
            return Ok(Turn::Ready(self.close(prep, depth)?));
        };
        if !self.read.replace {
            return Ok(Turn::Ready(self.close(Read::turn_close(prep, branches), depth)?));
        }
        if branches.iter().any(|(_, b)| !b.ended && owes(b)) {
            return Ok(Turn::Pending(Box::new(Held { prep, branches, depth })));
        }
        // `turn_replace`'s order with nothing to replace: its stack's, sorted (ties reversed).
        branches.reverse();
        branches.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(Turn::Ready(self.close(Read::turn_close(prep, branches), depth)?))
    }

    /// The batch's cells whose branches owe replacements (`turn_replace`'s loop, batched): each
    /// round every owing branch's replacement node is encoded, all of them scored in one
    /// request (`replacenode::score_jobs`), solved and read to the positions their phases end
    /// in; a newcomer that faints on entering is replaced again in the next round (three times
    /// at most). A refused replacement refuses its cell; a fault stops the read.
    fn finish(&mut self, pending: Vec<Box<Held>>) -> Result<Vec<Branches<Position>>, smnode::Fault> {
        let n = pending.len();
        let mut preps: Vec<Prep> = Vec::with_capacity(n);
        let mut depths: Vec<usize> = Vec::with_capacity(n);
        let mut work: Vec<(usize, f64, Position, usize)> = Vec::new();
        for (c, held) in pending.into_iter().enumerate() {
            let Held { prep, branches, depth } = *held;
            // `turn_replace`'s stack pops the kept branches last first.
            work.extend(branches.into_iter().rev().map(|(p, b)| (c, p, b, 0)));
            preps.push(prep);
            depths.push(depth);
        }
        let mut outs: Vec<Vec<(f64, Position)>> = (0..n).map(|_| Vec::new()).collect();
        let mut failed: Vec<Option<String>> = vec![None; n];
        while !work.is_empty() {
            let mut jobs: Vec<(usize, f64, Position, usize, ReplaceJob)> = Vec::new();
            for (c, p, b, d) in std::mem::take(&mut work) {
                if failed[c].is_some() {
                    continue;
                }
                if b.ended || d >= 3 || !owes(&b) {
                    outs[c].push((p, b));
                    continue;
                }
                match self.read.replace_job(self.reg, self.encoder, &b) {
                    Ok(job) => jobs.push((c, p, b, d, job)),
                    Err(Replacing::Refused(why)) => failed[c] = Some(why),
                    Err(Replacing::Fault(fault)) => return Err(fault),
                }
            }
            jobs.retain(|j| failed[j.0].is_none());
            if jobs.is_empty() {
                break;
            }
            let mut stats = crate::served::Stats::default();
            let refs: Vec<&crate::replacenode::EncodedJob> = jobs.iter().map(|j| &j.4.job).collect();
            let values = crate::replacenode::score_jobs(self.leaf_server, &self.encoder.widths, &refs, &mut stats)?;
            drop(refs);
            let wait = stats.wait_ns as f64 / 1e3;
            self.phases.replace_wait += wait;
            self.read.wait_us += wait;
            self.read.leaf_requests += stats.requests;
            for ((c, p, b, d, job), values) in jobs.into_iter().zip(values) {
                if failed[c].is_some() {
                    continue;
                }
                let got = self.read.replace_finish(self.reg, &b, &job, values);
                preps[c].notes.append(&mut self.read.side_notes);
                match got {
                    Ok((list, cells)) => {
                        preps[c].replaced += 1;
                        preps[c].replace_cells += cells;
                        work.extend(list.into_iter().map(|(w, after)| (c, p * w, after, d + 1)));
                    }
                    Err(Replacing::Refused(why)) => failed[c] = Some(why),
                    Err(Replacing::Fault(fault)) => return Err(fault),
                }
            }
        }
        let mut answers = Vec::with_capacity(n);
        for (c, mut prep) in preps.into_iter().enumerate() {
            let prep = match failed[c].take() {
                Some(why) => {
                    prep.notes.push(format!("a deepened cell's replacement was refused: {why}"));
                    prep
                }
                None => {
                    let mut out = std::mem::take(&mut outs[c]);
                    out.sort_by(|a, b| b.0.total_cmp(&a.0));
                    Read::turn_close(prep, out)
                }
            };
            answers.push(self.close(prep, depths[c])?);
        }
        Ok(answers)
    }
}

/// The `sm` settings of `smStart`.
fn params_of(value: &Value) -> Result<(Params, usize, f64, bool, u64), String> {
    let d = Params::default();
    let count = |key: &str, default: usize| -> Result<usize, String> {
        match value.get(key).filter(|v| !v.is_null()) {
            None => Ok(default),
            Some(v) => v.as_u64().map(|n| n as usize).ok_or_else(|| format!("sm's {key} is not a count")),
        }
    };
    let number = |key: &str, default: f64| -> Result<f64, String> {
        match value.get(key).filter(|v| !v.is_null()) {
            None => Ok(default),
            Some(v) => v.as_f64().filter(|f| f.is_finite()).ok_or_else(|| format!("sm's {key} is not a number")),
        }
    };
    let backup = match value.get("backup").and_then(Value::as_str) {
        None | Some("nash") => smnode::Backup::Nash,
        Some("sample") => smnode::Backup::Sample,
        Some(other) => return Err(format!("sm's backup is nash or sample, not {other}")),
    };
    let params = Params {
        k0: count("k0", d.k0)?.max(1),
        widen_c: number("widenC", d.widen_c)?,
        widen_alpha: number("widenAlpha", d.widen_alpha)?,
        rm_iters: count("rmIters", d.rm_iters)?.max(1),
        avg_power: number("avgPower", d.avg_power)?,
        gamma_c: number("gammaC", d.gamma_c)?,
        gamma_max: number("gammaMax", d.gamma_max)?,
        gamma_floor: number("gammaFloor", d.gamma_floor)?,
        n_min: count("nMin", d.n_min as usize)? as u64,
        batch: count("batch", d.batch)?.max(1),
        attempts: count("attempts", d.attempts)?.max(1),
        seed: value.get("seed").and_then(Value::as_u64).unwrap_or(d.seed),
        backup,
        decided: number("decidedNode", d.decided)?,
        max_depth: count("maxDepth", d.max_depth)?,
        max_nodes: count("maxNodes", d.max_nodes)?.max(2),
    };
    if !(0.0..=1.0).contains(&params.gamma_max) || params.gamma_floor < 0.0 || params.gamma_floor > params.gamma_max {
        return Err("sm wants 0 <= gammaFloor <= gammaMax <= 1".into());
    }
    let q_width = count("qWidth", 48)?.max(1);
    let tau = number("tau", 0.05)?;
    if tau <= 0.0 {
        return Err("sm's tau is positive".into());
    }
    let q_first = value.get("qFirst").and_then(Value::as_bool).unwrap_or(true);
    let oracle_every = count("oracleEvery", 4)?.max(1) as u64;
    Ok((params, q_width, tau, q_first, oracle_every))
}

impl Read {
    /// The root's own-orientation values (`K x m x n`) of its prices (side 1's prices are side
    /// 0's values negated: its own value is 1 plus the price).
    fn root_own(&self) -> Vec<f32> {
        let side = self.root.side;
        self.root.prices.iter().flatten().map(|p| if side == 0 { *p as f32 } else { (1.0 + p) as f32 }).collect()
    }

    /// The root's prices of the cells M-SM resolved, its `deep` and refused cells as M-SM holds
    /// them, and the root's LP on them.
    fn sm_sync(&mut self, sm: &mut Sm) {
        let clock = Instant::now();
        let (read, refused) = sm.tree.root_cells();
        let n = self.root.n();
        let side = self.root.side;
        self.root.children.clear();
        self.root.refused.clear();
        for ((k, i, j), v) in read {
            self.root.prices[k][i * n + j] = if side == 0 { v } else { v - 1.0 };
            self.root.children.insert((k, i, j), Vec::new());
        }
        self.root.refused.extend(refused);
        self.root.solve();
        sm.phases.solve += clock.elapsed().as_secs_f64() * 1e6;
    }

    /// The root's menus changed (from `own`/`other` as they were): M-SM's root follows, each
    /// kept action's cells kept.
    fn sm_remap(&mut self, sm: &mut Sm, own: &[SideAct], other: &[SideAct]) {
        let index = |list: &[SideAct]| -> HashMap<String, usize> { list.iter().enumerate().map(|(i, a)| (choice(a), i)).collect() };
        let (was_own, was_other) = (index(own), index(other));
        let rows: Vec<Option<usize>> = self.root.own.iter().map(|a| was_own.get(&choice(a)).copied()).collect();
        let cols: Vec<Option<usize>> = self.root.other.iter().map(|a| was_other.get(&choice(a)).copied()).collect();
        if rows.iter().enumerate().all(|(i, r)| *r == Some(i)) && cols.iter().enumerate().all(|(j, c)| *c == Some(j)) && rows.len() == own.len() && cols.len() == other.len() {
            return;
        }
        let first = self.root_own();
        sm.tree.remap_root(&rows, &cols, first);
    }

    /// `smRun`'s batches until the budget, the slice or the tree runs out, or the root is
    /// decided: why it stopped.
    fn sm_run(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        sm: &mut Sm,
        limits: (Option<u64>, Option<u64>, Option<f64>, Option<u64>),
    ) -> Result<&'static str, Value> {
        let (cells, sims, ms, steps) = limits;
        let started = Instant::now();
        let mut taken = 0u64;
        let why = loop {
            if self.exhausted {
                break "exhausted";
            }
            if cells.is_some_and(|c| self.spent >= c) || sims.is_some_and(|s| sm.tree.counts.sims >= s) {
                break "budget";
            }
            if ms.is_some_and(|t| started.elapsed().as_secs_f64() * 1e3 >= t) {
                break "slice";
            }
            if steps.is_some_and(|s| taken >= s) {
                break "steps";
            }
            if self.root_decided() {
                self.decided = true;
                self.exhausted = true;
                break "decided";
            }
            if self.oracle.is_some() && sm.tree.counts.batches % sm.oracle_every == 0 {
                let clock = Instant::now();
                self.sm_sync(sm);
                let (own, other) = (self.root.own.clone(), self.root.other.clone());
                self.probe(reg, encoder)?;
                let widened = self.widen(reg, encoder)?;
                if widened {
                    self.sm_remap(sm, &own, &other);
                }
                sm.phases.oracle += clock.elapsed().as_secs_f64() * 1e6;
            }
            taken += 1;
            self.steps += 1;
            let busy = {
                let mut env = Real {
                    reg,
                    encoder,
                    read: self,
                    leaf_server: &sm.leaf_server,
                    q_server: &sm.q_server,
                    q_width: sm.q_width,
                    tau: sm.tau,
                    q_first: sm.q_first,
                    phases: &mut sm.phases,
                    resolved: &mut sm.resolved_turns,
                };
                sm.tree.batch(&mut env)?
            };
            if busy {
                sm.idle_run = 0;
            } else {
                sm.idle_run += 1;
                if sm.idle_run >= 32 {
                    self.exhausted = true;
                }
            }
        };
        self.sm_sync(sm);
        if self.root_decided() && !self.decided {
            // Read on the next slice: the stop is checked before a batch.
        }
        self.elapsed += started.elapsed();
        Ok(why)
    }

    /// `snapshot` with M-SM's counts.
    fn sm_snapshot(&mut self, sm: &Sm, walk: bool) -> Value {
        let mut out = self.snapshot(walk);
        let t = &sm.tree;
        let c = &t.counts;
        out["search"] = json!("sm");
        out["batch"] = json!(t.params.batch);
        out["nodes"] = json!(t.nodes.len());
        out["depth"] = json!(1 + c.max_depth);
        let clock = &t.clock;
        let p = &sm.phases;
        out["phaseUs"] = json!({
            "select": clock.select,
            "turns": clock.turns,
            "encode": p.encode,
            "leafWait": p.leaf_wait,
            "replaceWait": p.replace_wait,
            "leaves": clock.leaves,
            "qPrior": clock.expand,
            "qWait": p.q_wait,
            "backup": clock.backup,
            "solve": p.solve,
            "oracle": p.oracle,
        });
        let root = t.root();
        out["sm"] = json!({
            "sims": c.sims,
            "batches": c.batches,
            "leafEvals": c.leaf_evals,
            "expansions": c.expansions,
            "cellsMade": c.cells_made,
            "refusedCells": c.refused_cells,
            "ttHits": c.tt_hits,
            "maxDepth": c.max_depth,
            "medianDepth": c.median_depth(),
            "meanDepth": if c.sims > 0 { c.depth_sum as f64 / c.sims as f64 } else { 0.0 },
            "depthHist": c.depth_hist,
            "idleBatches": c.idle_batches,
            "still": c.still,
            "leafRequests": c.leaf_requests,
            "expandRequests": c.expand_requests,
            "turns": sm.resolved_turns,
            "nodes": t.nodes.len(),
            "batch": t.params.batch,
            "k0": t.params.k0,
            "rmIters": t.params.rm_iters,
            "seed": t.params.seed,
            "rootValue": root.avg_value(),
            "rootX": root.avg_x(),
        });
        out
    }
}

/// `smStart`: `deepenStart`'s root, with M-SM below it.
pub(super) fn attach(read: &mut Read, value: &Value) -> Result<(), Value> {
    let fault = |e: String| json!({ "fault": e });
    let settings = value.get("sm").cloned().unwrap_or(json!({}));
    let (params, q_width, tau, q_first, oracle_every) = params_of(&settings).map_err(fault)?;
    let leaf_server = crate::served::Server::from_json(&read.child_base["server"]).map_err(fault)?;
    let q_server = crate::served::Server::from_json(&read.q_server).map_err(fault)?;
    let (m, n, kn) = (read.root.m(), read.root.n(), read.root.comps.len());
    let exp = Expansion {
        menu: Menu::Root,
        n: [m, n],
        prior: [vec![1.0 / m as f64; m], vec![1.0 / n as f64; n]],
        first_dims: [m, n],
        first: read.root_own(),
    };
    debug_assert_eq!(exp.first.len(), kn * m * n);
    let state = read.root.comps[0].clone();
    let tree = Tree::new(params, state, 0, f64::NAN, exp, read.root.w.clone(), read.root.side == 1);
    read.sm = Some(Box::new(Sm {
        tree,
        leaf_server,
        q_server,
        q_width,
        tau,
        q_first,
        oracle_every,
        phases: Phases::default(),
        idle_run: 0,
        resolved_turns: 0,
    }));
    Ok(())
}

/// `smStart`.
pub fn sm_start(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value) -> Value {
    start_with(reg, encoder, value, true).unwrap_or_else(|failed| failed)
}

/// `smRun`.
pub fn sm_run(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value) -> Value {
    let Some(id) = value["id"].as_u64() else {
        return json!({ "fault": "smRun without an id" });
    };
    let Some(mut read) = READS.with(|reads| reads.borrow_mut().remove(&id)) else {
        return json!({ "fault": format!("no deepening is held under {id} (the port restarted?)") });
    };
    let Some(mut sm) = read.sm.take() else {
        READS.with(|reads| reads.borrow_mut().insert(id, read));
        return json!({ "fault": "smRun on a read started without M-SM (deepenStart): run it with deepenRun" });
    };
    let grown = match value.get("grow").and_then(Value::as_array).filter(|g| g.len() == 2) {
        None => Ok(0),
        Some(lists) => match (read_codes(&lists[0], "grow[0]"), read_codes(&lists[1], "grow[1]")) {
            (Ok(a), Ok(b)) => {
                let (own, other) = (read.root.own.clone(), read.root.other.clone());
                read.sm_sync(&mut sm);
                let got = read.grow(reg, encoder, [a, b]);
                if matches!(got, Ok(g) if g > 0) {
                    read.sm_remap(&mut sm, &own, &other);
                }
                got
            }
            (Err(e), _) | (_, Err(e)) => Err(json!({ "fault": e })),
        },
    };
    let limits = (value["cells"].as_u64(), value["sims"].as_u64(), value["ms"].as_f64(), value["steps"].as_u64());
    let got = match grown {
        Ok(_) => read.sm_run(reg, encoder, &mut sm, limits),
        Err(failed) => Err(failed),
    };
    let answer = match got {
        Ok(why) => {
            let mut answer = read.sm_snapshot(&sm, value["walk"].as_bool().unwrap_or(true));
            answer["id"] = json!(id);
            answer["stopped"] = json!(why);
            answer
        }
        Err(failed) => failed,
    };
    read.sm = Some(sm);
    READS.with(|reads| reads.borrow_mut().insert(id, read));
    answer
}

/// The first snapshot of a read `smStart` began.
pub(super) fn first_snapshot(read: &mut Read) -> Value {
    let sm = read.sm.take().expect("an M-SM read");
    let out = read.sm_snapshot(&sm, true);
    read.sm = Some(sm);
    out
}
