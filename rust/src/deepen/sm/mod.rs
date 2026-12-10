//! M-SM below the deepening's root (Milestone 1A): `smStart`, `smRun`, `smEnd`.
//!
//! The root is the deepening's own (`deepen/`): the Bayesian game over the other side's completions, filled at
//! depth 1 by the root's `beliefNode` fill, the swap oracle (`outside`, `sall`), and the HiGHS
//! LP on the root's matrix that answers the move. Below it the tree is M-SM (`smnode.rs`)
//! instead of the best-first refinement: the root is an M-SM node of K types (its first-play
//! values the depth-1 prices, its rows the reading side's), each child a node of one
//! position. A cell's turn is `Read::turn_prep`'s (the `branches` likeliest kept with their
//! ties and every finished game, the mid-turn and post-faint replacements read on), a leaf is
//! the value server's, an expansion is the Q's ranking of both legal pools (`qmenus::rank_finish_with`:
//! the priors a softmax of the Q's scores, the first-play values the Q's matrix).
//!
//! **The vp prior** (Milestone 2A-1, `"prior": "vp"`): an expansion asks a served VPQ arm
//! (`vpServer`, op `vp_batch`) for each side's policy logit of every action of its legal pool,
//! all of a batch's expansions in a few requests, and ranks each pool by its logits (ties by
//! choice text): no pairwise matrix and no LP. The priors are a softmax of the kept logits over
//! `vpTemp`; the cells start at the node's own leaf value (no first-play matrix, nothing to
//! anchor). The Q road stays the default.
//!
//! **The overlap** (`"overlap"`, on by default): a batch's expansions are known once its descents
//! are made, so the vp prior's pools and arrays are made and its request sent then
//! (`Env::expand_early`, `qmenus::vp_send`); the card answers it while the batch's turns are
//! resolved, and the expansion reads the reply where it would have asked (`qmenus::vp_receive`).
//! The same requests, answered the same, installed in the same order: the same tree to the bit
//! (off: the request after the leaves, as before). Without information sets only (a set's later
//! members wait for its first member's menu). Each expanded node's leaf is held to the VPQ's own
//! V of it (`vpLeafChecked`, `vpLeafMaxDiff`, `vpLeafMeanDiff`): a value arm of the VPQ arm's
//! trunks differs by float noise (measured: 1.4e-6 at most), another net by more.
//!
//! ```text
//! { "kind": "smStart", ...deepenStart's keys...,
//!   "sm": { "batch": B, "k0": 6, "widenC": 1, "widenAlpha": 0.5, "rmIters": 2, "gammaC": 1,
//!           "gammaMax": 0.4, "gammaFloor": 0.02, "nMin": 2, "seed": s, "tau": 0.05,
//!           "attempts": 4, "avgPower": 2,
//!           "qWidth": 48, "qFirst": true, "anchorQ": true, "oracleEvery": 4, "maxDepth": 64,
//!           "maxNodes": 2000000, "backup": "nash" | "sample", "decidedNode": 1e-6,
//!           "prior": "q" | "vp", "vpServer": S?, "vpProperties": bool?, "vpTemp": 1,
//!           "infoSet": false, "isAlign": 4, "overlap": true, "pipe": 1,
//!           "oracleFreeMs": f?, "oracleMs": t?, "skipDone": false } }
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
//! nodes, the depths reached, the batches overlapped and the V check, and `phaseUs` by M-SM's
//! phases.
//!
//! **Information sets** (Milestone 3-A, `"infoSet": true`; off by default): below a root of
//! K > 1 completions the nodes whose positions are one public state share the reading side's
//! strategy (`smnode.rs`). The public state masks the other side's unseen bench: a completion's
//! hidden Pokemon are those of the other side's party indices where the completions differ
//! (`Hidden`), and one is unseen on a path until it shows itself there (`hiddenbench::
//! shows_itself`: on the field, fainted, hurt, statused, boosted, ...; seen once, seen for the
//! rest of the path: the node's mark). The reading side's actions are matched across members by
//! their choice text. With one completion the read is the one without it, to the bit.
//!
//! Milestone 3-B: the public state reads no party index of the other side (`Position::
//! public_hash`: its field by position, its seen bench a multiset, its unseen bench a count), so
//! the completions that hold a Pokemon at another index, or swapped one to another index on a
//! switch, stay one state. A post-faint replacement the reading side chooses among two options
//! or more (`reader_replaces`) is a node of the tree (`Menu::Replace`: each side's options, its
//! leaf and first-play values the scored phases), so the reading side's choice is one strategy
//! over the set and none of its probability enters the types' reach; the other replacements
//! stay folded into the turn (`Env::finish`). A set's later members are expanded with its first
//! member's reading-side menu (`Env::expand_in`: the Q's or the vp's ranking of the other side
//! only). A self-switch's mid-turn choice (`Read::resumed`) is still each type's own.
//!
//! **Threads** (Milestone 1C): with the port's cell pool (`par::Pool`, `--threads` /
//! `POKEURAOU_PORT_THREADS`) a batch's turns, its expansions' legal pools, arrays and Q games,
//! and its leaves' encodings are made on the pool's threads, each item from its own copy of its
//! position (`Position::detached`), and taken back in the order they were asked: a read is the
//! same tree to the bit at any thread count.
//!
//! **Pipelining** (`"pipe": 2`; 1, one batch at a time, by default): a batch's leaves and vp
//! expansions are with the server while the next batch is selected and its turns resolved
//! (`pipe.rs`, `smnode::Tree::pipe_step`); the snapshot's `sm` adds `pipe` and `pipeWaits`.
//!
//! **The oracle's clock** (`"oracleMs": t`, `"oracleFreeMs": f`; off by default): the swap
//! oracle and the root LP sync it starts with run every `oracleEvery` batches for the read's
//! first `f` ms of wall time (0 if left out), then at most once each `t` ms (the first batch
//! after `t` ms since the last). Each `smRun` still ends with the root's LP (`sm_sync`), so the
//! answer is the LP's on the last cells. A wall-clock schedule: a read on counted work leaves
//! it off (`engine_deepen.deepen_move` drops it), or the tree would follow the machine's speed.
//! Off: every `oracleEvery` batches, as before, to the bit.
//!
//! **Skip done** (`"skipDone": true`; off by default): `smnode::Params::skip_done`.
//!
//! **The async oracle** (`"asyncOracle": true`; off by default): the swap oracle and its LP on a
//! helper thread while the batches go on (`asyncorc.rs`). A wall-clock road: a read on counted
//! work leaves it off (`engine_deepen.deepen_move` drops it), except `"wait"`, the same tree to
//! the bit as the oracle on the read's thread.
//!
//! **Files**: `mod.rs` M-SM's state (`Sm`), its settings, `smStart` / `smRun` and the read's
//! sync with the tree; `env.rs` the tree's environment of real positions (`Real`); `hidden.rs`
//! the information sets' hidden Pokemon; `vp.rs` the vp prior; `pipe.rs` the pipelined run;
//! `decide.rs` `sm_decide`.

use super::*;
use crate::smnode::{self, Branches, Env, Expansion, Next, Params, Tree, Turn, TurnAsk};

mod asyncorc;
mod decide;
mod env;
mod hidden;
mod lanes;
mod pipe;
mod rootpar;
#[cfg(test)]
mod tests;
mod vp;

pub(crate) use decide::sm_decide;
use env::*;
use hidden::*;
use vp::*;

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
    /// The batch's turns resolved (`resolve_turn`, on the pool's threads where there is one).
    resolve: f64,
    /// The cells' turns read on after `resolve_turn` (`turn_cut_after`: the mid-turn
    /// replacements, each a request), and the server's share of it.
    resume: f64,
    resume_wait: f64,
    /// Phase C-2: the requests the mid-turn replacements were scored in.
    resume_requests: u64,
    /// The expansions' legal pools and Q arrays, and their Q games solved and ranked.
    q_prep: f64,
    q_rank: f64,
}

impl Phases {
    /// `other`'s phases added to these (root-parallel M-SM's trees summed).
    fn add(&mut self, other: &Phases) {
        self.encode += other.encode;
        self.leaf_wait += other.leaf_wait;
        self.replace_wait += other.replace_wait;
        self.q_wait += other.q_wait;
        self.solve += other.solve;
        self.oracle += other.oracle;
        self.resolve += other.resolve;
        self.resume += other.resume;
        self.resume_wait += other.resume_wait;
        self.resume_requests += other.resume_requests;
        self.q_prep += other.q_prep;
        self.q_rank += other.q_rank;
    }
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
    /// The pool the batch's work is spread over (None: one thread).
    pool: Option<&'static crate::par::Pool>,
    /// Consecutive batches that did nothing.
    idle_run: u64,
    resolved_turns: u64,
    /// The vp prior's settings (None: the Q's).
    vp: Option<VpPrior>,
    /// Information sets: each completion's hidden Pokemon (None: off, or one completion), and
    /// the reveals met (`Env::reveal` calls that found a hidden Pokemon shown).
    hidden: Option<Hidden>,
    reveals: u64,
    /// Information sets: the replacement nodes expanded (`Menu::Replace`).
    replace_nodes: u64,
    /// Cached replacement node scores from `leaves()` for `expand_in()` so each replacement node
    /// is scored and counted once.
    replace_cache: std::collections::HashMap<u64, Vec<(Position, [Vec<Vec<SlotAction>>; 2], Vec<f32>)>>,
    /// Whether the last `sm_sync` root LP solve succeeded.
    solved: bool,
    /// The vp prior: each expanded node's leaf against the VPQ's own V of it (`VpCheck`).
    vp_check: VpCheck,
    /// Batches overlapped (`"pipe"`): 1, one at a time (`Tree::batch`); 2, one in flight at the
    /// server while the next is selected and resolved (`Tree::pipe_step`).
    pipe: usize,
    /// The swap oracle's wall-clock schedule (None: every `oracle_every` batches).
    oracle_clock: Option<OracleClock>,
    /// When `smStart` attached M-SM, and when the oracle last ran (ms after it).
    started: Instant,
    last_oracle: Option<f64>,
    /// The oracle's runs (counted with `oracle_clock` only).
    oracle_runs: u64,
    /// Root-parallel M-SM (`rootpar.rs`, `"trees"` 2 or more): the trees below the root, run on
    /// their lanes; this `tree` is then the root's alone and never runs. None: one tree.
    par: Option<rootpar::RootPar>,
    /// A root-parallel read's tree on its lane: `sm_sync` leaves the root alone (the read's
    /// thread merges the trees), and a run keeps its last batch in flight (`keep_flight`,
    /// `kept`) until the lane is asked to land it.
    worker: bool,
    keep_flight: bool,
    kept: Option<pipe::InFlight>,
    /// The swap oracle on a helper thread (`asyncorc.rs`; None: on the read's thread).
    async_orc: Option<asyncorc::AsyncOracle>,
    /// Lanes (`lanes.rs`, `"lanes"` 1 or more): the batches' work on lane threads, up to that
    /// many batches of the tree in flight. None: the batches on the read's thread.
    lanes: Option<lanes::LaneSet>,
}

/// `"oracleFreeMs"` / `"oracleMs"`: the swap oracle on its batch schedule for the read's first
/// `free_ms`, then at most once each `every_ms` (wall time).
#[derive(Clone, Copy, Debug, PartialEq)]
struct OracleClock {
    free_ms: f64,
    every_ms: f64,
}

impl Sm {
    /// Whether the swap oracle runs before this batch, `due` its batch schedule's answer
    /// (`oracle_every`): `due` itself without an `oracle_clock`; with one, `due` in the free
    /// window and else whether `every_ms` has passed since it last ran. Asked only where the
    /// read has an oracle.
    fn oracle_due(&mut self, due: bool) -> bool {
        let Some(clock) = self.oracle_clock else {
            return due;
        };
        let now = self.started.elapsed().as_secs_f64() * 1e3;
        let go = clock.go(due, now, self.last_oracle);
        if go {
            self.last_oracle = Some(now);
            self.oracle_runs += 1;
        }
        go
    }
}

impl OracleClock {
    /// Whether the oracle runs `now` ms into the read, `due` its batch schedule's answer and
    /// `last` when it last ran: `due` in the free window, else whether `every_ms` has passed.
    fn go(self, due: bool, now: f64, last: Option<f64>) -> bool {
        if now < self.free_ms {
            due
        } else {
            last.is_none_or(|last| now - last >= self.every_ms)
        }
    }
}

/// The `oracleFreeMs` / `oracleMs` settings of `smStart`'s `sm` (None: off).
fn oracle_clock_of(value: &Value) -> Result<Option<OracleClock>, String> {
    let ms = |key: &str| -> Result<Option<f64>, String> {
        match value.get(key).filter(|v| !v.is_null()) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .filter(|f| f.is_finite() && *f >= 0.0)
                .map(Some)
                .ok_or_else(|| format!("sm's {key} is a count of milliseconds, 0 or more, not {v}")),
        }
    };
    match (ms("oracleFreeMs")?, ms("oracleMs")?) {
        (_, None) if value.get("oracleFreeMs").is_some_and(|v| !v.is_null()) => {
            Err("sm's oracleFreeMs needs oracleMs (the interval after it)".into())
        }
        (_, None) => Ok(None),
        (free, Some(every)) => Ok(Some(OracleClock { free_ms: free.unwrap_or(0.0), every_ms: every })),
    }
}

/// The `pipe` setting of `smStart`'s `sm`: 1 (the default) or 2.
fn pipe_of(value: &Value) -> Result<usize, String> {
    match value.get("pipe").filter(|v| !v.is_null()) {
        None => Ok(1),
        Some(v) => match v.as_u64() {
            Some(n @ (1 | 2)) => Ok(n as usize),
            _ => Err(format!("sm's pipe is 1 or 2, not {v}")),
        },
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
        anchor: match value.get("anchorQ").filter(|v| !v.is_null()) {
            None => d.anchor,
            Some(v) => v.as_bool().ok_or("sm's anchorQ is not a flag")?,
        },
        info_set: match value.get("infoSet").filter(|v| !v.is_null()) {
            None => d.info_set,
            Some(v) => v.as_bool().ok_or("sm's infoSet is not a flag")?,
        },
        is_align: count("isAlign", d.is_align)?.max(1),
        overlap: match value.get("overlap").filter(|v| !v.is_null()) {
            None => d.overlap,
            Some(v) => v.as_bool().ok_or("sm's overlap is not a flag")?,
        },
        leaf_overlap: match value.get("leafOverlap").filter(|v| !v.is_null()) {
            None => d.leaf_overlap,
            Some(v) => v.as_bool().ok_or("sm's leafOverlap is not a flag")?,
        },
        leaf_split: match value.get("leafSplit").filter(|v| !v.is_null()) {
            None => d.leaf_split,
            Some(v) => v.as_bool().ok_or("sm's leafSplit is not a flag")?,
        },
        skip_done: match value.get("skipDone").filter(|v| !v.is_null()) {
            None => d.skip_done,
            Some(v) => v.as_bool().ok_or("sm's skipDone is not a flag")?,
        },
        skip_min_live: number("skipDoneMinLive", d.skip_min_live)?,
        skip_min_still: number("skipDoneMinStill", d.skip_min_still)?,
        vloss: number("vloss", d.vloss)?,
    };
    if !(0.0..=1.0).contains(&params.skip_min_live) || !(0.0..=1.0).contains(&params.skip_min_still) {
        return Err("sm's skipDoneMinLive and skipDoneMinStill are shares, 0 to 1".into());
    }
    if params.vloss < 0.0 {
        return Err("sm's vloss is 0 or more".into());
    }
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
        if sm.worker {
            return;
        }
        if let Some(a) = sm.async_orc.as_mut() {
            a.synced();
        }
        if sm.par.is_some() {
            return self.sm_sync_par(sm);
        }
        let clock = Instant::now();
        self.sm_cells(sm);
        sm.solved = self.root.solve();
        sm.phases.solve += clock.elapsed().as_secs_f64() * 1e6;
    }

    /// `sm_sync` without its LP: the tree's (or the trees' merged) resolved cells written into
    /// the root's prices, its `deep` and refused cells as M-SM holds them.
    fn sm_cells(&mut self, sm: &Sm) {
        if sm.par.is_some() {
            return self.sm_cells_par(sm);
        }
        let (read, refused) = sm.tree.root_cells();
        let n = self.root.n();
        let side = self.root.side;
        self.root.children.clear();
        self.root.refused.clear();
        for ((k, i, j), v) in read {
            self.root.prices[k][i * n + j] = if side == 0 { v } else { v - 1.0 };
            self.root.children.insert((k, i, j), Vec::new());
        }
        // A CTS root's cells off a world's menu are masked, not refused.
        let avail = self.root.avail.clone();
        self.root.refused.extend(refused.into_iter().filter(|&(k, _, j)| avail.as_ref().is_none_or(|a| a[k][j])));
    }

    /// The async oracle's turn before a batch (`begun` the batches begun): an answer that came
    /// in installed, and a job sent where one is due (`"wait"`: and waited for). Some: the root's
    /// menus moved from these by a widening installed after the last call to `land` (the caller
    /// lands its batch in flight there, then `sm_remap`s).
    fn sm_async_turn(
        &mut self,
        reg: &Reg,
        sm: &mut Sm,
        begun: u64,
        round: bool,
        land: &mut dyn FnMut(&mut Read, &mut Sm) -> Result<(), Value>,
    ) -> Result<(), Value> {
        let clock = Instant::now();
        let got = (|| {
            if let Some((own, other)) = self.async_take(sm, false)? {
                land(self, sm)?;
                self.sm_remap(reg, sm, &own, &other)?;
            }
            if self.async_due(sm, begun, round) {
                self.async_send(reg, sm);
                if sm.async_orc.as_ref().is_some_and(|a| a.mode == asyncorc::Mode::Wait) {
                    if let Some((own, other)) = self.async_take(sm, true)? {
                        land(self, sm)?;
                        self.sm_remap(reg, sm, &own, &other)?;
                    }
                }
            }
            Ok(())
        })();
        sm.phases.oracle += clock.elapsed().as_secs_f64() * 1e6;
        got
    }

    /// The async oracle at a slice's end, nothing in flight: an answer in is installed (the
    /// slice's LP comes next). A job still out stays out for the next slice.
    fn sm_async_end(&mut self, reg: &Reg, sm: &mut Sm) -> Result<(), Value> {
        if sm.async_orc.is_none() {
            return Ok(());
        }
        let clock = Instant::now();
        let got = self.async_take(sm, false).and_then(|moved| match moved {
            Some((own, other)) => self.sm_remap(reg, sm, &own, &other),
            None => Ok(()),
        });
        sm.phases.oracle += clock.elapsed().as_secs_f64() * 1e6;
        got
    }

    /// The root's menus changed (from `own`/`other` as they were): M-SM's root follows, each
    /// kept action's cells kept.
    fn sm_remap(&mut self, reg: &Reg, sm: &mut Sm, own: &[SideAct], other: &[SideAct]) -> Result<(), Value> {
        let index = |list: &[SideAct]| -> HashMap<String, usize> { list.iter().enumerate().map(|(i, a)| (choice(a), i)).collect() };
        let (was_own, was_other) = (index(own), index(other));
        let rows: Vec<Option<usize>> = self.root.own.iter().map(|a| was_own.get(&choice(a)).copied()).collect();
        let cols: Vec<Option<usize>> = self.root.other.iter().map(|a| was_other.get(&choice(a)).copied()).collect();
        if rows.iter().enumerate().all(|(i, r)| *r == Some(i)) && cols.iter().enumerate().all(|(j, c)| *c == Some(j)) && rows.len() == own.len() && cols.len() == other.len() {
            return Ok(());
        }
        let first = self.root_own();
        if sm.par.is_some() {
            // Every tree follows the root (each lands its batch in flight first).
            self.sm_remap_par(reg, sm, &rows, &cols, &first)?;
        }
        sm.tree.remap_root(&rows, &cols, first);
        if let Some(set) = sm.lanes.as_mut() {
            // The lanes read root cells on the root's new menus (none is in flight here; a run
            // on its lanes sends them itself, `lanes.rs`).
            set.root(&self.root);
        }
        Ok(())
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
        if sm.par.is_some() {
            return self.sm_run_par(reg, encoder, sm, limits);
        }
        if sm.lanes.is_some() {
            return self.sm_run_lanes(reg, encoder, sm, limits);
        }
        if sm.pipe > 1 {
            return self.sm_run_pipe(reg, encoder, sm, limits);
        }
        let (cells, sims, ms, steps) = limits;
        let started = Instant::now();
        let mut taken = 0u64;
        // A batch's leaves on the second connection (`Params::leaf_overlap`), read within it.
        let mut leaf_flight = None;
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
            if sm.async_orc.is_some() {
                // One batch at a time: nothing in flight to land before a remap.
                self.sm_async_turn(reg, sm, sm.tree.counts.batches, false, &mut |_, _| Ok(()))?;
            } else if self.oracle.is_some() && sm.oracle_due(sm.tree.counts.batches % sm.oracle_every == 0) {
                let clock = Instant::now();
                self.sm_sync(sm);
                let (own, other) = (self.root.own.clone(), self.root.other.clone());
                self.probe(reg, encoder)?;
                let widened = self.widen(reg, encoder)?;
                if widened {
                    self.sm_remap(reg, sm, &own, &other)?;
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
                    pool: sm.pool,
                    vp: sm.vp.as_ref(),
                    hidden: sm.hidden.as_ref(),
                    reveals: &mut sm.reveals,
                    replace_nodes: &mut sm.replace_nodes,
                    replace_cache: &mut sm.replace_cache,
                    early: None,
                    vp_values: Vec::new(),
                    vp_check: &mut sm.vp_check,
                    pipe_leaf: &mut leaf_flight,
                    turning: None,
                    finishing: None,
                };
                sm.tree.batch(&mut env)
            };
            let busy = match busy {
                Ok(busy) => busy,
                Err(fault) => {
                    // A batch stopped with its leaves in flight: their connection is closed, so
                    // no later request reads their answer.
                    if leaf_flight.take().is_some() {
                        crate::served::abandon_pipe(&sm.leaf_server);
                    }
                    return Err(fault);
                }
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
        self.sm_async_end(reg, sm)?;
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
        // A root-parallel read's counts are its trees' (`rootpar.rs`); one tree's its own.
        let par = sm.par.as_ref();
        let summed = par.map(|p| p.counts());
        let c = summed.as_ref().unwrap_or(&t.counts);
        let nodes = par.map_or(t.nodes.len(), |p| p.nodes());
        let (resolved_turns, reveals, replace_nodes) = par.map_or((sm.resolved_turns, sm.reveals, sm.replace_nodes), |p| p.turns());
        let vp_check = par.map_or(sm.vp_check, |p| p.vp_check());
        out["search"] = json!("sm");
        out["batch"] = json!(t.params.batch);
        out["nodes"] = json!(nodes);
        out["depth"] = json!(1 + c.max_depth);
        let clock = &par.map_or(t.clock, |p| p.clock());
        let p = &par.map_or(sm.phases, |p| p.phases(&sm.phases));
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
            "backupTypes": clock.backup_types,
            "solve": p.solve,
            "oracle": p.oracle,
            "resolve": p.resolve,
            "resume": p.resume,
            "resumeWait": p.resume_wait,
            "qPrep": p.q_prep,
            "qRank": p.q_rank,
        });
        let root = t.root();
        let (root_value, root_x) = par.map_or_else(|| (root.avg_value(), root.avg_x()), |p| p.root_avg());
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
            "resumeRequests": p.resume_requests,
            "expandRequests": c.expand_requests,
            "overlap": t.params.overlap,
            "overlapped": c.overlapped,
            "vpLeafChecked": vp_check.checked,
            "vpLeafMaxDiff": vp_check.max,
            "vpLeafMeanDiff": if vp_check.checked > 0 { vp_check.sum / vp_check.checked as f64 } else { 0.0 },
            "turns": resolved_turns,
            "nodes": nodes,
            "batch": t.params.batch,
            "k0": t.params.k0,
            "rmIters": t.params.rm_iters,
            "seed": t.params.seed,
            "threads": sm.pool.map_or(1, |p| p.threads()),
            "prior": if sm.vp.is_some() { "vp" } else { "q" },
            "vpTemp": sm.vp.as_ref().map(|v| v.temp),
            "anchorQ": t.params.anchor,
            "anchored": c.anchored,
            "anchorMean": if c.anchored > 0 { c.anchor_sum / c.anchored as f64 } else { 0.0 },
            "anchorAbsMean": if c.anchored > 0 { c.anchor_abs / c.anchored as f64 } else { 0.0 },
            "anchorValues": c.anchor_values,
            "anchorClamped": c.anchor_clamped,
            "waits": c.waits,
            "rootValue": root_value,
            "rootX": root_x,
        });
        let is = t.is_stats();
        let sm_out = &mut out["sm"];
        sm_out["infoSet"] = json!(t.params.info_set);
        sm_out["isOn"] = json!(t.is_on);
        sm_out["isSets"] = json!(is.sets);
        sm_out["isMembers"] = json!(is.members);
        sm_out["isSharedNodes"] = json!(is.shared);
        sm_out["isMultiTypeVisits"] = json!(is.shared_visits);
        sm_out["isSharedExpanded"] = json!(is.shared_expanded);
        sm_out["isAlign"] = json!(t.params.is_align);
        sm_out["isMinorityVisits"] = json!(is.minority_visits);
        let share = |m: u64, n: u64| if n > 0 { m as f64 / n as f64 } else { 0.0 };
        sm_out["isDepth1MinorityShare"] = json!(share(is.depth1_minority, is.depth1_visits));
        sm_out["isDepth2MinorityShare"] = json!(share(is.depth2_minority, is.depth2_visits));
        sm_out["isUnmappedCells"] = json!(c.is_unmapped);
        sm_out["isReplaceNodes"] = json!(replace_nodes);
        sm_out["isAvgTypesPerNode"] = json!(if is.sets > 0 { is.members as f64 / is.sets as f64 } else { 0.0 });
        sm_out["isReveals"] = json!(reveals);
        let a = sm.hidden.as_ref().filter(|_| t.is_on).map(|h| h.audit(t)).unwrap_or_default();
        let per = |m: u64, n: u64| if n > 0 { m as f64 / n as f64 } else { 0.0 };
        sm_out["isRevealedSets"] = json!(a.revealed_sets);
        sm_out["isRevealedTypesPerNode"] = json!(per(a.revealed_members, a.revealed_sets));
        sm_out["isHiddenTypesPerNode"] = json!(per(a.hidden_members, a.hidden_sets));
        sm_out["isDepth1Sets"] = json!(a.depth1_sets);
        sm_out["isDepth1TypesPerNode"] = json!(per(a.depth1_members, a.depth1_sets));
        sm_out["isFalseMerges"] = json!(a.false_merges);
        sm_out["isRootCellsMultiType"] = json!(a.root_pairs);
        sm_out["isRootCellsShared"] = json!(a.root_pairs_shared);
        if t.params.leaf_split {
            sm_out["leafSplits"] = json!(c.leaf_splits);
            sm_out["leafResends"] = json!(c.leaf_resends);
        }
        if sm.pipe > 1 {
            // Only off the default, so one batch at a time answers as before, to the byte.
            sm_out["pipe"] = json!(sm.pipe);
            sm_out["pipeWaits"] = json!(c.pipe_waits);
        }
        if let Some(clock) = sm.oracle_clock {
            sm_out["oracleFreeMs"] = json!(clock.free_ms);
            sm_out["oracleMs"] = json!(clock.every_ms);
            sm_out["oracleRuns"] = json!(sm.oracle_runs);
        }
        if t.params.skip_done {
            sm_out["skipDone"] = json!(true);
            sm_out["skips"] = json!(c.skips);
            if t.params.skip_min_live > 0.0 || t.params.skip_min_still > 0.0 {
                sm_out["skipDoneMinLive"] = json!(t.params.skip_min_live);
                sm_out["skipDoneMinStill"] = json!(t.params.skip_min_still);
                sm_out["skipGated"] = json!(c.skip_gated);
                sm_out["stillRate"] = json!(t.still_rate);
                sm_out["endgame"] = json!(t.endgame);
            }
        }
        if t.params.vloss > 0.0 {
            // Only off the default, so an undamped read answers as before, to the byte.
            sm_out["vloss"] = json!(t.params.vloss);
            sm_out["damped"] = json!(c.damped);
        }
        if let Some(set) = &sm.lanes {
            sm_out["lanes"] = json!(set.lanes());
            sm_out["laneBatches"] = json!(c.lane_batches);
            sm_out["laneEmpty"] = json!(c.lane_empty);
            sm_out["laneWaitMs"] = json!(c.lane_wait_us / 1e3);
            sm_out["laneBusyMs"] = json!(set.busy_us / 1e3);
            sm_out["laneJobs"] = json!(set.jobs);
            sm_out["pipeWaits"] = json!(c.pipe_waits);
        }
        if let Some(par) = par {
            // Only off the default, so one tree answers as before, to the byte.
            sm_out["trees"] = json!(par.trees);
            sm_out["rounds"] = json!(par.rounds);
            sm_out["roundUs"] = json!(par.round_us);
            sm_out["treeStops"] = json!(par.stops());
            sm_out["treeDims"] = json!(par.dims());
        }
        if let Some(a) = &sm.async_orc {
            // Only off the default, so the oracle on the read's thread answers as before.
            let s = &a.stats;
            sm_out["asyncOracle"] = if a.mode == asyncorc::Mode::Wait { json!("wait") } else { json!(true) };
            sm_out["asyncOracleRuns"] = json!(s.runs);
            sm_out["asyncOracleWidened"] = json!(s.widened);
            sm_out["asyncOracleSwapKept"] = json!(s.swap_kept);
            sm_out["asyncOracleStale"] = json!(s.stale);
            sm_out["asyncOracleBusy"] = json!(a.busy());
            sm_out["asyncOracleMs"] = json!(s.helper_us / 1e3);
            sm_out["asyncOracleLatencyMs"] = json!(s.latency_us / 1e3);
            sm_out["asyncOracleSendMs"] = json!(s.send_us / 1e3);
            sm_out["asyncOracleBlockedMs"] = json!(s.blocked_us / 1e3);
        }
        out
    }
}

/// `smStart`: `deepenStart`'s root, with M-SM below it.
pub(super) fn attach(read: &mut Read, value: &Value) -> Result<(), Value> {
    // A new search: the hits `qfeatures` kept for the last one are let go.
    crate::qfeatures::new_search();
    let fault = |e: String| json!({ "fault": e });
    let settings = value.get("sm").cloned().unwrap_or(json!({}));
    let (params, q_width, tau, q_first, oracle_every) = params_of(&settings).map_err(fault)?;
    let vp = vp_of(&settings).map_err(fault)?;
    let pipe = pipe_of(&settings).map_err(fault)?;
    let oracle_clock = oracle_clock_of(&settings).map_err(fault)?;
    let trees = rootpar::trees_of(&settings).map_err(fault)?;
    let lanes = lanes::lanes_of(&settings).map_err(fault)?;
    if lanes > 0 && trees > 1 {
        return Err(fault("sm's lanes and trees are not run together".into()));
    }
    let end_alive = match settings.get("skipDoneEndAlive").filter(|v| !v.is_null()) {
        None => 4,
        Some(v) => v.as_u64().ok_or_else(|| fault("sm's skipDoneEndAlive is not a count".into()))? as usize,
    };
    let async_mode = asyncorc::mode_of(&settings).map_err(fault)?;
    let (seed, max_nodes) = (params.seed, params.max_nodes);
    let leaf_server = crate::served::Server::from_json(&read.child_base["server"]).map_err(fault)?;
    // The vp prior asks no Q (Milestone 2B-1's self-play has none): without a `qServer` the
    // field holds the vp arm's server, which only the Q prior would ask.
    let q_server = match (&vp, read.q_server.is_null()) {
        (Some(_), true) => crate::served::Server::from_json(settings.get("vpServer").unwrap_or(&Value::Null)).map_err(fault)?,
        _ => crate::served::Server::from_json(&read.q_server).map_err(fault)?,
    };
    let (m, n, kn) = (read.root.m(), read.root.n(), read.root.comps.len());
    let exp = Expansion {
        menu: Menu::Root,
        n: [m, n],
        prior: [vec![1.0 / m as f64; m], vec![1.0 / n as f64; n]],
        first_dims: [m, n],
        first: read.root_own(),
        value: None,
    };
    debug_assert_eq!(exp.first.len(), kn * m * n);
    let state = read.root.comps[0].clone();
    // Phase C-1: a CTS root (`theirsByWorld`), or `"cts": true`, masks the completions' unseen
    // set fields one by one; otherwise their unseen bench, as before.
    let cts = read.root.avail.is_some() || settings.get("cts").and_then(Value::as_bool).unwrap_or(false);
    let hidden = match (params.info_set, cts) {
        (false, _) => None,
        (true, false) => Hidden::of(&read.root.comps, read.root.side),
        (true, true) => Hidden::of_cts(&read.root.comps, read.root.side),
    };
    let adaptive = params.skip_done && (params.skip_min_live > 0.0 || params.skip_min_still > 0.0);
    let mut tree = Tree::new(params, state, 0, f64::NAN, exp, read.root.w.clone(), read.root.side == 1);
    tree.pool = crate::par::Pool::global();
    if adaptive {
        // Adaptive skip done: an endgame root (this many Pokemon standing or fewer, both sides)
        // opens its gate whatever the still rate.
        let standing: usize = read.root.comps[0].sides.iter().map(|s| s.pokemon.iter().filter(|p| !p.fainted && p.hp > 0).count()).sum();
        tree.endgame = standing <= end_alive;
    }
    if let Some(avail) = &read.root.avail {
        // Phase C-1: each world's type plays only its own menu's columns.
        tree.mask_root_columns(avail.clone());
    }
    // The async oracle where the read has an oracle (a root-parallel tree's read has none).
    let async_orc = async_mode.filter(|_| read.oracle.is_some()).map(|mode| asyncorc::AsyncOracle::open(read, mode));
    read.sm = Some(Box::new(Sm {
        tree,
        leaf_server,
        q_server,
        q_width,
        tau,
        q_first,
        oracle_every,
        phases: Phases::default(),
        pool: crate::par::Pool::global(),
        idle_run: 0,
        resolved_turns: 0,
        vp,
        hidden,
        reveals: 0,
        replace_nodes: 0,
        replace_cache: std::collections::HashMap::new(),
        solved: false,
        vp_check: VpCheck::default(),
        pipe,
        oracle_clock,
        started: Instant::now(),
        last_oracle: None,
        oracle_runs: 0,
        par: None,
        worker: false,
        keep_flight: false,
        kept: None,
        async_orc,
        lanes: None,
    }));
    if lanes > 0 && !read.sm.as_ref().is_some_and(|sm| sm.tree.is_on) {
        // Lanes run without information sets (a set's members read one another's menus).
        let set = lanes::open_lanes(read, &settings, lanes)?;
        read.sm.as_mut().expect("M-SM attached").lanes = Some(set);
    }
    if trees > 1 {
        // The trees below the root, each a copy of the root this read filled once.
        let par = rootpar::start(read, &settings, trees, seed, max_nodes)?;
        read.sm.as_mut().expect("M-SM attached").par = Some(par);
    }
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
                // A job out reads the menus as they are: its answer is in before they grow.
                let drained = read.async_take(&mut sm, true).and_then(|moved| match moved {
                    Some((own, other)) => read.sm_remap(reg, &mut sm, &own, &other),
                    None => Ok(()),
                });
                if let Err(fault) = drained {
                    read.sm = Some(sm);
                    READS.with(|reads| reads.borrow_mut().insert(id, read));
                    return fault;
                }
                let (own, other) = (read.root.own.clone(), read.root.other.clone());
                read.sm_sync(&mut sm);
                if let Some(orc) = sm.async_orc.as_mut() {
                    // `grow` adds to the oracle's candidates: the next job carries the state.
                    orc.stale_oracle();
                }
                match read.grow(reg, encoder, [a, b]) {
                    Ok(g) if g > 0 => read.sm_remap(reg, &mut sm, &own, &other).map(|_| g),
                    got => got,
                }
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
