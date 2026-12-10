//! Lanes (`smStart`'s `lanes: L`): up to `L` batches of the one tree in flight at once.
//!
//! The tree's thread keeps the tree: it selects each batch (`Tree::select`), makes its cells
//! and backs its paths up. Everything else a batch asks -- its cells' turns with their mid-turn
//! and post-faint replacements, its new leaves and its expansions -- is done by a `LaneIo`, on
//! lane `0..L` (the real one: a thread of its own with its own copy of the read and its own
//! connections, `deepen/sm/lanes.rs`). A batch goes to a lane in two stages:
//!
//! 1. `send_turns`: its cells' turns and its expansions' states (their requests may start at
//!    once). The answer is each cell's branches.
//! 2. On that answer the tree's thread makes the cells (`make_cell`: the children interned, the
//!    new ones queued for their leaves) and sends `send_eval`: the ordinals of the state branches
//!    whose leaves it wants (a child the table held already wants none). The answer is those
//!    leaves and the expansions; the batch lands (`take_leaves`, `install_expansions`, `land`).
//!
//! **Order.** The answers are read in the order their requests were sent (`Lanes::expect`), and
//! a free lane takes the next batch only when fewer than `L` are in flight. So the batches are
//! selected, made and landed in one order, which the answers decide and the wall clock does not:
//! on counted work a read is the same tree to the bit on every run, whatever the lanes' speed.
//!
//! **In flight.** A batch's expansion nodes and its new leaves are `flying` from the moment they
//! are asked until they land, and its cells `PENDING` until they are made, so a later batch's
//! descent that meets one stops there (`End::Still`), as pipelining's do. A batch whose descents
//! all stopped so is landed at once, and with batches in flight the next step waits for an
//! answer rather than selecting again on a tree whose work is all in flight.
//!
//! **A fault.** `Tree::lanes_abandon` lets every batch in flight go: its pending cells are
//! unmade (resolved again by a later descent), its marks cleared and its descents' virtual
//! visits and in-flight counts (`Params::vloss`) taken back, so the tree holds no batch's trace;
//! the `LaneIo` reads or drops the answers still out.

use std::collections::VecDeque;
use std::time::Instant;

use super::tree::{Ask, Path, PENDING};
use super::{Branches, Env, Expansion, Fault, Tree, TurnAsk};

/// What a lane does for the tree (see the module's docs).
pub trait LaneIo<S, M> {
    /// Stage 1 of a batch on `lane`: each cell's turn resolved (its replacements finished), and
    /// the batch's expansions (`exp_leaves` their nodes' leaves) begun.
    fn send_turns(&mut self, lane: usize, asks: &[TurnAsk<'_, S, M>], exps: &[&S], exp_leaves: &[f64]) -> Result<(), Fault>;
    /// Stage 1's answer: each cell's branches in the order asked (None: refused), and whether
    /// its turn was a pending one (`Turn::Pending`).
    fn recv_turns(&mut self, lane: usize) -> Result<Vec<(Branches<S>, bool)>, Fault>;
    /// Stage 2: the leaves of `extra`, then of the state branches stage 1 answered whose
    /// ordinals (their order over the batch's cells and branches) are `fresh`; and the batch's
    /// expansions finished.
    fn send_eval(&mut self, lane: usize, extra: &[&S], fresh: &[usize]) -> Result<(), Fault>;
    /// Stage 2's answer: the leaves (`extra`'s, then `fresh`'s) and the expansions in the order
    /// stage 1 sent them.
    fn recv_eval(&mut self, lane: usize) -> Result<(Vec<f64>, Vec<Option<Expansion<M>>>), Fault>;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Turns,
    Eval,
}

/// A batch in flight on a lane.
struct LaneFlight {
    seq: u64,
    lane: usize,
    stage: Stage,
    paths: Vec<Path>,
    asks: Vec<Ask>,
    exp_q: Vec<u32>,
    /// Its leaves: the ones its descents queued (`extra`, the first), then its cells' new ones.
    leaf_q: Vec<u32>,
    extra: usize,
    made_before: u64,
}

/// The batches a read has in flight on its lanes.
pub struct Lanes {
    /// The lanes (and the most batches in flight).
    pub lanes: usize,
    flights: VecDeque<LaneFlight>,
    /// The answers awaited, by their batch, in the order their requests were sent.
    expect: VecDeque<u64>,
    next_seq: u64,
    /// The last batch had nothing to send while others were in flight: the next step answers.
    wait: bool,
}

impl Lanes {
    pub fn new(lanes: usize) -> Lanes {
        Lanes { lanes: lanes.max(1), flights: VecDeque::new(), expect: VecDeque::new(), next_seq: 0, wait: false }
    }

    /// The simulations of the batches in flight (a budget of simulations counts them).
    pub fn sims(&self) -> u64 {
        self.flights.iter().map(|f| f.paths.len() as u64).sum()
    }

    /// Whether the next step selects and sends a batch (else it reads an answer).
    pub fn sends_next(&self) -> bool {
        self.flights.len() < self.lanes && !self.wait
    }

    /// Batches in flight.
    pub fn in_flight(&self) -> usize {
        self.flights.len()
    }

    /// The lowest lane no batch in flight holds.
    fn free_lane(&self) -> usize {
        (0..self.lanes).find(|l| !self.flights.iter().any(|f| f.lane == *l)).expect("a free lane below `lanes` in flight")
    }
}

impl<S, M> Tree<S, M> {
    /// One step of the lanes: a batch selected and sent where a lane is free (and the last step
    /// did not ask to wait), else the next answer read and taken. Some: a batch landed, and
    /// whether it did anything (a batch with nothing to send while others are in flight is
    /// landed with no verdict: its descents met the work in flight).
    pub fn lanes_step<E, L>(&mut self, env: &mut E, io: &mut L, q: &mut Lanes) -> Result<Option<bool>, Fault>
    where
        E: Env<State = S, Menu = M>,
        L: LaneIo<S, M>,
    {
        if q.flights.len() < q.lanes && !q.wait {
            return self.lanes_send(io, q);
        }
        q.wait = false;
        self.lanes_answer(env, io, q)
    }

    /// Every batch in flight landed: each landing's verdict, in order.
    pub fn lanes_drain<E, L>(&mut self, env: &mut E, io: &mut L, q: &mut Lanes) -> Result<Vec<bool>, Fault>
    where
        E: Env<State = S, Menu = M>,
        L: LaneIo<S, M>,
    {
        let mut out = Vec::new();
        q.wait = false;
        while !q.expect.is_empty() {
            if let Some(busy) = self.lanes_answer(env, io, q)? {
                out.push(busy);
            }
        }
        Ok(out)
    }

    /// A batch selected and sent to a free lane (or landed at once if it asks nothing).
    fn lanes_send<L: LaneIo<S, M>>(&mut self, io: &mut L, q: &mut Lanes) -> Result<Option<bool>, Fault> {
        let made_before = self.counts.cells_made;
        let mut leaf_q: Vec<u32> = Vec::new();
        let mut exp_q: Vec<u32> = Vec::new();
        let mut asks: Vec<Ask> = Vec::new();
        let paths = self.select(&mut leaf_q, &mut exp_q, &mut asks)?;
        if asks.is_empty() && exp_q.is_empty() && leaf_q.is_empty() {
            // Nothing to ask: its descents replay known values (or met the batches in flight).
            self.counts.lane_empty += 1;
            self.land_paths(&paths);
            if q.flights.is_empty() {
                return Ok(Some(self.land_busy(false, false, made_before)));
            }
            q.wait = true;
            return Ok(None);
        }
        for &id in leaf_q.iter().chain(&exp_q) {
            self.nodes[id as usize].flying = true;
        }
        let lane = q.free_lane();
        let seq = q.next_seq;
        q.next_seq += 1;
        let extra = leaf_q.len();
        q.flights.push_back(LaneFlight { seq, lane, stage: Stage::Turns, paths, asks, exp_q, leaf_q, extra, made_before });
        q.expect.push_back(seq);
        self.counts.lane_batches += 1;
        let f = q.flights.back().expect("pushed above");
        let clock = Instant::now();
        let list = self.turn_asks(&f.asks);
        let exps: Vec<&S> = f.exp_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
        let leaves: Vec<f64> = f.exp_q.iter().map(|&id| self.nodes[id as usize].leaf).collect();
        let sent = io.send_turns(lane, &list, &exps, &leaves);
        drop(list);
        drop(exps);
        self.clock.turns += clock.elapsed().as_secs_f64() * 1e6;
        sent?;
        Ok(None)
    }

    /// The next answer awaited read and taken: a batch's turns (its cells made and its leaves
    /// and expansions asked) or its leaves and expansions (the batch landed: Some(busy)).
    fn lanes_answer<E, L>(&mut self, env: &mut E, io: &mut L, q: &mut Lanes) -> Result<Option<bool>, Fault>
    where
        E: Env<State = S, Menu = M>,
        L: LaneIo<S, M>,
    {
        let Some(seq) = q.expect.pop_front() else {
            return Ok(None);
        };
        let at = q.flights.iter().position(|f| f.seq == seq).expect("an awaited batch is in flight");
        let (lane, stage) = (q.flights[at].lane, q.flights[at].stage);
        match stage {
            Stage::Turns => {
                let clock = Instant::now();
                let got = io.recv_turns(lane);
                self.counts.lane_wait_us += clock.elapsed().as_secs_f64() * 1e6;
                let got = got?;
                let clock = Instant::now();
                let f = &mut q.flights[at];
                if got.len() != f.asks.len() {
                    return Err(serde_json::json!({ "fault": "the lane answered the turns another count" }));
                }
                let mut ord = 0usize;
                let mut fresh: Vec<usize> = Vec::new();
                let asks = std::mem::take(&mut f.asks);
                for (&(node, _, depth, k, a, b), (mut branches, pending)) in asks.iter().zip(got) {
                    if let Some(list) = branches.as_mut() {
                        let parent = &self.nodes[node as usize].state;
                        let root_type = (node == super::ROOT).then_some(k);
                        for (_, next) in list.iter_mut() {
                            if let super::Next::State(child) = next {
                                env.adopt(child, parent, root_type);
                            }
                        }
                    }
                    let made = self.make_cell_from(env, node, depth, (k, a, b), branches, &mut f.leaf_q, Some((&mut ord, &mut fresh)));
                    if !made && !pending {
                        self.counts.still += 1;
                    }
                }
                for &id in &f.leaf_q[f.extra..] {
                    self.nodes[id as usize].flying = true;
                }
                f.stage = Stage::Eval;
                q.expect.push_back(seq);
                let extra: Vec<&S> = f.leaf_q[..f.extra].iter().map(|&id| &self.nodes[id as usize].state).collect();
                let sent = io.send_eval(lane, &extra, &fresh);
                drop(extra);
                self.clock.turns += clock.elapsed().as_secs_f64() * 1e6;
                sent?;
                Ok(None)
            }
            Stage::Eval => {
                let clock = Instant::now();
                let got = io.recv_eval(lane);
                self.counts.lane_wait_us += clock.elapsed().as_secs_f64() * 1e6;
                let (values, exps) = got?;
                let f = q.flights.remove(at).expect("found above");
                if !f.leaf_q.is_empty() {
                    let clock = Instant::now();
                    self.take_leaves(&f.leaf_q, values)?;
                    self.clock.leaves += clock.elapsed().as_secs_f64() * 1e6;
                }
                let had_exp = !f.exp_q.is_empty();
                if had_exp {
                    self.install_expansions(&f.exp_q, exps)?;
                }
                Ok(Some(self.land(&f.paths, !f.leaf_q.is_empty(), had_exp, f.made_before)))
            }
        }
    }

    /// Every batch in flight let go (a fault): its pending cells unmade, its nodes' marks cleared
    /// and its descents released; nothing is backed up.
    pub fn lanes_abandon(&mut self, q: &mut Lanes) {
        for f in std::mem::take(&mut q.flights) {
            for &(node, _, _, k, a, b) in &f.asks {
                if let Some(e) = self.nodes[node as usize].exp.as_mut() {
                    if k < e.kn() && a < e.width[0] && b < e.width[1] {
                        let idx = e.at(k, a, b);
                        if e.cells[idx].chance == PENDING {
                            e.cells[idx].chance = 0;
                        }
                    }
                }
            }
            for &id in f.leaf_q.iter().chain(&f.exp_q) {
                let node = &mut self.nodes[id as usize];
                node.queued = false;
                node.flying = false;
            }
            for path in &f.paths {
                self.unselect(path);
            }
        }
        q.expect.clear();
        q.wait = false;
    }
}
