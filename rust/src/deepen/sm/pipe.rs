//! Pipelining (`"pipe": 2`): `smRun`'s batches two at a time (`smnode::Tree::pipe_step`).
//!
//! A batch's leaves go out on the leaf server's second connection (`served::begin_pipe`, the
//! top of its block) and its vp expansions on the vp server's connection as before
//! (`Env::expand_early`); while they are answered the next batch is selected and its turns
//! resolved, their mid-turn and post-faint replacements asked on the first connection (below
//! them in the block). Each request is read before the next of its kind is sent, so each
//! connection carries one request at a time.
//!
//! The batch in flight lands before a run stops (the budget, the slice, the steps, a decided
//! root, an exhausted tree): an `smRun` leaves nothing in flight. Its simulations count towards
//! `sims` as soon as it is in flight, so a budget of simulations runs the batches one at a time
//! would. The swap oracle reads the root with the batch in flight (its cells count once backed
//! up); a widening that moves the root's cells lands it first. A fault closes the second
//! connection and reads the vp request off, so the next read starts clean.

use super::*;

/// What a pipelined run holds between its steps: the batch in flight, its leaves' request and
/// its expansions' (the vp prior's, started early).
#[derive(Default)]
pub(super) struct InFlight {
    flight: Option<smnode::Flight>,
    leaf: Option<LeafFlight>,
    early: Option<EarlyVp>,
}

/// The tree and its environment of real positions, out of one `Sm`.
pub(super) fn split<'a, 'r>(
    read: &'a mut Read,
    reg: &'a Reg,
    encoder: &'a crate::encode::Encoder<'r>,
    sm: &'a mut Sm,
    early: Option<EarlyVp>,
    pipe_leaf: &'a mut Option<LeafFlight>,
) -> (&'a mut Tree<Position, Menu>, Real<'a, 'r>) {
    let env = Real {
        reg,
        encoder,
        read,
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
        early,
        vp_values: Vec::new(),
        vp_check: &mut sm.vp_check,
        pipe_leaf,
        turning: None,
        finishing: None,
    };
    (&mut sm.tree, env)
}

impl Read {
    /// `sm_run` with two batches overlapped.
    pub(super) fn sm_run_pipe(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        sm: &mut Sm,
        limits: (Option<u64>, Option<u64>, Option<f64>, Option<u64>),
    ) -> Result<&'static str, Value> {
        let started = Instant::now();
        // A root-parallel tree's run keeps its batch in flight between rounds (`rootpar.rs`);
        // one tree's read starts and ends with none.
        let mut held = sm.kept.take().unwrap_or_default();
        let keep = sm.keep_flight;
        let got = self.sm_pipe_loop(reg, encoder, sm, limits, started, &mut held).and_then(|why| {
            if !keep {
                if let Some(flight) = held.flight.take() {
                    let busy = self.sm_land(reg, encoder, sm, &mut held, flight)?;
                    self.sm_idle(sm, busy);
                }
                // Nothing in flight now: an answer in is installed before the slice's LP.
                self.sm_async_end(reg, sm)?;
            }
            Ok(why)
        });
        if got.is_err() {
            abandon(sm, held);
            return got;
        }
        if keep {
            sm.kept = Some(held);
        }
        self.sm_sync(sm);
        self.elapsed += started.elapsed();
        got
    }

    /// The pipelined batches until a stop: why it stopped, the last batch still in flight.
    fn sm_pipe_loop(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        sm: &mut Sm,
        limits: (Option<u64>, Option<u64>, Option<f64>, Option<u64>),
        started: Instant,
        held: &mut InFlight,
    ) -> Result<&'static str, Value> {
        let (cells, sims, ms, steps) = limits;
        let mut taken = 0u64;
        loop {
            let flying = held.flight.as_ref().map_or(0, |f| f.sims());
            if self.exhausted {
                return Ok("exhausted");
            }
            if cells.is_some_and(|c| self.spent >= c) || sims.is_some_and(|s| sm.tree.counts.sims + flying >= s) {
                return Ok("budget");
            }
            if ms.is_some_and(|t| started.elapsed().as_secs_f64() * 1e3 >= t) {
                return Ok("slice");
            }
            if steps.is_some_and(|s| taken >= s) {
                return Ok("steps");
            }
            if self.root_decided() {
                self.decided = true;
                self.exhausted = true;
                return Ok("decided");
            }
            // The batches begun: the oracle runs where one batch at a time would run it.
            let begun = sm.tree.counts.batches + held.flight.is_some() as u64;
            if sm.async_orc.is_some() {
                // A widening installed: the batch in flight is backed up on the cells it
                // descended first, as below.
                self.sm_async_turn(reg, sm, begun, false, &mut |read, sm| {
                    if let Some(flight) = held.flight.take() {
                        let busy = read.sm_land(reg, encoder, sm, held, flight)?;
                        read.sm_idle(sm, busy);
                    }
                    Ok(())
                })?;
            } else if self.oracle.is_some() && sm.oracle_due(begun % sm.oracle_every == 0) {
                let clock = Instant::now();
                self.sm_sync(sm);
                let (own, other) = (self.root.own.clone(), self.root.other.clone());
                self.probe(reg, encoder)?;
                let widened = self.widen(reg, encoder)?;
                if widened {
                    // The root's cells move: the batch in flight is backed up on the cells it
                    // descended first.
                    if let Some(flight) = held.flight.take() {
                        let busy = self.sm_land(reg, encoder, sm, held, flight)?;
                        self.sm_idle(sm, busy);
                    }
                    self.sm_remap(reg, sm, &own, &other)?;
                }
                sm.phases.oracle += clock.elapsed().as_secs_f64() * 1e6;
            }
            taken += 1;
            self.steps += 1;
            let (next, busy) = {
                let (tree, mut env) = split(self, reg, encoder, sm, held.early.take(), &mut held.leaf);
                let got = tree.pipe_step(&mut env, held.flight.take());
                if got.is_ok() {
                    held.early = env.early.take();
                }
                got?
            };
            held.flight = Some(next);
            if let Some(busy) = busy {
                self.sm_idle(sm, busy);
            }
        }
    }

    /// The batch in flight landed: whether it did anything.
    fn sm_land(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        sm: &mut Sm,
        held: &mut InFlight,
        flight: smnode::Flight,
    ) -> Result<bool, Value> {
        let (tree, mut env) = split(self, reg, encoder, sm, held.early.take(), &mut held.leaf);
        let got = tree.pipe_drain(&mut env, flight);
        if got.is_ok() {
            held.early = env.early.take();
        }
        got
    }

    /// Root-parallel M-SM: the batch a tree kept in flight between rounds landed (none: nothing
    /// to do). A fault leaves nothing in flight.
    pub(super) fn sm_land_kept(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, sm: &mut Sm) -> Result<(), Value> {
        let Some(mut held) = sm.kept.take() else {
            return Ok(());
        };
        if let Some(flight) = held.flight.take() {
            match self.sm_land(reg, encoder, sm, &mut held, flight) {
                Ok(busy) => self.sm_idle(sm, busy),
                Err(fault) => {
                    abandon(sm, held);
                    return Err(fault);
                }
            }
        }
        Ok(())
    }

    /// A landed batch's work counted: 32 idle batches in a row exhaust the tree.
    pub(super) fn sm_idle(&mut self, sm: &mut Sm, busy: bool) {
        if busy {
            sm.idle_run = 0;
        } else {
            sm.idle_run += 1;
            if sm.idle_run >= 32 {
                self.exhausted = true;
            }
        }
    }
}

/// What a run left in flight let go: the leaves' connection closed (its answer is never read)
/// and the vp request's answer read off, so the next request starts clean.
pub(super) fn abandon(sm: &mut Sm, mut held: InFlight) {
    if held.leaf.take().is_some() {
        crate::served::abandon_pipe(&sm.leaf_server);
    }
    if let (Some(early), Some(vp)) = (held.early.take(), sm.vp.as_ref()) {
        let mut stats = early.stats;
        let _ = crate::qmenus::vp_receive(&vp.server, &early.preps, early.pending, &mut stats);
    }
}

impl Sm {
    /// The simulations of the batch a root-parallel tree keeps in flight between rounds.
    pub(super) fn kept_sims(&self) -> u64 {
        self.kept.as_ref().and_then(|h| h.flight.as_ref()).map_or(0, |f| f.sims())
    }
}
