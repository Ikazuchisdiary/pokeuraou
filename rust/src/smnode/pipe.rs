//! Pipelining (`smStart`'s `pipe: 2`): two batches overlapped, one in flight at the server while
//! the next is selected and resolved.
//!
//! A step is batch B's front (its descents, its cells' turns and their replacements: `Tree::
//! select`, `Tree::resolve`) while batch A's leaves and expansions are with the server, then A's
//! leaves read (`Env::leaves_receive`), B's sent (`Env::leaves_send`), A's expansions read
//! (`Tree::expand_all`), B's started (`Env::expand_early`), and A's paths backed up. So the
//! server answers A while the port works on B, and B while it backs A up and works on C; each
//! batch stays `batch` descents, one batch's backups behind the tree.
//!
//! **In flight**: A's leaf and expansion nodes are marked `flying` when their requests go out;
//! a descent of B that reaches one stops there with nothing to evaluate (`End::Still`, counted
//! in `pipe_waits`), as a descent stops on a cell its own batch is resolving. The marks are
//! cleared where the answers are installed (`take_leaves`, `expand_all`), so none outlives the
//! landing. The tree's other in-flight counts are its selections (`sel`, the action and type
//! counts, the branch counts): they count descents, not results, at any depth of pipelining,
//! and the backups count the results (`visits`, each cell's `n`).
//!
//! **The front's own requests**: B's mid-turn pauses (`Env::turns_begin`) and post-faint
//! replacements (`Env::finish_begin`) are asked on the first connection, and the front waits on
//! them. While one is with the server the port lands A instead (`Tree::window`): A's leaves read,
//! its expansions read and B's started, and (for the replacements) A's paths backed up; then the
//! answer is read and B's cells made, and B's leaves go out. This moves no value: the requests
//! are the same, and A's landing touches none of what making B's cells reads -- a backup can
//! widen a node, so a cell is found by its (k, a, b) (`make_cell`), and a leaf B's cells meet
//! is queued only if it has none, in flight or read (`queued` until it is read, a value after).
//! A's verdict (`land_busy`) still counts B's cells, as when B's front came first. Not with
//! information sets: a cell's reach reads the strategies A's backups move.
//!
//! One batch at a time (`pipe: 1`) is `Tree::batch`, untouched.

use super::tree::{Ask, Path};
use super::{Env, Fault, Tree};

/// A batch between its front and its landing.
pub struct Flight {
    paths: Vec<Path>,
    leaf_q: Vec<u32>,
    exp_q: Vec<u32>,
    made_before: u64,
    /// The leaves' values where the environment answered at once (`Env::leaves_send`).
    values: Option<Vec<f64>>,
    /// Its expansions started already (in a window of its front, `Tree::window`).
    exp_sent: bool,
}

/// The batch landing while the next one's front waits on the server (`Tree::window`): what of
/// its landing is done.
struct Landing {
    flight: Flight,
    read: bool,
    /// Its expansions read (whether it had any).
    expanded: Option<bool>,
    backed: bool,
}

impl Flight {
    /// The batch's descents (its simulations once landed).
    pub fn sims(&self) -> u64 {
        self.paths.len() as u64
    }
}

impl<S, M> Tree<S, M> {
    /// A batch's front: its descents and its cells' turns, its leaves not asked yet. Where its
    /// turns wait on the server, the batch `landing` lands meanwhile (`window`).
    fn front<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, landing: &mut Option<Landing>) -> Result<Flight, Fault> {
        let mut leaf_q: Vec<u32> = Vec::new();
        let exp_q: Vec<u32> = Vec::new();
        let made_before = self.counts.cells_made;
        let mut asks: Vec<Ask> = Vec::new();
        let mut next = Flight { paths: Vec::new(), leaf_q: Vec::new(), exp_q, made_before, values: None, exp_sent: false };
        next.paths = self.select(&mut leaf_q, &mut next.exp_q, &mut asks)?;
        if asks.is_empty() {
            next.leaf_q = leaf_q;
            return Ok(next);
        }
        let defer = landing.is_some() && !self.is_on;
        let clock = std::time::Instant::now();
        let mut away = 0.0f64;
        let got = {
            let list = self.turn_asks(&asks);
            env.turns_begin(&list, defer)?
        };
        let got = match got {
            Some(got) => got,
            None => {
                away += self.window(env, landing, &mut next, false)?;
                env.turns_end()?
            }
        };
        let pend = self.take_turns(env, &asks, got, &mut leaf_q)?;
        if !pend.is_empty() {
            type Place = (u32, usize, usize, (usize, usize, usize));
            let (places, tokens): (Vec<Place>, Vec<E::Pending>) =
                pend.into_iter().map(|(at, idx, depth, cell, token)| ((at, idx, depth, cell), token)).unzip();
            let done = match env.finish_begin(tokens, defer)? {
                Some(done) => done,
                None => {
                    away += self.window(env, landing, &mut next, true)?;
                    env.finish_end()?
                }
            };
            self.take_pending(env, places, done, &mut leaf_q)?;
        }
        self.clock.turns += (clock.elapsed().as_secs_f64() * 1e6 - away).max(0.0);
        next.leaf_q = leaf_q;
        Ok(next)
    }

    /// While the next batch's turns wait on the server: the landing batch's leaves read, its
    /// expansions read and the next batch's started, and with `backup` its paths backed up
    /// (what is not done yet). The microseconds it took (counted in its own clocks).
    fn window<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        landing: &mut Option<Landing>,
        next: &mut Flight,
        backup: bool,
    ) -> Result<f64, Fault> {
        let Some(l) = landing.as_mut() else { return Ok(0.0) };
        let clock = std::time::Instant::now();
        if !l.read {
            self.read_leaves(env, &mut l.flight)?;
            l.read = true;
        }
        if l.expanded.is_none() {
            l.expanded = Some(self.expand_flight(env, &mut l.flight)?);
            self.send_expansions(env, next)?;
            next.exp_sent = true;
        }
        if backup && !l.backed {
            self.land_paths(&l.flight.paths);
            l.backed = true;
        }
        Ok(clock.elapsed().as_secs_f64() * 1e6)
    }

    /// The batch's leaves sent and its leaf and expansion nodes marked in flight.
    fn send_leaves<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, flight: &mut Flight) -> Result<(), Fault> {
        for &id in flight.leaf_q.iter().chain(&flight.exp_q) {
            self.nodes[id as usize].flying = true;
        }
        if flight.leaf_q.is_empty() {
            return Ok(());
        }
        let clock = std::time::Instant::now();
        let states: Vec<&S> = flight.leaf_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
        flight.values = env.leaves_send(&states)?;
        self.clock.leaves += clock.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// The batch's leaves read and installed.
    fn read_leaves<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, flight: &mut Flight) -> Result<(), Fault> {
        if flight.leaf_q.is_empty() {
            return Ok(());
        }
        let clock = std::time::Instant::now();
        let values = match flight.values.take() {
            Some(values) => values,
            None => env.leaves_receive()?,
        };
        self.take_leaves(&flight.leaf_q, values)?;
        self.clock.leaves += clock.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// The batch's expansions started, where one batch at a time would start them.
    fn send_expansions<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, flight: &Flight) -> Result<(), Fault> {
        if self.params.overlap && !self.is_on && !flight.exp_sent && !flight.exp_q.is_empty() {
            self.expand_start(env, &flight.exp_q)?;
        }
        Ok(())
    }

    /// A landing batch's expansions read and installed: whether it had any.
    fn expand_flight<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, flight: &mut Flight) -> Result<bool, Fault> {
        let exp_q = std::mem::take(&mut flight.exp_q);
        let had_exp = !exp_q.is_empty();
        if had_exp {
            self.expand_all(env, exp_q)?;
        }
        Ok(had_exp)
    }

    /// One pipelined step: the next batch's front while `flying` is with the server, then
    /// `flying` landed around the next batch's requests. Returns the next batch, in flight, and
    /// whether the landed one did anything (None: none was in flight).
    pub fn pipe_step<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, flying: Option<Flight>) -> Result<(Flight, Option<bool>), Fault> {
        let mut landing = flying.map(|flight| Landing { flight, read: false, expanded: None, backed: false });
        let mut next = self.front(env, &mut landing)?;
        let busy = match landing {
            None => {
                self.send_leaves(env, &mut next)?;
                self.send_expansions(env, &next)?;
                None
            }
            Some(mut l) => {
                // The leaves' connection carries one request at a time, the expansions' too:
                // each is read before the next batch's is sent. What a window of the front did
                // is not done again.
                if !l.read {
                    self.read_leaves(env, &mut l.flight)?;
                }
                self.send_leaves(env, &mut next)?;
                let had_exp = match l.expanded {
                    Some(had_exp) => had_exp,
                    None => {
                        let had_exp = self.expand_flight(env, &mut l.flight)?;
                        self.send_expansions(env, &next)?;
                        had_exp
                    }
                };
                if !l.backed {
                    self.land_paths(&l.flight.paths);
                }
                Some(self.land_busy(!l.flight.leaf_q.is_empty(), had_exp, l.flight.made_before))
            }
        };
        Ok((next, busy))
    }

    /// The batch in flight landed with nothing after it: whether it did anything.
    pub fn pipe_drain<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, mut flight: Flight) -> Result<bool, Fault> {
        self.read_leaves(env, &mut flight)?;
        let had_exp = self.expand_flight(env, &mut flight)?;
        Ok(self.land(&flight.paths, !flight.leaf_q.is_empty(), had_exp, flight.made_before))
    }
}
