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
}

impl Flight {
    /// The batch's descents (its simulations once landed).
    pub fn sims(&self) -> u64 {
        self.paths.len() as u64
    }
}

impl<S, M> Tree<S, M> {
    /// A batch's front: its descents and its cells' turns, its leaves and expansions not asked yet.
    fn front<E: Env<State = S, Menu = M>>(&mut self, env: &mut E) -> Result<Flight, Fault> {
        let mut leaf_q: Vec<u32> = Vec::new();
        let mut exp_q: Vec<u32> = Vec::new();
        let made_before = self.counts.cells_made;
        let mut asks: Vec<Ask> = Vec::new();
        let paths = self.select(&mut leaf_q, &mut exp_q, &mut asks)?;
        self.resolve(env, &asks, &mut leaf_q)?;
        Ok(Flight { paths, leaf_q, exp_q, made_before, values: None })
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
        if self.params.overlap && !self.is_on && !flight.exp_q.is_empty() {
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
        let mut next = self.front(env)?;
        let busy = match flying {
            None => {
                self.send_leaves(env, &mut next)?;
                self.send_expansions(env, &next)?;
                None
            }
            Some(mut landed) => {
                // The leaves' connection carries one request at a time, the expansions' too:
                // each is read before the next batch's is sent.
                self.read_leaves(env, &mut landed)?;
                self.send_leaves(env, &mut next)?;
                let had_exp = self.expand_flight(env, &mut landed)?;
                self.send_expansions(env, &next)?;
                Some(self.land(&landed.paths, !landed.leaf_q.is_empty(), had_exp, landed.made_before))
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
