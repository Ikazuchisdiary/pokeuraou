//! M-SM: matrix-backed simultaneous-move MCTS with per-node full-information RM+ (Milestone 1A).
//!
//! A generic core over an environment (`Env`): the tree, the selection, the batched
//! evaluation, the Nash backup and the per-node RM+. `deepen.rs` reads a move's root with its
//! own Bayesian fill and LP and hangs this tree below it (`smmcts.rs`, the environment of real
//! positions); the tests (`tests.rs`) run it on synthetic games with exact leaves.
//!
//! **A node** is a simultaneous-move decision: `K` types (a Bayesian game whose column player
//! has `K` completions of weight `w_k`, the root's; `K = 1` below it), each side's actions
//! ranked by a prior, and the cells `[K][rows][cols]` of the widened actions. A cell's value is
//! in the node's orientation (side 0's for every node but a flipped root, whose rows are the
//! reading side's). A node first holds its leaf value; its second visit expands it (menus,
//! priors and first-play values: `Env::expand`), and from then its value is its average
//! strategies' value on its matrix (`x_bar' M y_bar`, Nash backup), once visited `n_min` times.
//!
//! **A cell** is resolved once (`Env::turn`): its branches, each a finished game's value or a
//! child node shared through the transposition table (a DAG: the cell's value is read from
//! its children's values, never from the path's samples). Every new child's leaf is evaluated
//! in the batch that made the cell, so the cell's first value is the turn's whole expectation;
//! later visits descend into the branch with the fewest visits for its weight (stratified).
//!
//! **Selection**: each side samples from `(1 - g) sigma + g e`, `sigma` RM+'s current
//! strategy, `e(a) ~ prior(a) sqrt(N) / (1 + N(a))`, `g = clamp(c / sqrt(N), floor, max)`; a
//! node of K types picks the type with the fewest visits for its weight.
//!
//! **Progressive widening**: side i's actions in play are `min(|A_i|, k0 + floor(c N^alpha))`,
//! in prior order; an action that enters starts its cells at their first-play values.
//!
//! **Batches**: `batch` descents each step, virtual visits steering them apart (the counts
//! rise at selection, the values only at backup), the cells they reach resolved together
//! (`Env::turns`: an environment may resolve them on several threads), the new leaves and the
//! new expansions each one request (`Env::leaves`, `Env::expand`), and the paths backed up in
//! order. A cell selected again in the batch that resolves it waits for the next batch. The
//! tree takes the batch's answers in the order it asked, so with a seed the read is the same
//! to the bit at any thread count.
//!
//! **Anchoring** (Milestone 1C, `Params::anchor`): an expansion's first-play values (the Q's)
//! are shifted by the node's leaf value less their own game's value (`Expansion::value`),
//! clamped to [0, 1]: the Q's matrix keeps its shape and takes the value net's level.
//!
//! **Information sets** (Milestone 3-A, `Params::info_set`, a root of K > 1 types): below the
//! root each node is still one type's position (the root type a descent picked travels down
//! with it), but the nodes whose positions are one public state (`Env::public_key`: the
//! reading side's state, the field and the other side's seen Pokemon, its unseen bench masked)
//! form an information set, and the reading side (`flip`: side 1) plays one strategy in all of
//! them. The set keeps that side's RM+ (`InfoSet`): its regret on each action is the posterior
//! mixture `sum_k p(k | h) M_k y_k` of its members' matrices against each type's own strategy,
//! `p(k | h)` the member's reach (the root's weight times the other side's average strategy and
//! the chance weight along each edge into it, floored at `REACH_FLOOR`). The other side keeps
//! one RM+ per member (per type), on its own menu. A member's value, the one its parent cells
//! read, is the shared strategy against its own type's: `x_bar' M_k y_bar_k`. The members'
//! menus of the reading side are put in the first expanded member's order (`Env::action_keys`;
//! an action a member's menu lacks is a refused cell); since Milestone 3-B a later member is
//! expanded with that member's reading-side menu (`Env::expand_in`), and the regret's posterior
//! is normalised over the members it reads. With K = 1 or `info_set` off no set is made and the
//! tree is the one without it, to the bit.
//!
//! **The aligned root** (Milestone 3-B, information sets on): a root descent draws the row from
//! the reading side's strategy and the column from the types' mixture `sum_k w_k y_k`, then up to
//! `is_align` types by their weight on that column (`Tree::root_draw`); the batch's next descents
//! take that cell for the later types, and in a set the first of them met, the later ones play
//! its reading-side action. The types so resolve and expand one public cell together.
//!
//! **Pipelining** (`pipe.rs`, `Tree::pipe_step`): a batch's front (descents, turns) while the
//! batch before it is with the server, its leaves and expansions read and sent around the next
//! batch's; `Tree::batch` is one batch at a time.
//!
//! **Lanes** (`lanes.rs`, `Tree::lanes_step`): up to `L` batches of the one tree in flight at
//! once, each batch's turns, replacements, leaves and expansions done off the tree's thread by a
//! `LaneIo` (two stages a batch: its turns, then its new leaves and its expansions), its cells
//! made and its paths backed up on the tree's thread in the order the batches were sent.
//!
//! **In-flight damping** (`Params::vloss`): a descent draws each side's action from its strategy
//! mixture with each action's weight divided by `1 + vloss * f(a)`, `f(a)` the descents in flight
//! (selected, not yet backed up) that drew it at that node. Both sides alike, and no value and
//! no regret moves: the matrix, its RM+ and its equilibrium are the undamped ones. 0: off, the
//! tree before it to the bit.
//!
//! **Layout**: this file holds the environment's interface (`Env`, `Params` and the types a
//! turn and an expansion pass); `exp.rs` a node's expansion and its RM+, `tree.rs` the tree,
//! its descents, batch and backup, `pipe.rs` two batches overlapped, `lanes.rs` several batches
//! in flight on lanes, `infoset.rs` the information sets, `util.rs` the counts, the generator
//! and the clock.

use serde_json::Value;

mod exp;
mod infoset;
mod lanes;
mod pipe;
mod tree;
mod util;
#[cfg(test)]
mod tests;

pub use exp::{Cell, Chance, Exp, Kid};
pub use infoset::InfoSet;
pub use lanes::{LaneIo, Lanes};
pub use pipe::Flight;
// `Tree::is_stats`'s type: no caller names it, but it stays `smnode::IsStats` as before the split.
#[allow(unused_imports)]
pub use infoset::IsStats;
pub use tree::{Node, Tree, ROOT};
pub use util::{Clock, Counts, Rng};

/// A fault (the server failed, ...): the read stops on it.
pub type Fault = Value;

/// How a cell's value is backed up. `Nash` is M-SM's (the children's values); `Sample` is
/// the plain running mean of the samples the path returned (the positive control the tests
/// use to show the Nash backup is what the convergence needs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backup {
    Nash,
    Sample,
}

#[derive(Clone, Debug)]
pub struct Params {
    /// Actions each side starts with at an expansion (`k_0`).
    pub k0: usize,
    /// Progressive widening: `k0 + floor(widen_c * N^widen_alpha)`.
    pub widen_c: f64,
    pub widen_alpha: f64,
    /// RM+ iterations on a node's matrix after each backup through it.
    pub rm_iters: usize,
    /// The average strategies weigh RM+ iteration t by t^avg_power (1: linear averaging; 2,
    /// the default, forgets the early iterations on a matrix still being revealed faster:
    /// 16 x 16 games with an adversarial prior, 160k descents, exploitability 0.00086 linear,
    /// 0.00023 quadratic).
    pub avg_power: f64,
    /// Exploration: `g = clamp(gamma_c / sqrt(N), gamma_floor, gamma_max)`.
    pub gamma_c: f64,
    pub gamma_max: f64,
    pub gamma_floor: f64,
    /// A node's value is its matrix's once it has this many visits (its leaf before).
    pub n_min: u64,
    /// Productive descents per batch (one that evaluates, expands or resolves something).
    pub batch: usize,
    /// Descents a batch may make at most, as a multiple of `batch`: a descent that stops on a
    /// decided node, a finished game or a refused cell only replays known values, and a batch
    /// tries again (exploration then reaches cells off the decided line) up to this many.
    pub attempts: usize,
    pub seed: u64,
    pub backup: Backup,
    /// A node whose average strategies play only visited cells with d(1 - d) below this is
    /// decided: no descent goes below it (0: off).
    pub decided: f64,
    /// No node is expanded this deep (the root is depth 0).
    pub max_depth: usize,
    /// No cell is resolved once the tree has this many nodes.
    pub max_nodes: usize,
    /// Shift an expansion's first-play values by its leaf less their game's value
    /// (`Expansion::value`), clamped to [0, 1].
    pub anchor: bool,
    /// Information sets below a root of K > 1 types (Milestone 3-A; off: every node below the
    /// root is one type's position read with full information, PIMC).
    pub info_set: bool,
    /// Information sets (Milestone 3-B): a root cell (i, j) drawn from the reading side's
    /// strategy and the types' mixture is descended by this many types at most, one after
    /// another in the batch (each later one of weight `w_k y_k(j)` at least `ALIGN_MIN` of the
    /// largest), so the types resolve and expand one public cell together.
    pub is_align: usize,
    /// Start a batch's expansions before its turns (`Env::expand_early`): the expander's request
    /// is on the card while the turns are resolved. The same tree to the bit either way.
    pub overlap: bool,
    /// One batch at a time (`Tree::batch`) without information sets: the batch's leaves sent on
    /// the second connection (`Env::leaves_send`) once its cells are made and read after its
    /// expansions, so the card scores them while the expansions are read and installed. The
    /// same requests, so the same tree to the bit.
    pub leaf_overlap: bool,
    /// With `leaf_overlap`: where the batch has post-faint replacements to score (`Env::finish`),
    /// the leaves its ready cells made are sent before them, and the others after. Only where
    /// `Env::leaves_alike` holds for both parts against the whole; else the early answer is
    /// dropped and the whole asked in one. The same tree to the bit either way.
    pub leaf_split: bool,
    /// A chance's stratified choice passes over its finished games, decided and dead children
    /// while a live one is left (a child that can still be evaluated, expanded or descended):
    /// in an endgame most descents otherwise stop on a branch whose value is known. Only with
    /// `Backup::Nash` and without information sets: the cell's value is the chance's weighted
    /// mean of its children's values (`Tree::chance_value`), which reads every child at its own
    /// probability whatever the visits, so skipping biases nothing. `Backup::Sample` averages
    /// the descents' samples (the skipped children's would drop out) and an information set's
    /// member reach is refreshed on its edge's descents, so both keep the plain choice. Off: the
    /// tree before it, to the bit.
    pub skip_done: bool,
    /// Adaptive `skip_done`: a chance passes over its finished children only where its live
    /// children's weight is at least this (0: any). So a rare live branch (a miss, a crit) does
    /// not take every descent from a line that is all but decided.
    pub skip_min_live: f64,
    /// Adaptive `skip_done`: and only while the batches' share of descents that stopped with
    /// nothing to evaluate (`Tree::still_rate`, a running mean) is at least this, or the root is
    /// an endgame (`Tree::endgame`, the environment's). 0: always.
    pub skip_min_still: f64,
    /// In-flight damping (the module's docs): 0, off.
    pub vloss: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            k0: 6,
            widen_c: 1.0,
            widen_alpha: 0.5,
            rm_iters: 2,
            avg_power: 2.0,
            gamma_c: 1.0,
            gamma_max: 0.4,
            gamma_floor: 0.02,
            n_min: 2,
            batch: 16,
            attempts: 4,
            seed: 0x5eed,
            backup: Backup::Nash,
            decided: 1e-6,
            max_depth: 64,
            // Keep the conservative 400k default (~4.3 GB) for counted-clock / parallel matches;
            // wall-clock reads scale up to 2M explicitly (`engine_deepen.sm_max_nodes`).
            max_nodes: 400_000,
            anchor: true,
            info_set: false,
            is_align: 4,
            overlap: true,
            leaf_overlap: true,
            leaf_split: false,
            skip_done: false,
            skip_min_live: 0.0,
            skip_min_still: 0.0,
            vloss: 0.0,
        }
    }
}

/// The least probability an edge's other-side action counts for in a member's reach
/// (information sets): a type whose average strategy never plays the action is still weighed,
/// far below the others, and a set no type reaches with weight reads its members alike.
pub const REACH_FLOOR: f64 = 1e-6;

/// A root cell's later types (`Params::is_align`) weigh at least this share of its likeliest.
pub const ALIGN_MIN: f64 = 0.1;

/// A turn's branch: a finished game's value (side 0's) or a state to read on.
pub enum Next<S> {
    Done(f64),
    State(S),
}

/// A cell's turn: its branches now (None: refused), or a token the batch finishes with the
/// other pending turns in one `Env::finish` (the real positions' post-faint replacement nodes,
/// scored in one request a round).
pub enum Turn<S, P> {
    Ready(Option<Vec<(f64, Next<S>)>>),
    Pending(P),
}

/// A turn's branches (weights summing to 1), or None where it is refused.
pub type Branches<S> = Option<Vec<(f64, Next<S>)>>;

/// What a node's second visit gives it.
pub struct Expansion<M> {
    pub menu: M,
    /// Actions of each side, in prior order (best first).
    pub n: [usize; 2],
    pub prior: [Vec<f64>; 2],
    /// First-play values of the first `first_dims` actions of each side, `[K][f0][f1]`, in
    /// the node's orientation; a cell outside them starts at the node's leaf value.
    pub first_dims: [usize; 2],
    pub first: Vec<f32>,
    /// The value of the game on the whole first-play matrix (the node's orientation; K = 1),
    /// which `Params::anchor` moves to the node's leaf. None: no anchoring.
    pub value: Option<f64>,
}

/// The first-play values `first` shifted by `leaf - value` and clamped to [0, 1] (`Params::
/// anchor`), and the shift. Antisymmetric: the mirror (`1 - first'`, `1 - leaf`, `1 - value`)
/// gives the mirror's values.
pub fn anchored(first: &mut [f32], leaf: f64, value: f64) -> f64 {
    let shift = leaf - value;
    for f in first.iter_mut() {
        *f = (*f as f64 + shift).clamp(0.0, 1.0) as f32;
    }
    shift
}

/// A cell's turn the batch asks for (`Env::turns`).
pub struct TurnAsk<'a, S, M> {
    pub state: &'a S,
    pub menu: &'a M,
    pub depth: usize,
    pub k: usize,
    pub a: usize,
    pub b: usize,
}

/// The environment the tree reads: states, their leaves, their menus and their turns.
pub trait Env {
    type State;
    type Menu;
    type Pending;
    /// A fast key of a state (the transposition table's; `same` settles a collision).
    fn key(&mut self, s: &Self::State) -> u64;
    fn same(&self, a: &Self::State, b: &Self::State) -> bool;
    /// Side 0's leaf values of `states`, one request.
    fn leaves(&mut self, states: &[&Self::State]) -> Result<Vec<f64>, Fault>;
    /// The expansions of `states`, one request; None: the state is read as a leaf for good.
    fn expand(&mut self, states: &[&Self::State]) -> Result<Vec<Option<Expansion<Self::Menu>>>, Fault>;
    /// The batch's cells' turns, answered in the order asked: each cell (k, a, b)'s at its
    /// state, its branches (weights summing to 1), None where it is refused (the cell keeps
    /// its first-play value), or a pending token.
    fn turns(
        &mut self,
        asks: &[TurnAsk<'_, Self::State, Self::Menu>],
    ) -> Result<Vec<Turn<Self::State, Self::Pending>>, Fault>;
    /// The batch's pending turns, in order, finished together.
    fn finish(&mut self, pending: Vec<Self::Pending>) -> Result<Vec<Branches<Self::State>>, Fault>;
    /// Pipelining (`Tree::pipe_step`): `turns`, or None with a request of theirs left with the
    /// server (only where `defer`), `turns_end` reading it and answering. The tree works on
    /// meanwhile without touching the asks' cells. Some: answered at once (the default).
    fn turns_begin(
        &mut self,
        asks: &[TurnAsk<'_, Self::State, Self::Menu>],
        _defer: bool,
    ) -> Result<Option<Vec<Turn<Self::State, Self::Pending>>>, Fault> {
        self.turns(asks).map(Some)
    }
    /// The answer to the last `turns_begin` that returned None.
    fn turns_end(&mut self) -> Result<Vec<Turn<Self::State, Self::Pending>>, Fault> {
        Err(serde_json::json!({ "fault": "no turns are in flight" }))
    }
    /// Pipelining: `finish`, or None with a request of theirs left with the server (only where
    /// `defer`), `finish_end` reading it and answering. Some: answered at once (the default).
    fn finish_begin(&mut self, pending: Vec<Self::Pending>, _defer: bool) -> Result<Option<Vec<Branches<Self::State>>>, Fault> {
        self.finish(pending).map(Some)
    }
    /// The answer to the last `finish_begin` that returned None.
    fn finish_end(&mut self) -> Result<Vec<Branches<Self::State>>, Fault> {
        Err(serde_json::json!({ "fault": "no pending turns are in flight" }))
    }

    /// Information sets: the mark of a state type `k` reached from a parent marked `parent`
    /// (the root's is `!0`): which of type k's hidden parts are still unseen. A part seen once
    /// on the path stays seen.
    fn reveal(&mut self, _k: usize, parent: u64, _s: &Self::State) -> u64 {
        parent
    }
    /// Information sets: the public state's key of a state of type `k` marked `mark`.
    fn public_key(&mut self, _k: usize, _mark: u64, s: &Self::State) -> u64 {
        self.key(s)
    }
    /// Information sets: whether two (state, type, mark) are one public state.
    fn public_same(&self, a: (&Self::State, usize, u64), b: (&Self::State, usize, u64)) -> bool {
        self.same(a.0, b.0)
    }
    /// Information sets: a key per action of side `side`'s first `n` in `menu` (equal keys: one
    /// action of the reading side in two members' menus).
    fn action_keys(&self, _menu: &Self::Menu, _side: usize, n: usize) -> Vec<u64> {
        (0..n as u64).collect()
    }
    /// Information sets (Milestone 3-B): `expand` with each state's reading side's menu given
    /// where `own` names a menu (its set's first expanded member's): that side's actions are
    /// those, in that order (one its legal pool lacks left out), the other side's its own.
    fn expand_in(
        &mut self,
        states: &[&Self::State],
        _own: &[Option<&Self::Menu>],
    ) -> Result<Vec<Option<Expansion<Self::Menu>>>, Fault> {
        self.expand(states)
    }
    /// `expand` of `states` started before the batch's turns (`Params::overlap`): the next
    /// `expand` of the same states, in the same order, finishes it and answers what `expand`
    /// alone would. False: nothing started (`expand` does all of it).
    fn expand_early(&mut self, _states: &[&Self::State]) -> Result<bool, Fault> {
        Ok(false)
    }
    /// The leaf values of the states the last `expand` was asked for, in its order (an expander
    /// that values its states as well may hold its values to them).
    fn expanded_leaves(&mut self, _leaves: &[f64]) {}
    /// Pipelining (`Tree::pipe_step`): `leaves` of `states` asked and left with the server,
    /// the next `leaves_receive` reading the answer; Some: answered at once (the default).
    fn leaves_send(&mut self, states: &[&Self::State]) -> Result<Option<Vec<f64>>, Fault> {
        self.leaves(states).map(Some)
    }
    /// The answer to the last `leaves_send` that returned None.
    fn leaves_receive(&mut self) -> Result<Vec<f64>, Fault> {
        Err(serde_json::json!({ "fault": "no leaves are in flight" }))
    }
    /// `Params::leaf_split`: whether `leaves` of `part` answers each of them as one request of
    /// `whole` leaves would (they among them). True: an answer depends on its state alone.
    fn leaves_alike(&self, _part: &[&Self::State], _whole: usize) -> bool {
        true
    }
    /// `Params::leaf_split`: a batch's leaves were asked in `extra` requests more than one,
    /// `dropped` of them asked again (the batch counts as one request of its leaves).
    fn leaves_joined(&mut self, _extra: u64, _dropped: usize) {}
    /// Lanes (`lanes.rs`): a child a lane made, taken in by the tree's thread before its cell is
    /// made; `parent` the cell's node's state, `root_type` the cell's type where that node is the
    /// root. (The real environment shares the parts the turn did not change with its parent.)
    fn adopt(&mut self, _child: &mut Self::State, _parent: &Self::State, _root_type: Option<usize>) {}
}
