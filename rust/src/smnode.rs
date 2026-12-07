//! M-SM: matrix-backed simultaneous-move MCTS with per-node full-information RM+ (Milestone 1A).
//!
//! A generic core over an environment (`Env`): the tree, the selection, the batched
//! evaluation, the Nash backup and the per-node RM+. `deepen.rs` reads a move's root with its
//! own Bayesian fill and LP and hangs this tree below it (`smmcts.rs`, the environment of real
//! positions); the tests below run it on synthetic games with exact leaves.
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

use serde_json::Value;
use std::collections::HashMap;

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
}

#[derive(Clone, Copy)]
pub enum Kid {
    Done(f64),
    Node(u32),
}

pub struct Chance {
    pub kids: Vec<(f64, Kid, u32)>,
    /// The cell it is: (node, k, a, b) (information sets read an edge's reach from it; node
    /// `NONE`: a root cell `Tree::remap_root` dropped).
    pub from: (u32, u32, u32, u32),
}

#[derive(Clone, Copy)]
pub struct Cell {
    pub v: f64,
    /// Backups through the cell.
    pub n: u32,
    /// 0: not resolved; else the chance's index + 1.
    pub chance: u32,
    pub refused: bool,
    /// `Backup::Sample`'s sum of the samples.
    pub sum: f64,
}

pub struct Exp<M> {
    pub menu: M,
    pub w: Vec<f64>,
    pub flip: bool,
    pub n: [usize; 2],
    pub prior: [Vec<f64>; 2],
    pub width: [usize; 2],
    first_dims: [usize; 2],
    first: Vec<f32>,
    /// `[K][width0][width1]`.
    pub cells: Vec<Cell>,
    /// Selections of each action (virtual visits included).
    act: [Vec<u32>; 2],
    /// Selections of each type.
    types: Vec<u64>,
    r0: Vec<f64>,
    s0: Vec<f64>,
    pub x: Vec<f64>,
    r1: Vec<Vec<f64>>,
    s1: Vec<Vec<f64>>,
    pub y: Vec<Vec<f64>>,
    t: f64,
    pub decided: bool,
    /// Whether the node's width may grow (not the root's: its menus are the read's).
    widens: bool,
    /// An information set's member: the reading side's action `i` (the set's order) is its
    /// menu's `own_map[i]` (`NONE`: not in its menu, a refused cell). None: not a member.
    own_map: Option<Vec<u32>>,
    /// Information sets, the root: each type's selections of each column (its exploration's
    /// counts; empty elsewhere).
    tact: Vec<Vec<u32>>,
    /// Phase C-1, the root of a CTS read: `col_avail[k][b]` whether type k's own menu holds
    /// column b (its strategy, regrets and draws are on those columns only; the others' cells
    /// are refused). None: every type plays every column.
    col_avail: Option<Vec<Vec<bool>>>,
}

impl<M> Exp<M> {
    fn kn(&self) -> usize {
        self.w.len()
    }

    /// Whether type k plays column b (`col_avail`).
    #[inline]
    fn col_ok(&self, k: usize, b: usize) -> bool {
        self.col_avail.as_ref().is_none_or(|a| a.get(k).and_then(|r| r.get(b)).copied().unwrap_or(false))
    }

    /// Type k's uniform strategy over the columns it plays.
    fn col_uniform(&self, k: usize, w1: usize) -> Vec<f64> {
        match &self.col_avail {
            None => vec![1.0 / w1 as f64; w1],
            Some(a) => {
                let on = (0..w1).filter(|&b| a[k].get(b).copied().unwrap_or(false)).count().max(1);
                (0..w1).map(|b| if a[k].get(b).copied().unwrap_or(false) { 1.0 / on as f64 } else { 0.0 }).collect()
            }
        }
    }

    #[inline]
    fn at(&self, k: usize, a: usize, b: usize) -> usize {
        (k * self.width[0] + a) * self.width[1] + b
    }

    pub fn cell(&self, k: usize, a: usize, b: usize) -> &Cell {
        &self.cells[self.at(k, a, b)]
    }

    fn first_value(&self, k: usize, a: usize, b: usize, leaf: f64) -> f64 {
        let [f0, f1] = self.first_dims;
        if a < f0 && b < f1 {
            let f = self.first[(k * f0 + a) * f1 + b];
            // A member's action its own menu lacks (`own_map`) has no first-play value.
            if f.is_nan() && self.own_map.is_some() {
                leaf
            } else {
                f as f64
            }
        } else {
            leaf
        }
    }

    /// Whether cell (a, b) is an action a member's menu lacks (`own_map`; side `own` reads).
    fn unmapped(&self, own: usize, a: usize, b: usize) -> bool {
        match &self.own_map {
            None => false,
            Some(map) => map.get(if own == 0 { a } else { b }).is_none_or(|i| *i == NONE),
        }
    }

    /// The menus' indices of cell (a, b): a member's reading side through `own_map`.
    pub fn menu_index(&self, own: usize, a: usize, b: usize) -> (usize, usize) {
        match &self.own_map {
            None => (a, b),
            Some(map) => {
                if own == 0 {
                    (map[a] as usize, b)
                } else {
                    (a, map[b] as usize)
                }
            }
        }
    }

    /// The average strategies (the RM+ sums normalised; the current ones before any).
    pub fn avg_x(&self) -> Vec<f64> {
        normalised(&self.s0).unwrap_or_else(|| self.x.clone())
    }

    pub fn avg_y(&self, k: usize) -> Vec<f64> {
        normalised(&self.s1[k]).unwrap_or_else(|| self.y[k].clone())
    }

    /// `sum_k w_k x' M_k y_k`.
    pub fn value_of(&self, x: &[f64], ys: &[Vec<f64>]) -> f64 {
        let (w0, w1) = (self.width[0], self.width[1]);
        let mut total = 0.0;
        for k in 0..self.kn() {
            let mut v = 0.0;
            for (a, xa) in x.iter().enumerate().take(w0) {
                if *xa == 0.0 {
                    continue;
                }
                let row = &self.cells[self.at(k, a, 0)..self.at(k, a, 0) + w1];
                let mut r = 0.0;
                for (c, yb) in row.iter().zip(&ys[k]) {
                    r += c.v * yb;
                }
                v += xa * r;
            }
            total += self.w[k] * v;
        }
        total
    }

    pub fn avg_value(&self) -> f64 {
        let x = self.avg_x();
        let ys: Vec<Vec<f64>> = (0..self.kn()).map(|k| self.avg_y(k)).collect();
        self.value_of(&x, &ys)
    }

    /// Full-information RM+ (alternating; iteration t weighs t^power in the averages) on the
    /// matrix as it stands.
    fn rm_plus(&mut self, iters: usize, power: f64) {
        let (w0, w1, kn) = (self.width[0], self.width[1], self.kn());
        let mut u_row = vec![0.0; w0];
        let mut u_col = vec![0.0; w1];
        for _ in 0..iters {
            self.t += 1.0;
            u_row.iter_mut().for_each(|u| *u = 0.0);
            for k in 0..kn {
                let wk = self.w[k];
                for (a, u) in u_row.iter_mut().enumerate() {
                    let base = (k * w0 + a) * w1;
                    let mut r = 0.0;
                    for b in 0..w1 {
                        r += self.cells[base + b].v * self.y[k][b];
                    }
                    *u += wk * r;
                }
            }
            let v: f64 = u_row.iter().zip(&self.x).map(|(u, x)| u * x).sum();
            for (r, u) in self.r0.iter_mut().zip(&u_row) {
                *r = (*r + u - v).max(0.0);
            }
            self.x = normalised(&self.r0).unwrap_or_else(|| vec![1.0 / w0 as f64; w0]);
            for k in 0..kn {
                u_col.iter_mut().for_each(|u| *u = 0.0);
                for a in 0..w0 {
                    let xa = self.x[a];
                    if xa == 0.0 {
                        continue;
                    }
                    let base = (k * w0 + a) * w1;
                    for (b, u) in u_col.iter_mut().enumerate() {
                        *u += xa * self.cells[base + b].v;
                    }
                }
                let vk: f64 = u_col.iter().zip(&self.y[k]).map(|(u, y)| u * y).sum();
                for (r, u) in self.r1[k].iter_mut().zip(&u_col) {
                    *r = (*r + vk - u).max(0.0);
                }
                if let Some(avail) = &self.col_avail {
                    for (r, on) in self.r1[k].iter_mut().zip(&avail[k]) {
                        if !on {
                            *r = 0.0;
                        }
                    }
                }
                self.y[k] = normalised(&self.r1[k]).unwrap_or_else(|| self.col_uniform(k, w1));
            }
            let t = if power == 1.0 { self.t } else if power == 2.0 { self.t * self.t } else { self.t.powf(power) };
            for (s, x) in self.s0.iter_mut().zip(&self.x) {
                *s += t * x;
            }
            for k in 0..kn {
                for (s, y) in self.s1[k].iter_mut().zip(&self.y[k]) {
                    *s += t * y;
                }
            }
        }
    }

    /// Grow the widths to `want` (each at most `n`), the new cells at their first-play values
    /// (a member's unmapped actions' refused; `own`: the reading side, information sets).
    fn widen_to(&mut self, want: [usize; 2], leaf: f64) {
        self.widen_own(want, leaf, 0);
    }

    fn widen_own(&mut self, want: [usize; 2], leaf: f64, own: usize) {
        let want = [want[0].min(self.n[0]).max(self.width[0]), want[1].min(self.n[1]).max(self.width[1])];
        if want == self.width {
            return;
        }
        let (o0, o1, kn) = (self.width[0], self.width[1], self.kn());
        let mut cells = Vec::with_capacity(kn * want[0] * want[1]);
        for k in 0..kn {
            for a in 0..want[0] {
                for b in 0..want[1] {
                    if a < o0 && b < o1 {
                        cells.push(self.cells[(k * o0 + a) * o1 + b]);
                    } else {
                        let v = self.first_value(k, a, b, leaf);
                        let refused = self.unmapped(own, a, b);
                        cells.push(Cell { v, n: 0, chance: 0, refused, sum: 0.0 });
                    }
                }
            }
        }
        self.cells = cells;
        self.width = want;
        for v in [&mut self.r0, &mut self.s0, &mut self.x] {
            v.resize(want[0], 0.0);
        }
        self.act[0].resize(want[0], 0);
        self.act[1].resize(want[1], 0);
        for t in self.tact.iter_mut() {
            t.resize(want[1], 0);
        }
        for k in 0..kn {
            for v in [&mut self.r1[k], &mut self.s1[k], &mut self.y[k]] {
                v.resize(want[1], 0.0);
            }
        }
        // The current strategies stay distributions (a new action's regret is 0).
        if self.x.iter().sum::<f64>() <= 0.0 {
            self.x = vec![1.0 / want[0] as f64; want[0]];
        }
        for k in 0..kn {
            if self.y[k].iter().sum::<f64>() <= 0.0 {
                self.y[k] = vec![1.0 / want[1] as f64; want[1]];
            }
        }
    }
}

fn normalised(v: &[f64]) -> Option<Vec<f64>> {
    let total: f64 = v.iter().sum();
    if total > 0.0 && total.is_finite() {
        Some(v.iter().map(|x| x / total).collect())
    } else {
        None
    }
}

pub struct Node<S, M> {
    pub state: S,
    /// The transposition table's key.
    #[allow(dead_code)]
    pub key: u64,
    /// Side 0's leaf value (NaN until evaluated).
    pub leaf: f64,
    /// Backups through the node, its own leaf's evaluation the first.
    pub visits: u64,
    /// Selections at the node (virtual visits included).
    sel: u64,
    pub depth: usize,
    pub exp: Option<Box<Exp<M>>>,
    /// Read as a leaf for good (no expansion).
    pub dead: bool,
    /// Its leaf or its expansion is asked in the batch under way.
    queued: bool,
    /// The value its parents read (the leaf's before `n_min` visits of an expanded node).
    pub value: f64,
    /// Information sets: the root type the node's position is one of, its mark
    /// (`Env::reveal`), its set (`NONE`: none) and its index among the set's members.
    pub ty: u32,
    pub mark: u64,
    pub set: u32,
    pub member: u32,
}

/// An information set's state (Milestone 3-A): its members (nodes, one per type that reached
/// it), their reaches, and the reading side's shared menu order and RM+.
pub struct InfoSet {
    pub members: Vec<u32>,
    /// Each member's reach (`p(k | h)` up to a factor), the sum of its in-edges' flows, each
    /// edge a (chance, branch) of a parent's cell (`Tree::refresh_reach`).
    pub reach: Vec<f64>,
    inflow: Vec<Vec<((u32, u32), f64)>>,
    /// The reading side's actions in the set's order (`Env::action_keys` of the first member
    /// expanded; empty until then), their prior, and the width in play.
    keys: Vec<u64>,
    /// The member whose menu gives the order (`NONE` until one is expanded): the later members
    /// are expanded with its reading side's menu (`Env::expand_in`).
    menu_from: u32,
    prior: Vec<f64>,
    pub width: usize,
    act: Vec<u32>,
    r: Vec<f64>,
    s: Vec<f64>,
    pub x: Vec<f64>,
    t: f64,
    sel: u64,
    /// Backups through the members.
    pub visits: u64,
}

impl InfoSet {
    /// The shared average strategy (the current one before any).
    #[cfg(test)]
    pub fn avg_x(&self) -> Vec<f64> {
        normalised(&self.s).unwrap_or_else(|| self.x.clone())
    }

    /// The members' posterior `p(k | h)` (their reaches normalised; alike where none is
    /// positive).
    #[cfg(test)]
    pub fn posterior(&self) -> Vec<f64> {
        normalised(&self.reach).unwrap_or_else(|| vec![1.0 / self.reach.len().max(1) as f64; self.reach.len()])
    }
}

/// The information sets' counts (the snapshot's `is*`).
#[derive(Clone, Default, Debug)]
pub struct IsStats {
    pub sets: u64,
    pub members: u64,
    /// Sets of two members or more each visited (a leaf evaluated at least), the members'
    /// visits in them, and sets of two members or more expanded.
    pub shared: u64,
    pub shared_visits: u64,
    pub shared_expanded: u64,
    /// The members' visits less each set's most visited member's (the visits the set's other
    /// types spend in it), and the same of the sets of depth 1 and of depth 2 at most, with
    /// those sets' visits.
    pub minority_visits: u64,
    pub depth1_minority: u64,
    pub depth1_visits: u64,
    pub depth2_minority: u64,
    pub depth2_visits: u64,
}

/// What a descent's cell gave (`Tree::take_cell`).
enum Taken {
    Stop(End),
    Next(u32),
}

/// Where a descent stopped.
#[derive(Clone, Copy, PartialEq, Eq)]
enum End {
    /// A node whose leaf the batch evaluates (new, or queued by another descent).
    Leaf(u32),
    /// A node the batch expands.
    Expand(u32),
    /// A cell the batch resolved (its new children's leaves evaluated in the batch).
    Made,
    /// Nothing to evaluate: a finished game, a refused cell, a decided or dead node.
    Still,
}

#[derive(Clone, Copy)]
struct Step {
    node: u32,
    k: u32,
    a: u32,
    b: u32,
    /// The branch descended (u32::MAX: none, the cell was made or is refused).
    branch: u32,
}

struct Path {
    steps: Vec<Step>,
    end: End,
}

/// What the tree did (the snapshot's counts).
#[derive(Clone, Default, Debug)]
pub struct Counts {
    pub sims: u64,
    pub batches: u64,
    pub leaf_evals: u64,
    pub expansions: u64,
    pub cells_made: u64,
    pub refused_cells: u64,
    pub tt_hits: u64,
    pub depth_sum: u64,
    pub max_depth: usize,
    /// Descents by the depth they stopped at.
    pub depth_hist: Vec<u64>,
    /// Batches that evaluated, expanded and made nothing.
    pub idle_batches: u64,
    /// Descents that stopped with nothing to evaluate (included in `sims`).
    pub still: u64,
    pub leaf_requests: u64,
    pub expand_requests: u64,
    /// Expansions anchored (`Params::anchor`), their shifts' sum and absolute sum, the
    /// first-play values they moved, and those the clamp held short of the shift (a value
    /// already at 0 or 1 included).
    pub anchored: u64,
    pub anchor_sum: f64,
    pub anchor_abs: f64,
    pub anchor_values: u64,
    pub anchor_clamped: u64,
    /// Cells selected again in the batch resolving them (they wait for the next one).
    pub waits: u64,
    /// Information sets: the set's reading-side actions a member's menu lacks, over the members
    /// expanded (each a refused column or row of the member).
    pub is_unmapped: u64,
    /// Batches whose expansions were started before their turns (`Params::overlap`).
    pub overlapped: u64,
}

impl Counts {
    pub fn median_depth(&self) -> usize {
        let total: u64 = self.depth_hist.iter().sum();
        if total == 0 {
            return 0;
        }
        let mut seen = 0;
        for (d, n) in self.depth_hist.iter().enumerate() {
            seen += n;
            if 2 * seen >= total {
                return d;
            }
        }
        0
    }
}

/// splitmix64: a seeded generator, the same on every machine.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The phases a batch spends its time in (microseconds; `Env` adds its own).
#[derive(Clone, Copy, Default, Debug)]
pub struct Clock {
    /// Descents, turns excluded.
    pub select: f64,
    /// `Env::turns`, `Env::finish` and making the cells.
    pub turns: f64,
    /// `Env::leaves`.
    pub leaves: f64,
    /// `Env::expand`.
    pub expand: f64,
    /// Backups and RM+.
    pub backup: f64,
}

pub struct Tree<S, M> {
    pub params: Params,
    pub nodes: Vec<Node<S, M>>,
    pub chances: Vec<Chance>,
    table: HashMap<u64, Vec<u32>>,
    rng: Rng,
    pub counts: Counts,
    pub clock: Clock,
    /// Information sets (Milestone 3-A): on where `Params::info_set` and the root has K > 1
    /// types; the reading side (the root's rows: side 1 where `flip`); the sets and their
    /// table by public key.
    pub is_on: bool,
    pub own_side: usize,
    pub sets: Vec<InfoSet>,
    set_table: HashMap<u64, Vec<u32>>,
    /// Information sets: the root cells (k, i, j) the batch's next descents take (a drawn
    /// cell's later types, last first), and the reading side's actions the descents of that
    /// cell took, by set (the later types play the same in a set the first met).
    plan: Vec<(u32, u32, u32)>,
    group: Vec<(u32, u32)>,
}

pub const ROOT: u32 = 0;
const NONE: u32 = u32::MAX;
/// A cell whose turn the batch finishes (`Turn::Pending`).
const PENDING: u32 = u32::MAX;

impl<S, M> Tree<S, M> {
    /// A tree whose root is `state`, expanded with `exp` over types weighted `w` (`flip`:
    /// the root's values are side 1's, `1 - v` of side 0's). The root's widths are its whole
    /// menus and do not grow.
    pub fn new(params: Params, state: S, key: u64, leaf: f64, exp: Expansion<M>, w: Vec<f64>, flip: bool) -> Tree<S, M> {
        let rng = Rng::new(params.seed);
        let leaf = if leaf.is_nan() { 0.5 } else { leaf };
        let is_on = params.info_set && w.len() > 1;
        let mut tree = Tree {
            params,
            nodes: Vec::new(),
            chances: Vec::new(),
            table: HashMap::new(),
            rng,
            counts: Counts::default(),
            clock: Clock::default(),
            is_on,
            own_side: flip as usize,
            sets: Vec::new(),
            set_table: HashMap::new(),
            plan: Vec::new(),
            group: Vec::new(),
        };
        tree.nodes.push(Node {
            state,
            key,
            leaf,
            visits: 1,
            sel: 0,
            depth: 0,
            exp: None,
            dead: false,
            queued: false,
            value: leaf,
            ty: 0,
            mark: !0,
            set: NONE,
            member: NONE,
        });
        let width = exp.n;
        tree.install(ROOT, exp, w, flip, width, false);
        if tree.is_on {
            let e = tree.nodes[ROOT as usize].exp.as_mut().expect("an expanded root");
            e.tact = vec![vec![0; e.width[1]]; e.kn()];
        }
        tree
    }

    fn install(&mut self, at: u32, exp: Expansion<M>, w: Vec<f64>, flip: bool, width: [usize; 2], widens: bool) {
        self.install_with(at, exp, w, flip, width, widens, None);
    }

    /// `install`; a member's (`own_map`: information sets) with its unmapped cells refused and
    /// no RM+ of its own (its set's runs).
    #[allow(clippy::too_many_arguments)]
    fn install_with(
        &mut self,
        at: u32,
        mut exp: Expansion<M>,
        w: Vec<f64>,
        flip: bool,
        width: [usize; 2],
        widens: bool,
        own_map: Option<Vec<u32>>,
    ) {
        let own = self.own_side;
        let node = &mut self.nodes[at as usize];
        let leaf = if node.leaf.is_nan() { 0.5 } else { node.leaf };
        let leaf_own = if flip { 1.0 - leaf } else { leaf };
        let kn = w.len();
        if self.params.anchor && !node.leaf.is_nan() && !exp.first.is_empty() {
            if let Some(value) = exp.value.filter(|v| v.is_finite()) {
                let before: Vec<f32> = exp.first.clone();
                let shift = anchored(&mut exp.first, leaf_own, value);
                let c = &mut self.counts;
                c.anchored += 1;
                c.anchor_sum += shift;
                c.anchor_abs += shift.abs();
                c.anchor_values += exp.first.len() as u64;
                c.anchor_clamped += before
                    .iter()
                    .zip(&exp.first)
                    .filter(|(b, a)| ((**b as f64) + shift - (**a as f64)).abs() > 1e-6)
                    .count() as u64;
            }
        }
        let width = [width[0].min(exp.n[0]).max(1), width[1].min(exp.n[1]).max(1)];
        let mut e = Exp {
            menu: exp.menu,
            w,
            flip,
            n: exp.n,
            prior: exp.prior,
            width,
            first_dims: exp.first_dims,
            first: exp.first,
            cells: Vec::new(),
            act: [vec![0; width[0]], vec![0; width[1]]],
            types: vec![0; kn],
            r0: vec![0.0; width[0]],
            s0: vec![0.0; width[0]],
            x: vec![1.0 / width[0] as f64; width[0]],
            r1: vec![vec![0.0; width[1]]; kn],
            s1: vec![vec![0.0; width[1]]; kn],
            y: vec![vec![1.0 / width[1] as f64; width[1]]; kn],
            t: 0.0,
            decided: false,
            widens,
            own_map,
            tact: Vec::new(),
            col_avail: None,
        };
        let member = e.own_map.is_some();
        let mut cells = Vec::with_capacity(kn * width[0] * width[1]);
        for k in 0..kn {
            for a in 0..width[0] {
                for b in 0..width[1] {
                    let refused = e.unmapped(own, a, b);
                    let v = if refused { leaf_own } else { e.first_value(k, a, b, leaf_own) };
                    cells.push(Cell { v, n: 0, chance: 0, refused, sum: 0.0 });
                }
            }
        }
        e.cells = cells;
        if !member {
            let iters = self.params.rm_iters.max(1);
            e.rm_plus(iters, self.params.avg_power);
        }
        node.exp = Some(Box::new(e));
        if !member {
            self.refresh_value(at);
        }
    }

    /// Information sets: member `at`'s expansion, its reading side put in its set's order (the
    /// first member expanded gives the order and the prior), installed at the set's width, and
    /// the set's RM+ run with it.
    fn install_member<E: Env<State = S, Menu = M>>(&mut self, env: &E, at: u32, mut exp: Expansion<M>) {
        let own = self.own_side;
        let opp = 1 - own;
        let sid = self.nodes[at as usize].set as usize;
        let keys = env.action_keys(&exp.menu, own, exp.n[own]);
        let k0 = self.params.k0;
        if self.sets[sid].keys.is_empty() && keys.is_empty() {
            // No reading-side action to give the set its order: read as a leaf for good.
            self.nodes[at as usize].dead = true;
            return;
        }
        let map: Vec<u32> = {
            let set = &mut self.sets[sid];
            if set.keys.is_empty() {
                let n = exp.n[own];
                set.keys = keys;
                set.menu_from = at;
                set.prior = exp.prior[own].clone();
                set.width = k0.min(n).max(1);
                let w = set.width;
                set.act = vec![0; w];
                set.r = vec![0.0; w];
                set.s = vec![0.0; w];
                set.x = vec![1.0 / w as f64; w];
                (0..n as u32).collect()
            } else {
                // Each of the member's actions stands for one of the set's at most (a key two of
                // its actions share maps the first of them, then the second).
                let mut mine: HashMap<u64, Vec<u32>> = HashMap::new();
                for (i, k) in keys.iter().enumerate().rev() {
                    mine.entry(*k).or_default().push(i as u32);
                }
                let map: Vec<u32> = set.keys.iter().map(|k| mine.get_mut(k).and_then(|l| l.pop()).unwrap_or(NONE)).collect();
                self.counts.is_unmapped += map.iter().filter(|i| **i == NONE).count() as u64;
                map
            }
        };
        let set = &self.sets[sid];
        let n_own = set.keys.len();
        // The reading side in the set's order: its prior the set's, its first-play values moved
        // to the set's indices (NaN where the member's menu lacks the action).
        let [f0, f1] = exp.first_dims;
        if f0 > 0 && f1 > 0 {
            let dims = if own == 0 { [n_own, f1] } else { [f0, n_own] };
            let mut first = vec![f32::NAN; dims[0] * dims[1]];
            for i in 0..n_own {
                let src = map[i];
                if src == NONE || src as usize >= exp.first_dims[own] {
                    continue;
                }
                let src = src as usize;
                for j in 0..exp.first_dims[opp] {
                    let (to, from) = if own == 0 { (i * dims[1] + j, src * f1 + j) } else { (j * dims[1] + i, j * f1 + src) };
                    first[to] = exp.first[from];
                }
            }
            exp.first = first;
            exp.first_dims = dims;
        }
        exp.n[own] = n_own;
        exp.prior[own] = set.prior.clone();
        let mut width = [k0.min(exp.n[0]), k0.min(exp.n[1])];
        width[own] = set.width.min(n_own);
        self.install_with(at, exp, vec![1.0], false, width, true, Some(map));
        self.is_update(sid as u32, self.params.rm_iters.max(1));
        for m in self.sets[sid].members.clone() {
            self.refresh_value(m);
        }
    }

    /// The root's menus changed (the swap oracle, a widening): the new cell (k, i, j) is old
    /// cell (k, rows_from[i], cols_from[j]) where both are Some, else a fresh cell at
    /// `first[(k * m + i) * n + j]` (the root's orientation). RM+ starts again from the kept
    /// cells.
    pub fn remap_root(&mut self, rows_from: &[Option<usize>], cols_from: &[Option<usize>], first: Vec<f32>) {
        let iters = self.params.rm_iters.max(1);
        let power = self.params.avg_power;
        let node = &mut self.nodes[ROOT as usize];
        let e = node.exp.as_mut().expect("an expanded root");
        let (m, n, kn) = (rows_from.len(), cols_from.len(), e.kn());
        // A dropped cell's chance hangs nowhere (its edges carry no reach); a kept one's is
        // placed again below.
        for c in &e.cells {
            if c.chance > 0 && c.chance != PENDING {
                self.chances[(c.chance - 1) as usize].from.0 = NONE;
            }
        }
        let mut cells = Vec::with_capacity(kn * m * n);
        for k in 0..kn {
            for (i, ri) in rows_from.iter().enumerate() {
                for (j, cj) in cols_from.iter().enumerate() {
                    match (ri, cj) {
                        (Some(a), Some(b)) => {
                            let c = *e.cell(k, *a, *b);
                            // A kept cell's chance hangs at its new place.
                            if c.chance > 0 && c.chance != PENDING {
                                self.chances[(c.chance - 1) as usize].from = (ROOT, k as u32, i as u32, j as u32);
                            }
                            cells.push(c)
                        }
                        _ => cells.push(Cell { v: first[(k * m + i) * n + j] as f64, n: 0, chance: 0, refused: false, sum: 0.0 }),
                    }
                }
            }
        }
        let act0: Vec<u32> = rows_from.iter().map(|r| r.map_or(0, |a| e.act[0][a])).collect();
        let act1: Vec<u32> = cols_from.iter().map(|c| c.map_or(0, |b| e.act[1][b])).collect();
        for t in e.tact.iter_mut() {
            *t = cols_from.iter().map(|c| c.map_or(0, |b| t[b])).collect();
        }
        e.cells = cells;
        e.n = [m, n];
        e.width = [m, n];
        e.first_dims = [m, n];
        e.first = first;
        e.prior = [vec![1.0 / m as f64; m], vec![1.0 / n as f64; n]];
        e.act = [act0, act1];
        e.r0 = vec![0.0; m];
        e.s0 = vec![0.0; m];
        e.x = vec![1.0 / m as f64; m];
        e.r1 = vec![vec![0.0; n]; kn];
        e.s1 = vec![vec![0.0; n]; kn];
        e.y = vec![vec![1.0 / n as f64; n]; kn];
        e.t = 0.0;
        e.rm_plus(iters, power);
    }

    pub fn root(&self) -> &Exp<M> {
        self.nodes[ROOT as usize].exp.as_ref().expect("an expanded root")
    }

    /// Phase C-1, a CTS root: type k plays only the columns `avail[k]` marks (its world's own
    /// menu; a Bayesian game whose types have menus of their own). The other cells are refused
    /// (never drawn, never resolved, weightless in every type's strategy), and RM+ starts again
    /// on the masked game. Called on a new tree, before its first batch.
    pub fn mask_root_columns(&mut self, avail: Vec<Vec<bool>>) {
        let iters = self.params.rm_iters.max(1);
        let power = self.params.avg_power;
        let e = self.nodes[ROOT as usize].exp.as_mut().expect("an expanded root");
        let (w0, w1, kn) = (e.width[0], e.width[1], e.kn());
        assert!(avail.len() == kn && avail.iter().all(|a| a.len() == w1), "a column mask per type, the root's width");
        assert!(avail.iter().all(|a| a.iter().any(|on| *on)), "every type plays a column");
        for (k, a) in avail.iter().enumerate() {
            for i in 0..w0 {
                for (b, on) in a.iter().enumerate() {
                    if !on {
                        let idx = e.at(k, i, b);
                        e.cells[idx].refused = true;
                    }
                }
            }
        }
        e.col_avail = Some(avail);
        e.r0 = vec![0.0; w0];
        e.s0 = vec![0.0; w0];
        e.x = vec![1.0 / w0 as f64; w0];
        e.r1 = vec![vec![0.0; w1]; kn];
        e.s1 = vec![vec![0.0; w1]; kn];
        e.y = (0..kn).map(|k| e.col_uniform(k, w1)).collect();
        e.t = 0.0;
        e.rm_plus(iters, power);
        self.refresh_value(ROOT);
    }

    /// A node's value as its parents read it (side 0's for a node below the root).
    fn refresh_value(&mut self, at: u32) {
        let n_min = self.params.n_min;
        let decided = self.params.decided;
        let node = &mut self.nodes[at as usize];
        node.value = match &mut node.exp {
            Some(e) if node.visits >= n_min || at == ROOT => {
                let v = e.avg_value();
                if decided > 0.0 && at != ROOT {
                    e.decided = decided_at(e, decided);
                }
                if e.flip {
                    1.0 - v
                } else {
                    v
                }
            }
            _ => node.leaf,
        };
    }

    /// Information sets: `iters` RM+ iterations of set `sid`. The reading side's regret on
    /// action i is `sum_k p(k | h) (M_k y_k)_i` over the expanded members (its own orientation:
    /// `1 - v` where it is side 1), each member's other side regrets against the shared current
    /// strategy, and the averages weigh iteration t by t^avg_power. Every expanded member's
    /// reading side is first widened to the set's width; its strategies are the set's after.
    fn is_update(&mut self, sid: u32, iters: usize) {
        let own = self.own_side;
        let power = self.params.avg_power;
        self.refresh_reach(sid);
        let sid = sid as usize;
        let width = self.sets[sid].width;
        let reach = &self.sets[sid].reach;
        let mut members: Vec<(u32, f64)> = Vec::new();
        for (i, &m) in self.sets[sid].members.iter().enumerate() {
            let node = &mut self.nodes[m as usize];
            let leaf = if node.leaf.is_nan() { 0.5 } else { node.leaf };
            let Some(e) = node.exp.as_mut() else { continue };
            if e.width[own] < width {
                let mut want = e.width;
                want[own] = width;
                e.widen_own(want, leaf, own);
            }
            members.push((m, reach[i]));
        }
        if members.is_empty() {
            return;
        }
        // CFR counterfactual reach: weight each expanded member by its unnormalised reach
        // pi_{-i}(h) so iterations with higher opponent+chance reach carry proportional weight
        // (fall back to uniform only when no expanded member carries positive reach).
        let total: f64 = members.iter().map(|(_, p)| p).sum();
        if !(total > 0.0 && total.is_finite()) {
            let even = 1.0 / members.len() as f64;
            for (_, p) in members.iter_mut() {
                *p = even;
            }
        }
        let set = &mut self.sets[sid];
        let (mut x, mut r, mut s) = (std::mem::take(&mut set.x), std::mem::take(&mut set.r), std::mem::take(&mut set.s));
        let mut t = set.t;
        let mut u = vec![0.0; width];
        for _ in 0..iters {
            t += 1.0;
            u.iter_mut().for_each(|v| *v = 0.0);
            for &(m, p) in &members {
                let e = self.nodes[m as usize].exp.as_ref().expect("expanded");
                let (w0, w1) = (e.width[0], e.width[1]);
                if own == 0 {
                    for (a, ua) in u.iter_mut().enumerate() {
                        let base = a * w1;
                        let mut acc = 0.0;
                        for b in 0..w1 {
                            acc += e.cells[base + b].v * e.y[0][b];
                        }
                        *ua += p * acc;
                    }
                } else {
                    for (b, ub) in u.iter_mut().enumerate() {
                        let mut acc = 0.0;
                        for a in 0..w0 {
                            acc += e.x[a] * e.cells[a * w1 + b].v;
                        }
                        *ub += p * (1.0 - acc);
                    }
                }
            }
            let v: f64 = u.iter().zip(&x).map(|(u, x)| u * x).sum();
            for (r, u) in r.iter_mut().zip(&u) {
                *r = (*r + u - v).max(0.0);
            }
            x = normalised(&r).unwrap_or_else(|| vec![1.0 / width as f64; width]);
            let tw = if power == 1.0 { t } else if power == 2.0 { t * t } else { t.powf(power) };
            for (s, x) in s.iter_mut().zip(&x) {
                *s += tw * x;
            }
            for &(m, _) in &members {
                let e = self.nodes[m as usize].exp.as_mut().expect("expanded");
                let (w0, w1) = (e.width[0], e.width[1]);
                if own == 0 {
                    // The other side is the columns, minimising side 0's value.
                    let mut col = vec![0.0; w1];
                    for (a, xa) in x.iter().enumerate() {
                        if *xa == 0.0 {
                            continue;
                        }
                        let base = a * w1;
                        for (b, c) in col.iter_mut().enumerate() {
                            *c += xa * e.cells[base + b].v;
                        }
                    }
                    let vk: f64 = col.iter().zip(&e.y[0]).map(|(c, y)| c * y).sum();
                    for (r, c) in e.r1[0].iter_mut().zip(&col) {
                        *r = (*r + vk - c).max(0.0);
                    }
                    e.y[0] = normalised(&e.r1[0]).unwrap_or_else(|| vec![1.0 / w1 as f64; w1]);
                    for (s, y) in e.s1[0].iter_mut().zip(&e.y[0]) {
                        *s += tw * y;
                    }
                } else {
                    // The other side is the rows, maximising side 0's value.
                    let mut row = vec![0.0; w0];
                    for (a, ra) in row.iter_mut().enumerate() {
                        let base = a * w1;
                        let mut acc = 0.0;
                        for (b, xb) in x.iter().enumerate() {
                            acc += e.cells[base + b].v * xb;
                        }
                        *ra = acc;
                    }
                    let va: f64 = row.iter().zip(&e.x).map(|(r, x)| r * x).sum();
                    for (r, u) in e.r0.iter_mut().zip(&row) {
                        *r = (*r + u - va).max(0.0);
                    }
                    e.x = normalised(&e.r0).unwrap_or_else(|| vec![1.0 / w0 as f64; w0]);
                    for (s, x) in e.s0.iter_mut().zip(&e.x) {
                        *s += tw * x;
                    }
                }
            }
        }
        // The members' reading side plays the set's strategies.
        for &(m, _) in &members {
            let e = self.nodes[m as usize].exp.as_mut().expect("expanded");
            if own == 0 {
                e.x.clone_from(&x);
                e.s0.clone_from(&s);
            } else {
                e.y[0].clone_from(&x);
                e.s1[0].clone_from(&s);
            }
        }
        let set = &mut self.sets[sid];
        set.x = x;
        set.r = r;
        set.s = s;
        set.t = t;
    }

    /// Information sets: grow set `sid`'s width to `want` (at most its actions).
    fn is_widen(&mut self, sid: u32, want: usize) {
        let set = &mut self.sets[sid as usize];
        let want = want.min(set.keys.len()).max(set.width);
        if want == set.width {
            return;
        }
        set.width = want;
        set.act.resize(want, 0);
        set.r.resize(want, 0.0);
        set.s.resize(want, 0.0);
        set.x.resize(want, 0.0);
        if set.x.iter().sum::<f64>() <= 0.0 {
            set.x = vec![1.0 / want as f64; want];
        }
    }

    /// Information sets: the reach an edge from node `at`'s cell (k, a, b) carries for its type,
    /// before the branch's weight: the parent's (the root's weight w_k; a member's reach) times
    /// the other side's current probability of its action there (floored, `REACH_FLOOR`), as
    /// counterfactual reach in CFR uses the current iteration's strategy rather than the average.
    fn reach_in(&self, at: u32, k: usize, a: usize, b: usize) -> f64 {
        let node = &self.nodes[at as usize];
        let e = node.exp.as_ref().expect("expanded");
        let prob = |cur: &[f64], i: usize| -> f64 { cur.get(i).copied().unwrap_or(0.0).max(REACH_FLOOR) };
        if at == ROOT {
            e.w[k] * prob(&e.y[k], b)
        } else {
            let reach = if node.set == NONE { 1.0 } else { self.sets[node.set as usize].reach[node.member as usize] };
            let p = if self.own_side == 0 { prob(&e.y[0], b) } else { prob(&e.x, a) };
            reach * p
        }
    }

    /// Information sets: every member of set `sid`'s in-edges read again at today's strategies
    /// (an edge a type rarely takes would otherwise keep the flow of its last pass).
    fn refresh_reach(&mut self, sid: u32) {
        let sid = sid as usize;
        for i in 0..self.sets[sid].members.len() {
            let mut total = 0.0;
            for j in 0..self.sets[sid].inflow[i].len() {
                let (chance, branch) = self.sets[sid].inflow[i][j].0;
                let c = &self.chances[chance as usize];
                let (at, k, a, b) = c.from;
                let flow = if at == NONE { 0.0 } else { self.reach_in(at, k as usize, a as usize, b as usize) * c.kids[branch as usize].0 };
                self.sets[sid].inflow[i][j].1 = flow;
                total += flow;
            }
            self.sets[sid].reach[i] = total;
        }
    }

    /// Information sets: member `c`'s in-edge `edge` (chance, branch) carries `flow`; its reach
    /// is their sum.
    fn set_inflow(&mut self, c: u32, edge: (u32, u32), flow: f64) {
        let node = &self.nodes[c as usize];
        if node.set == NONE {
            return;
        }
        let set = &mut self.sets[node.set as usize];
        let list = &mut set.inflow[node.member as usize];
        match list.iter_mut().find(|(e, _)| *e == edge) {
            Some(entry) => entry.1 = flow,
            None => list.push((edge, flow)),
        }
        set.reach[node.member as usize] = list.iter().map(|(_, f)| f).sum();
    }

    /// The information sets' counts.
    pub fn is_stats(&self) -> IsStats {
        let mut out = IsStats { sets: self.sets.len() as u64, ..IsStats::default() };
        for set in &self.sets {
            out.members += set.members.len() as u64;
            let visited = set.members.iter().filter(|m| self.nodes[**m as usize].visits > 0).count();
            let expanded = set.members.iter().filter(|m| self.nodes[**m as usize].exp.is_some()).count();
            if visited >= 2 {
                out.shared += 1;
                out.shared_visits += set.members.iter().map(|m| self.nodes[*m as usize].visits).sum::<u64>();
            }
            if expanded >= 2 {
                out.shared_expanded += 1;
            }
            let visits: Vec<u64> = set.members.iter().map(|m| self.nodes[*m as usize].visits).collect();
            let all: u64 = visits.iter().sum();
            let minority = all - visits.iter().copied().max().unwrap_or(0);
            out.minority_visits += minority;
            let depth = set.members.iter().map(|m| self.nodes[*m as usize].depth).min().unwrap_or(0);
            if depth <= 1 {
                out.depth1_minority += minority;
                out.depth1_visits += all;
            }
            if depth <= 2 {
                out.depth2_minority += minority;
                out.depth2_visits += all;
            }
        }
        out
    }

    fn kid_value(&self, kid: Kid) -> f64 {
        match kid {
            Kid::Done(v) => v,
            Kid::Node(c) => self.nodes[c as usize].value,
        }
    }

    /// The node `state` stands for: the one the table holds, or a new one (its leaf to be
    /// evaluated).
    ///
    /// Information sets: the node is also its type `ty`'s and its mark's (`Env::reveal` of the
    /// parent's `parent_mark`), and a new one joins the set of its public state (or makes one).
    fn intern<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        state: S,
        depth: usize,
        ty: usize,
        parent_mark: u64,
    ) -> (u32, bool) {
        let mark = if self.is_on { env.reveal(ty, parent_mark, &state) } else { !0 };
        let mut key = env.key(&state);
        if self.is_on {
            key ^= mark.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17);
        }
        if let Some(list) = self.table.get(&key) {
            for &id in list {
                let node = &self.nodes[id as usize];
                if (!self.is_on || node.mark == mark) && env.same(&node.state, &state) {
                    self.counts.tt_hits += 1;
                    return (id, false);
                }
            }
        }
        let id = self.nodes.len() as u32;
        let (mut set, mut member) = (NONE, NONE);
        if self.is_on {
            let public = env.public_key(ty, mark, &state);
            let found = self.set_table.get(&public).and_then(|list| {
                list.iter().copied().find(|&sid| {
                    let rep = &self.nodes[self.sets[sid as usize].members[0] as usize];
                    env.public_same((&rep.state, rep.ty as usize, rep.mark), (&state, ty, mark))
                })
            });
            let sid = match found {
                Some(sid) => sid,
                None => {
                    let sid = self.sets.len() as u32;
                    self.sets.push(InfoSet {
                        members: Vec::new(),
                        reach: Vec::new(),
                        inflow: Vec::new(),
                        keys: Vec::new(),
                        menu_from: NONE,
                        prior: Vec::new(),
                        width: 0,
                        act: Vec::new(),
                        r: Vec::new(),
                        s: Vec::new(),
                        x: Vec::new(),
                        t: 0.0,
                        sel: 0,
                        visits: 0,
                    });
                    self.set_table.entry(public).or_default().push(sid);
                    sid
                }
            };
            let s = &mut self.sets[sid as usize];
            member = s.members.len() as u32;
            s.members.push(id);
            s.reach.push(0.0);
            s.inflow.push(Vec::new());
            set = sid;
        }
        self.nodes.push(Node {
            state,
            key,
            leaf: f64::NAN,
            visits: 0,
            sel: 0,
            depth,
            exp: None,
            dead: false,
            queued: false,
            value: f64::NAN,
            ty: ty as u32,
            mark,
            set,
            member,
        });
        self.table.entry(key).or_default().push(id);
        (id, true)
    }

    /// Samples an index of `x`'s `(1 - g) x + g e` mixture.
    fn sample(rng: &mut Rng, x: &[f64], prior: &[f64], act: &[u32], n: f64, gamma: f64) -> usize {
        Self::sample_masked(rng, x, prior, act, n, gamma, None)
    }

    /// `sample` over the indices `mask` allows (all: None); `x` is 0 off them.
    fn sample_masked(rng: &mut Rng, x: &[f64], prior: &[f64], act: &[u32], n: f64, gamma: f64, mask: Option<&[bool]>) -> usize {
        let w = x.len();
        let root = n.max(1.0).sqrt();
        let mut e = vec![0.0; w];
        let mut total = 0.0;
        for a in 0..w {
            if mask.is_some_and(|m| !m.get(a).copied().unwrap_or(false)) {
                continue;
            }
            let p = prior.get(a).copied().unwrap_or(0.0).max(1e-6);
            e[a] = p * root / (1.0 + act[a] as f64);
            total += e[a];
        }
        let u = rng.unit();
        let mut acc = 0.0;
        let mut last = 0;
        for a in 0..w {
            let p = (1.0 - gamma) * x[a] + gamma * e[a] / total;
            if p > 0.0 {
                last = a;
            }
            acc += p;
            if u < acc {
                return a;
            }
        }
        last
    }

    /// One descent from the root: the selections it made (counted at once: virtual visits)
    /// and where it stopped.
    fn descend(
        &mut self,
        leaf_q: &mut Vec<u32>,
        exp_q: &mut Vec<u32>,
        asks: &mut Vec<(u32, usize, usize, usize, usize, usize)>,
    ) -> Result<Path, Fault> {
        let mut at = ROOT;
        let mut steps: Vec<Step> = Vec::new();
        let p = self.params.clone();
        let end = loop {
            let node = &mut self.nodes[at as usize];
            if node.leaf.is_nan() {
                if !node.queued {
                    node.queued = true;
                    leaf_q.push(at);
                }
                break End::Leaf(at);
            }
            if node.dead {
                break End::Still;
            }
            let depth = node.depth;
            let Some(e) = node.exp.as_mut() else {
                if depth >= p.max_depth {
                    break End::Still;
                }
                if !node.queued {
                    node.queued = true;
                    exp_q.push(at);
                }
                break End::Expand(at);
            };
            if e.decided {
                break End::Still;
            }
            node.sel += 1;
            let big_n = node.sel as f64;
            let gamma = (p.gamma_c / big_n.sqrt()).clamp(p.gamma_floor, p.gamma_max);
            if at == ROOT && self.is_on {
                // Information sets (Milestone 3-B): the root cell the batch's plan holds, or one
                // drawn for several types (`Params::is_align`).
                let (k, a, b) = match self.plan.pop() {
                    Some((k, a, b)) => (k as usize, a as usize, b as usize),
                    None => {
                        self.group.clear();
                        let picked = Self::root_draw(&mut self.rng, e, big_n, gamma, p.is_align);
                        let (a, b) = (picked.1, picked.2);
                        for &k in picked.0[1..].iter().rev() {
                            self.plan.push((k as u32, a as u32, b as u32));
                        }
                        (picked.0[0], a, b)
                    }
                };
                e.types[k] += 1;
                if let Some(t) = e.tact.get_mut(k).and_then(|t| t.get_mut(b)) {
                    *t += 1;
                }
                e.act[0][a] += 1;
                e.act[1][b] += 1;
                let idx = e.at(k, a, b);
                let cell = e.cells[idx];
                let mut step = Step { node: at, k: k as u32, a: a as u32, b: b as u32, branch: NONE };
                match self.take_cell(at, idx, cell, depth, (k, a, b), &mut step, asks) {
                    Taken::Stop(end) => {
                        steps.push(step);
                        break end;
                    }
                    Taken::Next(c) => {
                        steps.push(step);
                        at = c;
                        continue;
                    }
                }
            }
            // The type: the fewest selections for its weight.
            let k = if e.kn() == 1 {
                0
            } else {
                let mut best = 0;
                let mut low = f64::INFINITY;
                for (k, (n, w)) in e.types.iter().zip(&e.w).enumerate() {
                    if *w <= 0.0 {
                        continue;
                    }
                    let r = *n as f64 / w;
                    if r < low {
                        low = r;
                        best = k;
                    }
                }
                best
            };
            e.types[k] += 1;
            let (a, b) = if node.set == NONE {
                let a = Self::sample(&mut self.rng, &e.x, &e.prior[0], &e.act[0], big_n, gamma);
                let b = match &e.col_avail {
                    None => Self::sample(&mut self.rng, &e.y[k], &e.prior[1], &e.act[1], big_n, gamma),
                    Some(avail) => Self::sample_masked(&mut self.rng, &e.y[k], &e.prior[1], &e.act[1], big_n, gamma, Some(&avail[k])),
                };
                (a, b)
            } else {
                // A member: the reading side samples its set's strategy (the set's counts and
                // prior), the other side its type's own.
                let set = &mut self.sets[node.set as usize];
                set.sel += 1;
                let set_n = set.sel as f64;
                let g = (p.gamma_c / set_n.sqrt()).clamp(p.gamma_floor, p.gamma_max);
                // A root cell's later types play the action its first played in this set.
                let mine = match self.group.iter().find(|(s, m)| *s == node.set && (*m as usize) < set.width) {
                    Some(&(_, m)) => m as usize,
                    None => {
                        let m = Self::sample(&mut self.rng, &set.x, &set.prior, &set.act, set_n, g);
                        if self.is_on {
                            self.group.push((node.set, m as u32));
                        }
                        m
                    }
                };
                set.act[mine] += 1;
                if self.own_side == 0 {
                    (mine, Self::sample(&mut self.rng, &e.y[0], &e.prior[1], &e.act[1], big_n, gamma))
                } else {
                    (Self::sample(&mut self.rng, &e.x, &e.prior[0], &e.act[0], big_n, gamma), mine)
                }
            };
            e.act[0][a] += 1;
            e.act[1][b] += 1;
            let idx = e.at(k, a, b);
            let cell = e.cells[idx];
            let mut step = Step { node: at, k: k as u32, a: a as u32, b: b as u32, branch: NONE };
            let taken = self.take_cell(at, idx, cell, depth, (k, a, b), &mut step, asks);
            steps.push(step);
            match taken {
                Taken::Stop(end) => break end,
                Taken::Next(c) => at = c,
            }
        };
        Ok(Path { steps, end })
    }

    /// A descent's cell (k, a, b) of node `at` (index `idx`, as it stood): where the descent
    /// stops, or the child it goes on to (its branch noted in `step`).
    #[allow(clippy::too_many_arguments)]
    fn take_cell(
        &mut self,
        at: u32,
        idx: usize,
        cell: Cell,
        depth: usize,
        (k, a, b): (usize, usize, usize),
        step: &mut Step,
        asks: &mut Vec<(u32, usize, usize, usize, usize, usize)>,
    ) -> Taken {
        if cell.refused || cell.chance == PENDING {
            if cell.chance == PENDING {
                self.counts.waits += 1;
            }
            return Taken::Stop(End::Still);
        }
        if cell.chance == 0 {
            if self.nodes.len() >= self.params.max_nodes {
                return Taken::Stop(End::Still);
            }
            // Resolved with the batch's others (`Env::turns`); until then it is pending.
            self.nodes[at as usize].exp.as_mut().expect("expanded").cells[idx].chance = PENDING;
            asks.push((at, idx, depth, k, a, b));
            return Taken::Stop(End::Made);
        }
        // Stratified: the branch with the fewest descents for its weight.
        let chance = &mut self.chances[(cell.chance - 1) as usize];
        let mut best = 0;
        let mut low = f64::INFINITY;
        for (i, (w, _, n)) in chance.kids.iter().enumerate() {
            if *w <= 0.0 {
                continue;
            }
            let r = *n as f64 / w;
            if r < low {
                low = r;
                best = i;
            }
        }
        chance.kids[best].2 += 1;
        step.branch = best as u32;
        let (bw, kid) = (chance.kids[best].0, chance.kids[best].1);
        match kid {
            Kid::Done(_) => Taken::Stop(End::Still),
            Kid::Node(c) => {
                if self.is_on {
                    // The edge's reach at today's strategies.
                    let flow = self.reach_in(at, k, a, b) * bw;
                    self.set_inflow(c, (cell.chance - 1, best as u32), flow);
                }
                Taken::Next(c)
            }
        }
    }

    /// Information sets, the root (Milestone 3-B): a cell drawn for several types. The row
    /// from the reading side's `(1 - g) x + g e`, the column from the types' mixture
    /// `sum_k w_k y_k` (its exploration on the shared counts), then up to `align` distinct types
    /// drawn in turn by their weight on that column, `w_k ((1 - g) y_k(j) + g e_k(j))` (`e_k` on
    /// the type's own counts), each after the first at least `ALIGN_MIN` of the likeliest. The
    /// types' marginal is their weights; the cell is one public cell they share.
    fn root_draw(rng: &mut Rng, e: &Exp<M>, big_n: f64, gamma: f64, align: usize) -> (Vec<usize>, usize, usize) {
        let a = Self::sample(rng, &e.x, &e.prior[0], &e.act[0], big_n, gamma);
        let (kn, n) = (e.kn(), e.width[1]);
        let mut mix = vec![0.0; n];
        for k in 0..kn {
            for (m, y) in mix.iter_mut().zip(&e.y[k]) {
                *m += e.w[k] * y;
            }
        }
        let mix = normalised(&mix).unwrap_or_else(|| vec![1.0 / n as f64; n]);
        // A CTS root: the columns some type with weight plays.
        let any: Option<Vec<bool>> = e.col_avail.as_ref().map(|a| (0..n).map(|j| (0..kn).any(|k| e.w[k] > 0.0 && a[k][j])).collect());
        let b = Self::sample_masked(rng, &mix, &e.prior[1], &e.act[1], big_n, gamma, any.as_deref());
        let mass: Vec<f64> = (0..kn)
            .map(|k| {
                if e.w[k] <= 0.0 || !e.col_ok(k, b) {
                    return 0.0;
                }
                let root = (e.types[k] as f64).max(1.0).sqrt();
                let explore: Vec<f64> = (0..n)
                    .map(|j| {
                        let seen = e.tact.get(k).and_then(|t| t.get(j)).copied().unwrap_or(0);
                        e.prior[1].get(j).copied().unwrap_or(0.0).max(1e-6) * root / (1.0 + seen as f64)
                    })
                    .collect();
                let total: f64 = explore.iter().sum();
                e.w[k] * ((1.0 - gamma) * e.y[k][b] + gamma * explore[b] / total)
            })
            .collect();
        let top = mass.iter().cloned().fold(0.0, f64::max);
        let mut left: Vec<usize> = (0..kn).filter(|&k| mass[k] > 0.0).collect();
        let mut picked: Vec<usize> = Vec::new();
        while picked.len() < align.max(1) && !left.is_empty() {
            let total: f64 = left.iter().map(|&k| mass[k]).sum();
            let u = rng.unit() * total;
            let mut acc = 0.0;
            let mut at = left.len() - 1;
            for (i, &k) in left.iter().enumerate() {
                acc += mass[k];
                if u < acc {
                    at = i;
                    break;
                }
            }
            picked.push(left.remove(at));
            left.retain(|&k| mass[k] >= ALIGN_MIN * top);
        }
        if picked.is_empty() {
            // The heaviest type that plays column b (any type where none does).
            let plays = |k: usize| e.col_ok(k, b);
            let heaviest = (0..kn).filter(|&k| plays(k)).fold(None, |best: Option<usize>, k| match best {
                Some(h) if e.w[h] >= e.w[k] => Some(h),
                _ => Some(k),
            });
            picked.push(heaviest.unwrap_or_else(|| (0..kn).fold(0, |best, k| if e.w[k] > e.w[best] { k } else { best })));
        }
        (picked, a, b)
    }

    /// Cell `idx` of node `at` made of its turn's `branches` (its new children's leaves queued),
    /// or refused (None): whether it was made.
    fn make_cell<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        at: u32,
        idx: usize,
        depth: usize,
        cell: (usize, usize, usize),
        branches: Branches<S>,
        leaf_q: &mut Vec<u32>,
    ) -> bool {
        let Some(branches) = branches else {
            let e = self.nodes[at as usize].exp.as_mut().expect("expanded");
            e.cells[idx].chance = 0;
            e.cells[idx].refused = true;
            self.counts.refused_cells += 1;
            return false;
        };
        // Information sets: the children are the cell's type's (the root's cell's own k), on
        // from its mark.
        let (ty, parent_mark) = {
            let node = &self.nodes[at as usize];
            if at == ROOT {
                (cell.0, !0)
            } else {
                (node.ty as usize, node.mark)
            }
        };
        let reach = if self.is_on { self.reach_in(at, cell.0, cell.1, cell.2) } else { 0.0 };
        let mut kids = Vec::with_capacity(branches.len());
        for (w, next) in branches {
            match next {
                Next::Done(v) => kids.push((w, Kid::Done(v), 0)),
                Next::State(s) => {
                    let (id, fresh) = self.intern(env, s, depth + 1, ty, parent_mark);
                    if self.is_on {
                        let edge = (self.chances.len() as u32, kids.len() as u32);
                        self.set_inflow(id, edge, reach * w);
                    }
                    let child = &mut self.nodes[id as usize];
                    if (fresh || child.leaf.is_nan()) && !child.queued {
                        child.queued = true;
                        leaf_q.push(id);
                    }
                    kids.push((w, Kid::Node(id), 0));
                }
            }
        }
        self.chances.push(Chance { kids, from: (at, cell.0 as u32, cell.1 as u32, cell.2 as u32) });
        let e = self.nodes[at as usize].exp.as_mut().expect("expanded");
        e.cells[idx].chance = self.chances.len() as u32;
        self.counts.cells_made += 1;
        true
    }

    /// One batch: `params.batch` descents, their pending turns finished together, their leaves
    /// and expansions in one request each, and the paths backed up in order. Returns whether
    /// it did anything.
    pub fn batch<E: Env<State = S, Menu = M>>(&mut self, env: &mut E) -> Result<bool, Fault> {
        let started = std::time::Instant::now();
        let mut leaf_q: Vec<u32> = Vec::new();
        let mut exp_q: Vec<u32> = Vec::new();
        let mut paths = Vec::with_capacity(self.params.batch);
        let made_before = self.counts.cells_made;
        let turns_before = self.clock.turns;
        let mut asks: Vec<(u32, usize, usize, usize, usize, usize)> = Vec::new();
        let want = self.params.batch.max(1);
        let cap = want * self.params.attempts.max(1);
        let mut productive = 0usize;
        self.plan.clear();
        self.group.clear();
        while productive < want && paths.len() < cap {
            let path = self.descend(&mut leaf_q, &mut exp_q, &mut asks)?;
            if path.end == End::Still {
                self.counts.still += 1;
            } else {
                productive += 1;
            }
            paths.push(path);
        }
        self.clock.select += started.elapsed().as_secs_f64() * 1e6 - (self.clock.turns - turns_before);
        // The expansions are known once the descents are made: started now, their request is
        // read while the turns are resolved (without information sets: a set's later members
        // wait for its first member's menu).
        if self.params.overlap && !self.is_on && !exp_q.is_empty() {
            let clock = std::time::Instant::now();
            let states: Vec<&S> = exp_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
            if env.expand_early(&states)? {
                self.counts.overlapped += 1;
            }
            self.clock.expand += clock.elapsed().as_secs_f64() * 1e6;
        }
        let mut pend: Vec<(u32, usize, usize, (usize, usize, usize), E::Pending)> = Vec::new();
        if !asks.is_empty() {
            let clock = std::time::Instant::now();
            let got = {
                let list: Vec<TurnAsk<'_, S, M>> = asks
                    .iter()
                    .map(|&(at, _, depth, k, a, b)| {
                        let node = &self.nodes[at as usize];
                        let e = node.exp.as_ref().expect("expanded");
                        // A member's reading side: its own menu's index (`own_map`).
                        let (a, b) = e.menu_index(self.own_side, a, b);
                        TurnAsk { state: &node.state, menu: &e.menu, depth, k, a, b }
                    })
                    .collect();
                env.turns(&list)?
            };
            if got.len() != asks.len() {
                return Err(serde_json::json!({ "fault": "the turns were answered another count" }));
            }
            for (&(at, idx, depth, k, a, b), turn) in asks.iter().zip(got) {
                match turn {
                    Turn::Ready(branches) => {
                        if !self.make_cell(env, at, idx, depth, (k, a, b), branches, &mut leaf_q) {
                            self.counts.still += 1;
                        }
                    }
                    Turn::Pending(token) => pend.push((at, idx, depth, (k, a, b), token)),
                }
            }
            self.clock.turns += clock.elapsed().as_secs_f64() * 1e6;
        }
        if !pend.is_empty() {
            let clock = std::time::Instant::now();
            type Place = (u32, usize, usize, (usize, usize, usize));
            let (places, tokens): (Vec<Place>, Vec<E::Pending>) =
                pend.into_iter().map(|(at, idx, depth, cell, token)| ((at, idx, depth, cell), token)).unzip();
            let done = env.finish(tokens)?;
            if done.len() != places.len() {
                return Err(serde_json::json!({ "fault": "the pending turns were answered another count" }));
            }
            for ((at, idx, depth, cell), branches) in places.into_iter().zip(done) {
                self.make_cell(env, at, idx, depth, cell, branches, &mut leaf_q);
            }
            self.clock.turns += clock.elapsed().as_secs_f64() * 1e6;
        }
        if !leaf_q.is_empty() {
            let clock = std::time::Instant::now();
            let states: Vec<&S> = leaf_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
            let values = env.leaves(&states)?;
            if values.len() != leaf_q.len() {
                return Err(serde_json::json!({ "fault": "the leaves were answered another count" }));
            }
            for (&id, v) in leaf_q.iter().zip(values) {
                let node = &mut self.nodes[id as usize];
                node.leaf = v;
                node.value = v;
                node.visits = node.visits.max(1);
                node.queued = false;
            }
            self.counts.leaf_evals += leaf_q.len() as u64;
            self.counts.leaf_requests += 1;
            self.clock.leaves += clock.elapsed().as_secs_f64() * 1e6;
        }
        let had_exp = !exp_q.is_empty();
        if had_exp {
            let k0 = self.params.k0;
            let mut todo = exp_q;
            while !todo.is_empty() {
                // Information sets: at most one member of a brand-new set (no `menu_from` yet)
                // expands per pass so same-batch siblings inherit its reading-side menu on the
                // next pass rather than expanding with independent Q menus.
                let (pass, next) = if self.is_on {
                    let mut seen_new = std::collections::HashSet::new();
                    let (mut pass, mut next) = (Vec::with_capacity(todo.len()), Vec::new());
                    for id in todo {
                        let set = self.nodes[id as usize].set;
                        if set != NONE && self.sets[set as usize].menu_from == NONE && !seen_new.insert(set) {
                            next.push(id);
                        } else {
                            pass.push(id);
                        }
                    }
                    (pass, next)
                } else {
                    (todo, Vec::new())
                };
                todo = next;
                let clock = std::time::Instant::now();
                let states: Vec<&S> = pass.iter().map(|&id| &self.nodes[id as usize].state).collect();
                let got = if self.is_on {
                    // A member of a set some member was expanded in: that member's menu gives its
                    // reading side's.
                    let own: Vec<Option<&M>> = pass
                        .iter()
                        .map(|&id| {
                            let set = self.nodes[id as usize].set;
                            let from = if set == NONE { NONE } else { self.sets[set as usize].menu_from };
                            if from == NONE {
                                None
                            } else {
                                self.nodes[from as usize].exp.as_ref().map(|e| &e.menu)
                            }
                        })
                        .collect();
                    env.expand_in(&states, &own)?
                } else {
                    env.expand(&states)?
                };
                if got.len() != pass.len() {
                    return Err(serde_json::json!({ "fault": "the expansions were answered another count" }));
                }
                let leaves: Vec<f64> = pass.iter().map(|&id| self.nodes[id as usize].leaf).collect();
                env.expanded_leaves(&leaves);
                self.clock.expand += clock.elapsed().as_secs_f64() * 1e6;
                let clock = std::time::Instant::now();
                for (&id, exp) in pass.iter().zip(got) {
                    self.nodes[id as usize].queued = false;
                    match exp {
                        None => self.nodes[id as usize].dead = true,
                        Some(exp) if self.nodes[id as usize].set != NONE => self.install_member(&*env, id, exp),
                        Some(exp) => {
                            let width = [k0.min(exp.n[0]), k0.min(exp.n[1])];
                            self.install(id, exp, vec![1.0], false, width, true);
                        }
                    }
                }
                self.counts.expansions += pass.len() as u64;
                self.counts.expand_requests += 1;
                self.clock.backup += clock.elapsed().as_secs_f64() * 1e6;
            }
        }
        let clock = std::time::Instant::now();
        for path in &paths {
            self.backup(path);
        }
        self.clock.backup += clock.elapsed().as_secs_f64() * 1e6;
        self.counts.batches += 1;
        self.counts.sims += paths.len() as u64;
        let busy = !leaf_q.is_empty() || had_exp || self.counts.cells_made > made_before;
        if !busy {
            self.counts.idle_batches += 1;
        }
        Ok(busy)
    }

    /// The sample a stopped descent returns (`Backup::Sample`'s; side 0's).
    fn end_value(&self, path: &Path) -> f64 {
        match path.end {
            End::Leaf(id) | End::Expand(id) => self.nodes[id as usize].value,
            End::Made | End::Still => match path.steps.last() {
                None => self.nodes[ROOT as usize].value,
                Some(s) => {
                    let e = self.nodes[s.node as usize].exp.as_ref().expect("expanded");
                    let cell = e.cell(s.k as usize, s.a as usize, s.b as usize);
                    // A branch's and a chance's values are side 0's already; only the cell's own
                    // value is in the node's orientation.
                    if cell.chance > 0 && cell.chance != PENDING {
                        if s.branch != NONE {
                            let kid = self.chances[(cell.chance - 1) as usize].kids[s.branch as usize].1;
                            return self.kid_value(kid);
                        }
                        return self.chance_value(cell.chance);
                    }
                    if e.flip {
                        1.0 - cell.v
                    } else {
                        cell.v
                    }
                }
            },
        }
    }

    fn chance_value(&self, chance: u32) -> f64 {
        self.chances[(chance - 1) as usize].kids.iter().map(|(w, kid, _)| w * self.kid_value(*kid)).sum()
    }

    fn backup(&mut self, path: &Path) {
        let mut sample = self.end_value(path);
        let iters = self.params.rm_iters;
        let power = self.params.avg_power;
        let backup = self.params.backup;
        for step in path.steps.iter().rev() {
            let at = step.node;
            let (k, a, b) = (step.k as usize, step.a as usize, step.b as usize);
            let chance = self.nodes[at as usize].exp.as_ref().expect("expanded").cell(k, a, b).chance;
            let fresh = if chance > 0 && chance != PENDING { Some(self.chance_value(chance)) } else { None };
            let node = &mut self.nodes[at as usize];
            node.visits += 1;
            let leaf = node.leaf;
            let e = node.exp.as_mut().expect("expanded");
            let idx = e.at(k, a, b);
            let flip = e.flip;
            let own = |v: f64| if flip { 1.0 - v } else { v };
            let cell = &mut e.cells[idx];
            cell.n += 1;
            match backup {
                Backup::Nash => {
                    if let Some(v) = fresh {
                        if v.is_finite() {
                            cell.v = own(v);
                        }
                    }
                }
                Backup::Sample => {
                    if sample.is_finite() {
                        cell.sum += own(sample);
                        cell.v = cell.sum / cell.n as f64;
                    }
                }
            }
            if e.own_map.is_some() {
                // A member: its other side widens with its own visits, the reading side with its
                // set's, and the set's RM+ runs over every member.
                let own = self.own_side;
                let grow_of = |n: u64| self.params.k0 + (self.params.widen_c * (n as f64).powf(self.params.widen_alpha)).floor() as usize;
                let mut want = e.width;
                want[1 - own] = grow_of(node.visits).max(want[1 - own]);
                let l = if leaf.is_nan() { 0.5 } else { leaf };
                e.widen_own(want, l, own);
                let sid = node.set;
                let set = &mut self.sets[sid as usize];
                set.visits += 1;
                let grow = grow_of(set.visits);
                self.is_widen(sid, grow);
                self.is_update(sid, iters);
                for m in self.sets[sid as usize].members.clone() {
                    self.refresh_value(m);
                }
            } else {
                e.rm_plus(iters, power);
                if e.widens {
                    let big_n = node.visits as f64;
                    let grow = self.params.k0 + (self.params.widen_c * big_n.powf(self.params.widen_alpha)).floor() as usize;
                    let l = if leaf.is_nan() { 0.5 } else { leaf };
                    e.widen_to([grow, grow], l);
                }
                self.refresh_value(at);
            }
            if backup == Backup::Nash {
                sample = self.nodes[at as usize].value;
            }
            // Under `Sample` the path's own sample goes up unchanged.
        }
        let depth = path.steps.len();
        self.counts.depth_sum += depth as u64;
        self.counts.max_depth = self.counts.max_depth.max(depth);
        if self.counts.depth_hist.len() <= depth {
            self.counts.depth_hist.resize(depth + 1, 0);
        }
        self.counts.depth_hist[depth] += 1;
    }

    /// The root's cells that were resolved (k, i, j), with their values (the root's
    /// orientation), and those refused.
    pub fn root_cells(&self) -> (Vec<((usize, usize, usize), f64)>, Vec<(usize, usize, usize)>) {
        let e = self.root();
        let mut read = Vec::new();
        let mut refused = Vec::new();
        for k in 0..e.kn() {
            for a in 0..e.width[0] {
                for b in 0..e.width[1] {
                    let c = e.cell(k, a, b);
                    if c.chance > 0 && c.chance != PENDING && c.n > 0 {
                        read.push(((k, a, b), c.v));
                    } else if c.refused {
                        refused.push((k, a, b));
                    }
                }
            }
        }
        (read, refused)
    }
}

/// Whether every visited cell the average strategies play has d(1 - d) below `below` (and
/// they play at least one visited cell).
fn decided_at<M>(e: &Exp<M>, below: f64) -> bool {
    let x = e.avg_x();
    let mut any = false;
    for k in 0..e.kn() {
        let y = e.avg_y(k);
        for (a, xa) in x.iter().enumerate() {
            if *xa <= 1e-9 {
                continue;
            }
            for (b, yb) in y.iter().enumerate() {
                if *yb <= 1e-9 {
                    continue;
                }
                let c = e.cell(k, a, b);
                if c.n == 0 {
                    return false;
                }
                if c.v * (1.0 - c.v) >= below {
                    return false;
                }
                any = true;
            }
        }
    }
    any
}

#[cfg(test)]
/// The exploitability of (x, y) on the m x n matrix `p` (row maximises): the best row's
/// value against y less the best column's against x.
pub fn exploitability(p: &[f64], m: usize, n: usize, x: &[f64], y: &[f64]) -> f64 {
    let best_row = (0..m).map(|i| (0..n).map(|j| p[i * n + j] * y[j]).sum::<f64>()).fold(f64::NEG_INFINITY, f64::max);
    let best_col = (0..n).map(|j| (0..m).map(|i| x[i] * p[i * n + j]).sum::<f64>()).fold(f64::INFINITY, f64::min);
    best_row - best_col
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic game: states are nodes of an explicit tree. Node `s` has `m x n` cells; a
    /// cell is a list of branches (weight, Done(v) or another state). Leaves are exact where
    /// `leaf_exact`, else a fixed value. First-play values and priors are given.
    #[derive(Clone)]
    struct Game {
        nodes: Vec<GNode>,
    }

    #[derive(Clone)]
    struct GNode {
        m: usize,
        n: usize,
        cells: Vec<Vec<(f64, Option<usize>, f64)>>,
        /// Type k's cells where the node is a Bayesian game (empty: `cells` for every type).
        by_type: Vec<Vec<Vec<(f64, Option<usize>, f64)>>>,
        leaf: f64,
        prior: [Vec<f64>; 2],
        first: Option<Vec<f32>>,
    }

    struct GEnv<'a> {
        game: &'a Game,
        leaves: u64,
    }

    impl Env for GEnv<'_> {
        type State = usize;
        type Menu = ();
        type Pending = ();
        fn key(&mut self, s: &usize) -> u64 {
            *s as u64
        }
        fn same(&self, a: &usize, b: &usize) -> bool {
            a == b
        }
        fn leaves(&mut self, states: &[&usize]) -> Result<Vec<f64>, Fault> {
            self.leaves += states.len() as u64;
            Ok(states.iter().map(|s| self.game.nodes[**s].leaf).collect())
        }
        fn expand(&mut self, states: &[&usize]) -> Result<Vec<Option<Expansion<()>>>, Fault> {
            Ok(states.iter().map(|s| Some(expansion(&self.game.nodes[**s]))).collect())
        }
        fn turns(&mut self, asks: &[TurnAsk<'_, usize, ()>]) -> Result<Vec<Turn<usize, ()>>, Fault> {
            Ok(asks
                .iter()
                .map(|q| {
                    let g = &self.game.nodes[*q.state];
                    let cells = if g.by_type.is_empty() { &g.cells } else { &g.by_type[q.k] };
                    Turn::Ready(Some(
                        cells[q.a * g.n + q.b]
                            .iter()
                            .map(|(w, to, v)| (*w, match to { Some(t) => Next::State(*t), None => Next::Done(*v) }))
                            .collect(),
                    ))
                })
                .collect())
        }
        fn finish(&mut self, pending: Vec<()>) -> Result<Vec<Branches<usize>>, Fault> {
            assert!(pending.is_empty());
            Ok(Vec::new())
        }
    }

    fn expansion(g: &GNode) -> Expansion<()> {
        let (first_dims, first) = match &g.first {
            Some(f) => ([g.m, g.n], f.clone()),
            None => ([0, 0], Vec::new()),
        };
        // The first-play game's value, as the real environment gives the Q's (`smmcts.rs`).
        let value = g.first.as_ref().map(|f| {
            let p: Vec<f64> = f.iter().map(|v| *v as f64).collect();
            lp_value(&p, g.m, g.n).0
        });
        Expansion { menu: (), n: [g.m, g.n], prior: g.prior.clone(), first_dims, first, value }
    }

    fn uniform(m: usize) -> Vec<f64> {
        vec![1.0 / m as f64; m]
    }

    /// A one-node game on matrix `p` (every cell a finished game).
    fn matrix_game(p: &[f64], m: usize, n: usize, prior: [Vec<f64>; 2], first: Option<Vec<f32>>) -> Game {
        Game {
            nodes: vec![GNode {
                m,
                n,
                cells: p.iter().map(|v| vec![(1.0, None, *v)]).collect(),
                by_type: Vec::new(),
                leaf: 0.5,
                prior,
                first,
            }],
        }
    }

    /// Runs a tree on `game` from node 0 for `sims` descents; the root expanded at once from
    /// its own expansion (root widths are full, so this widens its own way: the root is given
    /// k0-wide widths by `widen_root`).
    fn run(game: &Game, params: Params, sims: usize) -> Tree<usize, ()> {
        run_with(game, params, sims, vec![1.0], false)
    }

    /// `run` on a root of `w.len()` types, its rows side 1's where `flip`. The root is not
    /// anchored (the real root's first-play values are its depth-1 prices).
    fn run_with(game: &Game, params: Params, sims: usize, w: Vec<f64>, flip: bool) -> Tree<usize, ()> {
        let g = &game.nodes[0];
        let mut env = GEnv { game, leaves: 0 };
        let root_exp = || {
            let mut exp = expansion(g);
            exp.value = None;
            if exp.first.is_empty() {
                exp.first_dims = [0, 0];
            } else if w.len() > 1 {
                exp.first = exp.first.repeat(w.len());
            }
            exp
        };
        let mut tree = Tree::new(params.clone(), 0usize, 0, g.leaf, root_exp(), w.clone(), flip);
        // The synthetic root widens as any node does.
        {
            let e = tree.nodes[0].exp.as_mut().unwrap();
            e.widens = true;
            let width = [params.k0.min(g.m), params.k0.min(g.n)];
            if width != e.width {
                // Rebuild at the k0 widths.
                tree.nodes[0].exp = None;
                tree.install(0, root_exp(), w.clone(), flip, width, true);
            }
        }
        tree.table.insert(0, vec![0]);
        let batches = sims.div_ceil(params.batch.max(1));
        for _ in 0..batches {
            tree.batch(&mut env).unwrap();
        }
        tree
    }

    fn root_eq(tree: &Tree<usize, ()>) -> (Vec<f64>, Vec<f64>) {
        let e = tree.root();
        let mut x = e.avg_x();
        let mut y = e.avg_y(0);
        x.resize(e.n[0], 0.0);
        y.resize(e.n[1], 0.0);
        (x, y)
    }

    fn lp_value(p: &[f64], m: usize, n: usize) -> (f64, Vec<f64>, Vec<f64>) {
        let s = crate::lp::solve(p, m, n, 1e-9).unwrap();
        (s.value(), s.x.clone(), s.ys[0].clone())
    }

    fn tv(a: &[f64], b: &[f64]) -> f64 {
        0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>()
    }

    fn random_matrix(rng: &mut Rng, m: usize, n: usize) -> Vec<f64> {
        (0..m * n).map(|_| rng.unit()).collect()
    }

    #[test]
    fn random_zero_sum_matrices_converge() {
        let mut rng = Rng::new(7);
        let mut worst: f64 = 0.0;
        for (m, n) in [(3, 3), (4, 6), (8, 8), (12, 10), (16, 16)] {
            for adversarial in [false, true] {
                let p = random_matrix(&mut rng, m, n);
                let (_, xs, ys) = lp_value(&p, m, n);
                // The adversarial prior puts its mass on the actions the equilibrium plays least.
                let prior = |s: &[f64]| -> Vec<f64> {
                    if adversarial {
                        let raw: Vec<f64> = s.iter().map(|v| (1.0 - v).powi(4) + 1e-3).collect();
                        let t: f64 = raw.iter().sum();
                        raw.iter().map(|v| v / t).collect()
                    } else {
                        uniform(s.len())
                    }
                };
                let game = matrix_game(&p, m, n, [prior(&xs), prior(&ys)], None);
                let params = Params { batch: 16, ..Params::default() };
                // Each cell a few hundred visits: an off-support pair is revealed only when both
                // sides explore at once, and a late reveal moves the average (`diag_sixteen`).
                let sims = (600 * m * n).max(20_000);
                let tree = run(&game, params, sims);
                let (x, y) = root_eq(&tree);
                let gap = exploitability(&p, m, n, &x, &y);
                eprintln!("{m}x{n} adversarial={adversarial}: exploitability {gap:.5}");
                worst = worst.max(gap);
                assert!(gap < 0.005, "{m}x{n} adversarial={adversarial}: {gap}");
            }
        }
        eprintln!("worst exploitability {worst:.5}");
    }

    /// Rock-paper-scissors in [0, 1] (unique NE uniform), and a Protect / target doubles toy
    /// (unique fully mixed NE), with a first-play matrix that lies about one action of each side
    /// (it looks lost): exploration must find it.
    fn mixed_games() -> Vec<(&'static str, Vec<f64>, usize, usize)> {
        let rps = vec![0.5, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.5];
        // Rows: attack A, attack B, protect-and-setup. Columns: protect A, protect B, attack.
        let toy = vec![0.2, 0.9, 0.6, 0.85, 0.25, 0.55, 0.7, 0.65, 0.1];
        vec![("rps", rps, 3, 3), ("protect", toy, 3, 3)]
    }

    fn mixed_run(p: &[f64], m: usize, n: usize, params: Params) -> f64 {
        // The lie: row 1's cells look like 0 (lost) and column 2's like 1 (lost for the columns).
        let first: Vec<f32> = (0..m * n)
            .map(|c| if c / n == 1 { 0.0 } else if c % n == 2 { 1.0 } else { p[c] as f32 })
            .collect();
        let game = matrix_game(p, m, n, [uniform(m), uniform(n)], Some(first));
        let tree = run(&game, params, 20_000);
        let (x, y) = root_eq(&tree);
        let (_, xs, ys) = lp_value(p, m, n);
        tv(&x, &xs).max(tv(&y, &ys))
    }

    #[test]
    fn a_mixed_equilibrium_stays_mixed() {
        for (name, p, m, n) in mixed_games() {
            let d = mixed_run(&p, m, n, Params::default());
            eprintln!("{name}: TV to the NE {d:.5}");
            assert!(d < 0.02, "{name}: {d}");
        }
    }

    /// Positive control: with no exploration (g = 0), the lying first-play values are never
    /// visited and the average strategy misses the equilibrium.
    #[test]
    fn without_exploration_the_mixed_test_fails() {
        for (name, p, m, n) in mixed_games() {
            let params = Params { gamma_c: 0.0, gamma_floor: 0.0, gamma_max: 0.0, ..Params::default() };
            let d = mixed_run(&p, m, n, params);
            eprintln!("{name} with g = 0: TV to the NE {d:.5}");
            assert!(d >= 0.02, "{name}: {d}: the control did not fail");
        }
    }

    /// A depth-2 game: the root's cells lead (with chance) to child matrix games whose values,
    /// by backward induction, make the root's game. Each child is a 6 x 2 game: rows 0 and 1 a
    /// matching-pennies core around a centre (its value), rows 2 to 5 traps worth 0 that the
    /// equilibrium never plays and exploration keeps visiting, so a sample average of the
    /// child's played cells sits below its value.
    fn depth2() -> (Game, Vec<f64>) {
        let mut rng = Rng::new(11);
        let (m, n) = (3usize, 3usize);
        let mut nodes =
            vec![GNode { m, n, cells: Vec::new(), by_type: Vec::new(), leaf: 0.5, prior: [uniform(m), uniform(n)], first: None }];
        let mut child_values = Vec::new();
        let children = 4;
        for c in 0..children {
            let centre = 0.35 + 0.4 * rng.unit();
            let s = 0.15;
            let mut p = vec![centre + s, centre - s, centre - s, centre + s];
            p.extend(std::iter::repeat_n(0.0, 8));
            let (v, _, _) = lp_value(&p, 6, 2);
            child_values.push(v);
            nodes.push(GNode {
                m: 6,
                n: 2,
                cells: p.iter().map(|v| vec![(1.0, None, *v)]).collect(),
                by_type: Vec::new(),
                leaf: 0.5 + 0.1 * (c as f64 - 1.5),
                prior: [uniform(6), uniform(2)],
                first: None,
            });
        }
        // Root cells: a chance over two children, or a finished game.
        let mut root_matrix = Vec::new();
        for a in 0..m {
            for b in 0..n {
                let c1 = 1 + (a + b) % children;
                let c2 = 1 + (a * 2 + b + 1) % children;
                let w = 0.3 + 0.1 * a as f64;
                let branches = vec![(w, Some(c1), 0.0), (1.0 - w, Some(c2), 0.0)];
                root_matrix.push(w * child_values[c1 - 1] + (1.0 - w) * child_values[c2 - 1]);
                nodes[0].cells.push(branches);
            }
        }
        (Game { nodes }, root_matrix)
    }

    fn depth2_error(params: Params) -> (f64, f64) {
        let (game, root_matrix) = depth2();
        let tree = run(&game, params, 30_000);
        let (x, y) = root_eq(&tree);
        let (v, _, _) = lp_value(&root_matrix, 3, 3);
        let got = tree.root().avg_value();
        let gap = exploitability(&root_matrix, 3, 3, &x, &y);
        ((got - v).abs(), gap)
    }

    /// The depth-2 test's tolerance on the root's value error and exploitability.
    const DEPTH2_TOL: f64 = 0.002;

    #[test]
    fn a_depth_two_game_reads_its_backward_induction_value() {
        let (err, gap) = depth2_error(Params::default());
        eprintln!("depth-2: value error {err:.5}, exploitability {gap:.5}");
        assert!(err < DEPTH2_TOL && gap < DEPTH2_TOL, "{err} {gap}");
    }

    /// Positive control: the sample-average backup reads the children's exploring play, not
    /// their equilibrium, and misses the root's value.
    #[test]
    fn a_sample_average_backup_fails_the_depth_two_game() {
        let params = Params { backup: Backup::Sample, ..Params::default() };
        let (err, gap) = depth2_error(params);
        eprintln!("depth-2, sample backup: value error {err:.5}, exploitability {gap:.5}");
        // It fails the depth-2 test, and by a margin (not by a last bit).
        assert!(err.max(gap) >= 2.0 * DEPTH2_TOL, "the control did not fail: {err} {gap}");
    }

    /// A mirror: a symmetric game (p[j][i] = 1 - p[i][j]) is worth 0.5 and both sides play the
    /// same strategy, through two levels of shared children.
    #[test]
    fn a_mirror_game_is_worth_a_half_and_plays_alike() {
        let mut rng = Rng::new(3);
        let m = 5;
        let mut p = vec![0.5; m * m];
        for i in 0..m {
            for j in (i + 1)..m {
                let v = rng.unit();
                p[i * m + j] = v;
                p[j * m + i] = 1.0 - v;
            }
        }
        let game = matrix_game(&p, m, m, [uniform(m), uniform(m)], None);
        let tree = run(&game, Params::default(), 30_000);
        let (x, y) = root_eq(&tree);
        let v = tree.root().avg_value();
        eprintln!("mirror: value {v:.5}, TV(x, y) {:.5}", tv(&x, &y));
        assert!((v - 0.5).abs() < 0.005, "{v}");
        assert!(tv(&x, &y) < 0.02, "{x:?} {y:?}");
    }

    #[test]
    fn a_seed_reads_the_same_tree_twice() {
        let (game, _) = depth2();
        let a = run(&game, Params { seed: 9, ..Params::default() }, 3000);
        let b = run(&game, Params { seed: 9, ..Params::default() }, 3000);
        let c = run(&game, Params { seed: 10, ..Params::default() }, 3000);
        let bits = |t: &Tree<usize, ()>| -> Vec<u64> { t.root().avg_x().iter().map(|v| v.to_bits()).collect() };
        assert_eq!(bits(&a), bits(&b));
        assert_eq!(a.counts.sims, b.counts.sims);
        assert_ne!(bits(&a), bits(&c), "another seed should move the bits");
    }

    #[test]
    #[ignore]
    fn diag_sixteen() {
        let mut rng = Rng::new(7);
        let mut last = None;
        for (m, n) in [(3, 3), (4, 6), (8, 8), (12, 10), (16, 16)] {
            for adversarial in [false, true] {
                let p = random_matrix(&mut rng, m, n);
                last = Some((p, m, n, adversarial));
            }
        }
        let (p, m, n, _) = last.unwrap();
        let (_, xs, ys) = lp_value(&p, m, n);
        let prior = |s: &[f64]| -> Vec<f64> {
            let raw: Vec<f64> = s.iter().map(|v| (1.0 - v).powi(4) + 1e-3).collect();
            let t: f64 = raw.iter().sum();
            raw.iter().map(|v| v / t).collect()
        };
        eprintln!("xs {xs:?}
ys {ys:?}");
        for sims in [10_000, 40_000, 160_000] {
            let game = matrix_game(&p, m, n, [prior(&xs), prior(&ys)], None);
            let tree = run(&game, Params::default(), sims);
            let (x, y) = root_eq(&tree);
            let e = tree.root();
            let unvisited = e.cells.iter().filter(|c| c.n == 0).count();
            eprintln!("{sims}: gap {:.5} unvisited {unvisited} width {:?} t {}", exploitability(&p, m, n, &x, &y), e.width, e.t);
            let cur = exploitability(&p, m, n, &e.x, &e.y[0]);
            eprintln!("   current-strategy gap {cur:.5}");
        }
    }

    #[test]
    fn widening_starts_at_k0_and_grows_with_visits() {
        let mut rng = Rng::new(5);
        let p = random_matrix(&mut rng, 20, 20);
        let game = matrix_game(&p, 20, 20, [uniform(20), uniform(20)], None);
        let t = run(&game, Params { k0: 4, attempts: 1, ..Params::default() }, 16);
        assert!(t.root().width[0] <= 4 + 5, "{:?}", t.root().width);
        let t = run(&game, Params { k0: 4, ..Params::default() }, 400);
        assert_eq!(t.root().width, [20, 20]);
    }


    /// The depth-2 game with its root's rows and columns swapped (the root's rows side 1's
    /// actions; the children, side 0's, unchanged).
    fn transposed(game: &Game) -> Game {
        let mut out = game.clone();
        let g = &game.nodes[0];
        let (m, n) = (g.m, g.n);
        let root = &mut out.nodes[0];
        root.m = n;
        root.n = m;
        root.cells = (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| g.cells[i * n + j].clone()).collect();
        root.prior = [g.prior[1].clone(), g.prior[0].clone()];
        out
    }

    /// A flipped root (side 1's rows, `flip`) on the transposed depth-2 game reads side 1's
    /// game: its value `1 - v` of the plain read's `v`, its strategies the plain read's swapped.
    /// The control: the same game read unflipped is another game, at least 0.02 away.
    #[test]
    fn a_flipped_root_reads_the_transposed_game_turned_over() {
        let (game, root_matrix) = depth2();
        let (v, xs, ys) = lp_value(&root_matrix, 3, 3);
        let plain = run(&game, Params::default(), 30_000);
        let flipped = run_with(&transposed(&game), Params::default(), 30_000, vec![1.0], true);
        // Side 1's own matrix: rows its actions, values 1 - side 0's.
        let own: Vec<f64> = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| 1.0 - root_matrix[j * 3 + i]).collect();
        let (vp, (x, y)) = (plain.root().avg_value(), root_eq(&plain));
        let (vf, (xf, yf)) = (flipped.root().avg_value(), root_eq(&flipped));
        let gap = exploitability(&own, 3, 3, &xf, &yf);
        eprintln!("flip: plain {vp:.5}, flipped {vf:.5} (1 - v = {:.5}), gap {gap:.5}, TV {:.4} {:.4}", 1.0 - v, tv(&xf, &y), tv(&yf, &x));
        assert!((vp - v).abs() < DEPTH2_TOL, "{vp} {v}");
        assert!((vf - (1.0 - v)).abs() < DEPTH2_TOL, "{vf} {}", 1.0 - v);
        assert!((flipped.nodes[ROOT as usize].value - vp).abs() < 2.0 * DEPTH2_TOL);
        assert!(gap < DEPTH2_TOL, "{gap}");
        assert!(tv(&xf, &y) < 0.02 && tv(&yf, &x) < 0.02, "{xf:?} {y:?} {yf:?} {x:?}");
        assert!(tv(&xf, &ys) < 0.02 && tv(&yf, &xs) < 0.02);
        let transposed: Vec<f64> = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| root_matrix[j * 3 + i]).collect();
        let (wrong, _, _) = lp_value(&transposed, 3, 3);
        assert!((wrong - (1.0 - v)).abs() >= 0.02, "the control cannot tell a missing flip: {wrong} {}", 1.0 - v);
    }

    /// `Backup::Sample`'s sample of a descent that stopped on a resolved cell of a flipped root
    /// is the cell's chance value, side 0's: `1 - v` of the cell's own value, not turned over
    /// twice (Milestone 1A's review).
    #[test]
    fn a_flipped_roots_sample_is_side_zeros() {
        let (game, _) = depth2();
        let tree = run_with(&transposed(&game), Params { backup: Backup::Nash, ..Params::default() }, 2_000, vec![1.0], true);
        let e = tree.root();
        let mut seen = 0;
        for a in 0..e.width[0] {
            for b in 0..e.width[1] {
                let c = e.cell(0, a, b);
                if c.chance == 0 || c.chance == PENDING {
                    continue;
                }
                let path = Path { steps: vec![Step { node: ROOT, k: 0, a: a as u32, b: b as u32, branch: NONE }], end: End::Made };
                let got = tree.end_value(&path);
                let side0 = tree.chance_value(c.chance);
                assert!((got - side0).abs() < 1e-12, "{got} {side0}");
                // The cell's own value was its chance's at its last backup (the children have
                // moved since): side 1's, near `1 - got`. A second flip would put the sample
                // near `c.v`, 2|c.v - 0.5| away, and `seen` counts the cells where that shows.
                assert!((got - (1.0 - c.v)).abs() < 0.02, "{got} {}", c.v);
                seen += usize::from((c.v - 0.5).abs() > 0.03);
            }
        }
        assert!(seen >= 3, "too few cells away from a half to see a flip: {seen}");
    }

    /// A root of K = 3 types (a Bayesian game: the column player knows its type) reads the
    /// game `lp::solve_bayesian` solves: its value, its row strategy and each type's reply.
    #[test]
    fn a_bayesian_root_reads_the_bayesian_games_value() {
        let mut rng = Rng::new(21);
        let (kn, m, n) = (3usize, 4usize, 4usize);
        let mats: Vec<Vec<f64>> = (0..kn).map(|_| random_matrix(&mut rng, m, n)).collect();
        let w = vec![0.5, 0.3, 0.2];
        let game = Game {
            nodes: vec![GNode {
                m,
                n,
                cells: Vec::new(),
                by_type: mats.iter().map(|p| p.iter().map(|v| vec![(1.0, None, *v)]).collect()).collect(),
                leaf: 0.5,
                prior: [uniform(m), uniform(n)],
                first: None,
            }],
        };
        let tree = run_with(&game, Params::default(), 40_000, w.clone(), false);
        let listed: Vec<(Vec<f64>, usize, usize)> = mats.iter().map(|p| (p.clone(), m, n)).collect();
        let solved = crate::lp::solve_bayesian(&listed, &w, 1e-9).unwrap();
        let e = tree.root();
        let v = e.avg_value();
        let x = e.avg_x();
        let ys: Vec<Vec<f64>> = (0..kn).map(|k| e.avg_y(k)).collect();
        // The Bayesian game's exploitability: the best row against the replies less the rows'
        // value against each type's best reply.
        let best_row = (0..m)
            .map(|i| (0..kn).map(|k| w[k] * (0..n).map(|j| mats[k][i * n + j] * ys[k][j]).sum::<f64>()).sum::<f64>())
            .fold(f64::NEG_INFINITY, f64::max);
        let best_cols: f64 = (0..kn)
            .map(|k| w[k] * (0..n).map(|j| (0..m).map(|i| x[i] * mats[k][i * n + j]).sum::<f64>()).fold(f64::INFINITY, f64::min))
            .sum();
        let gap = best_row - best_cols;
        let tv_y = (0..kn).map(|k| tv(&ys[k], &solved.ys[k])).fold(0.0, f64::max);
        eprintln!("bayesian: value {v:.5} lp {:.5}, gap {gap:.5}, TV x {:.4}, TV y {tv_y:.4}", solved.value(), tv(&x, &solved.x));
        assert!((v - solved.value()).abs() < 0.003, "{v} {}", solved.value());
        assert!(gap < 0.005, "{gap}");
        assert!(tv(&x, &solved.x) < 0.05, "{x:?} {:?}", solved.x);
        assert!(tv_y < 0.05, "{ys:?} {:?}", solved.ys);
        // Every type was read, each about its weight's share.
        let share: Vec<f64> = e.types.iter().map(|t| *t as f64 / e.types.iter().sum::<u64>() as f64).collect();
        assert!(share.iter().zip(&w).all(|(s, w)| (s - w).abs() < 0.02), "{share:?}");
    }

    /// The anchor is antisymmetric: the mirror's first-play values (`1 - F'`), leaf and value
    /// anchor to the mirror of the anchored values; and it moves the game's value to the leaf
    /// where nothing is clamped.
    #[test]
    fn anchoring_is_antisymmetric() {
        let mut rng = Rng::new(17);
        let (m, n) = (5usize, 4usize);
        for leaf in [0.2, 0.5, 0.83] {
            let q: Vec<f32> = (0..m * n).map(|_| (0.3 + 0.4 * rng.unit()) as f32).collect();
            let p: Vec<f64> = q.iter().map(|v| *v as f64).collect();
            let (v, _, _) = lp_value(&p, m, n);
            let mut f = q.clone();
            let shift = anchored(&mut f, leaf, v);
            let qm: Vec<f32> = (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| 1.0 - q[i * n + j]).collect();
            let pm: Vec<f64> = qm.iter().map(|v| *v as f64).collect();
            let (vm, _, _) = lp_value(&pm, n, m);
            assert!((vm - (1.0 - v)).abs() < 1e-6, "{vm} {v}");
            let mut fm = qm.clone();
            let shift_m = anchored(&mut fm, 1.0 - leaf, vm);
            assert!((shift + shift_m).abs() < 1e-6);
            for i in 0..m {
                for j in 0..n {
                    assert!((fm[j * m + i] - (1.0 - f[i * n + j])).abs() < 1e-5, "{leaf} {i} {j}");
                }
            }
            let fp: Vec<f64> = f.iter().map(|v| *v as f64).collect();
            if f.iter().all(|v| *v > 0.0 && *v < 1.0) {
                assert!((lp_value(&fp, m, n).0 - leaf).abs() < 1e-5);
            }
        }
    }

    /// A mirror game (the root symmetric, its cells' children in mirrored pairs whose Q-like
    /// first-play values sit away from their leaves) with anchoring on: the anchors moved the
    /// children's first-play values, and the root is still worth a half with both sides alike.
    #[test]
    fn an_anchored_mirror_game_is_worth_a_half_and_plays_alike() {
        let mut rng = Rng::new(29);
        let m = 4usize;
        let cm = 3usize;
        let mut nodes = vec![GNode {
            m,
            n: m,
            cells: Vec::new(),
            by_type: Vec::new(),
            leaf: 0.5,
            prior: [uniform(m), uniform(m)],
            first: None,
        }];
        // A child of matrix p (finished games), leaf `leaf`, first-play values `first`.
        let child = |p: Vec<f64>, first: Vec<f32>, leaf: f64| GNode {
            m: cm,
            n: cm,
            cells: p.iter().map(|v| vec![(1.0, None, *v)]).collect(),
            by_type: Vec::new(),
            leaf,
            prior: [uniform(cm), uniform(cm)],
            first: Some(first),
        };
        let mirror = |p: &[f64]| -> Vec<f64> { (0..cm).flat_map(|i| (0..cm).map(move |j| (i, j))).map(|(i, j)| 1.0 - p[j * cm + i]).collect() };
        let mirror32 = |p: &[f32]| -> Vec<f32> { (0..cm).flat_map(|i| (0..cm).map(move |j| (i, j))).map(|(i, j)| 1.0 - p[j * cm + i]).collect() };
        // The diagonal's child: symmetric, its first-play values symmetric and biased low.
        let mut sym = vec![0.5; cm * cm];
        let mut sym_first = vec![0.5f32; cm * cm];
        for i in 0..cm {
            for j in (i + 1)..cm {
                let v = rng.unit();
                sym[i * cm + j] = v;
                sym[j * cm + i] = 1.0 - v;
                let f = (v * 0.6 + 0.1) as f32;
                sym_first[i * cm + j] = f;
                sym_first[j * cm + i] = 1.0 - f;
            }
        }
        nodes.push(child(sym, sym_first, 0.5));
        let mut root_cells = vec![Vec::new(); m * m];
        for i in 0..m {
            root_cells[i * m + i] = vec![(1.0, Some(1usize), 0.0)];
            for j in (i + 1)..m {
                let p: Vec<f64> = (0..cm * cm).map(|_| rng.unit()).collect();
                // Q-like: the matrix's shape, a level 0.15 off (clamped), and a leaf off the game.
                let first: Vec<f32> = p.iter().map(|v| (v * 0.7 + 0.25).clamp(0.0, 1.0) as f32).collect();
                let leaf = 0.2 + 0.6 * rng.unit();
                let a = nodes.len();
                nodes.push(child(p.clone(), first.clone(), leaf));
                nodes.push(child(mirror(&p), mirror32(&first), 1.0 - leaf));
                // Cell (i, j) leads to a, cell (j, i) to its mirror (with a finished game beside).
                let w = 0.4 + 0.2 * rng.unit();
                let done = rng.unit();
                root_cells[i * m + j] = vec![(w, Some(a), 0.0), (1.0 - w, None, done)];
                root_cells[j * m + i] = vec![(w, Some(a + 1), 0.0), (1.0 - w, None, 1.0 - done)];
            }
        }
        nodes[0].cells = root_cells;
        let game = Game { nodes };
        for anchor in [true, false] {
            let tree = run(&game, Params { anchor, ..Params::default() }, 40_000);
            let (x, y) = root_eq(&tree);
            let v = tree.root().avg_value();
            let c = &tree.counts;
            eprintln!(
                "anchored mirror (anchor {anchor}): value {v:.5}, TV(x, y) {:.5}, anchored {} mean |shift| {:.4}",
                tv(&x, &y),
                c.anchored,
                c.anchor_abs / c.anchored.max(1) as f64
            );
            assert!((v - 0.5).abs() < 0.005, "{v}");
            assert!(tv(&x, &y) < 0.02, "{x:?} {y:?}");
            if anchor {
                assert!(c.anchored >= 13 && c.anchor_abs / c.anchored as f64 > 0.05, "{c:?}");
                // Every child expanded: the mirrored pairs' shifts cancel.
                if c.anchored == 13 {
                    assert!(c.anchor_sum.abs() < 1e-4, "{c:?}");
                }
            } else {
                assert_eq!(c.anchored, 0);
            }
        }
    }

    #[test]
    fn shared_children_are_one_node() {
        let (game, _) = depth2();
        let t = run(&game, Params::default(), 2000);
        // The root and its four children, however many cells lead to each.
        assert_eq!(t.nodes.len(), 5);
        assert!(t.counts.tt_hits > 0);
    }

    // -----------------------------------------------------------------------------------------
    // Information sets (Milestone 3-A)
    // -----------------------------------------------------------------------------------------

    /// A one-sided hidden-type game: a state is (public node, type). Node `s` of type `k` has
    /// `dims[k]` actions per side and cells `[k][a * n + b]` (the turn's (a, b): the root's rows
    /// the reading side's, below it side 0's), each a list of (weight, next node or None, a
    /// finished game's value, side 0's). Below the root, type 1 lists the reading side's actions
    /// in the reverse order (its menu index i is action `n - 1 - i`): the sets must match them by
    /// key, not by index.
    struct IsNode {
        dims: Vec<[usize; 2]>,
        cells: Vec<Vec<Vec<(f64, Option<usize>, f64)>>>,
        leaf: f64,
    }

    struct IsEnv<'a> {
        nodes: &'a [IsNode],
        own: usize,
    }

    impl IsEnv<'_> {
        /// Menu index `i` of the reading side at node `s` of type `k`: its action.
        fn action(&self, s: usize, k: usize, i: usize) -> usize {
            let n = self.nodes[s].dims[k][self.own];
            if s != 0 && k == 1 {
                n - 1 - i
            } else {
                i
            }
        }
    }

    impl Env for IsEnv<'_> {
        type State = (usize, usize);
        /// The node and the type the menu was made for.
        type Menu = (usize, usize);
        type Pending = ();
        fn key(&mut self, s: &(usize, usize)) -> u64 {
            (s.0 * 1024 + s.1) as u64
        }
        fn same(&self, a: &(usize, usize), b: &(usize, usize)) -> bool {
            a == b
        }
        fn leaves(&mut self, states: &[&(usize, usize)]) -> Result<Vec<f64>, Fault> {
            Ok(states.iter().map(|s| self.nodes[s.0].leaf).collect())
        }
        fn expand(&mut self, states: &[&(usize, usize)]) -> Result<Vec<Option<Expansion<(usize, usize)>>>, Fault> {
            Ok(states
                .iter()
                .map(|s| {
                    let [m, n] = self.nodes[s.0].dims[s.1];
                    Some(Expansion { menu: **s, n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [0, 0], first: Vec::new(), value: None })
                })
                .collect())
        }
        fn turns(&mut self, asks: &[TurnAsk<'_, (usize, usize), (usize, usize)>]) -> Result<Vec<Turn<(usize, usize), ()>>, Fault> {
            Ok(asks
                .iter()
                .map(|q| {
                    let s = q.state.0;
                    let k = if s == 0 { q.k } else { q.state.1 };
                    let (mut a, mut b) = (q.a, q.b);
                    if s != 0 {
                        if self.own == 0 {
                            a = self.action(s, k, a);
                        } else {
                            b = self.action(s, k, b);
                        }
                    }
                    let n = self.nodes[s].dims[k][1];
                    Turn::Ready(Some(
                        self.nodes[s].cells[k][a * n + b]
                            .iter()
                            .map(|(w, to, v)| (*w, match to { Some(t) => Next::State((*t, k)), None => Next::Done(*v) }))
                            .collect(),
                    ))
                })
                .collect())
        }
        fn finish(&mut self, pending: Vec<()>) -> Result<Vec<Branches<(usize, usize)>>, Fault> {
            assert!(pending.is_empty());
            Ok(Vec::new())
        }
        fn public_key(&mut self, _k: usize, _mark: u64, s: &(usize, usize)) -> u64 {
            s.0 as u64
        }
        fn public_same(&self, a: (&(usize, usize), usize, u64), b: (&(usize, usize), usize, u64)) -> bool {
            a.0 .0 == b.0 .0
        }
        fn action_keys(&self, menu: &(usize, usize), side: usize, n: usize) -> Vec<u64> {
            if side == self.own {
                (0..n).map(|i| self.action(menu.0, menu.1, i) as u64).collect()
            } else {
                (0..n as u64).collect()
            }
        }
    }

    fn is_run(nodes: &[IsNode], params: Params, sims: usize, w: Vec<f64>, flip: bool) -> Tree<(usize, usize), (usize, usize)> {
        let mut env = IsEnv { nodes, own: flip as usize };
        let [m, n] = nodes[0].dims[0];
        let exp = Expansion { menu: (0, 0), n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [0, 0], first: Vec::new(), value: None };
        let mut tree = Tree::new(params.clone(), (0usize, 0usize), u64::MAX, nodes[0].leaf, exp, w, flip);
        for _ in 0..sims.div_ceil(params.batch.max(1)) {
            tree.batch(&mut env).unwrap();
        }
        tree
    }

    /// A finished game worth `v` to the reading side, side 0's.
    fn done(v: f64, flip: bool) -> Vec<(f64, Option<usize>, f64)> {
        vec![(1.0, None, if flip { 1.0 - v } else { v })]
    }

    /// A node below the root whose reading side picks among `pay[k]` (its value to the reading
    /// side of each of its actions, type k) and whose other side has `opp[k]` actions alike.
    fn guess_node(pay: &[Vec<f64>], opp: &[usize], flip: bool) -> IsNode {
        let mut dims = Vec::new();
        let mut cells = Vec::new();
        for (k, row) in pay.iter().enumerate() {
            let (g, o) = (row.len(), opp[k]);
            let d = if flip { [o, g] } else { [g, o] };
            let mut c = vec![Vec::new(); g * o];
            for (i, v) in row.iter().enumerate() {
                for j in 0..o {
                    let (a, b) = if flip { (j, i) } else { (i, j) };
                    c[a * d[1] + b] = done(*v, flip);
                }
            }
            dims.push(d);
            cells.push(c);
        }
        IsNode { dims, cells, leaf: 0.5 }
    }

    /// Safe or gamble: the root's reading side takes Safe (worth `SAFE` whatever the type) or
    /// Gamble, then must guess the other side's type, hidden from it (1 right, 0 wrong). The
    /// Bayesian game is worth SAFE (Gamble is worth a half); a read that sees the type at ply 2
    /// (PIMC) reads Gamble as 1. Type 1's other side has two (alike) actions at ply 2 and its
    /// reading side's menu in reverse order.
    const SAFE: f64 = 0.55;

    fn safe_or_gamble(flip: bool) -> Vec<IsNode> {
        let root_cells = |_k: usize| vec![done(SAFE, flip), vec![(1.0, Some(1), 0.0)]];
        let root = IsNode { dims: vec![[2, 1]; 2], cells: vec![root_cells(0), root_cells(1)], leaf: 0.5 };
        let guess = guess_node(&[vec![1.0, 0.0], vec![0.0, 1.0]], &[1, 2], flip);
        vec![root, guess]
    }

    fn is_params(info_set: bool) -> Params {
        Params { info_set, ..Params::default() }
    }

    /// Test A: with information sets the read converges to the Bayesian game's value (Safe,
    /// 0.55) and plays Safe, on either seat; both types share the ply-2 node, the other side's
    /// two menus side by side. Test B (the positive control): the same game read without them
    /// (PIMC) peeks at the type at ply 2, reads Gamble as 1 and plays it.
    #[test]
    fn information_sets_read_safe_or_gamble_and_pimc_is_fooled() {
        for flip in [false, true] {
            let game = safe_or_gamble(flip);
            let is = is_run(&game, is_params(true), 6000, vec![0.5, 0.5], flip);
            let v = is.root().avg_value();
            let x = is.root().avg_x();
            let st = is.is_stats();
            eprintln!("safe/gamble flip={flip}: IS value {v:.5} (exact {SAFE}), Safe {:.4}, sets {} members {} shared {}", x[0], st.sets, st.members, st.shared);
            assert!(is.is_on);
            assert!((v - SAFE).abs() < 0.01, "flip={flip}: {v}");
            assert!(x[0] > 0.95, "flip={flip}: {x:?}");
            assert_eq!((st.sets, st.members, st.shared, st.shared_expanded), (1, 2, 1, 1), "{st:?}");
            // The set's posterior is the prior's half and half.
            let post = is.sets[0].posterior();
            assert!((post[0] - 0.5).abs() < 1e-9, "{post:?}");
            let pimc = is_run(&game, is_params(false), 6000, vec![0.5, 0.5], flip);
            let vp = pimc.root().avg_value();
            let xp = pimc.root().avg_x();
            eprintln!("safe/gamble flip={flip}: PIMC value {vp:.5}, Gamble {:.4}", xp[1]);
            assert!(!pimc.is_on && pimc.sets.is_empty());
            assert!((vp - SAFE).abs() > 0.30, "flip={flip}: the control was not fooled: {vp}");
            assert!(xp[1] > 0.95, "flip={flip}: {xp:?}");
        }
    }

    /// The signaling game's ply-2 payoffs to the reading side: `PAY[k][o][g]`, type k, the other
    /// side's root action o (L, R), the reading side's guess g.
    const PAY: [[[f64; 2]; 2]; 2] = [[[0.9, 0.3], [1.0, 0.4]], [[0.2, 0.7], [0.1, 0.6]]];

    /// A signaling game: at the root the other side (it knows its type) plays L or R; at ply 2 the
    /// reading side sees which and guesses. Type 1 always plays R; type 0 mixes (5/6 on R in
    /// equilibrium), so after R the posterior on type 0 is 5/11, not the prior's half, and the
    /// reading side guesses type 0 with probability 5/6 after R.
    fn signaling(flip: bool) -> Vec<IsNode> {
        let root_cells = |_k: usize| vec![vec![(1.0, Some(1), 0.0)], vec![(1.0, Some(2), 0.0)]];
        let root = IsNode { dims: vec![[1, 2]; 2], cells: vec![root_cells(0), root_cells(1)], leaf: 0.5 };
        let after = |o: usize| guess_node(&[PAY[0][o].to_vec(), PAY[1][o].to_vec()], &[1, 1], flip);
        vec![root, after(0), after(1)]
    }

    /// The signaling game's value by its normal form (`lp::solve_bayesian`): the reading side's
    /// pure strategies are a guess after L and one after R; type k's are L and R.
    fn signaling_lp() -> f64 {
        let mats: Vec<(Vec<f64>, usize, usize)> = (0..2)
            .map(|k| {
                let mut p = Vec::new();
                for gl in 0..2 {
                    for gr in 0..2 {
                        p.push(PAY[k][0][gl]);
                        p.push(PAY[k][1][gr]);
                    }
                }
                (p, 4, 2)
            })
            .collect();
        crate::lp::solve_bayesian(&mats, &[0.5, 0.5], 1e-9).unwrap().value()
    }

    /// The posterior moves with the other side's play: using CFR current-iteration counterfactual
    /// reach, the read matches the normal form's value (0.5417) within 0.003, the reading side's
    /// equilibrium guess after R (5/6 on type 0) within 0.03, and the Bayes posterior after R
    /// (5/11 on type 0) within 0.03 on either seat. The control: PIMC reads 0.75.
    #[test]
    fn information_sets_follow_a_signaling_games_posterior() {
        let exact = signaling_lp();
        assert!((exact - (0.5 * 0.9 + 0.5 * (0.1 * 5.0 / 6.0 + 0.6 / 6.0))).abs() < 1e-6, "{exact}");
        for flip in [false, true] {
            let game = signaling(flip);
            let mut is = is_run(&game, is_params(true), 40_000, vec![0.5, 0.5], flip);
            let v = is.root().avg_value();
            // The set after R: the node (2, k)'s, its reach read at the root's last strategies.
            let after_r = is.nodes.iter().find(|n| n.state.0 == 2).map(|n| n.set).unwrap();
            is.refresh_reach(after_r);
            let set = &is.sets[after_r as usize];
            let post: Vec<f64> = {
                let p = set.posterior();
                // In type order (the members joined in the order the descents met them).
                let mut by_type = vec![0.0; 2];
                for (i, m) in set.members.iter().enumerate() {
                    by_type[is.nodes[*m as usize].ty as usize] = p[i];
                }
                by_type
            };
            let g0 = set.avg_x();
            let root = is.root();
            let avg_reach: Vec<f64> = (0..2).map(|k| root.w[k] * root.avg_y(k)[1].max(REACH_FLOOR)).collect();
            let bayes = avg_reach[0] / (avg_reach[0] + avg_reach[1]);
            eprintln!(
                "signaling flip={flip}: IS value {v:.5} (exact {exact:.5}), bayes p(type 0 | R) {bayes:.4} (5/11 = {:.4}), cur post {:.4}, guess after R {g0:?} (5/6 = {:.4})",
                5.0 / 11.0,
                post[0],
                5.0 / 6.0
            );
            assert!((v - exact).abs() < 0.003, "flip={flip}: {v} {exact}");
            assert!((g0[0] - 5.0 / 6.0).abs() < 0.03, "flip={flip}: guess after R {g0:?}");
            assert!((bayes - 5.0 / 11.0).abs() < 0.03, "flip={flip}: bayes {bayes:.4}");
            let pimc = is_run(&game, is_params(false), 40_000, vec![0.5, 0.5], flip);
            let vp = pimc.root().avg_value();
            eprintln!("signaling flip={flip}: PIMC value {vp:.5}");
            assert!((vp - 0.75).abs() < 0.01 && (vp - exact).abs() > 0.15, "flip={flip}: {vp}");
        }
    }

    /// The root's menus change under a read (`remap_root`: the swap oracle): a kept cell's
    /// chance hangs at its new place, so its children's reach is read from the right action, and
    /// a dropped cell's carries none. The read goes on after both.
    #[test]
    fn a_remapped_root_keeps_its_childrens_reach() {
        let game = signaling(false);
        let mut env = IsEnv { nodes: &game, own: 0 };
        let [m, n] = game[0].dims[0];
        let exp = Expansion { menu: (0, 0), n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [0, 0], first: Vec::new(), value: None };
        let mut tree = Tree::new(is_params(true), (0usize, 0usize), u64::MAX, 0.5, exp, vec![0.5, 0.5], false);
        for _ in 0..200 {
            tree.batch(&mut env).unwrap();
        }
        let set_of = |t: &Tree<(usize, usize), (usize, usize)>, s: usize| t.nodes.iter().find(|n| n.state.0 == s).map(|n| n.set).unwrap();
        let (after_l, after_r) = (set_of(&tree, 1), set_of(&tree, 2));
        let reach = |t: &mut Tree<(usize, usize), (usize, usize)>, sid: u32| {
            t.refresh_reach(sid);
            let set = &t.sets[sid as usize];
            let mut by_type = vec![0.0; 2];
            for (i, m) in set.members.iter().enumerate() {
                by_type[t.nodes[*m as usize].ty as usize] = set.reach[i];
            }
            by_type
        };
        // Each type's reach of the set after column `col`: its weight times its (floored) current
        // probability of the column (the branch's weight is 1).
        let expect = |t: &Tree<(usize, usize), (usize, usize)>, col: usize| -> Vec<f64> {
            (0..2).map(|k| t.root().w[k] * t.root().y[k][col].max(REACH_FLOOR)).collect()
        };
        assert_eq!(reach(&mut tree, after_l), expect(&tree, 0));
        assert_eq!(reach(&mut tree, after_r), expect(&tree, 1));
        // Swap the columns (L and R): the cells and their chances move with them, so L's set is
        // now read from column 1. The control: column 0's probability is another number.
        tree.remap_root(&[Some(0)], &[Some(1), Some(0)], vec![0.5; 4]);
        for _ in 0..20 {
            tree.batch(&mut env).unwrap();
        }
        assert_eq!(reach(&mut tree, after_l), expect(&tree, 1));
        assert_eq!(reach(&mut tree, after_r), expect(&tree, 0));
        assert_ne!(expect(&tree, 0), expect(&tree, 1));
        // Drop L (column 1 now; R, column 0, kept): the set after L is reached by nothing.
        tree.remap_root(&[Some(0)], &[Some(0)], vec![0.5; 2]);
        assert_eq!(reach(&mut tree, after_l), vec![0.0, 0.0]);
        assert_eq!(reach(&mut tree, after_r), expect(&tree, 0));
        for _ in 0..50 {
            tree.batch(&mut env).unwrap();
        }
        assert!(tree.root().avg_value().is_finite());
    }

    /// Milestone 3-B: a replacement the reading side chooses (two options) after a turn, then a
    /// guess of the other side's type. Read as a node of the tree, the reading side's choice is one
    /// strategy over both types (one set, both types its members) and none of its probability
    /// enters the reach: after either option the posterior is the prior's half and half, and the
    /// value a half (the choice tells nothing). The control folds each type's full-information
    /// choice into the turn's branches, as the replacement nodes did before (type k "replaces"
    /// with option k): the guess's sets then hold one type each and the read reads 1.
    #[test]
    fn a_replacement_the_reading_side_chooses_is_one_strategy_and_no_reach() {
        for flip in [false, true] {
            let d = |own: usize, other: usize| if flip { [other, own] } else { [own, other] };
            // Node 1: the replacement (the reading side's two options, the other side's one).
            let choose: Vec<Vec<(f64, Option<usize>, f64)>> = (0..2).map(|r| vec![(1.0, Some(2 + r), 0.0)]).collect();
            let replace = IsNode { dims: vec![d(2, 1); 2], cells: vec![choose.clone(), choose], leaf: 0.5 };
            let guess = || guess_node(&[vec![1.0, 0.0], vec![0.0, 1.0]], &[1, 1], flip);
            let node_root = IsNode { dims: vec![[1, 1]; 2], cells: vec![vec![vec![(1.0, Some(1), 0.0)]]; 2], leaf: 0.5 };
            let game = vec![node_root, replace, guess(), guess()];
            let tree = is_run(&game, is_params(true), 6000, vec![0.5, 0.5], flip);
            let v = tree.root().avg_value();
            let set_of = |s: usize| tree.nodes.iter().find(|n| n.state.0 == s).map(|n| n.set).unwrap();
            let rs = &tree.sets[set_of(1) as usize];
            assert_eq!(rs.members.len(), 2, "flip={flip}: the replacement is one set over both types");
            for after in [2, 3] {
                let set = &tree.sets[set_of(after) as usize];
                let post = set.posterior();
                eprintln!("replacement flip={flip}: after option {}: members {} posterior {post:?}", after - 2, set.members.len());
                assert_eq!(set.members.len(), 2, "flip={flip}");
                assert!(post.iter().all(|p| (p - 0.5).abs() < 1e-9), "flip={flip}: {post:?}");
            }
            eprintln!("replacement flip={flip}: IS value {v:.5}, the replacement's strategy {:?}", rs.avg_x());
            assert!((v - 0.5).abs() < 0.01, "flip={flip}: {v}");
            // The control: each type's choice folded into the turn (type k to option k).
            let mut folded = game.iter().map(|n| IsNode { dims: n.dims.clone(), cells: n.cells.clone(), leaf: n.leaf }).collect::<Vec<_>>();
            folded[0].cells = (0..2).map(|k| vec![vec![(1.0, Some(2 + k), 0.0)]]).collect();
            let control = is_run(&folded, is_params(true), 6000, vec![0.5, 0.5], flip);
            let vc = control.root().avg_value();
            let cs = &control.sets[control.nodes.iter().find(|n| n.state.0 == 2).map(|n| n.set).unwrap() as usize];
            eprintln!("replacement flip={flip}: folded control value {vc:.5}, members after option 0 {}", cs.members.len());
            assert!((vc - 1.0).abs() < 0.01 && cs.members.len() == 1, "flip={flip}: the control was not fooled: {vc}");
        }
    }

    /// Milestone 3-B's unified menu: an environment whose reading-side menus are each type's own
    /// top two of three actions (type 0's 0 and 1, type 1's 2 and 1) leaves a set's later member
    /// without one of the set's actions (a refused cell, `is_unmapped`); given the set's first
    /// member's menu (`Env::expand_in`), it has every one. The control is the same read with the
    /// given menu ignored.
    #[test]
    fn a_sets_later_member_takes_its_first_members_menu() {
        struct MenuEnv {
            honour: bool,
        }
        impl Env for MenuEnv {
            type State = (usize, usize);
            /// The node, and the reading side's actions in menu order.
            type Menu = (usize, Vec<usize>);
            type Pending = ();
            fn key(&mut self, s: &(usize, usize)) -> u64 {
                (s.0 * 1024 + s.1) as u64
            }
            fn same(&self, a: &(usize, usize), b: &(usize, usize)) -> bool {
                a == b
            }
            fn leaves(&mut self, states: &[&(usize, usize)]) -> Result<Vec<f64>, Fault> {
                Ok(states.iter().map(|_| 0.5).collect())
            }
            fn expand(&mut self, states: &[&(usize, usize)]) -> Result<Vec<Option<Expansion<(usize, Vec<usize>)>>>, Fault> {
                self.expand_in(states, &vec![None; states.len()])
            }
            fn expand_in(
                &mut self,
                states: &[&(usize, usize)],
                own: &[Option<&(usize, Vec<usize>)>],
            ) -> Result<Vec<Option<Expansion<(usize, Vec<usize>)>>>, Fault> {
                Ok(states
                    .iter()
                    .zip(own)
                    .map(|(s, given)| {
                        let list = match given {
                            Some((_, l)) if self.honour => l.clone(),
                            _ if s.0 == 0 => vec![0],
                            _ => if s.1 == 0 { vec![0, 1] } else { vec![2, 1] },
                        };
                        let n = [list.len(), 1];
                        Some(Expansion { menu: (s.0, list), n, prior: [uniform(n[0]), uniform(1)], first_dims: [0, 0], first: Vec::new(), value: None })
                    })
                    .collect())
            }
            fn turns(&mut self, asks: &[TurnAsk<'_, (usize, usize), (usize, Vec<usize>)>]) -> Result<Vec<Turn<(usize, usize), ()>>, Fault> {
                Ok(asks
                    .iter()
                    .map(|q| {
                        let (s, k) = (q.state.0, if q.state.0 == 0 { q.k } else { q.state.1 });
                        if s == 0 {
                            Turn::Ready(Some(vec![(1.0, Next::State((1, k)))]))
                        } else {
                            let action = q.menu.1[q.a];
                            Turn::Ready(Some(vec![(1.0, Next::Done(if action == 2 * k { 1.0 } else { 0.3 }))]))
                        }
                    })
                    .collect())
            }
            fn finish(&mut self, pending: Vec<()>) -> Result<Vec<Branches<(usize, usize)>>, Fault> {
                assert!(pending.is_empty());
                Ok(Vec::new())
            }
            fn public_key(&mut self, _k: usize, _mark: u64, s: &(usize, usize)) -> u64 {
                s.0 as u64
            }
            fn public_same(&self, a: (&(usize, usize), usize, u64), b: (&(usize, usize), usize, u64)) -> bool {
                a.0 .0 == b.0 .0
            }
            fn action_keys(&self, menu: &(usize, Vec<usize>), side: usize, n: usize) -> Vec<u64> {
                if side == 0 {
                    menu.1.iter().take(n).map(|a| *a as u64).collect()
                } else {
                    (0..n as u64).collect()
                }
            }
        }
        let read = |honour: bool| {
            let mut env = MenuEnv { honour };
            let exp = Expansion { menu: (0, vec![0]), n: [1, 1], prior: [uniform(1), uniform(1)], first_dims: [0, 0], first: Vec::new(), value: None };
            // One descent a batch: a set's first member is expanded before its second.
            let params = Params { batch: 1, attempts: 1, ..is_params(true) };
            let mut tree = Tree::new(params, (0usize, 0usize), u64::MAX, 0.5, exp, vec![0.5, 0.5], false);
            for _ in 0..400 {
                tree.batch(&mut env).unwrap();
            }
            tree
        };
        let given = read(true);
        let control = read(false);
        let members = |t: &Tree<(usize, usize), (usize, Vec<usize>)>| {
            let set = t.nodes.iter().find(|n| n.state.0 == 1).map(|n| n.set).unwrap();
            t.sets[set as usize].members.iter().filter(|m| t.nodes[**m as usize].exp.is_some()).count()
        };
        eprintln!("unified menu: unmapped {} (control {}), expanded members {} / {}", given.counts.is_unmapped, control.counts.is_unmapped, members(&given), members(&control));
        assert_eq!((members(&given), members(&control)), (2, 2));
        assert_eq!(given.counts.is_unmapped, 0);
        assert!(control.counts.is_unmapped >= 1, "the control lacked nothing");
        assert_eq!(given.counts.refused_cells, 0);
    }

    /// Milestone 3-B's aligned root: one public cell drawn for several types. The other side
    /// picks one of six columns, each leading every type to one public node; with `is_align` 4
    /// the sets' minority types (all but each set's most visited) are visited more than twice as
    /// often as drawn one type at a time (the control, `is_align` 1), and the read still reads
    /// the game's value.
    #[test]
    fn an_aligned_root_resolves_one_cell_for_several_types() {
        let cols = 6usize;
        let root_cells: Vec<Vec<(f64, Option<usize>, f64)>> = (0..cols).map(|j| vec![(1.0, Some(1 + j), 0.0)]).collect();
        let mut game = vec![IsNode { dims: vec![[1, cols]; 3], cells: vec![root_cells; 3], leaf: 0.5 }];
        for j in 0..cols {
            // A guess of the type, worth a little more after the later columns.
            let bonus = 0.02 * j as f64;
            let pay: Vec<Vec<f64>> = (0..3).map(|k| (0..3).map(|g| if g == k { 0.6 + bonus } else { 0.1 }).collect()).collect();
            game.push(guess_node(&pay, &[1, 1, 1], false));
        }
        let shared = |align: usize| {
            let tree = is_run(&game, Params { is_align: align, ..is_params(true) }, 96, vec![0.5, 0.3, 0.2], false);
            let root = tree.root();
            let multi = (0..cols).filter(|&j| (0..3).filter(|&k| root.cell(k, 0, j).chance > 0).count() >= 2).count();
            let st = tree.is_stats();
            (multi, st.shared_expanded, st.minority_visits)
        };
        let (on, off) = (shared(4), shared(1));
        eprintln!("aligned root: columns two types resolved, sets two members expanded, minority visits: align 4 {on:?}, align 1 {off:?}");
        assert!(on.0 >= off.0 && on.2 > off.2, "{on:?} {off:?}");
        let tree = is_run(&game, is_params(true), 20_000, vec![0.5, 0.3, 0.2], false);
        // Every type takes column 0 (the others are worth more to the reading side), which tells
        // nothing: the reading side guesses type 0, 0.5 * 0.6 + 0.5 * 0.1.
        let v = tree.root().avg_value();
        eprintln!("aligned root: value {v:.5} (exact 0.35)");
        assert!((v - 0.35).abs() < 0.015, "{v}");
    }

    /// With one type (an open position) the information-set read is the read without it, to the
    /// bit: no set is made.
    #[test]
    fn one_type_reads_the_same_tree_with_information_sets_on() {
        let (game, _) = depth2();
        for flip in [false, true] {
            let g = if flip { transposed(&game) } else { game.clone() };
            let off = run_with(&g, is_params(false), 5000, vec![1.0], flip);
            let on = run_with(&g, is_params(true), 5000, vec![1.0], flip);
            assert!(!on.is_on && on.sets.is_empty());
            let bits = |t: &Tree<usize, ()>| -> Vec<u64> {
                let e = t.root();
                let mut out: Vec<u64> = e.avg_x().iter().chain(e.avg_y(0).iter()).map(|v| v.to_bits()).collect();
                out.push(e.avg_value().to_bits());
                out.extend(t.nodes.iter().map(|n| n.value.to_bits()));
                out
            };
            assert_eq!(bits(&off), bits(&on), "flip={flip}");
            assert_eq!((off.counts.sims, off.counts.cells_made, off.nodes.len()), (on.counts.sims, on.counts.cells_made, on.nodes.len()));
        }
    }

    /// Phase C-1: a Bayesian root whose types have menus of their own (`mask_root_columns`) reads
    /// the ragged game's value: each type's strategy on its own columns only, the LP's value and
    /// replies. The cells off a type's menu hold the column player's best (0); the control, the
    /// same tree unmasked, reads them and is fooled.
    #[test]
    fn a_bayesian_root_of_per_type_menus_reads_its_ragged_game() {
        let mut rng = Rng::new(33);
        let (kn, m, n) = (2usize, 3usize, 4usize);
        let avail = vec![vec![true, true, true, false], vec![false, true, true, true]];
        let mut mats: Vec<Vec<f64>> = (0..kn).map(|_| random_matrix(&mut rng, m, n)).map(|p| p.iter().map(|v| 0.3 + 0.7 * v).collect()).collect();
        for (k, p) in mats.iter_mut().enumerate() {
            for i in 0..m {
                for j in 0..n {
                    if !avail[k][j] {
                        p[i * n + j] = 0.0;
                    }
                }
            }
        }
        let w = vec![0.6, 0.4];
        let game = Game {
            nodes: vec![GNode {
                m,
                n,
                cells: Vec::new(),
                by_type: mats.iter().map(|p| p.iter().map(|v| vec![(1.0, None, *v)]).collect()).collect(),
                leaf: 0.5,
                prior: [uniform(m), uniform(n)],
                first: None,
            }],
        };
        let read = |masked: bool| {
            let params = Params { k0: n, ..Params::default() };
            let mut exp = expansion(&game.nodes[0]);
            exp.value = None;
            let mut tree = Tree::new(params.clone(), 0usize, 0, 0.5, exp, w.clone(), false);
            tree.table.insert(0, vec![0]);
            if masked {
                tree.mask_root_columns(avail.clone());
            }
            let mut env = GEnv { game: &game, leaves: 0 };
            for _ in 0..40_000usize.div_ceil(params.batch) {
                tree.batch(&mut env).unwrap();
            }
            tree
        };
        let ragged: Vec<(Vec<f64>, usize, usize)> = (0..kn)
            .map(|k| {
                let cols: Vec<usize> = (0..n).filter(|&j| avail[k][j]).collect();
                let p = &mats[k];
                ((0..m).flat_map(|i| cols.iter().map(move |&j| p[i * n + j])).collect(), m, cols.len())
            })
            .collect();
        let solved = crate::lp::solve_bayesian(&ragged, &w, 1e-9).unwrap();
        let tree = read(true);
        let e = tree.root();
        let ys: Vec<Vec<f64>> = (0..kn).map(|k| e.avg_y(k)).collect();
        for k in 0..kn {
            for j in 0..n {
                if !avail[k][j] {
                    assert_eq!(ys[k][j], 0.0, "type {k} plays column {j} off its menu");
                }
            }
        }
        let v = e.avg_value();
        eprintln!("ragged: value {v:.5} lp {:.5}, TV x {:.4}", solved.value(), tv(&e.avg_x(), &solved.x));
        assert!((v - solved.value()).abs() < 0.004, "{v} {}", solved.value());
        assert!(tv(&e.avg_x(), &solved.x) < 0.06, "{:?} {:?}", e.avg_x(), solved.x);
        // No masked cell was ever resolved.
        for k in 0..kn {
            for i in 0..m {
                for j in 0..n {
                    if !avail[k][j] {
                        assert_eq!(e.cell(k, i, j).chance, 0);
                    }
                }
            }
        }
        // The control: unmasked, the replies take the 0 cells and the value falls below the LP's.
        let open = read(false);
        assert!(open.root().avg_value() < solved.value() - 0.05, "{} {}", open.root().avg_value(), solved.value());
    }
}
