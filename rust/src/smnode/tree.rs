//! The tree: its nodes, the descents, the batch and the backup.

use std::collections::HashMap;

use super::exp::normalised;
use super::{
    anchored, Backup, Branches, Cell, Chance, Clock, Counts, Env, Exp, Expansion, Fault, InfoSet, Kid, Next, Params, Rng, Turn, TurnAsk,
    ALIGN_MIN,
};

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
    pub(super) sel: u64,
    pub depth: usize,
    pub exp: Option<Box<Exp<M>>>,
    /// Read as a leaf for good (no expansion).
    pub dead: bool,
    /// Its leaf or its expansion is asked in the batch under way.
    pub(super) queued: bool,
    /// Pipelining (`pipe.rs`): its leaf or its expansion is asked by the batch in flight, so the
    /// batch under way waits for it (never set with one batch at a time).
    pub(super) flying: bool,
    /// The value its parents read (the leaf's before `n_min` visits of an expanded node).
    pub value: f64,
    /// Information sets: the root type the node's position is one of, its mark
    /// (`Env::reveal`), its set (`NONE`: none) and its index among the set's members.
    pub ty: u32,
    pub mark: u64,
    pub set: u32,
    pub member: u32,
}

/// What a descent's cell gave (`Tree::take_cell`).
enum Taken {
    Stop(End),
    Next(u32),
}

/// Where a descent stopped.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum End {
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
pub(super) struct Step {
    pub(super) node: u32,
    pub(super) k: u32,
    pub(super) a: u32,
    pub(super) b: u32,
    /// The branch descended (u32::MAX: none, the cell was made or is refused).
    pub(super) branch: u32,
}

pub(super) struct Path {
    pub(super) steps: Vec<Step>,
    pub(super) end: End,
}

pub struct Tree<S, M> {
    pub params: Params,
    pub nodes: Vec<Node<S, M>>,
    pub chances: Vec<Chance>,
    pub(super) table: HashMap<u64, Vec<u32>>,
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
    /// The last batch's leaves (`Params::leaf_split`: the guess of a batch's whole).
    leaf_hint: usize,
    /// Adaptive `skip_done` (`Params::skip_min_still`): the batches' share of descents that
    /// stopped with nothing to evaluate, a running mean (each batch weighs `STILL_RATE_WEIGHT`).
    pub still_rate: f64,
    /// Adaptive `skip_done`: the root is an endgame (the environment's say; the gate opens on
    /// it whatever the still rate).
    pub endgame: bool,
    /// The pool a node of several types runs its RM+ on (`Exp::rm_plus_crew`), None: one thread.
    pub pool: Option<&'static crate::par::Pool>,
    /// A node's RM+ runs on the pool from this many cells (`CREW_MIN_CELLS`) and types
    /// (`CREW_MIN_TYPES`).
    pub crew_min_cells: usize,
    pub crew_min_types: usize,
}

/// A node's RM+ runs on the pool's threads (`Exp::rm_plus_crew`) from this many cells (types
/// times widths) and `CREW_MIN_TYPES` types; smaller ones on one thread.
/// Below 8 types (e.g. OTS bench completions with K <= 6), spinning up the crew adds overhead
/// without beating single-threaded RM+ at 8 threads.
pub const CREW_MIN_CELLS: usize = 8192;
pub const CREW_MIN_TYPES: usize = 8;

/// `Tree::still_rate`: a batch's still share weighs this in the running mean.
pub const STILL_RATE_WEIGHT: f64 = 0.25;

/// The tree, handed to a team's member 0 (`Tree::land`), which is the asking thread itself
/// (`par::Pool::team`): it never reaches another thread.
struct AskerOnly<T>(*mut T);

// SAFETY: see the type's documentation; only member 0 dereferences it.
unsafe impl<T> Sync for AskerOnly<T> {}

impl<T> AskerOnly<T> {
    /// The pointer. Closures call this rather than naming `.0` (which would capture the field
    /// alone, not `Sync`).
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Lets a crew's other members go when member 0 is done, or unwinds.
pub(super) struct StopCrew<'a>(pub(super) &'a crate::par::Crew);

impl Drop for StopCrew<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

pub const ROOT: u32 = 0;
pub(super) const NONE: u32 = u32::MAX;
/// A cell whose turn the batch finishes (`Turn::Pending`).
pub(super) const PENDING: u32 = u32::MAX;
/// A cell a descent asked to resolve: (node, cell index, depth, k, a, b).
pub(super) type Ask = (u32, usize, usize, usize, usize, usize);

/// A cell whose turn is pending (`Env::finish`): its node, index, depth, (k, a, b) and token.
pub(super) type Pend<P> = (u32, usize, usize, (usize, usize, usize), P);

/// A batch's leaves on their way (`Tree::leaves_out`, `Tree::leaves_in`).
#[derive(Default)]
struct Leaves {
    /// The leaves of the batch's queue asked so far.
    asked: usize,
    /// Their values answered so far, in the queue's order.
    values: Vec<f64>,
    /// A request is in flight (`Env::leaves_send` returned None).
    flying: bool,
    requests: u64,
    /// Installed already (all answered at once).
    taken: bool,
    /// Requests whose leaves were read and dropped, and those leaves (`Tree::batch`'s fallback).
    dropped: (u64, usize),
}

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
            leaf_hint: 0,
            still_rate: 0.0,
            endgame: false,
            pool: None,
            crew_min_cells: CREW_MIN_CELLS,
            crew_min_types: CREW_MIN_TYPES,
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
            flying: false,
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

    pub(super) fn install(&mut self, at: u32, exp: Expansion<M>, w: Vec<f64>, flip: bool, width: [usize; 2], widens: bool) {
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
            vals: Vec::new(),
            act: [vec![0; width[0]], vec![0; width[1]]],
            fl: [Vec::new(), Vec::new()],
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
        let mut vals = Vec::with_capacity(kn * width[0] * width[1]);
        for k in 0..kn {
            for a in 0..width[0] {
                for b in 0..width[1] {
                    let refused = e.unmapped(own, a, b);
                    vals.push(if refused { leaf_own } else { e.first_value(k, a, b, leaf_own) });
                    cells.push(Cell { n: 0, chance: 0, refused, sum: 0.0 });
                }
            }
        }
        e.cells = cells;
        e.vals = vals;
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
        let mut vals = Vec::with_capacity(kn * m * n);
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
                            cells.push(c);
                            vals.push(e.val(k, *a, *b));
                        }
                        _ => {
                            cells.push(Cell { n: 0, chance: 0, refused: false, sum: 0.0 });
                            vals.push(first[(k * m + i) * n + j] as f64);
                        }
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
        e.vals = vals;
        e.n = [m, n];
        e.width = [m, n];
        e.first_dims = [m, n];
        e.first = first;
        e.prior = [vec![1.0 / m as f64; m], vec![1.0 / n as f64; n]];
        e.act = [act0, act1];
        // Remapped with nothing in flight (the batches land first): no descent is counted.
        if !e.fl[0].is_empty() || !e.fl[1].is_empty() {
            e.fl = [vec![0; m], vec![0; n]];
        }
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

    fn kid_value(&self, kid: Kid) -> f64 {
        match kid {
            Kid::Done(v) => v,
            Kid::Node(c) => self.nodes[c as usize].value,
        }
    }

    /// `Params::skip_done`: whether a descent into `kid` can still do anything -- not a finished
    /// game, not a dead or decided node, not an evaluated node it may not expand (`max_depth`).
    /// A node whose leaf or expansion is in flight is live: the wait is a moment's.
    pub(super) fn kid_live(&self, kid: Kid) -> bool {
        match kid {
            Kid::Done(_) => false,
            Kid::Node(c) => {
                let node = &self.nodes[c as usize];
                if node.dead {
                    return false;
                }
                match &node.exp {
                    Some(e) => !e.decided,
                    None => node.leaf.is_nan() || node.flying || node.depth < self.params.max_depth,
                }
            }
        }
    }

    /// In-flight damping (`Params::vloss`): whether a descent's draw at node `at` is damped and
    /// counted in flight (not at an information set's member, nor at an information-set root:
    /// their draws are the sets'). Its backup releases it under the same test.
    #[inline]
    pub(super) fn damps(&self, at: u32) -> bool {
        self.params.vloss > 0.0 && !(at == ROOT && self.is_on) && self.nodes[at as usize].set == NONE
    }

    /// Adaptive `skip_done`: whether the still rate or an endgame opens the gate
    /// (`Params::skip_min_still`; 0: open).
    #[inline]
    fn skip_open(&self) -> bool {
        self.params.skip_min_still <= 0.0 || self.endgame || self.still_rate >= self.params.skip_min_still
    }

    /// The descents in flight a path counted (`damps`) released: its backup's, or a batch's let
    /// go without one (`Tree::unselect`).
    pub(super) fn release(&mut self, path: &Path) {
        if self.params.vloss <= 0.0 {
            return;
        }
        for step in &path.steps {
            if !self.damps(step.node) {
                continue;
            }
            let e = self.nodes[step.node as usize].exp.as_mut().expect("expanded");
            for (side, i) in [(0usize, step.a as usize), (1usize, step.b as usize)] {
                if let Some(f) = e.fl[side].get_mut(i) {
                    debug_assert!(*f > 0, "a descent released twice");
                    *f = f.saturating_sub(1);
                }
            }
        }
    }

    /// A descent let go without its backup (`Tree::lanes_abandon`): its in-flight marks released
    /// and its virtual visits taken back (each step's selection, type and actions), so the node
    /// counts read as if it was never selected. Lanes read no information sets.
    pub(super) fn unselect(&mut self, path: &Path) {
        debug_assert!(!self.is_on, "an information-set descent let go");
        self.release(path);
        for step in &path.steps {
            let node = &mut self.nodes[step.node as usize];
            node.sel = node.sel.saturating_sub(1);
            let e = node.exp.as_mut().expect("expanded");
            let (k, a, b) = (step.k as usize, step.a as usize, step.b as usize);
            if let Some(t) = e.types.get_mut(k) {
                *t = t.saturating_sub(1);
            }
            for (side, i) in [(0usize, a), (1usize, b)] {
                if let Some(n) = e.act[side].get_mut(i) {
                    *n = n.saturating_sub(1);
                }
            }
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
            flying: false,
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
    pub(super) fn sample_masked(rng: &mut Rng, x: &[f64], prior: &[f64], act: &[u32], n: f64, gamma: f64, mask: Option<&[bool]>) -> usize {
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

    /// `sample_masked` with each index's weight divided by `1 + vloss * fl[a]` (`Params::vloss`)
    /// and the weights renormalised; one draw of `rng` as `sample_masked`'s (with nothing damped,
    /// its draw to the bit). Whether a weight was damped is the second answer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_damped(
        rng: &mut Rng,
        x: &[f64],
        prior: &[f64],
        act: &[u32],
        n: f64,
        gamma: f64,
        mask: Option<&[bool]>,
        fl: &[u32],
        vloss: f64,
    ) -> (usize, bool) {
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
        let mut damped = false;
        let mut p = vec![0.0; w];
        let mut sum = 0.0;
        for a in 0..w {
            let mut v = (1.0 - gamma) * x[a] + gamma * e[a] / total;
            let f = fl.get(a).copied().unwrap_or(0);
            if f > 0 && v > 0.0 {
                v /= 1.0 + vloss * f as f64;
                damped = true;
            }
            p[a] = v;
            sum += v;
        }
        // Undamped, the plain draw to the bit (`sample_masked` reads its weights unscaled).
        let u = if damped { rng.unit() * sum } else { rng.unit() };
        let mut acc = 0.0;
        let mut last = 0;
        for (a, v) in p.iter().enumerate() {
            if *v > 0.0 {
                last = a;
            }
            acc += v;
            if u < acc {
                return (a, damped);
            }
        }
        (last, damped)
    }

    /// One descent from the root: the selections it made (counted at once: virtual visits)
    /// and where it stopped.
    fn descend(
        &mut self,
        leaf_q: &mut Vec<u32>,
        exp_q: &mut Vec<u32>,
        asks: &mut Vec<Ask>,
    ) -> Result<Path, Fault> {
        let mut at = ROOT;
        let mut steps: Vec<Step> = Vec::new();
        let p = self.params.clone();
        let end = loop {
            let node = &mut self.nodes[at as usize];
            if node.flying {
                // Pipelining: the batch in flight asked this node's leaf or expansion; the
                // descent waits for it as for a pending cell (it replays known values).
                self.counts.pipe_waits += 1;
                break End::Still;
            }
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
            let (a, b) = if node.set == NONE && p.vloss > 0.0 {
                // In-flight damping (`Params::vloss`): each side's draw against its descents in
                // flight here; then this descent's own counted (released at its backup).
                if e.fl[0].len() != e.width[0] {
                    e.fl[0].resize(e.width[0], 0);
                }
                if e.fl[1].len() != e.width[1] {
                    e.fl[1].resize(e.width[1], 0);
                }
                let (a, da) = Self::sample_damped(&mut self.rng, &e.x, &e.prior[0], &e.act[0], big_n, gamma, None, &e.fl[0], p.vloss);
                let mask = e.col_avail.as_ref().map(|avail| &avail[k][..]);
                let (b, db) = Self::sample_damped(&mut self.rng, &e.y[k], &e.prior[1], &e.act[1], big_n, gamma, mask, &e.fl[1], p.vloss);
                e.fl[0][a] += 1;
                e.fl[1][b] += 1;
                self.counts.damped += da as u64 + db as u64;
                (a, b)
            } else if node.set == NONE {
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
        asks: &mut Vec<Ask>,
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
        // Stratified: the branch with the fewest descents for its weight (`Params::skip_done`:
        // among the live ones while there is one).
        let ci = (cell.chance - 1) as usize;
        let best = {
            let chance = &self.chances[ci];
            let skip = self.params.skip_done && self.params.backup == Backup::Nash && !self.is_on;
            let mut any_live = skip && chance.kids.iter().any(|(w, kid, _)| *w > 0.0 && self.kid_live(*kid));
            if any_live && (self.params.skip_min_live > 0.0 || self.params.skip_min_still > 0.0) {
                // Adaptive: only where the live children weigh enough and the batches stall.
                let any_done = chance.kids.iter().any(|(w, kid, _)| *w > 0.0 && !self.kid_live(*kid));
                if any_done {
                    let live_w: f64 = chance.kids.iter().filter(|(w, kid, _)| *w > 0.0 && self.kid_live(*kid)).map(|(w, _, _)| *w).sum();
                    let total_w: f64 = chance.kids.iter().filter(|(w, _, _)| *w > 0.0).map(|(w, _, _)| *w).sum();
                    let share = if total_w > 0.0 { live_w / total_w } else { 0.0 };
                    if share < self.params.skip_min_live || !self.skip_open() {
                        any_live = false;
                        self.counts.skip_gated += 1;
                    }
                }
            }
            let mut best = 0;
            let mut low = f64::INFINITY;
            let mut passed = false;
            for (i, (w, kid, n)) in chance.kids.iter().enumerate() {
                if *w <= 0.0 {
                    continue;
                }
                if any_live && !self.kid_live(*kid) {
                    passed = true;
                    continue;
                }
                let r = *n as f64 / w;
                if r < low {
                    low = r;
                    best = i;
                }
            }
            (best, passed)
        };
        let (best, passed) = best;
        if passed {
            self.counts.skips += 1;
        }
        let chance = &mut self.chances[ci];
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

    /// Cell `cell` (k, a, b) of node `at` made of its turn's `branches` (its new children's
    /// leaves queued), or refused (None): whether it was made. The cell is found by (k, a, b):
    /// a pipelined step backs the batch in flight up before its own pending cells are made
    /// (`pipe_step`), and a backup can widen the node, which moves its cells' indices.
    fn make_cell<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        at: u32,
        depth: usize,
        cell: (usize, usize, usize),
        branches: Branches<S>,
        leaf_q: &mut Vec<u32>,
    ) -> bool {
        self.make_cell_from(env, at, depth, cell, branches, leaf_q, None)
    }

    /// `make_cell`; with `ords` (lanes, `lanes.rs`), each child queued for its leaf noted by its
    /// ordinal among the batch's state branches (the counter `ords.0` runs over them).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn make_cell_from<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        at: u32,
        depth: usize,
        cell: (usize, usize, usize),
        branches: Branches<S>,
        leaf_q: &mut Vec<u32>,
        mut ords: Option<(&mut usize, &mut Vec<usize>)>,
    ) -> bool {
        let idx = self.nodes[at as usize].exp.as_ref().expect("expanded").at(cell.0, cell.1, cell.2);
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
                        if let Some((ord, list)) = ords.as_mut() {
                            list.push(**ord);
                        }
                    }
                    if let Some((ord, _)) = ords.as_mut() {
                        **ord += 1;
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
        let mut leaf_q: Vec<u32> = Vec::new();
        let mut exp_q: Vec<u32> = Vec::new();
        let made_before = self.counts.cells_made;
        let mut asks: Vec<Ask> = Vec::new();
        let paths = self.select(&mut leaf_q, &mut exp_q, &mut asks)?;
        // The expansions are known once the descents are made: started now, their request is
        // read while the turns are resolved (without information sets: a set's later members
        // wait for its first member's menu).
        if self.params.overlap && !self.is_on && !exp_q.is_empty() {
            self.expand_start(env, &exp_q)?;
        }
        if !self.params.leaf_overlap || self.is_on {
            self.resolve(env, &asks, &mut leaf_q)?;
            if !leaf_q.is_empty() {
                let clock = std::time::Instant::now();
                let states: Vec<&S> = leaf_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
                let values = env.leaves(&states)?;
                self.take_leaves(&leaf_q, values)?;
                self.clock.leaves += clock.elapsed().as_secs_f64() * 1e6;
            }
            let had_exp = !exp_q.is_empty();
            if had_exp {
                self.expand_all(env, exp_q)?;
            }
            return Ok(self.land(&paths, !leaf_q.is_empty(), had_exp, made_before));
        }
        // The leaves go to the server as soon as they are known and are read last: those of the
        // ready cells before the post-faint replacements are scored (`leaf_split`), the others
        // once the cells are made; the expansions are read while the card scores them.
        let pend = self.resolve_turns(env, &asks, &mut leaf_q)?;
        let mut leaves = Leaves::default();
        if self.params.leaf_split && !pend.is_empty() && !leaf_q.is_empty() {
            // Sent early only where the server would answer them as in the whole batch (the
            // last batch's count its guess).
            let states: Vec<&S> = leaf_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
            if env.leaves_alike(&states, leaf_q.len().max(self.leaf_hint)) {
                self.leaves_out(env, &leaf_q, &mut leaves, false)?;
            }
        }
        self.resolve_pending(env, pend, &mut leaf_q)?;
        let (early, n) = (leaves.asked, leaf_q.len());
        if early > 0 && early < n {
            let states: Vec<&S> = leaf_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
            if !(env.leaves_alike(&states[..early], n) && env.leaves_alike(&states[early..], n)) {
                // A part not answered as in the whole: its answer dropped, the whole asked in one.
                if leaves.flying {
                    env.leaves_receive()?;
                }
                leaves = Leaves { dropped: (leaves.requests, early), ..Leaves::default() };
                self.counts.leaf_resends += 1;
            }
        }
        self.leaf_hint = n;
        self.leaves_out(env, &leaf_q, &mut leaves, true)?;
        let had_exp = !exp_q.is_empty();
        if had_exp {
            self.expand_all(env, exp_q)?;
        }
        self.leaves_in(env, &leaf_q, leaves)?;
        Ok(self.land(&paths, !leaf_q.is_empty(), had_exp, made_before))
    }

    /// The leaves of `leaf_q` not asked yet (`leaves.asked` on) asked (`Env::leaves_send`), a
    /// request in flight read first. The `last` request of a batch whose leaves are all
    /// answered at once installs them now, where one batch at a time does.
    fn leaves_out<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, leaf_q: &[u32], leaves: &mut Leaves, last: bool) -> Result<(), Fault> {
        if leaves.asked == leaf_q.len() {
            return Ok(());
        }
        let clock = std::time::Instant::now();
        if leaves.flying {
            // One request in flight on the second connection at a time.
            leaves.values.extend(env.leaves_receive()?);
            leaves.flying = false;
        }
        let states: Vec<&S> = leaf_q[leaves.asked..].iter().map(|&id| &self.nodes[id as usize].state).collect();
        match env.leaves_send(&states)? {
            Some(values) => leaves.values.extend(values),
            None => leaves.flying = true,
        }
        leaves.asked = leaf_q.len();
        leaves.requests += 1;
        if last && !leaves.flying {
            // All answered at once: installed where one batch at a time installs them.
            self.take_leaves_of(env, leaf_q, leaves)?;
        }
        self.clock.leaves += clock.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// The batch's leaves read (the request in flight) and installed.
    fn leaves_in<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, leaf_q: &[u32], mut leaves: Leaves) -> Result<(), Fault> {
        if leaf_q.is_empty() || leaves.taken {
            return Ok(());
        }
        let clock = std::time::Instant::now();
        if leaves.flying {
            leaves.values.extend(env.leaves_receive()?);
            leaves.flying = false;
        }
        self.take_leaves_of(env, leaf_q, &mut leaves)?;
        self.clock.leaves += clock.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// The batch's leaves installed from `leaves`, counted as the one request they stand for
    /// (`Env::leaves_joined` told of the others).
    fn take_leaves_of<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, leaf_q: &[u32], leaves: &mut Leaves) -> Result<(), Fault> {
        self.take_leaves(leaf_q, std::mem::take(&mut leaves.values))?;
        leaves.taken = true;
        let (dropped, dropped_leaves) = leaves.dropped;
        if leaves.requests > 1 {
            self.counts.leaf_splits += 1;
        }
        let extra = leaves.requests - 1 + dropped;
        if extra > 0 || dropped_leaves > 0 {
            env.leaves_joined(extra, dropped_leaves);
        }
        Ok(())
    }

    /// A batch's descents: `params.batch` productive ones, `attempts` times as many at most.
    pub(super) fn select(&mut self, leaf_q: &mut Vec<u32>, exp_q: &mut Vec<u32>, asks: &mut Vec<Ask>) -> Result<Vec<Path>, Fault> {
        let started = std::time::Instant::now();
        let mut paths = Vec::with_capacity(self.params.batch);
        let want = self.params.batch.max(1);
        let cap = want * self.params.attempts.max(1);
        let mut productive = 0usize;
        self.plan.clear();
        self.group.clear();
        while productive < want && paths.len() < cap {
            let path = self.descend(leaf_q, exp_q, asks)?;
            if path.end == End::Still {
                self.counts.still += 1;
            } else {
                productive += 1;
            }
            paths.push(path);
        }
        if self.params.skip_min_still > 0.0 && !paths.is_empty() {
            let rate = (paths.len() - productive) as f64 / paths.len() as f64;
            self.still_rate += STILL_RATE_WEIGHT * (rate - self.still_rate);
        }
        self.clock.select += started.elapsed().as_secs_f64() * 1e6;
        Ok(paths)
    }

    /// The expansions of `exp_q` started (`Env::expand_early`).
    pub(super) fn expand_start<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, exp_q: &[u32]) -> Result<(), Fault> {
        let clock = std::time::Instant::now();
        let states: Vec<&S> = exp_q.iter().map(|&id| &self.nodes[id as usize].state).collect();
        if env.expand_early(&states)? {
            self.counts.overlapped += 1;
        }
        self.clock.expand += clock.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// The batch's cells resolved (`Env::turns`, then its pending turns `Env::finish`ed together)
    /// and made, their new children's leaves queued in `leaf_q`.
    pub(super) fn resolve<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, asks: &[Ask], leaf_q: &mut Vec<u32>) -> Result<(), Fault> {
        let pend = self.resolve_turns(env, asks, leaf_q)?;
        self.resolve_pending(env, pend, leaf_q)
    }

    /// `resolve`'s first half: the cells' turns, the ready ones made; the pending ones returned.
    pub(super) fn resolve_turns<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        asks: &[Ask],
        leaf_q: &mut Vec<u32>,
    ) -> Result<Vec<Pend<E::Pending>>, Fault> {
        let mut pend: Vec<Pend<E::Pending>> = Vec::new();
        if !asks.is_empty() {
            let clock = std::time::Instant::now();
            let got = {
                let list = self.turn_asks(asks);
                env.turns(&list)?
            };
            pend = self.take_turns(env, asks, got, leaf_q)?;
            self.clock.turns += clock.elapsed().as_secs_f64() * 1e6;
        }
        Ok(pend)
    }

    /// The batch's cells as `Env::turns` reads them.
    pub(super) fn turn_asks(&self, asks: &[Ask]) -> Vec<TurnAsk<'_, S, M>> {
        asks.iter()
            .map(|&(at, _, depth, k, a, b)| {
                let node = &self.nodes[at as usize];
                let e = node.exp.as_ref().expect("expanded");
                // A member's reading side: its own menu's index (`own_map`).
                let (a, b) = e.menu_index(self.own_side, a, b);
                TurnAsk { state: &node.state, menu: &e.menu, depth, k, a, b }
            })
            .collect()
    }

    /// The cells' turns (`Env::turns`' answer, in its order): the ready ones made, the pending
    /// ones returned.
    pub(super) fn take_turns<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        asks: &[Ask],
        got: Vec<Turn<S, E::Pending>>,
        leaf_q: &mut Vec<u32>,
    ) -> Result<Vec<Pend<E::Pending>>, Fault> {
        if got.len() != asks.len() {
            return Err(serde_json::json!({ "fault": "the turns were answered another count" }));
        }
        let mut pend: Vec<Pend<E::Pending>> = Vec::new();
        for (&(at, idx, depth, k, a, b), turn) in asks.iter().zip(got) {
            match turn {
                Turn::Ready(branches) => {
                    if !self.make_cell(env, at, depth, (k, a, b), branches, leaf_q) {
                        self.counts.still += 1;
                    }
                }
                Turn::Pending(token) => pend.push((at, idx, depth, (k, a, b), token)),
            }
        }
        Ok(pend)
    }

    /// `resolve`'s second half: the pending turns finished together (`Env::finish`) and made.
    pub(super) fn resolve_pending<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        pend: Vec<Pend<E::Pending>>,
        leaf_q: &mut Vec<u32>,
    ) -> Result<(), Fault> {
        if !pend.is_empty() {
            let clock = std::time::Instant::now();
            type Place = (u32, usize, usize, (usize, usize, usize));
            let (places, tokens): (Vec<Place>, Vec<E::Pending>) =
                pend.into_iter().map(|(at, idx, depth, cell, token)| ((at, idx, depth, cell), token)).unzip();
            let done = env.finish(tokens)?;
            self.take_pending(env, places, done, leaf_q)?;
            self.clock.turns += clock.elapsed().as_secs_f64() * 1e6;
        }
        Ok(())
    }

    /// The pending cells made of their finished turns (`Env::finish`'s answer, in its order).
    pub(super) fn take_pending<E: Env<State = S, Menu = M>>(
        &mut self,
        env: &mut E,
        places: Vec<(u32, usize, usize, (usize, usize, usize))>,
        done: Vec<Branches<S>>,
        leaf_q: &mut Vec<u32>,
    ) -> Result<(), Fault> {
        if done.len() != places.len() {
            return Err(serde_json::json!({ "fault": "the pending turns were answered another count" }));
        }
        for ((at, _, depth, cell), branches) in places.into_iter().zip(done) {
            self.make_cell(env, at, depth, cell, branches, leaf_q);
        }
        Ok(())
    }

    /// The leaves of `leaf_q` take their values (`Env::leaves`' answer, in its order).
    pub(super) fn take_leaves(&mut self, leaf_q: &[u32], values: Vec<f64>) -> Result<(), Fault> {
        if values.len() != leaf_q.len() {
            return Err(serde_json::json!({ "fault": "the leaves were answered another count" }));
        }
        for (&id, v) in leaf_q.iter().zip(values) {
            let node = &mut self.nodes[id as usize];
            node.leaf = v;
            node.value = v;
            node.visits = node.visits.max(1);
            node.queued = false;
            node.flying = false;
        }
        self.counts.leaf_evals += leaf_q.len() as u64;
        self.counts.leaf_requests += 1;
        Ok(())
    }

    /// The nodes of `exp_q` expanded (a request a pass) and installed.
    pub(super) fn expand_all<E: Env<State = S, Menu = M>>(&mut self, env: &mut E, exp_q: Vec<u32>) -> Result<(), Fault> {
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
                self.nodes[id as usize].flying = false;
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
        Ok(())
    }

    /// Lanes (`lanes.rs`): the nodes of `exp_q` take the expansions a lane made of them, as
    /// `expand_all` installs one pass (no information sets: a lane's tree has none).
    pub(super) fn install_expansions(&mut self, exp_q: &[u32], got: Vec<Option<Expansion<M>>>) -> Result<(), Fault> {
        if got.len() != exp_q.len() {
            return Err(serde_json::json!({ "fault": "the expansions were answered another count" }));
        }
        let k0 = self.params.k0;
        let clock = std::time::Instant::now();
        for (&id, exp) in exp_q.iter().zip(got) {
            self.nodes[id as usize].queued = false;
            self.nodes[id as usize].flying = false;
            match exp {
                None => self.nodes[id as usize].dead = true,
                Some(exp) => {
                    let width = [k0.min(exp.n[0]), k0.min(exp.n[1])];
                    self.install(id, exp, vec![1.0], false, width, true);
                }
            }
        }
        self.counts.expansions += exp_q.len() as u64;
        self.counts.expand_requests += 1;
        self.clock.backup += clock.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// The batch's paths backed up in order and the batch counted: whether it did anything
    /// (evaluated leaves, expanded, or made cells since `made_before`).
    pub(super) fn land(&mut self, paths: &[Path], leaves: bool, had_exp: bool, made_before: u64) -> bool {
        self.land_paths(paths);
        self.land_busy(leaves, had_exp, made_before)
    }

    /// `land`'s backups: the batch's paths backed up in order and the batch counted.
    pub(super) fn land_paths(&mut self, paths: &[Path]) {
        let clock = std::time::Instant::now();
        match self.crew_pool(paths) {
            None => {
                for path in paths {
                    self.backup(path, None);
                }
            }
            Some(pool) => {
                // The root's RM+ on the pool's threads (`Exp::rm_plus_crew`), the paths backed up
                // in order on this one, the other members waiting between the root's phases.
                let crew = crate::par::Crew::new(pool.threads());
                let tree = AskerOnly(self as *mut Self);
                pool.team(&|member| {
                    if member == 0 {
                        let _stop = StopCrew(&crew);
                        // SAFETY: member 0 is this thread (`AskerOnly`), and `self` is not used
                        // otherwise until the team is done.
                        let tree = unsafe { &mut *tree.get() };
                        for path in paths {
                            tree.backup(path, Some(&crew));
                        }
                    } else {
                        crew.serve(member);
                    }
                });
            }
        }
        self.clock.backup += clock.elapsed().as_secs_f64() * 1e6;
        self.counts.batches += 1;
        self.counts.sims += paths.len() as u64;
    }

    /// `land`'s verdict: whether the batch did anything (evaluated leaves, expanded, or cells
    /// made since `made_before`, the next batch's among them under pipelining).
    pub(super) fn land_busy(&mut self, leaves: bool, had_exp: bool, made_before: u64) -> bool {
        let busy = leaves || had_exp || self.counts.cells_made > made_before;
        if !busy {
            self.counts.idle_batches += 1;
        }
        busy
    }

    /// The sample a stopped descent returns (`Backup::Sample`'s; side 0's).
    pub(super) fn end_value(&self, path: &Path) -> f64 {
        match path.end {
            End::Leaf(id) | End::Expand(id) => self.nodes[id as usize].value,
            End::Made | End::Still => match path.steps.last() {
                None => self.nodes[ROOT as usize].value,
                Some(s) => {
                    let e = self.nodes[s.node as usize].exp.as_ref().expect("expanded");
                    let cell = e.cell(s.k as usize, s.a as usize, s.b as usize);
                    let value = e.val(s.k as usize, s.a as usize, s.b as usize);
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
                        1.0 - value
                    } else {
                        value
                    }
                }
            },
        }
    }

    pub(super) fn chance_value(&self, chance: u32) -> f64 {
        self.chances[(chance - 1) as usize].kids.iter().map(|(w, kid, _)| w * self.kid_value(*kid)).sum()
    }

    /// The pool a batch's backups run the root's RM+ on: a root of several types and
    /// `CREW_MIN_CELLS` cells or more that the paths pass through, with a pool of two threads or
    /// more, outside a map.
    fn crew_pool(&self, paths: &[Path]) -> Option<&'static crate::par::Pool> {
        let pool = self.pool.filter(|p| p.threads() > 1 && !crate::par::in_map())?;
        let e = self.nodes[ROOT as usize].exp.as_ref()?;
        let big = e.kn() >= self.crew_min_types.max(2)
            && e.own_map.is_none()
            && e.kn() * e.width[0] * e.width[1] >= self.crew_min_cells;
        (big && paths.iter().any(|p| !p.steps.is_empty())).then_some(pool)
    }

    fn backup(&mut self, path: &Path, crew: Option<&crate::par::Crew>) {
        self.release(path);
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
                            e.vals[idx] = own(v);
                        }
                    }
                }
                Backup::Sample => {
                    if sample.is_finite() {
                        cell.sum += own(sample);
                        e.vals[idx] = cell.sum / cell.n as f64;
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
                if e.kn() >= 2 {
                    let clock = std::time::Instant::now();
                    match crew {
                        Some(crew)
                            if e.kn() >= self.crew_min_types.max(2)
                                && e.kn() * e.width[0] * e.width[1] >= self.crew_min_cells =>
                        {
                            e.rm_plus_crew(iters, power, crew);
                            self.counts.crew_rm += 1;
                        }
                        _ => e.rm_plus(iters, power),
                    }
                    self.clock.backup_types += clock.elapsed().as_secs_f64() * 1e6;
                } else {
                    e.rm_plus(iters, power);
                }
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
                        read.push(((k, a, b), e.val(k, a, b)));
                    } else if c.refused {
                        refused.push((k, a, b));
                    }
                }
            }
        }
        (read, refused)
    }

    /// `root_cells` with each resolved cell's visits (root-parallel M-SM's merge weighs the
    /// trees' values by them).
    #[allow(clippy::type_complexity)]
    pub fn root_cell_counts(&self) -> (Vec<((usize, usize, usize), u32, f64)>, Vec<(usize, usize, usize)>) {
        let e = self.root();
        let mut read = Vec::new();
        let mut refused = Vec::new();
        for k in 0..e.kn() {
            for a in 0..e.width[0] {
                for b in 0..e.width[1] {
                    let c = e.cell(k, a, b);
                    if c.chance > 0 && c.chance != PENDING && c.n > 0 {
                        read.push(((k, a, b), c.n, e.val(k, a, b)));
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
pub(super) fn decided_at<M>(e: &Exp<M>, below: f64) -> bool {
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
                let v = e.val(k, a, b);
                if v * (1.0 - v) >= below {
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
