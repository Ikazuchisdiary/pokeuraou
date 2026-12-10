//! A node's expansion: its menus, priors, cells and the per-node RM+ on its matrix.

use super::tree::NONE;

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

/// A cell's counts and marks; its value is `Exp::vals` (kept apart so RM+, which reads every value
/// and nothing else, scans dense `f64`s).
#[derive(Clone, Copy)]
pub struct Cell {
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
    pub(super) first_dims: [usize; 2],
    pub(super) first: Vec<f32>,
    /// `[K][width0][width1]`.
    pub cells: Vec<Cell>,
    /// The cells' values, `[K][width0][width1]` as `cells` (the node's orientation).
    pub vals: Vec<f64>,
    /// Selections of each action (virtual visits included).
    pub(super) act: [Vec<u32>; 2],
    /// In-flight damping (`Params::vloss`): each action's descents selected and not yet backed
    /// up (empty until a damped draw at the node).
    pub(super) fl: [Vec<u32>; 2],
    /// Selections of each type.
    pub(super) types: Vec<u64>,
    pub(super) r0: Vec<f64>,
    pub(super) s0: Vec<f64>,
    pub x: Vec<f64>,
    pub(super) r1: Vec<Vec<f64>>,
    pub(super) s1: Vec<Vec<f64>>,
    pub y: Vec<Vec<f64>>,
    pub(super) t: f64,
    pub decided: bool,
    /// Whether the node's width may grow (not the root's: its menus are the read's).
    pub(super) widens: bool,
    /// An information set's member: the reading side's action `i` (the set's order) is its
    /// menu's `own_map[i]` (`NONE`: not in its menu, a refused cell). None: not a member.
    pub(super) own_map: Option<Vec<u32>>,
    /// Information sets, the root: each type's selections of each column (its exploration's
    /// counts; empty elsewhere).
    pub(super) tact: Vec<Vec<u32>>,
    /// Phase C-1, the root of a CTS read: `col_avail[k][b]` whether type k's own menu holds
    /// column b (its strategy, regrets and draws are on those columns only; the others' cells
    /// are refused). None: every type plays every column.
    pub(super) col_avail: Option<Vec<Vec<bool>>>,
}

impl<M> Exp<M> {
    pub(super) fn kn(&self) -> usize {
        self.w.len()
    }

    /// Whether type k plays column b (`col_avail`).
    #[inline]
    pub(super) fn col_ok(&self, k: usize, b: usize) -> bool {
        self.col_avail.as_ref().is_none_or(|a| a.get(k).and_then(|r| r.get(b)).copied().unwrap_or(false))
    }

    /// Type k's uniform strategy over the columns it plays.
    pub(super) fn col_uniform(&self, k: usize, w1: usize) -> Vec<f64> {
        col_uniform_of(&self.col_avail, k, w1)
    }

    #[inline]
    pub(super) fn at(&self, k: usize, a: usize, b: usize) -> usize {
        (k * self.width[0] + a) * self.width[1] + b
    }

    pub fn cell(&self, k: usize, a: usize, b: usize) -> &Cell {
        &self.cells[self.at(k, a, b)]
    }

    /// Cell (k, a, b)'s value.
    #[inline]
    pub fn val(&self, k: usize, a: usize, b: usize) -> f64 {
        self.vals[self.at(k, a, b)]
    }

    pub(super) fn first_value(&self, k: usize, a: usize, b: usize, leaf: f64) -> f64 {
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
    pub(super) fn unmapped(&self, own: usize, a: usize, b: usize) -> bool {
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

    /// The value of the average strategies: `sum_k w_k x' M_k y_k` (no allocation below
    /// `STACK_W` actions a side).
    pub fn avg_value(&self) -> f64 {
        let (w0, w1) = (self.width[0], self.width[1]);
        let mut xb = Scratch::new(w0);
        let mut yb = Scratch::new(w1);
        let x = xb.get();
        let y = yb.get();
        average_into(&self.s0, &self.x, x);
        let mut total = 0.0;
        for k in 0..self.kn() {
            average_into(&self.s1[k], &self.y[k], y);
            let block = &self.vals[k * w0 * w1..(k + 1) * w0 * w1];
            let mut v = 0.0;
            for (xa, row) in x.iter().zip(block.chunks_exact(w1)) {
                if *xa == 0.0 {
                    continue;
                }
                let mut r = 0.0;
                for (c, yb) in row.iter().zip(y.iter()) {
                    r += c * yb;
                }
                v += xa * r;
            }
            total += self.w[k] * v;
        }
        total
    }

    /// Full-information RM+ (alternating; iteration t weighs t^power in the averages) on the
    /// matrix as it stands.
    pub(super) fn rm_plus(&mut self, iters: usize, power: f64) {
        let (w0, w1, kn) = (self.width[0], self.width[1], self.kn());
        let mut row_buf = Scratch::new(w0);
        let mut col_buf = Scratch::new(w1);
        let u_row = row_buf.get();
        let u_col = col_buf.get();
        for _ in 0..iters {
            self.t += 1.0;
            u_row.iter_mut().for_each(|u| *u = 0.0);
            for k in 0..kn {
                let wk = self.w[k];
                let y = &self.y[k][..w1];
                let block = &self.vals[k * w0 * w1..(k + 1) * w0 * w1];
                // Four rows at once; each row's own sum keeps the order of one row at a time.
                let mut quads = block.chunks_exact(4 * w1);
                let mut a = 0;
                for quad in &mut quads {
                    let (r0, rest) = quad.split_at(w1);
                    let (r1, rest) = rest.split_at(w1);
                    let (r2, r3) = rest.split_at(w1);
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for ((((yb, c0), c1), c2), c3) in y.iter().zip(r0).zip(r1).zip(r2).zip(r3) {
                        s0 += c0 * yb;
                        s1 += c1 * yb;
                        s2 += c2 * yb;
                        s3 += c3 * yb;
                    }
                    u_row[a] += wk * s0;
                    u_row[a + 1] += wk * s1;
                    u_row[a + 2] += wk * s2;
                    u_row[a + 3] += wk * s3;
                    a += 4;
                }
                for row in quads.remainder().chunks_exact(w1) {
                    let mut r = 0.0;
                    for (c, yb) in row.iter().zip(y) {
                        r += c * yb;
                    }
                    u_row[a] += wk * r;
                    a += 1;
                }
            }
            let v: f64 = u_row.iter().zip(&self.x).map(|(u, x)| u * x).sum();
            for (r, u) in self.r0.iter_mut().zip(u_row.iter()) {
                *r = (*r + u - v).max(0.0);
            }
            if !normalise_into(&self.r0, &mut self.x) {
                self.x = vec![1.0 / w0 as f64; w0];
            }
            for k in 0..kn {
                u_col.iter_mut().for_each(|u| *u = 0.0);
                let block = &self.vals[k * w0 * w1..(k + 1) * w0 * w1];
                for (xa, row) in self.x.iter().zip(block.chunks_exact(w1)) {
                    if *xa == 0.0 {
                        continue;
                    }
                    for (u, c) in u_col.iter_mut().zip(row) {
                        *u += xa * c;
                    }
                }
                let vk: f64 = u_col.iter().zip(&self.y[k]).map(|(u, y)| u * y).sum();
                for (r, u) in self.r1[k].iter_mut().zip(u_col.iter()) {
                    *r = (*r + vk - u).max(0.0);
                }
                if let Some(avail) = &self.col_avail {
                    for (r, on) in self.r1[k].iter_mut().zip(&avail[k]) {
                        if !on {
                            *r = 0.0;
                        }
                    }
                }
                if !normalise_into(&self.r1[k], &mut self.y[k]) {
                    self.y[k] = self.col_uniform(k, w1);
                }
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

    /// `rm_plus` with its types' work spread over `crew`'s members (a node of several types): each
    /// iteration, every type's row sums `M_k y_k` (each member its own types), added up by member
    /// 0 in type order exactly as `rm_plus` adds them; the rows' regrets and strategy on member 0;
    /// then every type's column update and average (each member its own types). Every number is
    /// made by the same operations in the same order as `rm_plus`, so the bytes are its bytes
    /// at any member count.
    pub(super) fn rm_plus_crew(&mut self, iters: usize, power: f64, crew: &crate::par::Crew) {
        use std::sync::{Mutex, RwLock};
        let (w0, w1, kn) = (self.width[0], self.width[1], self.kn());
        let members = crew.members().min(kn).max(1);
        let Exp { vals, w, x, r0, s0, r1, s1, y, t, col_avail, .. } = self;
        let (vals, w, col_avail) = (&*vals, &*w, &*col_avail);
        // Member m's types (m, m + members, ...) with their state, its row sums and a column.
        struct Mine<'a> {
            ks: Vec<usize>,
            y: Vec<&'a mut Vec<f64>>,
            r1: Vec<&'a mut Vec<f64>>,
            s1: Vec<&'a mut Vec<f64>>,
            sums: Vec<f64>,
            u_col: Vec<f64>,
        }
        let mut mine: Vec<Mine> = (0..members)
            .map(|_| Mine { ks: Vec::new(), y: Vec::new(), r1: Vec::new(), s1: Vec::new(), sums: Vec::new(), u_col: vec![0.0; w1] })
            .collect();
        for (k, ((yk, rk), sk)) in y.iter_mut().zip(r1.iter_mut()).zip(s1.iter_mut()).enumerate() {
            let m = &mut mine[k % members];
            m.ks.push(k);
            m.y.push(yk);
            m.r1.push(rk);
            m.s1.push(sk);
        }
        for m in mine.iter_mut() {
            m.sums = vec![0.0; m.ks.len() * w0];
        }
        let mine: Vec<Mutex<Mine>> = mine.into_iter().map(Mutex::new).collect();
        let x = RwLock::new(x);
        let mut u_row = vec![0.0; w0];
        let rows = |member: usize| {
            let Some(cell) = mine.get(member) else { return };
            let mut guard = cell.lock().unwrap();
            let Mine { ks, y, sums, .. } = &mut *guard;
            for (idx, &k) in ks.iter().enumerate() {
                row_sums(&vals[k * w0 * w1..(k + 1) * w0 * w1], &y[idx][..w1], w1, &mut sums[idx * w0..(idx + 1) * w0]);
            }
        };
        for _ in 0..iters {
            *t += 1.0;
            let tt = if power == 1.0 { *t } else if power == 2.0 { *t * *t } else { t.powf(power) };
            crew.phase(&rows);
            u_row.iter_mut().for_each(|u| *u = 0.0);
            let guards: Vec<_> = mine.iter().map(|c| c.lock().unwrap()).collect();
            for k in 0..kn {
                let (wk, sums) = (w[k], &guards[k % members].sums[(k / members) * w0..(k / members + 1) * w0]);
                for (u, s) in u_row.iter_mut().zip(sums) {
                    *u += wk * s;
                }
            }
            drop(guards);
            {
                let mut xg = x.write().unwrap();
                let xs: &mut Vec<f64> = &mut xg;
                let v: f64 = u_row.iter().zip(xs.iter()).map(|(u, x)| u * x).sum();
                for (r, u) in r0.iter_mut().zip(u_row.iter()) {
                    *r = (*r + u - v).max(0.0);
                }
                if !normalise_into(r0, xs) {
                    *xs = vec![1.0 / w0 as f64; w0];
                }
            }
            let cols = |member: usize| {
                let Some(cell) = mine.get(member) else { return };
                let xg = x.read().unwrap();
                let xs: &Vec<f64> = &xg;
                let mut guard = cell.lock().unwrap();
                let Mine { ks, y, r1, s1, u_col, .. } = &mut *guard;
                for (idx, &k) in ks.iter().enumerate() {
                    u_col.iter_mut().for_each(|u| *u = 0.0);
                    let block = &vals[k * w0 * w1..(k + 1) * w0 * w1];
                    for (xa, row) in xs.iter().zip(block.chunks_exact(w1)) {
                        if *xa == 0.0 {
                            continue;
                        }
                        for (u, c) in u_col.iter_mut().zip(row) {
                            *u += xa * c;
                        }
                    }
                    let yk: &mut Vec<f64> = y[idx];
                    let rk: &mut Vec<f64> = r1[idx];
                    let vk: f64 = u_col.iter().zip(yk.iter()).map(|(u, y)| u * y).sum();
                    for (r, u) in rk.iter_mut().zip(u_col.iter()) {
                        *r = (*r + vk - u).max(0.0);
                    }
                    if let Some(avail) = col_avail {
                        for (r, on) in rk.iter_mut().zip(&avail[k]) {
                            if !on {
                                *r = 0.0;
                            }
                        }
                    }
                    if !normalise_into(rk, yk) {
                        *yk = col_uniform_of(col_avail, k, w1);
                    }
                    for (s, yv) in s1[idx].iter_mut().zip(yk.iter()) {
                        *s += tt * yv;
                    }
                }
            };
            crew.phase(&cols);
            let xg = x.read().unwrap();
            for (s, xv) in s0.iter_mut().zip(xg.iter()) {
                *s += tt * xv;
            }
        }
    }

    /// Grow the widths to `want` (each at most `n`), the new cells at their first-play values
    /// (a member's unmapped actions' refused; `own`: the reading side, information sets).
    pub(super) fn widen_to(&mut self, want: [usize; 2], leaf: f64) {
        self.widen_own(want, leaf, 0);
    }

    pub(super) fn widen_own(&mut self, want: [usize; 2], leaf: f64, own: usize) {
        let want = [want[0].min(self.n[0]).max(self.width[0]), want[1].min(self.n[1]).max(self.width[1])];
        if want == self.width {
            return;
        }
        let (o0, o1, kn) = (self.width[0], self.width[1], self.kn());
        let mut cells = Vec::with_capacity(kn * want[0] * want[1]);
        let mut vals = Vec::with_capacity(kn * want[0] * want[1]);
        for k in 0..kn {
            for a in 0..want[0] {
                for b in 0..want[1] {
                    if a < o0 && b < o1 {
                        cells.push(self.cells[(k * o0 + a) * o1 + b]);
                        vals.push(self.vals[(k * o0 + a) * o1 + b]);
                    } else {
                        vals.push(self.first_value(k, a, b, leaf));
                        let refused = self.unmapped(own, a, b);
                        cells.push(Cell { n: 0, chance: 0, refused, sum: 0.0 });
                    }
                }
            }
        }
        self.cells = cells;
        self.vals = vals;
        self.width = want;
        for v in [&mut self.r0, &mut self.s0, &mut self.x] {
            v.resize(want[0], 0.0);
        }
        self.act[0].resize(want[0], 0);
        self.act[1].resize(want[1], 0);
        for (side, w) in want.iter().enumerate() {
            if !self.fl[side].is_empty() {
                self.fl[side].resize(*w, 0);
            }
        }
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

/// Type k's uniform strategy over the columns it plays (`Exp::col_uniform`).
fn col_uniform_of(col_avail: &Option<Vec<Vec<bool>>>, k: usize, w1: usize) -> Vec<f64> {
    match col_avail {
        None => vec![1.0 / w1 as f64; w1],
        Some(a) => {
            let on = (0..w1).filter(|&b| a[k].get(b).copied().unwrap_or(false)).count().max(1);
            (0..w1).map(|b| if a[k].get(b).copied().unwrap_or(false) { 1.0 / on as f64 } else { 0.0 }).collect()
        }
    }
}

/// `out[a]` = row a of `block` (rows of `w1`) dotted with `y`, as `Exp::rm_plus` sums each row:
/// four rows at once, each row's own sum in column order, the rows past the last four one at a
/// time.
fn row_sums(block: &[f64], y: &[f64], w1: usize, out: &mut [f64]) {
    let mut quads = block.chunks_exact(4 * w1);
    let mut a = 0;
    for quad in &mut quads {
        let (r0, rest) = quad.split_at(w1);
        let (r1, rest) = rest.split_at(w1);
        let (r2, r3) = rest.split_at(w1);
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for ((((yb, c0), c1), c2), c3) in y.iter().zip(r0).zip(r1).zip(r2).zip(r3) {
            s0 += c0 * yb;
            s1 += c1 * yb;
            s2 += c2 * yb;
            s3 += c3 * yb;
        }
        out[a] = s0;
        out[a + 1] = s1;
        out[a + 2] = s2;
        out[a + 3] = s3;
        a += 4;
    }
    for row in quads.remainder().chunks_exact(w1) {
        let mut r = 0.0;
        for (c, yb) in row.iter().zip(y) {
            r += c * yb;
        }
        out[a] = r;
        a += 1;
    }
}

/// `normalised` into `out` (resized to `v`'s length); false where `normalised` is None (`out` untouched).
pub(super) fn normalise_into(v: &[f64], out: &mut Vec<f64>) -> bool {
    let total: f64 = v.iter().sum();
    if total > 0.0 && total.is_finite() {
        out.clear();
        out.extend(v.iter().map(|x| x / total));
        true
    } else {
        false
    }
}

pub(super) fn normalised(v: &[f64]) -> Option<Vec<f64>> {
    let total: f64 = v.iter().sum();
    if total > 0.0 && total.is_finite() {
        Some(v.iter().map(|x| x / total).collect())
    } else {
        None
    }
}

/// `out` = `sums` normalised, else `current` (the average strategy, as `Exp::avg_x`).
fn average_into(sums: &[f64], current: &[f64], out: &mut [f64]) {
    let total: f64 = sums.iter().sum();
    if total > 0.0 && total.is_finite() {
        for (o, x) in out.iter_mut().zip(sums) {
            *o = x / total;
        }
    } else {
        out.copy_from_slice(current);
    }
}

/// Actions a side may have on the stack in a scratch row or column.
pub(super) const STACK_W: usize = 64;

/// A zeroed scratch vector of length `n`: on the stack up to `STACK_W`, else on the heap.
pub(super) struct Scratch {
    stack: [f64; STACK_W],
    heap: Vec<f64>,
    n: usize,
}

impl Scratch {
    pub(super) fn new(n: usize) -> Scratch {
        Scratch { stack: [0.0; STACK_W], heap: if n > STACK_W { vec![0.0; n] } else { Vec::new() }, n }
    }

    pub(super) fn get(&mut self) -> &mut [f64] {
        if self.n > STACK_W {
            &mut self.heap
        } else {
            &mut self.stack[..self.n]
        }
    }
}
