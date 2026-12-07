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
    pub(super) first_dims: [usize; 2],
    pub(super) first: Vec<f32>,
    /// `[K][width0][width1]`.
    pub cells: Vec<Cell>,
    /// Selections of each action (virtual visits included).
    pub(super) act: [Vec<u32>; 2],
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
        match &self.col_avail {
            None => vec![1.0 / w1 as f64; w1],
            Some(a) => {
                let on = (0..w1).filter(|&b| a[k].get(b).copied().unwrap_or(false)).count().max(1);
                (0..w1).map(|b| if a[k].get(b).copied().unwrap_or(false) { 1.0 / on as f64 } else { 0.0 }).collect()
            }
        }
    }

    #[inline]
    pub(super) fn at(&self, k: usize, a: usize, b: usize) -> usize {
        (k * self.width[0] + a) * self.width[1] + b
    }

    pub fn cell(&self, k: usize, a: usize, b: usize) -> &Cell {
        &self.cells[self.at(k, a, b)]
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
    pub(super) fn rm_plus(&mut self, iters: usize, power: f64) {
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

pub(super) fn normalised(v: &[f64]) -> Option<Vec<f64>> {
    let total: f64 = v.iter().sum();
    if total > 0.0 && total.is_finite() {
        Some(v.iter().map(|x| x / total).collect())
    } else {
        None
    }
}
