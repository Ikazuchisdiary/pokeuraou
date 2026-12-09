//! Information sets (Milestone 3-A): the members' shared reading-side RM+ and their reaches.

use super::exp::normalise_into;
use super::tree::{decided_at, NONE};
use super::{Tree, REACH_FLOOR, ROOT};

/// An information set's state (Milestone 3-A): its members (nodes, one per type that reached
/// it), their reaches, and the reading side's shared menu order and RM+.
pub struct InfoSet {
    pub members: Vec<u32>,
    /// Each member's reach (`p(k | h)` up to a factor), the sum of its in-edges' flows, each
    /// edge a (chance, branch) of a parent's cell (`Tree::refresh_reach`).
    pub reach: Vec<f64>,
    pub(super) inflow: Vec<Vec<((u32, u32), f64)>>,
    /// The reading side's actions in the set's order (`Env::action_keys` of the first member
    /// expanded; empty until then), their prior, and the width in play.
    pub(super) keys: Vec<u64>,
    /// The member whose menu gives the order (`NONE` until one is expanded): the later members
    /// are expanded with its reading side's menu (`Env::expand_in`).
    pub(super) menu_from: u32,
    pub(super) prior: Vec<f64>,
    pub width: usize,
    pub(super) act: Vec<u32>,
    pub(super) r: Vec<f64>,
    pub(super) s: Vec<f64>,
    pub x: Vec<f64>,
    pub(super) t: f64,
    pub(super) sel: u64,
    /// Backups through the members.
    pub visits: u64,
}

impl InfoSet {
    /// The shared average strategy (the current one before any).
    #[cfg(test)]
    pub fn avg_x(&self) -> Vec<f64> {
        super::exp::normalised(&self.s).unwrap_or_else(|| self.x.clone())
    }

    /// The members' posterior `p(k | h)` (their reaches normalised; alike where none is
    /// positive).
    #[cfg(test)]
    pub fn posterior(&self) -> Vec<f64> {
        super::exp::normalised(&self.reach).unwrap_or_else(|| vec![1.0 / self.reach.len().max(1) as f64; self.reach.len()])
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

impl<S, M> Tree<S, M> {
    /// A node's value as its parents read it (side 0's for a node below the root).
    pub(super) fn refresh_value(&mut self, at: u32) {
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
    pub(super) fn is_update(&mut self, sid: u32, iters: usize) {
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
                    for (ua, row) in u.iter_mut().zip(e.vals.chunks_exact(w1)) {
                        let mut acc = 0.0;
                        for (c, y) in row.iter().zip(&e.y[0]) {
                            acc += c * y;
                        }
                        *ua += p * acc;
                    }
                } else {
                    for (b, ub) in u.iter_mut().enumerate() {
                        let mut acc = 0.0;
                        for a in 0..w0 {
                            acc += e.x[a] * e.vals[a * w1 + b];
                        }
                        *ub += p * (1.0 - acc);
                    }
                }
            }
            let v: f64 = u.iter().zip(&x).map(|(u, x)| u * x).sum();
            for (r, u) in r.iter_mut().zip(&u) {
                *r = (*r + u - v).max(0.0);
            }
            if !normalise_into(&r, &mut x) {
                x = vec![1.0 / width as f64; width];
            }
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
                            *c += xa * e.vals[base + b];
                        }
                    }
                    let vk: f64 = col.iter().zip(&e.y[0]).map(|(c, y)| c * y).sum();
                    for (r, c) in e.r1[0].iter_mut().zip(&col) {
                        *r = (*r + vk - c).max(0.0);
                    }
                    if !normalise_into(&e.r1[0], &mut e.y[0]) {
                        e.y[0] = vec![1.0 / w1 as f64; w1];
                    }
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
                            acc += e.vals[base + b] * xb;
                        }
                        *ra = acc;
                    }
                    let va: f64 = row.iter().zip(&e.x).map(|(r, x)| r * x).sum();
                    for (r, u) in e.r0.iter_mut().zip(&row) {
                        *r = (*r + u - va).max(0.0);
                    }
                    if !normalise_into(&e.r0, &mut e.x) {
                        e.x = vec![1.0 / w0 as f64; w0];
                    }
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
    pub(super) fn is_widen(&mut self, sid: u32, want: usize) {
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
    pub(super) fn reach_in(&self, at: u32, k: usize, a: usize, b: usize) -> f64 {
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
    pub(super) fn refresh_reach(&mut self, sid: u32) {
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
    pub(super) fn set_inflow(&mut self, c: u32, edge: (u32, u32), flow: f64) {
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
}
