//! The tree's LPs: a zero-sum node's equilibrium and the root's Bayesian game over the other
//! side's completions, with the union of the completions' menus.

use super::*;

/// An equilibrium as the tree reads it: the value, the row strategy, each completion's reply,
/// and the regrets the priority divides by.
#[derive(Clone)]
pub(super) struct Eq {
    pub(super) value: f64,
    pub(super) x: Vec<f64>,
    pub(super) ys: Vec<Vec<f64>>,
    pub(super) row_loss: Vec<f64>,
    pub(super) col_loss: Vec<Vec<f64>>,
}

/// `equilibrium.solve` of an m x n matrix (row-major), or None where the LP fails.
pub(super) fn solve_zero(p: &[f64], m: usize, n: usize) -> Option<Eq> {
    let s = lp::solve(p, m, n, EPS).ok()?;
    let value = s.value();
    let y = s.ys[0].clone();
    let row_ev: Vec<f64> = (0..m).map(|i| (0..n).map(|j| p[i * n + j] * y[j]).sum()).collect();
    let col_ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| s.x[i] * p[i * n + j]).sum()).collect();
    Some(Eq {
        value,
        row_loss: row_ev.iter().map(|r| (value - r).max(0.0)).collect(),
        col_loss: vec![col_ev.iter().map(|c| (c - value).max(0.0)).collect()],
        x: s.x,
        ys: vec![y],
    })
}

/// `equilibrium.solve_bayesian` over the completions' m x n matrices, or None.
pub(super) fn solve_bayes(prices: &[Vec<f64>], m: usize, n: usize, w: &[f64]) -> Option<Eq> {
    let mats: Vec<(Vec<f64>, usize, usize)> = prices.iter().map(|p| (p.clone(), m, n)).collect();
    let s = lp::solve_bayesian(&mats, w, EPS).ok()?;
    let value = s.value();
    let mut row_ev = vec![0.0; m];
    for (k, p) in prices.iter().enumerate() {
        for (i, r) in row_ev.iter_mut().enumerate() {
            *r += w[k] * (0..n).map(|j| p[i * n + j] * s.ys[k][j]).sum::<f64>();
        }
    }
    let col_loss = prices
        .iter()
        .map(|p| {
            let ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| s.x[i] * p[i * n + j]).sum()).collect();
            let low = ev.iter().cloned().fold(f64::INFINITY, f64::min);
            ev.iter().map(|c| (c - low).max(0.0)).collect()
        })
        .collect();
    Some(Eq { value, row_loss: row_ev.iter().map(|r| (value - r).max(0.0)).collect(), col_loss, x: s.x, ys: s.ys })
}

/// Phase C-1: `solve_bayes` where completion k plays only the columns `avail[k]` marks (its own
/// menu): each completion's game is its own m x n_k matrix, and its reply is put back on the
/// union's columns (0 off its menu, where its column loss is 0 too).
pub(super) fn solve_bayes_masked(prices: &[Vec<f64>], m: usize, n: usize, w: &[f64], avail: &[Vec<bool>]) -> Option<Eq> {
    let cols: Vec<Vec<usize>> = avail.iter().map(|a| (0..n).filter(|&j| a[j]).collect()).collect();
    if cols.iter().any(Vec::is_empty) {
        return None;
    }
    let mats: Vec<(Vec<f64>, usize, usize)> = prices
        .iter()
        .zip(&cols)
        .map(|(p, c)| ((0..m).flat_map(|i| c.iter().map(move |&j| p[i * n + j])).collect(), m, c.len()))
        .collect();
    let s = lp::solve_bayesian(&mats, w, EPS).ok()?;
    let value = s.value();
    let ys: Vec<Vec<f64>> = s
        .ys
        .iter()
        .zip(&cols)
        .map(|(y, c)| {
            let mut full = vec![0.0; n];
            for (q, &j) in y.iter().zip(c) {
                full[j] = *q;
            }
            full
        })
        .collect();
    let mut row_ev = vec![0.0; m];
    for (k, p) in prices.iter().enumerate() {
        for (i, r) in row_ev.iter_mut().enumerate() {
            *r += w[k] * cols[k].iter().map(|&j| p[i * n + j] * ys[k][j]).sum::<f64>();
        }
    }
    let col_loss = prices
        .iter()
        .zip(&cols)
        .map(|(p, c)| {
            let ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| s.x[i] * p[i * n + j]).sum()).collect();
            let low = c.iter().map(|&j| ev[j]).fold(f64::INFINITY, f64::min);
            let mut loss = vec![0.0; n];
            for &j in c {
                loss[j] = (ev[j] - low).max(0.0);
            }
            loss
        })
        .collect();
    Some(Eq { value, row_loss: row_ev.iter().map(|r| (value - r).max(0.0)).collect(), col_loss, x: s.x, ys })
}

/// Phase C-1: an action's identity across CTS worlds: each slot's move by id (not by its move
/// slot, which another world's set fills with another move), target and Mega, its switch by
/// species, or its pass. Two worlds' actions of one key are one column of a CTS root.
pub(super) fn world_key(a: &SideAct) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for act in a {
        let _ = match act {
            Act::Move { slot, move_id, target, mega, .. } => write!(out, "m{slot} {} {target:?} {mega};", move_id.as_str()),
            Act::Switch { slot, species, .. } => write!(out, "s{slot} {};", species.as_str()),
            Act::Pass { slot } => write!(out, "p{slot};"),
        };
    }
    out
}

/// Phase C-1: the union of the worlds' menus (`theirsByWorld`, by `world_key`, first seen
/// first), each column's availability per world, and each world's menu as union columns.
pub(super) fn union_menus(worlds: &[Vec<SideAct>]) -> (Vec<SideAct>, Vec<Vec<bool>>, Vec<Vec<usize>>) {
    let mut union: Vec<SideAct> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut world_cols = Vec::with_capacity(worlds.len());
    for list in worlds {
        let mut mine = Vec::with_capacity(list.len());
        for a in list {
            let key = world_key(a);
            let j = *at.entry(key).or_insert_with(|| {
                union.push(a.clone());
                union.len() - 1
            });
            if !mine.contains(&j) {
                mine.push(j);
            }
        }
        world_cols.push(mine);
    }
    let avail = world_cols
        .iter()
        .map(|c| {
            let mut a = vec![false; union.len()];
            for &j in c {
                a[j] = true;
            }
            a
        })
        .collect();
    (union, avail, world_cols)
}
