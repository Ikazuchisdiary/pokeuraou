//! A side's decision by M-SM in this process (`sm_decide`): the root's equilibrium and its
//! regrets (`SmRoot`).

use super::*;

/// Milestone 2B-1: an M-SM read's root as self-play takes it (`playgame.rs`), read in this
/// process with no request in between (`sm_decide`). All of it is in the reading side's own
/// orientation: the rows are its menu (`own`), the prices side 0's win probability for side 0
/// and side 1's own win probability less 1 for side 1 (`Read::root_own`), and `value` the root
/// game's in those prices.
pub(crate) struct SmRoot {
    pub(crate) side: usize,
    pub(crate) own: Vec<SideAct>,
    pub(crate) other: Vec<SideAct>,
    pub(crate) x: Vec<f64>,
    pub(crate) ys: Vec<Vec<f64>>,
    pub(crate) value: f64,
    /// Each own action's loss against the root's equilibrium (`root_regrets`), and each
    /// completion's column losses.
    pub(crate) row_regret: Vec<f64>,
    pub(crate) col_regret: Vec<Vec<f64>>,
    /// The read's counts (`sims`, `batches`, why it stopped, ...).
    pub(crate) stats: Value,
    pub(crate) notes: Vec<String>,
}

impl SmRoot {
    /// The reading side's own win probability at the root.
    pub(crate) fn own_value(&self) -> f64 {
        if self.side == 0 {
            self.value
        } else {
            1.0 + self.value
        }
    }
}

/// The losses of a Bayesian root's equilibrium (`x`, `ys`, `value`) on its prices (`prices[k]`
/// an m x n matrix row-major in the reading side's orientation, completion k at weight `w[k]`):
/// the row player's `max(value - sum_k w_k (P_k y_k)_i, 0)`, and each completion's column player's
/// `max((x P_k)_j - x P_k y_k, 0)` (it minimises; with one completion `x P y` is the value). Both
/// are 0 on the support of an exact equilibrium and an action's expected loss off it. The prices'
/// orientation is the reading side's whichever side reads, so side 1's losses come out in its own
/// win probability (its prices are that less 1, a constant).
pub(crate) fn root_regrets(
    prices: &[Vec<f64>],
    m: usize,
    n: usize,
    w: &[f64],
    x: &[f64],
    ys: &[Vec<f64>],
    value: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut row_ev = vec![0.0f64; m];
    for (k, p) in prices.iter().enumerate() {
        for (i, r) in row_ev.iter_mut().enumerate() {
            *r += w[k] * (0..n).map(|j| p[i * n + j] * ys[k][j]).sum::<f64>();
        }
    }
    let row = row_ev.iter().map(|r| (value - r).max(0.0)).collect();
    let col = prices
        .iter()
        .zip(ys)
        .map(|(p, y)| {
            let ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| x[i] * p[i * n + j]).sum()).collect();
            let played: f64 = ev.iter().zip(y).map(|(e, q)| e * q).sum();
            ev.iter().map(|e| (e - played).max(0.0)).collect()
        })
        .collect();
    (row, col)
}

/// Milestone 2B-1: `smStart`'s read on `start` (its request) run for `sims` simulations and
/// ended in this process, nothing held after it: the root's equilibrium and its losses. The
/// simulations are counted as `smRun`'s `sims` counts them (a batch begun below the budget runs
/// to its end); a decided or exhausted root stops sooner.
pub(crate) fn sm_decide(reg: &Reg, encoder: &crate::encode::Encoder, start: &Value, sims: u64) -> Result<SmRoot, Value> {
    let mut read = make_read(reg, encoder, start, true)?;
    let mut sm = read.sm.take().ok_or_else(|| json!({ "fault": "an M-SM read without its tree" }))?;
    let got = read.sm_run(reg, encoder, &mut sm, (None, Some(sims), None, None));
    crate::held::drop_kept(&[read.root_id]);
    let stopped = got?;
    let root = &read.root;
    let (m, n) = (root.m(), root.n());
    if !sm.solved || root.eq.x.len() != m || root.eq.ys.len() != root.prices.len() {
        return Err(json!({ "fault": "the M-SM root has no equilibrium" }));
    }
    if !root.eq.value.is_finite()
        || !root.eq.x.iter().all(|v| v.is_finite())
        || !root.eq.ys.iter().flatten().all(|v| v.is_finite())
        || !root.prices.iter().flatten().all(|v| v.is_finite())
    {
        return Err(json!({ "fault": "non-finite M-SM root equilibrium or prices" }));
    }
    let (row_regret, col_regret) = root_regrets(&root.prices, m, n, &root.w, &root.eq.x, &root.eq.ys, root.eq.value);
    if !row_regret.iter().all(|v| v.is_finite()) || !col_regret.iter().flatten().all(|v| v.is_finite()) {
        return Err(json!({ "fault": "non-finite M-SM root regrets" }));
    }
    // A root-parallel read's counts are its trees' summed.
    let summed = sm.par.as_ref().map(|p| p.counts());
    let c = summed.as_ref().unwrap_or(&sm.tree.counts);
    let nodes = sm.par.as_ref().map_or(sm.tree.nodes.len(), |p| p.nodes());
    let stats = json!({
        "side": root.side,
        "sims": c.sims,
        "batches": c.batches,
        "stopped": stopped,
        "types": root.prices.len(),
        "nodes": nodes,
        "maxDepth": c.max_depth,
        "leafEvals": c.leaf_evals,
        "expansions": c.expansions,
        "isOn": sm.tree.is_on,
    });
    Ok(SmRoot {
        side: root.side,
        own: root.own.clone(),
        other: root.other.clone(),
        x: root.eq.x.clone(),
        ys: root.eq.ys.clone(),
        value: root.eq.value,
        row_regret,
        col_regret,
        stats,
        notes: read.notes.iter().cloned().collect(),
    })
}
