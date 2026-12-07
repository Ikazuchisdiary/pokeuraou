//! Phase S1: selection cells read by M-SM (`selectionSm`, `selection_deep`'s ``stage=sm``).
//!
//! A cell of the selection game is two ordered fours; its value is side 0's win probability of
//! the turn-1 position they make, both benches open (`selection_deep.read_cell`). A draw among
//! the leads' switch-ins makes several positions (branches), each at its weight; the cell's value
//! is their weighted mean. Here each branch is read as M-SM self-play reads an open turn
//! (`decide_sm`): the two root menus by the VPQ arm's policy logits (`qmenus::vp_menus`, each
//! side's `widths`), then one M-SM read of side 0 over them (`deepen::sm_decide`, `sims`
//! simulations, the tree's seed the branch's own), and the branch's value is the root game's.
//! No Q is asked anywhere (the vp prior's expansions, the leaf's root fill).
//!
//! ```text
//! { "kind": "selectionSm",
//!   "node": { widths, properties, megaFromSlots, budget, server, netScoresEnds, patch, encoding? },
//!   "sm": { ...smStart's sm with "prior": "vp", "vpServer", "vpProperties"?, "vpTemp"?, ... },
//!   "sims": n,
//!   "cells": [ [ { "weight": w, "position": P, "seed": s }, ... ], ... ] }
//! -> { "values": [v, ...], "cells": [ { "value": v, "branches": [ {...counts} ] } ], "seconds": t }
//! ```
//!
//! The cells are read one after the other in this process. Not on threads: a read's leaf and vp
//! requests go through the servers' shared-memory blocks the request names, one block a client,
//! so two reads at once on one block would write over each other; reads in parallel are worker
//! processes, each with its own blocks (`selection_deep.PoolReader`). The positions are written
//! out in the read's requests (not kept in this thread's store), so a read leaves nothing held.
//!
//! **Phase C-1: K opponent sheets** (`ctsSelectionSolve`). Under closed team sheets the other
//! side's six are known by species but not by set: K weighted sheets (`FieldPrior.worlds`, K = 1
//! the open sheet). The selection game is Bayesian over them: our one strategy against each
//! sheet's own, `max_x sum_k w_k min_{y_k} x' M_k y_k`. Two stages in one request, no worker
//! process: (1) every sheet's 90 x 90 depth-1 matrix (`selection::fill`, `selectionSolve`'s) and
//! the Bayesian game; (2) the cells that matter read by M-SM as `selectionSm` reads them -- our
//! `rect` best rows (the support first, then the rows best against the replies) against each
//! sheet's `rect` best columns (its support, then its best replies) -- in order of the larger of
//! the two ranks (the core first, the sheets in turn), until `deadlineMs`; every sheet's unread
//! cells shifted by the mean its read cells moved (`shift=add`), and the game solved again.
//!
//! ```text
//! { "kind": "ctsSelectionSolve", "ours": [set], "classes": [[set], ...], "weights": [w, ...],
//!   "server": S, "encoding": E?,
//!   "node": N?, "sm": {...}?, "sims": n?, "rect": 8?, "seed": s?, "deadlineMs": t? }
//! -> { "selections", "value", "x", "ys", "stage1": { "value", "x", "ys" }, "read": {...},
//!      "shift": [..], "evaluated", "antisymmetry", "seconds", "stage": "d1" | "sm" }
//! ```
//! Without `node` (or with `rect` 0) the answer is stage 1's.

use super::*;

/// `selectionSm`.
pub fn selection_sm(reg: &Reg, encoder: &Encoder, value: &Value) -> Value {
    match run_cells(reg, encoder, value) {
        Ok(answer) | Err(answer) => answer,
    }
}

/// What every branch of a request is read with.
struct Cells<'a> {
    base: &'a Value,
    args: MenusArgs,
    settings: Value,
    vp: crate::served::Server,
    properties: bool,
    sims: u64,
}

fn fault(e: impl Into<String>) -> Value {
    json!({ "fault": e.into() })
}

/// What every branch is read with (`node`, `sm`, `sims` of a `selectionSm` request, or of a
/// `ctsSelectionSolve` request's second stage).
fn how_of(value: &Value) -> Result<Cells<'_>, Value> {
    let base = value.get("node").filter(|n| n.is_object()).ok_or_else(|| fault("selectionSm without a node"))?;
    if base.get("sm").is_some_and(|s| !s.is_null()) {
        return Err(fault("selectionSm: the node's settings carry no sm (it is the request's)"));
    }
    let args = MenusArgs::from_json(base)?;
    let settings = value.get("sm").filter(|s| s.is_object()).cloned().ok_or_else(|| fault("selectionSm without sm"))?;
    if settings.get("prior").and_then(Value::as_str) != Some("vp") {
        return Err(fault("selectionSm reads by the vp prior (\"prior\": \"vp\")"));
    }
    let vp = crate::served::Server::from_json(settings.get("vpServer").unwrap_or(&Value::Null))
        .map_err(|e| fault(format!("selectionSm's vp prior needs a vpServer: {e}")))?;
    let properties = settings.get("vpProperties").and_then(Value::as_bool).unwrap_or(true);
    let sims = value.get("sims").and_then(Value::as_u64).filter(|s| *s >= 1).ok_or_else(|| fault("selectionSm's sims is a positive count"))?;
    Ok(Cells { base, args, settings, vp, properties, sims })
}

fn cells_of(value: &Value) -> Result<(Cells<'_>, &Vec<Value>), Value> {
    let how = how_of(value)?;
    let cells = value.get("cells").and_then(Value::as_array).ok_or_else(|| fault("selectionSm without cells"))?;
    for (c, cell) in cells.iter().enumerate() {
        let branches = cell.as_array().filter(|b| !b.is_empty()).ok_or_else(|| fault(format!("cell {c} has no branch")))?;
        for b in branches {
            if !b["weight"].as_f64().is_some_and(|w| w.is_finite() && w > 0.0) {
                return Err(fault(format!("cell {c}: a branch's weight is a positive number")));
            }
            if b["seed"].as_u64().is_none() {
                return Err(fault(format!("cell {c}: a branch without a seed")));
            }
            if !b["position"].is_object() || crate::held::held_id(&b["position"]).is_some() {
                return Err(fault(format!("cell {c}: a branch's position is written out (not held)")));
            }
        }
    }
    Ok((how, cells))
}

/// Phase C-1: a Bayesian selection game's answer (`max_x sum_k w_k min_{y_k} x' M_k y_k`).
pub(crate) struct Bayes {
    pub(crate) value: f64,
    pub(crate) x: Vec<f64>,
    pub(crate) ys: Vec<Vec<f64>>,
}

/// The Bayesian game over the sheets' n x n matrices (side 0's win probability).
pub(crate) fn solve_sheets(matrices: &[Vec<f64>], n: usize, w: &[f64]) -> Result<Bayes, String> {
    let mats: Vec<(Vec<f64>, usize, usize)> = matrices.iter().map(|m| (m.clone(), n, n)).collect();
    let s = crate::lp::solve_bayesian(&mats, w, 1e-9).map_err(|e| format!("the selection game: {e:?}"))?;
    Ok(Bayes { value: s.value(), x: s.x.clone(), ys: s.ys.clone() })
}

/// Phase C-1: stage 2's rectangle: our `rect` rows (the support by probability, then the rows
/// best against the replies) and each sheet's `rect` columns (its support, then its best
/// replies: the lowest `x' M_k`), each list in rank order.
pub(crate) fn rectangle(matrices: &[Vec<f64>], n: usize, w: &[f64], eq: &Bayes, rect: usize) -> (Vec<usize>, Vec<Vec<usize>>) {
    let rect = rect.min(n);
    let row_ev: Vec<f64> = (0..n)
        .map(|i| matrices.iter().enumerate().map(|(k, m)| w[k] * (0..n).map(|j| m[i * n + j] * eq.ys[k][j]).sum::<f64>()).sum())
        .collect();
    let ranked = |support: &[f64], score: &dyn Fn(usize) -> f64| -> Vec<usize> {
        let mut on: Vec<usize> = (0..n).filter(|&i| support[i] > 1e-9).collect();
        on.sort_by(|a, b| support[*b].total_cmp(&support[*a]).then(a.cmp(b)));
        let mut rest: Vec<usize> = (0..n).filter(|&i| support[i] <= 1e-9).collect();
        rest.sort_by(|a, b| score(*b).total_cmp(&score(*a)).then(a.cmp(b)));
        on.extend(rest);
        on.truncate(rect);
        on
    };
    let rows = ranked(&eq.x, &|i| row_ev[i]);
    let cols = matrices
        .iter()
        .enumerate()
        .map(|(k, m)| {
            let col_ev: Vec<f64> = (0..n).map(|j| (0..n).map(|i| eq.x[i] * m[i * n + j]).sum()).collect();
            ranked(&eq.ys[k], &|j| -col_ev[j])
        })
        .collect();
    (rows, cols)
}

/// Phase C-1: the order stage 2 reads its cells in: (sheet, row, column) by the larger of the
/// row's and the column's rank (the core first), then the sheet, then the two ranks.
pub(crate) fn read_order(rows: &[usize], cols: &[Vec<usize>]) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    for (k, ck) in cols.iter().enumerate() {
        for (ri, &i) in rows.iter().enumerate() {
            for (cj, &j) in ck.iter().enumerate() {
                out.push((ri.max(cj), k, ri, cj, i * 1_000_000 + j));
            }
        }
    }
    out.sort();
    out.into_iter().map(|(_, k, ri, cj, _)| (k, rows[ri], cols[k][cj])).collect()
}

/// Phase C-1: each sheet's matrix with the cells read deeper (`read[k]`: (cell, value)) put in
/// and its other cells moved by the mean the read ones moved (`shift=add`), clamped to [0, 1];
/// the shifts.
pub(crate) fn shifted(matrices: &[Vec<f64>], read: &[Vec<(usize, f64)>]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut out = Vec::with_capacity(matrices.len());
    let mut shifts = Vec::with_capacity(matrices.len());
    for (m, cells) in matrices.iter().zip(read) {
        let shift = if cells.is_empty() { 0.0 } else { cells.iter().map(|(c, v)| v - m[*c]).sum::<f64>() / cells.len() as f64 };
        let mut p: Vec<f64> = m.iter().map(|v| (v + shift).clamp(0.0, 1.0)).collect();
        for (c, v) in cells {
            p[*c] = *v;
        }
        out.push(p);
        shifts.push(shift);
    }
    (out, shifts)
}

/// Phase C-2: how stage 2 spends a deadline's time after its planned rectangle (`adaptive`, on
/// by default when there is a deadline; without one, or with `"adaptive": false`, the single
/// pass before it). Each round re-centres the rectangle on the shifted game's answer; once it
/// holds no cell below the level, `next` deepens the core (`sims << level`) and widens the
/// rectangle by `rect_step` in turn, up to `max_level` and `max_rect`. `maxReads` caps the
/// cells read (re-reads included), for a run that must not depend on the clock.
pub(crate) struct Stage2Plan {
    pub(crate) adaptive: bool,
    pub(crate) max_level: u32,
    pub(crate) max_rect: usize,
    pub(crate) rect: usize,
    pub(crate) rect_step: usize,
    pub(crate) max_reads: Option<u64>,
}

impl Stage2Plan {
    pub(crate) fn of(value: &Value, rect: usize, deadline: bool) -> Result<Stage2Plan, String> {
        let count = |key: &str| -> Result<Option<u64>, String> {
            match value.get(key).filter(|v| !v.is_null()) {
                None => Ok(None),
                Some(v) => v.as_u64().map(Some).ok_or_else(|| format!("ctsSelectionSolve's {key} is a count")),
            }
        };
        let adaptive = match value.get("adaptive").filter(|v| !v.is_null()) {
            None => deadline,
            Some(v) => v.as_bool().ok_or("ctsSelectionSolve's adaptive is a flag")? && deadline,
        };
        Ok(Stage2Plan {
            adaptive,
            max_level: count("maxLevel")?.unwrap_or(3).min(8) as u32,
            max_rect: count("maxRect")?.map_or(2 * rect, |m| m as usize).max(rect),
            rect,
            rect_step: count("rectStep")?.unwrap_or(4).max(1) as usize,
            max_reads: count("maxReads")?,
        })
    }

    /// The next (level, width) once the rectangle holds no cell below `level`: deeper and wider
    /// in turn (deeper first), each up to its cap (`width` at most `n`); None when both are.
    pub(crate) fn next(&self, level: u32, width: usize, n: usize) -> Option<(u32, usize)> {
        let max_rect = self.max_rect.min(n);
        let widened = width.saturating_sub(self.rect).div_ceil(self.rect_step) as u32;
        let can_deepen = level < self.max_level;
        let can_widen = width < max_rect;
        if can_deepen && (level <= widened || !can_widen) {
            Some((level + 1, width))
        } else if can_widen {
            Some((level, width.saturating_add(self.rect_step).min(max_rect)))
        } else {
            None
        }
    }
}

/// Phase C-2: the milliseconds stage 2's cells took, by level, for the next cell's estimate.
#[derive(Default)]
pub(crate) struct LevelCosts {
    by_level: Vec<(f64, u64)>,
}

impl LevelCosts {
    pub(crate) fn add(&mut self, level: u32, ms: f64) {
        let l = level as usize;
        if self.by_level.len() <= l {
            self.by_level.resize(l + 1, (0.0, 0));
        }
        self.by_level[l].0 += ms;
        self.by_level[l].1 += 1;
    }

    /// A cell's expected milliseconds at `level`: the level's own mean, else the deepest level
    /// below it with a cell scaled by the simulations (twice a level), else 0 (nothing read yet).
    pub(crate) fn estimate_ms(&self, level: u32) -> f64 {
        for l in (0..=level as usize).rev() {
            if let Some(&(ms, k)) = self.by_level.get(l) {
                if k > 0 {
                    return ms / k as f64 * f64::from(1u32 << (level as usize - l).min(16));
                }
            }
        }
        0.0
    }

    pub(crate) fn mean_ms(&self) -> Vec<f64> {
        self.by_level.iter().map(|(ms, k)| if *k > 0 { ms / *k as f64 } else { 0.0 }).collect()
    }
}

/// splitmix64 of a stage-2 branch's (seed, sheet, row, column, branch): its tree's seed.
fn branch_seed(seed: u64, parts: [u64; 4]) -> u64 {
    let mut h = seed;
    for p in parts {
        h ^= p.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_add(h << 6).wrapping_add(h >> 2);
        let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h = z ^ (z >> 31);
    }
    h
}

fn bayes_json(b: &Bayes) -> Value {
    json!({ "value": b.value, "x": b.x, "ys": b.ys })
}

/// `ctsSelectionSolve` (Phase C-1; the module's docstring).
pub fn cts_selection_solve(reg: &Reg, encoder: &Encoder, value: &Value) -> Value {
    match cts_selection(reg, encoder, value) {
        Ok(answer) | Err(answer) => answer,
    }
}

fn cts_selection(reg: &Reg, encoder: &Encoder, value: &Value) -> Result<Value, Value> {
    use crate::hiddenbench::SheetSet;
    let started = Instant::now();
    let sets = |v: &Value| -> Vec<SheetSet> { v.as_array().map(|a| a.iter().map(crate::hiddenbench::sheet_set).collect()).unwrap_or_default() };
    let server = crate::served::Server::from_json(&value["server"]).map_err(fault)?;
    let rules = crate::encode::EncodeRules {
        mega_from_slots: value.get("encoding").and_then(|e| e.get("megaFromSlots")).and_then(Value::as_bool).unwrap_or(false),
    };
    let ours = sets(&value["ours"]);
    let classes: Vec<Vec<SheetSet>> = value["classes"].as_array().map(|a| a.iter().map(sets).collect()).unwrap_or_default();
    if classes.is_empty() {
        return Err(fault("ctsSelectionSolve without a sheet"));
    }
    if classes.iter().any(|c| c.len() != ours.len()) {
        return Err(fault("every opposing sheet must have the same length as ours"));
    }
    let w: Vec<f64> = match value.get("weights").and_then(Value::as_array) {
        None => vec![1.0; classes.len()],
        Some(list) => list.iter().map(|v| v.as_f64().filter(|w| w.is_finite() && *w >= 0.0)).collect::<Option<Vec<_>>>().ok_or_else(|| fault("a sheet's weight is a number >= 0"))?,
    };
    if w.len() != classes.len() || w.iter().sum::<f64>() <= 0.0 {
        return Err(fault(format!("{} weights for {} sheets, summing above 0", w.len(), classes.len())));
    }
    let total: f64 = w.iter().sum();
    let w: Vec<f64> = w.iter().map(|v| v / total).collect();
    // Stage 2's settings are read before stage 1 is paid for.
    let rect = value.get("rect").and_then(Value::as_u64).unwrap_or(8) as usize;
    let how = if value.get("node").is_some_and(|n| !n.is_null()) && rect > 0 { Some(how_of(value)?) } else { None };
    let seed = value.get("seed").and_then(Value::as_u64).unwrap_or(0);
    let deadline = value.get("deadlineMs").and_then(Value::as_f64).filter(|t| t.is_finite() && *t > 0.0);
    let plan = Stage2Plan::of(value, rect, deadline.is_some()).map_err(fault)?;

    // Stage 1: every sheet's depth-1 matrix and the Bayesian game.
    let refs: Vec<&[SheetSet]> = classes.iter().map(Vec::as_slice).collect();
    let mut stats = crate::served::Stats::default();
    let (matrices, antisymmetry, evaluated) = match crate::selection::fill(reg, encoder, &server, rules, &ours, &refs, &mut stats) {
        Ok(filled) => filled,
        Err(crate::selection::FillFailed::Refused(why)) => return Err(fault(format!("the selection game: {why}"))),
        Err(crate::selection::FillFailed::Server(why)) => return Err(crate::beliefnode::server_failed(why)),
    };
    let selections = crate::selection::all_selections(ours.len(), reg.picked_team_size);
    let n = selections.len();
    let first = solve_sheets(&matrices, n, &w).map_err(fault)?;
    let stage1_seconds = started.elapsed().as_secs_f64();
    let mut answer = json!({
        "kind": "ctsSelectionSolve",
        "selections": selections,
        "weights": w,
        "stage1": bayes_json(&first),
        "evaluated": evaluated,
        "antisymmetry": antisymmetry,
        "stage1Seconds": stage1_seconds,
        "served": { "requests": stats.requests, "rows": stats.rows, "waitUs": stats.wait_ns as f64 / 1e3 },
    });
    let Some(how) = how else {
        answer["stage"] = json!("d1");
        answer["matrices"] = json!(crate::lp::f64s_text(&matrices.iter().flatten().copied().collect::<Vec<_>>()));
        answer["value"] = json!(first.value);
        answer["x"] = json!(first.x);
        answer["ys"] = json!(first.ys);
        answer["seconds"] = json!(started.elapsed().as_secs_f64());
        return Ok(answer);
    };

    // Stage 2: the rectangle read by M-SM, core first, until the deadline.
    // On any Stage-2 error (e.g. an unmodelled move or mid-rectangle server error), fall back
    // cleanly to Stage 1's Bayesian answer with a note rather than losing the whole selection.
    let (mut rows, mut cols) = rectangle(&matrices, n, &w, &first, rect);
    let planned = read_order(&rows, &cols).len();
    let pick = |sheet: &[SheetSet], sel: &[usize]| -> Vec<SheetSet> { sel.iter().map(|i| sheet[*i].clone()).collect() };
    // Each sheet's read cells in the order first read (a deeper read replaces its value in
    // place), and the level each was read at (`how.sims << level` simulations a branch).
    let mut read: Vec<Vec<(usize, f64)>> = vec![Vec::new(); classes.len()];
    let mut level_of: std::collections::HashMap<(usize, usize), u32> = std::collections::HashMap::new();
    let mut costs = LevelCosts::default();
    let (mut branches, mut sims, mut cut, mut reads) = (0u64, 0u64, false, 0u64);
    let (mut level, mut width, mut rounds) = (0u32, rect.min(n), 0u32);
    let mut stage2_error: Option<String> = None;
    'rounds: loop {
        rounds += 1;
        let order = read_order(&rows, &cols);
        for &(k, i, j) in &order {
            if level_of.get(&(k, i * n + j)).is_some_and(|l| *l >= level) {
                continue;
            }
            let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
            let est_ms = if plan.adaptive { costs.estimate_ms(level) } else { 0.0 };
            if deadline.is_some_and(|t| elapsed_ms + est_ms >= t) {
                cut = true;
                break 'rounds;
            }
            if plan.max_reads.is_some_and(|m| reads >= m) {
                break 'rounds;
            }
            let began = Instant::now();
            let (mine, theirs) = (pick(&ours, &selections[i]), pick(&classes[k], &selections[j]));
            let (mine, theirs): (Vec<&SheetSet>, Vec<&SheetSet>) = (mine.iter().collect(), theirs.iter().collect());
            let level_sims = how.sims.saturating_mul(1u64 << level.min(16));
            let step: Result<f64, String> = (|| {
                let opening = crate::prep::opening(reg, [&mine, &theirs])?;
                let led = crate::resolve::commands::lead_branches(reg, &opening)?;
                let (mut total, mut weight) = (0.0, 0.0);
                for (b, (bw, pos)) in led.iter().enumerate() {
                    // Level 0 is the read before Phase C-2 to the bit; a deeper one its own seed.
                    let parts = [k as u64, i as u64, j as u64, b as u64];
                    let s = if level == 0 { branch_seed(seed, parts) } else { branch_seed(branch_seed(seed, parts), [u64::from(level), 0, 0, 0]) };
                    let (v, row) = read_branch(reg, encoder, &how, pos, s, level_sims).map_err(|e| e.to_string())?;
                    total += bw * v;
                    weight += bw;
                    branches += 1;
                    sims += row["read"]["sims"].as_u64().unwrap_or(0);
                }
                if weight <= 0.0 {
                    return Err("no opening lead branches".into());
                }
                Ok(total / weight)
            })();
            match step {
                Ok(val) => {
                    let cell = i * n + j;
                    match read[k].iter_mut().find(|(c, _)| *c == cell) {
                        Some(slot) => slot.1 = val,
                        None => read[k].push((cell, val)),
                    }
                    level_of.insert((k, cell), level);
                    costs.add(level, began.elapsed().as_secs_f64() * 1e3);
                    reads += 1;
                }
                Err(why) => {
                    stage2_error = Some(why);
                    break 'rounds;
                }
            }
        }
        if !plan.adaptive || read.iter().any(Vec::is_empty) {
            break;
        }
        // Phase C-2: the time left goes to the game as it now stands: the rectangle re-centred
        // on the shifted game's answer (its new cells read), then, once it holds no cell below
        // the level, the core read deeper and the rectangle widened in turn.
        let (deep, _) = shifted(&matrices, &read);
        let eq = match solve_sheets(&deep, n, &w) {
            Ok(eq) => eq,
            Err(why) => {
                stage2_error = Some(why);
                break 'rounds;
            }
        };
        loop {
            (rows, cols) = rectangle(&deep, n, &w, &eq, width);
            let fresh = read_order(&rows, &cols).iter().any(|&(k, i, j)| level_of.get(&(k, i * n + j)).is_none_or(|l| *l < level));
            if fresh {
                break;
            }
            match plan.next(level, width, n) {
                Some((l, wd)) => (level, width) = (l, wd),
                None => break 'rounds,
            }
        }
    }
    // If Stage 2 failed or the deadline stopped before every sheet got at least 1 cell,
    // return Stage 1 cleanly so partially-shifted sheets never bias against unshifted sheets.
    let all_read = read.iter().all(|cells| !cells.is_empty());
    if stage2_error.is_some() || !all_read {
        answer["matrices"] = json!(crate::lp::f64s_text(&matrices.iter().flatten().copied().collect::<Vec<_>>()));
        answer["stage"] = json!("d1");
        answer["value"] = json!(first.value);
        answer["x"] = json!(first.x);
        answer["ys"] = json!(first.ys);
        if let Some(why) = stage2_error {
            answer["stage2Error"] = json!(why);
        }
        answer["read"] = json!({
            "cells": read.iter().map(Vec::len).sum::<usize>(),
            "planned": planned,
            "perSheet": read.iter().map(Vec::len).collect::<Vec<_>>(),
            "rows": rows,
            "cols": cols,
            "branches": branches,
            "sims": sims,
            "cut": cut,
            "fallback": true,
            "reads": reads,
            "rounds": rounds,
            "level": level,
            "width": width,
            "adaptive": plan.adaptive,
        });
        answer["seconds"] = json!(started.elapsed().as_secs_f64());
        return Ok(answer);
    }
    let (deep, shifts) = shifted(&matrices, &read);
    let second = solve_sheets(&deep, n, &w).map_err(fault)?;
    answer["matrices"] = json!(crate::lp::f64s_text(&deep.iter().flatten().copied().collect::<Vec<_>>()));
    answer["stage"] = json!("sm");
    answer["value"] = json!(second.value);
    answer["x"] = json!(second.x);
    answer["ys"] = json!(second.ys);
    answer["shift"] = json!(shifts);
    answer["read"] = json!({
        "cells": read.iter().map(Vec::len).sum::<usize>(),
        "planned": planned,
        "perSheet": read.iter().map(Vec::len).collect::<Vec<_>>(),
        "rows": rows,
        "cols": cols,
        "branches": branches,
        "sims": sims,
        "cut": cut,
        "seconds": started.elapsed().as_secs_f64() - stage1_seconds,
        "reads": reads,
        "rounds": rounds,
        "level": level,
        "width": width,
        "levels": (0..=level).map(|l| level_of.values().filter(|v| **v == l).count()).collect::<Vec<_>>(),
        "levelMs": costs.mean_ms(),
        "adaptive": plan.adaptive,
    });
    answer["seconds"] = json!(started.elapsed().as_secs_f64());
    Ok(answer)
}

fn run_cells(reg: &Reg, encoder: &Encoder, value: &Value) -> Result<Value, Value> {
    let (how, cells) = cells_of(value)?;
    let started = Instant::now();
    let mut values = Vec::with_capacity(cells.len());
    let mut out = Vec::with_capacity(cells.len());
    for cell in cells {
        let branches = cell.as_array().expect("checked");
        let (mut total, mut weight) = (0.0, 0.0);
        let mut rows = Vec::with_capacity(branches.len());
        for b in branches {
            let w = b["weight"].as_f64().expect("checked");
            let pos = crate::held::position(&b["position"]);
            if &*pos.format != reg.format_id.as_str() {
                return Err(fault(format!("position is {} but the regulation is {}", pos.format, reg.format_id)));
            }
            let (v, row) = read_branch(reg, encoder, &how, &pos, b["seed"].as_u64().expect("checked"), how.sims)?;
            total += w * v;
            weight += w;
            rows.push(row);
        }
        let v = total / weight;
        values.push(v);
        out.push(json!({ "value": v, "branches": rows }));
    }
    Ok(json!({ "values": values, "cells": out, "seconds": started.elapsed().as_secs_f64() }))
}

/// One branch's value (side 0's win probability) and its read's counts.
fn read_branch(reg: &Reg, encoder: &Encoder, how: &Cells, pos: &Position, seed: u64, sims: u64) -> Result<(f64, Value), Value> {
    if pos.ended {
        return Err(fault("a selection cell's position has ended"));
    }
    let began = Instant::now();
    // Both benches open: one exact completion a side, so both sides rank from the position.
    let exact = vec![Item { exact: true, species: Vec::new(), slots: Vec::new(), weight: 1.0, position: None, pk: Vec::new() }];
    let open = Shape { jobs: [true, true], solve: [true, true], plain: true };
    let node = node_shaped(how.base, pos, [&exact, &exact], open);
    debug_assert!(node.same);
    let views = [&node.views[0], &node.views[1]];
    let (_, kept) = crate::qmenus::vp_menus(reg, encoder, how.args.rules, how.properties, &how.vp, pos, views, node.same, how.args.widths)?;
    if kept[0].is_empty() || kept[1].is_empty() {
        return Err(fault("a selection cell's menu is empty"));
    }
    let mut start = node.asked;
    start["kind"] = json!("smStart");
    start["side"] = json!(0);
    start["menus"] = json!([codes_of(&kept[0]), codes_of(&kept[1])]);
    start["weights"] = json!([1.0]);
    start["outside"] = Value::Null;
    let mut settings = how.settings.clone();
    settings["seed"] = json!(seed);
    start["sm"] = settings;
    let root = crate::deepen::sm_decide(reg, encoder, &start, sims)?;
    if root.side != 0 || choices(&root.own) != choices(&kept[0]) || choices(&root.other) != choices(&kept[1]) {
        return Err(fault("selectionSm: the read's root is not side 0's over the cell's menus"));
    }
    // Side 0's prices are its win probability; the LP's value is in them up to its tolerance.
    if !root.value.is_finite() || !(-1e-6..=1.0 + 1e-6).contains(&root.value) {
        return Err(fault(format!("selectionSm: the root's value {} is not a probability", root.value)));
    }
    let v = root.value.clamp(0.0, 1.0);
    Ok((v, json!({
        "value": v,
        "m": kept[0].len(),
        "n": kept[1].len(),
        "seconds": began.elapsed().as_secs_f64(),
        "read": root.stats,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Value {
        json!({
            "kind": "selectionSm",
            "node": { "widths": [4, 4], "server": { "address": "h:1", "model": "value", "shm": "a", "bytes": 64 } },
            "sm": { "prior": "vp", "vpServer": { "address": "h:1", "model": "vpq", "shm": "b", "bytes": 64 } },
            "sims": 8,
            "cells": [[{ "weight": 1.0, "seed": 3, "position": { "format": "x" } }]],
        })
    }

    /// The request is read before any server is asked: a good one passes, and each missing or
    /// bad key is refused by name (the control: the good request is not refused).
    #[test]
    fn a_request_is_checked_before_any_read() {
        let good = request();
        let (how, cells) = cells_of(&good).map_err(|e| e.to_string()).unwrap();
        assert_eq!((how.sims, cells.len(), how.args.widths, how.properties), (8, 1, [4, 4], true));
        let refused = |edit: &dyn Fn(&mut Value), why: &str| {
            let mut bad = request();
            edit(&mut bad);
            let got = cells_of(&bad).err().unwrap_or_else(|| panic!("not refused: {why}"));
            assert!(got["fault"].as_str().unwrap().contains(why), "{got} lacks {why}");
        };
        refused(&|v| v["node"] = Value::Null, "without a node");
        refused(&|v| v["node"]["sm"] = json!({}), "carry no sm");
        refused(&|v| v["sm"] = Value::Null, "without sm");
        refused(&|v| v["sm"]["prior"] = json!("q"), "vp prior");
        refused(&|v| v["sm"]["vpServer"] = Value::Null, "needs a vpServer");
        refused(&|v| v["sims"] = json!(0), "positive count");
        refused(&|v| v["cells"] = Value::Null, "without cells");
        refused(&|v| v["cells"] = json!([[]]), "no branch");
        refused(&|v| v["cells"][0][0]["weight"] = json!(0.0), "weight");
        refused(&|v| v["cells"][0][0]["seed"] = Value::Null, "without a seed");
        refused(&|v| v["cells"][0][0]["position"] = json!({ "held": 7 }), "written out");
    }

    /// Phase C-1: one sheet (K = 1) is the open selection game: `solve_sheets` answers the
    /// one-class LP's value and strategies, and a second stage that read nothing changes nothing.
    #[test]
    fn one_sheet_is_the_open_selection_game() {
        let mut rng = crate::smnode::Rng::new(7);
        let n = 6;
        let m: Vec<f64> = (0..n * n).map(|_| rng.unit()).collect();
        let open = crate::lp::solve(&m, n, n, 1e-9).unwrap();
        let one = solve_sheets(&[m.clone()], n, &[1.0]).unwrap();
        assert!((one.value - open.value()).abs() < 1e-9);
        assert!(one.x.iter().zip(&open.x).all(|(a, b)| (a - b).abs() < 1e-7), "{:?} {:?}", one.x, open.x);
        let (same, shift) = shifted(&[m.clone()], &[Vec::new()]);
        assert_eq!((same[0].clone(), shift), (m.clone(), vec![0.0]));
        let again = solve_sheets(&same, n, &[1.0]).unwrap();
        assert_eq!(again.x, one.x);
    }

    /// Phase C-1: two sheets, a Trick Room one (weight 0.6, the likeliest) and a fast Choice
    /// Scarf one. Row 0 beats Trick Room and loses to the Scarf sheet, row 1 the other way round,
    /// row 2 holds against both. Read against the likeliest sheet alone the answer is row 0; the
    /// Bayesian game hedges with row 2 and is worth more under the true mixture.
    #[test]
    fn two_sheets_hedge_instead_of_fitting_the_likeliest() {
        let n = 3;
        let trick_room = vec![0.8, 0.8, 0.9, 0.3, 0.3, 0.4, 0.6, 0.6, 0.7];
        let scarf = vec![0.1, 0.1, 0.2, 0.8, 0.8, 0.9, 0.6, 0.6, 0.7];
        let w = [0.6, 0.4];
        let map = solve_sheets(&[trick_room.clone()], n, &[1.0]).unwrap();
        let both = solve_sheets(&[trick_room.clone(), scarf.clone()], n, &w).unwrap();
        assert!(map.x[0] > 0.99, "{:?}", map.x);
        assert!(both.x[2] > 0.99, "{:?}", both.x);
        // Under the mixture: the likeliest sheet's answer is worth 0.52, the Bayesian one 0.6.
        let worth = |x: &[f64]| -> f64 {
            [&trick_room, &scarf].iter().zip(w).map(|(m, wk)| {
                wk * (0..n).map(|j| (0..n).map(|i| x[i] * m[i * n + j]).sum::<f64>()).fold(f64::INFINITY, f64::min)
            }).sum()
        };
        assert!((worth(&map.x) - 0.52).abs() < 1e-6 && (worth(&both.x) - 0.6).abs() < 1e-6, "{} {}", worth(&map.x), worth(&both.x));
        assert!((both.value - 0.6).abs() < 1e-6);
        // Stage 2's rectangle: the support first, then the best rows/replies; read core first.
        let (rows, cols) = rectangle(&[trick_room.clone(), scarf.clone()], n, &w, &both, 2);
        assert_eq!(rows[0], 2);
        assert_eq!(rows.len(), 2);
        assert!(cols.iter().all(|c| c.len() == 2));
        let order = read_order(&rows, &cols);
        assert_eq!(order.len(), 8);
        assert_eq!(order[0], (0, rows[0], cols[0][0]));
        assert_eq!(order[1], (1, rows[0], cols[1][0]));
        // A deeper read that finds row 2 weaker against the Scarf sheet moves the whole sheet by
        // the mean it moved, the read cell to its own value.
        let (deep, shift) = shifted(&[trick_room.clone(), scarf.clone()], &[Vec::new(), vec![(2 * n, 0.4)]]);
        assert!(shift[0] == 0.0 && (shift[1] + 0.2).abs() < 1e-12, "{shift:?}");
        assert!((deep[1][2 * n] - 0.4).abs() < 1e-12 && (deep[1][n] - 0.6).abs() < 1e-12);
    }

    /// Phase C-2: without a deadline (or with `adaptive` false) stage 2 is the single pass of
    /// Phase C-1; with one, the time left deepens and widens in turn up to the caps.
    #[test]
    fn stage2_is_adaptive_only_with_a_deadline() {
        let plan = |v: Value, deadline: bool| Stage2Plan::of(&v, 8, deadline).unwrap();
        assert!(!plan(json!({}), false).adaptive);
        assert!(!plan(json!({ "adaptive": true }), false).adaptive);
        assert!(plan(json!({}), true).adaptive);
        assert!(!plan(json!({ "adaptive": false }), true).adaptive);
        let p = plan(json!({}), true);
        assert_eq!((p.max_level, p.max_rect, p.rect_step, p.max_reads), (3, 16, 4, None));
        let p = plan(json!({ "maxLevel": 1, "maxRect": 4, "maxReads": 7 }), true);
        // A cap below `rect` is `rect`: the planned rectangle is always read.
        assert_eq!((p.max_level, p.max_rect, p.max_reads), (1, 8, Some(7)));
        assert!(Stage2Plan::of(&json!({ "maxLevel": -1 }), 8, true).is_err());
        assert!(Stage2Plan::of(&json!({ "adaptive": 1 }), 8, true).is_err());
    }

    #[test]
    fn stage2_deepens_and_widens_in_turn_up_to_the_caps() {
        let p = Stage2Plan { adaptive: true, max_level: 2, max_rect: 16, rect: 8, rect_step: 4, max_reads: None };
        let mut at = (0u32, 8usize);
        let mut seen = vec![at];
        while let Some(next) = p.next(at.0, at.1, 90) {
            at = next;
            seen.push(at);
        }
        assert_eq!(seen, vec![(0, 8), (1, 8), (1, 12), (2, 12), (2, 16)]);
        // The width never passes the game's own side.
        assert_eq!(p.next(2, 8, 10), Some((2, 10)));
        assert_eq!(p.next(2, 10, 10), None);
        // With the width capped at `rect`, only deeper.
        let q = Stage2Plan { max_rect: 8, ..p };
        assert_eq!(q.next(0, 8, 90), Some((1, 8)));
        assert_eq!(q.next(2, 8, 90), None);
    }

    #[test]
    fn a_cell_estimate_scales_with_the_simulations() {
        let mut c = LevelCosts::default();
        assert_eq!(c.estimate_ms(0), 0.0);
        assert_eq!(c.estimate_ms(2), 0.0);
        c.add(0, 10.0);
        c.add(0, 30.0);
        assert_eq!(c.estimate_ms(0), 20.0);
        // No cell at level 2 yet: level 0's mean, four times the simulations.
        assert_eq!(c.estimate_ms(2), 80.0);
        c.add(1, 50.0);
        assert_eq!(c.estimate_ms(1), 50.0);
        assert_eq!(c.estimate_ms(2), 100.0);
        assert_eq!(c.mean_ms(), vec![20.0, 50.0]);
    }
}
