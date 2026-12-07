//! The read as it stands: the lines of a walk of the tree, the snapshot `deepenStart` and
//! `deepenRun` answer, a cell's dump and `deepenRun`'s `fill` check.

use super::*;

impl Read {
    /// Why each deepened line stopped: (finished game, nothing worth a step, at the guard,
    /// the budget stopped first) -- `deepen._Watch`.
    fn lines(&self) -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut stack: Vec<&Branches> = self.root.children.values().collect();
        while let Some(kids) = stack.pop() {
            for (_, kid) in kids {
                match kid {
                    Kid::Done(_) => out[0] += 1,
                    Kid::Node(at) => {
                        let node = &self.nodes[*at];
                        if !node.children.is_empty() {
                            stack.extend(node.children.values());
                            continue;
                        }
                        let n = node.n();
                        let worth = node
                            .signal()
                            .iter()
                            .enumerate()
                            .any(|(c, s)| *s > 0.0 && !node.refused.contains(&(c / n, c % n)));
                        out[if !worth {
                            1
                        } else if node.level >= self.levels {
                            2
                        } else {
                            3
                        }] += 1;
                    }
                }
            }
        }
        out
    }

    /// The read as it stands. ``walk`` false answers the lines of the last walk
    /// (`lines_seen`, ``linesFresh`` false) instead of walking the tree again: a walk costs
    /// the tree's size, and a long read is asked for a snapshot several times a second.
    pub(super) fn snapshot(&mut self, walk: bool) -> Value {
        if walk {
            self.lines_seen = self.lines();
        }
        let root = &self.root;
        let flat: Vec<f64> = root.prices.iter().flatten().copied().collect();
        let oracle = self.oracle.as_ref();
        let mut out = json!({
            "own": codes(&root.own),
            "other": codes(&root.other),
            "x": root.eq.x,
            "ys": root.eq.ys,
            "value": root.eq.value,
            "prices": f64s_text(&flat),
            "cells": self.spent,
            "refines": self.refines,
            "fills": self.fills,
            "expanded": self.expanded,
            "depth": 1 + self.deepest,
            "refused": self.refused_count,
            "oracle": oracle.is_some(),
            "probed": oracle.map_or(0, |o| o.probed),
            "probes": oracle.map_or(0, |o| o.probes),
            "widened": oracle.map_or(0, |o| o.widened),
            "swapped": oracle.map_or(0, |o| o.swapped),
            "classes": root.prices.len(),
            "steps": self.steps,
            "exhausted": self.exhausted,
            "levels": self.levels,
            "lines": self.lines_seen,
            "linesFresh": walk,
            "guarded": self.guarded,
            "nodes": self.nodes.len(),
            "childPasses": self.child_passes,
            "childRanked": self.child_ranked,
            "waitUs": self.wait_us,
            "grown": self.grown,
            "grownCells": self.grown_cells,
            "levelSum": self.level_sum,
            "rootSum": self.root_sum,
            "batch": self.batch,
            "rootSolves": root.solves,
            "parallelFills": self.parallel_fills,
            "cutSteps": self.cut,
            "phaseUs": PHASES.iter().zip(self.phase_us).map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "elapsedMs": self.elapsed.as_secs_f64() * 1e3,
            "unmodelled": self.notes.iter().collect::<Vec<_>>(),
            // The root's cells read deeper than the leaf, and the ones refused: (k, i, j),
            // what a page marks as a pair's reading (`progress.Reader`).
            "deep": root.children.keys().map(|&(k, i, j)| [k, i, j]).collect::<Vec<_>>(),
            "refusedCells": root.refused.iter().map(|&(k, i, j)| [k, i, j]).collect::<Vec<_>>(),
        });
        if let (Some(avail), Some(world_cols)) = (&root.avail, &root.world_cols) {
            // Phase C-1: each world's reply on its own menu (its order), and the replies' mixture
            // over the union's columns (`other`) at the worlds' weights.
            let by_world: Vec<Vec<f64>> = world_cols
                .iter()
                .enumerate()
                .map(|(k, c)| c.iter().map(|&j| root.eq.ys.get(k).and_then(|y| y.get(j)).copied().unwrap_or(0.0)).collect())
                .collect();
            let n = root.n();
            let mut marginal = vec![0.0; n];
            for (k, y) in root.eq.ys.iter().enumerate() {
                for (m, q) in marginal.iter_mut().zip(y) {
                    *m += root.w[k] * q;
                }
            }
            out["avail"] = json!(avail);
            out["worldCols"] = json!(world_cols);
            out["ysByWorld"] = json!(by_world);
            out["otherMarginal"] = json!(marginal);
        }
        out["liveBranches"] = json!(self.live_branches);
        out["owedBranches"] = json!(self.owed_branches);
        out["replaced"] = json!(self.replaced_count);
        out["resumed"] = json!(self.resumed_count);
        out["iterLevels"] = json!(self.iterative.map(|_| self.iter_levels));
        out["decided"] = json!(self.decided);
        out["leafRequests"] = json!(self.leaf_requests);
        out["qRequests"] = json!(self.q_requests);
        out["foldedCells"] = json!(self.folded_cells);
        if let Some(cache) = &self.child_cache {
            out["childCache"] = json!({
                "hits": cache.hits, "misses": cache.misses, "savedCells": cache.saved_cells,
                "positions": cache.fills.len(),
            });
        }
        if let Some(oracle) = &self.child_oracle {
            let c = &self.child_oracle_count;
            out["childOracle"] = json!({
                "base": oracle.base, "pool": oracle.pool, "rounds": oracle.rounds, "tol": oracle.tol,
                "nodes": c.nodes, "probeCells": c.probe_cells, "added": c.added, "refused": c.refused,
                "still": c.still, "rects": c.rects,
            });
        }
        out
    }

    /// IKA-477: a root cell's subtree for inspection (`deepenRun`'s `dump`, a debugging aid): the
    /// completion's position, the pair, and each branch's weight with its finished result or its
    /// child node (position, menus, matrix, value, strategies, refined cells).
    pub(super) fn dump(&self, cell: &Value) -> Value {
        let Some(c) = cell.as_array().filter(|c| c.len() == 3) else {
            return json!({ "fault": "a dumped cell is [k, i, j]" });
        };
        let key = (c[0].as_u64().unwrap_or(0) as usize, c[1].as_u64().unwrap_or(0) as usize, c[2].as_u64().unwrap_or(0) as usize);
        if key.0 >= self.root.comps.len() || key.1 >= self.root.m() || key.2 >= self.root.n() {
            return json!({ "fault": "a dumped cell is outside the root" });
        }
        let node = |at: usize| -> Value {
            let n = &self.nodes[at];
            json!({
                "position": n.pos.to_json(),
                "rows": codes(&n.rows),
                "cols": codes(&n.cols),
                "payoff": n.payoff,
                "value": n.eq.value,
                "x": n.eq.x,
                "y": n.eq.ys[0],
                "refined": n.children.keys().map(|&(i, j)| [i, j]).collect::<Vec<_>>(),
            })
        };
        let pair = self.root.pair(key.1, key.2);
        json!({
            "cell": [key.0, key.1, key.2],
            "position": self.root.comps[key.0].to_json(),
            "pair": [codes(std::slice::from_ref(&pair[0])), codes(std::slice::from_ref(&pair[1]))],
            "price": self.root.prices[key.0][key.1 * self.root.n() + key.2],
            "branches": self.root.children.get(&key).map(|kids| kids.iter().map(|(w, kid)| match kid {
                Kid::Done(v) => json!({ "weight": w, "done": v }),
                Kid::Node(at) => json!({ "weight": w, "node": node(*at) }),
            }).collect::<Vec<_>>()),
        })
    }

    /// H2, a test and debug hook (as `dump` is; nothing on the production roads asks for it):
    /// the matrix a child without the oracle is filled with on
    /// `{"position": P, "rows": [A..], "cols": [A..]}` (side 0's, side 1's), and its value; the
    /// read is left as it was (`deepenRun`'s `fill`). A malformed ask answers a fault rather
    /// than a panic, which would lose the read (`deepen_run` holds it out of `READS` until
    /// the answer is made).
    pub(super) fn fill_check(&self, reg: &Reg, encoder: &crate::encode::Encoder, ask: &Value) -> Value {
        let position = &ask["position"];
        if crate::held::held_id(position).is_none() && position["sides"].as_array().is_none_or(|s| s.len() != 2) {
            return json!({ "fault": "fill's position is neither a position of two sides nor a held one" });
        }
        let (rows, cols) = match (read_codes(&ask["rows"], "fill's rows"), read_codes(&ask["cols"], "fill's cols")) {
            (Ok(rows), Ok(cols)) => (rows, cols),
            (Err(e), _) | (_, Err(e)) => return json!({ "fault": e }),
        };
        // What the shape check above cannot see (a held number the port does not hold, a side
        // that does not read) panics deeper down: caught here, a fault.
        let filled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let pos = crate::held::position(position);
            let request = child_request(&self.child_base, reg, &pos, &rows, &cols, false);
            child_fill(reg, encoder, &request, rows.len(), cols.len())
        }));
        let Ok(got) = filled else {
            return json!({ "fault": "fill's ask could not be filled (a malformed position?)" });
        };
        match got.filled.got {
            Ok(Ok(payoff)) => json!({ "payoff": payoff, "value": got.eq.map(|e| e.value) }),
            Ok(Err(why)) => json!({ "refused": why }),
            Err(fault) => fault,
        }
    }
}
