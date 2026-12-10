//! The root's swap oracle: the outside actions asked against the other side's support, the
//! root grown by the one that gains most, and a weightless action swapped out.

use super::*;

impl Read {
    fn support_rows(&self) -> Vec<usize> {
        (0..self.root.m()).filter(|&i| self.root.eq.x[i] > SUPPORT).collect()
    }

    fn support_cols(&self) -> Vec<Vec<usize>> {
        self.root.eq.ys.iter().map(|y| (0..y.len()).filter(|&j| y[j] > SUPPORT).collect()).collect()
    }

    fn outside(&self, role: usize) -> Vec<SideAct> {
        let Some(oracle) = &self.oracle else { return Vec::new() };
        let menu = if role == 0 { &self.root.own } else { &self.root.other };
        let on: HashSet<String> = menu.iter().map(choice).collect();
        oracle.candidates[role]
            .iter()
            .filter(|a| {
                let c = choice(a);
                !on.contains(&c) && !oracle.dropped[role].contains(&c)
            })
            .cloned()
            .collect()
    }

    /// Each action's interned id (`Oracle::id`); all None without an oracle.
    fn ids_of(&self, list: &[SideAct]) -> Vec<Option<u32>> {
        match &self.oracle {
            Some(o) => list.iter().map(|a| o.id(a)).collect(),
            None => vec![None; list.len()],
        }
    }

    /// Whether the cell of the two ids is known.
    fn known(&self, a: Option<u32>, b: Option<u32>) -> bool {
        self.oracle.as_ref().is_some_and(|o| o.known_ids(a, b))
    }

    /// Fill `rows` x `cols` in every completion and remember each cell (`_BeliefOracle._ask`).
    fn ask(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, rows: &[SideAct], cols: &[SideAct]) -> Result<(), Value> {
        if rows.is_empty() || cols.is_empty() {
            return Ok(());
        }
        let prices = self.root_fill(reg, encoder, rows, cols)?;
        let k = prices.len();
        let oracle = self.oracle.as_mut().expect("an oracle");
        let row_ids: Vec<u32> = rows.iter().map(|a| oracle.intern(a)).collect();
        let col_ids: Vec<u32> = cols.iter().map(|b| oracle.intern(b)).collect();
        for (r, &a) in row_ids.iter().enumerate() {
            for (c, &b) in col_ids.iter().enumerate() {
                oracle.known.insert((a, b), prices.iter().map(|p| p[r * cols.len() + c]).collect());
            }
        }
        let cells = (rows.len() * cols.len() * k) as u64;
        oracle.probed += cells;
        self.spent += cells;
        self.fills += 1;
        Ok(())
    }

    /// `_BeliefOracle.probe`: the outside actions against the other side's support.
    pub(super) fn probe(&mut self, reg: &Reg, encoder: &crate::encode::Encoder) -> Result<(), Value> {
        let union: BTreeSet<usize> = self.support_cols().into_iter().flatten().collect();
        let support = self.support_rows();
        let (out_rows, out_cols) = (self.outside(0), self.outside(1));
        // Every action's id once, the cells' checks below on pairs of integers.
        let (own_ids, other_ids) = (self.ids_of(&self.root.own), self.ids_of(&self.root.other));
        let (out_row_ids, out_col_ids) = (self.ids_of(&out_rows), self.ids_of(&out_cols));
        let (rows, row_ids): (Vec<SideAct>, Vec<Option<u32>>) = out_rows
            .into_iter()
            .zip(out_row_ids)
            .filter(|(_, a)| union.iter().any(|&j| !self.known(*a, other_ids[j])))
            .unzip();
        let cols_needed: Vec<SideAct> = union
            .iter()
            .filter(|&&j| row_ids.iter().any(|a| !self.known(*a, other_ids[j])))
            .map(|&j| self.root.other[j].clone())
            .collect();
        let (outside_cols, col_ids): (Vec<SideAct>, Vec<Option<u32>>) = out_cols
            .into_iter()
            .zip(out_col_ids)
            .filter(|(_, b)| support.iter().any(|&i| !self.known(own_ids[i], *b)))
            .unzip();
        let rows_needed: Vec<SideAct> = support
            .iter()
            .filter(|&&i| col_ids.iter().any(|b| !self.known(own_ids[i], *b)))
            .map(|&i| self.root.own[i].clone())
            .collect();
        if (rows.is_empty() || cols_needed.is_empty()) && (outside_cols.is_empty() || rows_needed.is_empty()) {
            return Ok(());
        }
        self.ask(reg, encoder, &rows, &cols_needed)?;
        self.ask(reg, encoder, &rows_needed, &outside_cols)?;
        self.oracle.as_mut().expect("an oracle").probes += 1;
        Ok(())
    }

    /// `_BeliefOracle.widen`: the outside action that gains most joins, if one gains.
    pub(super) fn widen(&mut self, reg: &Reg, encoder: &crate::encode::Encoder) -> Result<bool, Value> {
        let Some((role, key)) = self.widen_add(reg, encoder)? else { return Ok(false) };
        self.swap_out(role, &key);
        self.widen_stall();
        Ok(true)
    }

    /// The oracle stops widening once it has widened `cap` times.
    pub(super) fn widen_stall(&mut self) {
        let oracle = self.oracle.as_mut().expect("an oracle");
        if oracle.widened as usize >= oracle.cap {
            oracle.stalled = true;
        }
    }

    /// `widen` up to its swap: the outside action that gains most joins (its role and choice
    /// text), if one gains and the root's LP solves with it (`swap_out` comes next).
    pub(super) fn widen_add(&mut self, reg: &Reg, encoder: &crate::encode::Encoder) -> Result<Option<(usize, String)>, Value> {
        if self.oracle.as_ref().is_none_or(|o| o.stalled) {
            return Ok(None);
        }
        let root = &self.root;
        let (m, n) = (root.m(), root.n());
        let value = root.eq.value;
        let support = self.support_rows();
        let cols = self.support_cols();
        let earned: Vec<f64> = (0..root.prices.len())
            .map(|k| {
                let p = &root.prices[k];
                (0..m).map(|i| root.eq.x[i] * (0..n).map(|j| p[i * n + j] * root.eq.ys[k][j]).sum::<f64>()).sum()
            })
            .collect();
        let oracle = self.oracle.as_ref().expect("an oracle");
        let (own_ids, other_ids) = (self.ids_of(&root.own), self.ids_of(&root.other));
        // A cell probe has filled (a missing one is a bug, as indexing the map always was).
        let line = |a: Option<u32>, b: Option<u32>| -> &Vec<f64> {
            &oracle.known[&(a.expect("a probed row"), b.expect("a probed column"))]
        };
        let mut best: Option<(f64, usize, SideAct)> = None;
        for role in 0..2 {
            for action in self.outside(role) {
                let key = oracle.id(&action);
                let gain = if role == 0 {
                    let mut got = 0.0;
                    for k in 0..root.prices.len() {
                        for &j in &cols[k] {
                            got += root.w[k] * root.eq.ys[k][j] * line(key, other_ids[j])[k];
                        }
                    }
                    got - value
                } else {
                    let mut gain = 0.0;
                    for k in 0..root.prices.len() {
                        let cost: f64 = support.iter().map(|&i| root.eq.x[i] * line(own_ids[i], key)[k]).sum();
                        gain += root.w[k] * (earned[k] - cost).max(0.0);
                    }
                    gain
                };
                if gain > ORACLE_TOLERANCE && best.as_ref().is_none_or(|(b, _, _)| gain > *b) {
                    best = Some((gain, role, action));
                }
            }
        }
        let Some((_, role, action)) = best else { return Ok(None) };
        let key = choice(&action);
        let others: Vec<SideAct> = if role == 0 { self.root.other.clone() } else { self.root.own.clone() };
        let pair = |a: Option<u32>, o: Option<u32>| if role == 0 { (a, o) } else { (o, a) };
        let (action_id, other_ids) = (self.ids_of(std::slice::from_ref(&action))[0], self.ids_of(&others));
        let missing: Vec<SideAct> = others
            .iter()
            .zip(&other_ids)
            .filter(|(_, o)| {
                let (a, b) = pair(action_id, **o);
                !self.known(a, b)
            })
            .map(|(o, _)| o.clone())
            .collect();
        if role == 0 {
            self.ask(reg, encoder, std::slice::from_ref(&action), &missing)?;
        } else {
            self.ask(reg, encoder, &missing, std::slice::from_ref(&action))?;
        }
        // Every pair is known now (`ask` interned what it filled).
        let (action_id, other_ids) = (self.ids_of(std::slice::from_ref(&action))[0], self.ids_of(&others));
        let oracle = self.oracle.as_ref().expect("an oracle");
        let lines: Vec<&Vec<f64>> = other_ids
            .iter()
            .map(|o| {
                let (a, b) = pair(action_id, *o);
                &oracle.known[&(a.expect("an asked row"), b.expect("an asked column"))]
            })
            .collect();
        let before = (self.root.prices.clone(), self.root.eq.clone());
        for (k, p) in self.root.prices.iter_mut().enumerate() {
            if role == 0 {
                p.extend(lines.iter().map(|l| l[k]));
            } else {
                let mut grown = Vec::with_capacity(m * (n + 1));
                for i in 0..m {
                    grown.extend_from_slice(&p[i * n..(i + 1) * n]);
                    grown.push(lines[i][k]);
                }
                *p = grown;
            }
        }
        if role == 0 {
            self.root.own.push(action);
        } else {
            self.root.other.push(action);
        }
        if !self.root.solve() {
            (self.root.prices, self.root.eq) = before;
            if role == 0 {
                self.root.own.pop();
            } else {
                self.root.other.pop();
            }
            self.oracle.as_mut().expect("an oracle").dropped[role].insert(key);
            return Ok(None);
        }
        self.oracle.as_mut().expect("an oracle").widened += 1;
        Ok(Some((role, key)))
    }

    /// Widen the root mid-read (`deepen._grow_belief`, IKA-354): `add` is side 0's and side 1's
    /// actions; those not on the root's menus yet are appended (this side's as rows, the other
    /// side's as columns) and filled at depth 1 in every completion, and the root is solved
    /// again. Every refined cell keeps its index and its tree. A root the LP cannot solve is put
    /// back whole. Returns the actions added.
    pub(super) fn grow(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, add: [Vec<SideAct>; 2]) -> Result<usize, Value> {
        if self.root.avail.is_some() {
            return Err(json!({ "fault": "a CTS root (theirsByWorld) does not grow its menus" }));
        }
        let [a0, a1] = add;
        let (mine, theirs) = if self.root.side == 0 { (a0, a1) } else { (a1, a0) };
        let fresh = |list: Vec<SideAct>, menu: &[SideAct]| -> Vec<SideAct> {
            let mut seen: HashSet<String> = menu.iter().map(choice).collect();
            list.into_iter().filter(|a| seen.insert(choice(a))).collect()
        };
        let rows = fresh(mine, &self.root.own);
        let cols = fresh(theirs, &self.root.other);
        if rows.is_empty() && cols.is_empty() {
            return Ok(0);
        }
        let before = (self.root.prices.clone(), self.root.eq.clone(), self.root.own.clone(), self.root.other.clone());
        let spent = self.spent;
        // Both lines are filled before the root is touched: a fill that fails leaves the read
        // as it was.
        let other = self.root.other.clone();
        let mut own = self.root.own.clone();
        own.extend(rows.iter().cloned());
        let row_lines = if rows.is_empty() { None } else { Some(self.root_fill(reg, encoder, &rows, &other)?) };
        let col_lines = if cols.is_empty() { None } else { Some(self.root_fill(reg, encoder, &own, &cols)?) };
        if let Some(lines) = row_lines {
            for (p, line) in self.root.prices.iter_mut().zip(lines) {
                p.extend(line);
            }
            self.root.own.extend(rows.iter().cloned());
            self.spent += (rows.len() * other.len() * self.root.comps.len()) as u64;
            self.fills += 1;
        }
        if let Some(lines) = col_lines {
            let (m, n, c) = (own.len(), self.root.other.len(), cols.len());
            for (p, line) in self.root.prices.iter_mut().zip(lines) {
                let mut grown = Vec::with_capacity(m * (n + c));
                for i in 0..m {
                    grown.extend_from_slice(&p[i * n..(i + 1) * n]);
                    grown.extend_from_slice(&line[i * c..(i + 1) * c]);
                }
                *p = grown;
            }
            self.root.other.extend(cols.iter().cloned());
            self.spent += (m * c * self.root.comps.len()) as u64;
            self.fills += 1;
        }
        if !self.root.solve() {
            (self.root.prices, self.root.eq, self.root.own, self.root.other) = before;
            self.grown_cells += self.spent - spent;
            return Ok(0);
        }
        if let Some(oracle) = self.oracle.as_mut() {
            for (role, list) in [(0, &rows), (1, &cols)] {
                let known: HashSet<String> = oracle.candidates[role].iter().map(choice).collect();
                oracle.candidates[role].extend(list.iter().filter(|a| !known.contains(&choice(a))).cloned());
            }
        }
        self.grown += (rows.len() + cols.len()) as u64;
        self.grown_cells += self.spent - spent;
        Ok(rows.len() + cols.len())
    }

    /// `_BeliefOracle._swap_out`: a weightless action of the role, with no refined or refused
    /// cell, leaves -- the one that loses most.
    pub(super) fn swap_out(&mut self, role: usize, added: &str) {
        let root = &self.root;
        let (m, n) = (root.m(), root.n());
        let (weightless, loss): (Vec<bool>, Vec<f64>) = if role == 0 {
            (root.eq.x.iter().map(|v| *v <= WEIGHTLESS).collect(), root.eq.row_loss.clone())
        } else {
            (
                (0..n).map(|j| root.eq.ys.iter().all(|y| y[j] <= WEIGHTLESS)).collect(),
                (0..n).map(|j| (0..root.prices.len()).map(|k| root.w[k] * root.eq.col_loss[k][j]).sum()).collect(),
            )
        };
        let busy: HashSet<usize> = root
            .children
            .keys()
            .chain(root.refused.iter())
            .map(|c| if role == 0 { c.1 } else { c.2 })
            .collect();
        let menu = if role == 0 { &root.own } else { &root.other };
        let left = &self.oracle.as_ref().expect("an oracle").left;
        let free: Vec<usize> = (0..menu.len())
            .filter(|&i| weightless[i] && !busy.contains(&i) && choice(&menu[i]) != added && !left.contains(&choice(&menu[i])))
            .collect();
        let Some(&out) = free.iter().max_by(|a, b| loss[**a].total_cmp(&loss[**b]).then(a.cmp(b))) else {
            return;
        };
        let before = (self.root.prices.clone(), self.root.eq.clone(), self.root.own.clone(), self.root.other.clone());
        for p in self.root.prices.iter_mut() {
            *p = if role == 0 {
                (0..m).filter(|&i| i != out).flat_map(|i| p[i * n..(i + 1) * n].to_vec()).collect()
            } else {
                (0..m).flat_map(|i| (0..n).filter(|&j| j != out).map(move |j| (i, j))).map(|(i, j)| p[i * n + j]).collect()
            };
        }
        let gone = if role == 0 { self.root.own.remove(out) } else { self.root.other.remove(out) };
        if !self.root.solve() {
            (self.root.prices, self.root.eq, self.root.own, self.root.other) = before;
            return;
        }
        let moved = |c: (usize, usize, usize)| -> (usize, usize, usize) {
            match role {
                0 if c.1 > out => (c.0, c.1 - 1, c.2),
                1 if c.2 > out => (c.0, c.1, c.2 - 1),
                _ => c,
            }
        };
        let children = std::mem::take(&mut self.root.children);
        self.root.children = children.into_iter().map(|(c, kids)| (moved(c), kids)).collect();
        self.root.refused = std::mem::take(&mut self.root.refused).into_iter().map(moved).collect();
        for (cell, kids) in &self.root.children {
            for (_, kid) in kids {
                if let Kid::Node(at) = kid {
                    self.nodes[*at].up = Up::Root(*cell);
                }
            }
        }
        let oracle = self.oracle.as_mut().expect("an oracle");
        oracle.left.insert(choice(&gone));
        oracle.swapped += 1;
    }
}
