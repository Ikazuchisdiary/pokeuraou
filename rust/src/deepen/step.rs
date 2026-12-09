//! One step of the read and the loop that runs them: the root's and the nodes' fills, the
//! pick of the best cells (`best_scored`), their turns, the children's menus and fills,
//! their adoption, and the slices of `run`.

use super::*;

impl Read {
    /// `beliefNode` on `request` with the two lists (side 0's, side 1's): the flat matrices.
    fn node_fill(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        request: Value,
        ours: &[SideAct],
        theirs: &[SideAct],
    ) -> Result<Result<Vec<f64>, String>, Value> {
        let request = fill_request(reg, request, ours, theirs);
        let got = filled(reg, encoder, &request);
        self.absorb(got)
    }

    /// A fill's notes and wait taken in; its matrices, refusal or fault.
    fn absorb(&mut self, filled: Filled) -> Result<Result<Vec<f64>, String>, Value> {
        let Filled { notes, wait_us, served, got } = filled;
        self.leaf_requests += served;
        if got.is_err() {
            return got;
        }
        self.notes.extend(notes);
        self.wait_us += wait_us;
        got
    }

    /// This side's prices of `rows` x `cols` in every completion, in its orientation.
    pub(super) fn root_fill(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        rows: &[SideAct],
        cols: &[SideAct],
    ) -> Result<Vec<Vec<f64>>, Value> {
        if self.root.world_cols.is_some() {
            return self.root_fill_worlds(reg, encoder, rows, cols);
        }
        let side = self.root.side;
        let (ours, theirs) = if side == 0 { (rows, cols) } else { (cols, rows) };
        let mut request = self.base.clone();
        let mut kept: Vec<u64> = Vec::with_capacity(self.root.comps.len());
        for (k, pos) in self.root.comps.iter().enumerate() {
            let id = crate::held::keep_once(pos);
            kept.push(id);
            request[format!("p{k}")] = json!({ "held": id });
        }
        let filled = self.node_fill(reg, encoder, request, ours, theirs);
        crate::held::drop_kept(&kept);
        let flat = match filled? {
            Ok(flat) => flat,
            Err(why) => return Err(json!({ "fault": format!("the root's fill: {why}") })),
        };
        let (a, b) = (ours.len(), theirs.len());
        if flat.len() != a * b * self.root.comps.len() {
            return Err(json!({ "fault": "the root's fill answered another size" }));
        }
        Ok((0..self.root.comps.len())
            .map(|k| {
                let mat = &flat[k * a * b..(k + 1) * a * b];
                if side == 0 {
                    mat.to_vec()
                } else {
                    (0..b).flat_map(|j| (0..a).map(move |i| -mat[i * b + j])).collect()
                }
            })
            .collect())
    }

    /// Phase C-1, a CTS root: each world filled on its own position as an open node (one exact
    /// completion, nothing borrowed from another world: worlds differ in the active Pokemon's
    /// item, ability, moves, nature or SP), on its own menu `world_cols[k]` of the union's
    /// `cols`, and put on the union's columns. A cell off world k's menu holds the reading side's
    /// best price (1 for side 0, 0 for side 1): never played (the LP and M-SM mask it), and a
    /// column no reply would pick wherever it is read unmasked.
    fn root_fill_worlds(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        rows: &[SideAct],
        cols: &[SideAct],
    ) -> Result<Vec<Vec<f64>>, Value> {
        let side = self.root.side;
        let world_cols = self.root.world_cols.clone().expect("a CTS root");
        let world_menus = self.root.world_menus.clone().expect("a CTS root");
        let (m, n) = (rows.len(), cols.len());
        let best = if side == 0 { 1.0 } else { 0.0 };
        // Each world's own list of the other side: its own actions (its move slots), one per
        // union column of its menu.
        let world_theirs: Vec<Vec<SideAct>> = world_cols
            .iter()
            .enumerate()
            .map(|(k, mine)| {
                let mut own: HashMap<usize, SideAct> = HashMap::new();
                for a in &world_menus[k] {
                    if let Some(j) = cols.iter().position(|c| world_key(c) == world_key(a)) {
                        own.entry(j).or_insert_with(|| a.clone());
                    }
                }
                mine.iter().map(|&j| own.get(&j).cloned().unwrap_or_else(|| cols[j].clone())).collect()
            })
            .collect();
        let lists = |k: usize| -> (&[SideAct], &[SideAct]) {
            if side == 0 { (rows, world_theirs[k].as_slice()) } else { (world_theirs[k].as_slice(), rows) }
        };
        // With a world a thread or more, the worlds' reference fills (their cells resolved and
        // their leaves encoded) run on the pool's threads, a world each, each on its position
        // written out; the nodes are then served one world after another, in order, each the
        // request it always was. Fewer worlds: one at a time, each fill's cells on the pool.
        let k_worlds = world_cols.len();
        let mut prefilled: Vec<Option<crate::beliefplan::Prefilled>> = match crate::par::Pool::global()
            .filter(|p| k_worlds >= 2 && k_worlds >= p.threads())
        {
            None => (0..k_worlds).map(|_| None).collect(),
            Some(pool) => {
                let written: Vec<Value> = (0..k_worlds)
                    .map(|k| {
                        let (ours0, theirs1) = lists(k);
                        child_request(&self.child_base, reg, &self.root.comps[k], ours0, theirs1, false)
                    })
                    .collect();
                pool.map_with(k_worlds, || ThreadEncoder::of(reg), |own, k| {
                    crate::beliefplan::reference_fill(reg, own.get(), &written[k])
                })
                .into_iter()
                .map(Some)
                .collect()
            }
        };
        let mut out = Vec::with_capacity(world_cols.len());
        for (k, mine) in world_cols.iter().enumerate() {
            let (ours0, theirs1) = lists(k);
            let pos = self.root.comps[k].clone();
            let request = child_request(&self.child_base, reg, &pos, ours0, theirs1, true);
            let held = crate::held::held_id(&request["position"]);
            let got = self.absorb(filled_with(reg, encoder, &request, prefilled[k].take()));
            if let Some(id) = held {
                crate::held::drop_kept(&[id]);
            }
            let flat = match got? {
                Ok(flat) => flat,
                Err(why) => return Err(json!({ "fault": format!("world {k}'s root fill: {why}") })),
            };
            let (a, b) = (ours0.len(), theirs1.len());
            if flat.len() != a * b {
                return Err(json!({ "fault": format!("world {k}'s root fill answered another size") }));
            }
            let mut p = vec![best; m * n];
            for (c, &j) in mine.iter().enumerate() {
                for i in 0..m {
                    // Side 0's matrix is ours (rows) x theirs; side 1's reads it transposed, negated.
                    p[i * n + j] = if side == 0 { flat[i * b + c] } else { -flat[c * b + i] };
                }
            }
            out.push(p);
        }
        Ok(out)
    }

    /// The depth guard the read opens cells under: `levels`, or under the iterative reading
    /// (IKA-477) the level it has reached so far.
    fn guard(&self) -> usize {
        if self.iterative.is_some() {
            self.iter_levels.min(self.levels)
        } else {
            self.levels
        }
    }

    /// The best unrefined cell with a positive priority and that priority, or None
    /// (`deepen._best`); the cells in `pending` are set aside. `last_blocked` keeps the best
    /// priority the guard held back.
    fn best_scored(&mut self, pending: &Pending) -> Option<(f64, Target)> {
        let guard = self.guard();
        let mut best: Option<(f64, Target)> = None;
        let mut blocked: f64 = 0.0;
        let mut met = 0u64;
        let mut heap = BinaryHeap::new();
        heap.push(Open { bound: f64::INFINITY, order: 0, at: None, inherited: None });
        while let Some(open) = heap.pop() {
            if let Some((score, _)) = best {
                if open.bound <= score {
                    break;
                }
            }
            match open.at {
                None => {
                    let root = &self.root;
                    let (m, n) = (root.m(), root.n());
                    let scores = root.signal();
                    let mut top: Option<(f64, usize)> = None;
                    for (c, s) in scores.iter().enumerate() {
                        let cell = (c / (m * n), (c / n) % m, c % n);
                        if root.children.contains_key(&cell) || root.refused.contains(&cell) || pending.root.contains(&cell) {
                            continue;
                        }
                        if top.is_none_or(|(t, _)| *s > t) {
                            top = Some((*s, c));
                        }
                    }
                    if let Some((s, c)) = top {
                        if s > 0.0 {
                            best = Some((s, Target::Root((c / (m * n), (c / n) % m, c % n))));
                        }
                    }
                    for (cell, kids) in &root.children {
                        let s = scores[cell.0 * m * n + cell.1 * n + cell.2];
                        for (weight, kid) in kids {
                            if let Kid::Node(at) = kid {
                                let passed = s * weight * self.discount.unwrap_or(1.0);
                                if passed > 0.0 {
                                    met += 1;
                                    heap.push(Open { bound: passed, order: met, at: Some(*at), inherited: Some(passed) });
                                }
                            }
                        }
                    }
                }
                Some(at) => {
                    let node = &self.nodes[at];
                    let n = node.n();
                    let signal = node.signal();
                    let live_top = signal
                        .iter()
                        .enumerate()
                        .filter(|(c, _)| !node.refused.contains(&(c / n, c % n)))
                        .map(|(_, s)| *s)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let inherited = open.inherited.unwrap_or(0.0);
                    let scores: Vec<f64> = if live_top > 0.0 {
                        signal.iter().map(|s| inherited * s / live_top).collect()
                    } else {
                        vec![0.0; signal.len()]
                    };
                    let mut top: Option<(f64, usize)> = None;
                    for (c, s) in scores.iter().enumerate() {
                        let cell = (c / n, c % n);
                        if node.children.contains_key(&cell)
                            || node.refused.contains(&cell)
                            || pending.nodes.contains(&(at, cell))
                        {
                            continue;
                        }
                        if top.is_none_or(|(t, _)| *s > t) {
                            top = Some((*s, c));
                        }
                    }
                    if node.level < guard {
                        if let Some((s, c)) = top {
                            if s > 0.0 && best.is_none_or(|(b, _)| s > b) {
                                best = Some((s, Target::Node(at, (c / n, c % n))));
                            }
                        }
                    } else if let Some((s, _)) = top {
                        blocked = blocked.max(s);
                    }
                    for (cell, kids) in &node.children {
                        let s = scores[cell.0 * n + cell.1];
                        for (weight, kid) in kids {
                            if let Kid::Node(child) = kid {
                                let passed = s * weight * self.discount.unwrap_or(1.0);
                                if passed > 0.0 {
                                    met += 1;
                                    heap.push(Open { bound: passed, order: met, at: Some(*child), inherited: Some(passed) });
                                }
                            }
                        }
                    }
                }
            }
        }
        // Counted for a step's first pick only (IKA-467): `guarded` stays a count of steps.
        let first = pending.root.is_empty() && pending.nodes.is_empty();
        if first && blocked > best.map_or(0.0, |(s, _)| s) {
            self.guarded += 1;
        }
        self.last_blocked = blocked;
        best
    }

    /// One step's picked cells refined (IKA-467): their turns, the children's menus in one
    /// request, the children's fills and LPs (on the cell threads where there are several and
    /// a pool), adopted in the order picked until the counted `cells` are spent, and the tree
    /// solved again once.
    pub(super) fn step(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        targets: Vec<Target>,
        cells: Option<u64>,
    ) -> Result<(), Value> {
        let clock = Instant::now();
        let mut preps: Vec<Prep> = targets.into_iter().map(|t| self.prepare(reg, encoder, t)).collect();
        // The root's cells once a step: the step solves the root once (`Cost.root`).
        self.root_sum += (self.root.comps.len() * self.root.m() * self.root.n()) as u64;
        let mut clock = self.phase(1, clock);
        // The children's menus by the Q: every live branch of every picked cell, in order. H5:
        // with the cache, each position the read has no menus for yet, once.
        let positions: Vec<Position> = preps
            .iter()
            .filter_map(|p| p.branches.as_ref())
            .flat_map(|(branches, _)| branches.iter().filter(|b| !b.1.ended).map(|b| b.1.clone()))
            .collect();
        // H5: each position written out once (`ChildKey`), its text the cache's key and its JSON
        // what a cell thread reads its copy from; both shared by count from here on.
        let keys: Option<Vec<ChildKey>> = self.child_cache.as_ref().map(|_| positions.iter().map(ChildKey::of).collect());
        let mut menus = match &keys {
            None => self.rank(reg, encoder, &positions)?,
            Some(keys) => {
                let mut first: HashSet<&str> = HashSet::new();
                let mut wanted: Vec<Position> = Vec::new();
                let mut wanted_keys: Vec<Arc<str>> = Vec::new();
                let cache = self.child_cache.as_ref().expect("a cache with keys");
                for (pos, key) in positions.iter().zip(keys) {
                    if !cache.menus.contains_key(&*key.text) && first.insert(&key.text) {
                        wanted.push(pos.clone());
                        wanted_keys.push(Arc::clone(&key.text));
                    }
                }
                let ranked = self.rank(reg, encoder, &wanted)?;
                let cache = self.child_cache.as_mut().expect("a cache with keys");
                for (key, menus) in wanted_keys.into_iter().zip(ranked) {
                    cache.menus.insert(key, menus);
                }
                keys.iter().map(|key| cache.menus[&*key.text].clone()).collect::<Vec<_>>()
            }
        }
        .into_iter();
        drop(positions);
        let mut keys = keys.map(Vec::into_iter);
        let mut menus_of: Vec<Vec<[Vec<SideAct>; 2]>> = Vec::with_capacity(preps.len());
        let mut keys_of: Vec<Vec<ChildKey>> = Vec::with_capacity(preps.len());
        for prep in preps.iter_mut() {
            let live = prep.branches.as_ref().map_or(0, |(b, _)| b.iter().filter(|x| !x.1.ended).count());
            let mine: Vec<[Vec<SideAct>; 2]> = (0..live).map(|_| menus.next().expect("a menu per live branch")).collect();
            if mine.iter().any(|[a, b]| a.is_empty() || b.is_empty()) {
                prep.branches = None;
            }
            menus_of.push(mine);
            if let Some(keys) = keys.as_mut() {
                keys_of.push((0..live).map(|_| keys.next().expect("a key per live branch")).collect());
            }
        }
        clock = self.phase(2, clock);
        // The children's fills (H2, batched): every live branch's child of every picked cell at
        // once, their stages together (`fill_children`), each stage one request to the server.
        // A child after the budget, or after a refused sibling, is filled and not adopted.
        // H5: with the cache, a position the read has adopted is not filled again, and two
        // children of the step at one position are filled once.
        let mut children: Vec<(usize, &Position, &[SideAct], &[SideAct])> = Vec::new();
        let mut child_keys: Vec<ChildKey> = Vec::new();
        for (p, prep) in preps.iter().enumerate() {
            let Some((branches, _)) = &prep.branches else { continue };
            let mut mine = menus_of[p].iter();
            for (b, (_, pos)) in branches.iter().filter(|b| !b.1.ended).enumerate() {
                let [rows, cols] = mine.next().expect("a menu per live branch");
                children.push((p, pos, rows, cols));
                if let Some(keys) = keys_of.get(p) {
                    child_keys.push(keys[b].clone());
                }
            }
        }
        drop(keys_of);
        let mut each: Vec<Vec<Ready>> = (0..preps.len()).map(|_| Vec::new()).collect();
        match self.child_cache.as_ref() {
            None => {
                let done = self.fill_children(reg, encoder, &children, None);
                for ((p, ..), made) in children.iter().zip(done) {
                    each[*p].push(Ready { key: None, made: Some(made) });
                }
            }
            Some(cache) => {
                let mut first: HashMap<&str, usize> = HashMap::new();
                let mut todo: Vec<(usize, &Position, &[SideAct], &[SideAct])> = Vec::new();
                let mut written: Vec<Arc<Value>> = Vec::new();
                for (child, key) in children.iter().zip(&child_keys) {
                    if !cache.fills.contains_key(&*key.text) && !first.contains_key(&*key.text) {
                        first.insert(&key.text, todo.len());
                        todo.push(*child);
                        written.push(Arc::clone(&key.json));
                    }
                }
                let done = self.fill_children(reg, encoder, &todo, Some(&written));
                for ((p, ..), key) in children.iter().zip(&child_keys) {
                    let made = first.get(&*key.text).map(|&k| done[k].clone());
                    each[*p].push(Ready { key: Some(Arc::clone(&key.text)), made });
                }
            }
        }
        drop(children);
        let ready: Vec<std::vec::IntoIter<Ready>> = each.into_iter().map(Vec::into_iter).collect();
        let mut refined: Vec<Target> = Vec::with_capacity(preps.len());
        let mut cache = self.child_cache.take();
        let adopted = self.adopt_all(preps, menus_of, ready, cells, cache.as_mut(), &mut refined);
        self.child_cache = cache;
        adopted?;
        clock = self.phase(3, clock);
        self.propagate(&refined);
        self.phase(4, clock);
        Ok(())
    }

    /// The step's picked cells adopted in the order picked (`step`'s second half), each with its
    /// children's fills (`ready`, read through `cache` where the read keeps one), until the
    /// counted `cells` are spent; the cells that took a deeper value pushed on `refined`.
    fn adopt_all(
        &mut self,
        preps: Vec<Prep>,
        menus_of: Vec<Vec<[Vec<SideAct>; 2]>>,
        mut ready: Vec<std::vec::IntoIter<Ready>>,
        cells: Option<u64>,
        mut cache: Option<&mut ChildCache>,
        refined: &mut Vec<Target>,
    ) -> Result<(), Value> {
        for (k, ((prep, menus), ready)) in preps.into_iter().zip(menus_of).zip(ready.iter_mut()).enumerate() {
            // On a budget of counted cells a step stops where a step of one cell would: the
            // cells after the budget is spent are left as they were, not counted, and their
            // fills (made at once on the cell threads) go unused.
            if k > 0 && cells.is_some_and(|c| self.spent >= c) {
                self.cut += 1;
                break;
            }
            if let Some(fault) = prep.fault {
                return Err(fault);
            }
            let target = prep.target;
            self.spent += 1 + prep.replace_cells;
            self.live_branches += prep.live;
            self.owed_branches += prep.owed;
            self.replaced_count += prep.replaced;
            self.resumed_count += prep.resumed;
            self.refines += 1;
            self.level_sum += prep.level as u64;
            self.notes.extend(prep.notes);
            let took = match prep.branches {
                None => false,
                Some((branches, total)) => {
                    let mut fill = |_: &Position, _: &[SideAct], _: &[SideAct]| -> ChildFill {
                        let Ready { key, made } = ready.next().expect("a fill per live branch");
                        match (key, cache.as_deref_mut()) {
                            (Some(key), Some(cache)) => cache.adopt(key, made),
                            _ => made.expect("a fill made for a child without the cache"),
                        }
                    };
                    self.adopt(target, prep.level, branches, total, menus, &mut fill)?
                }
            };
            if took {
                self.expanded += 1;
                refined.push(target);
            } else {
                self.refused_count += 1;
                match target {
                    Target::Root(cell) => {
                        self.root.refused.insert(cell);
                    }
                    Target::Node(at, cell) => {
                        self.nodes[at].refused.insert(cell);
                    }
                }
            }
        }
        Ok(())
    }

    /// The Q's menus of `positions` (`menus_of`, one pass), in order; none asked for none.
    fn rank(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        positions: &[Position],
    ) -> Result<Vec<[Vec<SideAct>; 2]>, Value> {
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        let server = crate::served::Server::from_json(&self.q_server).map_err(|e| json!({ "fault": e }))?;
        let got = crate::qmenus::menus_of(
            reg, encoder, positions, self.menu_width(), &server, self.rules, self.properties, EPS, Q_CHUNK,
        )?;
        self.wait_us += got.stats.wait_ns as f64 / 1e3;
        self.q_requests += got.stats.requests;
        self.child_passes += 1;
        self.child_ranked += positions.len() as u64;
        Ok(got.menus)
    }

    /// The children's fills (H2, batched): each child (its prep, position and two menus) a
    /// `ChildRun`; stage by stage, every child's rectangles resolved and encoded (on the cell
    /// threads where there are several children and a pool, each thread with its own encoder and
    /// its own copy of the position), all of them scored in one request to the leaf's server
    /// from this thread, and each child's matrices folded and handed back to its machine. A
    /// child's answer is the one its rectangles asked one request at a time give: the server
    /// scores a row by the row alone (the stand-in leaf; a GPU's sums may move in their last bit
    /// with the batch). A failed request is a fault of every child that asked in it.
    fn fill_children(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        children: &[(usize, &Position, &[SideAct], &[SideAct])],
        written: Option<&[Arc<Value>]>,
    ) -> Vec<ChildFill> {
        let mut runs: Vec<ChildRun> =
            children.iter().map(|(_, _, r, c)| ChildRun::new([r.len(), c.len()], self.child_oracle)).collect();
        let ranked: Vec<[&[SideAct]; 2]> = children.iter().map(|(_, _, r, c)| [*r, *c]).collect();
        let pool = crate::par::Pool::global().filter(|_| children.len() > 1);
        // The cell threads' copies of the positions: the cache's JSON where the read keeps one
        // (`written`, aligned with `children`), else each written out here.
        let written: Vec<Arc<Value>> = match (pool, written) {
            (None, _) => Vec::new(),
            (Some(_), Some(written)) => written.to_vec(),
            (Some(_), None) => children.iter().map(|c| Arc::new(c.1.to_json())).collect(),
        };
        if pool.is_some() {
            self.parallel_fills += children.len() as u64;
        }
        let (budget, encoding) = (self.child_budget, self.child_rules);
        let server = crate::served::Server::from_json(&self.child_base["server"]);
        let widths = &encoder.widths;
        loop {
            let active: Vec<usize> = (0..runs.len()).filter(|&k| !runs[k].asks.is_empty()).collect();
            if active.is_empty() {
                break;
            }
            let prepped: Vec<Vec<RectPrep>> = match pool {
                Some(pool) => {
                    let (runs, ranked, written, active) = (&runs, &ranked, &written, &active);
                    pool.map_with(
                        active.len(),
                        || ThreadEncoder::of(reg),
                        |own, a| {
                            let k = active[a];
                            let pos = Position::from_json(&written[k]);
                            runs[k].asks.iter().map(|rect| rect_leaves(reg, own.get(), &pos, ranked[k], rect, budget, encoding)).collect()
                        },
                    )
                }
                None => active
                    .iter()
                    .map(|&k| {
                        runs[k].asks.iter().map(|rect| rect_leaves(reg, encoder, children[k].1, ranked[k], rect, budget, encoding)).collect()
                    })
                    .collect(),
            };
            // Every rectangle a machine will read (each child's up to its first refusal), one
            // request.
            let places = stage_places(&prepped, |leaves| leaves.rows(widths));
            let mut blocks: Vec<&crate::encode::Encoded> = Vec::new();
            let mut rows: Vec<usize> = Vec::new();
            for (preps, mine) in prepped.iter().zip(&places) {
                for (prep, &(_, n)) in preps.iter().zip(mine) {
                    let Ok(Ok(leaves)) = prep else { unreachable!("a place is a filled rectangle's") };
                    blocks.push(&leaves.encoded);
                    rows.push(n);
                }
            }
            let values: Result<Vec<f64>, Value> = match (&server, blocks.is_empty()) {
                (_, true) => Ok(Vec::new()),
                (Err(e), false) => Err(json!({ "fault": e })),
                (Ok(server), false) => {
                    let mut stats = crate::served::Stats::default();
                    let got = crate::served::begin(server, widths, &blocks, &rows, &mut stats)
                        .and_then(|batch| crate::served::finish(server, batch, &mut stats))
                        .map_err(crate::beliefnode::server_failed);
                    self.wait_us += stats.wait_ns as f64 / 1e3;
                    self.leaf_requests += stats.requests;
                    got
                }
            };
            drop(blocks);
            // The folded cells of each child's served rectangles (`foldedCells`).
            for ((&k, preps), mine) in active.iter().zip(&prepped).zip(&places) {
                let folded: usize = preps.iter().take(mine.len()).filter_map(|p| p.as_ref().ok()?.as_ref().ok()).map(|l| l.folds.len()).sum();
                runs[k].folded += folded as u64;
            }
            let answers = stage_answers(prepped, places, &values, |leaves, values| match leaves.matrix(values) {
                Ok(matrix) => Ok(Ok((matrix, leaves.notes))),
                Err(e) => Err(json!({ "fault": e })),
            });
            for (&k, answers) in active.iter().zip(answers) {
                runs[k].take(answers);
            }
        }
        runs.into_iter().zip(&ranked).map(|(run, r)| run.into_fill(*r)).collect()
    }

    /// Adds the time since `since` to phase `k`; now.
    fn phase(&mut self, k: usize, since: Instant) -> Instant {
        let now = Instant::now();
        self.phase_us[k] += (now - since).as_secs_f64() * 1e6;
        now
    }

    /// A picked cell's children made of its fills (`deepen._expand`'s second half): Ok(true)
    /// when it took a deeper value. `fill` answers each live branch's fill, in order.
    fn adopt(
        &mut self,
        target: Target,
        level: usize,
        branches: Vec<(f64, Position)>,
        total: f64,
        menus: Vec<[Vec<SideAct>; 2]>,
        fill: &mut dyn FnMut(&Position, &[SideAct], &[SideAct]) -> ChildFill,
    ) -> Result<bool, Value> {
        let mut made: Vec<(f64, Result<Child, f64>)> = Vec::with_capacity(branches.len());
        let mut menus = menus.into_iter();
        for (probability, child_pos) in branches {
            let weight = probability / total;
            if child_pos.ended {
                let Some(value) = crate::objective::decided(&child_pos) else {
                    return Err(json!({ "fault": "a finished branch has no result" }));
                };
                made.push((weight, Err(value)));
                continue;
            }
            let [rows, cols] = menus.next().expect("a menu per live branch");
            let ChildFill { filled, eq, menus: grown, cells, requests, folded, oracle } = fill(&child_pos, &rows, &cols);
            let payoff = match self.absorb(filled)? {
                Ok(flat) => flat,
                Err(why) => {
                    self.notes.insert(why);
                    return Ok(false);
                }
            };
            // H2: the child's menus as its oracle left them, and the cells it evaluated (each
            // once), not the final matrix's: the probes are paid for too.
            let [rows, cols] = grown.unwrap_or([rows, cols]);
            // One fill a child, however many rectangles its oracle asked: `fills` is what a
            // `deepen.Cost` prices at `fill` (one crossing and one call into the leaf, about
            // 5 ms), and since a step sends every child's rectangles of a stage in one request
            // (`fill_children`) a rectangle is not a crossing. The probes' cells are charged in
            // `spent` (at `Cost.cell`), the rectangles counted in `childOracle.rects`, the
            // crossings in `leafRequests`. A cache's copy (no rectangle) is no fill. Without
            // the oracle a child is one rectangle, so this is the count before H2, to the bit.
            self.fills += requests.min(1);
            self.spent += cells;
            self.folded_cells += folded;
            self.child_oracle_count.add(&oracle);
            let Some(eq) = eq else {
                return Ok(false);
            };
            made.push((
                weight,
                Ok(Child {
                    pos: child_pos,
                    rows,
                    cols,
                    payoff,
                    eq,
                    level: level + 1,
                    up: match target {
                        Target::Root(cell) => Up::Root(cell),
                        Target::Node(at, cell) => Up::Node(at, cell),
                    },
                    children: BTreeMap::new(),
                    refused: BTreeSet::new(),
                }),
            ));
        }
        let mut kept: Branches = Vec::with_capacity(made.len());
        for (weight, got) in made {
            match got {
                Err(value) => kept.push((weight, Kid::Done(value))),
                Ok(child) => {
                    self.nodes.push(child);
                    kept.push((weight, Kid::Node(self.nodes.len() - 1)));
                }
            }
        }
        match target {
            Target::Root(cell) => {
                self.root.children.insert(cell, kept);
            }
            Target::Node(at, cell) => {
                self.nodes[at].children.insert(cell, kept);
            }
        }
        self.deepest = self.deepest.max(level + 1);
        Ok(true)
    }

    /// Steps until the budget, the slice or the tree runs out, or the root is decided: why it
    /// stopped.
    pub(super) fn run(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        cells: Option<u64>,
        ms: Option<f64>,
        steps: Option<u64>,
        cap: Option<usize>,
    ) -> Result<&'static str, Value> {
        let started = Instant::now();
        let mut taken = 0u64;
        let why = loop {
            if self.exhausted {
                break "exhausted";
            }
            if cells.is_some_and(|c| self.spent >= c) {
                break "budget";
            }
            if ms.is_some_and(|t| started.elapsed().as_secs_f64() * 1e3 >= t) {
                break "slice";
            }
            if steps.is_some_and(|s| taken >= s) {
                break "steps";
            }
            taken += 1;
            self.steps += 1;
            STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.oracle.is_some() {
                let clock = Instant::now();
                self.probe(reg, encoder)?;
                let widened = self.widen(reg, encoder)?;
                self.phase(5, clock);
                if widened {
                    continue;
                }
            }
            // A decided root (after the oracle has had its say): no cell the equilibrium plays
            // can move, so the read ends here, as an exhausted one does. Not a step.
            if self.root_decided() {
                self.steps -= 1;
                STEPS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                self.decided = true;
                self.exhausted = true;
                break "decided";
            }
            let clock = Instant::now();
            let picked = self.best_scored(&Pending::default());
            // IKA-477's iterative reading: the guard starts at the root's cells alone and goes
            // one level deeper once this level has no cell left whose priority is at least
            // `iterative` times the first one it opened with (or none at all under the guard
            // while deeper ones wait), so wherever the read stops its tree is even to a depth.
            if let Some(frac) = self.iterative {
                let spent_level = match picked {
                    None => self.last_blocked > 0.0,
                    Some((s, _)) => self.iter_ref.is_some_and(|r| s < frac * r),
                };
                if spent_level && self.iter_levels < self.levels {
                    // Raising the guard refines nothing: it is not a step of the read.
                    self.iter_levels += 1;
                    self.iter_ref = None;
                    taken -= 1;
                    self.steps -= 1;
                    STEPS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    self.phase(0, clock);
                    continue;
                }
                if self.iter_ref.is_none() {
                    self.iter_ref = picked.map(|(s, _)| s);
                }
            }
            let Some((_, first)) = picked else {
                self.phase(0, clock);
                self.exhausted = true;
                break "exhausted";
            };
            let want = self.step_size(cap);
            let floor = match (self.iterative, self.iter_ref) {
                (Some(frac), Some(r)) if self.iter_levels < self.levels => frac * r,
                _ => 0.0,
            };
            let mut pending = Pending::default();
            pending.add(first);
            let mut targets = vec![first];
            while targets.len() < want {
                let Some((s, next)) = self.best_scored(&pending) else { break };
                if s < floor {
                    break;
                }
                pending.add(next);
                targets.push(next);
            }
            self.phase(0, clock);
            self.step(reg, encoder, targets, cells)?;
        };
        self.elapsed += started.elapsed();
        Ok(why)
    }

    /// Whether the root is decided: every cell its equilibrium plays (a row and, in a
    /// completion of positive weight, a column above `SUPPORT`) has d(1 - d) below
    /// `decided_below`, d being side 0's value of the cell.
    pub(super) fn root_decided(&self) -> bool {
        let root = &self.root;
        let n = root.n();
        if self.decided_below <= 0.0 || root.eq.x.len() != root.m() || root.eq.ys.len() != root.prices.len() {
            return false;
        }
        let rows: Vec<usize> = (0..root.m()).filter(|&i| root.eq.x[i] > SUPPORT).collect();
        if rows.is_empty() {
            return false;
        }
        for (k, p) in root.prices.iter().enumerate() {
            if root.w[k] <= 0.0 {
                continue;
            }
            for j in (0..n).filter(|&j| root.eq.ys[k][j] > SUPPORT) {
                for &i in &rows {
                    let won = if root.side == 0 { p[i * n + j] } else { -p[i * n + j] };
                    if won * (1.0 - won) >= self.decided_below {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The width of each side's menu the children are ranked to: `childWidth`, or under the
    /// child oracle its `pool` (its children start from the first `base`).
    fn menu_width(&self) -> usize {
        self.child_oracle.map_or(self.child_width, |o| o.pool)
    }

    /// The cells this step picks: `batch`, at most the slice's `cap` (the caller's reading of
    /// a priced budget, which the port does not know). A budget of counted cells is read
    /// between the picked cells as they are adopted (`step`).
    fn step_size(&self, cap: Option<usize>) -> usize {
        self.batch.min(cap.unwrap_or(usize::MAX)).max(1)
    }
}
