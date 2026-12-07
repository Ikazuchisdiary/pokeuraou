//! The children's fills: a child's menus filled on the leaf's server and solved (`ChildRun`'s
//! stages, H2's child oracle), the rectangles resolved and encoded on the cell threads, and
//! the child cache (H5). Nothing here reads a `Read`.

use super::*;

/// A `beliefNode` answer as the tree reads it: its notes, its wait on the server, the requests it
/// made of the server, and the matrices, a refusal (`Ok(Err)`) or a fault (`Err`).
#[derive(Clone)]
pub(super) struct Filled {
    pub(super) notes: Vec<String>,
    pub(super) wait_us: f64,
    pub(super) served: u64,
    pub(super) got: Result<Result<Vec<f64>, String>, Value>,
}

/// A child's fill and its LP: what a cell thread hands back (IKA-467).
#[derive(Clone)]
pub(super) struct ChildFill {
    pub(super) filled: Filled,
    pub(super) eq: Option<Eq>,
    /// H2: the child's menus as the child oracle left them (side 0's, side 1's), or None: the
    /// menus the fill was asked for.
    pub(super) menus: Option<[Vec<SideAct>; 2]>,
    /// The cells evaluated, each (row, column) once: the matrix's own without the oracle.
    pub(super) cells: u64,
    /// The rectangles filled (one without the oracle; the base, the probes and the grown
    /// menus' under it; none for a cache's copy). The read counts one fill a child that has any.
    pub(super) requests: u64,
    /// Of the cells, those whose turn paused mid-turn and were folded from a tree
    /// (`RectLeaves::matrix`'s `folds`; `foldedCells` in the snapshot, a test's positive control).
    pub(super) folded: u64,
    /// H2: what the child oracle did (zero without it).
    pub(super) oracle: ChildOracleCount,
}

/// H2's eager child oracle (`deepenStart`'s `childOracle`): a child's menus start from each
/// side's `base` best by the Q, and up to `rounds` times the actions ranked `base` to `pool`
/// are asked against the other side's support (`probe`); the row and the column that gain
/// most, by more than `tol`, join the child, filled against the rest of its menus, and the
/// child is solved again. The Q's ranking is the menus' own (`qmenus::menus_of` at `pool`):
/// no Q request more. A read counts the cells it evaluated, each once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ChildOracle {
    pub(super) base: usize,
    pub(super) pool: usize,
    pub(super) rounds: usize,
    pub(super) tol: f64,
}

/// `childOracle`'s `tol` left out.
pub(super) const CHILD_ORACLE_TOL: f64 = 1e-3;

impl ChildOracle {
    /// `childOracle` as `deepenStart` reads it: null or absent is off.
    pub(super) fn from_json(value: Option<&Value>) -> Result<Option<ChildOracle>, String> {
        let Some(value) = value.filter(|v| !v.is_null()) else { return Ok(None) };
        let count = |key: &str| -> Result<usize, String> {
            value[key].as_u64().map(|n| n as usize).ok_or_else(|| format!("childOracle's {key} is not a count"))
        };
        let (base, pool, rounds) = (count("base")?, count("pool")?, count("rounds")?);
        let tol = match value.get("tol").filter(|t| !t.is_null()) {
            None => CHILD_ORACLE_TOL,
            Some(t) => t.as_f64().ok_or("childOracle's tol is not a number")?,
        };
        if base < 1 || pool < base || rounds < 1 || !tol.is_finite() || tol < 0.0 {
            return Err(format!(
                "childOracle wants base >= 1, pool >= base, rounds >= 1 and tol >= 0, not {base}, {pool}, {rounds}, {tol}"
            ));
        }
        Ok(Some(ChildOracle { base, pool, rounds, tol }))
    }
}

/// What the child oracle did in one child, or summed over a read (`childOracle` in the snapshot).
#[derive(Clone, Copy, Default)]
pub(super) struct ChildOracleCount {
    /// Children the oracle read (a child with a pool no wider than its base on both sides is
    /// not read; a side of `base` actions or fewer is not probed, the other side is).
    pub(super) nodes: u64,
    /// Of the cells, the probes' (candidates against the other side's support).
    pub(super) probe_cells: u64,
    /// Rows and columns added.
    pub(super) added: u64,
    /// Children whose oracle stopped on a refused fill (the child kept its menus before it).
    pub(super) refused: u64,
    /// Rounds that added nothing (the oracle stopped there) or whose game was not solved.
    pub(super) still: u64,
    /// The rectangles the children asked for (the base, the probes, the grown menus' missing
    /// cells). A diagnostic only: a step sends every child's rectangles of a stage in one
    /// request (`leafRequests` counts those), and the read's `fills` counts one a child.
    pub(super) rects: u64,
}

impl ChildOracleCount {
    pub(super) fn add(&mut self, other: &ChildOracleCount) {
        self.nodes += other.nodes;
        self.probe_cells += other.probe_cells;
        self.added += other.added;
        self.refused += other.refused;
        self.still += other.still;
        self.rects += other.rects;
    }
}

/// H5: a child's key in the cache, the position written out (`text`), and the same JSON for a
/// cell thread to read its own copy from (`json`): written once a position, shared by count.
#[derive(Clone)]
pub(super) struct ChildKey {
    pub(super) text: Arc<str>,
    pub(super) json: Arc<Value>,
}

impl ChildKey {
    pub(super) fn of(pos: &Position) -> ChildKey {
        let json = pos.to_json();
        ChildKey { text: Arc::from(json.to_string()), json: Arc::new(json) }
    }
}

/// H5's child cache (`childCache`): each position's menus by the Q and its fill, by the
/// position written out, and what it saved.
#[derive(Default)]
pub(super) struct ChildCache {
    pub(super) menus: HashMap<Arc<str>, [Vec<SideAct>; 2]>,
    pub(super) fills: HashMap<Arc<str>, ChildFill>,
    pub(super) hits: u64,
    pub(super) misses: u64,
    /// The cells the copies did not pay: a copy of a refused fill saves none (the read never
    /// charges a refused child's cells).
    pub(super) saved_cells: u64,
}

impl ChildCache {
    /// The fill of the child keyed `key` as the read adopts it: a copy of the one the read
    /// adopted first, at no cost (no cell, no request, nothing the oracle did); or `made`, kept
    /// (a fault is not kept: the read stops on it).
    pub(super) fn adopt(&mut self, key: Arc<str>, made: Option<ChildFill>) -> ChildFill {
        if let Some(kept) = self.fills.get(&key) {
            self.hits += 1;
            if matches!(kept.filled.got, Ok(Ok(_))) {
                self.saved_cells += kept.cells;
            }
            return ChildFill { cells: 0, requests: 0, folded: 0, oracle: ChildOracleCount::default(), ..kept.clone() };
        }
        let made = made.expect("a fill made for a child the cache has not met");
        self.misses += 1;
        if made.filled.got.is_ok() {
            self.fills.insert(key, made.clone());
        }
        made
    }
}

/// A child's fill as a step hands it to adoption: made in this step, and (H5) the child's key,
/// read from the cache when the read adopted the position before.
pub(super) struct Ready {
    pub(super) key: Option<Arc<str>>,
    pub(super) made: Option<ChildFill>,
}

/// A rectangle of a child's ranked lists to fill: rows x columns, as indices of the lists.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Rect {
    pub(super) rows: Vec<usize>,
    pub(super) cols: Vec<usize>,
}

/// A rectangle's fill as a child reads it: its matrix (row-major) and notes, a refusal
/// (`Ok(Err)`) or a fault (`Err`).
pub(super) type RectGot = Result<Result<(Vec<f64>, Vec<String>), String>, Value>;

/// Where a child's fills stand (`ChildRun`): its first matrix, a round's probes, a round's
/// grown menus, or done.
enum Stage {
    Base,
    Probe { sx: Vec<(usize, f64)>, sy: Vec<(usize, f64)>, cand_rows: Vec<usize>, cand_cols: Vec<usize>, before: u64 },
    Grow { rows: Vec<usize>, cols: Vec<usize> },
    Done,
}

/// One child's fills as a machine of stages (H2, batched): each stage names the rectangles of
/// the ranked lists it wants (`asks`), and `take` reads their fills in that order, as one
/// request after another would have been answered, up to the first refusal or fault. A step
/// runs every child's stage at once, so the children's rectangles of a stage go to the server
/// in one request (`Read::fill_children`). Without the oracle a child is its menus filled in
/// one rectangle (the `Base` stage alone). With it (`oracle_core` before): the first `base` of
/// each side filled and solved; then up to `rounds` times the candidates (ranked `base` to
/// `pool`) probed against the other side's support, the row and the column that gain most, by
/// more than `tol`, added and the grown menus' missing cells filled. A refused probe or fill
/// ends the oracle with the child as it was before that round (a note says so); a round whose
/// game the LP cannot solve is put back the same way. A refusal or a fault of the base is the
/// child's. The cells known so far are kept by (row, column) of the ranked lists, so no cell
/// is asked twice.
pub(super) struct ChildRun {
    oracle: Option<ChildOracle>,
    lens: [usize; 2],
    pub(super) rows: Vec<usize>,
    pub(super) cols: Vec<usize>,
    pub(super) payoff: Vec<f64>,
    pub(super) eq: Option<Eq>,
    known: HashMap<(usize, usize), f64>,
    pub(super) notes: Vec<String>,
    /// The cells evaluated, each (row, column) once, and the rectangles asked.
    pub(super) cells: u64,
    pub(super) requests: u64,
    /// Of the cells, those folded from a paused turn's tree (`fill_children` adds them).
    pub(super) folded: u64,
    pub(super) count: ChildOracleCount,
    round: usize,
    stage: Stage,
    /// The rectangles this stage wants filled, in order (none once done).
    pub(super) asks: Vec<Rect>,
    /// Once done: matrices (`Ok(Ok)`), a refusal of the base, or a fault.
    pub(super) got: Option<Result<Result<(), String>, Value>>,
}

impl ChildRun {
    /// A child of ranked lists `lens` long: under `oracle` from the first `base` of each side
    /// (the lists are cut at its `pool`), else the whole lists.
    pub(super) fn new(lens: [usize; 2], oracle: Option<ChildOracle>) -> ChildRun {
        let lens = match &oracle {
            Some(o) => [lens[0].min(o.pool), lens[1].min(o.pool)],
            None => lens,
        };
        let start = |len: usize| -> Vec<usize> { (0..oracle.map_or(len, |o| o.base.min(len))).collect() };
        let (rows, cols) = (start(lens[0]), start(lens[1]));
        ChildRun {
            oracle,
            lens,
            asks: vec![Rect { rows: rows.clone(), cols: cols.clone() }],
            rows,
            cols,
            payoff: Vec::new(),
            eq: None,
            known: HashMap::new(),
            notes: Vec::new(),
            cells: 0,
            requests: 0,
            folded: 0,
            count: ChildOracleCount::default(),
            round: 0,
            stage: Stage::Base,
            got: None,
        }
    }

    /// The matrix of `rs` x `cs`, row-major, every cell known.
    fn matrix(&self, rs: &[usize], cs: &[usize]) -> Vec<f64> {
        rs.iter().flat_map(|&i| cs.iter().map(move |&j| self.known[&(i, j)])).collect()
    }

    /// The cells of `rs` x `cs` not known yet, as few rectangles as rows share the columns
    /// they miss (in the rows' order): no cell is evaluated twice.
    fn missing(&self, rs: &[usize], cs: &[usize]) -> Vec<Rect> {
        let mut groups: Vec<Rect> = Vec::new();
        for &i in rs {
            let missing: Vec<usize> = cs.iter().copied().filter(|&j| !self.known.contains_key(&(i, j))).collect();
            if missing.is_empty() {
                continue;
            }
            match groups.iter_mut().find(|g| g.cols == missing) {
                Some(g) => g.rows.push(i),
                None => groups.push(Rect { rows: vec![i], cols: missing }),
            }
        }
        groups
    }

    fn finish(&mut self, got: Result<Result<(), String>, Value>) {
        if got.is_err() {
            self.eq = None;
        }
        self.got = Some(got);
        self.stage = Stage::Done;
        self.asks.clear();
    }

    /// A round's probes: the candidates against the other side's support. The row probes
    /// (candidate rows x the columns' support) and the column probes (the rows' support x
    /// candidate columns) share no cell, so both are asked in the one stage.
    fn probe(&mut self) {
        let eq = self.eq.as_ref().expect("a solved child before its probes");
        let sx: Vec<(usize, f64)> =
            (0..self.rows.len()).filter(|&k| eq.x[k] > SUPPORT).map(|k| (self.rows[k], eq.x[k])).collect();
        let sy: Vec<(usize, f64)> =
            (0..self.cols.len()).filter(|&k| eq.ys[0][k] > SUPPORT).map(|k| (self.cols[k], eq.ys[0][k])).collect();
        let cand_rows: Vec<usize> = (0..self.lens[0]).filter(|i| !self.rows.contains(i)).collect();
        let cand_cols: Vec<usize> = (0..self.lens[1]).filter(|j| !self.cols.contains(j)).collect();
        let sx_rows: Vec<usize> = sx.iter().map(|(i, _)| *i).collect();
        let sy_cols: Vec<usize> = sy.iter().map(|(j, _)| *j).collect();
        let mut asks = self.missing(&cand_rows, &sy_cols);
        asks.extend(self.missing(&sx_rows, &cand_cols));
        self.asks = asks;
        self.stage = Stage::Probe { sx, sy, cand_rows, cand_cols, before: self.cells };
    }

    /// The fills of this stage's rectangles, in order, up to the first refusal or fault (or
    /// every one): the next stage set up. A stage that asks nothing is taken at once.
    pub(super) fn take(&mut self, answers: Vec<RectGot>) {
        let asks = std::mem::take(&mut self.asks);
        let mut outcome: Result<Result<(), String>, Value> = Ok(Ok(()));
        for (rect, got) in asks.iter().zip(answers) {
            self.requests += 1;
            match got {
                Err(fault) => {
                    outcome = Err(fault);
                    break;
                }
                Ok(Err(why)) => {
                    outcome = Ok(Err(why));
                    break;
                }
                Ok(Ok((flat, notes))) => {
                    if flat.len() != rect.rows.len() * rect.cols.len() {
                        outcome = Err(json!({ "fault": "a child's fill answered another size" }));
                        break;
                    }
                    self.notes.extend(notes);
                    for (a, &i) in rect.rows.iter().enumerate() {
                        for (b, &j) in rect.cols.iter().enumerate() {
                            self.known.insert((i, j), flat[a * rect.cols.len() + b]);
                        }
                    }
                    self.cells += flat.len() as u64;
                }
            }
        }
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Done => {}
            Stage::Base => {
                if let Err(fault) = outcome {
                    return self.finish(Err(fault));
                }
                if let Ok(Err(why)) = outcome {
                    return self.finish(Ok(Err(why)));
                }
                self.payoff = self.matrix(&self.rows, &self.cols);
                self.eq = solve_zero(&self.payoff, self.rows.len(), self.cols.len());
                // A side with candidates past its base is probed even when the other side has
                // none (a child of one row and twelve columns probes the six columns ranked past
                // the base against its row); a side without any asks no probe (`probe`).
                let wider = self.lens[0] > self.rows.len() || self.lens[1] > self.cols.len();
                if self.oracle.is_some() && self.eq.is_some() && wider {
                    self.count.nodes = 1;
                    self.probe();
                } else {
                    self.finish(Ok(Ok(())));
                }
            }
            Stage::Probe { sx, sy, cand_rows, cand_cols, before } => {
                self.count.probe_cells += self.cells - before;
                match outcome {
                    Err(fault) => return self.finish(Err(fault)),
                    Ok(Err(why)) => {
                        self.notes.push(format!("a child oracle kept the child's menus: a probe was refused ({why})"));
                        self.count.refused += 1;
                        return self.finish(Ok(Ok(())));
                    }
                    Ok(Ok(())) => {}
                }
                let (eq, tol) = (self.eq.as_ref().expect("a solved child"), self.oracle.expect("an oracle").tol);
                // The best row and column, by more than `tol`; the first in the Q's order on a tie.
                let mut best_row: Option<(f64, usize)> = None;
                for &i in &cand_rows {
                    let got: f64 = sy.iter().map(|&(j, y)| y * self.known[&(i, j)]).sum();
                    let gain = got - eq.value;
                    if gain > tol && best_row.is_none_or(|(g, _)| gain > g) {
                        best_row = Some((gain, i));
                    }
                }
                let mut best_col: Option<(f64, usize)> = None;
                for &j in &cand_cols {
                    let got: f64 = sx.iter().map(|&(i, x)| x * self.known[&(i, j)]).sum();
                    let gain = eq.value - got;
                    if gain > tol && best_col.is_none_or(|(g, _)| gain > g) {
                        best_col = Some((gain, j));
                    }
                }
                if best_row.is_none() && best_col.is_none() {
                    self.count.still += 1;
                    return self.finish(Ok(Ok(())));
                }
                let mut rows = self.rows.clone();
                let mut cols = self.cols.clone();
                rows.extend(best_row.map(|(_, i)| i));
                cols.extend(best_col.map(|(_, j)| j));
                self.asks = self.missing(&rows, &cols);
                self.stage = Stage::Grow { rows, cols };
            }
            Stage::Grow { rows, cols } => {
                match outcome {
                    Err(fault) => return self.finish(Err(fault)),
                    Ok(Err(why)) => {
                        self.notes.push(format!("a child oracle kept the child's menus: a fill was refused ({why})"));
                        self.count.refused += 1;
                        return self.finish(Ok(Ok(())));
                    }
                    Ok(Ok(())) => {}
                }
                let grown = self.matrix(&rows, &cols);
                let Some(solved) = solve_zero(&grown, rows.len(), cols.len()) else {
                    self.count.still += 1;
                    return self.finish(Ok(Ok(())));
                };
                self.count.added += (rows.len() - self.rows.len() + cols.len() - self.cols.len()) as u64;
                (self.rows, self.cols, self.payoff, self.eq) = (rows, cols, grown, Some(solved));
                self.round += 1;
                if self.round < self.oracle.expect("an oracle").rounds {
                    self.probe();
                } else {
                    self.finish(Ok(Ok(())));
                }
            }
        }
        // A stage with nothing to ask (every cell known already) is taken at once.
        if self.got.is_none() && self.asks.is_empty() {
            self.take(Vec::new());
        }
    }

    /// The child's fill: its matrix (or refusal, or fault), LP and menus (picked out of
    /// `ranked` under the oracle; None without it: the menus asked for).
    pub(super) fn into_fill(self, ranked: [&[SideAct]; 2]) -> ChildFill {
        let got = match self.got.expect("a child filled to the end") {
            Err(fault) => Err(fault),
            Ok(Err(why)) => Ok(Err(why)),
            Ok(Ok(())) => Ok(Ok(self.payoff)),
        };
        let pick = |side: usize, idx: &[usize]| -> Vec<SideAct> { idx.iter().map(|&i| ranked[side][i].clone()).collect() };
        let mut oracle = self.count;
        if self.oracle.is_some() {
            oracle.rects = self.requests;
        }
        ChildFill {
            menus: self.oracle.map(|_| [pick(0, &self.rows), pick(1, &self.cols)]),
            filled: Filled { notes: self.notes, wait_us: 0.0, served: 0, got },
            eq: self.eq,
            cells: self.cells,
            requests: self.requests,
            folded: self.folded,
            oracle,
        }
    }
}

/// A stage's one request (H2, batched): of each child's rectangles, those up to its first
/// refusal or fault (a machine reads no rectangle after it), in order; each one's place among
/// the values, (start, rows).
pub(super) fn stage_places<L>(prepped: &[Vec<Result<Result<L, String>, Value>>], rows: impl Fn(&L) -> usize) -> Vec<Vec<(usize, usize)>> {
    let mut at = 0usize;
    prepped
        .iter()
        .map(|preps| {
            let mut mine = Vec::new();
            for prep in preps {
                let Ok(Ok(leaves)) = prep else { break };
                let n = rows(leaves);
                mine.push((at, n));
                at += n;
            }
            mine
        })
        .collect()
}

/// Each child's answers to a stage, in its rectangles' order up to its first refusal or fault:
/// a served rectangle folded (`fold`) from its place among `values`, or the request's fault.
/// One child's refusal or fault ends that child's answers alone.
pub(super) fn stage_answers<L>(
    prepped: Vec<Vec<Result<Result<L, String>, Value>>>,
    places: Vec<Vec<(usize, usize)>>,
    values: &Result<Vec<f64>, Value>,
    fold: impl Fn(L, &[f64]) -> RectGot,
) -> Vec<Vec<RectGot>> {
    prepped
        .into_iter()
        .zip(places)
        .map(|(preps, mine)| {
            let mut answers: Vec<RectGot> = Vec::with_capacity(preps.len());
            let mut mine = mine.into_iter();
            for prep in preps {
                let got = match prep {
                    Err(fault) => Err(fault),
                    Ok(Err(why)) => Ok(Err(why)),
                    Ok(Ok(leaves)) => {
                        let (start, n) = mine.next().expect("a place per rectangle served");
                        match values {
                            Err(fault) => Err(fault.clone()),
                            Ok(values) => fold(leaves, &values[start..start + n]),
                        }
                    }
                };
                let stop = !matches!(got, Ok(Ok(_)));
                answers.push(got);
                if stop {
                    break;
                }
            }
            answers
        })
        .collect()
}

/// A rectangle's cells resolved and encoded (`encoded_node::fill`, as a child's `beliefNode`
/// fills them), waiting for the server's values: the leaves' arrays, which of them ended, the
/// cells' spans and fold trees, and the notes.
pub(super) struct RectLeaves {
    pub(super) encoded: crate::encode::Encoded,
    decided: Vec<f64>,
    spans: crate::beliefnode::Spans,
    pub(super) folds: Vec<(usize, usize, crate::lp::FoldTree)>,
    pub(super) notes: Vec<String>,
    m: usize,
    n: usize,
}

/// A rectangle resolved and encoded, or the port's refusal of a cell (the text a `beliefNode`
/// refusal gives), or a fault.
pub(super) type RectPrep = Result<Result<RectLeaves, String>, Value>;

/// The rows-by-columns rectangle `rect` of `ranked` in `pos` resolved and encoded, as a child's
/// `beliefNode` request (one exact completion, nothing hidden) fills it, without the request.
pub(super) fn rect_leaves(
    reg: &Reg,
    encoder: &crate::encode::Encoder,
    pos: &Position,
    ranked: [&[SideAct]; 2],
    rect: &Rect,
    budget: Budget,
    encoding: crate::encode::EncodeRules,
) -> RectPrep {
    let fault = |e: String| json!({ "fault": e });
    let request = crate::node::Request {
        position: pos.clone(),
        ours: rect.rows.iter().map(|&i| slot_actions(&ranked[0][i])).collect(),
        theirs: rect.cols.iter().map(|&j| slot_actions(&ranked[1][j])).collect(),
        budget,
        objectives: Vec::new(),
        encode: true,
        cells: None,
        shm: None,
        encoding,
        position_json: Value::Null,
        json_spans: false,
    };
    let (header, encoded, _values, bytes) = crate::encoded_node::fill(reg, encoder, &request);
    if header["refused"].as_array().is_some_and(|r| !r.is_empty()) {
        return Ok(Err(format!("the port refused a cell: {}", header["refused"])));
    }
    let count = header["spanCount"].as_u64().unwrap_or(0) as usize;
    let total = header["spanLeaves"].as_u64().unwrap_or(0) as usize;
    let spans = crate::beliefnode::Spans::read(&bytes, count, total).map_err(fault)?;
    let mut folds = Vec::new();
    for cell in header["folded"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let p = cell.as_array().filter(|p| p.len() == 3).ok_or_else(|| fault("a folded cell is not [row, column, tree]".into()))?;
        let (i, j) = (p[0].as_u64().unwrap_or(u64::MAX) as usize, p[1].as_u64().unwrap_or(u64::MAX) as usize);
        folds.push((i, j, crate::lp::fold_tree_from_value(&p[2]).map_err(fault)?));
    }
    let notes = header["unmodelled"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(String::from)).collect();
    Ok(Ok(RectLeaves {
        decided: crate::beliefnode::decided_of(&header),
        encoded,
        spans,
        folds,
        notes,
        m: rect.rows.len(),
        n: rect.cols.len(),
    }))
}

impl RectLeaves {
    /// Leaves: the rows this rectangle lays in the server's request.
    pub(super) fn rows(&self, widths: &crate::encode::Widths) -> usize {
        self.encoded.species.len() / (2 * widths.mons_per_side).max(1)
    }

    /// The rectangle's matrix, row-major, from its leaves' `values` (`beliefFold`'s on a child:
    /// an ended leaf is its result; a cell is its span's dot or its tree's fold, an empty one 0).
    pub(super) fn matrix(&self, values: &[f64]) -> Result<Vec<f64>, String> {
        if values.len() != self.decided.len() {
            return Err(format!("the server answered {} values for {} leaves", values.len(), self.decided.len()));
        }
        let settled: Vec<f64> = values.iter().zip(&self.decided).map(|(v, d)| if d.is_nan() { *v } else { *d }).collect();
        let (m, n) = (self.m, self.n);
        let mut out = vec![0.0; m * n];
        let spans = &self.spans;
        for s in 0..spans.rows.len() {
            let (i, j) = (spans.rows[s], spans.cols[s]);
            if i >= m || j >= n {
                return Err("a span outside its node".into());
            }
            if spans.lengths[s] > 0 {
                out[i * n + j] = spans.dot(s, &settled)?;
            }
        }
        for (i, j, tree) in &self.folds {
            if *i >= m || *j >= n {
                return Err("a folded cell outside its node".into());
            }
            out[i * n + j] = crate::lp::fold_value(tree, &settled)?;
        }
        Ok(out)
    }
}

thread_local! {
    /// A cell thread's encoder between steps (IKA-467), without its regulation, beside the
    /// regulation it was built for (its address and format): its vocabulary and its caches stay.
    static OWN_ENCODER: RefCell<Option<((usize, String), crate::encode::EncoderParts)>> = const { RefCell::new(None) };
}

/// A cell thread's encoder for one map: built on the parts the thread kept, if they are this
/// regulation's, and given back to the thread when the map lets it go.
pub(super) struct ThreadEncoder<'a> {
    key: (usize, String),
    encoder: Option<crate::encode::Encoder<'a>>,
}

impl<'a> ThreadEncoder<'a> {
    pub(super) fn of(reg: &'a Reg) -> ThreadEncoder<'a> {
        let key = (reg as *const Reg as usize, reg.format_id.clone());
        let kept = OWN_ENCODER.with(|own| own.borrow_mut().take()).filter(|(of, _)| *of == key);
        let encoder = match kept {
            Some((_, parts)) => crate::encode::Encoder::from_parts(reg, parts),
            None => crate::encode::Encoder::new(reg),
        };
        ThreadEncoder { key, encoder: Some(encoder) }
    }

    pub(super) fn get(&self) -> &crate::encode::Encoder<'a> {
        self.encoder.as_ref().expect("an encoder until dropped")
    }
}

impl Drop for ThreadEncoder<'_> {
    fn drop(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            let parts = encoder.into_parts();
            let key = std::mem::take(&mut self.key);
            OWN_ENCODER.with(|own| *own.borrow_mut() = Some((key, parts)));
        }
    }
}

/// `request` (a `beliefNode`'s) with the two lists (side 0's, side 1's) and their features.
pub(super) fn fill_request(reg: &Reg, mut request: Value, ours: &[SideAct], theirs: &[SideAct]) -> Value {
    request["ours"] = request_actions(ours);
    request["theirs"] = request_actions(theirs);
    request["rows"] = json!(ours.len());
    request["cols"] = json!(theirs.len());
    request["rowFeat"] = Value::Array(ours.iter().map(|a| crate::qmenus::action_feature(reg, a)).collect());
    request["colFeat"] = Value::Array(theirs.iter().map(|a| crate::qmenus::action_feature(reg, a)).collect());
    request["solve"] = json!([]);
    request
}

/// `beliefNode` on `request`, read as a `Filled`.
pub(super) fn filled(reg: &Reg, encoder: &crate::encode::Encoder, request: &Value) -> Filled {
    let answer = crate::beliefplan::belief_node(reg, encoder, request);
    if let Some(bad) = failed(&answer) {
        return Filled { notes: Vec::new(), wait_us: 0.0, served: 0, got: Err(bad) };
    }
    let notes = answer["unmodelled"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(String::from)).collect();
    let wait_us = answer["served"]["waitUs"].as_f64().unwrap_or(0.0);
    let served = answer["served"]["requests"].as_u64().unwrap_or(0);
    let got = if let Some(cells) = crate::protocol::refused_cells_of(&answer) {
        Ok(Err(format!("the port refused a cell: {}", json!(cells))))
    } else if let Some(("refused", msg)) = crate::protocol::error_of(&answer) {
        Ok(Err(format!("the port refused a cell: {}", json!(msg))))
    } else {
        f64s(&answer["matrices"]).map(Ok).map_err(|e| json!({ "fault": e }))
    };
    Filled { notes, wait_us, served, got }
}

/// A child's request: `base` (the read's `child_base`) on the position, held by number for
/// this thread or written out for a cell thread, with the two lists.
pub(super) fn child_request(base: &Value, reg: &Reg, pos: &Position, rows: &[SideAct], cols: &[SideAct], held: bool) -> Value {
    let mut request = base.clone();
    let id = if held { json!({ "held": crate::held::keep_once(pos) }) } else { pos.to_json() };
    request["position"] = id.clone();
    request["p0"] = id;
    request["jobs"][0]["pk"] = json!(pos.sides[1]
        .pokemon
        .iter()
        .map(|m| json!([crate::reg::to_id(m.species.as_str()), crate::reg::to_id(m.base_species.as_str()), m.slot]))
        .collect::<Vec<_>>());
    fill_request(reg, request, rows, cols)
}

/// A child's fill on its menus as a `beliefNode` request, and, where it has matrices, its
/// zero-sum LP: `deepenRun`'s `fill` check, a road apart from the read's (`fill_children`).
pub(super) fn child_fill(reg: &Reg, encoder: &crate::encode::Encoder, request: &Value, rows: usize, cols: usize) -> ChildFill {
    let filled = filled(reg, encoder, request);
    let eq = match &filled.got {
        Ok(Ok(payoff)) => solve_zero(payoff, rows, cols),
        _ => None,
    };
    ChildFill { filled, eq, menus: None, cells: (rows * cols) as u64, requests: 1, folded: 0, oracle: ChildOracleCount::default() }
}

/// The fault answer of a `beliefNode` answer that is not matrices, if it is one: any error
/// but a refusal (which `filled` reads as the cell's own).
fn failed(answer: &Value) -> Option<Value> {
    match crate::protocol::error_of(answer) {
        Some((class, _)) if class != "refused" => Some(answer.clone()),
        _ => None,
    }
}
