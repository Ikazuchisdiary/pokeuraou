//! The read's tree: the root, its child nodes and their branches, the swap oracle's state,
//! the cells a step picks and prepares, and the values carried up the tree (`propagate`).

use super::*;

/// A branch of a refined cell: a child node (its index), or a finished game's value.
#[derive(Clone, Copy)]
pub(super) enum Kid {
    Node(usize),
    Done(f64),
}

pub(super) type Branches = Vec<(f64, Kid)>;

/// Where a child node hangs: a root cell, or a cell of another node.
#[derive(Clone, Copy)]
pub(super) enum Up {
    Root((usize, usize, usize)),
    Node(usize, (usize, usize)),
}

/// A node below the root: an open position's matrix in side 0's orientation.
pub(super) struct Child {
    pub(super) pos: Position,
    pub(super) rows: Vec<SideAct>,
    pub(super) cols: Vec<SideAct>,
    pub(super) payoff: Vec<f64>,
    pub(super) eq: Eq,
    pub(super) level: usize,
    pub(super) up: Up,
    pub(super) children: BTreeMap<(usize, usize), Branches>,
    pub(super) refused: BTreeSet<(usize, usize)>,
}

impl Child {
    pub(super) fn n(&self) -> usize {
        self.cols.len()
    }

    /// ``bern/gap`` of every cell.
    pub(super) fn signal(&self) -> Vec<f64> {
        let n = self.n();
        self.payoff
            .iter()
            .enumerate()
            .map(|(c, v)| v * (1.0 - v) / (self.eq.row_loss[c / n] + self.eq.col_loss[0][c % n] + GAP_FLOOR))
            .collect()
    }
}

/// The root: this side's Bayesian game over the other side's completions.
pub(super) struct Root {
    pub(super) side: usize,
    pub(super) own: Vec<SideAct>,
    pub(super) other: Vec<SideAct>,
    pub(super) comps: Vec<Position>,
    pub(super) w: Vec<f64>,
    /// Completion k's matrix, own.len() x other.len(), in this side's orientation.
    pub(super) prices: Vec<Vec<f64>>,
    pub(super) eq: Eq,
    pub(super) children: BTreeMap<(usize, usize, usize), Branches>,
    pub(super) refused: BTreeSet<(usize, usize, usize)>,
    /// The root's LPs solved (`rootSolves`, IKA-467's positive control).
    pub(super) solves: u64,
    /// Phase C-1, a CTS root (`theirsByWorld`): `other` is the union of the worlds' own menus
    /// (by choice text), `avail[k][j]` whether column j is in world k's menu, and `world_cols[k]`
    /// world k's menu as union columns, in its own order. None: one menu for every completion.
    pub(super) avail: Option<Vec<Vec<bool>>>,
    pub(super) world_cols: Option<Vec<Vec<usize>>>,
    /// Each world's own menu as given (its move slots its own set's): what its fill reads.
    pub(super) world_menus: Option<Vec<Vec<SideAct>>>,
}

impl Root {
    pub(super) fn m(&self) -> usize {
        self.own.len()
    }
    pub(super) fn n(&self) -> usize {
        self.other.len()
    }

    /// Row `i` and column `j` as the turn's two actions, side 0's first.
    pub(super) fn pair(&self, i: usize, j: usize) -> [SideAct; 2] {
        if self.side == 0 {
            [self.own[i].clone(), self.other[j].clone()]
        } else {
            [self.other[j].clone(), self.own[i].clone()]
        }
    }

    /// World `k`'s own actions for row `i` and union column `j`, side 0's first.
    /// Uses `world_menus[k]` when a CTS root has per-world opponent menus so switches carry
    /// world `k`'s own party index even if party order differs across worlds.
    pub(super) fn pair_for(&self, k: usize, i: usize, j: usize) -> [SideAct; 2] {
        let other = match (&self.world_cols, &self.world_menus) {
            (Some(wc), Some(wm)) => wc
                .get(k)
                .and_then(|cols| cols.iter().position(|&col| col == j))
                .and_then(|idx| wm.get(k).and_then(|m| m.get(idx)))
                .unwrap_or(&self.other[j]),
            _ => &self.other[j],
        };
        if self.side == 0 {
            [self.own[i].clone(), other.clone()]
        } else {
            [other.clone(), self.own[i].clone()]
        }
    }

    /// Whether column j is in completion k's menu (always, without per-world menus).
    fn has(&self, k: usize, j: usize) -> bool {
        self.avail.as_ref().is_none_or(|a| a[k][j])
    }

    /// ``bern/gap`` of every cell (k, i, j), times w_k, flat in that order (0 where column j
    /// is not in completion k's menu).
    pub(super) fn signal(&self) -> Vec<f64> {
        let (m, n) = (self.m(), self.n());
        let mut out = Vec::with_capacity(self.prices.len() * m * n);
        for (k, p) in self.prices.iter().enumerate() {
            for i in 0..m {
                for j in 0..n {
                    if !self.has(k, j) {
                        out.push(0.0);
                        continue;
                    }
                    let won = if self.side == 0 { p[i * n + j] } else { -p[i * n + j] };
                    let gap = self.eq.row_loss[i] + self.eq.col_loss[k][j] + GAP_FLOOR;
                    out.push(won * (1.0 - won) / gap * self.w[k]);
                }
            }
        }
        out
    }

    /// Re-solve at today's prices; the last answer stands where the LP fails.
    pub(super) fn solve(&mut self) -> bool {
        self.solves += 1;
        let solved = match &self.avail {
            None => solve_bayes(&self.prices, self.m(), self.n(), &self.w),
            Some(avail) => solve_bayes_masked(&self.prices, self.m(), self.n(), &self.w, avail),
        };
        match solved {
            Some(eq) => {
                self.eq = eq;
                true
            }
            None => false,
        }
    }
}

/// The swap oracle's state (`deepen._BeliefOracle`).
#[derive(Clone)]
pub(super) struct Oracle {
    pub(super) candidates: [Vec<SideAct>; 2],
    /// Each choice text's id (interned on first sight): `known` is keyed by two of them, so a
    /// lookup hashes two integers instead of building and hashing two texts.
    pub(super) ids: HashMap<String, u32>,
    pub(super) known: HashMap<(u32, u32), Vec<f64>>,
    pub(super) dropped: [HashSet<String>; 2],
    pub(super) left: HashSet<String>,
    pub(super) cap: usize,
    pub(super) stalled: bool,
    pub(super) probes: u64,
    pub(super) probed: u64,
    pub(super) widened: u64,
    pub(super) swapped: u64,
}

impl Oracle {
    /// The id of `a`'s choice text, interned if new.
    pub(super) fn intern(&mut self, a: &SideAct) -> u32 {
        let next = self.ids.len() as u32;
        *self.ids.entry(choice(a)).or_insert(next)
    }

    /// The id of `a`'s choice text, None if it was never interned (so nothing of it is known).
    pub(super) fn id(&self, a: &SideAct) -> Option<u32> {
        self.ids.get(&choice(a)).copied()
    }

    /// Whether the pair of ids is known (a pair with a never-interned side is not).
    pub(super) fn known_ids(&self, a: Option<u32>, b: Option<u32>) -> bool {
        matches!((a, b), (Some(a), Some(b)) if self.known.contains_key(&(a, b)))
    }
}

/// Where the best cell is.
#[derive(Clone, Copy)]
pub(super) enum Target {
    Root((usize, usize, usize)),
    Node(usize, (usize, usize)),
}

/// The cells picked so far in a step (IKA-467): the next pick sets them aside, as it sets
/// aside the refined and the refused ones.
#[derive(Default)]
pub(super) struct Pending {
    pub(super) root: HashSet<(usize, usize, usize)>,
    pub(super) nodes: HashSet<(usize, (usize, usize))>,
}

impl Pending {
    pub(super) fn add(&mut self, target: Target) {
        match target {
            Target::Root(cell) => {
                self.root.insert(cell);
            }
            Target::Node(at, cell) => {
                self.nodes.insert((at, cell));
            }
        }
    }
}

/// A picked cell's turn (IKA-467): its kept branches and their total, or None where the cell
/// is refused before its children (its turn refused or suspended, no branch, a menu empty),
/// and the notes its turn gave. The read takes the notes, and counts the cell, when it adopts
/// the cell: a step stopped by its budget leaves the rest as they were.
pub(super) struct Prep {
    pub(super) target: Target,
    pub(super) level: usize,
    pub(super) branches: Option<(Vec<(f64, Position)>, f64)>,
    pub(super) notes: Vec<String>,
    /// IKA-476: what the cell's replacements cost and counted, added when the cell is adopted
    /// (a step cut by its budget counts none of the cells it left): the replacement nodes'
    /// cells, the live branches kept, those still owing a replacement, the branches replaced.
    pub(super) replace_cells: u64,
    pub(super) live: u64,
    pub(super) owed: u64,
    pub(super) replaced: u64,
    /// Mid-turn replacements read on (IKA-477).
    pub(super) resumed: u64,
    /// A fault met while replacing (the server failed): the read stops on it.
    pub(super) fault: Option<Value>,
}

/// The step's phases, in microseconds (`phaseUs`): picking, the turns, the children's menus,
/// the children's fills and LPs with their adoption, solving the tree again, and the oracle.
pub(super) const PHASES: [&str; 6] = ["pick", "turns", "menus", "fills", "solve", "oracle"];

/// A node met while looking for the best cell: its bound, the order it was met, what it
/// inherited (None at the root).
pub(super) struct Open {
    pub(super) bound: f64,
    pub(super) order: u64,
    pub(super) at: Option<usize>,
    pub(super) inherited: Option<f64>,
}

impl PartialEq for Open {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl std::cmp::Eq for Open {}

impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Open {
    /// The largest bound first, then the first met.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.bound.total_cmp(&other.bound).then_with(|| other.order.cmp(&self.order))
    }
}

impl Read {
    fn kid_value(&self, kid: &Kid) -> f64 {
        match kid {
            Kid::Done(v) => *v,
            Kid::Node(at) => self.nodes[*at].eq.value,
        }
    }

    fn cell_value(&self, kids: &Branches) -> f64 {
        kids.iter().map(|(w, k)| w * self.kid_value(k)).sum()
    }

    /// Write the refined cells' values and re-solve every node on their paths up to the root
    /// (`deepen._propagate`), each once (IKA-467): the deepest first, so a node reads its
    /// children's new answers, and the root last. A node whose LP fails keeps its last answer,
    /// and its path stops there: its parent is solved again only for another of its cells.
    pub(super) fn propagate(&mut self, refined: &[Target]) {
        // The cells to write again, by node (the deepest, then the first made, first).
        let mut below: BTreeMap<(std::cmp::Reverse<usize>, usize), BTreeSet<(usize, usize)>> = BTreeMap::new();
        let mut root: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
        for target in refined {
            match *target {
                Target::Root(cell) => {
                    root.insert(cell);
                }
                Target::Node(at, cell) => {
                    below.entry((std::cmp::Reverse(self.nodes[at].level), at)).or_default().insert(cell);
                }
            }
        }
        while let Some(((_, at), cells)) = below.pop_first() {
            let values: Vec<((usize, usize), f64)> =
                cells.iter().map(|cell| (*cell, self.cell_value(&self.nodes[at].children[cell]))).collect();
            let node = &mut self.nodes[at];
            let n = node.n();
            for (cell, value) in values {
                node.payoff[cell.0 * n + cell.1] = value;
            }
            match solve_zero(&node.payoff, node.rows.len(), n) {
                Some(eq) => node.eq = eq,
                None => continue,
            }
            match node.up {
                Up::Root(cell) => {
                    root.insert(cell);
                }
                Up::Node(parent, cell) => {
                    let level = self.nodes[parent].level;
                    below.entry((std::cmp::Reverse(level), parent)).or_default().insert(cell);
                }
            }
        }
        if root.is_empty() {
            return;
        }
        let n = self.root.n();
        for (k, i, j) in root {
            let value = self.cell_value(&self.root.children[&(k, i, j)]);
            self.root.prices[k][i * n + j] = if self.root.side == 0 { value } else { -value };
        }
        self.root.solve();
    }
}
