//! Root-parallel M-SM (`"trees": W`, 2 to `MAX_TREES`; 1, one tree, by default).
//!
//! One tree of a batch of 16 keeps about 1.5 cores and a third of the card busy, and a larger
//! batch backs up staler values. W trees read the same root instead: the root is filled once
//! (`smStart`'s fill, on the cell pool), and each tree is M-SM of its own below it, on a thread
//! of its own (a *lane*, `on_lanes`), with its own seed (`seed + w * GOLDEN`; tree 0 keeps the
//! read's), a W-th of `maxNodes`, its own connections and its own shared blocks
//! (`served::own_block_json`: one block per lane, so no two trees lay their arrays into one).
//! A lane runs its tree on one thread (`par::mark_lane_thread`: no lane starts a map on the
//! cell pool). Its positions are its own copies (`Position::detached`), made on the lane while
//! the asking thread waits, and never leave the lane.
//!
//! **Rounds.** The read's thread runs the root: the swap oracle, the LP and the merge. An
//! `smRun` is rounds; in a round every tree runs at once up to `oracleEvery` batches (with the
//! oracle's clock past its free window: until the oracle is due again; with no oracle: to the
//! end of the slice), its last batch kept in flight over the round's end (`Sm::keep_flight`)
//! and landed when the slice ends. Between rounds the root's cells are merged and the oracle
//! runs on them as one tree's oracle would; a widening is sent to every tree (each lands its
//! batch in flight first, then `Tree::remap_root`), so the trees always share the root's
//! actions.
//!
//! **The merge** (`merge_cells`): a root cell's price is its value averaged over the trees that
//! resolved and visited it, weighted by their visits (in tree order); a cell no tree visited
//! keeps the root's own price (the fill, or the oracle's).
//!
//! **Budgets.** A budget of simulations is split among the trees (`share`: tree w the w-th part,
//! the first `sims % W` one more), as is what is left of a budget of counted cells at each
//! round; `steps` caps each tree's batches; a slice's wall time is every tree's. On counted
//! work the rounds are batches, so the same read is the same to the bit on every run.
//!
//! **Counts.** The snapshot's counts are the trees' summed (`maxDepth` the deepest), its
//! `phaseUs` the trees' phases summed with the root's own oracle and LP, and `sm.trees` W.

use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};

/// The most trees a read runs.
pub(super) const MAX_TREES: usize = 16;

/// Tree w's seed is the read's plus w times this (splitmix64's increment).
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// The `trees` setting of `smStart`'s `sm`: 1 (the default) to `MAX_TREES`.
pub(super) fn trees_of(value: &Value) -> Result<usize, String> {
    match value.get("trees").filter(|v| !v.is_null()) {
        None => Ok(1),
        Some(v) => match v.as_u64() {
            Some(n) if (1..=MAX_TREES as u64).contains(&n) => Ok(n as usize),
            _ => Err(format!("sm's trees is 1 to {MAX_TREES}, not {v}")),
        },
    }
}

/// Part w of `total` split among `trees`: the first `total % trees` parts one more.
pub(super) fn share(total: u64, trees: usize, w: usize) -> u64 {
    let t = trees as u64;
    total / t + u64::from((w as u64) < total % t)
}

// ---------------------------------------------------------------------------
// The lanes: a thread per tree, alive for the process
// ---------------------------------------------------------------------------

/// A lane's body, type-erased (`on_lanes`).
#[derive(Clone, Copy)]
struct LaneJob(*const (dyn Fn(usize) + Sync));

// SAFETY: the body is `Sync`, and `on_lanes` keeps it alive until every lane is done with it.
unsafe impl Send for LaneJob {}

/// A call's lanes left to finish, and the first panic among them.
struct Gate {
    left: Mutex<usize>,
    done: Condvar,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

type Post = (LaneJob, usize, Arc<Gate>);

/// The lanes made so far. Held for a whole call: one read's rounds at a time.
static LANES: Mutex<Vec<mpsc::Sender<Post>>> = Mutex::new(Vec::new());

/// Lanes' bodies run, for the positive control.
pub(super) static LANE_CALLS: AtomicU64 = AtomicU64::new(0);

fn spawn_lane(index: usize) -> mpsc::Sender<Post> {
    let (tx, rx) = mpsc::channel::<Post>();
    std::thread::Builder::new()
        .name(format!("sm-tree-{index}"))
        .spawn(move || {
            crate::par::mark_lane_thread();
            while let Ok((job, member, gate)) = rx.recv() {
                // SAFETY: `on_lanes` keeps the body alive until `left` is back to 0.
                let body = unsafe { &*job.0 };
                if let Err(panic) = catch_unwind(AssertUnwindSafe(|| body(member))) {
                    gate.panic.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(panic);
                }
                let mut left = gate.left.lock().unwrap_or_else(|e| e.into_inner());
                *left -= 1;
                if *left == 0 {
                    gate.done.notify_all();
                }
            }
        })
        .expect("a tree's lane");
    tx
}

/// `body(w)` on lane w for every w below `lanes`, all at once; returns when every lane is done
/// (a lane's panic is raised here, after the others finish). Lane w is always the same thread,
/// so what a lane keeps in its thread's state (`TREES`) is there at its next call.
fn on_lanes(lanes: usize, body: &(dyn Fn(usize) + Sync)) {
    let mut held = LANES.lock().unwrap_or_else(|e| e.into_inner());
    while held.len() < lanes {
        let index = held.len();
        held.push(spawn_lane(index));
    }
    let gate = Arc::new(Gate { left: Mutex::new(lanes), done: Condvar::new(), panic: Mutex::new(None) });
    // SAFETY (lifetime): this call waits below until every lane has returned from `body`.
    let erased: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(body) };
    for (w, lane) in held.iter().take(lanes).enumerate() {
        lane.send((LaneJob(erased), w, gate.clone())).expect("a live lane");
    }
    let mut left = gate.left.lock().unwrap_or_else(|e| e.into_inner());
    while *left > 0 {
        left = gate.done.wait(left).unwrap_or_else(|e| e.into_inner());
    }
    drop(left);
    drop(held);
    LANE_CALLS.fetch_add(lanes as u64, Ordering::Relaxed);
    let panic = gate.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(panic) = panic {
        std::panic::resume_unwind(panic);
    }
}

/// `each(w)` on lane w for every w below `lanes`, the answers in lane order.
fn gather<T: Send>(lanes: usize, each: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let slots: Vec<Mutex<Option<T>>> = (0..lanes).map(|_| Mutex::new(None)).collect();
    on_lanes(lanes, &|w| {
        let got = each(w);
        *slots[w].lock().unwrap_or_else(|e| e.into_inner()) = Some(got);
    });
    slots.into_iter().map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).expect("every lane answers")).collect()
}

/// The read's state lent to the lanes while its thread waits in `on_lanes`: they read it only
/// to copy it (`Position::detached`, plain clones of values without a reference count), so no
/// count is touched by two threads (`par::Handoff`'s rule).
struct Lent<'a, T>(&'a T);

// SAFETY: see the type's documentation.
unsafe impl<T> Sync for Lent<'_, T> {}

impl<'a, T> Lent<'a, T> {
    fn get(&self) -> &'a T {
        self.0
    }
}

// ---------------------------------------------------------------------------
// A tree on its lane
// ---------------------------------------------------------------------------

/// A tree of a root-parallel read, on its lane: its read (the root's copy, its own counters)
/// and its M-SM.
struct Worker {
    read: Read,
    sm: Box<Sm>,
}

thread_local! {
    /// The trees this lane runs, by their read's key.
    static TREES: RefCell<HashMap<u64, Worker>> = RefCell::new(HashMap::new());
}

static NEXT_KEY: AtomicU64 = AtomicU64::new(1);

/// A read's counters a tree moves (`Read`'s), as last read.
#[derive(Clone, Copy, Default)]
pub(super) struct Tally {
    spent: u64,
    refines: u64,
    fills: u64,
    expanded: u64,
    deepest: usize,
    refused_count: u64,
    live_branches: u64,
    owed_branches: u64,
    replaced_count: u64,
    resumed_count: u64,
    level_sum: u64,
    wait_us: f64,
    leaf_requests: u64,
    q_requests: u64,
    child_passes: u64,
    child_ranked: u64,
    steps: u64,
}

impl Tally {
    pub(super) fn of(read: &Read) -> Tally {
        Tally {
            spent: read.spent,
            refines: read.refines,
            fills: read.fills,
            expanded: read.expanded,
            deepest: read.deepest,
            refused_count: read.refused_count,
            live_branches: read.live_branches,
            owed_branches: read.owed_branches,
            replaced_count: read.replaced_count,
            resumed_count: read.resumed_count,
            level_sum: read.level_sum,
            wait_us: read.wait_us,
            leaf_requests: read.leaf_requests,
            q_requests: read.q_requests,
            child_passes: read.child_passes,
            child_ranked: read.child_ranked,
            steps: read.steps,
        }
    }

    /// What moved from `was` to `self`, added to the read's counters.
    pub(super) fn add_to(&self, was: &Tally, read: &mut Read) {
        read.spent += self.spent - was.spent;
        read.refines += self.refines - was.refines;
        read.fills += self.fills - was.fills;
        read.expanded += self.expanded - was.expanded;
        read.deepest = read.deepest.max(self.deepest);
        read.refused_count += self.refused_count - was.refused_count;
        read.live_branches += self.live_branches - was.live_branches;
        read.owed_branches += self.owed_branches - was.owed_branches;
        read.replaced_count += self.replaced_count - was.replaced_count;
        read.resumed_count += self.resumed_count - was.resumed_count;
        read.level_sum += self.level_sum - was.level_sum;
        read.wait_us += self.wait_us - was.wait_us;
        read.leaf_requests += self.leaf_requests - was.leaf_requests;
        read.q_requests += self.q_requests - was.q_requests;
        read.child_passes += self.child_passes - was.child_passes;
        read.child_ranked += self.child_ranked - was.child_ranked;
        read.steps += self.steps - was.steps;
    }
}

/// A root cell as a tree holds it: (k, i, j), its visits and its value (the root's
/// orientation).
pub(super) type RootCell = ((usize, usize, usize), u32, f64);

/// What a tree reports after each call on its lane: why its run stopped, its counts (all
/// since the read began), its root's resolved cells and refused cells.
#[derive(Default)]
struct Report {
    why: &'static str,
    tally: Tally,
    /// The notes it met since its last report (handed to the read's).
    notes: Vec<String>,
    counts: smnode::Counts,
    clock: smnode::Clock,
    phases: Phases,
    nodes: usize,
    resolved_turns: u64,
    reveals: u64,
    replace_nodes: u64,
    vp_check: VpCheck,
    /// Simulations landed or in flight (what its budget of simulations reads).
    begun: u64,
    exhausted: bool,
    root_value: f64,
    root_x: Vec<f64>,
    cells: Vec<RootCell>,
    refused: Vec<(usize, usize, usize)>,
    /// Its root's widths and its read's menus (rows, columns): one with the read's after a
    /// widening.
    width: [usize; 2],
    menus: [usize; 2],
    /// Its root's actions by choice text (rows, columns), for the tests.
    #[cfg(test)]
    choices: [Vec<String>; 2],
}

impl Report {
    fn of(worker: &mut Worker, why: &'static str) -> Report {
        let (read, sm) = (&mut worker.read, &mut worker.sm);
        let t = &sm.tree;
        let (cells, refused) = t.root_cell_counts();
        let root = t.root();
        Report {
            why,
            tally: Tally::of(read),
            notes: std::mem::take(&mut read.notes).into_iter().collect(),
            counts: t.counts.clone(),
            clock: t.clock,
            phases: sm.phases,
            nodes: t.nodes.len(),
            resolved_turns: sm.resolved_turns,
            reveals: sm.reveals,
            replace_nodes: sm.replace_nodes,
            vp_check: sm.vp_check,
            begun: t.counts.sims + sm.kept_sims(),
            exhausted: read.exhausted,
            root_value: root.avg_value(),
            root_x: root.avg_x(),
            cells,
            refused,
            width: root.width,
            menus: [read.root.m(), read.root.n()],
            #[cfg(test)]
            choices: [read.root.own.iter().map(choice).collect(), read.root.other.iter().map(choice).collect()],
        }
    }
}

/// A read of `root` with every setting at its default, every counter at 0, no oracle, no stop
/// on a decided root and no M-SM attached.
pub(super) fn bare_read(root: Root, base: Value, child_base: Value, q_server: Value) -> Read {
    Read {
        base,
        child_base,
        budget: Budget::from_json(&Value::Null),
        root,
        nodes: Vec::new(),
        oracle: None,
        levels: 8,
        discount: None,
        branches: 3,
        child_width: 8,
        q_server,
        properties: true,
        rules: crate::encode::EncodeRules::default(),
        notes: BTreeSet::new(),
        spent: 0,
        refines: 0,
        fills: 0,
        expanded: 0,
        deepest: 0,
        refused_count: 0,
        guarded: 0,
        lines_seen: [0; 4],
        steps: 0,
        exhausted: false,
        child_passes: 0,
        child_ranked: 0,
        wait_us: 0.0,
        grown: 0,
        grown_cells: 0,
        level_sum: 0,
        root_sum: 0,
        elapsed: std::time::Duration::ZERO,
        batch: 8,
        phase_us: [0.0; 6],
        parallel_fills: 0,
        cut: 0,
        live_branches: 0,
        owed_branches: 0,
        replace: true,
        replaced_count: 0,
        resumed_count: 0,
        root_id: 0,
        iterative: None,
        iter_levels: 1,
        iter_ref: None,
        last_blocked: 0.0,
        side_notes: Vec::new(),
        decided_below: 0.0,
        decided: false,
        child_oracle: None,
        child_oracle_count: ChildOracleCount::default(),
        child_budget: Budget::from_json(&Value::Null),
        child_rules: crate::encode::EncodeRules::default(),
        leaf_requests: 0,
        q_requests: 0,
        child_cache: None,
        folded_cells: 0,
        sm: None,
    }
}

/// A tree's copy of the read (`main`), made on its lane: the root's positions its own copies,
/// its servers' blocks the lane's own, the read's settings, and `bare_read`'s no oracle (the
/// read's thread runs it), no stop on a decided root (the read's thread decides) and counters
/// at 0.
pub(super) fn worker_read(main: &Read) -> Result<Read, String> {
    let mut child_base = main.child_base.clone();
    child_base["server"] = crate::served::own_block_json(&main.child_base["server"])?;
    let q_server = crate::served::own_block_json(&main.q_server)?;
    let root = &main.root;
    let copy = Root {
        side: root.side,
        own: root.own.clone(),
        other: root.other.clone(),
        comps: root.comps.iter().map(Position::detached).collect(),
        w: root.w.clone(),
        prices: root.prices.clone(),
        eq: root.eq.clone(),
        children: BTreeMap::new(),
        refused: BTreeSet::new(),
        solves: 0,
        avail: root.avail.clone(),
        world_cols: root.world_cols.clone(),
        world_menus: root.world_menus.clone(),
    };
    let mut read = bare_read(copy, main.base.clone(), child_base, q_server);
    read.budget = main.budget;
    read.levels = main.levels;
    read.discount = main.discount;
    read.branches = main.branches;
    read.child_width = main.child_width;
    read.properties = main.properties;
    read.rules = main.rules;
    read.batch = main.batch;
    read.replace = main.replace;
    read.iterative = main.iterative;
    read.child_oracle = main.child_oracle;
    read.child_budget = main.child_budget;
    read.child_rules = main.child_rules;
    Ok(read)
}

/// Tree w of `trees` on its lane: `worker_read`'s copy with M-SM attached by `settings`
/// (`smStart`'s `sm`) at its own seed, a `trees`-th of the read's nodes and the lane's blocks,
/// on one thread.
fn make_worker(main: &Read, settings: &Value, w: usize, seed: u64, max_nodes: usize) -> Result<Worker, Value> {
    let fault = |e: String| json!({ "fault": e });
    let mut read = worker_read(main).map_err(fault)?;
    let mut own = settings.clone();
    if let Some(map) = own.as_object_mut() {
        map.remove("trees");
    }
    own["seed"] = json!(seed.wrapping_add((w as u64).wrapping_mul(GOLDEN)));
    own["maxNodes"] = json!(max_nodes);
    if let Some(vp) = settings.get("vpServer").filter(|v| !v.is_null()) {
        own["vpServer"] = crate::served::own_block_json(vp).map_err(fault)?;
    }
    attach(&mut read, &json!({ "sm": own }))?;
    let mut sm = read.sm.take().ok_or_else(|| fault("a tree without its M-SM".into()))?;
    sm.pool = None;
    sm.tree.pool = None;
    sm.worker = true;
    sm.keep_flight = true;
    Ok(Worker { read, sm })
}

/// A tree's batch in flight let go and the tree dropped (the read is over).
fn drop_worker(mut worker: Worker) {
    if let Some(held) = worker.sm.kept.take() {
        pipe::abandon(&mut worker.sm, held);
    }
}

// ---------------------------------------------------------------------------
// The read's side: the trees, their rounds and the merge
// ---------------------------------------------------------------------------

/// The trees of a root-parallel read, as its thread holds them.
pub(super) struct RootPar {
    key: u64,
    pub(super) trees: usize,
    /// Each tree's last report.
    last: Vec<Report>,
    /// Rounds run, and the microseconds the read's thread waited for them (the trees' slowest).
    pub(super) rounds: u64,
    pub(super) round_us: f64,
}

impl Drop for RootPar {
    fn drop(&mut self) {
        let key = self.key;
        on_lanes(self.trees, &|_| {
            if let Some(worker) = TREES.with(|t| t.borrow_mut().remove(&key)) {
                drop_worker(worker);
            }
        });
    }
}

/// `smStart`'s trees below `read`'s root: made on their lanes while this thread waits (the
/// root lent to them). `settings` are `smStart`'s `sm`; `seed` and `max_nodes` the read's.
pub(super) fn start(read: &Read, settings: &Value, trees: usize, seed: u64, max_nodes: usize) -> Result<RootPar, Value> {
    let key = NEXT_KEY.fetch_add(1, Ordering::Relaxed);
    let lent = Lent(read);
    let lent_settings = Lent(settings);
    let per = (max_nodes / trees).max(2);
    let made: Vec<Result<Report, Value>> = gather(trees, &|w| {
        let mut worker = make_worker(lent.get(), lent_settings.get(), w, seed, per)?;
        let report = Report::of(&mut worker, "started");
        TREES.with(|t| t.borrow_mut().insert(key, worker));
        Ok(report)
    });
    // Made before any fault is raised, so the trees that were made are let go with it.
    let mut par = RootPar { key, trees, last: Vec::new(), rounds: 0, round_us: 0.0 };
    let mut last = Vec::with_capacity(trees);
    for got in made {
        last.push(got?);
    }
    par.last = last;
    Ok(par)
}

/// What every tree runs in one call: its read's limits (`Read::sm_run`'s).
type Limits = (Option<u64>, Option<u64>, Option<f64>, Option<u64>);

impl RootPar {
    /// `op` on every tree at once on its lane, each answering a report; the read takes what its
    /// counters moved and its notes. A tree's fault is the call's (the first, in tree order).
    fn call(&mut self, read: &mut Read, reg: &Reg, op: &(dyn Fn(usize, &mut Worker, &crate::encode::Encoder) -> Result<&'static str, Value> + Sync)) -> Result<(), Value> {
        let key = self.key;
        let got: Vec<Result<Report, Value>> = gather(self.trees, &|w| {
            TREES.with(|t| {
                let mut t = t.borrow_mut();
                let worker = t.get_mut(&key).ok_or_else(|| json!({ "fault": "a root-parallel tree is gone" }))?;
                let own = crate::encode::ThreadEncoder::of(reg);
                let why = op(w, worker, own.get())?;
                Ok(Report::of(worker, why))
            })
        });
        let mut fault = None;
        for (w, report) in got.into_iter().enumerate() {
            match report {
                Ok(report) => {
                    if let Some(was) = self.last.get(w) {
                        report.tally.add_to(&was.tally, read);
                    }
                    read.notes.extend(report.notes.iter().cloned());
                    self.last[w] = report;
                }
                Err(e) => {
                    fault.get_or_insert(e);
                }
            }
        }
        fault.map_or(Ok(()), Err)
    }

    /// Every tree's batch in flight landed.
    fn land(&mut self, read: &mut Read, reg: &Reg) -> Result<(), Value> {
        self.call(read, reg, &|_, worker, encoder| {
            worker.read.sm_land_kept(reg, encoder, &mut worker.sm)?;
            Ok("landed")
        })
    }

    /// The root's cells some tree resolved or refused (the async oracle's swap check).
    pub(super) fn busy(&self) -> HashSet<(usize, usize, usize)> {
        self.last.iter().flat_map(|r| r.cells.iter().map(|c| c.0).chain(r.refused.iter().copied())).collect()
    }

    /// Whether every tree's tree ran out (`Read::exhausted`).
    fn all_exhausted(&self) -> bool {
        self.last.iter().all(|r| r.exhausted)
    }

    /// The trees' counts summed (`max_depth` the deepest).
    pub(super) fn counts(&self) -> smnode::Counts {
        let mut out = smnode::Counts::default();
        for r in &self.last {
            let c = &r.counts;
            out.sims += c.sims;
            out.batches += c.batches;
            out.leaf_evals += c.leaf_evals;
            out.crew_rm += c.crew_rm;
            out.expansions += c.expansions;
            out.cells_made += c.cells_made;
            out.refused_cells += c.refused_cells;
            out.tt_hits += c.tt_hits;
            out.depth_sum += c.depth_sum;
            out.max_depth = out.max_depth.max(c.max_depth);
            if out.depth_hist.len() < c.depth_hist.len() {
                out.depth_hist.resize(c.depth_hist.len(), 0);
            }
            for (d, n) in c.depth_hist.iter().enumerate() {
                out.depth_hist[d] += n;
            }
            out.idle_batches += c.idle_batches;
            out.still += c.still;
            out.leaf_requests += c.leaf_requests;
            out.expand_requests += c.expand_requests;
            out.leaf_splits += c.leaf_splits;
            out.leaf_resends += c.leaf_resends;
            out.anchored += c.anchored;
            out.anchor_sum += c.anchor_sum;
            out.anchor_abs += c.anchor_abs;
            out.anchor_values += c.anchor_values;
            out.anchor_clamped += c.anchor_clamped;
            out.waits += c.waits;
            out.is_unmapped += c.is_unmapped;
            out.overlapped += c.overlapped;
            out.pipe_waits += c.pipe_waits;
            out.skips += c.skips;
            out.skip_gated += c.skip_gated;
            out.damped += c.damped;
        }
        out
    }

    /// The trees' clocks summed.
    pub(super) fn clock(&self) -> smnode::Clock {
        let mut out = smnode::Clock::default();
        for r in &self.last {
            out.select += r.clock.select;
            out.turns += r.clock.turns;
            out.leaves += r.clock.leaves;
            out.expand += r.clock.expand;
            out.backup += r.clock.backup;
            out.backup_types += r.clock.backup_types;
        }
        out
    }

    /// The trees' phases summed with the read's own (its oracle and LPs).
    pub(super) fn phases(&self, own: &Phases) -> Phases {
        let mut out = *own;
        for r in &self.last {
            out.add(&r.phases);
        }
        out
    }

    /// Each tree's root widths and menus (`[[w0, w1], [m, n]]`).
    pub(super) fn dims(&self) -> Vec<[[usize; 2]; 2]> {
        self.last.iter().map(|r| [r.width, r.menus]).collect()
    }

    /// Why each tree's last call stopped.
    pub(super) fn stops(&self) -> Vec<&'static str> {
        self.last.iter().map(|r| r.why).collect()
    }

    pub(super) fn nodes(&self) -> usize {
        self.last.iter().map(|r| r.nodes).sum()
    }

    /// The trees' resolved turns, reveals and replacement nodes, summed.
    pub(super) fn turns(&self) -> (u64, u64, u64) {
        self.last.iter().fold((0, 0, 0), |(t, r, n), x| (t + x.resolved_turns, r + x.reveals, n + x.replace_nodes))
    }

    pub(super) fn vp_check(&self) -> VpCheck {
        let mut out = VpCheck::default();
        for r in &self.last {
            out.checked += r.vp_check.checked;
            out.sum += r.vp_check.sum;
            out.max = out.max.max(r.vp_check.max);
        }
        out
    }

    /// The trees' root values and average row strategies, weighted by their simulations (equal
    /// weights before any).
    pub(super) fn root_avg(&self) -> (f64, Vec<f64>) {
        let total: u64 = self.last.iter().map(|r| r.counts.sims).sum();
        let weight = |r: &Report| if total > 0 { r.counts.sims as f64 / total as f64 } else { 1.0 / self.last.len() as f64 };
        let m = self.last.first().map_or(0, |r| r.root_x.len());
        let mut x = vec![0.0; m];
        let mut value = 0.0;
        for r in &self.last {
            let wt = weight(r);
            value += wt * r.root_value;
            for (a, v) in x.iter_mut().zip(&r.root_x) {
                *a += wt * v;
            }
        }
        (value, x)
    }
}

/// The merged root: each cell some tree resolved and visited, at the trees' visit-weighted mean
/// of its value (in tree order; one tree's value as it is), and the cells refused by a tree and
/// read by none. `reports[w]` are tree w's cells.
pub(super) fn merge_cells(trees: &[(&[RootCell], &[(usize, usize, usize)])]) -> (BTreeMap<(usize, usize, usize), f64>, BTreeSet<(usize, usize, usize)>) {
    let mut acc: BTreeMap<(usize, usize, usize), (u64, f64, f64, u32)> = BTreeMap::new();
    for (cells, _) in trees {
        for &(cell, n, v) in cells.iter() {
            let e = acc.entry(cell).or_insert((0, 0.0, v, 0));
            e.0 += n as u64;
            e.1 += n as f64 * v;
            e.3 += 1;
        }
    }
    let read: BTreeMap<_, _> = acc.into_iter().map(|(cell, (n, nv, one, by))| (cell, if by == 1 { one } else { nv / n as f64 })).collect();
    let refused = trees.iter().flat_map(|(_, r)| r.iter().copied()).filter(|c| !read.contains_key(c)).collect();
    (read, refused)
}

impl Read {
    /// `sm_sync` on a root-parallel read: the trees' merged cells as the root's prices
    /// (`merge_cells`), and the root's LP on them.
    pub(super) fn sm_sync_par(&mut self, sm: &mut Sm) {
        let clock = Instant::now();
        self.sm_cells_par(sm);
        sm.solved = self.root.solve();
        sm.phases.solve += clock.elapsed().as_secs_f64() * 1e6;
    }

    /// `sm_sync_par` without its LP: the trees' merged cells as the root's prices.
    pub(super) fn sm_cells_par(&mut self, sm: &Sm) {
        let par = sm.par.as_ref().expect("a root-parallel read");
        let lists: Vec<(&[RootCell], &[(usize, usize, usize)])> = par.last.iter().map(|r| (&r.cells[..], &r.refused[..])).collect();
        let (read, refused) = merge_cells(&lists);
        let n = self.root.n();
        let side = self.root.side;
        self.root.children.clear();
        self.root.refused.clear();
        for ((k, i, j), v) in read {
            self.root.prices[k][i * n + j] = if side == 0 { v } else { v - 1.0 };
            self.root.children.insert((k, i, j), Vec::new());
        }
        let avail = self.root.avail.clone();
        self.root.refused.extend(refused.into_iter().filter(|&(k, _, j)| avail.as_ref().is_none_or(|a| a[k][j])));
    }

    /// `sm_remap` on a root-parallel read: every tree lands its batch in flight and follows the
    /// root's new menus (`rows`, `cols` as `Tree::remap_root` reads them, `first` the root's own
    /// values), its copy of the root's menus and prices with it.
    pub(super) fn sm_remap_par(&mut self, reg: &Reg, sm: &mut Sm, rows: &[Option<usize>], cols: &[Option<usize>], first: &[f32]) -> Result<(), Value> {
        let (own, other, prices) = (self.root.own.clone(), self.root.other.clone(), self.root.prices.clone());
        let mut par = sm.par.take().expect("a root-parallel read");
        let got = par.call(self, reg, &|_, worker, encoder| {
            worker.read.sm_land_kept(reg, encoder, &mut worker.sm)?;
            worker.sm.tree.remap_root(rows, cols, first.to_vec());
            let root = &mut worker.read.root;
            root.own = own.clone();
            root.other = other.clone();
            root.prices = prices.clone();
            Ok("remapped")
        });
        sm.par = Some(par);
        got
    }

    /// `sm_run` on a root-parallel read: rounds of the trees' batches until the budget, the
    /// slice or the trees run out, or the root is decided; the trees' batches in flight landed
    /// and the root's LP on the merged cells at the end.
    pub(super) fn sm_run_par(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, sm: &mut Sm, limits: Limits) -> Result<&'static str, Value> {
        let (cells, sims, ms, steps) = limits;
        let started = Instant::now();
        let trees = sm.par.as_ref().expect("a root-parallel read").trees;
        let sim_shares: Option<Vec<u64>> = sims.map(|s| (0..trees).map(|w| share(s, trees, w)).collect());
        let mut taken = 0u64;
        let got = (|| -> Result<&'static str, Value> {
            loop {
                let par = sm.par.as_ref().expect("a root-parallel read");
                if self.exhausted || par.all_exhausted() {
                    self.exhausted = true;
                    return Ok("exhausted");
                }
                let sims_done = sim_shares.as_ref().is_some_and(|s| par.last.iter().zip(s).all(|(r, s)| r.exhausted || r.begun >= *s));
                if cells.is_some_and(|c| self.spent >= c) || sims_done {
                    return Ok("budget");
                }
                if ms.is_some_and(|t| started.elapsed().as_secs_f64() * 1e3 >= t) {
                    return Ok("slice");
                }
                if steps.is_some_and(|s| taken >= s) {
                    return Ok("steps");
                }
                if self.root_decided() {
                    self.decided = true;
                    self.exhausted = true;
                    return Ok("decided");
                }
                // The round: up to `oracleEvery` batches a tree where the oracle runs on that
                // schedule; until the oracle is due on its clock; else the whole slice.
                let mut round_steps: Option<u64> = None;
                let mut round_ms: Option<f64> = ms.map(|t| (t - started.elapsed().as_secs_f64() * 1e3).max(0.0));
                if self.oracle.is_some() {
                    let now = sm.started.elapsed().as_secs_f64() * 1e3;
                    let run_async = sm.async_orc.is_some();
                    if run_async {
                        // Between rounds the trees hold nothing but their kept batches, which
                        // `sm_remap_par` lands: an answer in is installed, and a job sent where
                        // the helper is idle and the oracle due.
                        self.sm_async_turn(reg, sm, 0, true, &mut |_, _| Ok(()))?;
                    }
                    match sm.oracle_clock {
                        Some(clock) if now >= clock.free_ms => {
                            if !run_async && sm.oracle_due(true) {
                                self.sm_oracle_par(reg, encoder, sm)?;
                            }
                            let since = sm.last_oracle.map_or(clock.every_ms, |l| now - l);
                            let wait = (clock.every_ms - since).max(1.0);
                            round_ms = Some(round_ms.map_or(wait, |r| r.min(wait)));
                        }
                        _ => {
                            if !run_async && sm.oracle_due(true) {
                                self.sm_oracle_par(reg, encoder, sm)?;
                            }
                            round_steps = Some(sm.oracle_every);
                        }
                    }
                }
                if let Some(s) = steps {
                    let left = s - taken;
                    round_steps = Some(round_steps.map_or(left, |r| r.min(left)));
                }
                let left_cells = cells.map(|c| c.saturating_sub(self.spent));
                let par = sm.par.as_mut().expect("a root-parallel read");
                let limits: Vec<Limits> = (0..trees)
                    .map(|w| {
                        let mine = left_cells.map(|left| par.last[w].tally.spent + share(left, trees, w));
                        (mine, sim_shares.as_ref().map(|s| s[w]), round_ms, round_steps)
                    })
                    .collect();
                let clock = Instant::now();
                let mut par = sm.par.take().expect("a root-parallel read");
                let ran = par.call(self, reg, &|w, worker, encoder| worker.read.sm_run(reg, encoder, &mut worker.sm, limits[w]));
                par.rounds += 1;
                par.round_us += clock.elapsed().as_secs_f64() * 1e6;
                sm.par = Some(par);
                ran?;
                taken += round_steps.unwrap_or(0);
            }
        })();
        let mut par = sm.par.take().expect("a root-parallel read");
        let landed = par.land(self, reg);
        sm.par = Some(par);
        let why = got?;
        landed?;
        self.sm_async_end(reg, sm)?;
        self.sm_sync(sm);
        self.elapsed += started.elapsed();
        Ok(why)
    }

    /// The swap oracle between rounds, as one tree's runs before a batch: the merged root
    /// solved, the outside actions probed, and a widening sent to the trees.
    fn sm_oracle_par(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, sm: &mut Sm) -> Result<(), Value> {
        let clock = Instant::now();
        self.sm_sync(sm);
        let (own, other) = (self.root.own.clone(), self.root.other.clone());
        self.probe(reg, encoder)?;
        let widened = self.widen(reg, encoder)?;
        if widened {
            self.sm_remap(reg, sm, &own, &other)?;
        }
        sm.phases.oracle += clock.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{Encoded, Widths};
    use crate::shm::Shared;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn a_budget_splits_into_shares_that_sum_to_it() {
        assert_eq!((0..4).map(|w| share(10, 4, w)).collect::<Vec<_>>(), [3, 3, 2, 2]);
        assert_eq!((0..3).map(|w| share(8000, 3, w)).collect::<Vec<_>>(), [2667, 2667, 2666]);
        for (total, trees) in [(0u64, 5usize), (1, 16), (8000, 6), (12345, 7)] {
            assert_eq!((0..trees).map(|w| share(total, trees, w)).sum::<u64>(), total);
        }
        assert_eq!(trees_of(&json!({})), Ok(1));
        assert_eq!(trees_of(&json!({ "trees": 4 })), Ok(4));
        for bad in [json!(0), json!(17), json!("4"), json!(-1)] {
            assert!(trees_of(&json!({ "trees": bad })).is_err(), "{bad}");
        }
    }

    /// The merge: four trees' values of one cell at their visits' weighted mean, a cell one tree
    /// visited at its own value to the bit, a cell no tree visited absent (the root keeps its own
    /// price), and a cell refused by one tree and read by another not refused. The control: an
    /// unweighted mean is another number.
    #[test]
    fn the_merge_weighs_each_trees_value_by_its_visits() {
        let a: Vec<RootCell> = vec![((0, 0, 0), 3, 0.25), ((0, 1, 1), 7, 0.1 + 0.2)];
        let b: Vec<RootCell> = vec![((0, 0, 0), 1, 0.75), ((1, 0, 2), 2, 0.5)];
        let c: Vec<RootCell> = vec![((0, 0, 0), 4, 0.5)];
        let d: Vec<RootCell> = vec![((0, 0, 0), 2, 1.0)];
        let refused = [vec![(1, 0, 2)], vec![(0, 2, 2)], vec![], vec![(0, 2, 2)]];
        let lists: Vec<(&[RootCell], &[(usize, usize, usize)])> =
            [&a, &b, &c, &d].iter().zip(&refused).map(|(cells, r)| (&cells[..], &r[..])).collect();
        let (read, refused) = merge_cells(&lists);
        let want = (3.0 * 0.25 + 1.0 * 0.75 + 4.0 * 0.5 + 2.0 * 1.0) / 10.0;
        assert_eq!(read[&(0, 0, 0)], want);
        assert_ne!(read[&(0, 0, 0)], (0.25 + 0.75 + 0.5 + 1.0) / 4.0, "the control: an unweighted mean");
        assert_eq!(read[&(0, 1, 1)].to_bits(), (0.1f64 + 0.2).to_bits(), "one tree's value as it is");
        assert_eq!(read[&(1, 0, 2)], 0.5);
        assert_eq!(read.len(), 3, "a cell no tree visited is not merged: {read:?}");
        assert_eq!(refused.into_iter().collect::<Vec<_>>(), vec![(0, 2, 2)], "refused by some, read by none");
    }

    /// Lane w is the same thread at every call, and no two lanes share one.
    #[test]
    fn a_lane_is_one_thread_for_good() {
        let first = gather(4, &|_| std::thread::current().id());
        let again = gather(4, &|_| std::thread::current().id());
        assert_eq!(first, again);
        let mut seen = first.clone();
        seen.sort_by_key(|t| format!("{t:?}"));
        seen.dedup();
        assert_eq!(seen.len(), 4);
        assert!(!first.contains(&std::thread::current().id()));
        // A lane is marked: it starts no map on the cell pool.
        assert!(gather(4, &|_| crate::par::in_map()).into_iter().all(|m| m));
    }

    const CAP: usize = 1 << 20;

    /// A stand-in leaf server: one thread a connection, a row's value its `field` array's first
    /// number, read out of the block the request names (attached by name, as the inference
    /// server attaches one) and written where the request says.
    fn stub_server() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
        let address = listener.local_addr().expect("an address").to_string();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                std::thread::spawn(move || serve(stream));
            }
        });
        address
    }

    fn serve(stream: TcpStream) {
        let mut reader = BufReader::new(stream.try_clone().expect("a stream"));
        let mut writer = stream;
        let mut blocks: HashMap<String, Shared> = HashMap::new();
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                return;
            }
            let req: Value = serde_json::from_str(line.trim()).expect("a request");
            let name = req["shm"].as_str().expect("a block").to_string();
            let rows = req["rows"].as_u64().expect("rows") as usize;
            let out = req["result_offset"].as_u64().expect("an offset") as usize;
            let field = req["layout"].as_array().expect("a layout").iter().find(|l| l["name"] == "field").expect("field").clone();
            let (at, bytes) = (field["offset"].as_u64().unwrap() as usize, field["nbytes"].as_u64().unwrap() as usize);
            let block = blocks.entry(name.clone()).or_insert_with(|| Shared::attach(&name, CAP).expect("the named block"));
            let per = bytes / rows.max(1);
            for r in 0..rows {
                let mut four = [0u8; 4];
                block.read_at(at + r * per, &mut four).expect("in the block");
                let v = f32::from_le_bytes(four) as f64;
                block.write_at(out + r * 8, &v.to_le_bytes()).expect("in the block");
            }
            writer.write_all(b"{\"ok\":true}\n").expect("a reply");
        }
    }

    /// Four lanes ask one server at once, each through its own block (`served::own_block_json`)
    /// on its own connections, plain and pipelined requests interleaved: every answer is the
    /// lane's own rows, the blocks are four and none is the caller's, and a lane keeps its block
    /// from one call to the next. The control: the lanes' rows differ, so an answer read from
    /// another lane's rows would fail the check.
    #[test]
    fn lanes_ask_one_server_at_once_through_blocks_of_their_own() {
        let address = stub_server();
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let given = Shared::create(&format!("pokeuraou_rptest_{}_{stamp:x}", std::process::id()), CAP).expect("a block");
        let base = json!({ "address": address, "model": "m", "shm": given.name(), "bytes": CAP, "batch": 32 });
        let widths = Widths { mon: 3, side: 2, field: 5, mons_per_side: 2 };
        let encoded = |w: usize, it: usize, n: usize| {
            let mut e = Encoded::zeroed(n, &widths);
            for r in 0..n {
                e.field[r * widths.field] = (w * 100_000 + it * 100 + r) as f32;
            }
            e
        };
        let lent = Lent(&base);
        let names = gather(4, &|w| {
            let own = crate::served::own_block_json(lent.get()).expect("a block of its own");
            let server = crate::served::Server::from_json(&own).expect("a server");
            for it in 0..60 {
                let (n, p) = (1 + (it * 7 + w) % 45, 1 + (it * 3 + w) % 20);
                let (plain, piped) = (encoded(w, it, n), encoded(w + 10, it, p));
                let mut stats = crate::served::Stats::default();
                let flying = crate::served::begin_pipe(&server, &widths, &[&piped], &[p], &mut stats).ok().expect("piped").expect("rows");
                let batch = crate::served::begin(&server, &widths, &[&plain], &[n], &mut stats).ok().expect("sent");
                let values = crate::served::finish(&server, batch, &mut stats).ok().expect("answered");
                let late = crate::served::finish_pipe(&server, flying, &mut stats).ok().expect("answered");
                for (r, v) in values.iter().enumerate() {
                    assert_eq!(*v, (w * 100_000 + it * 100 + r) as f64, "lane {w} plain row {r}");
                }
                for (r, v) in late.iter().enumerate() {
                    assert_eq!(*v, ((w + 10) * 100_000 + it * 100 + r) as f64, "lane {w} piped row {r}");
                }
            }
            let again = crate::served::own_block_json(lent.get()).expect("the same block");
            assert_eq!(own["shm"], again["shm"]);
            (own["shm"].as_str().unwrap().to_string(), crate::served::own_block_names())
        });
        let mut blocks: Vec<&String> = names.iter().map(|(n, _)| n).collect();
        blocks.sort();
        blocks.dedup();
        assert_eq!(blocks.len(), 4, "{names:?}");
        assert!(names.iter().all(|(n, kept)| n != given.name() && kept.contains(n)));
    }

    fn reg() -> Reg {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/regulations/gen9championsvgc2026regmd.json");
        Reg::load(path).expect("the committed M-D regulation dump")
    }

    fn mon(slot: usize, species: &str, active: Option<usize>) -> Value {
        json!({
            "slot": slot, "species": species, "types": ["water"], "ability": "intimidate",
            "item": "sitrusberry", "nature": "Adamant", "hp": 150, "maxhp": 150, "level": 50,
            "moves": [{ "id": "protect", "pp": 16, "maxpp": 16 }], "status": null, "activeIndex": active,
        })
    }

    fn position() -> Position {
        let side = |id: &str, pokemon: Vec<Value>| {
            json!({ "id": id, "active": [0, 1], "pokemon": pokemon, "sideConditions": [],
                    "slotConditions": [[], []], "megaUsed": false, "megaCapableSlots": [] })
        };
        let party = || vec![mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None)];
        Position::from_json(&json!({ "format": "f", "turn": 3, "sides": [side("p1", party()), side("p2", party())], "field": {} }))
    }

    fn menu(codes: &[&str]) -> Vec<SideAct> {
        let lists: Vec<Value> = codes.iter().map(|c| json!([["m", 0, 0, c, null, false], ["p", 1]])).collect();
        read_codes(&Value::Array(lists), "menu").expect("a menu")
    }

    /// A widening sent to four trees: each lands, remaps its root and takes the root's new
    /// menus, so every tree's root is the read's (widths and actions, in the read's order), and
    /// the trees are let go with the read (none left on its lane). The control: before the
    /// widening the trees' roots and menus were the old ones.
    #[test]
    fn a_widening_reaches_every_tree_with_the_same_actions() {
        let reg = reg();
        let server = json!({ "address": "127.0.0.1:1", "model": "m", "shm": "never-asked", "bytes": 4096 });
        let (own, other) = (menu(&["a1", "a2"]), menu(&["b1", "b2", "b3"]));
        let comps = vec![position(), position()];
        let prices = vec![vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6], vec![0.6, 0.5, 0.4, 0.3, 0.2, 0.1]];
        let root = Root {
            side: 0,
            own: own.clone(),
            other: other.clone(),
            comps,
            w: vec![0.5, 0.5],
            prices,
            eq: Eq { value: 0.0, x: Vec::new(), ys: Vec::new(), row_loss: Vec::new(), col_loss: Vec::new() },
            children: BTreeMap::new(),
            refused: BTreeSet::new(),
            solves: 0,
            avail: None,
            world_cols: None,
            world_menus: None,
        };
        let mut read = bare_read(root, json!({}), json!({ "server": server }), server.clone());
        assert!(read.root.solve());
        attach(&mut read, &json!({ "sm": { "batch": 4, "seed": 7, "trees": 4, "maxNodes": 4000, "prior": "q" } })).expect("attached");
        let mut sm = read.sm.take().expect("M-SM");
        let par = sm.par.as_ref().expect("four trees");
        assert_eq!(par.trees, 4);
        assert!(par.dims().iter().all(|d| *d == [[2, 3], [2, 3]]), "{:?}", par.dims());
        // The widening: a row in between and a column dropped, as the oracle's swap leaves them.
        let (was_own, was_other) = (read.root.own.clone(), read.root.other.clone());
        read.root.own = menu(&["a1", "a3", "a2"]);
        read.root.other = menu(&["b3", "b1"]);
        read.root.prices = vec![vec![0.9; 6], vec![0.8; 6]];
        read.sm_remap(&reg, &mut sm, &was_own, &was_other).expect("remapped");
        let par = sm.par.as_ref().expect("four trees");
        assert!(par.dims().iter().all(|d| *d == [[3, 2], [3, 2]]), "{:?}", par.dims());
        let want = [read.root.own.iter().map(choice).collect::<Vec<_>>(), read.root.other.iter().map(choice).collect::<Vec<_>>()];
        assert_ne!(want[0], was_own.iter().map(choice).collect::<Vec<_>>(), "the control: the menus moved");
        for r in &par.last {
            assert_eq!(r.choices, want);
        }
        let key = par.key;
        assert_eq!(sm.tree.root().width, [3, 2], "the read's own root follows too");
        drop(sm);
        let left = gather(4, &|_| TREES.with(|t| t.borrow().contains_key(&key)));
        assert!(left.iter().all(|kept| !kept), "a tree outlived its read");
    }
}
