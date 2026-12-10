//! Lanes (`"lanes": L`, 1 to `MAX_LANES`; 0, none, by default): up to `L` batches of the one
//! tree in flight at once (`smnode::Tree::lanes_step`).
//!
//! The read's thread keeps the tree and does only the tree's work: the descents, the cells made
//! of their turns (the children interned) and the backups. Each batch's other work -- its cells'
//! turns with their mid-turn and post-faint replacements, its new leaves' encodings and their
//! request, its expansions' pools, request and ranking -- is done on a *lane*: a thread of its
//! own (`sm-lane-i`, one per lane for the process, as the root-parallel trees' are), holding a
//! copy of the read (`rootpar::worker_read`: the root's positions its own, its own shared blocks
//! and connections, its own counters) with M-SM attached for its environment (`Real`). So `L`
//! batches' turns, encodings and server requests run at once while the one tree grows deeper.
//!
//! **Positions between threads.** A position holds `Rc`s. The read's thread sends a lane its
//! cells' positions and its expansions' as `Position::sendable` copies (made by reading the
//! tree's, no count touched), and a lane answers its children the same way; each keeps its own
//! original, so no `Rc` is ever shared by two threads (`Parcel`). The read's thread then shares
//! each child's unchanged parts with its parent (`Env::adopt`), as `close` does on one thread.
//!
//! **The root's menus.** A root cell's turn is read on the lane's copy of the root; a widening
//! or a grown menu (`sm_remap`) is sent to every lane (`Job::Root`) with no batch in flight (the
//! lanes are drained first), so a lane reads the root the read's thread does.
//!
//! **Counts.** A lane's answer carries what its read's counters, phases, turns and checks moved
//! since its last answer; the read's thread adds them to its own (`Acc`), so the snapshot's
//! counts are the read's as one thread would count them, and `phaseUs` the lanes' time summed.
//! `sm.lanes`, `laneBatches`, `laneEmpty`, `laneWaitMs` (the read's thread waiting on answers)
//! and `laneBusyMs` (the lanes' jobs) are written only with lanes on.
//!
//! **Determinism.** The answers are read in the order their requests went out (`smnode::
//! lanes.rs`), so on counted work a read with lanes is the same tree to the bit on every run.
//! With lanes the read is another tree than without (its batches select before the ones in
//! flight land); `"lanes": 0` takes the old roads untouched.
//!
//! **A fault** (a lane's, the server's): the answers still out are read off and dropped, the
//! batches in flight let go (`Tree::lanes_abandon`), and the fault is the read's.

use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Mutex};

/// The most lanes a read runs.
pub(super) const MAX_LANES: usize = 8;

/// The `lanes` setting of `smStart`'s `sm`: 0 (the default, none) to `MAX_LANES`.
pub(super) fn lanes_of(value: &Value) -> Result<usize, String> {
    match value.get("lanes").filter(|v| !v.is_null()) {
        None => Ok(0),
        Some(v) => match v.as_u64() {
            Some(n) if n as usize <= MAX_LANES => Ok(n as usize),
            _ => Err(format!("sm's lanes is 0 to {MAX_LANES}, not {v}")),
        },
    }
}

/// A value moved to another thread although it holds `Rc`s. Sound because of what is put in
/// one: every position in it was made by `Position::sendable` on the sending thread (a graph
/// that shares no `Rc` with anything) and the sender keeps no reference into it, so the
/// receiving thread is the only one that ever touches its counts. A job's read pointer
/// (`Job::Open`) is read only while the read's thread waits for the answer.
struct Parcel<T>(T);

// SAFETY: see the type's documentation.
unsafe impl<T> Send for Parcel<T> {}

/// The regulation a job borrows: the port's, which lives for the process (as the async
/// oracle's, `asyncorc.rs`).
#[derive(Clone, Copy)]
struct RegPtr(*const Reg);

/// A cell's turn as a lane reads it.
struct LaneAsk {
    /// Its node's position (None: a root cell, read on the lane's copy of the root).
    state: Option<Position>,
    /// A child's two actions (its menu's row and column; None: a root cell's (a, b)).
    pair: Option<(SideAct, SideAct)>,
    depth: usize,
    k: usize,
    a: usize,
    b: usize,
}

/// What a lane is asked.
enum Job {
    /// A read's copy made on the lane (`main` lent while the read's thread waits).
    Open { key: u64, main: *const Read, settings: Value, done: mpsc::Sender<Result<(), Value>> },
    /// The root's menus as the read's thread holds them now.
    Root {
        key: u64,
        own: Vec<SideAct>,
        other: Vec<SideAct>,
        avail: Option<Vec<Vec<bool>>>,
        world_cols: Option<Vec<Vec<usize>>>,
        world_menus: Option<Vec<Vec<SideAct>>>,
    },
    /// A batch's stage 1: its cells' turns, its expansions begun.
    Turns { key: u64, reg: RegPtr, asks: Vec<LaneAsk>, exps: Vec<Position>, exp_leaves: Vec<f64>, reply: mpsc::Sender<Parcel<Answer>> },
    /// A batch's stage 2: its new leaves (`extra`'s, then stage 1's children by ordinal) and
    /// its expansions finished.
    Eval { key: u64, reg: RegPtr, extra: Vec<Position>, fresh: Vec<usize>, reply: mpsc::Sender<Parcel<Answer>> },
    /// The read is over: its copy let go.
    Close { key: u64 },
}

type TurnsGot = Vec<(smnode::Branches<Position>, bool)>;
type EvalGot = (Vec<f64>, Vec<Option<Expansion<Menu>>>);

/// A lane's answer and what its counters moved.
struct Answer {
    got: Result<Got, Value>,
    moved: Moved,
    busy_us: f64,
}

enum Got {
    Turns(TurnsGot),
    Eval(EvalGot),
}

/// A lane read's counters as they stood (`Moved` is two of them).
#[derive(Clone, Default)]
struct Snap {
    tally: rootpar::Tally,
    phases: Phases,
    resolved: u64,
    reveals: u64,
    replace_nodes: u64,
    vp: VpCheck,
}

impl Snap {
    fn of(read: &Read, sm: &Sm) -> Snap {
        Snap {
            tally: rootpar::Tally::of(read),
            phases: sm.phases,
            resolved: sm.resolved_turns,
            reveals: sm.reveals,
            replace_nodes: sm.replace_nodes,
            vp: sm.vp_check,
        }
    }
}

/// What a lane's counters moved over a job (`was` to `now`), and the notes it met.
#[derive(Default)]
struct Moved {
    was: Snap,
    now: Snap,
    notes: Vec<String>,
}

// ---------------------------------------------------------------------------
// The lanes: a thread per lane, alive for the process
// ---------------------------------------------------------------------------

static LANES: Mutex<Vec<mpsc::Sender<Parcel<Job>>>> = Mutex::new(Vec::new());
static NEXT_KEY: AtomicU64 = AtomicU64::new(1);

fn spawn_lane(index: usize) -> mpsc::Sender<Parcel<Job>> {
    let (tx, rx) = mpsc::channel::<Parcel<Job>>();
    std::thread::Builder::new().name(format!("sm-lane-{index}")).spawn(move || serve(rx)).expect("an M-SM lane");
    tx
}

/// Lane `index`'s sender (made on first use).
fn lane(index: usize) -> mpsc::Sender<Parcel<Job>> {
    let mut held = LANES.lock().unwrap_or_else(|e| e.into_inner());
    while held.len() <= index {
        let i = held.len();
        held.push(spawn_lane(i));
    }
    held[index].clone()
}

/// A read's copy on a lane, and the batch it holds between its two stages.
struct LaneWorker {
    read: Read,
    sm: Box<Sm>,
    /// What a root cell's ask points at (its turn reads the lane's copy of the root).
    dummy: Position,
    /// Stage 1's state children, by ordinal, and its expansions and their leaves.
    kept: Vec<Position>,
    exps: Vec<Position>,
    exp_leaves: Vec<f64>,
    early: Option<EarlyVp>,
    last: Snap,
}

impl Drop for LaneWorker {
    fn drop(&mut self) {
        // A vp request begun and never read is read off, so the connection is clean.
        if let (Some(early), Some(vp)) = (self.early.take(), self.sm.vp.as_ref()) {
            let mut stats = early.stats;
            let _ = crate::qmenus::vp_receive(&vp.server, &early.preps, early.pending, &mut stats);
        }
    }
}

fn serve(rx: mpsc::Receiver<Parcel<Job>>) {
    crate::par::mark_lane_thread();
    let mut workers: HashMap<u64, LaneWorker> = HashMap::new();
    while let Ok(Parcel(job)) = rx.recv() {
        match job {
            Job::Open { key, main, settings, done } => {
                // SAFETY: the read's thread waits on `done` while this reads `main`.
                let main = unsafe { &*main };
                let got = catch_unwind(AssertUnwindSafe(|| open(main, &settings)))
                    .unwrap_or_else(|_| Err(json!({ "fault": "an M-SM lane panicked opening its read" })));
                let answer = got.map(|worker| {
                    workers.insert(key, worker);
                });
                let _ = done.send(answer);
            }
            Job::Root { key, own, other, avail, world_cols, world_menus } => {
                if let Some(w) = workers.get_mut(&key) {
                    let root = &mut w.read.root;
                    root.own = own;
                    root.other = other;
                    root.avail = avail;
                    root.world_cols = world_cols;
                    root.world_menus = world_menus;
                }
            }
            Job::Turns { key, reg, asks, exps, exp_leaves, reply } => {
                let answer = job_on(&mut workers, key, reg, |w, reg, encoder| turns(w, reg, encoder, asks, exps, exp_leaves).map(Got::Turns));
                let _ = reply.send(Parcel(answer));
            }
            Job::Eval { key, reg, extra, fresh, reply } => {
                let answer = job_on(&mut workers, key, reg, |w, reg, encoder| eval(w, reg, encoder, extra, fresh).map(Got::Eval));
                let _ = reply.send(Parcel(answer));
            }
            Job::Close { key } => {
                workers.remove(&key);
            }
        }
    }
}

/// A job on read `key`'s lane copy: its answer, what the copy's counters moved, its time. A
/// panic is answered as a fault and the copy let go (its state is not to be trusted).
fn job_on(
    workers: &mut HashMap<u64, LaneWorker>,
    key: u64,
    reg: RegPtr,
    body: impl FnOnce(&mut LaneWorker, &Reg, &crate::encode::Encoder) -> Result<Got, Value>,
) -> Answer {
    let clock = Instant::now();
    let Some(w) = workers.get_mut(&key) else {
        return Answer { got: Err(json!({ "fault": "an M-SM lane's read is gone" })), moved: Moved::default(), busy_us: 0.0 };
    };
    // SAFETY: the port's regulation lives for the process (the type's docs).
    let reg = unsafe { &*reg.0 };
    let got = catch_unwind(AssertUnwindSafe(|| {
        let own = crate::encode::ThreadEncoder::of(reg);
        body(w, reg, own.get())
    }));
    match got {
        Ok(got) => {
            let now = Snap::of(&w.read, &w.sm);
            let was = std::mem::replace(&mut w.last, now.clone());
            let notes = std::mem::take(&mut w.read.notes).into_iter().collect();
            Answer { got, moved: Moved { was, now, notes }, busy_us: clock.elapsed().as_secs_f64() * 1e6 }
        }
        Err(_) => {
            workers.remove(&key);
            Answer { got: Err(json!({ "fault": "an M-SM lane panicked" })), moved: Moved::default(), busy_us: 0.0 }
        }
    }
}

/// A read's copy on this lane: `worker_read`'s, with M-SM attached by `settings` (no lanes, no
/// trees, no async oracle; its own vp block) for its environment, on one thread.
fn open(main: &Read, settings: &Value) -> Result<LaneWorker, Value> {
    let fault = |e: String| json!({ "fault": e });
    let mut read = rootpar::worker_read(main).map_err(fault)?;
    let mut own = settings.clone();
    if let Some(map) = own.as_object_mut() {
        for key in ["lanes", "trees", "asyncOracle"] {
            map.remove(key);
        }
    }
    own["maxNodes"] = json!(2);
    if let Some(vp) = settings.get("vpServer").filter(|v| !v.is_null()) {
        own["vpServer"] = crate::served::own_block_json(vp).map_err(fault)?;
    }
    attach(&mut read, &json!({ "sm": own }))?;
    let mut sm = read.sm.take().ok_or_else(|| fault("a lane without its M-SM".into()))?;
    sm.pool = None;
    sm.tree.pool = None;
    sm.worker = true;
    let dummy = read.root.comps[0].clone();
    let last = Snap::of(&read, &sm);
    Ok(LaneWorker { read, sm, dummy, kept: Vec::new(), exps: Vec::new(), exp_leaves: Vec::new(), early: None, last })
}

/// Stage 1 on a lane: the expansions' requests begun (the vp prior's), the cells' turns resolved
/// and their pending replacements finished; the children kept here and answered as sendable
/// copies.
fn turns(
    w: &mut LaneWorker,
    reg: &Reg,
    encoder: &crate::encode::Encoder,
    asks: Vec<LaneAsk>,
    exps: Vec<Position>,
    exp_leaves: Vec<f64>,
) -> Result<TurnsGot, Value> {
    w.kept.clear();
    w.exps = exps;
    w.exp_leaves = exp_leaves;
    if let (Some(early), Some(vp)) = (w.early.take(), w.sm.vp.as_ref()) {
        // Never: stage 2 reads each batch's. Read off so the connection is clean.
        let mut stats = early.stats;
        crate::qmenus::vp_receive(&vp.server, &early.preps, early.pending, &mut stats)?;
    }
    let menus: Vec<Menu> = asks
        .iter()
        .map(|q| match &q.pair {
            Some((row, col)) => Menu::Child { rows: vec![row.clone()], cols: vec![col.clone()] },
            None => Menu::Root,
        })
        .collect();
    let mut leaf = None;
    let (_, mut env) = pipe::split(&mut w.read, reg, encoder, &mut w.sm, None, &mut leaf);
    if !w.exps.is_empty() {
        let refs: Vec<&Position> = w.exps.iter().collect();
        env.expand_early(&refs)?;
    }
    let list: Vec<TurnAsk<'_, Position, Menu>> = asks
        .iter()
        .zip(&menus)
        .map(|(q, menu)| {
            let (a, b) = if q.pair.is_some() { (0, 0) } else { (q.a, q.b) };
            TurnAsk { state: q.state.as_ref().unwrap_or(&w.dummy), menu, depth: q.depth, k: q.k, a, b }
        })
        .collect();
    let got = env.turns(&list)?;
    let mut out: Vec<(smnode::Branches<Position>, bool)> = Vec::with_capacity(got.len());
    let (mut tokens, mut places) = (Vec::new(), Vec::new());
    for (i, turn) in got.into_iter().enumerate() {
        match turn {
            Turn::Ready(branches) => out.push((branches, false)),
            Turn::Pending(token) => {
                out.push((None, true));
                tokens.push(token);
                places.push(i);
            }
        }
    }
    if !tokens.is_empty() {
        let done = env.finish(tokens)?;
        if done.len() != places.len() {
            return Err(json!({ "fault": "the pending turns were answered another count" }));
        }
        for (i, branches) in places.into_iter().zip(done) {
            out[i].0 = branches;
        }
    }
    w.early = env.early.take();
    drop(env);
    drop(list);
    let kept = &mut w.kept;
    Ok(out
        .into_iter()
        .map(|(branches, pending)| {
            let branches = branches.map(|list| {
                list.into_iter()
                    .map(|(p, next)| match next {
                        Next::Done(v) => (p, Next::Done(v)),
                        Next::State(child) => {
                            let copy = child.sendable();
                            kept.push(child);
                            (p, Next::State(copy))
                        }
                    })
                    .collect()
            });
            (branches, pending)
        })
        .collect())
}

/// Stage 2 on a lane: the leaves asked (`extra`, then stage 1's children by ordinal) and the
/// expansions finished; stage 1's batch let go.
fn eval(w: &mut LaneWorker, reg: &Reg, encoder: &crate::encode::Encoder, extra: Vec<Position>, fresh: Vec<usize>) -> Result<EvalGot, Value> {
    if fresh.iter().any(|&i| i >= w.kept.len()) {
        return Err(json!({ "fault": "a lane was asked a leaf of a child it did not make" }));
    }
    let early = w.early.take();
    let mut leaf = None;
    let got = {
        let states: Vec<&Position> = extra.iter().chain(fresh.iter().map(|&i| &w.kept[i])).collect();
        let (_, mut env) = pipe::split(&mut w.read, reg, encoder, &mut w.sm, early, &mut leaf);
        (|| -> Result<EvalGot, Value> {
            let values = if states.is_empty() { Vec::new() } else { env.leaves(&states)? };
            let exps = if w.exps.is_empty() {
                Vec::new()
            } else {
                let refs: Vec<&Position> = w.exps.iter().collect();
                let got = env.expand(&refs)?;
                env.expanded_leaves(&w.exp_leaves);
                got
            };
            Ok((values, exps))
        })()
    };
    w.kept.clear();
    w.exps.clear();
    w.exp_leaves.clear();
    got
}

// ---------------------------------------------------------------------------
// The read's side
// ---------------------------------------------------------------------------

/// What the lanes' answers moved, kept until the read's thread adds it to its own.
#[derive(Default)]
struct Acc {
    moved: Vec<Moved>,
    busy_us: f64,
    jobs: u64,
}

/// A read's lanes: its key on them, its channels and the answers it awaits.
struct Io {
    key: u64,
    txs: Vec<mpsc::Sender<Parcel<Job>>>,
    reply_tx: Vec<mpsc::Sender<Parcel<Answer>>>,
    rx: Vec<mpsc::Receiver<Parcel<Answer>>>,
    /// Jobs out on each lane, their answers unread.
    out: Vec<usize>,
    acc: Acc,
}

/// The lanes of a read, as its thread holds them.
pub(super) struct LaneSet {
    io: Io,
    q: smnode::Lanes,
    /// The lanes' jobs' time summed, and jobs answered.
    pub(super) busy_us: f64,
    pub(super) jobs: u64,
}

impl Drop for LaneSet {
    fn drop(&mut self) {
        for tx in &self.io.txs {
            let _ = tx.send(Parcel(Job::Close { key: self.io.key }));
        }
    }
}

/// `smStart`'s lanes below `read`'s root: each lane's copy made on it while this thread waits.
pub(super) fn open_lanes(read: &Read, settings: &Value, lanes: usize) -> Result<LaneSet, Value> {
    let key = NEXT_KEY.fetch_add(1, Ordering::Relaxed);
    let txs: Vec<_> = (0..lanes).map(lane).collect();
    let (mut reply_tx, mut rx) = (Vec::new(), Vec::new());
    for _ in 0..lanes {
        let (tx, r) = mpsc::channel();
        reply_tx.push(tx);
        rx.push(r);
    }
    // Made before any fault is raised, so the lanes that opened are closed with it.
    let set = LaneSet {
        io: Io { key, txs, reply_tx, rx, out: vec![0; lanes], acc: Acc::default() },
        q: smnode::Lanes::new(lanes),
        busy_us: 0.0,
        jobs: 0,
    };
    let mut waits = Vec::with_capacity(lanes);
    for tx in &set.io.txs {
        let (done, wait) = mpsc::channel();
        let job = Job::Open { key, main: read as *const Read, settings: settings.clone(), done };
        if tx.send(Parcel(job)).is_err() {
            return Err(json!({ "fault": "an M-SM lane is gone" }));
        }
        waits.push(wait);
    }
    let mut fault = None;
    for wait in waits {
        // Every lane answers before this returns: the read is lent until then.
        match wait.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                fault.get_or_insert(e);
            }
            Err(_) => {
                fault.get_or_insert(json!({ "fault": "an M-SM lane is gone" }));
            }
        }
    }
    match fault {
        Some(f) => Err(f),
        None => Ok(set),
    }
}

impl Io {
    fn send(&mut self, lane: usize, job: Job) -> Result<(), Value> {
        self.txs[lane].send(Parcel(job)).map_err(|_| json!({ "fault": "an M-SM lane is gone" }))?;
        self.out[lane] += 1;
        Ok(())
    }

    fn recv(&mut self, lane: usize) -> Result<Got, Value> {
        let Parcel(answer) = self.rx[lane].recv().map_err(|_| json!({ "fault": "an M-SM lane is gone" }))?;
        self.out[lane] -= 1;
        self.acc.moved.push(answer.moved);
        self.acc.busy_us += answer.busy_us;
        self.acc.jobs += 1;
        answer.got
    }

    /// The answers still out read and dropped (what they moved is still counted). A lane
    /// answers every job it is sent (its panics are caught), so this returns.
    fn read_off(&mut self) {
        for lane in 0..self.out.len() {
            while self.out[lane] > 0 {
                let _ = self.recv(lane);
            }
        }
    }
}

/// `Io` with the regulation a job borrows: the tree's `LaneIo`.
struct RealIo<'a> {
    io: &'a mut Io,
    reg: RegPtr,
}

impl smnode::LaneIo<Position, Menu> for RealIo<'_> {
    fn send_turns(&mut self, lane: usize, asks: &[TurnAsk<'_, Position, Menu>], exps: &[&Position], exp_leaves: &[f64]) -> Result<(), Value> {
        let mut list = Vec::with_capacity(asks.len());
        for q in asks {
            list.push(match q.menu {
                Menu::Root => LaneAsk { state: None, pair: None, depth: q.depth, k: q.k, a: q.a, b: q.b },
                Menu::Child { rows, cols } => LaneAsk {
                    state: Some(q.state.sendable()),
                    pair: Some((rows[q.a].clone(), cols[q.b].clone())),
                    depth: q.depth,
                    k: q.k,
                    a: q.a,
                    b: q.b,
                },
                Menu::Replace { .. } => return Err(json!({ "fault": "a replacement node's cell on a lane (lanes run without information sets)" })),
            });
        }
        let exps = exps.iter().map(|p| p.sendable()).collect();
        let job = Job::Turns { key: self.io.key, reg: self.reg, asks: list, exps, exp_leaves: exp_leaves.to_vec(), reply: self.io.reply_tx[lane].clone() };
        self.io.send(lane, job)
    }

    fn recv_turns(&mut self, lane: usize) -> Result<TurnsGot, Value> {
        match self.io.recv(lane)? {
            Got::Turns(got) => Ok(got),
            Got::Eval(_) => Err(json!({ "fault": "a lane answered a batch's leaves for its turns" })),
        }
    }

    fn send_eval(&mut self, lane: usize, extra: &[&Position], fresh: &[usize]) -> Result<(), Value> {
        let extra = extra.iter().map(|p| p.sendable()).collect();
        let job = Job::Eval { key: self.io.key, reg: self.reg, extra, fresh: fresh.to_vec(), reply: self.io.reply_tx[lane].clone() };
        self.io.send(lane, job)
    }

    fn recv_eval(&mut self, lane: usize) -> Result<EvalGot, Value> {
        match self.io.recv(lane)? {
            Got::Eval(got) => Ok(got),
            Got::Turns(_) => Err(json!({ "fault": "a lane answered a batch's turns for its leaves" })),
        }
    }
}

impl LaneSet {
    /// The root's menus sent to every lane (no batch is in flight).
    pub(super) fn root(&mut self, root: &Root) {
        debug_assert_eq!(self.q.in_flight(), 0, "the root's menus moved with a batch in flight");
        for tx in &self.io.txs {
            let job = Job::Root {
                key: self.io.key,
                own: root.own.clone(),
                other: root.other.clone(),
                avail: root.avail.clone(),
                world_cols: root.world_cols.clone(),
                world_menus: root.world_menus.clone(),
            };
            let _ = tx.send(Parcel(job));
        }
    }

    pub(super) fn lanes(&self) -> usize {
        self.q.lanes
    }

    /// A fault: the answers out read off and every batch in flight let go.
    fn abandon<S, M>(&mut self, tree: &mut Tree<S, M>) {
        self.io.read_off();
        tree.lanes_abandon(&mut self.q);
    }
}

impl Read {
    /// What the lanes' answers moved added to the read's counters, phases and notes.
    fn lanes_merge(&mut self, sm: &mut Sm, set: &mut LaneSet) {
        let acc = std::mem::take(&mut set.io.acc);
        for m in acc.moved {
            m.now.tally.add_to(&m.was.tally, self);
            sm.phases.add(&m.now.phases.minus(&m.was.phases));
            sm.resolved_turns += m.now.resolved - m.was.resolved;
            sm.reveals += m.now.reveals - m.was.reveals;
            sm.replace_nodes += m.now.replace_nodes - m.was.replace_nodes;
            sm.vp_check.checked += m.now.vp.checked - m.was.vp.checked;
            sm.vp_check.sum += m.now.vp.sum - m.was.vp.sum;
            sm.vp_check.max = sm.vp_check.max.max(m.now.vp.max);
            self.notes.extend(m.notes);
        }
        set.busy_us += acc.busy_us;
        set.jobs += acc.jobs;
    }

    /// `sm_run` on lanes: the batches until a stop, then every one in flight landed.
    pub(super) fn sm_run_lanes(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        sm: &mut Sm,
        limits: (Option<u64>, Option<u64>, Option<f64>, Option<u64>),
    ) -> Result<&'static str, Value> {
        let started = Instant::now();
        let mut set = sm.lanes.take().expect("a read on lanes");
        let regp = RegPtr(reg as *const Reg);
        let got = self
            .sm_lanes_loop(reg, encoder, sm, &mut set, regp, limits, started)
            .and_then(|why| self.sm_lanes_drain(reg, encoder, sm, &mut set, regp).map(|()| why));
        if got.is_err() {
            set.abandon(&mut sm.tree);
        }
        self.lanes_merge(sm, &mut set);
        sm.lanes = Some(set);
        // Nothing in flight now: an answer in is installed before the slice's LP (a widening's
        // menus go to the lanes in `sm_remap`).
        let got = got.and_then(|why| self.sm_async_end(reg, sm).map(|()| why));
        self.sm_sync(sm);
        self.elapsed += started.elapsed();
        got
    }

    /// Every batch in flight landed.
    fn sm_lanes_drain(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, sm: &mut Sm, set: &mut LaneSet, regp: RegPtr) -> Result<(), Value> {
        if set.q.in_flight() == 0 {
            return Ok(());
        }
        let mut leaf = None;
        let landed = {
            let (tree, mut env) = pipe::split(self, reg, encoder, sm, None, &mut leaf);
            let mut io = RealIo { io: &mut set.io, reg: regp };
            tree.lanes_drain(&mut env, &mut io, &mut set.q)
        };
        self.lanes_merge(sm, set);
        for busy in landed? {
            self.sm_idle(sm, busy);
        }
        Ok(())
    }

    /// The lanes' steps until a stop: why it stopped, batches still in flight.
    #[allow(clippy::too_many_arguments)]
    fn sm_lanes_loop(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        sm: &mut Sm,
        set: &mut LaneSet,
        regp: RegPtr,
        limits: (Option<u64>, Option<u64>, Option<f64>, Option<u64>),
        started: Instant,
    ) -> Result<&'static str, Value> {
        let (cells, sims, ms, steps) = limits;
        let mut taken = 0u64;
        loop {
            self.lanes_merge(sm, set);
            if self.exhausted {
                return Ok("exhausted");
            }
            if cells.is_some_and(|c| self.spent >= c) || sims.is_some_and(|s| sm.tree.counts.sims + set.q.sims() >= s) {
                return Ok("budget");
            }
            if ms.is_some_and(|t| started.elapsed().as_secs_f64() * 1e3 >= t) {
                return Ok("slice");
            }
            let sends = set.q.sends_next();
            if sends && steps.is_some_and(|s| taken >= s) {
                return Ok("steps");
            }
            if self.root_decided() {
                self.decided = true;
                self.exhausted = true;
                return Ok("decided");
            }
            if sends {
                // A batch is begun: the oracle runs where one batch at a time would run it.
                let begun = sm.tree.counts.batches + set.q.in_flight() as u64;
                if sm.async_orc.is_some() {
                    let mut moved = false;
                    self.sm_async_turn(reg, sm, begun, false, &mut |read, sm| {
                        // A widening installed: every batch in flight landed on the cells it
                        // descended first.
                        read.sm_lanes_drain(reg, encoder, sm, set, regp)?;
                        moved = true;
                        Ok(())
                    })?;
                    if moved {
                        set.root(&self.root);
                    }
                } else if self.oracle.is_some() && sm.oracle_due(begun % sm.oracle_every == 0) {
                    let clock = Instant::now();
                    self.sm_sync(sm);
                    let (own, other) = (self.root.own.clone(), self.root.other.clone());
                    self.probe(reg, encoder)?;
                    let widened = self.widen(reg, encoder)?;
                    if widened {
                        self.sm_lanes_drain(reg, encoder, sm, set, regp)?;
                        self.sm_remap(reg, sm, &own, &other)?;
                        set.root(&self.root);
                    }
                    sm.phases.oracle += clock.elapsed().as_secs_f64() * 1e6;
                }
                taken += 1;
                self.steps += 1;
            }
            let mut leaf = None;
            let landed = {
                let (tree, mut env) = pipe::split(self, reg, encoder, sm, None, &mut leaf);
                let mut io = RealIo { io: &mut set.io, reg: regp };
                tree.lanes_step(&mut env, &mut io, &mut set.q)
            };
            if let Some(busy) = landed? {
                self.sm_idle(sm, busy);
            }
        }
    }
}

impl Phases {
    /// What moved from `was` to `self` (a lane's phases over a job).
    fn minus(&self, was: &Phases) -> Phases {
        Phases {
            encode: self.encode - was.encode,
            leaf_wait: self.leaf_wait - was.leaf_wait,
            replace_wait: self.replace_wait - was.replace_wait,
            q_wait: self.q_wait - was.q_wait,
            solve: self.solve - was.solve,
            oracle: self.oracle - was.oracle,
            resolve: self.resolve - was.resolve,
            resume: self.resume - was.resume,
            resume_wait: self.resume_wait - was.resume_wait,
            resume_requests: self.resume_requests - was.resume_requests,
            q_prep: self.q_prep - was.q_prep,
            q_rank: self.q_rank - was.q_rank,
        }
    }
}
