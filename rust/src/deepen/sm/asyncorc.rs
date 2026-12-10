//! The swap oracle on a helper thread (`"asyncOracle": true`; off by default).
//!
//! One tree's read runs the swap oracle every `oracleEvery` batches on its own thread: the root's
//! LP on the tree's cells, `probe` (the outside actions filled against the other side's support,
//! a server request or two) and `widen`, while the tree waits. Here the read's thread sends the
//! root (its menus, its prices with the tree's cells written in, its LP's last answer, its
//! resolved and refused cells) and a copy of the oracle's state to a helper thread and goes on
//! with its batches. The helper solves the LP, probes and widens on its own copy of the root
//! (the completions parsed from their JSON, its own shared block and connections), and answers
//! the root it ends with. Before each batch the read's thread looks for the answer without
//! waiting (`try_recv`) and installs it: the oracle's state, the counts, and with a widening
//! the root's new menus, prices and LP, the batch in flight landed first and the tree remapped
//! (`sm_remap`), as the oracle on the read's thread does. The next job goes out once the helper
//! is idle and `oracleEvery` batches have begun since the last (on the oracle's clock, when
//! that says so).
//!
//! **A swap the tree overtook.** `widen` swaps out a weightless action with no resolved or
//! refused cell. The tree went on while the helper read, so an action free when the root was
//! sent may hold a resolved cell when the answer comes: the answer then carries the root as it
//! was before the swap too, and the read installs that one (`asyncOracleSwapKept`), the swap
//! taken back from the oracle's state.
//!
//! **A sync in between.** Each `smRun` ends with the root's LP on the tree's cells (`sm_sync`).
//! An answer to a root sent before that sync installs its LP only with a widening (the menus
//! moved); otherwise the read keeps its later LP and takes the oracle's state alone.
//!
//! **Across slices.** A job may be out when an `smRun` ends: it stays out, and the next slice
//! installs it. The helper borrows the regulation the read's thread was given; the port's
//! regulation lives for the process (`node::serve`), and a read whose regulation would go first
//! is let go first (a test waits for the helper with `quiet`).
//!
//! **The oracle's state** stays on the helper between jobs: a job carries the read's copy only
//! where the two may differ (the first job, and after a swap taken back, a dropped answer, a
//! grown menu or a fault), so a job is the root and its cells, not the oracle's known cells.
//!
//! **"wait"** (`"asyncOracle": "wait"`): every job is sent where the read's thread would run the
//! oracle and waited for at once. The same root, the same oracle state and the same fills, on
//! another thread: the same tree to the bit as the oracle on the read's thread (the positive
//! control of the helper's road, on counted work too).
//!
//! **The helper** is one thread for the process (`sm-oracle`), as root-parallel M-SM's lanes
//! are: a block the server attached stays attached, so a thread a read would leave one block
//! per read behind on the server. A read opens a session on it (its root's copy) and closes it
//! when it is let go (`Drop`); a job still out then finishes and its answer is dropped. The
//! helper starts no map on the cell pool (`par::mark_lane_thread`: the read's thread may be in
//! one), so its fills are on one thread. A job's fault is answered (and raised by the read as
//! the oracle's fault would be); a panic is caught and answered as a fault.

use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};

/// How the read uses the helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Sent and read on without waiting.
    Async,
    /// Sent and waited for at once (the oracle on the read's thread, to the bit).
    Wait,
}

/// The `asyncOracle` setting of `smStart`'s `sm`: false (the default), true or "wait".
pub(super) fn mode_of(value: &Value) -> Result<Option<Mode>, String> {
    match value.get("asyncOracle").filter(|v| !v.is_null()) {
        None | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(Mode::Async)),
        Some(Value::String(s)) if s == "wait" => Ok(Some(Mode::Wait)),
        Some(v) => Err(format!("sm's asyncOracle is true, false or \"wait\", not {v}")),
    }
}

/// The root as a job reads it and as its answer leaves it.
pub(super) struct RootState {
    own: Vec<SideAct>,
    other: Vec<SideAct>,
    prices: Vec<Vec<f64>>,
    eq: Eq,
    children: Vec<(usize, usize, usize)>,
    refused: Vec<(usize, usize, usize)>,
}

impl RootState {
    fn of(root: &Root) -> RootState {
        RootState {
            own: root.own.clone(),
            other: root.other.clone(),
            prices: root.prices.clone(),
            eq: root.eq.clone(),
            children: root.children.keys().copied().collect(),
            refused: root.refused.iter().copied().collect(),
        }
    }

    /// Into `root` (its cells' children as `sm_sync` leaves them: empty).
    fn put(self, root: &mut Root) {
        root.own = self.own;
        root.other = self.other;
        root.prices = self.prices;
        root.eq = self.eq;
        root.children = self.children.into_iter().map(|c| (c, Vec::new())).collect();
        root.refused = self.refused.into_iter().collect();
    }
}

/// The regulation a job borrows (see the module's docs).
struct RegPtr(*const Reg);

// SAFETY: `Reg` is read-only and shared across threads elsewhere (the lanes); the pointer is
// read only while the job runs, and the regulation outlives the job (the module's docs).
unsafe impl Send for RegPtr {}

/// A session's root: the read's base request (its position written out), side, weights and
/// completions (written out).
struct Init {
    base: Value,
    side: usize,
    w: Vec<f64>,
    comps: Vec<Value>,
}

struct Job {
    reg: RegPtr,
    root: RootState,
    /// The read's oracle state, or None: the one the session answered last (the same).
    oracle: Option<Oracle>,
    reply: mpsc::Sender<Result<Reply, Value>>,
}

/// A job's answer: the root it ends with (and, after a swap, the root before it and the action
/// swapped out), the oracle's state, and what its fills counted.
pub(super) struct Reply {
    solved: bool,
    widened: bool,
    root: RootState,
    pre: Option<RootState>,
    gone: Option<(usize, String)>,
    oracle: Oracle,
    solves: u64,
    spent: u64,
    fills: u64,
    leaf_requests: u64,
    wait_us: f64,
    notes: Vec<String>,
    us: f64,
}

enum Msg {
    Open(u64, Box<Init>),
    Job(u64, Box<Job>),
    Close(u64),
    /// Answered once everything sent before it is done (`quiet`).
    #[cfg(test)]
    Ping(mpsc::Sender<()>),
}

static HELPER: Mutex<Option<mpsc::Sender<Msg>>> = Mutex::new(None);
static NEXT_KEY: AtomicU64 = AtomicU64::new(1);
/// Sessions open on the helper, and jobs it answered: the tests' leak check and positive control.
pub(super) static SESSIONS: AtomicUsize = AtomicUsize::new(0);
pub(super) static JOBS: AtomicU64 = AtomicU64::new(0);

fn spawn() -> mpsc::Sender<Msg> {
    let (tx, rx) = mpsc::channel::<Msg>();
    std::thread::Builder::new().name("sm-oracle".into()).spawn(move || serve(rx)).expect("the oracle's helper thread");
    tx
}

fn post(msg: Msg) {
    let mut helper = HELPER.lock().unwrap_or_else(|e| e.into_inner());
    let tx = helper.get_or_insert_with(spawn);
    if let Err(mpsc::SendError(msg)) = tx.send(msg) {
        // The helper is gone (it catches every job's panic, so it should not be): another.
        let fresh = spawn();
        let _ = fresh.send(msg);
        *helper = Some(fresh);
    }
}

/// Waits until the helper has done everything sent to it so far (its jobs answered, its
/// sessions closed).
#[cfg(test)]
pub(super) fn quiet() {
    let (tx, rx) = mpsc::channel();
    post(Msg::Ping(tx));
    let _ = rx.recv();
}

/// A read's copy of the root on the helper, the position it kept there, and the oracle state
/// it answered last.
struct Session {
    read: Result<Read, String>,
    held: Option<u64>,
    oracle: Option<Oracle>,
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(id) = self.held {
            crate::held::drop_kept(&[id]);
        }
    }
}

fn serve(rx: mpsc::Receiver<Msg>) {
    crate::par::mark_lane_thread();
    let mut sessions: HashMap<u64, Session> = HashMap::new();
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Open(key, init) => {
                if sessions.insert(key, open(*init)).is_none() {
                    SESSIONS.fetch_add(1, Ordering::Relaxed);
                }
            }
            Msg::Job(key, job) => {
                let Job { reg, root, oracle, reply } = *job;
                let got = match sessions.get_mut(&key) {
                    None => Err(json!({ "fault": "the async oracle's session is gone" })),
                    Some(Session { read: Err(e), .. }) => Err(json!({ "fault": format!("the async oracle's root: {e}") })),
                    Some(Session { read: Ok(read), oracle: kept, .. }) => match oracle.or_else(|| kept.take()) {
                        None => Err(json!({ "fault": "the async oracle's session holds no oracle state" })),
                        Some(oracle) => {
                            // SAFETY: the regulation outlives the job (the module's docs).
                            let reg = unsafe { &*reg.0 };
                            let got = catch_unwind(AssertUnwindSafe(|| run(read, reg, root, oracle)))
                                .unwrap_or_else(|_| Err(json!({ "fault": "the async oracle panicked" })));
                            // The state answered is the read's once installed (`AsyncOracle::fresh`).
                            *kept = got.as_ref().ok().map(|reply| reply.oracle.clone());
                            got
                        }
                    },
                };
                JOBS.fetch_add(1, Ordering::Relaxed);
                let _ = reply.send(got);
            }
            Msg::Close(key) => {
                if sessions.remove(&key).is_some() {
                    SESSIONS.fetch_sub(1, Ordering::Relaxed);
                }
            }
            #[cfg(test)]
            Msg::Ping(tx) => {
                let _ = tx.send(());
            }
        }
    }
}

/// A session's read: the root's copy on this thread, the fills' server on this thread's block.
fn open(init: Init) -> Session {
    let Init { mut base, side, w, comps } = init;
    let mut held = None;
    let read = (|| -> Result<Read, String> {
        if !base["server"].is_null() {
            base["server"] = crate::served::own_block_json(&base["server"])?;
        }
        if !base["position"].is_null() {
            let id = crate::held::keep_once(&Position::from_json(&base["position"]));
            held = Some(id);
            base["position"] = json!({ "held": id });
        }
        let root = Root {
            side,
            own: Vec::new(),
            other: Vec::new(),
            comps: comps.iter().map(Position::from_json).collect(),
            w,
            prices: Vec::new(),
            eq: Eq { value: 0.0, x: Vec::new(), ys: Vec::new(), row_loss: Vec::new(), col_loss: Vec::new() },
            children: BTreeMap::new(),
            refused: BTreeSet::new(),
            solves: 0,
            avail: None,
            world_cols: None,
            world_menus: None,
        };
        Ok(rootpar::bare_read(root, base, Value::Null, Value::Null))
    })();
    Session { read, held, oracle: None }
}

/// A job on the helper: the oracle's step as the read's thread runs it (`sm_sync`'s LP,
/// `probe`, `widen`), the root before its swap kept aside.
fn run(read: &mut Read, reg: &Reg, root: RootState, oracle: Oracle) -> Result<Reply, Value> {
    let clock = Instant::now();
    root.put(&mut read.root);
    read.oracle = Some(oracle);
    read.notes.clear();
    let was = (read.spent, read.fills, read.leaf_requests, read.wait_us, read.root.solves);
    let own = crate::encode::ThreadEncoder::of(reg);
    let encoder = own.get();
    let solved = read.root.solve();
    let added = read.probe(reg, encoder).and_then(|()| read.widen_add(reg, encoder));
    let added = match added {
        Ok(added) => added,
        Err(fault) => {
            read.oracle = None;
            return Err(fault);
        }
    };
    let (mut pre, mut gone) = (None, None);
    if let Some((role, key)) = &added {
        let before = RootState::of(&read.root);
        read.swap_out(*role, key);
        read.widen_stall();
        let (was_menu, now_menu) = if *role == 0 { (&before.own, &read.root.own) } else { (&before.other, &read.root.other) };
        if now_menu.len() < was_menu.len() {
            let now: HashSet<String> = now_menu.iter().map(choice).collect();
            gone = was_menu.iter().map(choice).find(|c| !now.contains(c)).map(|c| (*role, c));
        }
        pre = Some(before);
    }
    Ok(Reply {
        solved,
        widened: added.is_some(),
        root: RootState::of(&read.root),
        pre,
        gone,
        oracle: read.oracle.take().expect("an oracle"),
        solves: read.root.solves - was.4,
        spent: read.spent - was.0,
        fills: read.fills - was.1,
        leaf_requests: read.leaf_requests - was.2,
        wait_us: read.wait_us - was.3,
        notes: std::mem::take(&mut read.notes).into_iter().collect(),
        us: clock.elapsed().as_secs_f64() * 1e6,
    })
}

// ---------------------------------------------------------------------------
// The read's side
// ---------------------------------------------------------------------------

/// What the helper did for a read, for its snapshot (`sm.asyncOracle*`).
#[derive(Clone, Copy, Default)]
pub(super) struct Stats {
    /// Jobs answered and installed, the widenings among them, the swaps taken back, and the
    /// answers dropped (the root's menus moved under them).
    pub(super) runs: u64,
    pub(super) widened: u64,
    pub(super) swap_kept: u64,
    pub(super) stale: u64,
    /// The helper's microseconds on the jobs, and from a job's sending to its installing.
    pub(super) helper_us: f64,
    pub(super) latency_us: f64,
    /// The read's thread's microseconds sending jobs, and blocked on an answer.
    pub(super) send_us: f64,
    pub(super) blocked_us: f64,
}

/// A job out: its answer's channel, the menus it read, whether the read synced its root since,
/// and when it went.
struct Out {
    rx: mpsc::Receiver<Result<Reply, Value>>,
    own: Vec<SideAct>,
    other: Vec<SideAct>,
    synced: bool,
    sent: Instant,
}

/// A read's session on the helper.
pub(super) struct AsyncOracle {
    key: u64,
    pub(super) mode: Mode,
    out: Option<Out>,
    /// Whether the session's oracle state is the read's (its last answer installed as it came):
    /// the next job carries none.
    fresh: bool,
    /// The batches begun before which the next job is due (`Mode::Async`).
    next_due: u64,
    pub(super) stats: Stats,
}

impl AsyncOracle {
    /// A session for `read`'s root (its completions and position written out on this thread).
    pub(super) fn open(read: &Read, mode: Mode) -> AsyncOracle {
        let key = NEXT_KEY.fetch_add(1, Ordering::Relaxed);
        let mut base = read.base.clone();
        if !base["position"].is_null() {
            base["position"] = crate::held::json(&read.base["position"]);
        }
        let init = Init { base, side: read.root.side, w: read.root.w.clone(), comps: read.root.comps.iter().map(Position::to_json).collect() };
        post(Msg::Open(key, Box::new(init)));
        AsyncOracle { key, mode, out: None, fresh: false, next_due: 0, stats: Stats::default() }
    }

    /// The read synced its root (`sm_sync`): a job out answers a root older than its LP.
    pub(super) fn synced(&mut self) {
        if let Some(out) = self.out.as_mut() {
            out.synced = true;
        }
    }

    pub(super) fn busy(&self) -> bool {
        self.out.is_some()
    }

    /// The read changed its oracle state itself (a grown menu): the next job carries it.
    pub(super) fn stale_oracle(&mut self) {
        self.fresh = false;
    }
}

impl Drop for AsyncOracle {
    fn drop(&mut self) {
        post(Msg::Close(self.key));
    }
}

/// The menus a widening moved the root from (the caller lands its batch in flight and remaps).
pub(super) type Moved = (Vec<SideAct>, Vec<SideAct>);

fn same_menu(a: &[SideAct], b: &[SideAct]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| choice(x) == choice(y))
}

impl Read {
    /// Whether a job is due before the batch `begun` (the batches begun so far): the helper idle,
    /// and the oracle's schedule (`Mode::Wait`: the read's thread's own, `begun % oracleEvery`;
    /// `Mode::Async`: `oracleEvery` batches since the last job; either on the oracle's clock
    /// where it has one). Root-parallel reads ask at each round (`round`: due on the batches).
    pub(super) fn async_due(&mut self, sm: &mut Sm, begun: u64, round: bool) -> bool {
        let Some(a) = sm.async_orc.as_ref() else { return false };
        if self.oracle.is_none() || a.busy() {
            return false;
        }
        let due = round
            || match a.mode {
                Mode::Wait => begun % sm.oracle_every == 0,
                Mode::Async => begun >= a.next_due,
            };
        let go = sm.oracle_due(due);
        if go {
            let every = sm.oracle_every;
            sm.async_orc.as_mut().expect("the async oracle").next_due = begun + every;
        }
        go
    }

    /// The root (the tree's cells written in) and the oracle's state sent to the helper.
    pub(super) fn async_send(&mut self, reg: &Reg, sm: &mut Sm) {
        let clock = Instant::now();
        self.sm_cells(sm);
        let (tx, rx) = mpsc::channel();
        let a = sm.async_orc.as_mut().expect("the async oracle");
        let oracle = if a.fresh { None } else { Some(self.oracle.clone().expect("an oracle")) };
        // Until the answer is installed as it came, the session's state may not be the read's.
        a.fresh = false;
        let job = Job { reg: RegPtr(reg), root: RootState::of(&self.root), oracle, reply: tx };
        a.out = Some(Out { rx, own: self.root.own.clone(), other: self.root.other.clone(), synced: false, sent: Instant::now() });
        post(Msg::Job(a.key, Box::new(job)));
        a.stats.send_us += clock.elapsed().as_secs_f64() * 1e6;
    }

    /// The helper's answer installed, if it is in (`block`: waited for). A fault the job met is
    /// the read's. Some: the root's menus moved from these.
    pub(super) fn async_take(&mut self, sm: &mut Sm, block: bool) -> Result<Option<Moved>, Value> {
        let Some(a) = sm.async_orc.as_mut() else { return Ok(None) };
        let Some(out) = a.out.take() else { return Ok(None) };
        let got = if block {
            let clock = Instant::now();
            let got = out.rx.recv().ok();
            a.stats.blocked_us += clock.elapsed().as_secs_f64() * 1e6;
            got
        } else {
            match out.rx.try_recv() {
                Ok(got) => Some(got),
                Err(mpsc::TryRecvError::Empty) => {
                    a.out = Some(out);
                    return Ok(None);
                }
                Err(mpsc::TryRecvError::Disconnected) => None,
            }
        };
        match got {
            None => Err(json!({ "fault": "the async oracle's helper dropped a job" })),
            Some(Err(fault)) => Err(fault),
            Some(Ok(reply)) => Ok(self.async_install(sm, out, reply)),
        }
    }

    /// A job's answer installed (see the module's docs).
    fn async_install(&mut self, sm: &mut Sm, out: Out, reply: Reply) -> Option<Moved> {
        // Whether the action swapped out holds a cell the tree resolved or refused since.
        let taken = match (&reply.gone, &reply.pre) {
            (Some((role, text)), Some(_)) => {
                let menu = if *role == 0 { &out.own } else { &out.other };
                let at = menu.iter().position(|x| choice(x) == *text);
                at.is_some_and(|at| self.root_busy(sm).iter().any(|c| (if *role == 0 { c.1 } else { c.2 }) == at))
            }
            _ => false,
        };
        let a = sm.async_orc.as_mut().expect("the async oracle");
        a.stats.runs += 1;
        a.stats.helper_us += reply.us;
        a.stats.latency_us += out.sent.elapsed().as_secs_f64() * 1e6;
        if !same_menu(&self.root.own, &out.own) || !same_menu(&self.root.other, &out.other) {
            a.stats.stale += 1;
            return None;
        }
        self.spent += reply.spent;
        self.fills += reply.fills;
        self.leaf_requests += reply.leaf_requests;
        self.wait_us += reply.wait_us;
        self.notes.extend(reply.notes);
        self.root.solves += reply.solves;
        let mut oracle = reply.oracle;
        let mut state = reply.root;
        a.fresh = true;
        if let (true, Some((_, text)), Some(pre)) = (taken, reply.gone, reply.pre) {
            state = pre;
            oracle.left.remove(&text);
            oracle.swapped -= 1;
            a.stats.swap_kept += 1;
            a.fresh = false;
        }
        self.oracle = Some(oracle);
        if reply.widened {
            a.stats.widened += 1;
            state.put(&mut self.root);
            sm.solved = reply.solved;
            return Some((out.own, out.other));
        }
        if !out.synced {
            state.put(&mut self.root);
            sm.solved = reply.solved;
        }
        None
    }

    /// The root's cells the tree (or the trees) resolved or refused.
    fn root_busy(&self, sm: &Sm) -> HashSet<(usize, usize, usize)> {
        match &sm.par {
            Some(par) => par.busy(),
            None => {
                let (read, refused) = sm.tree.root_cells();
                read.into_iter().map(|(c, _)| c).chain(refused).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The helper is the process's: these tests' sessions are counted one test at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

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

    /// Rows `a1`..: slot 0's move of that index; columns `b1`..: slot 1's (distinct choices).
    fn menu(codes: &[&str]) -> Vec<SideAct> {
        let lists: Vec<Value> = codes
            .iter()
            .map(|c| {
                let index = c[1..].parse::<usize>().expect("a numbered action") - 1;
                if c.starts_with('a') {
                    json!([["m", 0, index, c, null, false], ["p", 1]])
                } else {
                    json!([["p", 0], ["m", 1, index, c, null, false]])
                }
            })
            .collect();
        read_codes(&Value::Array(lists), "menu").expect("a menu")
    }

    /// No server answers here: a fill is a fault.
    fn server() -> Value {
        json!({ "address": "127.0.0.1:1", "model": "m", "shm": "never-asked", "bytes": 4096 })
    }

    /// Side 0's price of (row, column) in completion k: the root's 2 x 2 games, `a3` worth 0.9
    /// against every column, `b3` worth 0.8 to the rows (no gain for side 1).
    fn price(a: &str, b: &str, k: usize) -> f64 {
        let games = [[0.6, 0.4, 0.3, 0.7], [0.5, 0.5, 0.45, 0.55]];
        match (a, b) {
            ("a3", _) => 0.9,
            (_, "b3") => 0.8,
            _ => games[k][(a == "a2") as usize * 2 + (b == "b2") as usize],
        }
    }

    /// A read of a 2 x 2 root over two completions with M-SM attached (`asyncOracle` as given)
    /// and a swap oracle whose every cell is known when `known` (no fill: the oracle's step is
    /// the LP, `probe`, `widen` and the swap alone).
    fn oracle_read(setting: Value, known: bool) -> (Read, Box<Sm>) {
        let (own, other) = (menu(&["a1", "a2"]), menu(&["b1", "b2"]));
        let rows = ["a1", "a2", "a3"];
        let cols = ["b1", "b2", "b3"];
        let prices: Vec<Vec<f64>> = (0..2).map(|k| ["a1", "a2"].iter().flat_map(|a| ["b1", "b2"].map(|b| price(a, b, k))).collect()).collect();
        let root = Root {
            side: 0,
            own,
            other,
            comps: vec![position(), position()],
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
        let mut read = rootpar::bare_read(root, json!({ "server": server() }), json!({ "server": server() }), server());
        assert!(read.root.solve());
        let mut oracle = Oracle {
            candidates: [menu(&rows), menu(&cols)],
            ids: HashMap::new(),
            known: HashMap::new(),
            dropped: [HashSet::new(), HashSet::new()],
            left: HashSet::new(),
            cap: 100,
            stalled: false,
            probes: 0,
            probed: 0,
            widened: 0,
            swapped: 0,
        };
        if known {
            for a in rows {
                for b in cols {
                    let (ia, ib) = (oracle.intern(&menu(&[a])[0]), oracle.intern(&menu(&[b])[0]));
                    oracle.known.insert((ia, ib), (0..2).map(|k| price(a, b, k)).collect());
                }
            }
        }
        read.oracle = Some(oracle);
        let sm = json!({ "batch": 4, "seed": 7, "maxNodes": 4000, "prior": "q", "asyncOracle": setting });
        attach(&mut read, &json!({ "sm": sm })).expect("attached");
        let sm = read.sm.take().expect("M-SM");
        (read, sm)
    }

    fn choices(list: &[SideAct]) -> Vec<String> {
        list.iter().map(choice).collect()
    }

    fn bits(prices: &[Vec<f64>]) -> Vec<Vec<u64>> {
        prices.iter().map(|p| p.iter().map(|v| v.to_bits()).collect()).collect()
    }

    /// `"wait"`: the oracle's step on the helper (its LP, `probe`, `widen` and swap, the root
    /// sent and the answer installed, the tree remapped) leaves the read as the oracle on the
    /// read's thread does, to the bit: menus, prices, LP, oracle counts, the tree's root. The
    /// positive controls: the step widened (a3 joined) and swapped (a weightless row left), the
    /// helper answered a job, and off the read has no helper. Its session is closed with it.
    #[test]
    fn the_helper_widens_as_the_reads_own_oracle_does() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let reg = reg();
        let encoder = crate::encode::Encoder::new(&reg);
        let before = SESSIONS.load(Ordering::Relaxed);
        let (mut a, mut sa) = oracle_read(json!(false), true);
        assert!(sa.async_orc.is_none(), "off: no helper");
        let (own0, other0) = (a.root.own.clone(), a.root.other.clone());
        a.sm_sync(&mut sa);
        a.probe(&reg, &encoder).expect("probed");
        assert!(a.widen(&reg, &encoder).expect("widened"));
        a.sm_remap(&reg, &mut sa, &own0, &other0).expect("remapped");

        let (mut b, mut sb) = oracle_read(json!("wait"), true);
        assert_eq!(sb.async_orc.as_ref().map(|o| o.mode), Some(Mode::Wait));
        let jobs = JOBS.load(Ordering::Relaxed);
        b.sm_async_turn(&reg, &mut sb, 0, false, &mut |_, _| Ok(())).expect("the helper's step");
        assert_eq!(JOBS.load(Ordering::Relaxed), jobs + 1, "the helper answered the job");
        assert!(!sb.async_orc.as_ref().expect("the helper").busy(), "waited for");

        let (oa, ob) = (a.oracle.as_ref().expect("an oracle"), b.oracle.as_ref().expect("an oracle"));
        assert_eq!((oa.widened, oa.swapped), (1, 1), "the control: the step widened and swapped");
        assert!(choices(&a.root.own).contains(&choices(&menu(&["a3"]))[0]));
        assert_ne!(choices(&a.root.own), choices(&own0));
        assert_eq!((ob.widened, ob.swapped, ob.probes, ob.probed), (oa.widened, oa.swapped, oa.probes, oa.probed));
        assert_eq!(ob.left, oa.left);
        assert_eq!(choices(&b.root.own), choices(&a.root.own));
        assert_eq!(choices(&b.root.other), choices(&a.root.other));
        assert_eq!(bits(&b.root.prices), bits(&a.root.prices));
        assert_eq!(b.root.eq.value.to_bits(), a.root.eq.value.to_bits());
        assert_eq!(b.root.eq.x, a.root.eq.x);
        assert_eq!(b.root.eq.ys, a.root.eq.ys);
        assert_eq!(b.root.solves, a.root.solves);
        assert_eq!((b.spent, b.fills), (a.spent, a.fills));
        assert_eq!(sb.solved, sa.solved);
        assert_eq!(sb.tree.root().width, sa.tree.root().width);
        assert_eq!(sb.tree.root().width, [a.root.m(), a.root.n()]);
        let stats = sb.async_orc.as_ref().expect("the helper").stats;
        assert_eq!((stats.runs, stats.widened, stats.swap_kept, stats.stale), (1, 1, 0, 0));
        drop((b, sb));
        quiet();
        assert_eq!(SESSIONS.load(Ordering::Relaxed), before, "a session outlived its read");
    }

    /// The tree overtook the swap: an action weightless and free when the root was sent holds
    /// a resolved or refused cell when the answer comes, so the root before the swap is
    /// installed (the widening kept, the swap taken back from the oracle's state). Sent without
    /// waiting, no second job goes out while one is.
    #[test]
    fn a_swap_the_tree_overtook_is_taken_back() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let reg = reg();
        let before = SESSIONS.load(Ordering::Relaxed);
        let (mut c, mut sc) = oracle_read(json!(true), true);
        assert_eq!(sc.async_orc.as_ref().map(|o| o.mode), Some(Mode::Async));
        assert!(c.async_due(&mut sc, 0, false));
        c.async_send(&reg, &mut sc);
        assert!(!c.async_due(&mut sc, 100, false), "one job out at a time");
        // Every root cell refused after the root was sent: every action is busy now.
        for cell in sc.tree.nodes[0].exp.as_mut().expect("the root").cells.iter_mut() {
            cell.refused = true;
        }
        let (own0, other0) = (c.root.own.clone(), c.root.other.clone());
        let moved = c.async_take(&mut sc, true).expect("answered").expect("a widening");
        assert_eq!((choices(&moved.0), choices(&moved.1)), (choices(&own0), choices(&other0)));
        let oracle = c.oracle.as_ref().expect("an oracle");
        assert_eq!((oracle.widened, oracle.swapped), (1, 0));
        assert!(oracle.left.is_empty());
        assert_eq!(c.root.m(), 3, "the widening kept, nothing swapped out");
        assert_eq!(c.root.prices.iter().map(Vec::len).collect::<Vec<_>>(), vec![6, 6]);
        c.sm_remap(&reg, &mut sc, &own0, &other0).expect("remapped");
        assert_eq!(sc.tree.root().width, [3, 2]);
        let stats = sc.async_orc.as_ref().expect("the helper").stats;
        assert_eq!((stats.runs, stats.widened, stats.swap_kept), (1, 1, 1));
        assert!(c.async_due(&mut sc, 4, false), "due again once answered");
        drop((c, sc));
        quiet();
        assert_eq!(SESSIONS.load(Ordering::Relaxed), before);
    }

    /// A job's fault (its fill asks a server that is not there) is the read's, as the oracle's
    /// own would be; the helper stays up (the next read's job is answered), and a job still out
    /// when its read is let go is answered into nothing. No session is left behind.
    #[test]
    fn a_fault_is_the_reads_and_the_helper_stays_up() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let reg = reg();
        let before = SESSIONS.load(Ordering::Relaxed);
        let (mut d, mut sd) = oracle_read(json!("wait"), false);
        let jobs = JOBS.load(Ordering::Relaxed);
        let got = d.sm_async_turn(&reg, &mut sd, 0, false, &mut |_, _| Ok(()));
        assert!(got.is_err(), "a fill without a server is a fault");
        assert!(got.unwrap_err().get("fault").is_some());
        assert_eq!(JOBS.load(Ordering::Relaxed), jobs + 1);
        assert!(!sd.async_orc.as_ref().expect("the helper").busy());
        assert_eq!(d.oracle.as_ref().expect("an oracle").widened, 0, "nothing installed");
        // Still up: another read's job is answered and widens.
        let (mut e, mut se) = oracle_read(json!("wait"), true);
        e.sm_async_turn(&reg, &mut se, 0, false, &mut |_, _| Ok(())).expect("answered");
        assert_eq!(e.oracle.as_ref().expect("an oracle").widened, 1);
        // A job out when its read is let go.
        let (mut f, mut sf) = oracle_read(json!(true), true);
        assert!(f.async_due(&mut sf, 0, false));
        f.async_send(&reg, &mut sf);
        drop((d, sd, e, se, f, sf));
        quiet();
        assert_eq!(SESSIONS.load(Ordering::Relaxed), before, "a session outlived its read");
    }

    #[test]
    fn the_setting_is_off_true_or_wait() {
        assert_eq!(mode_of(&json!({})), Ok(None));
        assert_eq!(mode_of(&json!({ "asyncOracle": null })), Ok(None));
        assert_eq!(mode_of(&json!({ "asyncOracle": false })), Ok(None));
        assert_eq!(mode_of(&json!({ "asyncOracle": true })), Ok(Some(Mode::Async)));
        assert_eq!(mode_of(&json!({ "asyncOracle": "wait" })), Ok(Some(Mode::Wait)));
        for bad in [json!(1), json!("on"), json!([])] {
            assert!(mode_of(&json!({ "asyncOracle": bad })).is_err(), "{bad}");
        }
    }
}
