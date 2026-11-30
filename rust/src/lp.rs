//! IKA-381: the equilibria of matrix games, by HiGHS, as `equilibrium.py` solves them.
//!
//! The same model handed to the same solver: `equilibrium._lp` builds a column-wise matrix
//! from the dense one (the nonzeros, column by column), bounds `x >= 0` below `free_from` and
//! free from it on, and runs HiGHS with `linprog(method="highs")`'s defaults -- presolve on,
//! the dual simplex. Since IKA-470 the port's options are its own (below); scipy's are the
//! retry's. The HiGHS is the one scipy 1.18.1 builds
//! (`vendor/HiGHS`, 1.12.0, `build.rs`). Success is linprog's: HiGHS optimal, then linprog's
//! residual check (`_check_result`, 1e-9). The strategies are cleaned as `_clean` cleans
//! them with a plain sum (IKA-460 dropped numpy's pairwise sum and OpenBLAS's dot order).
//!
//! IKA-470: the options are not scipy's any more. Presolve is off, scaling is off and the
//! feasibility tolerances are 1e-8 (`Instance::new(true)`); an LP that fails under them is
//! solved again with scipy's options (`FALLBACKS` counts them, `report`). The game values
//! differ from scipy's by at most 9.87e-8 on 5,578 LPs (records/IKA-470.md), and a degenerate
//! game may end on another optimal vertex: the port's strategies are no longer scipy's to the
//! bit. The `lp-dump` feature's `lp-bench` command and `POKEURAOU_HIGHS_OPTS` found the options.
//!
//! IKA-474: before the LPs, `solve` and `solve_bayesian` remove strictly dominated rows and
//! columns (`undominated`); a game left with one column per class (or a 1 x 1) or a 2 x 2 without
//! a saddle is answered without HiGHS (`CLOSED`), and the rest runs the row LP alone, the column
//! mixes read from its duals (`solve_one_lp`, `DUALS`). The value stays within the LPs'
//! tolerance and the strategies are an equilibrium of the whole game, but which equilibrium a
//! degenerate game ends on may change. `POKEURAOU_LP_PLAIN=1` runs IKA-470's two LPs over the
//! whole game; the `lp-dump` feature's `game-bench` command compares the ways on a dump.
//!
//! The port's own requests (belief nodes, replacements, selection, the deepening) call
//! `solve` and `solve_bayesian` directly. One command reaches it from Python (`engine_lp.py`):
//! * `lp` -- a list of games (a matrix, or a Bayesian game's matrices and weights), each
//!   answered with both LPs' values and the cleaned strategies.

use serde_json::{json, Value};
use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};

type HighsInt = c_int;

extern "C" {
    fn Highs_create() -> *mut c_void;
    fn Highs_destroy(highs: *mut c_void);
    fn Highs_run(highs: *mut c_void) -> HighsInt;
    #[allow(clippy::too_many_arguments)]
    fn Highs_passLp(
        highs: *mut c_void,
        num_col: HighsInt,
        num_row: HighsInt,
        num_nz: HighsInt,
        a_format: HighsInt,
        sense: HighsInt,
        offset: f64,
        col_cost: *const f64,
        col_lower: *const f64,
        col_upper: *const f64,
        row_lower: *const f64,
        row_upper: *const f64,
        a_start: *const HighsInt,
        a_index: *const HighsInt,
        a_value: *const f64,
    ) -> HighsInt;
    fn Highs_setBoolOptionValue(highs: *mut c_void, option: *const c_char, value: HighsInt)
        -> HighsInt;
    fn Highs_setIntOptionValue(highs: *mut c_void, option: *const c_char, value: HighsInt)
        -> HighsInt;
    fn Highs_setStringOptionValue(
        highs: *mut c_void,
        option: *const c_char,
        value: *const c_char,
    ) -> HighsInt;
    fn Highs_getModelStatus(highs: *const c_void) -> HighsInt;
    fn Highs_getSolution(
        highs: *const c_void,
        col_value: *mut f64,
        col_dual: *mut f64,
        row_value: *mut f64,
        row_dual: *mut f64,
    ) -> HighsInt;
    fn Highs_getObjectiveValue(highs: *const c_void) -> f64;
    fn Highs_setDoubleOptionValue(highs: *mut c_void, option: *const c_char, value: f64) -> HighsInt;
    #[cfg(feature = "lp-dump")]
    fn Highs_setOptionValue(
        highs: *mut c_void,
        option: *const c_char,
        value: *const c_char,
    ) -> HighsInt;
}

const STATUS_ERROR: HighsInt = -1;
const MATRIX_COLWISE: HighsInt = 1;
const SENSE_MINIMIZE: HighsInt = 1;
const MODEL_OPTIMAL: HighsInt = 7;
const SIMPLEX_DUAL: HighsInt = 1;

/// LPs solved by this process (the positive control: a caller's LPs went through here).
pub static LPS: AtomicU64 = AtomicU64::new(0);
/// Games answered (`lp`).
pub static GAMES: AtomicU64 = AtomicU64::new(0);

/// Nanoseconds in making instances, passing models, running and reading solutions (a probe).
pub static NS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn tick(slot: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    NS[slot].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// A HiGHS instance (kept per thread, `Held`). `fast` instances carry IKA-470's options;
/// the others carry `equilibrium._highs_options`, which scipy's `linprog` also runs.
struct Instance(*mut c_void);

impl Instance {
    /// `fast`: the options of IKA-470 (`FAST_TOLERANCE`); else scipy's (`equilibrium._highs_options`).
    fn new(fast: bool) -> Instance {
        // SAFETY: `Highs_create` returns a fresh instance or aborts.
        let highs = unsafe { Highs_create() };
        let set_bool = |name: &[u8], value: bool| unsafe {
            Highs_setBoolOptionValue(highs, name.as_ptr() as *const c_char, value as HighsInt)
        };
        let set_int = |name: &[u8], value: HighsInt| unsafe {
            Highs_setIntOptionValue(highs, name.as_ptr() as *const c_char, value)
        };
        // `equilibrium._highs_options`, in its order.
        // SAFETY: the names and values are NUL-terminated literals.
        unsafe {
            Highs_setStringOptionValue(
                highs,
                b"presolve\0".as_ptr() as *const c_char,
                if fast { b"off\0".as_ptr() } else { b"on\0".as_ptr() } as *const c_char,
            );
        }
        set_int(b"highs_debug_level\0", 0);
        set_bool(b"log_to_console\0", false);
        set_bool(b"output_flag\0", false);
        set_int(b"simplex_strategy\0", SIMPLEX_DUAL);
        // One thread: the dual simplex is serial (`simplex_strategy` 1), and a scheduler of
        // more would be started and stopped with every instance (`Highs_destroy`). scipy
        // leaves the default; the answers are the same to the bit either way (IKA-381).
        set_int(b"threads\0", THREADS);
        if fast {
            set_int(b"simplex_scale_strategy\0", 0);
            // SAFETY: NUL-terminated names.
            unsafe {
                Highs_setDoubleOptionValue(highs, b"primal_feasibility_tolerance\0".as_ptr() as *const c_char, FAST_TOLERANCE);
                Highs_setDoubleOptionValue(highs, b"dual_feasibility_tolerance\0".as_ptr() as *const c_char, FAST_TOLERANCE);
            }
        }
        // The bench's options (`set_extra_options`) and `POKEURAOU_HIGHS_OPTS` ("name=value;..."):
        // on the fast instances only, the retry's instance stays scipy's.
        #[cfg(feature = "lp-dump")]
        if fast {
            EXTRA.with(|e| {
                for (name, value) in e.borrow().iter().chain(env_options().iter()) {
                    let (n, v) = (
                        std::ffi::CString::new(name.as_str()).unwrap(),
                        std::ffi::CString::new(value.as_str()).unwrap(),
                    );
                    // SAFETY: NUL-terminated strings.
                    let status = unsafe { Highs_setOptionValue(highs, n.as_ptr(), v.as_ptr()) };
                    if status == STATUS_ERROR {
                        eprintln!("HiGHS refused option {name}={value}");
                        std::process::exit(2);
                    }
                }
            });
        }
        Instance(highs)
    }
}

#[cfg(feature = "lp-dump")]
thread_local! {
    static EXTRA: std::cell::RefCell<Vec<(String, String)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `POKEURAOU_HIGHS_OPTS`: "name=value;name=value", applied after the fast defaults (IKA-470;
/// the feature `lp-dump` only, a tool of the bench).
#[cfg(feature = "lp-dump")]
fn env_options() -> &'static Vec<(String, String)> {
    static OPTS: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    OPTS.get_or_init(|| {
        std::env::var("POKEURAOU_HIGHS_OPTS")
            .unwrap_or_default()
            .split(';')
            .filter_map(|kv| kv.split_once('='))
            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
            .collect()
    })
}

/// The bench's options for this thread's instances; the kept instance is dropped so the next LP
/// makes one with them.
#[cfg(feature = "lp-dump")]
pub fn set_extra_options(options: Vec<(String, String)>) {
    EXTRA.with(|e| *e.borrow_mut() = options);
    KEPT.with(|k| *k.borrow_mut() = None);
}

/// HiGHS's `threads` option for every instance (see `Instance::new`).
const THREADS: HighsInt = 1;

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: made by `Highs_create`, dropped once.
        unsafe { Highs_destroy(self.0) }
    }
}

extern "C" {
    fn Highs_clearModel(highs: *mut c_void) -> HighsInt;
}

thread_local! {
    static KEPT: std::cell::RefCell<Option<Instance>> = const { std::cell::RefCell::new(None) };
}

/// A thread keeps its instance and clears its model between LPs (`Highs_clearModel`: the
/// model, the basis and the solution go; the options stay). Python makes a fresh `_Highs` per
/// LP; the kept one answered 59,050 captured LPs to the same bits and saves making and
/// destroying one (45 us of 170 an LP). `POKEURAOU_LP_FRESH=1` makes a fresh one per LP.
fn reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("POKEURAOU_LP_FRESH").is_ok_and(|v| v == "1"))
}

/// The instance an LP runs on: fresh, or the thread's kept one with its model cleared.
struct Held {
    instance: Option<Instance>,
    keep: bool,
}

impl Held {
    fn take(fast: bool) -> Held {
        if !fast {
            // The retry after a failed fast solve: scipy's options, on an instance of its own.
            return Held { instance: Some(Instance::new(false)), keep: false };
        }
        if !reuse() {
            return Held { instance: Some(Instance::new(true)), keep: false };
        }
        let kept = KEPT.with(|k| k.borrow_mut().take());
        let instance = match kept {
            Some(instance) => {
                // SAFETY: a live instance.
                unsafe { Highs_clearModel(instance.0) };
                instance
            }
            None => Instance::new(true),
        };
        Held { instance: Some(instance), keep: true }
    }
}

impl std::ops::Deref for Held {
    type Target = Instance;
    fn deref(&self) -> &Instance {
        self.instance.as_ref().unwrap()
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.keep {
            let instance = self.instance.take();
            KEPT.with(|k| *k.borrow_mut() = instance);
        }
    }
}

/// `equilibrium._lp`: minimise `c.x` subject to `a_ub x <= b_ub`, `a_eq x = b_eq`, `x >= 0`
/// below `free_from` and free from it on. `a` is the dense `[a_ub; a_eq]`, row-major, with
/// `n_ub` rows of the first. The solution, or linprog's failure message.
pub(crate) fn solve_lp(
    c: &[f64],
    a: &[f64],
    n_ub: usize,
    b_ub: &[f64],
    b_eq: &[f64],
    free_from: usize,
) -> Result<Vec<f64>, String> {
    solve_lp_duals(c, a, n_ub, b_ub, b_eq, free_from).map(|(x, _)| x)
}

/// `solve_lp`, with the rows' duals (HiGHS's signs: a `<=` row that binds has a dual <= 0 when
/// minimising).
fn solve_lp_duals(
    c: &[f64],
    a: &[f64],
    n_ub: usize,
    b_ub: &[f64],
    b_eq: &[f64],
    free_from: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    #[cfg(feature = "lp-dump")]
    crate::lpbench::dump(c, a, n_ub, b_ub, b_eq, free_from);
    match solve_lp_with(c, a, n_ub, b_ub, b_eq, free_from, true) {
        Err(_) if !stay_fast() => {
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
            solve_lp_with(c, a, n_ub, b_ub, b_eq, free_from, false)
        }
        done => done,
    }
}

/// `POKEURAOU_LP_NOFALLBACK=1`: no retry with scipy's options (the bench's control; the
/// feature `lp-dump` only).
#[cfg(feature = "lp-dump")]
fn stay_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("POKEURAOU_LP_NOFALLBACK").is_ok_and(|v| v == "1"))
}
#[cfg(not(feature = "lp-dump"))]
fn stay_fast() -> bool {
    false
}

/// LPs the fast options failed and scipy's options answered (IKA-470).
pub static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// IKA-470: the feasibility tolerances of the fast options (presolve off, no scaling). Against
/// scipy's options these were 4.5 times faster on 5,578 LPs of generation's games, the values
/// within 9.87e-8 (records/IKA-470.md).
const FAST_TOLERANCE: f64 = 1e-8;

/// The tests' hook: this thread's fast solves fail.
#[cfg(test)]
thread_local! {
    static FAIL_FAST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The LPs this thread ran (the tests run in parallel; `LPS` counts every thread's).
    static THREAD_LPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn solve_lp_with(
    c: &[f64],
    a: &[f64],
    n_ub: usize,
    b_ub: &[f64],
    b_eq: &[f64],
    free_from: usize,
    fast: bool,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    #[cfg(test)]
    THREAD_LPS.with(|n| n.set(n.get() + 1));
    #[cfg(test)]
    if fast && FAIL_FAST.with(|f| f.get()) {
        return Err("the fast options are refused (test hook)".into());
    }
    let cols = c.len();
    let rows = n_ub + b_eq.len();
    debug_assert_eq!(a.len(), rows * cols);
    let inf = f64::INFINITY;
    // `columns = a.T; nonzero = columns != 0`: column by column, the rows in order.
    let mut start: Vec<HighsInt> = Vec::with_capacity(cols + 1);
    let mut index: Vec<HighsInt> = Vec::with_capacity(rows * cols);
    let mut value: Vec<f64> = Vec::with_capacity(rows * cols);
    start.push(0);
    for k in 0..cols {
        for r in 0..rows {
            let v = a[r * cols + k];
            if v != 0.0 {
                index.push(r as HighsInt);
                value.push(v);
            }
        }
        start.push(index.len() as HighsInt);
    }
    let mut lower = vec![0.0; cols];
    for v in lower.iter_mut().skip(free_from) {
        *v = -inf;
    }
    let upper = vec![inf; cols];
    let mut row_lower = vec![-inf; n_ub];
    row_lower.extend_from_slice(b_eq);
    let mut row_upper = b_ub.to_vec();
    row_upper.extend_from_slice(b_eq);
    LPS.fetch_add(1, Ordering::Relaxed);
    let clock = std::time::Instant::now();
    let highs = Held::take(fast);
    let clock = tick(0, clock);
    // SAFETY: every array is as long as the counts passed with it.
    let passed = unsafe {
        Highs_passLp(
            highs.0,
            cols as HighsInt,
            rows as HighsInt,
            value.len() as HighsInt,
            MATRIX_COLWISE,
            SENSE_MINIMIZE,
            0.0,
            c.as_ptr(),
            lower.as_ptr(),
            upper.as_ptr(),
            row_lower.as_ptr(),
            row_upper.as_ptr(),
            start.as_ptr(),
            index.as_ptr(),
            value.as_ptr(),
        )
    };
    if passed == STATUS_ERROR {
        return Err("HiGHS refused the model".into());
    }
    let clock = tick(1, clock);
    // SAFETY: a model was passed.
    let ran = unsafe { Highs_run(highs.0) };
    let clock = tick(2, clock);
    if ran == STATUS_ERROR {
        let status = unsafe { Highs_getModelStatus(highs.0) };
        return Err(format!("HiGHS model status {status}"));
    }
    let status = unsafe { Highs_getModelStatus(highs.0) };
    if status != MODEL_OPTIMAL {
        return Err(format!("HiGHS model status {status}"));
    }
    let mut x = vec![0.0; cols];
    let mut col_dual = vec![0.0; cols];
    let mut row_value = vec![0.0; rows];
    let mut row_dual = vec![0.0; rows];
    // SAFETY: the buffers are as long as the model's columns and rows.
    unsafe {
        Highs_getSolution(
            highs.0,
            x.as_mut_ptr(),
            col_dual.as_mut_ptr(),
            row_value.as_mut_ptr(),
            row_dual.as_mut_ptr(),
        );
    }
    let fun = unsafe { Highs_getObjectiveValue(highs.0) };
    drop(highs);
    tick(3, clock);
    // linprog's `_check_result`, status 0, tolerance 1e-9.
    let tol = (1e-9f64).sqrt() * 10.0;
    let slack: Vec<f64> = row_upper.iter().zip(&row_value).map(|(u, v)| u - v).collect();
    let nans = x.iter().any(|v| v.is_nan()) || fun.is_nan() || slack.iter().any(|v| v.is_nan());
    let feasible = !nans && {
        let bounds_ok = x
            .iter()
            .zip(lower.iter().zip(&upper))
            .all(|(v, (lo, hi))| *v >= lo - tol && *v <= hi + tol);
        let slack_ok = !slack[..n_ub].iter().any(|s| *s < -tol);
        let con_ok = !slack[n_ub..].iter().any(|s| s.abs() > tol);
        bounds_ok && slack_ok && con_ok
    };
    if !feasible {
        return Err(format!(
            "The solution does not satisfy the constraints within the required tolerance of {tol:.2E}"
        ));
    }
    Ok((x, row_dual))
}

/// `equilibrium._maximin`: the row player's LP of `payoff` (m x n, row-major).
fn maximin(payoff: &[f64], m: usize, n: usize) -> Result<(f64, Vec<f64>), String> {
    let cols = m + 1;
    let mut c = vec![0.0; cols];
    c[m] = -1.0;
    let mut a = vec![0.0; (n + 1) * cols];
    for j in 0..n {
        for i in 0..m {
            a[j * cols + i] = -payoff[i * n + j];
        }
        a[j * cols + m] = 1.0;
    }
    for i in 0..m {
        a[n * cols + i] = 1.0;
    }
    let x = solve_lp(&c, &a, n, &vec![0.0; n], &[1.0], m)?;
    Ok((x[m], x[..m].to_vec()))
}

/// The sum of a vector, in order (0.0 when empty).
pub fn sum_f64(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |s, v| s + v)
}

/// `equilibrium._clean`: small negatives and dust to zero, renormalised; uniform if none.
pub fn clean(p: &[f64], eps: f64) -> Vec<f64> {
    let mut q: Vec<f64> = p.iter().map(|&v| if v < eps { 0.0 } else { v }).collect();
    let total = sum_f64(&q);
    if total <= 0.0 {
        return vec![1.0 / q.len() as f64; q.len()];
    }
    for v in &mut q {
        *v /= total;
    }
    q
}

/// A solved game: both LPs' values and the cleaned strategies (`equilibrium.solve`'s parts;
/// the caller builds the rest as `solve` does).
pub struct Solved {
    pub value_row: f64,
    pub value_col: f64,
    pub x: Vec<f64>,
    pub ys: Vec<Vec<f64>>,
}

impl Solved {
    /// `solve`'s value: the mean of the two LPs'.
    pub fn value(&self) -> f64 {
        0.5 * (self.value_row + self.value_col)
    }
}

/// Why a game has no answer: `Invalid` is `solve`'s ValueError, `Failed` its EquilibriumError.
#[derive(Debug)]
pub enum Unsolved {
    Invalid(String),
    Failed(String),
}

/// Games answered without HiGHS (IKA-474: after the dominated rows and columns went, one
/// column per class (or a 1 x 1), or a 2 x 2 game with no saddle).
pub static CLOSED: AtomicU64 = AtomicU64::new(0);
/// Games whose LPs ran on fewer rows or columns than the game had (IKA-474).
pub static SHRUNK: AtomicU64 = AtomicU64::new(0);

/// IKA-474: how much better a row (smaller a column) must be in every entry to rule out another.
const MARGIN: f64 = 1e-9;

/// IKA-474: the rows and, per class, the columns that iterated strict dominance keeps.
/// `mats[k]` is m x `ns[k]` (row-major) as the LPs see it: the row player maximises, the
/// column player of class k minimises. A row goes when another kept row is better in every kept
/// column of every live class (`live[k]`: a class of weight 0 does not count); a column of class
/// k goes when another kept column of the same class is smaller in every kept row. No
/// equilibrium uses a strictly dominated row or column, so the equilibria of what is left,
/// padded with zeros, are exactly those of the whole game, and the order of removal does not
/// change what is left (weak dominance would keep the value but not every equilibrium, and what
/// it keeps would depend on which side is the row player; the two seats of a mirror then ended
/// on different equilibria).
///
/// "Better" and "smaller" are by more than `MARGIN` in every entry. The two seats' matrices of
/// one game may differ in the last bits; an entry that is better by a rounding error in one
/// seat and equal in the other would remove a row in one seat only.
fn undominated(mats: &[&[f64]], ns: &[usize], m: usize, live: &[bool]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut rows: Vec<usize> = (0..m).collect();
    let mut cols: Vec<Vec<usize>> = ns.iter().map(|&n| (0..n).collect()).collect();
    loop {
        let mut changed = false;
        // Rows: i goes if some other kept row i2 is >= everywhere (and the first of equals stays).
        let mut a = 0;
        while a < rows.len() {
            let i = rows[a];
            let gone = rows.iter().any(|&i2| {
                i2 != i
                    && mats.iter().enumerate().all(|(k, data)| {
                        let n = ns[k];
                        !live[k] || cols[k].iter().all(|&j| data[i2 * n + j] > data[i * n + j] + MARGIN)
                    })
            });
            if gone && rows.len() > 1 {
                rows.remove(a);
                changed = true;
            } else {
                a += 1;
            }
        }
        // Columns of each class: j goes if some other kept column j2 is <= everywhere.
        for (k, data) in mats.iter().enumerate() {
            let n = ns[k];
            let kept = &mut cols[k];
            let mut b = 0;
            while b < kept.len() {
                let j = kept[b];
                let gone =
                    kept.iter().any(|&j2| j2 != j && rows.iter().all(|&i| data[i * n + j2] + MARGIN < data[i * n + j]));
                if gone && kept.len() > 1 {
                    kept.remove(b);
                    changed = true;
                } else {
                    b += 1;
                }
            }
        }
        if !changed {
            return (rows, cols);
        }
    }
}

/// IKA-474: a game left without a choice to mix, answered without HiGHS: one row (each class's
/// one column is then its best), or one column per class (the row player's best row against
/// them). `mats` are the reduced matrices (as `undominated` reads them), `w` the class weights.
/// The value is both LPs' value; the strategies are pure. None when the game is not of that shape.
fn closed_pure(mats: &[Vec<f64>], ns: &[usize], m: usize, w: &[f64]) -> Option<(f64, usize, Vec<usize>)> {
    // One class with rows left over is a game whose rows tie (within `MARGIN`) against its one
    // column; its mirror has one row and tied columns, which the LP answers. The LP answers
    // this one too, so the two seats are answered the same way.
    if ns.iter().all(|&n| n == 1) && (m == 1 || mats.len() > 1) {
        // The column player's mix is fixed: the row player takes its best row.
        let mut best: Option<(f64, usize)> = None;
        for i in 0..m {
            let v = sum_of(mats.iter().zip(w).map(|(data, wk)| wk * data[i]));
            if best.is_none_or(|(b, _)| v > b) {
                best = Some((v, i));
            }
        }
        let (v, i) = best?;
        return Some((v, i, vec![0; ns.len()]));
    }
    None
}

/// IKA-474: a 2 x 2 game with no dominated row or column has no saddle, and its one equilibrium
/// mixes both rows and both columns: x = (d - c) / D, y = (d - b) / D, value (ad - bc) / D, with
/// D = a - b - c + d. None when the numbers leave (0, 1) (left to the LP).
fn closed_two(p: &[f64]) -> Option<(f64, [f64; 2], [f64; 2])> {
    let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
    let den = a - b - c + d;
    if den == 0.0 || !den.is_finite() {
        return None;
    }
    let (x0, y0) = ((d - c) / den, (d - b) / den);
    let inside = |v: f64| v > 0.0 && v < 1.0;
    if !inside(x0) || !inside(y0) {
        return None;
    }
    Some(((a * d - b * c) / den, [x0, 1.0 - x0], [y0, 1.0 - y0]))
}

/// `values` at the positions `at` of a vector of `len` zeros.
fn spread(values: &[f64], at: &[usize], len: usize) -> Vec<f64> {
    let mut out = vec![0.0; len];
    for (v, &k) in values.iter().zip(at) {
        out[k] = *v;
    }
    out
}

/// The sub-matrix of `data` (m x n) on `rows` and `cols`.
fn pick(data: &[f64], n: usize, rows: &[usize], cols: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    for &i in rows {
        for &j in cols {
            out.push(data[i * n + j]);
        }
    }
    out
}

/// `equilibrium.solve` of an m x n matrix (row-major). IKA-474: the dominated rows and columns
/// go first (`undominated`), a game left with one column per class (or a 1 x 1) or a 2 x 2 without a
/// saddle is answered without HiGHS, the column mix of the rest comes from the row LP's duals
/// (`solve_one_lp`), and the strategies come back with zeros where rows and columns went.
pub fn solve(payoff: &[f64], m: usize, n: usize, eps: f64) -> Result<Solved, Unsolved> {
    if m == 0 || n == 0 || payoff.len() != m * n {
        return Err(Unsolved::Invalid(format!("payoff must be a non-empty 2-D array, got {m} x {n}")));
    }
    if payoff.iter().any(|v| !v.is_finite()) {
        return Err(Unsolved::Invalid("payoff contains non-finite entries".into()));
    }
    let (prune, one) = ways();
    if !prune && !one {
        return solve_two_lps(payoff, m, n, eps);
    }
    solve_classes(&[(payoff.to_vec(), m, n)], &[1.0], eps, true, prune, one)
}

/// IKA-474: what `solve` and `solve_bayesian` do before and instead of the two LPs: remove the
/// dominated rows and columns (and answer the games left without a choice to mix without HiGHS),
/// and read the column player's mixes from the row LP's duals. Both by default;
/// `POKEURAOU_LP_PLAIN=1` neither (IKA-470's two LPs over the whole game, the control),
/// `POKEURAOU_LP_NOPRUNE=1` and `POKEURAOU_LP_NODUALS=1` one of them each.
fn ways() -> (bool, bool) {
    #[cfg(any(test, feature = "lp-dump"))]
    if let Some(ways) = WAYS.with(|w| w.get()) {
        return ways;
    }
    static WAYS_ENV: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *WAYS_ENV.get_or_init(|| {
        let set = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
        let plain = set("POKEURAOU_LP_PLAIN");
        (!plain && !set("POKEURAOU_LP_NOPRUNE"), !plain && !set("POKEURAOU_LP_NODUALS"))
    })
}

/// The tests' and the bench's hook: this thread's (prune, duals), or the default.
#[cfg(any(test, feature = "lp-dump"))]
thread_local! {
    static WAYS: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// The bench's switch (`game-bench`): this thread's (prune, duals), or None for the default.
#[cfg(any(test, feature = "lp-dump"))]
pub fn set_ways(ways: Option<(bool, bool)>) {
    WAYS.with(|w| w.set(ways));
}

/// Games whose column mixes came from the row LP's duals (IKA-474), and games whose duals were
/// not mixes within 1e-6 and ran the column LP after all.
pub static DUALS: AtomicU64 = AtomicU64::new(0);
pub static DUAL_MISSES: AtomicU64 = AtomicU64::new(0);
/// Games whose row LP ended on a degenerate vertex, so the column LP ran (IKA-474).
pub static DEGENERATE: AtomicU64 = AtomicU64::new(0);

/// `solve` (`single`: the column LP of the two is `maximin` of -A^T) and `solve_bayesian` past
/// their checks, the IKA-474 way (`ways`).
fn solve_classes(
    mats: &[(Vec<f64>, usize, usize)],
    weights: &[f64],
    eps: f64,
    single: bool,
    prune: bool,
    one: bool,
) -> Result<Solved, Unsolved> {
    // One class: the game and its mirror (-A^T, the other seat's view of it) are solved in the
    // same orientation, so the two seats end on the same equilibrium. The row-first removal
    // and the duals' vertex would otherwise depend on which side is the row player.
    if mats.len() == 1 && mirror_first(&mats[0].0, mats[0].1, mats[0].2) {
        let (data, m, n) = (&mats[0].0, mats[0].1, mats[0].2);
        let mut t = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                t[j * m + i] = -data[i * n + j];
            }
        }
        let s = solve_oriented(&[(t, n, m)], weights, eps, single, prune, one)?;
        let Solved { value_row, value_col, x, mut ys } = s;
        return Ok(Solved { value_row: -value_col, value_col: -value_row, x: ys.remove(0), ys: vec![x] });
    }
    solve_oriented(mats, weights, eps, single, prune, one)
}

/// Whether the mirror of the m x n game `a` (-A^T, n x m) comes first in a total order of games
/// (the shape, then the entries row by row by `f64::total_cmp`). The mirror's mirror is `a`, so
/// of a game and its mirror exactly one comes first, unless the two are the same game.
fn mirror_first(a: &[f64], m: usize, n: usize) -> bool {
    if (n, m) != (m, n) {
        return (n, m) < (m, n);
    }
    // Entry (r, c) of the mirror is -a[c][r].
    for r in 0..n {
        for c in 0..m {
            match (-a[c * n + r]).total_cmp(&a[r * n + c]) {
                std::cmp::Ordering::Less => return true,
                std::cmp::Ordering::Greater => return false,
                std::cmp::Ordering::Equal => {}
            }
        }
    }
    false
}

/// `solve_classes` in the orientation given.
fn solve_oriented(
    mats: &[(Vec<f64>, usize, usize)],
    weights: &[f64],
    eps: f64,
    single: bool,
    prune: bool,
    one: bool,
) -> Result<Solved, Unsolved> {
    let m = mats[0].1;
    let ns: Vec<usize> = mats.iter().map(|(_, _, n)| *n).collect();
    let total_w = sum_f64(weights);
    let w: Vec<f64> = weights.iter().map(|v| v / total_w).collect();
    let whole = |mats: &[(Vec<f64>, usize, usize)]| {
        if one {
            solve_one_lp(mats, weights, eps)
        } else if single {
            solve_two_lps(&mats[0].0, mats[0].1, mats[0].2, eps)
        } else {
            solve_bayesian_whole(mats, weights, eps)
        }
    };
    if !prune || w.iter().any(|v| !v.is_finite()) {
        return whole(mats);
    }
    // The strictly dominated rows and columns (a positive weight keeps the order of a class's
    // entries; a class of weight 0 does not rule out a row).
    let views: Vec<&[f64]> = mats.iter().map(|(data, _, _)| data.as_slice()).collect();
    let live: Vec<bool> = w.iter().map(|v| *v > 0.0).collect();
    let (rows, cols) = undominated(&views, &ns, m, &live);
    let rns: Vec<usize> = cols.iter().map(Vec::len).collect();
    let shrunk = rows.len() < m || rns != ns;
    let two = mats.len() == 1 && rows.len() == 2 && rns[0] == 2;
    let pure = rns.iter().all(|&n| n == 1);
    if !shrunk && !two && !pure {
        return whole(mats);
    }
    let reduced: Vec<(Vec<f64>, usize, usize)> =
        mats.iter().zip(&cols).map(|((data, _, n), c)| (pick(data, *n, &rows, c), rows.len(), c.len())).collect();
    let pad = |s: Solved| Solved {
        value_row: s.value_row,
        value_col: s.value_col,
        x: spread(&s.x, &rows, m),
        ys: s.ys.iter().zip(&cols).zip(&ns).map(|((y, c), n)| spread(y, c, *n)).collect(),
    };
    let datas: Vec<Vec<f64>> = reduced.iter().map(|(d, _, _)| d.clone()).collect();
    if let Some((v, i, js)) = closed_pure(&datas, &rns, rows.len(), &w) {
        CLOSED.fetch_add(1, Ordering::Relaxed);
        return Ok(pad(Solved {
            value_row: v,
            value_col: v,
            x: spread(&[1.0], &[i], rows.len()),
            ys: js.iter().zip(&rns).map(|(&j, &n)| spread(&[1.0], &[j], n)).collect(),
        }));
    }
    if two {
        if let Some((v, x, y)) = closed_two(&datas[0]) {
            CLOSED.fetch_add(1, Ordering::Relaxed);
            let s = pad(Solved { value_row: v, value_col: v, x: x.to_vec(), ys: vec![y.to_vec()] });
            return Ok(Solved { x: clean(&s.x, eps), ys: s.ys.iter().map(|y| clean(y, eps)).collect(), ..s });
        }
    }
    if !shrunk {
        return whole(mats);
    }
    SHRUNK.fetch_add(1, Ordering::Relaxed);
    Ok(pad(whole(&reduced)?))
}

/// IKA-474: the Bayesian game (one class is `solve`'s game) by its row LP alone. The row LP's
/// duals on the columns' rows are the column player's mixes (each class's sum to 1: the dual
/// constraint of its value variable), the column LP's solution. Their value is the most any row
/// gets against them. The duals are used only when the row LP's vertex is not degenerate (as
/// many entries away from 0 as the LP has rows: the basic row mix, the classes' values and the
/// slack columns), so the column LP has one solution and the duals are it. Otherwise, or when
/// the duals are not mixes within 1e-6, the column LP runs.
fn solve_one_lp(mats: &[(Vec<f64>, usize, usize)], weights: &[f64], eps: f64) -> Result<Solved, Unsolved> {
    let m = mats[0].1;
    let total_w = sum_f64(weights);
    let w: Vec<f64> = weights.iter().map(|v| v / total_w).collect();
    let columns: Vec<usize> = mats.iter().map(|(_, _, cols)| *cols).collect();
    let total: usize = columns.iter().sum();
    let (value_row, x_lp, duals) = bayesian_row_lp(mats, &w)?;
    let x_raw = &x_lp[..m];
    // The vertex: positive row weights, the k free values, and the columns' rows with slack.
    const AWAY: f64 = 1e-9;
    let mut away = x_raw.iter().filter(|v| **v > AWAY).count() + mats.len();
    for (k, (data, _, n)) in mats.iter().enumerate() {
        for j in 0..*n {
            let got = w[k] * sum_of((0..m).map(|i| x_raw[i] * data[i * n + j]));
            if got - x_lp[m + k] > AWAY {
                away += 1;
            }
        }
    }
    if away != total + 1 {
        DEGENERATE.fetch_add(1, Ordering::Relaxed);
        let (value_col, ys) = bayesian_col_lp(mats, &w, eps)?;
        return Ok(Solved { value_row, value_col, x: clean(x_raw, eps), ys });
    }
    let mut ys = Vec::with_capacity(mats.len());
    let mut at = 0;
    for &n in &columns {
        let y: Vec<f64> = duals[at..at + n].iter().map(|d| -d).collect();
        at += n;
        if y.iter().any(|v| !v.is_finite() || *v < -1e-7) || (sum_f64(&y) - 1.0).abs() > 1e-6 {
            DUAL_MISSES.fetch_add(1, Ordering::Relaxed);
            let (value_col, ys) = bayesian_col_lp(mats, &w, eps)?;
            return Ok(Solved { value_row, value_col, x: clean(&x_raw, eps), ys });
        }
        ys.push(clean(&y, eps));
    }
    debug_assert_eq!(at, total);
    DUALS.fetch_add(1, Ordering::Relaxed);
    let value_col = (0..m)
        .map(|i| {
            sum_of(mats.iter().zip(&ys).zip(&w).map(|(((data, _, n), y), wk)| wk * dot(&data[i * n..(i + 1) * n], y)))
        })
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(Solved { value_row, value_col, x: clean(&x_raw, eps), ys })
}

/// `equilibrium.solve` by its two LPs, the game as given (IKA-470's way, `POKEURAOU_LP_PLAIN`).
fn solve_two_lps(payoff: &[f64], m: usize, n: usize, eps: f64) -> Result<Solved, Unsolved> {
    let (value_row, x_raw) =
        maximin(payoff, m, n).map_err(|why| Unsolved::Failed(format!("row LP failed: {why}")))?;
    // The column player minimises A: the row player of -A^T.
    let mut negated = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            negated[j * m + i] = -payoff[i * n + j];
        }
    }
    let (value_col_neg, y_raw) =
        maximin(&negated, n, m).map_err(|why| Unsolved::Failed(format!("row LP failed: {why}")))?;
    Ok(Solved {
        value_row,
        value_col: -value_col_neg,
        x: clean(&x_raw, eps),
        ys: vec![clean(&y_raw, eps)],
    })
}

/// `equilibrium.solve_bayesian`: `mats[k]` (m x n_k, row-major) against class k of weight
/// `weights[k]` (normalised here, as there).
pub fn solve_bayesian(
    mats: &[(Vec<f64>, usize, usize)],
    weights: &[f64],
    eps: f64,
) -> Result<Solved, Unsolved> {
    if mats.is_empty() {
        return Err(Unsolved::Invalid("no matrices to solve".into()));
    }
    let m = mats[0].1;
    if mats.iter().any(|(_, rows, _)| *rows != m) {
        return Err(Unsolved::Invalid("every class must offer us the same actions".into()));
    }
    for (data, rows, cols) in mats {
        if rows * cols == 0 || data.len() != rows * cols || data.iter().any(|v| !v.is_finite()) {
            return Err(Unsolved::Invalid("a payoff matrix is empty or non-finite".into()));
        }
    }
    if weights.len() != mats.len() {
        return Err(Unsolved::Invalid(format!("{} weights for {} matrices", weights.len(), mats.len())));
    }
    if weights.iter().cloned().fold(f64::INFINITY, f64::min) < 0.0 {
        return Err(Unsolved::Invalid("class weights must be non-negative".into()));
    }
    let (prune, one) = ways();
    if !prune && !one {
        return solve_bayesian_whole(mats, weights, eps);
    }
    solve_classes(mats, weights, eps, false, prune, one)
}

/// `equilibrium.solve_bayesian` by its two LPs, the games as given (checked by the caller;
/// IKA-470's way, `POKEURAOU_LP_PLAIN`).
fn solve_bayesian_whole(
    mats: &[(Vec<f64>, usize, usize)],
    weights: &[f64],
    eps: f64,
) -> Result<Solved, Unsolved> {
    let total_w = sum_f64(weights);
    let w: Vec<f64> = weights.iter().map(|v| v / total_w).collect();
    let (value_row, x, _) = bayesian_row_lp(mats, &w)?;
    let (value_col, ys) = bayesian_col_lp(mats, &w, eps)?;
    Ok(Solved { value_row, value_col, x: clean(&x[..mats[0].1], eps), ys })
}

/// `_bayesian_maximin` (`w` normalised): the value, the LP's solution (the row mix, not cleaned,
/// then each class's value) and the rows' duals.
fn bayesian_row_lp(mats: &[(Vec<f64>, usize, usize)], w: &[f64]) -> Result<(f64, Vec<f64>, Vec<f64>), Unsolved> {
    let m = mats[0].1;
    let k = mats.len();
    let total: usize = mats.iter().map(|(_, _, cols)| *cols).sum();
    // `_bayesian_maximin`: x_0..x_{m-1}, then v_0..v_{k-1}.
    {
        let cols = m + k;
        let mut c = vec![0.0; cols];
        for v in c.iter_mut().skip(m) {
            *v = -1.0;
        }
        let mut a = vec![0.0; (total + 1) * cols];
        let mut at = 0;
        for (index, (data, _, n)) in mats.iter().enumerate() {
            let scale = -w[index];
            for j in 0..*n {
                for i in 0..m {
                    a[(at + j) * cols + i] = scale * data[i * n + j];
                }
                a[(at + j) * cols + m + index] = 1.0;
            }
            at += n;
        }
        for i in 0..m {
            a[total * cols + i] = 1.0;
        }
        let (x, duals) = solve_lp_duals(&c, &a, total, &vec![0.0; total], &[1.0], m)
            .map_err(|why| Unsolved::Failed(format!("Bayesian row LP failed: {why}")))?;
        Ok((sum_f64(&x[m..]), x, duals))
    }
}

/// `_bayesian_minimax` (`w` normalised): the value and the cleaned column mixes.
fn bayesian_col_lp(mats: &[(Vec<f64>, usize, usize)], w: &[f64], eps: f64) -> Result<(f64, Vec<Vec<f64>>), Unsolved> {
    let m = mats[0].1;
    let k = mats.len();
    let columns: Vec<usize> = mats.iter().map(|(_, _, cols)| *cols).collect();
    let total: usize = columns.iter().sum();
    // `_bayesian_minimax`: y per class (concatenated), then u.
    {
        let cols = total + 1;
        let mut c = vec![0.0; cols];
        c[total] = 1.0;
        let mut a = vec![0.0; (m + k) * cols];
        let mut offset = 0;
        for (index, (data, _, n)) in mats.iter().enumerate() {
            for i in 0..m {
                for j in 0..*n {
                    a[i * cols + offset + j] = w[index] * data[i * n + j];
                }
            }
            offset += n;
        }
        for i in 0..m {
            a[i * cols + total] = -1.0;
        }
        let mut offset = 0;
        for (index, n) in columns.iter().enumerate() {
            for j in 0..*n {
                a[(m + index) * cols + offset + j] = 1.0;
            }
            offset += n;
        }
        let x = solve_lp(&c, &a, m, &vec![0.0; m], &vec![1.0; k], total)
            .map_err(|why| Unsolved::Failed(format!("Bayesian column LP failed: {why}")))?;
        let mut ys = Vec::with_capacity(k);
        let mut offset = 0;
        for n in &columns {
            ys.push(clean(&x[offset..offset + n], eps));
            offset += n;
        }
        Ok((x[total], ys))
    }
}

// ---------------------------------------------------------------------------
// The fold: a cell is the weighted sum of its leaves' values
// ---------------------------------------------------------------------------

/// The dot product of two vectors of one length, in four lanes.
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut lanes = [0.0f64; 4];
    let (xs, ys) = (x.chunks_exact(4), y.chunks_exact(4));
    let (tx, ty) = (xs.remainder(), ys.remainder());
    for (a, b) in xs.zip(ys) {
        for k in 0..4 {
            lanes[k] += a[k] * b[k];
        }
    }
    let tail: f64 = tx.iter().zip(ty).fold(0.0, |s, (a, b)| s + a * b);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + tail
}

/// A sub-game's matrix from its node's spans (`encoded_node::write_body`'s span block:
/// every span's weights, then rows, columns and lengths, then every span's leaf indices)
/// and the leaves' values, as `engine._folded` builds it (a span with no weights stays 0).
/// IKA-464: only the tests use it now, as the reference a belief node's folds are held to.
#[cfg(test)]
pub fn fold(
    block: &[u8],
    count: usize,
    total: usize,
    values: &[f64],
    m: usize,
    n: usize,
) -> Result<Vec<f64>, String> {
    let need = total * 8 + count * 12 + total * 4;
    if block.len() < need {
        return Err(format!("a span block of {} bytes for {count} spans of {total} leaves", block.len()));
    }
    let f64_at = |at: usize| f64::from_le_bytes(block[at..at + 8].try_into().unwrap());
    let u32_at = |at: usize| u32::from_le_bytes(block[at..at + 4].try_into().unwrap()) as usize;
    let weights_at = 0;
    let rows_at = total * 8;
    let cols_at = rows_at + count * 4;
    let lengths_at = cols_at + count * 4;
    let indices_at = lengths_at + count * 4;
    let mut payoff = vec![0.0; m * n];
    let mut start = 0;
    let mut xs: Vec<f64> = Vec::new();
    let mut ws: Vec<f64> = Vec::new();
    for s in 0..count {
        let (i, j, length) = (u32_at(rows_at + 4 * s), u32_at(cols_at + 4 * s), u32_at(lengths_at + 4 * s));
        let end = start + length;
        if end > total || i >= m || j >= n {
            return Err("a span outside its node".into());
        }
        if length > 0 {
            xs.clear();
            ws.clear();
            for t in start..end {
                let leaf = u32_at(indices_at + 4 * t);
                xs.push(*values.get(leaf).ok_or("a span's leaf past the values")?);
                ws.push(f64_at(weights_at + 8 * t));
            }
            payoff[i * n + j] = dot(&xs, &ws);
        }
        start = end;
    }
    Ok(payoff)
}

/// A cell whose turn stopped for a replacement (`fold.py`'s tree): chance is the weighted
/// mean of its parts, a replacement the option its chooser likes most.
pub enum FoldTree {
    Leaf(usize),
    Best(i64, Vec<FoldTree>),
    Avg(Vec<(f64, FoldTree)>),
}

/// JSON read with its numbers kept as text, for the fold trees: Python writes a weight as its
/// shortest round-trip text, and `str::parse::<f64>` (correctly rounded) reads back the double
/// the port first wrote -- serde_json's default reader is not always the nearest double.
enum Json<'a> {
    Num(&'a str),
    Arr(Vec<Json<'a>>),
    Obj(Vec<(&'a str, Json<'a>)>),
    Other,
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Reader<'a> {
    fn skip(&mut self) {
        let bytes = self.text.as_bytes();
        while self.at < bytes.len() && bytes[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.text.as_bytes().get(self.at).copied()
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.peek() == Some(byte) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("a fold tree's text: expected '{}' at {}", byte as char, self.at))
        }
    }

    fn string(&mut self) -> Result<&'a str, String> {
        self.expect(b'"')?;
        let bytes = self.text.as_bytes();
        let start = self.at;
        while self.at < bytes.len() && bytes[self.at] != b'"' {
            if bytes[self.at] == b'\\' {
                self.at += 1;
            }
            self.at += 1;
        }
        let end = self.at;
        self.expect(b'"')?;
        Ok(&self.text[start..end])
    }

    fn value(&mut self) -> Result<Json<'a>, String> {
        match self.peek() {
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.at += 1;
                    return Ok(Json::Arr(items));
                }
                loop {
                    items.push(self.value()?);
                    match self.peek() {
                        Some(b',') => self.at += 1,
                        _ => break,
                    }
                }
                self.expect(b']')?;
                Ok(Json::Arr(items))
            }
            Some(b'{') => {
                self.at += 1;
                let mut fields = Vec::new();
                if self.peek() == Some(b'}') {
                    self.at += 1;
                    return Ok(Json::Obj(fields));
                }
                loop {
                    let key = self.string()?;
                    self.expect(b':')?;
                    fields.push((key, self.value()?));
                    match self.peek() {
                        Some(b',') => self.at += 1,
                        _ => break,
                    }
                }
                self.expect(b'}')?;
                Ok(Json::Obj(fields))
            }
            Some(b'"') => {
                self.string()?;
                Ok(Json::Other)
            }
            Some(_) => {
                let bytes = self.text.as_bytes();
                let start = self.at;
                while self.at < bytes.len()
                    && !matches!(bytes[self.at], b',' | b']' | b'}')
                    && !bytes[self.at].is_ascii_whitespace()
                {
                    self.at += 1;
                }
                Ok(Json::Num(&self.text[start..self.at]))
            }
            None => Err("a fold tree's text ended early".into()),
        }
    }
}

fn number<T: std::str::FromStr>(value: &Json) -> Result<T, String> {
    match value {
        Json::Num(text) => text.parse::<T>().map_err(|_| format!("not a number: {text}")),
        _ => Err("a fold tree's number is missing".into()),
    }
}

fn field<'b, 'a>(fields: &'b [(&'a str, Json<'a>)], key: &str) -> Option<&'b Json<'a>> {
    fields.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
}

fn fold_tree_of(value: &Json) -> Result<FoldTree, String> {
    let Json::Obj(fields) = value else {
        return Err("a fold node is not an object".into());
    };
    if let Some(leaf) = field(fields, "leaf") {
        return Ok(FoldTree::Leaf(number::<usize>(leaf)?));
    }
    if let Some(chooser) = field(fields, "best") {
        let Some(Json::Arr(options)) = field(fields, "options") else {
            return Err("a choice without options".into());
        };
        return Ok(FoldTree::Best(
            number::<i64>(chooser)?,
            options.iter().map(fold_tree_of).collect::<Result<_, _>>()?,
        ));
    }
    let Some(Json::Arr(parts)) = field(fields, "avg") else {
        return Err("a fold node of no known kind".into());
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let Json::Arr(pair) = part else {
            return Err("a chance part is not a pair".into());
        };
        if pair.len() != 2 {
            return Err("a chance part is not a pair".into());
        }
        out.push((number::<f64>(&pair[0])?, fold_tree_of(&pair[1])?));
    }
    Ok(FoldTree::Avg(out))
}

/// A node's replacement cells, `[[row, column, tree], ...]`, as `json.dumps` wrote
/// `EncodedNode.folded` (the port's own `folded` read back by Python).
pub fn folded_cells(text: &str) -> Result<Vec<(usize, usize, FoldTree)>, String> {
    let mut reader = Reader { text, at: 0 };
    let Json::Arr(cells) = reader.value()? else {
        return Err("the folded cells are not a list".into());
    };
    let mut out = Vec::with_capacity(cells.len());
    for cell in &cells {
        let Json::Arr(parts) = cell else {
            return Err("a folded cell is not a list".into());
        };
        if parts.len() != 3 {
            return Err("a folded cell is not [row, column, tree]".into());
        }
        out.push((number::<usize>(&parts[0])?, number::<usize>(&parts[1])?, fold_tree_of(&parts[2])?));
    }
    Ok(out)
}

/// IKA-386: a fold tree as the port built it (`encoded_node`'s `turn_leaves`), not read back
/// from text: its weights are the doubles the header would have carried, and Python reads that
/// header's shortest round-trip text back to the same doubles.
pub fn fold_tree_from_value(value: &Value) -> Result<FoldTree, String> {
    let Some(fields) = value.as_object() else {
        return Err("a fold node is not an object".into());
    };
    if let Some(leaf) = fields.get("leaf") {
        return Ok(FoldTree::Leaf(leaf.as_u64().ok_or("a fold's leaf is not an index")? as usize));
    }
    if let Some(chooser) = fields.get("best") {
        let options = fields.get("options").and_then(Value::as_array).ok_or("a choice without options")?;
        return Ok(FoldTree::Best(
            chooser.as_i64().ok_or("a choice's chooser is not a number")?,
            options.iter().map(fold_tree_from_value).collect::<Result<_, _>>()?,
        ));
    }
    let parts = fields.get("avg").and_then(Value::as_array).ok_or("a fold node of no known kind")?;
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let pair = part.as_array().filter(|p| p.len() == 2).ok_or("a chance part is not a pair")?;
        out.push((pair[0].as_f64().ok_or("a chance weight is not a number")?, fold_tree_from_value(&pair[1])?));
    }
    Ok(FoldTree::Avg(out))
}

/// The sum of some floats, in order (0.0 when there are none).
pub fn sum_of(items: impl IntoIterator<Item = f64>) -> f64 {
    items.into_iter().fold(0.0, |s, v| s + v)
}

/// `fold.fold_value`: a tree collapsed against one value per leaf.
pub fn fold_value(tree: &FoldTree, values: &[f64]) -> Result<f64, String> {
    Ok(match tree {
        FoldTree::Leaf(index) => *values.get(*index).ok_or("a fold's leaf past the values")?,
        FoldTree::Best(chooser, options) => {
            let mut best: Option<f64> = None;
            for option in options {
                let v = fold_value(option, values)?;
                // Python's max / min: the first of the best, replaced only by a better one.
                best = Some(match best {
                    None => v,
                    Some(b) if (*chooser == 0 && v > b) || (*chooser != 0 && v < b) => v,
                    Some(b) => b,
                });
            }
            best.unwrap_or(0.0)
        }
        FoldTree::Avg(parts) => {
            let total = sum_of(parts.iter().map(|(w, _)| *w));
            if total <= 0.0 {
                0.0
            } else {
                let mut products = Vec::with_capacity(parts.len());
                for (w, part) in parts {
                    products.push(w * fold_value(part, values)?);
                }
                sum_of(products) / total
            }
        }
    })
}

// ---------------------------------------------------------------------------
// The wire: f64 arrays as base64 of their little-endian bytes
// ---------------------------------------------------------------------------

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    out
}

pub fn b64_decode(text: &str) -> Result<Vec<u8>, String> {
    let mut table = [255u8; 256];
    for (k, c) in B64.iter().enumerate() {
        table[*c as usize] = k as u8;
    }
    let raw = text.as_bytes();
    if raw.len() % 4 != 0 {
        return Err("base64 of a length not a multiple of 4".into());
    }
    let mut out = Vec::with_capacity(raw.len() / 4 * 3);
    for quad in raw.chunks(4) {
        let mut n = 0u32;
        let mut pad = 0;
        for &c in quad {
            n <<= 6;
            if c == b'=' {
                pad += 1;
            } else {
                let v = table[c as usize];
                if v == 255 || pad > 0 {
                    return Err("not base64".into());
                }
                n |= v as u32;
            }
        }
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

pub fn f64s(value: &Value) -> Result<Vec<f64>, String> {
    let text = value.as_str().ok_or("an array is not base64 text")?;
    let bytes = b64_decode(text)?;
    if bytes.len() % 8 != 0 {
        return Err("an f64 array of a length not a multiple of 8".into());
    }
    Ok(bytes.chunks(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
}

pub fn f64s_text(values: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    b64_encode(&bytes)
}

fn matrix(value: &Value) -> Result<(Vec<f64>, usize, usize), String> {
    let m = value["rows"].as_u64().ok_or("a game without rows")? as usize;
    let n = value["cols"].as_u64().ok_or("a game without cols")? as usize;
    let data = f64s(&value["data"])?;
    if data.len() != m * n {
        return Err(format!("{} values for a {m} x {n} game", data.len()));
    }
    Ok((data, m, n))
}

pub fn unsolved_json(why: Unsolved) -> Value {
    match why {
        Unsolved::Invalid(reason) => json!({ "invalid": reason }),
        Unsolved::Failed(reason) => json!({ "failed": reason }),
    }
}

/// `lp`: each game (`{"rows", "cols", "data"}`, or `{"bayes": [games], "weights"}`) solved.
pub fn lp_command(value: &Value) -> Value {
    let Some(games) = value["games"].as_array() else {
        return json!({ "fault": "`lp` without a list of games" });
    };
    let eps = value.get("eps").and_then(Value::as_f64).unwrap_or(1e-9);
    let before = LPS.load(Ordering::Relaxed);
    let (closed_before, shrunk_before) = (CLOSED.load(Ordering::Relaxed), SHRUNK.load(Ordering::Relaxed));
    let column_before = DEGENERATE.load(Ordering::Relaxed) + DUAL_MISSES.load(Ordering::Relaxed);
    let mut answers = Vec::with_capacity(games.len());
    for game in games {
        GAMES.fetch_add(1, Ordering::Relaxed);
        let solved = if let Some(classes) = game.get("bayes").and_then(Value::as_array) {
            let mats: Result<Vec<_>, String> = classes.iter().map(matrix).collect();
            let weights = f64s(&game["weights"]);
            match (mats, weights) {
                (Ok(mats), Ok(weights)) => solve_bayesian(&mats, &weights, eps),
                (Err(e), _) | (_, Err(e)) => return json!({ "fault": e }),
            }
        } else {
            match matrix(game) {
                Ok((data, m, n)) => solve(&data, m, n, eps),
                Err(e) => return json!({ "fault": e }),
            }
        };
        answers.push(match solved {
            Ok(s) => json!({
                "valueRow": s.value_row,
                "valueCol": s.value_col,
                "x": f64s_text(&s.x),
                "ys": s.ys.iter().map(|y| f64s_text(y)).collect::<Vec<_>>(),
            }),
            Err(why) => unsolved_json(why),
        });
    }
    json!({
        "kind": "lp",
        "answers": answers,
        "lps": LPS.load(Ordering::Relaxed) - before,
        "closed": CLOSED.load(Ordering::Relaxed) - closed_before,
        "shrunk": SHRUNK.load(Ordering::Relaxed) - shrunk_before,
        // The games whose column mix needed its own LP (a degenerate vertex, or duals that were
        // not a mix).
        "columnLps": DEGENERATE.load(Ordering::Relaxed) + DUAL_MISSES.load(Ordering::Relaxed) - column_before,
    })
}

/// The counters, for `parallel`'s report and the tests.
pub fn report() -> Value {
    json!({
        "lps": LPS.load(Ordering::Relaxed),
        "closed": CLOSED.load(Ordering::Relaxed),
        "shrunk": SHRUNK.load(Ordering::Relaxed),
        "duals": DUALS.load(Ordering::Relaxed),
        "dualMisses": DUAL_MISSES.load(Ordering::Relaxed),
        "degenerate": DEGENERATE.load(Ordering::Relaxed),
        "fallbacks": FALLBACKS.load(Ordering::Relaxed),
        "games": GAMES.load(Ordering::Relaxed),
        "ns": NS.iter().map(|n| n.load(Ordering::Relaxed)).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn Highs_getStringOptionValue(h: *const c_void, o: *const c_char, v: *mut c_char) -> HighsInt;
        fn Highs_getIntOptionValue(h: *const c_void, o: *const c_char, v: *mut HighsInt) -> HighsInt;
        fn Highs_getDoubleOptionValue(h: *const c_void, o: *const c_char, v: *mut f64) -> HighsInt;
    }

    /// (presolve, simplex_scale_strategy, primal and dual feasibility tolerance), read back.
    fn options_of(instance: &Instance) -> (String, HighsInt, f64, f64) {
        let name = |s: &'static [u8]| s.as_ptr() as *const c_char;
        let (mut scale, mut ptol, mut dtol) = (-1, -1.0, -1.0);
        let mut buf = [0 as c_char; 256];
        // SAFETY: a live instance, NUL-terminated names, the 256 bytes HiGHS may write.
        unsafe {
            Highs_getStringOptionValue(instance.0, name(b"presolve\0"), buf.as_mut_ptr());
            Highs_getIntOptionValue(instance.0, name(b"simplex_scale_strategy\0"), &mut scale);
            Highs_getDoubleOptionValue(instance.0, name(b"primal_feasibility_tolerance\0"), &mut ptol);
            Highs_getDoubleOptionValue(instance.0, name(b"dual_feasibility_tolerance\0"), &mut dtol);
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let presolve = buf[..end].iter().map(|&b| b as u8 as char).collect();
        (presolve, scale, ptol, dtol)
    }

    /// IKA-470: the fast options and scipy's give the same game value on a 12 x 12 game, and
    /// the fast options are the ones `solve_lp` runs first (the positive control: a build whose
    /// fast options were scipy's would also pass the value check, so the options are read back).
    #[test]
    fn fast_options_agree_with_scipys_on_the_value() {
        let (m, n) = (12usize, 12usize);
        let mut seed = 12345u64;
        let mut payoff = vec![0.0; m * n];
        for v in payoff.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((seed >> 33) % 1000) as f64 / 1000.0;
        }
        let cols = m + 1;
        let mut c = vec![0.0; cols];
        c[m] = -1.0;
        let mut a = vec![0.0; (n + 1) * cols];
        for j in 0..n {
            for i in 0..m {
                a[j * cols + i] = -payoff[i * n + j];
            }
            a[j * cols + m] = 1.0;
        }
        for i in 0..m {
            a[n * cols + i] = 1.0;
        }
        let zeros = vec![0.0; n];
        let fast = solve_lp_with(&c, &a, n, &zeros, &[1.0], m, true).unwrap().0;
        let slow = solve_lp_with(&c, &a, n, &zeros, &[1.0], m, false).unwrap().0;
        assert!((fast[m] - slow[m]).abs() < 1e-6, "{} against {}", fast[m], slow[m]);
        // The instance the thread kept after `solve_lp` carries the fast options.
        solve_lp(&c, &a, n, &zeros, &[1.0], m).unwrap();
        KEPT.with(|k| {
            let kept = k.borrow();
            assert_eq!(options_of(kept.as_ref().expect("a kept instance")), ("off".to_string(), 0, 1e-8, 1e-8));
        });
        // scipy's instance: presolve on, HiGHS's default scaling (2) and tolerance (1e-7).
        assert_eq!(options_of(&Instance::new(false)), ("on".to_string(), 2, 1e-7, 1e-7));
    }

    /// IKA-470: an LP the fast options fail is solved again with scipy's, and the answer is
    /// returned. The hook makes every fast solve fail; the positive control is the count of
    /// retries and that a build without the retry would return the error.
    #[test]
    fn a_failed_fast_solve_is_solved_again_with_scipys_options() {
        let (c, a, zeros) = ([0.0, -1.0], [-0.5, 1.0, -0.5, 1.0, 1.0, 0.0], [0.0, 0.0]);
        let before = FALLBACKS.load(Ordering::Relaxed);
        let plain = solve_lp(&c, &a, 2, &zeros, &[1.0], 1).unwrap();
        assert_eq!(FALLBACKS.load(Ordering::Relaxed), before, "no retry without the hook");
        FAIL_FAST.with(|f| f.set(true));
        assert!(solve_lp_with(&c, &a, 2, &zeros, &[1.0], 1, true).is_err(), "the hook fails fast");
        let again = solve_lp(&c, &a, 2, &zeros, &[1.0], 1);
        FAIL_FAST.with(|f| f.set(false));
        let again = again.expect("the retry answers");
        assert_eq!(FALLBACKS.load(Ordering::Relaxed), before + 1);
        assert!((again[1] - plain[1]).abs() < 1e-9, "{again:?} against {plain:?}");
    }

    #[test]
    fn matching_pennies_is_a_half_each() {
        let s = solve(&[1.0, 0.0, 0.0, 1.0], 2, 2, 1e-9).unwrap();
        assert!((s.value() - 0.5).abs() < 1e-12);
        assert!((s.x[0] - 0.5).abs() < 1e-9 && (s.ys[0][1] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn a_dominated_row_gets_nothing() {
        // Row 1 is worse than row 0 everywhere.
        let s = solve(&[0.9, 0.6, 0.1, 0.2], 2, 2, 1e-9).unwrap();
        assert_eq!(s.x, vec![1.0, 0.0]);
        assert!((s.value() - 0.6).abs() < 1e-12);
        assert_eq!(s.ys[0], vec![0.0, 1.0]);
    }

    #[test]
    fn one_class_bayesian_is_the_plain_game() {
        let payoff = [0.3, 0.8, 0.6, 0.2, 0.5, 0.4];
        let plain = solve(&payoff, 2, 3, 1e-9).unwrap();
        let bayes = solve_bayesian(&[(payoff.to_vec(), 2, 3)], &[1.0], 1e-9).unwrap();
        assert!((plain.value() - bayes.value()).abs() < 1e-12);
    }

    #[test]
    fn invalid_games_are_refused_as_python_refuses_them() {
        assert!(matches!(solve(&[], 0, 0, 1e-9), Err(Unsolved::Invalid(_))));
        assert!(matches!(solve(&[f64::NAN], 1, 1, 1e-9), Err(Unsolved::Invalid(_))));
    }

    #[test]
    fn the_tree_folds_as_fold_py() {
        assert_eq!(sum_of([]), 0.0);
        let tree = FoldTree::Avg(vec![
            (0.25, FoldTree::Leaf(0)),
            (0.75, FoldTree::Best(1, vec![FoldTree::Leaf(1), FoldTree::Leaf(2)])),
        ]);
        let v = fold_value(&tree, &[0.2, 0.9, 0.4]).unwrap();
        assert_eq!(v, sum_of([0.25 * 0.2, 0.75 * 0.4]) / 1.0);
        assert_eq!(fold_value(&FoldTree::Best(0, vec![]), &[]).unwrap(), 0.0);
        // As `json.dumps` writes `EncodedNode.folded`: the weights read back to the bit.
        let text = r#"[[1, 0, {"avg": [[0.1, {"leaf": 0}], [2.5e-05, {"best": 1, "options": [{"leaf": 1}, {"leaf": 2}]}]]}]]"#;
        let cells = folded_cells(text).unwrap();
        assert_eq!((cells[0].0, cells[0].1), (1, 0));
        let v = fold_value(&cells[0].2, &[0.2, 0.9, 0.4]).unwrap();
        assert_eq!(v, sum_of([0.1 * 0.2, 2.5e-05 * 0.4]) / sum_of([0.1, 2.5e-05]));
        // IKA-386: the same tree as the port built it, not read back from text.
        let built: Value = serde_json::from_str(text).unwrap();
        let from_value = fold_tree_from_value(&built[0][2]).unwrap();
        assert_eq!(fold_value(&from_value, &[0.2, 0.9, 0.4]).unwrap().to_bits(), v.to_bits());
    }

    #[test]
    fn base64_round_trips() {
        for len in 0..40 {
            let bytes: Vec<u8> = (0..len).map(|k| (k * 37 + 11) as u8).collect();
            assert_eq!(b64_decode(&b64_encode(&bytes)).unwrap(), bytes);
        }
        assert_eq!(b64_encode(b"Man"), "TWFu");
        assert_eq!(b64_encode(b"Ma"), "TWE=");
    }

    #[test]
    fn sum_and_dot_of_small_vectors() {
        assert_eq!(sum_f64(&[]), 0.0);
        assert_eq!(sum_f64(&[0.5, 0.25, 0.125]), 0.875);
        // Every length around the four lanes: the dot is the exact sum of the products here.
        for n in 0..40 {
            let x: Vec<f64> = (0..n).map(|k| k as f64 * 0.5).collect();
            let y: Vec<f64> = (0..n).map(|k| (k % 5) as f64).collect();
            let want: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
            assert_eq!(dot(&x, &y), want, "length {n}");
        }
    }

    #[test]
    fn the_fold_skips_an_empty_span_and_weighs_the_rest() {
        // Two spans: (0, 0) of leaves [1, 0] weights [0.25, 0.75]; (1, 1) empty.
        let mut block = Vec::new();
        for w in [0.25f64, 0.75] {
            block.extend_from_slice(&w.to_le_bytes());
        }
        for v in [0u32, 1] {
            block.extend_from_slice(&v.to_le_bytes()); // rows
        }
        for v in [0u32, 1] {
            block.extend_from_slice(&v.to_le_bytes()); // cols
        }
        for v in [2u32, 0] {
            block.extend_from_slice(&v.to_le_bytes()); // lengths
        }
        for v in [1u32, 0] {
            block.extend_from_slice(&v.to_le_bytes()); // indices
        }
        let payoff = fold(&block, 2, 2, &[0.4, 0.8], 2, 2).unwrap();
        let first = 0.75f64.mul_add(0.4, 0.25f64.mul_add(0.8, 0.0));
        assert_eq!(payoff, vec![first, 0.0, 0.0, 0.0]);
    }

    /// A small generator of games: values in [0, 1), rounded to tenths when `ties`.
    fn random_matrix(seed: &mut u64, m: usize, n: usize, ties: bool) -> Vec<f64> {
        (0..m * n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((*seed >> 11) as f64) / (1u64 << 53) as f64;
                if ties { (v * 10.0).floor() / 10.0 } else { v }
            })
            .collect()
    }

    /// How far `s` is from an equilibrium of the Bayesian game `mats` (weights `w`, normalised)
    /// of value `v`: the worse of what the row mix and the columns' mixes give up against `v`.
    fn equilibrium_gap(mats: &[(Vec<f64>, usize, usize)], w: &[f64], s: &Solved, v: f64) -> f64 {
        let total = sum_f64(w);
        let m = mats[0].1;
        let mut row_guarantee = 0.0;
        let mut col_rows = vec![0.0; m];
        for (((data, _, n), y), wk) in mats.iter().zip(&s.ys).zip(w) {
            let wk = wk / total;
            let worst = (0..*n)
                .map(|j| (0..m).map(|i| s.x[i] * data[i * n + j]).sum::<f64>())
                .fold(f64::INFINITY, f64::min);
            row_guarantee += wk * worst;
            for (i, r) in col_rows.iter_mut().enumerate() {
                *r += wk * (0..*n).map(|j| data[i * n + j] * y[j]).sum::<f64>();
            }
        }
        let col_guarantee = col_rows.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (v - row_guarantee).max(col_guarantee - v)
    }

    /// `f` the IKA-470 way: the whole game, two LPs.
    fn whole<T>(f: impl FnOnce() -> T) -> T {
        set_ways(Some((false, false)));
        let out = f();
        set_ways(None);
        out
    }

    /// IKA-474: with the dominated rows and columns removed, the column mixes read from the row
    /// LP's duals, or both, `solve` and `solve_bayesian` give the IKA-470 way's value (1e-7: the
    /// LPs' tolerance is 1e-8) and strategies that are an equilibrium of the whole game, on games
    /// with ties, a dominating row and a dominated column. The positive control: the counters
    /// show games answered without HiGHS, games whose LPs shrank and mixes read from duals, and
    /// the check refuses a strategy that is not an equilibrium.
    #[test]
    fn pruned_games_keep_the_value_and_an_equilibrium() {
        let mut seed = 474u64;
        let (closed0, shrunk0) = (CLOSED.load(Ordering::Relaxed), SHRUNK.load(Ordering::Relaxed));
        let (mut closed, mut shrunk, mut duals) = (0, 0, 0);
        for g in 0..400 {
            let m = 1 + (g % 9);
            let classes = if g % 2 == 0 { 1 } else { 1 + (g / 2) % 4 };
            let ties = g % 3 == 0;
            let mut mats = Vec::new();
            for k in 0..classes {
                let n = 1 + (g * 7 + k * 3) % 11;
                let mut data = random_matrix(&mut seed, m, n, ties);
                if g % 5 == 0 && m > 1 {
                    // Row 0 dominates every other row.
                    for j in 0..n {
                        data[j] = (0..m).map(|i| data[i * n + j]).fold(f64::NEG_INFINITY, f64::max);
                    }
                }
                if g % 7 == 0 && n > 1 {
                    // Column n - 1 is dominated (at least as large as column 0 everywhere).
                    for i in 0..m {
                        data[i * n + n - 1] = data[i * n] + 0.05;
                    }
                }
                mats.push((data, m, n));
            }
            let w: Vec<f64> = (0..classes).map(|k| 0.5 + k as f64).collect();
            let run = || {
                if classes == 1 {
                    let (data, m, n) = &mats[0];
                    solve(data, *m, *n, 1e-9).unwrap()
                } else {
                    solve_bayesian(&mats, &w, 1e-9).unwrap()
                }
            };
            let reference = whole(run);
            let v = reference.value();
            for ways in [(true, true), (true, false), (false, true)] {
                let (c0, s0, d0) =
                    (CLOSED.load(Ordering::Relaxed), SHRUNK.load(Ordering::Relaxed), DUALS.load(Ordering::Relaxed));
                set_ways(Some(ways));
                let got = run();
                set_ways(None);
                if ways == (true, true) {
                    closed += CLOSED.load(Ordering::Relaxed) - c0;
                    shrunk += SHRUNK.load(Ordering::Relaxed) - s0;
                    duals += DUALS.load(Ordering::Relaxed) - d0;
                }
                assert!((got.value() - v).abs() < 1e-7, "game {g} {ways:?}: {} against {v}", got.value());
                assert!((got.value_row - got.value_col).abs() < 1e-7, "game {g} {ways:?}");
                let gap = equilibrium_gap(&mats, &w, &got, v);
                assert!(gap < 1e-7, "game {g} {ways:?}: the strategies give up {gap}");
                assert_eq!(got.x.len(), m);
                assert!((sum_f64(&got.x) - 1.0).abs() < 1e-12);
                for (y, (_, _, n)) in got.ys.iter().zip(&mats) {
                    assert_eq!(y.len(), *n);
                    assert!((sum_f64(y) - 1.0).abs() < 1e-12);
                }
            }
        }
        assert!(closed > 50 && shrunk > 50 && duals > 50, "closed {closed}, shrunk {shrunk}, duals {duals}");
        assert!(CLOSED.load(Ordering::Relaxed) - closed0 >= closed);
        assert!(SHRUNK.load(Ordering::Relaxed) - shrunk0 >= shrunk);
        // The check can fail: matching pennies' pure strategies give up a half.
        let pennies = vec![(vec![1.0, 0.0, 0.0, 1.0], 2, 2)];
        let pure = Solved { value_row: 0.5, value_col: 0.5, x: vec![1.0, 0.0], ys: vec![vec![1.0, 0.0]] };
        assert!(equilibrium_gap(&pennies, &[1.0], &pure, 0.5) > 0.4);
    }

    /// IKA-474: a 2 x 2 game with no saddle is answered without HiGHS, as the LPs answer it; a
    /// game with a saddle loses its dominated row and column and is answered pure.
    #[test]
    fn small_games_are_answered_without_highs() {
        let lps = || THREAD_LPS.with(|n| n.get());
        let before = lps();
        let s = solve(&[0.8, 0.2, 0.3, 0.6], 2, 2, 1e-9).unwrap();
        let reference = whole(|| solve(&[0.8, 0.2, 0.3, 0.6], 2, 2, 1e-9)).unwrap();
        assert_eq!(lps() - before, 2, "only the reference ran HiGHS");
        // x = (0.6 - 0.3) / 0.9, y = (0.6 - 0.2) / 0.9, value (0.48 - 0.06) / 0.9.
        assert!((s.x[0] - 1.0 / 3.0).abs() < 1e-12 && (s.ys[0][0] - 4.0 / 9.0).abs() < 1e-12);
        assert!((s.value() - 0.42 / 0.9).abs() < 1e-12);
        assert!((s.value() - reference.value()).abs() < 1e-8);
        assert!((s.x[0] - reference.x[0]).abs() < 1e-7 && (s.ys[0][0] - reference.ys[0][0]).abs() < 1e-7);
        // Row 1 is dominated, then column 0: the saddle (0, 1).
        let before = lps();
        let s = solve(&[0.9, 0.6, 0.1, 0.2], 2, 2, 1e-9).unwrap();
        assert_eq!(lps(), before);
        assert_eq!((s.x.clone(), s.ys[0].clone(), s.value()), (vec![1.0, 0.0], vec![0.0, 1.0], 0.6));
        // One row against three classes: each class's smallest column.
        let mats = vec![(vec![0.3, 0.1], 1, 2), (vec![0.5], 1, 1), (vec![0.9, 0.4, 0.7], 1, 3)];
        let s = solve_bayesian(&mats, &[1.0, 1.0, 2.0], 1e-9).unwrap();
        assert_eq!(lps(), before);
        assert_eq!(s.ys, vec![vec![0.0, 1.0], vec![1.0], vec![0.0, 1.0, 0.0]]);
        assert!((s.value() - (0.25 * 0.1 + 0.25 * 0.5 + 0.5 * 0.4)).abs() < 1e-15);
        // The control: the IKA-470 way runs both LPs for each.
        let before = lps();
        whole(|| solve_bayesian(&mats, &[1.0, 1.0, 2.0], 1e-9)).unwrap();
        assert_eq!(lps() - before, 2);
    }

    /// IKA-474: a game and its mirror (-A^T, the other seat's view) end on the same equilibrium,
    /// to the bit, on games with ties (many equilibria), of one class and through `solve`. The
    /// control: the IKA-470 way is mirror-exact as well (its column LP is the mirror's row LP),
    /// and without the shared orientation the duals' vertex differs on some of these games.
    #[test]
    fn a_game_and_its_mirror_end_on_one_equilibrium() {
        let mut seed = 4741u64;
        let mirror = |a: &[f64], m: usize, n: usize| {
            let mut t = vec![0.0; m * n];
            for i in 0..m {
                for j in 0..n {
                    t[j * m + i] = -a[i * n + j];
                }
            }
            t
        };
        let mut differ_unshared = 0;
        for g in 0..300 {
            let (m, n) = (2 + g % 7, 2 + (g / 7) % 7);
            let a = random_matrix(&mut seed, m, n, true);
            let b = mirror(&a, m, n);
            let (s, t) = (solve(&a, m, n, 1e-9).unwrap(), solve(&b, n, m, 1e-9).unwrap());
            assert_eq!(s.x, t.ys[0], "game {g}");
            assert_eq!(s.ys[0], t.x, "game {g}");
            assert_eq!((s.value_row, s.value_col), (-t.value_col, -t.value_row), "game {g}");
            let bayes = solve_bayesian(&[(a.clone(), m, n)], &[1.0], 1e-9).unwrap();
            let bayes_t = solve_bayesian(&[(b.clone(), n, m)], &[1.0], 1e-9).unwrap();
            assert_eq!(bayes.x, bayes_t.ys[0], "game {g}");
            let (p, q) = whole(|| (solve(&a, m, n, 1e-9).unwrap(), solve(&b, n, m, 1e-9).unwrap()));
            assert_eq!(p.x, q.ys[0], "game {g}, the IKA-470 way");
            // Both orientations solved as given (what the shared orientation replaces).
            let (u, v) = (
                solve_oriented(&[(a.clone(), m, n)], &[1.0], 1e-9, true, true, true).unwrap(),
                solve_oriented(&[(b.clone(), n, m)], &[1.0], 1e-9, true, true, true).unwrap(),
            );
            if u.x != v.ys[0] || u.ys[0] != v.x {
                differ_unshared += 1;
            }
        }
        assert!(differ_unshared > 0, "no game tells the orientations apart");
    }

    /// IKA-474: a game with nothing dominated runs one LP, and the column mix read from its duals
    /// is the column LP's (rock-paper-scissors has one equilibrium); the IKA-470 way runs two.
    #[test]
    fn the_column_mix_comes_from_the_row_lps_duals() {
        let lps = || THREAD_LPS.with(|n| n.get());
        // Rock-paper-scissors, shifted and skewed so the mixes are not uniform.
        let payoff = [0.5, 0.2, 0.9, 0.8, 0.5, 0.3, 0.1, 0.7, 0.5];
        let (d0, before) = (DUALS.load(Ordering::Relaxed), lps());
        let s = solve(&payoff, 3, 3, 1e-9).unwrap();
        assert_eq!(lps() - before, 1);
        assert!(DUALS.load(Ordering::Relaxed) > d0);
        let before = lps();
        let reference = whole(|| solve(&payoff, 3, 3, 1e-9)).unwrap();
        assert_eq!(lps() - before, 2);
        assert!((s.value_col - reference.value_col).abs() < 1e-8, "{} against {}", s.value_col, reference.value_col);
        for (a, b) in s.ys[0].iter().zip(&reference.ys[0]) {
            assert!((a - b).abs() < 1e-7, "{:?} against {:?}", s.ys[0], reference.ys[0]);
        }
        assert!(s.ys[0].iter().all(|p| *p > 0.1), "a mixed answer: {:?}", s.ys[0]);
    }
}
