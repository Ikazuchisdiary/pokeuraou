//! IKA-461: the value net's forward pass on the GPU, for the Rust inference server.
//!
//! `cudarc` loads the driver, NVRTC and cuBLAS at run time (`dynamic-loading`), so the
//! build needs no CUDA toolkit; the DLLs are CUDA 12's, found on `PATH` (the server puts
//! `--dll-dir` there first; the launcher passes the `.venv`'s `torch/lib`). The kernels are
//! `infer.cu`, compiled by NVRTC for the card's architecture at start-up.
//!
//! A *slot* is one stream with its own cuBLAS handle, buffers and CUDA Graphs. A request
//! takes a slot, copies its rows into the slot's pinned memory, replays the graph of the
//! row count's bucket (host-to-device copies, every kernel of every net of the arm, and the
//! copy of the answers back are all in the graph) and sleeps on a blocking-sync event until
//! the card is done. Rows between the request's and its bucket's size are whatever the
//! slot held before: they are computed and thrown away.
//!
//! IKA-FJ: an ensemble's members can run at once. A slot then has a side stream (a *lane*, with
//! its own cuBLAS handle, workspace and activations) for each member past the first; the graph
//! forks after the inputs are copied in, runs member j on lane j, and joins before the members'
//! logits are averaged on the slot's own stream -- the same kernels into the same places as one
//! member after another, so the same bits (`ForkJoin`, `infer-bench`).

use crate::rnet::RNet;
use cudarc::cublas::{result as bres, sys as bsys, CudaBlas};
use cudarc::driver::sys as dsys;
use cudarc::driver::{
    result as dres, CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaSlice, CudaStream,
    DevicePtr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::collections::HashMap;
use std::sync::Arc;

const KERNELS: &str = include_str!("infer.cu");

/// Phase C-2: microseconds a request polls its completion event before the blocking wait
/// (`POKEURAOU_INFER_SPIN_US`, read once; 0, the default: the blocking wait alone; clamped at
/// 10 ms so a failed/stuck launch still surfaces through `synchronize`). Polling changes when
/// the thread wakes, never what the card computed.
const MAX_SPIN_US: u64 = 10_000;

fn spin_us() -> u64 {
    static SPIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SPIN.get_or_init(|| {
        std::env::var("POKEURAOU_INFER_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .min(MAX_SPIN_US)
    })
}

/// Waits for `event` (recorded after a request's work): polled for `spin_us`, then the
/// blocking-sync wait (which also reports a failed launch).
fn wait_event(event: &CudaEvent) -> Result<(), String> {
    let spin = spin_us();
    if spin > 0 {
        let started = std::time::Instant::now();
        let limit = std::time::Duration::from_micros(spin);
        while started.elapsed() < limit {
            if event.is_complete() {
                return Ok(());
            }
            std::hint::spin_loop();
        }
    }
    event.synchronize().map_err(|e| e.to_string())
}

/// Most rows one graph handles; longer requests are cut here.
pub const MAX_ROWS: usize = 4096;

/// The rows a graph is captured for: 64-row steps up to 1,024, then 256-row steps.
pub fn bucket_rows(bucket: usize) -> usize {
    if bucket < 16 {
        (bucket + 1) * 64
    } else {
        1024 + (bucket - 15) * 256
    }
}

pub const BUCKETS: usize = 16 + (MAX_ROWS - 1024) / 256;

pub fn bucket_of(rows: usize) -> usize {
    debug_assert!(rows >= 1 && rows <= MAX_ROWS);
    if rows <= 1024 {
        (rows - 1) / 64
    } else {
        15 + (rows - 1024).div_ceil(256)
    }
}

/// The shape of a row of the encoder's arrays (`encode::Widths`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub m: usize,
    pub wm: usize,
    pub ws: usize,
    pub wf: usize,
}

impl Geometry {
    /// Bytes of one row of each of the eight arrays, in `inference.ARRAYS` order.
    pub fn row_bytes(&self) -> [usize; 8] {
        let t = 2 * self.m;
        [t * 4, t * 4, t * 4, t * 4 * 4, t * self.wm * 4, t * 4, 2 * self.ws * 4, self.wf * 4]
    }
}

struct Dims {
    sd: usize,
    ad: usize,
    id: usize,
    md: usize,
    mon: usize,
    side: usize,
    head: usize,
    /// Hidden layers of the value head (`ValueConfig.head_layers`; 2 when the header has none).
    head_layers: usize,
    mon_cut: usize,
    side_cut: usize,
    field_cut: usize,
    id_lo: usize,
    n_ids: usize,
    active: usize,
    mon_in: usize,
    pooled: usize,
    head_in: usize,
    vocab: [usize; 4],
}

/// One net's weights on the card, as raw device pointers kept alive by `_hold`.
pub struct Net {
    dims: Dims,
    ptr: HashMap<String, u64>,
    /// "trunk." for a Q or VPQ file (the value net is its trunk), "" for a value net.
    prefix: &'static str,
    _hold: Vec<CudaSlice<f32>>,
    pub source: String,
}

impl Net {
    pub fn upload(stream: &Arc<CudaStream>, rnet: &RNet) -> Result<Net, String> {
        let h = &rnet.header;
        let num = |path: &[&str]| -> Result<usize, String> {
            let mut v = h;
            for key in path {
                v = v.get(*key).ok_or(format!("the .rnet header has no `{}`", path.join(".")))?;
            }
            v.as_u64().map(|n| n as usize).ok_or(format!("`{}` is not a number", path.join(".")))
        };
        let mut ptr = HashMap::new();
        let mut hold = Vec::new();
        for (name, (_shape, values)) in &rnet.tensors {
            let dev = stream.memcpy_stod(values).map_err(|e| e.to_string())?;
            ptr.insert(name.clone(), dev.device_ptr(stream).0);
            hold.push(dev);
        }
        // A Q file's trunk is under "trunk." and has no value head to read; a VPQ file's
        // (Milestone 2A-1) is under "trunk." with its value head.
        let kind = h.get("kind").and_then(|k| k.as_str());
        let is_q = kind == Some("q");
        let prefix: &'static str = if matches!(kind, Some("q") | Some("vpq")) { "trunk." } else { "" };
        let vocab = |name: &str| {
            rnet.tensors.get(&format!("{prefix}{name}")).map(|t| t.0[0]).ok_or(format!("no tensor {prefix}{name}"))
        };
        let dims = Dims {
            sd: num(&["dims", "species"])?,
            ad: num(&["dims", "ability"])?,
            id: num(&["dims", "item"])?,
            md: num(&["dims", "move"])?,
            mon: num(&["dims", "mon"])?,
            side: num(&["dims", "side"])?,
            head: num(&["dims", "head"])?,
            head_layers: match h.get("head_layers") {
                None => 2,
                Some(v) => v.as_u64().map(|n| n as usize).ok_or("`head_layers` is not a number")?,
            },
            mon_cut: num(&["mon_cut"])?,
            side_cut: num(&["side_cut"])?,
            field_cut: num(&["field_cut"])?,
            id_lo: num(&["id_lo"])?,
            n_ids: num(&["n_ids"])?,
            active: num(&["active_feature"])?,
            mon_in: num(&["mon_in"])?,
            pooled: num(&["pooled"])?,
            head_in: num(&["head_in"])?,
            vocab: [
                vocab("species.weight")?,
                vocab("ability.weight")?,
                vocab("item.weight")?,
                vocab("move.weight")?,
            ],
        };
        if dims.mon > 256 || dims.side > 256 || dims.head > 256 {
            return Err("a layer wider than 256 needs a wider block in infer.cu".into());
        }
        let trunk = ["mon_mlp.0.weight", "mon_mlp.1.weight", "mon_mlp.3.weight", "mon_mlp.4.weight",
            "side_mlp.0.weight", "side_mlp.1.weight"];
        if dims.head_layers < 2 {
            return Err(format!("head_layers {}: the value head has at least 2 hidden layers", dims.head_layers));
        }
        // hidden layer k is the Linear `head.{4k}` and the LayerNorm `head.{4k+1}`; the
        // final Linear is `head.{4 * head_layers}` (`value.ValueNet.head`).
        let mut head: Vec<String> = Vec::new();
        for layer in 0..dims.head_layers {
            for part in ["weight", "bias"] {
                head.push(format!("head.{}.{part}", 4 * layer));
                head.push(format!("head.{}.{part}", 4 * layer + 1));
            }
        }
        head.push(format!("head.{}.weight", 4 * dims.head_layers));
        head.push(format!("head.{}.bias", 4 * dims.head_layers));
        let trunk: Vec<String> = trunk.iter().map(|s| s.to_string()).collect();
        for name in trunk.iter().chain(if is_q { [].iter() } else { head.iter() }) {
            if !ptr.contains_key(&format!("{prefix}{name}")) {
                return Err(format!("the .rnet has no tensor {prefix}{name}"));
            }
        }
        Ok(Net { dims, ptr, prefix, _hold: hold, source: rnet.source.clone() })
    }

    /// A trunk tensor's device pointer (a Q file's trunk is under "trunk.").
    fn w(&self, name: &str) -> u64 {
        self.ptr[&format!("{}{name}", self.prefix)]
    }

    /// A tensor by its full name (the Q's own layers).
    pub fn raw(&self, name: &str) -> u64 {
        *self.ptr.get(name).unwrap_or_else(|| panic!("the .rnet has no tensor {name}"))
    }
}

pub struct Kernels {
    mon_features: CudaFunction,
    bias_ln_gelu: CudaFunction,
    pool: CudaFunction,
    head_input: CudaFunction,
    head_final: CudaFunction,
    finalize: CudaFunction,
    add_bias: CudaFunction,
    props_pool: CudaFunction,
    attend: CudaFunction,
    ln_residual: CudaFunction,
    action_input: CudaFunction,
    slot_sum: CudaFunction,
    pair_matrix: CudaFunction,
    vp_action_input: CudaFunction,
    vp_slot_sum: CudaFunction,
    bias_gelu: CudaFunction,
    row_logit: CudaFunction,
    logit_mean: CudaFunction,
}

/// The versions of the libraries this process loaded, for the start-up line.
pub struct Versions {
    pub driver: i32,
    pub nvrtc: (i32, i32),
    pub cublas: i32,
    pub device: String,
    pub capability: (i32, i32),
}

pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub kernels: Kernels,
    pub versions: Versions,
}

fn arch_of(cc: (i32, i32)) -> &'static str {
    match cc {
        (12, 0) => "sm_120",
        (10, 0) => "sm_100",
        (9, 0) => "sm_90",
        (8, 9) => "sm_89",
        (8, 6) => "sm_86",
        (8, 0) => "sm_80",
        _ => "compute_80",
    }
}

impl Gpu {
    pub fn new(ordinal: usize) -> Result<Gpu, String> {
        let ctx = CudaContext::new(ordinal).map_err(|e| format!("CUDA driver: {e}"))?;
        // One stream per slot and no cross-stream use of a buffer: the tracking only gets in the
        // way of capturing a graph.
        unsafe { ctx.disable_event_tracking() };
        let capability = ctx.compute_capability().map_err(|e| e.to_string())?;
        let device = ctx.name().map_err(|e| e.to_string())?;
        let mut driver = 0i32;
        unsafe { dsys::cuDriverGetVersion(&mut driver) };
        let (mut nvrtc_major, mut nvrtc_minor) = (0i32, 0i32);
        unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut nvrtc_major, &mut nvrtc_minor) };
        if nvrtc_major != 12 {
            return Err(format!(
                "NVRTC {nvrtc_major}.{nvrtc_minor} was loaded; this server was written against \
                 CUDA 12's (the torch 2.11+cu128 DLLs): pass --dll-dir of that folder"
            ));
        }
        let opts = CompileOptions { arch: Some(arch_of(capability)), ..Default::default() };
        let ptx = compile_ptx_with_opts(KERNELS, opts).map_err(|e| format!("NVRTC: {e}"))?;
        let module = ctx.load_module(ptx).map_err(|e| e.to_string())?;
        let f = |name: &str| module.load_function(name).map_err(|e| format!("{name}: {e}"));
        let kernels = Kernels {
            mon_features: f("mon_features")?,
            bias_ln_gelu: f("bias_ln_gelu")?,
            pool: f("pool")?,
            head_input: f("head_input")?,
            head_final: f("head_final")?,
            finalize: f("finalize")?,
            add_bias: f("add_bias")?,
            props_pool: f("props_pool")?,
            attend: f("attend")?,
            ln_residual: f("ln_residual")?,
            action_input: f("action_input")?,
            slot_sum: f("slot_sum")?,
            pair_matrix: f("pair_matrix")?,
            vp_action_input: f("vp_action_input")?,
            vp_slot_sum: f("vp_slot_sum")?,
            bias_gelu: f("bias_gelu")?,
            row_logit: f("row_logit")?,
            logit_mean: f("logit_mean")?,
        };
        let stream = ctx.new_stream().map_err(|e| e.to_string())?;
        let blas = CudaBlas::new(stream).map_err(|e| format!("cuBLAS: {e}"))?;
        let mut cublas = 0i32;
        unsafe { bsys::cublasGetVersion_v2(*blas.handle(), &mut cublas) };
        if cublas / 10000 != 12 {
            return Err(format!("cuBLAS {cublas} was loaded; CUDA 12's is expected (--dll-dir)"));
        }
        Ok(Gpu {
            ctx,
            kernels,
            versions: Versions {
                driver,
                nvrtc: (nvrtc_major, nvrtc_minor),
                cublas,
                device,
                capability,
            },
        })
    }
}

/// Raw pinned host memory.
struct Pinned {
    ptr: *mut u8,
    len: usize,
}

impl Pinned {
    fn new(len: usize) -> Result<Pinned, String> {
        let ptr = unsafe { dres::malloc_host(len.max(64), 0) }.map_err(|e| e.to_string())? as *mut u8;
        unsafe { std::ptr::write_bytes(ptr, 0, len.max(64)) };
        Ok(Pinned { ptr, len })
    }
    fn slice_mut(&mut self, from: usize, n: usize) -> &mut [u8] {
        assert!(from + n <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(from), n) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe {
            let _ = dres::free_host(self.ptr as *mut _);
        }
    }
}

/// IKA-FJ: when an ensemble's members run at once on a slot's side streams (fork-join) rather than
/// one after another on its own stream (the road before fork-join). Both give the same bits: each
/// member runs the same kernels on the same rows into its own buffers, and the members' logits are
/// averaged by the same kernel on the slot's stream after the join.
///
/// `POKEURAOU_FORK_JOIN`: `auto` (unset) at once for value graphs of `FORK_MIN_ROWS` rows or more
/// and every VP graph; `1` at once always; `0` never. On an RTX 5070 under WDDM a graph's branches
/// cost about 90 us at the 64-row bucket, more than the second net's 70 us they hide, and win from
/// 128 rows (`infer-bench`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ForkJoin {
    Off,
    Auto,
    On,
}

/// The smallest value bucket `ForkJoin::Auto` runs at once.
pub const FORK_MIN_ROWS: usize = 128;
/// The largest value bucket that runs at once, and the rows a side stream's activations hold: past
/// it the members fill the card one at a time (1.5% at 4,096 rows against 12% at 1,024), and a
/// lane sized for MAX_ROWS would double a slot's memory.
pub const FORK_MAX_ROWS: usize = 1024;
/// The largest VP actions bucket that runs at once, and the actions a side stream's activations
/// hold (4% at 16,384 actions against 14% at 64; a `vp_batch` averages about 750).
pub const VP_FORK_MAX_ACTS: usize = 4096;

impl ForkJoin {
    pub fn from_env() -> Result<ForkJoin, String> {
        match std::env::var("POKEURAOU_FORK_JOIN").as_deref() {
            Err(_) | Ok("") | Ok("auto") => Ok(ForkJoin::Auto),
            Ok("1") => Ok(ForkJoin::On),
            Ok("0") => Ok(ForkJoin::Off),
            Ok(other) => Err(format!("POKEURAOU_FORK_JOIN is {other:?}; it takes auto, 0 or 1")),
        }
    }

    /// The smallest value graph that runs at once (`usize::MAX`: none).
    pub fn value_min_rows(self) -> usize {
        match self {
            ForkJoin::Off => usize::MAX,
            ForkJoin::Auto => FORK_MIN_ROWS,
            ForkJoin::On => 0,
        }
    }

    /// Whether VP graphs run at once.
    pub fn vp(self) -> bool {
        self != ForkJoin::Off
    }
}

/// A cuBLAS handle on `stream` with a workspace of its own (32 MB, as every handle here: the
/// workspace's size is one of the things cuBLAS picks its kernel by, so every handle has the same).
fn blas_on(stream: &Arc<CudaStream>) -> Result<(CudaBlas, CudaSlice<u8>), String> {
    let blas = CudaBlas::new(stream.clone()).map_err(|e| e.to_string())?;
    let workspace = stream.alloc_zeros::<u8>(32 << 20).map_err(|e| e.to_string())?;
    unsafe { bsys::cublasSetWorkspace_v2(*blas.handle(), ptr(&workspace, stream) as *mut _, 32 << 20) }
        .result()
        .map_err(|e| e.to_string())?;
    Ok((blas, workspace))
}

/// IKA-FJ: a side stream of a slot, for an ensemble's member j >= 1 (member 0 runs on the slot's
/// own stream). Its own cuBLAS handle and workspace, since two products running at once must not
/// share a workspace, and the event the slot's stream joins on.
struct Lane {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    _workspace: CudaSlice<u8>,
    done: CudaEvent,
}

impl Lane {
    fn new(gpu: &Gpu) -> Result<Lane, String> {
        let stream = gpu.ctx.new_stream().map_err(|e| e.to_string())?;
        let (blas, workspace) = blas_on(&stream)?;
        let done = gpu.ctx.new_event(None).map_err(|e| e.to_string())?;
        Ok(Lane { stream, blas, _workspace: workspace, done })
    }
}

/// Record `fork` on `main` and make the first `n` lanes wait on it: work issued on them after
/// this sees everything issued on `main` before (the inputs copied in).
fn fork_lanes(main: &Arc<CudaStream>, fork: &CudaEvent, lanes: &[Lane]) -> Result<(), String> {
    fork.record(main).map_err(|e| e.to_string())?;
    for lane in lanes {
        lane.stream.wait(fork).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Make `main` wait for everything issued on the lanes (a captured graph's branches end here).
fn join_lanes(main: &Arc<CudaStream>, lanes: &[Lane]) -> Result<(), String> {
    for lane in lanes {
        lane.done.record(&lane.stream).map_err(|e| e.to_string())?;
        main.wait(&lane.done).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The widths a slot's activations are sized by: the largest over the nets it runs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NetWidths {
    pub mon_in: usize,
    pub mon: usize,
    pub pooled: usize,
    pub side: usize,
    pub head_in: usize,
    pub head: usize,
}

impl NetWidths {
    pub fn of(net: &Net) -> NetWidths {
        let d = &net.dims;
        NetWidths { mon_in: d.mon_in, mon: d.mon, pooled: d.pooled, side: d.side, head_in: d.head_in, head: d.head }
    }

    pub fn max(self, o: NetWidths) -> NetWidths {
        NetWidths {
            mon_in: self.mon_in.max(o.mon_in),
            mon: self.mon.max(o.mon),
            pooled: self.pooled.max(o.pooled),
            side: self.side.max(o.side),
            head_in: self.head_in.max(o.head_in),
            head: self.head.max(o.head),
        }
    }
}

/// One net's activations in a value slot, MAX_ROWS rows. An ensemble's members each have their
/// own when they run at once; one after another they share the first.
struct Acts {
    feat: CudaSlice<f32>,
    h0: CudaSlice<f32>,
    h1: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    sides: CudaSlice<f32>,
    head_in: CudaSlice<f32>,
    ha: CudaSlice<f32>,
    hb: CudaSlice<f32>,
}

impl Acts {
    /// Room for `rows` rows.
    fn new(stream: &Arc<CudaStream>, geom: Geometry, w: NetWidths, rows: usize) -> Result<Acts, String> {
        let t = 2 * geom.m * rows;
        let r = rows;
        let buf = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(|e| e.to_string());
        Ok(Acts {
            feat: buf(t * w.mon_in)?,
            h0: buf(t * w.mon)?,
            h1: buf(t * w.mon)?,
            pooled: buf(2 * r * w.pooled)?,
            sides: buf(2 * r * w.side)?,
            head_in: buf(2 * r * w.head_in)?,
            ha: buf(2 * r * w.head)?,
            hb: buf(2 * r * w.head)?,
        })
    }
}

pub struct Slot {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    /// The mode of the arm being run or captured (each arm's graphs hold their own products).
    gemm: std::cell::Cell<GemmMode>,
    event: CudaEvent,
    geom: Geometry,
    row_bytes: [usize; 8],
    /// The eight input arrays on the card and in pinned memory, MAX_ROWS rows each.
    dev_in: Vec<CudaSlice<u8>>,
    host_in: Vec<Pinned>,
    /// Activations: one set per member that runs at once (`acts[j]` is member j's; members run
    /// one after another use `acts[0]`).
    acts: Vec<Acts>,
    /// IKA-FJ: side streams for members 1.. of an ensemble, and the event they fork on.
    lanes: Vec<Lane>,
    fork: CudaEvent,
    /// IKA-FJ: the smallest bucket whose graphs run an ensemble at once (`ForkJoin::value_min_rows`).
    fork_min_rows: usize,
    logits: CudaSlice<f32>,
    out_dev: CudaSlice<f64>,
    host_out: Pinned,
    _workspace: CudaSlice<u8>,
    /// graphs[arm][bucket]
    graphs: Vec<Vec<CudaGraph>>,
    /// The stages of the last `debug` run, for tests.
    pub debug_names: Vec<&'static str>,
}

// A slot is used by one thread at a time (the server hands it out under a lock).
unsafe impl Send for Slot {}

fn ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> u64 {
    slice.device_ptr(stream).0
}

/// How the matrix products are computed (`GemmModes`). The buffers stay float32 in every
/// mode; the reduced modes let cuBLAS round the inputs to the named type for the tensor cores and
/// add up in float32 (`cublasGemmEx` with a `*_FAST_*` compute type). `Skip` launches no product
/// at all: a bound on what any faster product could save, for `infer-bench` only.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum GemmMode {
    Fp32,
    Tf32,
    F16,
    Bf16,
    Skip,
}

impl GemmMode {
    pub fn parse(s: &str) -> Result<GemmMode, String> {
        match s {
            "fp32" => Ok(GemmMode::Fp32),
            "tf32" => Ok(GemmMode::Tf32),
            "f16" => Ok(GemmMode::F16),
            "bf16" => Ok(GemmMode::Bf16),
            "skip" => Ok(GemmMode::Skip),
            other => Err(format!("{other:?} is not a mode: fp32, tf32, f16, bf16 or skip")),
        }
    }
}

/// The modes of a server's matrix products, from the environment (fp32 where unset):
/// `POKEURAOU_GEMM` for the value arms, `POKEURAOU_GEMM_Q` for the Q arms, and
/// `POKEURAOU_GEMM_ARMS` (`NAME:MODE,...`) for named value arms, which a match uses to give one
/// seat's leaf another mode than the other's. `skip` is refused here: it is `infer-bench`'s alone.
#[derive(Clone, Debug)]
pub struct GemmModes {
    pub value: GemmMode,
    pub q: GemmMode,
    pub arms: Vec<(String, GemmMode)>,
}

impl GemmModes {
    pub fn from_env() -> Result<GemmModes, String> {
        let one = |name: &str, s: &str| match GemmMode::parse(s) {
            Ok(GemmMode::Skip) | Err(_) => Err(format!("{name} has {s:?}; a mode is fp32, tf32, f16 or bf16")),
            Ok(m) => Ok(m),
        };
        let read = |name: &str| std::env::var(name).map_or(Ok(GemmMode::Fp32), |s| one(name, &s));
        let mut arms = Vec::new();
        if let Ok(list) = std::env::var("POKEURAOU_GEMM_ARMS") {
            for part in list.split(',').filter(|p| !p.is_empty()) {
                let (arm, mode) = part
                    .split_once(':')
                    .ok_or(format!("POKEURAOU_GEMM_ARMS is {list:?}; it takes NAME:MODE,..."))?;
                arms.push((arm.to_string(), one("POKEURAOU_GEMM_ARMS", mode)?));
            }
        }
        Ok(GemmModes { value: read("POKEURAOU_GEMM")?, q: read("POKEURAOU_GEMM_Q")?, arms })
    }

    /// The mode of the value arm `name`.
    pub fn of_arm(&self, name: &str) -> GemmMode {
        self.arms.iter().find(|(a, _)| a == name).map_or(self.value, |(_, m)| *m)
    }
}

/// y (rows, n) = x (rows, k) . w (n, k)^T + beta * y, all row-major: the transposed product in
/// cuBLAS's column-major terms.
#[allow(clippy::too_many_arguments)]
fn sgemm_nt(blas: &CudaBlas, mode: GemmMode, w: u64, x: u64, y: u64, n: usize, k: usize, rows: usize, beta: f32) -> Result<(), String> {
    let one = 1.0f32;
    let compute = match mode {
        GemmMode::Fp32 => None,
        GemmMode::Skip => return Ok(()),
        GemmMode::Tf32 => Some(bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32),
        GemmMode::F16 => Some(bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16F),
        GemmMode::Bf16 => Some(bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF),
    };
    if let Some(compute) = compute {
        let f32t = bsys::cudaDataType::CUDA_R_32F;
        return unsafe {
            bres::gemm_ex(
                *blas.handle(),
                bsys::cublasOperation_t::CUBLAS_OP_T,
                bsys::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                rows as i32,
                k as i32,
                &one as *const f32 as *const _,
                w as *const _,
                f32t,
                k as i32,
                x as *const _,
                f32t,
                k as i32,
                &beta as *const f32 as *const _,
                y as *mut _,
                f32t,
                n as i32,
                compute,
                bsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| e.to_string());
    }
    unsafe {
        bres::sgemm(
            *blas.handle(),
            bsys::cublasOperation_t::CUBLAS_OP_T,
            bsys::cublasOperation_t::CUBLAS_OP_N,
            n as i32,
            rows as i32,
            k as i32,
            &one,
            w as *const f32,
            k as i32,
            x as *const f32,
            k as i32,
            &beta,
            y as *mut f32,
            n as i32,
        )
    }
    .map_err(|e| e.to_string())
}

fn cfg(grid: usize, block: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid as u32, 1, 1), block_dim: (block as u32, 1, 1), shared_mem_bytes: 0 }
}

/// `bias_ln_gelu` on `stream`: bias, LayerNorm and GELU of each of `rows` rows of `n` values.
#[allow(clippy::too_many_arguments)]
fn bln_on(stream: &Arc<CudaStream>, k: &Kernels, x: u64, rows: usize, n: usize, b: u64, g: u64, be: u64) -> Result<(), String> {
    let n = n as i32;
    let mut l = stream.launch_builder(&k.bias_ln_gelu);
    l.arg(&x).arg(&b).arg(&g).arg(&be).arg(&n);
    unsafe { l.launch(cfg(rows, 256)) }.map(|_| ()).map_err(|e| e.to_string())
}

impl Slot {
    /// `widths`: the largest widths of the nets the slot will run; `members`: how many of an
    /// arm's nets may run at once (the largest ensemble, or 1: one set of activations and no side
    /// streams); `fork_min_rows`: the smallest bucket that runs them at once.
    pub fn new(
        gpu: &Gpu,
        geom: Geometry,
        arms: usize,
        widths: NetWidths,
        members: usize,
        fork_min_rows: usize,
    ) -> Result<Slot, String> {
        let e = |e: cudarc::driver::DriverError| e.to_string();
        let stream = gpu.ctx.new_stream().map_err(e)?;
        let (blas, workspace) = blas_on(&stream)?;
        let row_bytes = geom.row_bytes();
        let mut dev_in = Vec::new();
        let mut host_in = Vec::new();
        for bytes in row_bytes {
            dev_in.push(stream.alloc_zeros::<u8>(bytes * MAX_ROWS).map_err(e)?);
            host_in.push(Pinned::new(bytes * MAX_ROWS)?);
        }
        let members = members.max(1);
        // The slot's own activations hold MAX_ROWS rows; a lane's hold FORK_MAX_ROWS.
        let acts = (0..members)
            .map(|j| Acts::new(&stream, geom, widths, if j == 0 { MAX_ROWS } else { FORK_MAX_ROWS }))
            .collect::<Result<Vec<_>, _>>()?;
        let lanes = (1..members).map(|_| Lane::new(gpu)).collect::<Result<Vec<_>, _>>()?;
        let r = MAX_ROWS;
        let slot = Slot {
            event: gpu
                .ctx
                .new_event(Some(dsys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))
                .map_err(e)?,
            fork: gpu.ctx.new_event(None).map_err(e)?,
            acts,
            lanes,
            fork_min_rows,
            logits: stream.alloc_zeros::<f32>(8 * r).map_err(e)?,
            out_dev: stream.alloc_zeros::<f64>(r).map_err(e)?,
            host_out: Pinned::new(r * 8)?,
            _workspace: workspace,
            graphs: (0..arms).map(|_| Vec::new()).collect(),
            debug_names: Vec::new(),
            stream,
            blas,
            gemm: std::cell::Cell::new(GemmMode::Fp32),
            geom,
            row_bytes,
            dev_in,
            host_in,
        };
        // Allocations are queued on the slot's stream; the lanes must not read them before then.
        slot.stream.synchronize().map_err(e)?;
        Ok(slot)
    }

    /// A net's (mon_in, pooled, head_in).
    pub fn widths_of(net: &Net) -> (usize, usize, usize) {
        (net.dims.mon_in, net.dims.pooled, net.dims.head_in)
    }

    /// Member `lane`'s stream, cuBLAS handle and activations (0: the slot's own).
    fn lane(&self, lane: usize) -> (&Arc<CudaStream>, &CudaBlas, &Acts) {
        if lane == 0 {
            (&self.stream, &self.blas, &self.acts[0])
        } else {
            let l = &self.lanes[lane - 1];
            (&l.stream, &l.blas, &self.acts[lane])
        }
    }

    /// Every kernel of one net on the first `rows` rows of the slot's input arrays, on lane
    /// `lane` (its stream, handle and activations), its logits into `logits[net_index * rows ..]`.
    /// `stage` is called after each step with the buffer, its element count and its row width (for
    /// the tests' op "stages").
    #[allow(clippy::too_many_arguments)]
    fn run_net(
        &self,
        k: &Kernels,
        net: &Net,
        rows: usize,
        net_index: usize,
        lane: usize,
        mut stage: impl FnMut(&'static str, u64, usize, usize),
    ) -> Result<(), String> {
        let d = &net.dims;
        let g = self.geom;
        let (s, blas, a) = self.lane(lane);
        let mode = self.gemm.get();
        let gemm = |w: u64, x: u64, y: u64, n: usize, kk: usize, rows: usize| sgemm_nt(blas, mode, w, x, y, n, kk, rows, 0.0);
        let t = 2 * g.m * rows;
        let inp: Vec<u64> = self.dev_in.iter().map(|b| ptr(b, s)).collect();
        let (feat, h0, h1) = (ptr(&a.feat, s), ptr(&a.h0, s), ptr(&a.h1, s));
        let (pooled, sides, head_in) = (ptr(&a.pooled, s), ptr(&a.sides, s), ptr(&a.head_in, s));
        let (ha, hb) = (ptr(&a.ha, s), ptr(&a.hb, s));
        let i = |v: usize| v as i32;
        {
            let (sd, ad, idd, md) = (i(d.sd), i(d.ad), i(d.id), i(d.md));
            let (nsp, nab, nit, nmv) = (i(d.vocab[0]), i(d.vocab[1]), i(d.vocab[2]), i(d.vocab[3]));
            let (wm, id_lo, n_ids, cut, mon_in) = (i(g.wm), i(d.id_lo), i(d.n_ids), i(d.mon_cut), i(d.mon_in));
            let (es, ea, ei, em) =
                (net.w("species.weight"), net.w("ability.weight"), net.w("item.weight"), net.w("move.weight"));
            let mut l = s.launch_builder(&k.mon_features);
            l.arg(&inp[0]).arg(&inp[1]).arg(&inp[2]).arg(&inp[3]).arg(&inp[4]);
            l.arg(&es).arg(&ea).arg(&ei).arg(&em);
            l.arg(&sd).arg(&ad).arg(&idd).arg(&md).arg(&nsp).arg(&nab).arg(&nit).arg(&nmv);
            l.arg(&wm).arg(&id_lo).arg(&n_ids).arg(&cut).arg(&mon_in).arg(&feat);
            unsafe { l.launch(cfg(t, 128)) }.map_err(|e| e.to_string())?;
        }
        stage("features", feat, t * d.mon_in, d.mon_in);
        gemm(net.w("mon_mlp.0.weight"), feat, h0, d.mon, d.mon_in, t)?;
        bln_on(s, k, h0, t, d.mon, net.w("mon_mlp.0.bias"), net.w("mon_mlp.1.weight"), net.w("mon_mlp.1.bias"))?;
        gemm(net.w("mon_mlp.3.weight"), h0, h1, d.mon, d.mon, t)?;
        bln_on(s, k, h1, t, d.mon, net.w("mon_mlp.3.bias"), net.w("mon_mlp.4.weight"), net.w("mon_mlp.4.bias"))?;
        stage("mon", h1, t * d.mon, d.mon);
        {
            let (m, wm, act, ws, sc, dd) = (i(g.m), i(g.wm), i(d.active), i(g.ws), i(d.side_cut), i(d.mon));
            let mut l = s.launch_builder(&k.pool);
            l.arg(&m).arg(&h1).arg(&inp[5]).arg(&inp[4]).arg(&wm).arg(&act).arg(&inp[6]);
            l.arg(&ws).arg(&sc).arg(&dd).arg(&pooled);
            unsafe { l.launch(cfg(2 * rows, 256)) }.map_err(|e| e.to_string())?;
        }
        stage("pooled", pooled, 2 * rows * d.pooled, d.pooled);
        gemm(net.w("side_mlp.0.weight"), pooled, sides, d.side, d.pooled, 2 * rows)?;
        bln_on(s, k, sides, 2 * rows, d.side, net.w("side_mlp.0.bias"), net.w("side_mlp.1.weight"), net.w("side_mlp.1.bias"))?;
        stage("sides", sides, 2 * rows * d.side, d.side);
        {
            let (r, sd, wf, fc) = (i(rows), i(d.side), i(g.wf), i(d.field_cut));
            let mut l = s.launch_builder(&k.head_input);
            l.arg(&r).arg(&sides).arg(&sd).arg(&inp[7]).arg(&wf).arg(&fc).arg(&head_in);
            unsafe { l.launch(cfg(2 * rows, 256)) }.map_err(|e| e.to_string())?;
        }
        stage("head_in", head_in, 2 * rows * d.head_in, d.head_in);
        // hidden layers ping-pong between `ha` and `hb`; `top` holds the last one's output
        gemm(net.w("head.0.weight"), head_in, ha, d.head, d.head_in, 2 * rows)?;
        bln_on(s, k, ha, 2 * rows, d.head, net.w("head.0.bias"), net.w("head.1.weight"), net.w("head.1.bias"))?;
        let mut top = ha;
        for layer in 1..d.head_layers {
            let next = if top == ha { hb } else { ha };
            let (lin, norm) = (format!("head.{}", 4 * layer), format!("head.{}", 4 * layer + 1));
            gemm(net.w(&format!("{lin}.weight")), top, next, d.head, d.head, 2 * rows)?;
            let (b, g, be) =
                (net.w(&format!("{lin}.bias")), net.w(&format!("{norm}.weight")), net.w(&format!("{norm}.bias")));
            bln_on(s, k, next, 2 * rows, d.head, b, g, be)?;
            top = next;
        }
        stage("head", top, 2 * rows * d.head, d.head);
        {
            let (r, hd) = (i(rows), i(d.head));
            let logits = ptr(&self.logits, s) + (net_index * rows * 4) as u64;
            let last = format!("head.{}", 4 * d.head_layers);
            let (w, b) = (net.w(&format!("{last}.weight")), net.w(&format!("{last}.bias")));
            let mut l = s.launch_builder(&k.head_final);
            l.arg(&r).arg(&top).arg(&hd).arg(&w).arg(&b).arg(&logits);
            unsafe { l.launch(cfg(rows, 256)) }.map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Whether this slot can run `n` nets at once (it has a lane for each past the first).
    fn parallel(&self, n: usize) -> bool {
        n > 1 && self.lanes.len() + 1 >= n
    }

    /// Whether `n` nets on `rows` rows run at once here.
    pub fn forks(&self, n: usize, rows: usize) -> bool {
        self.parallel(n) && rows >= self.fork_min_rows && rows <= FORK_MAX_ROWS
    }

    /// Every net of the arm, then their logits' mean. An ensemble runs at once when `parallel`
    /// (member j on lane j, forked after the inputs and joined before the mean), else one after
    /// another on the slot's own stream; the mean is the same kernel on the same logits either way.
    fn run_arm(&self, k: &Kernels, nets: &[Net], rows: usize, parallel: bool) -> Result<(), String> {
        if nets.len() > 8 {
            return Err(format!("an arm of {} nets; a slot holds the logits of 8", nets.len()));
        }
        if parallel && self.parallel(nets.len()) {
            if rows > FORK_MAX_ROWS {
                return Err(format!("{rows} rows at once; a lane holds {FORK_MAX_ROWS}"));
            }
            let lanes = &self.lanes[..nets.len() - 1];
            fork_lanes(&self.stream, &self.fork, lanes)?;
            let mut first_err: Option<String> = None;
            for (index, net) in nets.iter().enumerate() {
                if let Err(e) = self.run_net(k, net, rows, index, index, |_, _, _, _| {}) {
                    first_err.get_or_insert(e);
                }
            }
            let join = join_lanes(&self.stream, lanes);
            if let Some(e) = first_err {
                return Err(e);
            }
            join?;
        } else {
            for (index, net) in nets.iter().enumerate() {
                self.run_net(k, net, rows, index, 0, |_, _, _, _| {})?;
            }
        }
        let (r, n) = (rows as i32, nets.len() as i32);
        let (logits, out) = (ptr(&self.logits, &self.stream), ptr(&self.out_dev, &self.stream));
        let mut l = self.stream.launch_builder(&k.finalize);
        l.arg(&r).arg(&n).arg(&logits).arg(&out);
        unsafe { l.launch(cfg(rows.div_ceil(256), 256)) }.map(|_| ()).map_err(|e| e.to_string())
    }

    fn copy_in(&self, rows: usize) -> Result<(), String> {
        for (k, dev) in self.dev_in.iter().enumerate() {
            let n = rows * self.row_bytes[k];
            let src = unsafe { std::slice::from_raw_parts(self.host_in[k].ptr, n) };
            unsafe { dres::memcpy_htod_async(ptr(dev, &self.stream), src, self.stream.cu_stream()) }
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn copy_out(&self, rows: usize) -> Result<(), String> {
        let dst = unsafe { std::slice::from_raw_parts_mut(self.host_out.ptr as *mut f64, rows) };
        unsafe { dres::memcpy_dtoh_async(dst, ptr(&self.out_dev, &self.stream), self.stream.cu_stream()) }
            .map_err(|e| e.to_string())
    }

    /// Warm every net up eagerly once, then capture one graph per bucket for this arm, its
    /// products in `gemm`. A graph of an ensemble that runs at once holds one branch per member.
    pub fn capture_arm(&mut self, gpu: &Gpu, nets: &[Net], gemm: GemmMode) -> Result<(), String> {
        self.gemm.set(gemm);
        let k = &gpu.kernels;
        // Both roads once eagerly: every lane's handle and the slot's own see their shapes before
        // a capture does.
        self.run_arm(k, nets, MAX_ROWS, false)?;
        if self.parallel(nets.len()) {
            self.run_arm(k, nets, FORK_MAX_ROWS, true)?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let mut graphs = Vec::with_capacity(BUCKETS);
        for bucket in 0..BUCKETS {
            let rows = bucket_rows(bucket);
            self.stream
                .begin_capture(dsys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(|e| e.to_string())?;
            let result = (|| {
                self.copy_in(rows)?;
                self.run_arm(k, nets, rows, self.forks(nets.len(), rows))?;
                self.copy_out(rows)
            })();
            let graph = self
                .stream
                .end_capture(dsys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                .map_err(|e| e.to_string());
            result?;
            let graph = graph?;
            graphs.push(graph.ok_or("the capture came back empty")?);
        }
        let at = self.graphs.iter().position(|g| g.is_empty()).ok_or("more arms than slots were built for")?;
        self.graphs[at] = graphs;
        Ok(())
    }

    /// The pinned input for array `k`, `rows` rows from row `first`.
    pub fn input(&mut self, k: usize, first: usize, rows: usize) -> &mut [u8] {
        let rb = self.row_bytes[k];
        self.host_in[k].slice_mut(first * rb, rows * rb)
    }

    pub fn geometry(&self) -> Geometry {
        self.geom
    }

    /// Scores the `rows` rows laid into `input` (at most MAX_ROWS) with arm `arm`'s graph;
    /// the values are valid until the next call.
    pub fn score(&mut self, arm: usize, rows: usize) -> Result<&[f64], String> {
        let bucket = bucket_of(rows);
        self.graphs[arm][bucket].launch().map_err(|e| e.to_string())?;
        self.event.record(&self.stream).map_err(|e| e.to_string())?;
        wait_event(&self.event)?;
        Ok(unsafe { std::slice::from_raw_parts(self.host_out.ptr as *const f64, rows) })
    }

    /// Runs the arm eagerly on the rows in `input` and returns every stage's values (for the
    /// tests of each kernel against torch): (name, row width, values).
    pub fn stages(
        &mut self,
        gpu: &Gpu,
        nets: &[Net],
        rows: usize,
        gemm: GemmMode,
    ) -> Result<Vec<(&'static str, usize, Vec<f32>)>, String> {
        self.gemm.set(gemm);
        self.copy_in(rows)?;
        let mut seen: Vec<(&'static str, u64, usize, usize)> = Vec::new();
        // Only the first net's stages: the ensemble's members are checked one at a time.
        self.run_net(&gpu.kernels, &nets[0], rows, 0, 0, |name, p, n, w| seen.push((name, p, n, w)))?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for (name, p, n, w) in seen {
            let mut host = vec![0f32; n];
            unsafe { dres::memcpy_dtoh_async(&mut host, p, self.stream.cu_stream()) }.map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            out.push((name, w, host));
        }
        // The logit and the probability, from the full arm.
        self.run_arm(&gpu.kernels, nets, rows, self.forks(nets.len(), bucket_rows(bucket_of(rows))))?;
        self.copy_out(rows)?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let probs = unsafe { std::slice::from_raw_parts(self.host_out.ptr as *const f64, rows) };
        out.push(("probability", 1, probs.iter().map(|&v| v as f32).collect()));
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------
// The Q net (`qhead.build_net`). One request is a few items; each item is one position, two
// pools of actions and the port's features for them, and its answer is an N0 x N1 matrix.

/// The most actions in one side's pool of one item.
pub const Q_POOL: usize = 1024;
/// Bytes of one request's arrays, as staged (a request's shared block is 8 MB).
const Q_STAGE: usize = 12 << 20;
/// Cells of all of one request's matrices.
const Q_CELLS: usize = 1 << 20;

/// The arrays of an item, in the order they are staged.
pub const Q_ARRAYS: [&str; 12] = [
    "species", "ability", "item", "moves", "mon", "mask", "side", "field", "acts0", "acts1", "feats0",
    "feats1",
];

pub struct QDims {
    act: usize,
    pair: usize,
    rank: usize,
    feats: usize,
    heads: usize,
    props: usize,
}

/// A Q net on the card: the trunk (`Net`, tensors under "trunk.") and the layers after it.
pub struct QNet {
    pub net: Net,
    q: QDims,
    pub fingerprint: String,
    pub sha256: String,
    pub properties: bool,
}

impl QNet {
    pub fn upload(stream: &Arc<CudaStream>, rnet: &RNet) -> Result<QNet, String> {
        let h = &rnet.header;
        if h.get("kind").and_then(|k| k.as_str()) != Some("q") {
            return Err("not a Q .rnet (kind is not \"q\")".into());
        }
        let num = |key: &str| -> Result<usize, String> {
            h["q"][key].as_u64().map(|n| n as usize).ok_or(format!("the .rnet's q.{key}"))
        };
        let net = Net::upload(stream, rnet)?;
        for name in [
            "move_props", "mon_props.weight", "mon_props.bias", "attend.in_proj_weight", "attend.in_proj_bias",
            "attend.out_proj.weight", "attend.out_proj.bias", "attend_norm.weight", "attend_norm.bias",
            "context.0.weight", "context.1.weight", "kind.weight", "target.weight", "slot_pos.weight",
            "slot_mlp.0.weight", "slot_mlp.1.weight", "slot_mlp.3.weight", "slot_mlp.3.bias",
            "act_mlp.0.weight", "act_mlp.1.weight", "act_mlp.4.weight", "act_mlp.5.weight",
            "first_pair.weight", "first_pair.bias", "second_pair.weight", "pair_out.weight", "pair_out.bias",
            "first_low.weight", "first_low.bias", "second_low.weight", "second_low.bias",
        ] {
            if !net.ptr.contains_key(name) {
                return Err(format!("the Q .rnet has no tensor {name}"));
            }
        }
        let props = rnet.tensors["move_props"].0[1];
        let q = QDims {
            act: num("act_dim")?,
            pair: num("pair_dim")?,
            rank: num("rank")?,
            feats: num("features")?,
            heads: num("heads")?,
            props,
        };
        if q.act > 256 || q.heads * 32 > 256 || net.dims.mon % q.heads != 0 {
            return Err("a Q wider than infer.cu's blocks".into());
        }
        Ok(QNet {
            net,
            q,
            fingerprint: h["vocab_fingerprint"].as_str().unwrap_or("").to_string(),
            sha256: h["sha256"].as_str().unwrap_or("").to_string(),
            properties: h["q"]["properties"].as_bool().unwrap_or(false),
        })
    }

    pub fn widths(&self) -> (usize, usize, usize) {
        Slot::widths_of(&self.net)
    }

    /// The port's feature columns of an action.
    pub fn feats(&self) -> usize {
        self.q.feats
    }
}

/// Where one item's arrays are in the staged block, and its matrix in the output.
pub struct QItem {
    pub offsets: [usize; 12],
    pub n0: usize,
    pub n1: usize,
    pub cells_at: usize,
}

pub struct QSlot {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    gemm: GemmMode,
    event: CudaEvent,
    geom: Geometry,
    stage_dev: CudaSlice<u8>,
    stage_host: Pinned,
    out_dev: CudaSlice<f64>,
    out_host: Pinned,
    _workspace: CudaSlice<u8>,
    feat: CudaSlice<f32>,
    h0: CudaSlice<f32>,
    h1: CudaSlice<f32>,
    props: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    att: CudaSlice<f32>,
    hq: CudaSlice<f32>,
    hfin: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    sides: CudaSlice<f32>,
    ctx_in: CudaSlice<f32>,
    ctx: CudaSlice<f32>,
    x: CudaSlice<f32>,
    s0: CudaSlice<f32>,
    s1: CudaSlice<f32>,
    act_in: CudaSlice<f32>,
    a0: CudaSlice<f32>,
    u: [CudaSlice<f32>; 2],
    fp: [CudaSlice<f32>; 2],
    sp: [CudaSlice<f32>; 2],
    fl: [CudaSlice<f32>; 2],
    sl: [CudaSlice<f32>; 2],
    /// IKA-473: one item's arrays at fixed places (`q_fixed`), what the graphs read.
    fixed_dev: CudaSlice<u8>,
    fixed: [usize; 12],
    /// IKA-473: the trunk's graph and each side's graph by pool size, captured on first use
    /// (keyed by the Q net's address too: a server's Q arms share the slots).
    trunk_graphs: HashMap<usize, CudaGraph>,
    side_graphs: HashMap<(usize, usize, usize), CudaGraph>,
    /// IKA-473: the trunks and sides whose capture failed. They run eagerly from then on, so a
    /// capture that keeps failing is not tried again on every request.
    trunk_failed: std::collections::HashSet<usize>,
    side_failed: std::collections::HashSet<(usize, usize, usize)>,
}

unsafe impl Send for QSlot {}

/// IKA-473: how the Q is run (`POKEURAOU_Q_GRAPHS`): graphs (unset or `1`, the default), eager
/// (`0`), or both with the answers compared bit for bit (`check`). Any other value stops the
/// server at its start. Kept in the shipping build on purpose: `0` is the way back to the eager
/// road without a rebuild, and `check` is how a run on the card shows the two roads agree.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum QMode {
    Graphs,
    Eager,
    Check,
}

impl QMode {
    pub fn from_env() -> Result<QMode, String> {
        match std::env::var("POKEURAOU_Q_GRAPHS").as_deref() {
            Err(_) | Ok("1") => Ok(QMode::Graphs),
            Ok("0") => Ok(QMode::Eager),
            Ok("check") => Ok(QMode::Check),
            Ok(other) => Err(format!("POKEURAOU_Q_GRAPHS is {other:?}; it takes 0, 1 or check")),
        }
    }
}

/// IKA-473: the most side graphs a Q slot keeps. A side graph is captured for each (net, side,
/// pool size) met; past this many, a new size runs eagerly (the same kernels, so the same answer).
pub const Q_SIDE_GRAPHS: usize = 256;

/// IKA-473: Q graphs captured by this process.
pub static Q_CAPTURED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// IKA-473: Q captures that failed; each one's piece runs eagerly from then on.
pub static Q_CAPTURE_FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// IKA-473's control (the counting build only, `POKEURAOU_Q_GRAPH_FAULT=shape`): each side graph
/// is captured for one action fewer than its pool, so the pool's last row is stale.
#[cfg(feature = "served-report")]
fn shape_fault() -> bool {
    static FAULT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAULT.get_or_init(|| std::env::var("POKEURAOU_Q_GRAPH_FAULT").as_deref() == Ok("shape"))
}
#[cfg(not(feature = "served-report"))]
fn shape_fault() -> bool {
    false
}

/// Where an item's twelve arrays lie in `fixed_dev`: the position's eight one after another at
/// 64-byte boundaries (as `stage_q` lays them), then each side's actions and features with room
/// for Q_POOL rows.
pub(crate) fn q_fixed(geom: Geometry, feats: usize) -> ([usize; 12], usize) {
    let row = geom.row_bytes();
    let acts = crate::legal::SLOTS * crate::legal::ACTION_FIELDS * 4;
    let mut out = [0usize; 12];
    let mut at = 0usize;
    for k in 0..12 {
        at = (at + 63) & !63;
        out[k] = at;
        at += match k {
            0..=7 => row[k],
            8 | 9 => Q_POOL * acts,
            _ => Q_POOL * feats.max(1) * 4,
        };
    }
    (out, (at + 63) & !63)
}

impl QSlot {
    pub fn new(gpu: &Gpu, geom: Geometry, q: &QNet, gemm: GemmMode) -> Result<QSlot, String> {
        let e = |e: cudarc::driver::DriverError| e.to_string();
        let stream = gpu.ctx.new_stream().map_err(e)?;
        let blas = CudaBlas::new(stream.clone()).map_err(|e| e.to_string())?;
        let workspace = stream.alloc_zeros::<u8>(32 << 20).map_err(e)?;
        unsafe { bsys::cublasSetWorkspace_v2(*blas.handle(), ptr(&workspace, &stream) as *mut _, 32 << 20) }
            .result()
            .map_err(|e| e.to_string())?;
        let d = &q.net.dims;
        let t = 2 * geom.m;
        let buf = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(e);
        let (act, pair, rank) = (q.q.act, q.q.pair, q.q.rank);
        let pools = |w: usize| -> Result<[CudaSlice<f32>; 2], String> { Ok([buf(Q_POOL * w)?, buf(Q_POOL * w)?]) };
        Ok(QSlot {
            event: gpu.ctx.new_event(Some(dsys::CUevent_flags::CU_EVENT_BLOCKING_SYNC)).map_err(e)?,
            stage_dev: stream.alloc_zeros::<u8>(Q_STAGE).map_err(e)?,
            stage_host: Pinned::new(Q_STAGE)?,
            out_dev: stream.alloc_zeros::<f64>(Q_CELLS).map_err(e)?,
            out_host: Pinned::new(Q_CELLS * 8)?,
            feat: buf(t * d.mon_in)?,
            h0: buf(t * d.mon)?,
            h1: buf(t * d.mon)?,
            props: buf(t * q.q.props)?,
            qkv: buf(t * 3 * d.mon)?,
            att: buf(t * d.mon)?,
            hq: buf(t * d.mon)?,
            hfin: buf(t * d.mon)?,
            pooled: buf(2 * d.pooled)?,
            sides: buf(2 * d.side)?,
            ctx_in: buf(2 * d.head_in)?,
            ctx: buf(2 * act)?,
            x: buf(Q_POOL * 2 * (16 + d.mon + d.md + q.q.props + 1 + 8 + d.mon + d.mon))?,
            s0: buf(Q_POOL * 2 * act)?,
            s1: buf(Q_POOL * 2 * act)?,
            act_in: buf(Q_POOL * (2 * act + q.q.feats))?,
            a0: buf(Q_POOL * act)?,
            u: pools(act)?,
            fp: pools(pair)?,
            sp: pools(pair)?,
            fl: pools(rank)?,
            sl: pools(rank)?,
            fixed_dev: stream.alloc_zeros::<u8>(q_fixed(geom, q.q.feats).1).map_err(e)?,
            fixed: q_fixed(geom, q.q.feats).0,
            trunk_graphs: HashMap::new(),
            side_graphs: HashMap::new(),
            trunk_failed: Default::default(),
            side_failed: Default::default(),
            _workspace: workspace,
            stream,
            blas,
            gemm,
            geom,
        })
    }

    pub fn stage_mut(&mut self, at: usize, n: usize) -> Result<&mut [u8], String> {
        if at + n > Q_STAGE {
            return Err(format!("a Q request's arrays are over {} MB", Q_STAGE >> 20));
        }
        Ok(self.stage_host.slice_mut(at, n))
    }

    fn p<T>(&self, s: &CudaSlice<T>) -> u64 {
        ptr(s, &self.stream)
    }

    fn lin(&self, w: u64, x: u64, y: u64, n: usize, k: usize, rows: usize, beta: f32) -> Result<(), String> {
        sgemm_nt(&self.blas, self.gemm, w, x, y, n, k, rows, beta)
    }

    fn bln(&self, k: &Kernels, x: u64, rows: usize, n: usize, b: u64, g: u64, be: u64) -> Result<(), String> {
        let n = n as i32;
        let mut l = self.stream.launch_builder(&k.bias_ln_gelu);
        l.arg(&x).arg(&b).arg(&g).arg(&be).arg(&n);
        unsafe { l.launch(cfg(rows, 256)) }.map(|_| ()).map_err(|e| e.to_string())
    }

    fn bias(&self, k: &Kernels, x: u64, rows: usize, n: usize, b: u64) -> Result<(), String> {
        let (n, total) = (n as i32, (rows * n) as i32);
        let mut l = self.stream.launch_builder(&k.add_bias);
        l.arg(&x).arg(&b).arg(&n).arg(&total);
        unsafe { l.launch(cfg((total as usize).div_ceil(256).max(1), 256)) }.map(|_| ()).map_err(|e| e.to_string())
    }

    /// The matrices of `items` (their arrays staged in `stage_mut`, `used` bytes) in `cells`
    /// doubles, valid until the next call.
    ///
    /// IKA-473: with `graphs`, each item's arrays go to their fixed places (`q_fixed`) and the
    /// trunk and each side's actions and pair projections replay graphs captured on first use;
    /// the matrix of both sides stays one eager kernel. The graphs hold the kernels and shapes
    /// the eager road launches, so the answer is the eager road's (`QMode::Check` compares
    /// them on every request). Where the graph road fails, the request is answered on the eager
    /// road and the failure comes back beside the values for the caller to note.
    pub fn matrices(
        &mut self,
        gpu: &Gpu,
        q: &QNet,
        items: &[QItem],
        used: usize,
        cells: usize,
        graphs: bool,
    ) -> Result<(&[f64], Option<String>), String> {
        if cells > Q_CELLS {
            return Err(format!("a Q request's matrices are over {Q_CELLS} cells"));
        }
        let k = &gpu.kernels;
        let mut failed = None;
        if graphs {
            for item in items {
                if let Err(why) = self.item_graphs(k, q, item) {
                    failed = Some(why);
                    break;
                }
            }
        }
        if !graphs || failed.is_some() {
            let src = unsafe { std::slice::from_raw_parts(self.stage_host.ptr, used) };
            unsafe { dres::memcpy_htod_async(self.p(&self.stage_dev), src, self.stream.cu_stream()) }
                .map_err(|e| e.to_string())?;
            for item in items {
                self.item(k, q, item)?;
            }
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(self.out_host.ptr as *mut f64, cells) };
        unsafe { dres::memcpy_dtoh_async(dst, self.p(&self.out_dev), self.stream.cu_stream()) }
            .map_err(|e| e.to_string())?;
        self.event.record(&self.stream).map_err(|e| e.to_string())?;
        wait_event(&self.event)?;
        Ok((unsafe { std::slice::from_raw_parts(self.out_host.ptr as *const f64, cells) }, failed))
    }

    /// One item on the eager road, its arrays where `stage_q` staged them.
    fn item(&self, k: &Kernels, q: &QNet, item: &QItem) -> Result<(), String> {
        let base = self.p(&self.stage_dev);
        let at: Vec<u64> = item.offsets.iter().map(|o| base + *o as u64).collect();
        self.trunk(k, q, &at)?;
        for (side, n) in [item.n0, item.n1].into_iter().enumerate() {
            self.side(k, q, &at, side, n)?;
        }
        self.pair(k, q, item)
    }

    /// One item on the graph road: its arrays copied to their fixed places, the trunk's graph
    /// and each side's graph replayed (each captured the first time it is met), and the pair
    /// matrix launched.
    fn item_graphs(&mut self, k: &Kernels, q: &QNet, item: &QItem) -> Result<(), String> {
        for side in [item.n0, item.n1] {
            if side > Q_POOL {
                return Err(format!("a pool of {side} actions is over {}", Q_POOL));
            }
        }
        let base = self.p(&self.fixed_dev);
        // The position's eight arrays lie as `q_fixed` places them, so one copy moves them.
        let copy = |from: usize, to: usize, n: usize| -> Result<(), String> {
            if n == 0 {
                return Ok(());
            }
            let src = unsafe { std::slice::from_raw_parts(self.stage_host.ptr.add(from), n) };
            unsafe { dres::memcpy_htod_async(base + to as u64, src, self.stream.cu_stream()) }.map_err(|e| e.to_string())
        };
        let position_end = self.fixed[7] + self.geom.row_bytes()[7];
        if (0..8).any(|j| item.offsets[j] - item.offsets[0] != self.fixed[j]) {
            return Err("a Q item's position arrays are not laid as the graphs read them".into());
        }
        copy(item.offsets[0], 0, position_end)?;
        let acts = crate::legal::SLOTS * crate::legal::ACTION_FIELDS * 4;
        for side in 0..2 {
            let n = [item.n0, item.n1][side];
            copy(item.offsets[8 + side], self.fixed[8 + side], n * acts)?;
            copy(item.offsets[10 + side], self.fixed[10 + side], n * q.q.feats * 4)?;
        }
        let at: Vec<u64> = self.fixed.iter().map(|o| base + *o as u64).collect();
        let net_id = q as *const QNet as usize;
        let mut trunks = std::mem::take(&mut self.trunk_graphs);
        let replayed = (|| -> Result<(), String> {
            if self.trunk_failed.contains(&net_id) {
                return self.trunk(k, q, &at);
            }
            if !trunks.contains_key(&net_id) {
                match self.capture(|slot| slot.trunk(k, q, &at)) {
                    Ok(graph) => {
                        trunks.insert(net_id, graph);
                    }
                    Err(why) => {
                        self.capture_failed(&why);
                        self.trunk_failed.insert(net_id);
                        return self.trunk(k, q, &at);
                    }
                }
            }
            trunks[&net_id].launch().map_err(|e| e.to_string())
        })();
        self.trunk_graphs = trunks;
        replayed?;
        for (side, n) in [item.n0, item.n1].into_iter().enumerate() {
            if n == 0 {
                continue;
            }
            let key = (net_id, side, n);
            let mut sides = std::mem::take(&mut self.side_graphs);
            let replayed = (|| -> Result<(), String> {
                if !sides.contains_key(&key) {
                    if sides.len() >= Q_SIDE_GRAPHS || self.side_failed.contains(&key) {
                        return self.side(k, q, &at, side, n);
                    }
                    let rows = if shape_fault() { n.max(2) - 1 } else { n };
                    match self.capture(|slot| slot.side(k, q, &at, side, rows)) {
                        Ok(graph) => {
                            sides.insert(key, graph);
                        }
                        Err(why) => {
                            self.capture_failed(&why);
                            self.side_failed.insert(key);
                            return self.side(k, q, &at, side, n);
                        }
                    }
                }
                sides[&key].launch().map_err(|e| e.to_string())
            })();
            self.side_graphs = sides;
            replayed?;
        }
        self.pair(k, q, item)
    }

    /// A capture that failed: counted, and the first few in the log.
    fn capture_failed(&self, why: &str) {
        if Q_CAPTURE_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
            eprintln!("  a Q capture failed; that piece runs eagerly from now on: {why}");
        }
    }

    /// `run` once eagerly (the kernels loaded and cuBLAS set up before a capture), then
    /// captured as a graph on the slot's stream. The caller replays it for this request too.
    fn capture(&self, run: impl Fn(&QSlot) -> Result<(), String>) -> Result<CudaGraph, String> {
        run(self)?;
        self.stream
            .begin_capture(dsys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| e.to_string())?;
        let result = run(self);
        let graph = self
            .stream
            .end_capture(dsys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .map_err(|e| e.to_string())?;
        result?;
        Q_CAPTURED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        graph.ok_or_else(|| "a Q capture came back empty".to_string())
    }

    /// The trunk on the item's position (`at`: its twelve arrays): the Pokemon rows after
    /// attention (`hfin`) and each side's context (`ctx`).
    fn trunk(&self, k: &Kernels, q: &QNet, at: &[u64]) -> Result<(), String> {
        let (net, qd) = (&q.net, &q.q);
        let d = &net.dims;
        let g = self.geom;
        let s = &self.stream;
        let t = 2 * g.m;
        let i = |v: usize| v as i32;
        // The leaf's trunk on this position: Pokemon rows (+ move properties), the side vectors.
        {
            let (sd, ad, idd, md) = (i(d.sd), i(d.ad), i(d.id), i(d.md));
            let (nsp, nab, nit, nmv) = (i(d.vocab[0]), i(d.vocab[1]), i(d.vocab[2]), i(d.vocab[3]));
            let (wm, id_lo, n_ids, cut, mon_in) = (i(g.wm), i(d.id_lo), i(d.n_ids), i(d.mon_cut), i(d.mon_in));
            let (es, ea, ei, em) =
                (net.w("species.weight"), net.w("ability.weight"), net.w("item.weight"), net.w("move.weight"));
            let feat = self.p(&self.feat);
            let mut l = s.launch_builder(&k.mon_features);
            l.arg(&at[0]).arg(&at[1]).arg(&at[2]).arg(&at[3]).arg(&at[4]);
            l.arg(&es).arg(&ea).arg(&ei).arg(&em);
            l.arg(&sd).arg(&ad).arg(&idd).arg(&md).arg(&nsp).arg(&nab).arg(&nit).arg(&nmv);
            l.arg(&wm).arg(&id_lo).arg(&n_ids).arg(&cut).arg(&mon_in).arg(&feat);
            unsafe { l.launch(cfg(t, 128)) }.map_err(|e| e.to_string())?;
        }
        let (feat, h0, h1) = (self.p(&self.feat), self.p(&self.h0), self.p(&self.h1));
        self.lin(net.w("mon_mlp.0.weight"), feat, h0, d.mon, d.mon_in, t, 0.0)?;
        self.bln(k, h0, t, d.mon, net.w("mon_mlp.0.bias"), net.w("mon_mlp.1.weight"), net.w("mon_mlp.1.bias"))?;
        self.lin(net.w("mon_mlp.3.weight"), h0, h1, d.mon, d.mon, t, 0.0)?;
        self.bln(k, h1, t, d.mon, net.w("mon_mlp.3.bias"), net.w("mon_mlp.4.weight"), net.w("mon_mlp.4.bias"))?;
        // mon = mon_mlp(...) + mon_props(mean of the moves' properties)
        let props = self.p(&self.props);
        {
            let (pd, nmv) = (i(qd.props), i(d.vocab[3]));
            let move_props = net.raw("move_props");
            let mut l = s.launch_builder(&k.props_pool);
            l.arg(&at[3]).arg(&move_props).arg(&pd).arg(&nmv).arg(&props);
            unsafe { l.launch(cfg(t, 128)) }.map_err(|e| e.to_string())?;
        }
        self.lin(net.raw("mon_props.weight"), props, h1, d.mon, qd.props, t, 1.0)?;
        self.bias(k, h1, t, d.mon, net.raw("mon_props.bias"))?;
        // the side vectors from the rows before attention
        let (pooled, sides) = (self.p(&self.pooled), self.p(&self.sides));
        {
            let (m, wm, act, ws, sc, dd) = (i(g.m), i(g.wm), i(d.active), i(g.ws), i(d.side_cut), i(d.mon));
            let mut l = s.launch_builder(&k.pool);
            l.arg(&m).arg(&h1).arg(&at[5]).arg(&at[4]).arg(&wm).arg(&act).arg(&at[6]);
            l.arg(&ws).arg(&sc).arg(&dd).arg(&pooled);
            unsafe { l.launch(cfg(2, 256)) }.map_err(|e| e.to_string())?;
        }
        self.lin(net.w("side_mlp.0.weight"), pooled, sides, d.side, d.pooled, 2, 0.0)?;
        self.bln(k, sides, 2, d.side, net.w("side_mlp.0.bias"), net.w("side_mlp.1.weight"), net.w("side_mlp.1.bias"))?;
        // attention over the rows: hfin = attend_norm(h1 + attention(h1))
        let (qkv, att, hq, hfin) = (self.p(&self.qkv), self.p(&self.att), self.p(&self.hq), self.p(&self.hfin));
        self.lin(net.raw("attend.in_proj_weight"), h1, qkv, 3 * d.mon, d.mon, t, 0.0)?;
        self.bias(k, qkv, t, 3 * d.mon, net.raw("attend.in_proj_bias"))?;
        {
            let (tokens, heads, hd) = (i(t), i(qd.heads), i(d.mon / qd.heads));
            let mut l = s.launch_builder(&k.attend);
            l.arg(&qkv).arg(&at[5]).arg(&tokens).arg(&heads).arg(&hd).arg(&att);
            unsafe { l.launch(cfg(t, d.mon)) }.map_err(|e| e.to_string())?;
        }
        self.lin(net.raw("attend.out_proj.weight"), att, hq, d.mon, d.mon, t, 0.0)?;
        self.bias(k, hq, t, d.mon, net.raw("attend.out_proj.bias"))?;
        {
            let (gamma, beta, n) = (net.raw("attend_norm.weight"), net.raw("attend_norm.bias"), i(d.mon));
            let mut l = s.launch_builder(&k.ln_residual);
            l.arg(&h1).arg(&hq).arg(&gamma).arg(&beta).arg(&hfin).arg(&n);
            unsafe { l.launch(cfg(t, 256)) }.map_err(|e| e.to_string())?;
        }
        // the context of each side: context(sides, field)
        let (ctx_in, ctx) = (self.p(&self.ctx_in), self.p(&self.ctx));
        {
            let (r, sd, wf, fc) = (1i32, i(d.side), i(g.wf), i(d.field_cut));
            let mut l = s.launch_builder(&k.head_input);
            l.arg(&r).arg(&sides).arg(&sd).arg(&at[7]).arg(&wf).arg(&fc).arg(&ctx_in);
            unsafe { l.launch(cfg(2, 256)) }.map_err(|e| e.to_string())?;
        }
        self.lin(net.raw("context.0.weight"), ctx_in, ctx, qd.act, d.head_in, 2, 0.0)?;
        self.bln(k, ctx, 2, qd.act, net.raw("context.0.bias"), net.raw("context.1.weight"), net.raw("context.1.bias"))
    }

    /// Side `side`'s `n` actions -> vectors (`u`), and their pair projections (`fp`, `sp`, `fl`,
    /// `sl`). Nothing for an empty pool (the eager road's projections of no rows were no-ops).
    fn side(&self, k: &Kernels, q: &QNet, at: &[u64], side: usize, n: usize) -> Result<(), String> {
        let (net, qd) = (&q.net, &q.q);
        let d = &net.dims;
        let g = self.geom;
        let s = &self.stream;
        let i = |v: usize| v as i32;
        let (hfin, ctx) = (self.p(&self.hfin), self.p(&self.ctx));
        let slot_width = 16 + d.mon + d.md + qd.props + 1 + 8 + d.mon + d.mon;
        {
            if n == 0 {
                return Ok(());
            }
            if n > Q_POOL {
                return Err(format!("a pool of {n} actions is over {}", Q_POOL));
            }
            let (x, s0, s1, act_in, a0, u) = (
                self.p(&self.x), self.p(&self.s0), self.p(&self.s1), self.p(&self.act_in), self.p(&self.a0),
                self.p(&self.u[side]),
            );
            {
                let (sd, m, hd, md, pd, nmv) = (i(side), i(g.m), i(d.mon), i(d.md), i(qd.props), i(d.vocab[3]));
                let (kind_w, target_w, move_w, move_props) =
                    (net.raw("kind.weight"), net.raw("target.weight"), net.w("move.weight"), net.raw("move_props"));
                let mut l = s.launch_builder(&k.action_input);
                l.arg(&at[8 + side]).arg(&hfin).arg(&sd).arg(&m).arg(&hd).arg(&kind_w).arg(&target_w);
                l.arg(&move_w).arg(&md).arg(&move_props).arg(&pd).arg(&nmv).arg(&x);
                unsafe { l.launch(cfg(n * 2, 256)) }.map_err(|e| e.to_string())?;
            }
            self.lin(net.raw("slot_mlp.0.weight"), x, s0, qd.act, slot_width, n * 2, 0.0)?;
            self.bln(k, s0, n * 2, qd.act, net.raw("slot_mlp.0.bias"), net.raw("slot_mlp.1.weight"), net.raw("slot_mlp.1.bias"))?;
            self.lin(net.raw("slot_mlp.3.weight"), s0, s1, qd.act, qd.act, n * 2, 0.0)?;
            {
                let (bias, pos) = (net.raw("slot_mlp.3.bias"), net.raw("slot_pos.weight"));
                let (ad, nf) = (i(qd.act), i(qd.feats));
                let ctx_side = ctx + (side * qd.act * 4) as u64;
                let mut l = s.launch_builder(&k.slot_sum);
                l.arg(&s1).arg(&bias).arg(&pos).arg(&ctx_side).arg(&at[10 + side]).arg(&ad).arg(&nf).arg(&act_in);
                unsafe { l.launch(cfg(n, 256)) }.map_err(|e| e.to_string())?;
            }
            let width = 2 * qd.act + qd.feats;
            self.lin(net.raw("act_mlp.0.weight"), act_in, a0, qd.act, width, n, 0.0)?;
            self.bln(k, a0, n, qd.act, net.raw("act_mlp.0.bias"), net.raw("act_mlp.1.weight"), net.raw("act_mlp.1.bias"))?;
            self.lin(net.raw("act_mlp.4.weight"), a0, u, qd.act, qd.act, n, 0.0)?;
            self.bln(k, u, n, qd.act, net.raw("act_mlp.4.bias"), net.raw("act_mlp.5.weight"), net.raw("act_mlp.5.bias"))?;
        }
        // the pair head: first_pair / second_pair / first_low / second_low of every vector
        {
            let (u, fp, sp, fl, sl) =
                (self.p(&self.u[side]), self.p(&self.fp[side]), self.p(&self.sp[side]), self.p(&self.fl[side]), self.p(&self.sl[side]));
            self.lin(net.raw("first_pair.weight"), u, fp, qd.pair, qd.act, n, 0.0)?;
            self.bias(k, fp, n, qd.pair, net.raw("first_pair.bias"))?;
            self.lin(net.raw("second_pair.weight"), u, sp, qd.pair, qd.act, n, 0.0)?;
            self.lin(net.raw("first_low.weight"), u, fl, qd.rank, qd.act, n, 0.0)?;
            self.bias(k, fl, n, qd.rank, net.raw("first_low.bias"))?;
            self.lin(net.raw("second_low.weight"), u, sl, qd.rank, qd.act, n, 0.0)?;
            self.bias(k, sl, n, qd.rank, net.raw("second_low.bias"))?;
        }
        Ok(())
    }

    /// The item's N0 x N1 matrix from both sides' projections, into the output at its cells.
    fn pair(&self, k: &Kernels, q: &QNet, item: &QItem) -> Result<(), String> {
        let (net, qd) = (&q.net, &q.q);
        let s = &self.stream;
        let i = |v: usize| v as i32;
        let out = self.p(&self.out_dev) + (item.cells_at * 8) as u64;
        let (n0, n1, pd, rank) = (i(item.n0), i(item.n1), i(qd.pair), i(qd.rank));
        let (w, b) = (net.raw("pair_out.weight"), net.raw("pair_out.bias"));
        let (fpu, spu, flu, slu) = (self.p(&self.fp[0]), self.p(&self.sp[0]), self.p(&self.fl[0]), self.p(&self.sl[0]));
        let (fpv, spv, flv, slv) = (self.p(&self.fp[1]), self.p(&self.sp[1]), self.p(&self.fl[1]), self.p(&self.sl[1]));
        let mut l = s.launch_builder(&k.pair_matrix);
        l.arg(&n0).arg(&n1).arg(&pd).arg(&rank).arg(&fpu).arg(&spu).arg(&flu).arg(&slu);
        l.arg(&fpv).arg(&spv).arg(&flv).arg(&slv).arg(&w).arg(&b).arg(&out);
        let launch = LaunchConfig {
            grid_dim: (item.n1.div_ceil(128).max(1) as u32, item.n0.max(1) as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { l.launch(launch) }.map(|_| ()).map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------------------
// The VPQ net (`vpq.build_vpq`, Milestone 2A-1): the leaf's trunk and value head, and an
// O(N0 + N1) policy branch (attention over the Pokemon rows, a context per side, Q's action
// encoding, a per-action MLP). One `vp_batch` request is a few positions with both pools each;
// its answer per position is [V, logits0 (N0), logits1 (N1)], all of them in ONE pass on the
// card: the trunk over the batch's positions, then the policy over every action of every
// position at once (each action names its position and side, `owner`).
//
// An ensemble arm of several VPQ files: V is the sigmoid of the mean of the members' value
// logits (as a value arm's ensemble), and each action's policy logit is the mean of the
// members' policy logits (each member runs its trunk, value head and policy branch). One member
// writes its logits straight into the answer, as before the ensemble's policy was averaged.

/// Most positions in one `vp_batch` request.
pub const VP_ITEMS: usize = 128;
/// Most actions (both sides, every position) in one `vp_batch` request.
pub const VP_ACTS: usize = 16384;
/// Most graphs a VP slot keeps; past this many, a new (positions, actions) bucket runs eagerly
/// (the same kernels at the same shapes, so the same answer).
pub const VP_GRAPHS: usize = 384;

/// The positions a graph is captured for: the next power of two.
pub fn vp_items_bucket(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// The actions a graph is captured for: 128-action steps up to 1,024, then 512-action steps.
pub fn vp_acts_bucket(n: usize) -> usize {
    let n = n.max(1);
    if n <= 1024 {
        n.div_ceil(128) * 128
    } else {
        n.div_ceil(512) * 512
    }
}

/// VP graphs captured by this process, and the captures that failed.
pub static VP_CAPTURED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static VP_CAPTURE_FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VpDims {
    act: usize,
    hidden: usize,
    /// The port's feature columns of an action (0 without properties).
    feats: usize,
    /// The move properties' columns (0 without properties).
    props: usize,
    heads: usize,
}

/// A VPQ arm on the card: its members (each a `Net`, the trunk under "trunk.") and the policy
/// branch's sizes (every member's policy branch has the same sizes and properties).
pub struct VpNet {
    pub members: Vec<Net>,
    d: VpDims,
    pub properties: bool,
    pub fingerprint: String,
    pub sha256: Vec<String>,
}

impl VpNet {
    pub fn upload(stream: &Arc<CudaStream>, rnets: &[RNet]) -> Result<VpNet, String> {
        let first = rnets.first().ok_or("a VPQ arm without a file")?;
        let h = &first.header;
        if h.get("kind").and_then(|k| k.as_str()) != Some("vpq") {
            return Err("not a VPQ .rnet (kind is not \"vpq\")".into());
        }
        let num = |key: &str| -> Result<usize, String> {
            h["vpq"][key].as_u64().map(|n| n as usize).ok_or(format!("the .rnet's vpq.{key}"))
        };
        let properties = h["vpq"]["properties"].as_bool().unwrap_or(false);
        let mut members = Vec::new();
        let mut sha256 = Vec::new();
        let fingerprint = h["vocab_fingerprint"].as_str().unwrap_or("").to_string();
        for rnet in rnets {
            if rnet.header.get("kind").and_then(|k| k.as_str()) != Some("vpq") {
                return Err(format!("{}: not a VPQ .rnet", rnet.source));
            }
            if rnet.header["vocab_fingerprint"].as_str().unwrap_or("") != fingerprint {
                return Err(format!("{}: another vocabulary than the arm's first file", rnet.source));
            }
            let net = Net::upload(stream, rnet)?;
            if let Some(m0) = members.first() {
                if Slot::widths_of(m0) != Slot::widths_of(&net) || m0.dims.mon != net.dims.mon || m0.dims.side != net.dims.side {
                    return Err(format!("{}: a trunk of another shape than the arm's first", rnet.source));
                }
                // The policy logits are averaged over the members: each member's policy branch
                // must read the same actions the same way (properties, widths, heads).
                if m0.dims.md != net.dims.md || m0.dims.head_in != net.dims.head_in {
                    return Err(format!("{}: a trunk of another shape than the arm's first", rnet.source));
                }
                let v = &rnet.header["vpq"];
                if v["properties"].as_bool().unwrap_or(false) != properties {
                    return Err(format!("{}: properties unlike the arm's first file's", rnet.source));
                }
                for key in ["act_dim", "policy_hidden", "heads", "features"] {
                    if v[key].as_u64() != h["vpq"][key].as_u64() {
                        return Err(format!("{}: vpq.{key} unlike the arm's first file's", rnet.source));
                    }
                }
                if properties && rnet.tensors.get("move_props").map(|t| t.0[1]) != first.tensors.get("move_props").map(|t| t.0[1]) {
                    return Err(format!("{}: move properties unlike the arm's first file's", rnet.source));
                }
            }
            sha256.push(rnet.header["sha256"].as_str().unwrap_or("").to_string());
            members.push(net);
        }
        let mut needed = vec![
            "attend.in_proj_weight", "attend.in_proj_bias", "attend.out_proj.weight", "attend.out_proj.bias",
            "attend_norm.weight", "attend_norm.bias", "context.0.weight", "context.0.bias", "context.1.weight",
            "context.1.bias", "kind.weight", "target.weight", "slot_pos.weight", "slot_mlp.0.weight",
            "slot_mlp.0.bias", "slot_mlp.1.weight", "slot_mlp.1.bias", "slot_mlp.3.weight", "slot_mlp.3.bias",
            "act_mlp.0.weight", "act_mlp.0.bias", "act_mlp.1.weight", "act_mlp.1.bias", "act_mlp.4.weight",
            "act_mlp.4.bias", "act_mlp.5.weight", "act_mlp.5.bias", "policy_head.0.weight", "policy_head.0.bias",
            "policy_head.2.weight", "policy_head.2.bias",
        ];
        if properties {
            needed.push("move_props");
        }
        for (net, rnet) in members.iter().zip(rnets) {
            for name in &needed {
                if !net.ptr.contains_key(*name) {
                    return Err(format!("{}: the VPQ .rnet has no tensor {name}", rnet.source));
                }
            }
        }
        let net = &members[0];
        let d = VpDims {
            act: num("act_dim")?,
            hidden: num("policy_hidden")?,
            feats: if properties { num("features")? } else { 0 },
            props: if properties { first.tensors["move_props"].0[1] } else { 0 },
            heads: num("heads")?,
        };
        if d.act > 256 || d.hidden > 256 || d.heads * 32 > 256 || net.dims.mon % d.heads != 0 {
            return Err("a VPQ wider than infer.cu's blocks".into());
        }
        Ok(VpNet { members, d, properties, fingerprint, sha256 })
    }

    pub fn feats(&self) -> usize {
        self.d.feats
    }

    /// Bytes of one action's row of acts (2 slots x 7 ints).
    fn act_bytes() -> usize {
        crate::legal::SLOTS * crate::legal::ACTION_FIELDS * 4
    }

    /// The sizes a slot's buffers are made for (the largest over a server's VPQ arms).
    pub fn sizes(&self) -> VpSizes {
        let n = &self.members[0].dims;
        VpSizes {
            mon_in: n.mon_in,
            mon: n.mon,
            pooled: n.pooled,
            side: n.side,
            head_in: n.head_in,
            head: n.head,
            act: self.d.act,
            hidden: self.d.hidden,
            feats: self.d.feats,
            slot_width: 16 + n.mon + n.md + self.d.props + 1 + 8 + n.mon + n.mon,
            members: self.members.len(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VpSizes {
    pub mon_in: usize,
    pub mon: usize,
    pub pooled: usize,
    pub side: usize,
    pub head_in: usize,
    pub head: usize,
    pub act: usize,
    pub hidden: usize,
    pub feats: usize,
    pub slot_width: usize,
    pub members: usize,
}

impl VpSizes {
    pub fn max(self, o: VpSizes) -> VpSizes {
        VpSizes {
            mon_in: self.mon_in.max(o.mon_in),
            mon: self.mon.max(o.mon),
            pooled: self.pooled.max(o.pooled),
            side: self.side.max(o.side),
            head_in: self.head_in.max(o.head_in),
            head: self.head.max(o.head),
            act: self.act.max(o.act),
            hidden: self.hidden.max(o.hidden),
            feats: self.feats.max(o.feats),
            slot_width: self.slot_width.max(o.slot_width),
            members: self.members.max(o.members),
        }
    }
}

/// Where a VP request's arrays lie in a slot's staging block (host and card alike): each of the
/// position's eight arrays with room for VP_ITEMS rows, then the actions, their owners and their
/// features with room for VP_ACTS rows; each at a 64-byte boundary.
#[derive(Clone, Copy, Debug)]
pub struct VpLayout {
    pub pos: [usize; 8],
    pub acts: usize,
    pub owner: usize,
    pub feats: usize,
    pub total: usize,
}

pub fn vp_layout(geom: Geometry, feats: usize) -> VpLayout {
    let row = geom.row_bytes();
    let mut at = 0usize;
    let mut next = |n: usize| {
        at = (at + 63) & !63;
        let here = at;
        at += n;
        here
    };
    let mut pos = [0usize; 8];
    for (k, p) in pos.iter_mut().enumerate() {
        *p = next(row[k] * VP_ITEMS);
    }
    let acts = next(VP_ACTS * VpNet::act_bytes());
    let owner = next(VP_ACTS * 4);
    let feats = next(VP_ACTS * feats.max(1) * 4);
    let total = (at + 63) & !63;
    VpLayout { pos, acts, owner, feats, total }
}

/// One VPQ member's activations in a VP slot (its trunk on VP_ITEMS positions, its policy branch
/// on VP_ACTS actions). An ensemble's members each have their own when they run at once.
struct VpActs {
    feat: CudaSlice<f32>,
    h0: CudaSlice<f32>,
    h1: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    sides: CudaSlice<f32>,
    head_in: CudaSlice<f32>,
    ha: CudaSlice<f32>,
    hb: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    att: CudaSlice<f32>,
    hq: CudaSlice<f32>,
    hfin: CudaSlice<f32>,
    ctx: CudaSlice<f32>,
    x: CudaSlice<f32>,
    s0: CudaSlice<f32>,
    s1: CudaSlice<f32>,
    act_in: CudaSlice<f32>,
    a0: CudaSlice<f32>,
    u: CudaSlice<f32>,
    ph: CudaSlice<f32>,
}

impl VpActs {
    /// Room for VP_ITEMS positions and `a` actions.
    fn new(stream: &Arc<CudaStream>, geom: Geometry, sizes: VpSizes, a: usize) -> Result<VpActs, String> {
        let t = 2 * geom.m * VP_ITEMS;
        let r = VP_ITEMS;
        let buf = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(|e| e.to_string());
        Ok(VpActs {
            feat: buf(t * sizes.mon_in)?,
            h0: buf(t * sizes.mon)?,
            h1: buf(t * sizes.mon)?,
            pooled: buf(2 * r * sizes.pooled)?,
            sides: buf(2 * r * sizes.side)?,
            head_in: buf(2 * r * sizes.head_in)?,
            ha: buf(2 * r * sizes.head)?,
            hb: buf(2 * r * sizes.head)?,
            qkv: buf(t * 3 * sizes.mon)?,
            att: buf(t * sizes.mon)?,
            hq: buf(t * sizes.mon)?,
            hfin: buf(t * sizes.mon)?,
            ctx: buf(2 * r * sizes.act)?,
            x: buf(2 * a * sizes.slot_width)?,
            s0: buf(2 * a * sizes.act)?,
            s1: buf(2 * a * sizes.act)?,
            act_in: buf(a * (2 * sizes.act + sizes.feats))?,
            a0: buf(a * sizes.act)?,
            u: buf(a * sizes.act)?,
            ph: buf(a * sizes.hidden)?,
        })
    }
}

pub struct VpSlot {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    gemm: std::cell::Cell<GemmMode>,
    event: CudaEvent,
    geom: Geometry,
    pub layout: VpLayout,
    stage_host: Pinned,
    stage_dev: CudaSlice<u8>,
    out_dev: CudaSlice<f64>,
    out_host: Pinned,
    _workspace: CudaSlice<u8>,
    /// Activations: one set per member that runs at once (`acts[0]` when they run one after
    /// another).
    acts: Vec<VpActs>,
    /// IKA-FJ: side streams for members 1.. of an ensemble, and the event they fork on.
    lanes: Vec<Lane>,
    fork: CudaEvent,
    vlogits: CudaSlice<f32>,
    /// An ensemble arm's members' policy logits, VP_ACTS apart, before their mean (one element
    /// when no arm has more than one member).
    plogits: CudaSlice<f64>,
    /// (arm's address, positions bucket, actions bucket) -> its graph.
    graphs: HashMap<(usize, usize, usize), CudaGraph>,
    failed: std::collections::HashSet<(usize, usize, usize)>,
}

unsafe impl Send for VpSlot {}

impl VpSlot {
    /// `parallel`: whether an ensemble's members run at once (a set of activations and a side
    /// stream for each member past the first).
    pub fn new(gpu: &Gpu, geom: Geometry, sizes: VpSizes, parallel: bool) -> Result<VpSlot, String> {
        if 2 * geom.m > 32 {
            return Err("the VPQ's attention reads at most 32 Pokemon rows a position".into());
        }
        let e = |e: cudarc::driver::DriverError| e.to_string();
        let stream = gpu.ctx.new_stream().map_err(e)?;
        let (blas, workspace) = blas_on(&stream)?;
        let layout = vp_layout(geom, sizes.feats);
        let r = VP_ITEMS;
        let a = VP_ACTS;
        let sets = if parallel { sizes.members.max(1) } else { 1 };
        // The slot's own activations hold VP_ACTS actions; a lane's hold VP_FORK_MAX_ACTS.
        let acts = (0..sets)
            .map(|j| VpActs::new(&stream, geom, sizes, if j == 0 { VP_ACTS } else { VP_FORK_MAX_ACTS }))
            .collect::<Result<Vec<_>, _>>()?;
        let lanes = (1..sets).map(|_| Lane::new(gpu)).collect::<Result<Vec<_>, _>>()?;
        let slot = VpSlot {
            event: gpu.ctx.new_event(Some(dsys::CUevent_flags::CU_EVENT_BLOCKING_SYNC)).map_err(e)?,
            fork: gpu.ctx.new_event(None).map_err(e)?,
            stage_host: Pinned::new(layout.total)?,
            stage_dev: stream.alloc_zeros::<u8>(layout.total).map_err(e)?,
            out_dev: stream.alloc_zeros::<f64>(VP_ITEMS + VP_ACTS).map_err(e)?,
            out_host: Pinned::new((VP_ITEMS + VP_ACTS) * 8)?,
            acts,
            lanes,
            vlogits: stream.alloc_zeros::<f32>((sizes.members.max(1) * r).max(1)).map_err(e)?,
            plogits: stream
                .alloc_zeros::<f64>(if sizes.members > 1 { sizes.members * a } else { 1 })
                .map_err(e)?,
            graphs: HashMap::new(),
            failed: Default::default(),
            _workspace: workspace,
            stream,
            blas,
            gemm: std::cell::Cell::new(GemmMode::Fp32),
            geom,
            layout,
        };
        slot.stream.synchronize().map_err(e)?;
        Ok(slot)
    }

    pub fn geometry(&self) -> Geometry {
        self.geom
    }

    /// The pinned staging block, `n` bytes from `at`.
    pub fn stage_mut(&mut self, at: usize, n: usize) -> Result<&mut [u8], String> {
        if at + n > self.layout.total {
            return Err("a VP request's arrays do not fit the slot".into());
        }
        Ok(self.stage_host.slice_mut(at, n))
    }

    fn p<T>(&self, s: &CudaSlice<T>) -> u64 {
        ptr(s, &self.stream)
    }

    /// Member `lane`'s stream, cuBLAS handle and activations (0: the slot's own).
    fn lane(&self, lane: usize) -> (&Arc<CudaStream>, &CudaBlas, &VpActs) {
        if lane == 0 {
            (&self.stream, &self.blas, &self.acts[0])
        } else {
            let l = &self.lanes[lane - 1];
            (&l.stream, &l.blas, &self.acts[lane])
        }
    }

    fn bias(s: &Arc<CudaStream>, k: &Kernels, x: u64, rows: usize, n: usize, b: u64) -> Result<(), String> {
        let (n, total) = (n as i32, (rows * n) as i32);
        let mut l = s.launch_builder(&k.add_bias);
        l.arg(&x).arg(&b).arg(&n).arg(&total);
        unsafe { l.launch(cfg((total as usize).div_ceil(256).max(1), 256)) }.map(|_| ()).map_err(|e| e.to_string())
    }

    /// Member `j`'s trunk and value head on the first `rows` positions, on lane `lane`: the
    /// Pokemon rows (`h1`), the side vectors, the head's input (`head_in`: both orders) and the
    /// logit into `vlogits[j * rows ..]`.
    fn trunk(&self, k: &Kernels, net: &Net, rows: usize, j: usize, lane: usize) -> Result<(), String> {
        let d = &net.dims;
        let g = self.geom;
        let (s, blas, a) = self.lane(lane);
        let mode = self.gemm.get();
        let lin = |w: u64, x: u64, y: u64, n: usize, kk: usize, rows: usize| sgemm_nt(blas, mode, w, x, y, n, kk, rows, 0.0);
        let t = 2 * g.m * rows;
        let base = self.p(&self.stage_dev);
        let inp: Vec<u64> = self.layout.pos.iter().map(|o| base + *o as u64).collect();
        let (feat, h0, h1) = (ptr(&a.feat, s), ptr(&a.h0, s), ptr(&a.h1, s));
        let (pooled, sides, head_in) = (ptr(&a.pooled, s), ptr(&a.sides, s), ptr(&a.head_in, s));
        let (ha, hb) = (ptr(&a.ha, s), ptr(&a.hb, s));
        let i = |v: usize| v as i32;
        {
            let (sd, ad, idd, md) = (i(d.sd), i(d.ad), i(d.id), i(d.md));
            let (nsp, nab, nit, nmv) = (i(d.vocab[0]), i(d.vocab[1]), i(d.vocab[2]), i(d.vocab[3]));
            let (wm, id_lo, n_ids, cut, mon_in) = (i(g.wm), i(d.id_lo), i(d.n_ids), i(d.mon_cut), i(d.mon_in));
            let (es, ea, ei, em) =
                (net.w("species.weight"), net.w("ability.weight"), net.w("item.weight"), net.w("move.weight"));
            let mut l = s.launch_builder(&k.mon_features);
            l.arg(&inp[0]).arg(&inp[1]).arg(&inp[2]).arg(&inp[3]).arg(&inp[4]);
            l.arg(&es).arg(&ea).arg(&ei).arg(&em);
            l.arg(&sd).arg(&ad).arg(&idd).arg(&md).arg(&nsp).arg(&nab).arg(&nit).arg(&nmv);
            l.arg(&wm).arg(&id_lo).arg(&n_ids).arg(&cut).arg(&mon_in).arg(&feat);
            unsafe { l.launch(cfg(t, 128)) }.map_err(|e| e.to_string())?;
        }
        lin(net.w("mon_mlp.0.weight"), feat, h0, d.mon, d.mon_in, t)?;
        bln_on(s, k, h0, t, d.mon, net.w("mon_mlp.0.bias"), net.w("mon_mlp.1.weight"), net.w("mon_mlp.1.bias"))?;
        lin(net.w("mon_mlp.3.weight"), h0, h1, d.mon, d.mon, t)?;
        bln_on(s, k, h1, t, d.mon, net.w("mon_mlp.3.bias"), net.w("mon_mlp.4.weight"), net.w("mon_mlp.4.bias"))?;
        {
            let (m, wm, act, ws, sc, dd) = (i(g.m), i(g.wm), i(d.active), i(g.ws), i(d.side_cut), i(d.mon));
            let mut l = s.launch_builder(&k.pool);
            l.arg(&m).arg(&h1).arg(&inp[5]).arg(&inp[4]).arg(&wm).arg(&act).arg(&inp[6]);
            l.arg(&ws).arg(&sc).arg(&dd).arg(&pooled);
            unsafe { l.launch(cfg(2 * rows, 256)) }.map_err(|e| e.to_string())?;
        }
        lin(net.w("side_mlp.0.weight"), pooled, sides, d.side, d.pooled, 2 * rows)?;
        bln_on(s, k, sides, 2 * rows, d.side, net.w("side_mlp.0.bias"), net.w("side_mlp.1.weight"), net.w("side_mlp.1.bias"))?;
        {
            let (r, sd, wf, fc) = (i(rows), i(d.side), i(g.wf), i(d.field_cut));
            let mut l = s.launch_builder(&k.head_input);
            l.arg(&r).arg(&sides).arg(&sd).arg(&inp[7]).arg(&wf).arg(&fc).arg(&head_in);
            unsafe { l.launch(cfg(2 * rows, 256)) }.map_err(|e| e.to_string())?;
        }
        // hidden layers ping-pong between `ha` and `hb` (as `Slot::run_net`)
        lin(net.w("head.0.weight"), head_in, ha, d.head, d.head_in, 2 * rows)?;
        bln_on(s, k, ha, 2 * rows, d.head, net.w("head.0.bias"), net.w("head.1.weight"), net.w("head.1.bias"))?;
        let mut top = ha;
        for layer in 1..d.head_layers {
            let next = if top == ha { hb } else { ha };
            let (lname, norm) = (format!("head.{}", 4 * layer), format!("head.{}", 4 * layer + 1));
            lin(net.w(&format!("{lname}.weight")), top, next, d.head, d.head, 2 * rows)?;
            let (b, g, be) =
                (net.w(&format!("{lname}.bias")), net.w(&format!("{norm}.weight")), net.w(&format!("{norm}.bias")));
            bln_on(s, k, next, 2 * rows, d.head, b, g, be)?;
            top = next;
        }
        {
            let (r, hd) = (i(rows), i(d.head));
            let logits = self.p(&self.vlogits) + (j * rows * 4) as u64;
            let last = format!("head.{}", 4 * d.head_layers);
            let (w, b) = (net.w(&format!("{last}.weight")), net.w(&format!("{last}.bias")));
            let mut l = s.launch_builder(&k.head_final);
            l.arg(&r).arg(&top).arg(&hd).arg(&w).arg(&b).arg(&logits);
            unsafe { l.launch(cfg(rows, 256)) }.map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// The policy branch of member `j` (its trunk just run on the same lane) on `rows` positions
    /// and `acts` actions: each action's logit into the output after the V's (`out[rows + n]`)
    /// when the arm has one member, else into member `j`'s row of `plogits`
    /// (`plogits[j * VP_ACTS + n]`).
    fn policy(&self, k: &Kernels, vp: &VpNet, j: usize, rows: usize, acts: usize, lane: usize) -> Result<(), String> {
        let net = &vp.members[j];
        let (d, q) = (&net.dims, &vp.d);
        let g = self.geom;
        let (s, blas, a) = self.lane(lane);
        let mode = self.gemm.get();
        let lin = |w: u64, x: u64, y: u64, n: usize, kk: usize, rows: usize| sgemm_nt(blas, mode, w, x, y, n, kk, rows, 0.0);
        let t = 2 * g.m * rows;
        let i = |v: usize| v as i32;
        let base = self.p(&self.stage_dev);
        let (acts_at, owner_at, feats_at) =
            (base + self.layout.acts as u64, base + self.layout.owner as u64, base + self.layout.feats as u64);
        // attention over each position's rows: hfin = attend_norm(h1 + attention(h1))
        let (h1, qkv, att, hq, hfin) = (ptr(&a.h1, s), ptr(&a.qkv, s), ptr(&a.att, s), ptr(&a.hq, s), ptr(&a.hfin, s));
        let mask = base + self.layout.pos[5] as u64;
        lin(net.raw("attend.in_proj_weight"), h1, qkv, 3 * d.mon, d.mon, t)?;
        Self::bias(s, k, qkv, t, 3 * d.mon, net.raw("attend.in_proj_bias"))?;
        {
            let (tokens, heads, hd) = (i(2 * g.m), i(q.heads), i(d.mon / q.heads));
            let mut l = s.launch_builder(&k.attend);
            l.arg(&qkv).arg(&mask).arg(&tokens).arg(&heads).arg(&hd).arg(&att);
            unsafe { l.launch(cfg(t, d.mon)) }.map_err(|e| e.to_string())?;
        }
        lin(net.raw("attend.out_proj.weight"), att, hq, d.mon, d.mon, t)?;
        Self::bias(s, k, hq, t, d.mon, net.raw("attend.out_proj.bias"))?;
        {
            let (gamma, beta, n) = (net.raw("attend_norm.weight"), net.raw("attend_norm.bias"), i(d.mon));
            let mut l = s.launch_builder(&k.ln_residual);
            l.arg(&h1).arg(&hq).arg(&gamma).arg(&beta).arg(&hfin).arg(&n);
            unsafe { l.launch(cfg(t, 256)) }.map_err(|e| e.to_string())?;
        }
        // each side's context: `head_in` holds (own, other, field) of side 0 then of side 1
        let (head_in, ctx) = (ptr(&a.head_in, s), ptr(&a.ctx, s));
        lin(net.raw("context.0.weight"), head_in, ctx, q.act, d.head_in, 2 * rows)?;
        bln_on(s, k, ctx, 2 * rows, q.act, net.raw("context.0.bias"), net.raw("context.1.weight"), net.raw("context.1.bias"))?;
        let slot_width = 16 + d.mon + d.md + q.props + 1 + 8 + d.mon + d.mon;
        let (x, s0, s1, act_in, a0, u, ph) =
            (ptr(&a.x, s), ptr(&a.s0, s), ptr(&a.s1, s), ptr(&a.act_in, s), ptr(&a.a0, s), ptr(&a.u, s), ptr(&a.ph, s));
        let owners = i(2 * rows);
        {
            let (m, hd, md, pd, nmv) = (i(g.m), i(d.mon), i(d.md), i(q.props), i(d.vocab[3]));
            let (kind_w, target_w, move_w) = (net.raw("kind.weight"), net.raw("target.weight"), net.w("move.weight"));
            let props = if q.props > 0 { net.raw("move_props") } else { kind_w };
            let mut l = s.launch_builder(&k.vp_action_input);
            l.arg(&acts_at).arg(&owner_at).arg(&owners).arg(&hfin).arg(&m).arg(&hd).arg(&kind_w).arg(&target_w);
            l.arg(&move_w).arg(&md).arg(&props).arg(&pd).arg(&nmv).arg(&x);
            unsafe { l.launch(cfg(acts * 2, 256)) }.map_err(|e| e.to_string())?;
        }
        lin(net.raw("slot_mlp.0.weight"), x, s0, q.act, slot_width, acts * 2)?;
        bln_on(s, k, s0, acts * 2, q.act, net.raw("slot_mlp.0.bias"), net.raw("slot_mlp.1.weight"), net.raw("slot_mlp.1.bias"))?;
        lin(net.raw("slot_mlp.3.weight"), s0, s1, q.act, q.act, acts * 2)?;
        {
            let (bias, pos) = (net.raw("slot_mlp.3.bias"), net.raw("slot_pos.weight"));
            let (ad, nf, positions) = (i(q.act), i(q.feats), i(rows));
            let mut l = s.launch_builder(&k.vp_slot_sum);
            l.arg(&s1).arg(&bias).arg(&pos).arg(&ctx).arg(&owner_at).arg(&owners).arg(&positions);
            l.arg(&feats_at).arg(&ad).arg(&nf).arg(&act_in);
            unsafe { l.launch(cfg(acts, 256)) }.map_err(|e| e.to_string())?;
        }
        lin(net.raw("act_mlp.0.weight"), act_in, a0, q.act, 2 * q.act + q.feats, acts)?;
        bln_on(s, k, a0, acts, q.act, net.raw("act_mlp.0.bias"), net.raw("act_mlp.1.weight"), net.raw("act_mlp.1.bias"))?;
        lin(net.raw("act_mlp.4.weight"), a0, u, q.act, q.act, acts)?;
        bln_on(s, k, u, acts, q.act, net.raw("act_mlp.4.bias"), net.raw("act_mlp.5.weight"), net.raw("act_mlp.5.bias"))?;
        lin(net.raw("policy_head.0.weight"), u, ph, q.hidden, q.act, acts)?;
        {
            let (n, total) = (i(q.hidden), i(acts * q.hidden));
            let b = net.raw("policy_head.0.bias");
            let mut l = s.launch_builder(&k.bias_gelu);
            l.arg(&ph).arg(&b).arg(&n).arg(&total);
            unsafe { l.launch(cfg((acts * q.hidden).div_ceil(256).max(1), 256)) }.map_err(|e| e.to_string())?;
        }
        {
            let out = if vp.members.len() == 1 {
                self.p(&self.out_dev) + (rows * 8) as u64
            } else {
                self.p(&self.plogits) + (j * VP_ACTS * 8) as u64
            };
            let (hd, w, b) = (i(q.hidden), net.raw("policy_head.2.weight"), net.raw("policy_head.2.bias"));
            let mut l = s.launch_builder(&k.row_logit);
            l.arg(&ph).arg(&hd).arg(&w).arg(&b).arg(&out);
            unsafe { l.launch(cfg(acts, 256)) }.map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Every member's trunk and policy, the policy logits' mean and the V's: the whole answer
    /// on the card. An ensemble runs at once when the slot has lanes for it (member j's trunk and
    /// policy on lane j), else one after another; the means are the same kernels either way.
    fn compute(&self, k: &Kernels, vp: &VpNet, rows: usize, acts: usize) -> Result<(), String> {
        let n = vp.members.len();
        if n > 1 && self.lanes.len() + 1 >= n && acts <= VP_FORK_MAX_ACTS {
            let lanes = &self.lanes[..n - 1];
            fork_lanes(&self.stream, &self.fork, lanes)?;
            let mut first_err: Option<String> = None;
            for (j, net) in vp.members.iter().enumerate() {
                let r = self
                    .trunk(k, net, rows, j, j)
                    .and_then(|()| self.policy(k, vp, j, rows, acts, j));
                if let Err(e) = r {
                    first_err.get_or_insert(e);
                }
            }
            let join = join_lanes(&self.stream, lanes);
            if let Some(e) = first_err {
                return Err(e);
            }
            join?;
        } else {
            for (j, net) in vp.members.iter().enumerate() {
                self.trunk(k, net, rows, j, 0)?;
                self.policy(k, vp, j, rows, acts, 0)?;
            }
        }
        if n > 1 {
            let (na, m, stride) = (acts as i32, n as i32, VP_ACTS as i32);
            let (stack, out) = (self.p(&self.plogits), self.p(&self.out_dev) + (rows * 8) as u64);
            let mut l = self.stream.launch_builder(&k.logit_mean);
            l.arg(&na).arg(&m).arg(&stride).arg(&stack).arg(&out);
            unsafe { l.launch(cfg(acts.div_ceil(256).max(1), 256)) }.map_err(|e| e.to_string())?;
        }
        let (r, nn) = (rows as i32, n as i32);
        let (logits, out) = (self.p(&self.vlogits), self.p(&self.out_dev));
        let mut l = self.stream.launch_builder(&k.finalize);
        l.arg(&r).arg(&nn).arg(&logits).arg(&out);
        unsafe { l.launch(cfg(rows.div_ceil(256), 256)) }.map(|_| ()).map_err(|e| e.to_string())
    }

    /// The staged block's first `rows` positions and `acts` actions to the card.
    fn copy_in(&self, vp: &VpNet, rows: usize, acts: usize) -> Result<(), String> {
        let row = self.geom.row_bytes();
        let base = self.p(&self.stage_dev);
        let mut pieces: Vec<(usize, usize)> = (0..8).map(|k| (self.layout.pos[k], rows * row[k])).collect();
        pieces.push((self.layout.acts, acts * VpNet::act_bytes()));
        pieces.push((self.layout.owner, acts * 4));
        if vp.d.feats > 0 {
            pieces.push((self.layout.feats, acts * vp.d.feats * 4));
        }
        for (at, n) in pieces {
            let src = unsafe { std::slice::from_raw_parts(self.stage_host.ptr.add(at), n) };
            unsafe { dres::memcpy_htod_async(base + at as u64, src, self.stream.cu_stream()) }.map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn copy_out(&self, n: usize) -> Result<(), String> {
        let dst = unsafe { std::slice::from_raw_parts_mut(self.out_host.ptr as *mut f64, n) };
        unsafe { dres::memcpy_dtoh_async(dst, self.p(&self.out_dev), self.stream.cu_stream()) }.map_err(|e| e.to_string())
    }

    /// The answer of `items` positions and `acts` actions laid into the staging block (positions
    /// at their rows, actions at theirs with their owners): `[V of each position (rows
    /// padded to its bucket)][each action's logit]`, valid until the next call, and the bucket's
    /// positions (where the logits start). With `graphs` the bucket's graph is replayed (captured
    /// on first use); without, or where a capture fails, the same kernels run eagerly at the
    /// bucket's shapes. A failure of the graph road comes back beside the values.
    pub fn answer(
        &mut self,
        gpu: &Gpu,
        vp: &VpNet,
        gemm: GemmMode,
        items: usize,
        acts: usize,
        graphs: bool,
    ) -> Result<(&[f64], usize, Option<String>), String> {
        if items == 0 || items > VP_ITEMS {
            return Err(format!("a VP request holds 1 to {VP_ITEMS} positions, not {items}"));
        }
        if acts > VP_ACTS {
            return Err(format!("a VP request holds at most {VP_ACTS} actions, not {acts}"));
        }
        let (rows, n) = (vp_items_bucket(items), vp_acts_bucket(acts).min(VP_ACTS));
        self.gemm.set(gemm);
        let k = &gpu.kernels;
        let key = (vp as *const VpNet as usize, rows, n);
        let mut note = None;
        let mut done = false;
        if graphs && !self.failed.contains(&key) && (self.graphs.contains_key(&key) || self.graphs.len() < VP_GRAPHS) {
            if !self.graphs.contains_key(&key) {
                match self.capture(k, vp, rows, n) {
                    Ok(graph) => {
                        self.graphs.insert(key, graph);
                    }
                    Err(why) => {
                        if VP_CAPTURE_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                            eprintln!("  a VP capture failed; that bucket runs eagerly from now on: {why}");
                        }
                        self.failed.insert(key);
                        note = Some(why);
                    }
                }
            }
            if let Some(graph) = self.graphs.get(&key) {
                graph.launch().map_err(|e| e.to_string())?;
                done = true;
            }
        }
        if !done {
            self.copy_in(vp, rows, n)?;
            self.compute(k, vp, rows, n)?;
            self.copy_out(rows + n)?;
        }
        self.event.record(&self.stream).map_err(|e| e.to_string())?;
        wait_event(&self.event)?;
        Ok((unsafe { std::slice::from_raw_parts(self.out_host.ptr as *const f64, rows + n) }, rows, note))
    }

    /// One eager run (kernels loaded, cuBLAS set up), then the copies and the kernels captured.
    fn capture(&self, k: &Kernels, vp: &VpNet, rows: usize, n: usize) -> Result<CudaGraph, String> {
        self.compute(k, vp, rows, n)?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.stream
            .begin_capture(dsys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| e.to_string())?;
        let result = (|| {
            self.copy_in(vp, rows, n)?;
            self.compute(k, vp, rows, n)?;
            self.copy_out(rows + n)
        })();
        let graph = self
            .stream
            .end_capture(dsys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .map_err(|e| e.to_string());
        result?;
        let graph = graph?;
        VP_CAPTURED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        graph.ok_or_else(|| "a VP capture came back empty".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vp_buckets_hold_their_counts() {
        for n in 1..=VP_ITEMS {
            let b = vp_items_bucket(n);
            assert!(b >= n && b <= VP_ITEMS && (b == 1 || b / 2 < n), "{n} -> {b}");
        }
        for n in 1..=VP_ACTS {
            let b = vp_acts_bucket(n);
            assert!(b >= n && b <= VP_ACTS, "{n} -> {b}");
            assert!(b - n < if n <= 1024 { 128 } else { 512 }, "{n} -> {b}");
        }
    }

    #[test]
    fn every_row_count_has_a_bucket_that_holds_it_and_is_the_smallest() {
        for rows in 1..=MAX_ROWS {
            let b = bucket_of(rows);
            assert!(b < BUCKETS, "{rows}");
            assert!(bucket_rows(b) >= rows, "{rows} in bucket {b} of {}", bucket_rows(b));
            if b > 0 {
                assert!(bucket_rows(b - 1) < rows, "{rows} would fit bucket {}", b - 1);
            }
        }
        assert_eq!(bucket_rows(BUCKETS - 1), MAX_ROWS);
    }

    #[test]
    fn gemm_modes_parse_and_a_named_arm_overrides_the_default() {
        assert_eq!(GemmMode::parse("f16"), Ok(GemmMode::F16));
        assert_eq!(GemmMode::parse("bf16"), Ok(GemmMode::Bf16));
        assert!(GemmMode::parse("half").is_err());
        let modes = GemmModes { value: GemmMode::Fp32, q: GemmMode::Fp32, arms: vec![("value".into(), GemmMode::F16)] };
        assert_eq!(modes.of_arm("value"), GemmMode::F16);
        assert_eq!(modes.of_arm("baseline"), GemmMode::Fp32);
    }

    #[test]
    fn a_rows_bytes_follow_the_encoders_arrays() {
        let g = Geometry { m: 4, wm: 100, ws: 38, wf: 25 };
        // species, ability, item (2 x m i32), moves (2 x m x 4 i32), mon, mask, side, field.
        assert_eq!(g.row_bytes(), [32, 32, 32, 128, 3200, 32, 304, 100]);
    }
}
