//! `infer-bench`: times the inference server's graphs on the card, one GEMM mode a process.
//!
//!     pokeuraou-engine infer-bench --regulation R.json --arm A.rnet [B.rnet ...] [--q Q.rnet]
//!         [--mode fp32|tf32|f16|bf16|skip] [--reps N] [--rows 1,64,...] [--pools 16,64,...]
//!
//! Inputs are zeros (index 0 everywhere): the kernels' and products' time does not depend on
//! the values. A value request is timed as the server times "on the card" (graph launch to the
//! event's wake-up); a Q request as one item of an n x n pool, both sides graphs.

use crate::encode::Encoder;
use crate::infer_gpu::{self, Geometry, GemmMode, Gpu, Net, QItem, QNet, QSlot, Slot};
use crate::reg::Reg;
use crate::rnet;
use std::time::Instant;

fn list(s: &str) -> Vec<usize> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().expect("a number")).collect()
}

fn summary(mut us: Vec<f64>) -> (f64, f64, f64) {
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = us.iter().sum::<f64>() / us.len() as f64;
    (us[us.len() / 2], mean, us[us.len() / 10])
}

pub fn main(args: &[String]) {
    let mut regulation = None;
    let mut arm: Vec<String> = Vec::new();
    let mut q = None;
    let mut mode = "fp32".to_string();
    let mut q_mode = None;
    let mut reps = 200usize;
    let mut rows = list("1,4,16,64,128,256,512,1024,2048,4096");
    let mut pools = list("8,16,32,64,128");
    let mut dll_dir = None;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--regulation" => regulation = Some(v),
            "--arm" => {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") {
                    arm.push(args[i].clone());
                    i += 1;
                }
                continue;
            }
            "--q" => q = Some(v),
            "--mode" => mode = v,
            "--q-mode" => q_mode = Some(v),
            "--reps" => reps = v.parse().expect("reps"),
            "--rows" => rows = list(&v),
            "--pools" => pools = list(&v),
            "--dll-dir" => dll_dir = Some(v),
            other => panic!("infer-bench: unknown {other}"),
        }
        i += 2;
    }
    if let Some(dir) = dll_dir.or_else(|| std::env::var("POKEURAOU_CUDA_DLLS").ok()) {
        let path = std::env::var("PATH").unwrap_or_default();
        std::env::set_var("PATH", format!("{dir};{path}"));
    }
    let mode = GemmMode::parse(&mode).unwrap_or_else(|e| panic!("{e}"));
    let q_mode = q_mode.map(|m| GemmMode::parse(&m).unwrap_or_else(|e| panic!("{e}"))).unwrap_or(mode);
    let reg = Reg::load(&regulation.expect("--regulation")).expect("regulation");
    let w = Encoder::new(&reg).widths;
    let geom = Geometry { m: w.mons_per_side, wm: w.mon, ws: w.side, wf: w.field };
    let gpu = Gpu::new(0).expect("gpu");
    let stream = gpu.ctx.new_stream().expect("stream");
    println!("mode {mode:?} q_mode {q_mode:?} device {} m {} wm {} ws {} wf {}", gpu.versions.device, geom.m, geom.wm, geom.ws, geom.wf);
    if !arm.is_empty() {
        let nets: Vec<Net> = arm.iter().map(|f| Net::upload(&stream, &rnet::read(f).expect("rnet")).expect("upload")).collect();
        stream.synchronize().unwrap();
        let widest = nets.iter().map(Slot::widths_of).fold((0, 0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2)));
        let mut slot = Slot::new(&gpu, geom, 1, widest).expect("slot");
        slot.capture_arm(&gpu, &nets, mode).expect("capture");
        for &r in &rows {
            for _ in 0..20 {
                slot.score(0, r).unwrap();
            }
            let mut us = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                slot.score(0, r).unwrap();
                us.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let (med, mean, p10) = summary(us);
            println!("value rows {r:5} nets {} median_us {med:9.1} mean_us {mean:9.1} p10_us {p10:9.1}", nets.len());
        }
    }
    if let Some(qf) = q {
        let qnet = QNet::upload(&stream, &rnet::read(&qf).expect("q rnet")).expect("q upload");
        stream.synchronize().unwrap();
        let mut slot = QSlot::new(&gpu, geom, &qnet, q_mode).expect("q slot");
        let (fixed, total) = infer_gpu::q_fixed(geom, qnet.feats());
        for &n in &pools {
            let item = QItem { offsets: fixed, n0: n, n1: n, cells_at: 0 };
            slot.stage_mut(0, total).unwrap().fill(0);
            for _ in 0..20 {
                let (_, failed) = slot.matrices(&gpu, &qnet, std::slice::from_ref(&item), total, n * n, true).unwrap();
                assert!(failed.is_none(), "the graph road failed, the timing would be the eager road's: {failed:?}");
            }
            let mut us = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                slot.matrices(&gpu, &qnet, std::slice::from_ref(&item), total, n * n, true).unwrap();
                us.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let (med, mean, p10) = summary(us);
            println!("q pool {n:5} median_us {med:9.1} mean_us {mean:9.1} p10_us {p10:9.1}");
        }
    }
}
