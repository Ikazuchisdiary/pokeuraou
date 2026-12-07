//! `infer-bench`: times the inference server's graphs on the card, one GEMM mode a process.
//!
//!     pokeuraou-engine infer-bench --regulation R.json --arm A.rnet [B.rnet ...] [--q Q.rnet]
//!         [--vpq A.rnet [B.rnet ...]] [--vp-shapes 1x64,10x75,...] [--fork-join both|0|1]
//!         [--mode fp32|tf32|f16|bf16|skip] [--reps N] [--rows 1,64,...] [--pools 16,64,...] [--seed S]
//!
//! Inputs are random (seeded): the kernels' and products' time does not depend on the values, and
//! random rows make the bit comparison mean something. A value request is timed as the server times
//! "on the card" (graph launch to the event's wake-up); a VP request as `vp_batch` of `items`
//! positions with `per` actions each; a Q request as one item of an n x n pool, both sides graphs.
//!
//! IKA-FJ: an ensemble (`--arm` or `--vpq` of 2 or more files) runs both ways by default: its
//! members one after another (`serial`, the road before fork-join) and at once (`fork_join`), timed
//! alternately on the same inputs, and the two answers compared bit for bit.

use crate::encode::Encoder;
use crate::infer_gpu::{self, Geometry, GemmMode, Gpu, Net, NetWidths, QItem, QNet, QSlot, Slot, VpNet, VpSlot};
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

/// xorshift64*: the bench's inputs, the same for every road of one seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn int(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % (hi - lo) as u64) as i32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// One row's eight arrays (`inference.ARRAYS`) as bytes: ids small (the kernels clamp them to the
/// vocabulary), floats in [0, 1), the mask mostly on.
fn random_row(rng: &mut Rng, k: usize, bytes: &mut [u8]) {
    for v in bytes.chunks_exact_mut(4) {
        let word = match k {
            0..=3 => rng.int(0, 64).to_le_bytes(),
            5 => (if rng.int(0, 8) == 0 { 0.0f32 } else { 1.0 }).to_le_bytes(),
            _ => rng.unit().to_le_bytes(),
        };
        v.copy_from_slice(&word);
    }
}

fn fill_value_inputs(slot: &mut Slot, geom: Geometry, seed: u64) {
    let mut rng = Rng(seed | 1);
    for k in 0..8 {
        let _ = geom;
        random_row(&mut rng, k, slot.input(k, 0, infer_gpu::MAX_ROWS));
    }
}

/// `items` positions with `per` actions each (half a side, owners row * 2 + side), staged as
/// `infer_server::stage_vp` stages a request.
fn fill_vp_inputs(slot: &mut VpSlot, geom: Geometry, feats: usize, items: usize, per: usize, seed: u64) {
    let mut rng = Rng(seed | 1);
    let layout = slot.layout;
    let row = geom.row_bytes();
    for r in 0..items {
        for k in 0..8 {
            random_row(&mut rng, k, slot.stage_mut(layout.pos[k] + r * row[k], row[k]).unwrap());
        }
    }
    let act_bytes = crate::legal::SLOTS * crate::legal::ACTION_FIELDS * 4;
    let mut at = 0usize;
    for r in 0..items {
        for side in 0..2 {
            let n = if side == 0 { per / 2 } else { per - per / 2 };
            for v in slot.stage_mut(layout.acts + at * act_bytes, n * act_bytes).unwrap().chunks_exact_mut(4) {
                v.copy_from_slice(&rng.int(-1, 5).to_le_bytes());
            }
            for v in slot.stage_mut(layout.owner + at * 4, n * 4).unwrap().chunks_exact_mut(4) {
                v.copy_from_slice(&((r * 2 + side) as i32).to_le_bytes());
            }
            if feats > 0 {
                for v in slot.stage_mut(layout.feats + at * feats * 4, n * feats * 4).unwrap().chunks_exact_mut(4) {
                    v.copy_from_slice(&rng.unit().to_le_bytes());
                }
            }
            at += n;
        }
    }
}

pub fn main(args: &[String]) {
    let mut regulation = None;
    let mut arm: Vec<String> = Vec::new();
    let mut vpq: Vec<String> = Vec::new();
    let mut q = None;
    let mut mode = "fp32".to_string();
    let mut q_mode = None;
    let mut reps = 200usize;
    let mut rows = list("1,4,16,64,128,256,512,1024,2048,4096");
    let mut pools = list("8,16,32,64,128");
    let mut vp_shapes: Vec<(usize, usize)> = vec![(1, 64), (10, 75), (64, 75)];
    let mut fork_join = "both".to_string();
    let mut seed = 461u64;
    let mut dll_dir = None;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--regulation" => regulation = Some(v),
            "--arm" | "--vpq" => {
                let into = if args[i] == "--arm" { &mut arm } else { &mut vpq };
                i += 1;
                while i < args.len() && !args[i].starts_with("--") {
                    into.push(args[i].clone());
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
            "--vp-shapes" => {
                vp_shapes = v
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(|x| {
                        let (a, b) = x.split_once('x').expect("ITEMSxPER");
                        (a.parse().expect("items"), b.parse().expect("per"))
                    })
                    .collect()
            }
            "--fork-join" => fork_join = v,
            "--seed" => seed = v.parse().expect("seed"),
            "--dll-dir" => dll_dir = Some(v),
            other => panic!("infer-bench: unknown {other}"),
        }
        i += 2;
    }
    assert!(["both", "0", "1"].contains(&fork_join.as_str()), "--fork-join takes both, 0 or 1");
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
        let widths = nets.iter().fold(NetWidths::default(), |a, n| a.max(NetWidths::of(n)));
        // IKA-FJ: the serial road (members one after another, the road before fork-join) and the
        // fork-join road on the same inputs, timed alternately, their answers compared bit for bit.
        let mut roads: Vec<(&str, Slot)> = Vec::new();
        for (name, members) in [("serial", 1), ("fork_join", nets.len())] {
            if (name == "serial" && fork_join == "1") || (name == "fork_join" && (fork_join == "0" || nets.len() == 1)) {
                continue;
            }
            // The fork-join road at every size here (`ForkJoin::On`), so each bucket shows both.
            let mut slot = Slot::new(&gpu, geom, 1, widths, members, 0).expect("slot");
            fill_value_inputs(&mut slot, geom, seed);
            slot.capture_arm(&gpu, &nets, mode).expect("capture");
            roads.push((name, slot));
        }
        for &r in &rows {
            for (_, slot) in roads.iter_mut() {
                for _ in 0..20 {
                    slot.score(0, r).unwrap();
                }
            }
            let mut us: Vec<Vec<f64>> = vec![Vec::with_capacity(reps); roads.len()];
            for rep in 0..reps {
                // ABBA: the order alternates rep by rep, so a drift of the card's clock lands on both.
                let order: Vec<usize> = if rep % 2 == 0 { (0..roads.len()).collect() } else { (0..roads.len()).rev().collect() };
                for k in order {
                    let t = Instant::now();
                    roads[k].1.score(0, r).unwrap();
                    us[k].push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
            let mut line = format!("value rows {r:5} nets {}", nets.len());
            let mut medians = Vec::new();
            for ((name, _), times) in roads.iter().zip(us) {
                let (med, mean, p10) = summary(times);
                medians.push(med);
                line += &format!(" | {name} median_us {med:9.1} mean_us {mean:9.1} p10_us {p10:9.1}");
            }
            if roads.len() == 2 {
                let a = roads[0].1.score(0, r).unwrap().to_vec();
                let b = roads[1].1.score(0, r).unwrap().to_vec();
                let differ = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
                let spread = a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - a.iter().cloned().fold(f64::INFINITY, f64::min);
                line += &format!(
                    " | speedup {:.3}x bits_differ {differ} max_abs_diff {worst:.3e} (answers' range {spread:.3e})",
                    medians[0] / medians[1]
                );
            }
            println!("{line}");
        }
    }
    if !vpq.is_empty() {
        let rnets: Vec<rnet::RNet> = vpq.iter().map(|f| rnet::read(f).expect("vpq rnet")).collect();
        let vp = VpNet::upload(&stream, &rnets).expect("vpq upload");
        stream.synchronize().unwrap();
        let sizes = vp.sizes();
        let mut roads: Vec<(&str, VpSlot)> = Vec::new();
        for (name, parallel) in [("serial", false), ("fork_join", true)] {
            if (name == "serial" && fork_join == "1") || (name == "fork_join" && (fork_join == "0" || vpq.len() == 1)) {
                continue;
            }
            roads.push((name, VpSlot::new(&gpu, geom, sizes, parallel).expect("vp slot")));
        }
        for &(items, per) in &vp_shapes {
            let acts = items * per;
            for (_, slot) in roads.iter_mut() {
                fill_vp_inputs(slot, geom, vp.feats(), items, per, seed);
                for _ in 0..20 {
                    let (_, _, failed) = slot.answer(&gpu, &vp, mode, items, acts, true).unwrap();
                    assert!(failed.is_none(), "the VP graph road failed: {failed:?}");
                }
            }
            let mut us: Vec<Vec<f64>> = vec![Vec::with_capacity(reps); roads.len()];
            for rep in 0..reps {
                let order: Vec<usize> = if rep % 2 == 0 { (0..roads.len()).collect() } else { (0..roads.len()).rev().collect() };
                for k in order {
                    let t = Instant::now();
                    roads[k].1.answer(&gpu, &vp, mode, items, acts, true).unwrap();
                    us[k].push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
            let mut line = format!("vp items {items:4} actions {acts:6} nets {}", vpq.len());
            let mut medians = Vec::new();
            for ((name, _), times) in roads.iter().zip(us) {
                let (med, mean, p10) = summary(times);
                medians.push(med);
                line += &format!(" | {name} median_us {med:9.1} mean_us {mean:9.1} p10_us {p10:9.1}");
            }
            if roads.len() == 2 {
                // The V of each position and each real action's logit (the bucket's padding aside).
                let pick = |out: &[f64], rows: usize| -> Vec<f64> {
                    out[..items].iter().chain(&out[rows..rows + acts]).cloned().collect()
                };
                let (a, rows_a, _) = roads[0].1.answer(&gpu, &vp, mode, items, acts, true).unwrap();
                let a = pick(a, rows_a);
                let (b, rows_b, _) = roads[1].1.answer(&gpu, &vp, mode, items, acts, true).unwrap();
                let b = pick(b, rows_b);
                let differ = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
                line += &format!(" | speedup {:.3}x bits_differ {differ} of {} max_abs_diff {worst:.3e}", medians[0] / medians[1], a.len());
            }
            println!("{line}");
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
