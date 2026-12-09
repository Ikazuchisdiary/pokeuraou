//! IKA-389: positions' menus by the Q, built in the port.
//!
//! `deepen._q_menus` built each child's two menus in the worker's Python: both sides' legal
//! pools (`qhead.legal_pool`), the Q's arrays (`qrank._pool_arrays`: the position's
//! encoding, `qhead.encode_actions`, the port's `qfeatures`), one `q_batch` request to the
//! inference server per `Q_MENU_CHUNK` children (`RemoteQ.batched`), the game on each
//! matrix (`equilibrium.solve`, or its fallback the mean against every reply), and each
//! side's `width` best by `narrow` (no cover): highest score first, ties by the choice text.
//! Here the port does all of it: `menus_of` for the port's deepening (`deepen.rs`), and
//! `rootMenus` / `moveNode` for a move node's own two menus. The `qMenus` request that sent
//! the deepening's children from Python went in IKA-464.
//!
//! The pools are the Python's action for action (`legal.rs`), the arrays are laid byte for
//! byte into the same block in `RemoteQ._lay`'s layout, the same requests go to the server,
//! and the LP is `lp.rs`'s. The scores are plain row and column products (IKA-460: they were
//! numpy's own BLAS, to give the same order among the equilibrium's tied support).

use crate::encode::{EncodeRules, Encoder};
use crate::legal::{self, SideAct};
use crate::position::Position;
use crate::reg::Reg;
use crate::served::{self, Failed, Server, Stats};
use serde_json::{json, Value};

/// Numbers per candidate the Q reads from the port (`qhead.FEATURE_WIDTH`).
const FEATURES: usize = crate::qfeatures::WIDTH;

/// The positions this process built Q menus for (`menus_of`, `rootMenus`), a positive control.
pub static MENUS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn align(offset: usize) -> usize {
    (offset + 63) & !63
}

/// One child's request: its arrays in `qrank._pool_arrays`' order (name, dtype, shape, bytes).
struct Arrays {
    named: Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)>,
    shape: (usize, usize),
}

fn i64_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| (*v as i64).to_le_bytes()).collect()
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `qrank._pool_arrays` of one position and its two pools.
fn pool_arrays(
    reg: &Reg,
    encoder: &Encoder,
    rules: EncodeRules,
    pos: &Position,
    pools: &[Vec<SideAct>; 2],
    properties: bool,
) -> Result<Arrays, String> {
    let enc = encoder.encode_positions_with(&[pos], rules);
    pool_arrays_at(reg, encoder, &enc, 0, pos, pools, properties)
}

/// `pool_arrays` of position `b` of a batch already encoded (`enc`): its rows of each array.
fn pool_arrays_at(
    reg: &Reg,
    encoder: &Encoder,
    enc: &crate::encode::Encoded,
    b: usize,
    pos: &Position,
    pools: &[Vec<SideAct>; 2],
    properties: bool,
) -> Result<Arrays, String> {
    let w = &encoder.widths;
    let m = w.mons_per_side;
    let row = |len: usize| b * len..(b + 1) * len;
    let mut named: Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)> = vec![
        ("species", "<i8", vec![1, 2, m], i64_bytes(&enc.species[row(2 * m)])),
        ("ability", "<i8", vec![1, 2, m], i64_bytes(&enc.ability[row(2 * m)])),
        ("item", "<i8", vec![1, 2, m], i64_bytes(&enc.item[row(2 * m)])),
        ("moves", "<i8", vec![1, 2, m, 4], i64_bytes(&enc.moves[row(2 * m * 4)])),
        ("mon", "<f4", vec![1, 2, m, w.mon], f32_bytes(&enc.mon[row(2 * m * w.mon)])),
        ("mask", "<f4", vec![1, 2, m], f32_bytes(&enc.mask[row(2 * m)])),
        ("side", "<f4", vec![1, 2, w.side], f32_bytes(&enc.side[row(2 * w.side)])),
        ("field", "<f4", vec![1, w.field], f32_bytes(&enc.field[row(w.field)])),
    ];
    for (side, name) in ["acts0", "acts1"].into_iter().enumerate() {
        let acts = legal::encode_actions(&encoder.vocab, pos, side, &pools[side])?;
        named.push((name, "<i4", vec![pools[side].len(), legal::SLOTS, legal::ACTION_FIELDS], i32_bytes(&acts)));
    }
    if properties {
        // `qhead.port_features`: zeros for both sides where the port refuses the position.
        let mut rows: Vec<Vec<[f64; FEATURES]>> = Vec::with_capacity(2);
        for side in 0..2 {
            let candidates: Vec<Vec<crate::resolve::SlotAction>> =
                pools[side].iter().map(|a| a.iter().map(legal::Act::slot_action).collect()).collect();
            match crate::qfeatures::side_features(reg, pos, side, &candidates) {
                Ok(got) => rows.push(got),
                Err(_) => {
                    rows = vec![vec![[0.0; FEATURES]; pools[0].len()], vec![[0.0; FEATURES]; pools[1].len()]];
                    break;
                }
            }
        }
        for (side, name) in ["feats0", "feats1"].into_iter().enumerate() {
            let flat: Vec<f32> = rows[side].iter().flatten().map(|v| *v as f32).collect();
            named.push((name, "<f4", vec![pools[side].len(), FEATURES], f32_bytes(&flat)));
        }
    }
    Ok(Arrays { named, shape: (pools[0].len(), pools[1].len()) })
}

/// Which request the server is sent: `batched` (`q_batch`), `matrices` (`q` / `q_many`), or a
/// VPQ arm's `vp_batch` (Milestone 2A-1: each position's V and both pools' policy logits).
#[derive(Clone, Copy)]
enum Op {
    Batch,
    Matrices,
    Vp,
}

/// `RemoteQ.batched` of one chunk: the arrays laid into the Q's block as `RemoteQ._lay`
/// lays them, one `q_batch` request, and each child's matrix read back.
fn ask_chunk<A: std::borrow::Borrow<Arrays>>(server: &Server, chunk: &[A], stats: &mut Stats, op: Op) -> Result<Vec<Vec<f64>>, Failed> {
    served::with_q_client(server, |client| {
        let laid = lay_chunk(client, server, chunk, stats, op)?;
        served::send_line(client, &laid.line, stats)?;
        served::read_reply(client, laid.listed, stats)?;
        read_answers(client, &laid)
    })
}

/// A chunk's arrays laid into the Q connection's block and its request line: where each item's
/// answer goes and how long it is.
pub(crate) struct Laid {
    /// The request line, newline included (`request_line`).
    line: String,
    /// The items the request lists (one for `q`), for the served counts.
    listed: usize,
    items: Vec<(usize, usize)>,
}

/// The answers of a chunk `laid` asked for, read off the block once the reply is in.
fn read_answers(client: &mut served::Client, laid: &Laid) -> Result<Vec<Vec<f64>>, Failed> {
    let broken = |e: std::io::Error| Failed::Broken(e.to_string());
    let mut out = Vec::with_capacity(laid.items.len());
    for &(result_offset, cells) in &laid.items {
        let mut raw = vec![0u8; cells * 8];
        client.block.read_at(result_offset, &mut raw).map_err(broken)?;
        out.push(raw.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect());
    }
    Ok(out)
}

/// Where one item's arrays and answer lie in the block (`lay_chunk`).
struct Placed {
    /// Each array's offset, in `Arrays::named`'s order.
    places: Vec<usize>,
    result_offset: usize,
    answer: usize,
}

/// The items of a chunk laid end to end from the block's start: each item's places, or the
/// `tooBig` failure when they do not fit `capacity`.
fn place_chunk<A: std::borrow::Borrow<Arrays>>(chunk: &[A], capacity: usize, op: Op) -> Result<Vec<Placed>, Failed> {
    let mut placed = Vec::with_capacity(chunk.len());
    let mut at = 0usize;
    for arrays in chunk {
        let arrays: &Arrays = arrays.borrow();
        let mut offset = 0usize;
        let mut places = Vec::with_capacity(arrays.named.len());
        for (_, _, _, bytes) in &arrays.named {
            offset = align(offset);
            places.push(offset + at);
            offset += bytes.len();
        }
        let (n0, n1) = arrays.shape;
        let answer = match op {
            Op::Vp => 1 + n0 + n1,
            Op::Batch | Op::Matrices => n0 * n1,
        };
        let result_offset = align(at + offset);
        at = align(result_offset + answer * 8);
        if at > capacity {
            // `RemoteQ._lay`'s own RuntimeError, raised by the caller as it is.
            return Err(Failed::Broken(format!("\u{0}tooBig Q requests up to ({n0}, {n1}) do not fit {capacity} bytes")));
        }
        placed.push(Placed { places, result_offset, answer });
    }
    Ok(placed)
}

/// The request line of a chunk placed as `placed` says (newline included), written as
/// `serde_json` writes the object (`served::push_json_str`, keys sorted): each item
/// `{"layout","result_offset","shape"}`, the request `{"items","model","op","shm"}`; one position
/// of `Op::Matrices` is `q`, its item's keys in the request itself.
fn request_line<A: std::borrow::Borrow<Arrays>>(server: &Server, chunk: &[A], placed: &[Placed], op: Op) -> String {
    use std::fmt::Write as _;
    let layout = |out: &mut String, arrays: &Arrays, p: &Placed| {
        out.push_str("\"layout\":[");
        for (k, ((name, dtype, shape, bytes), place)) in arrays.named.iter().zip(&p.places).enumerate() {
            if k > 0 {
                out.push(',');
            }
            served::push_layout(out, name, dtype, bytes.len(), *place, shape);
        }
        out.push(']');
    };
    let tail = |out: &mut String, arrays: &Arrays, p: &Placed| {
        let _ = write!(out, "\"result_offset\":{},\"shape\":[{},{}]", p.result_offset, arrays.shape.0, arrays.shape.1);
    };
    let mut line = String::with_capacity(160 + 1100 * chunk.len());
    let op_name = match op {
        Op::Batch => "q_batch",
        Op::Vp => "vp_batch",
        Op::Matrices if chunk.len() == 1 => "q",
        Op::Matrices => "q_many",
    };
    line.push('{');
    if op_name == "q" {
        // `RemoteQ.matrices` (IKA-457 stage 2.3): one position as `q`, several as `q_many`, each
        // answered as its own pass.
        let (arrays, p) = (chunk[0].borrow(), &placed[0]);
        layout(&mut line, arrays, p);
        line.push_str(",\"model\":");
        served::push_json_str(&mut line, &server.model);
        line.push_str(",\"op\":\"q\",");
        tail(&mut line, arrays, p);
    } else {
        // One forward pass for the children (`RemoteQ.batched`), or each its own (`q_many`).
        line.push_str("\"items\":[");
        for (k, (arrays, p)) in chunk.iter().zip(placed).enumerate() {
            line.push_str(if k > 0 { ",{" } else { "{" });
            layout(&mut line, arrays.borrow(), p);
            line.push(',');
            tail(&mut line, arrays.borrow(), p);
            line.push('}');
        }
        line.push_str("],\"model\":");
        served::push_json_str(&mut line, &server.model);
        let _ = write!(line, ",\"op\":\"{op_name}\"");
    }
    line.push_str(",\"shm\":");
    served::push_json_str(&mut line, &server.shm);
    line.push_str("}\n");
    line
}

/// `chunk`'s arrays laid into the block from its start and the request that asks for them.
fn lay_chunk<A: std::borrow::Borrow<Arrays>>(
    client: &mut served::Client,
    server: &Server,
    chunk: &[A],
    stats: &mut Stats,
    op: Op,
) -> Result<Laid, Failed> {
    let broken = |e: std::io::Error| Failed::Broken(e.to_string());
    let copied = std::time::Instant::now();
    let placed = place_chunk(chunk, server.capacity, op)?;
    for (arrays, p) in chunk.iter().zip(&placed) {
        for ((_, _, _, bytes), place) in arrays.borrow().named.iter().zip(&p.places) {
            client.block.write_at(*place, bytes).map_err(broken)?;
        }
    }
    stats.copy_ns += copied.elapsed().as_nanos() as u64;
    let line = request_line(server, chunk, &placed, op);
    let listed = if matches!(op, Op::Matrices) && chunk.len() == 1 { 1 } else { chunk.len() };
    Ok(Laid { line, listed, items: placed.iter().map(|p| (p.result_offset, p.answer)).collect() })
}

/// Each row's mean.
fn row_means(q: &[f64], m: usize, n: usize) -> Vec<f64> {
    (0..m).map(|i| crate::lp::sum_f64(&q[i * n..(i + 1) * n]) / n as f64).collect()
}

/// Each column's mean.
fn col_means(q: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = q[..n].to_vec();
    for i in 1..m {
        for j in 0..n {
            out[j] += q[i * n + j];
        }
    }
    out.iter().map(|v| v / m as f64).collect()
}

/// Both sides' scores on one matrix (`_q_menus`: the row values against the column mix,
/// minus the column values against the row mix; the means where the game has no answer),
/// and whether the game was solved.
fn scores(q: &[f64], m: usize, n: usize, eps: f64) -> ([Vec<f64>; 2], bool) {
    let (both, value) = scores_valued(q, m, n, eps);
    (both, value.is_some())
}

/// `scores`, and the game's value where it was solved.
fn scores_valued(q: &[f64], m: usize, n: usize, eps: f64) -> ([Vec<f64>; 2], Option<f64>) {
    match crate::lp::solve(q, m, n, eps) {
        Ok(solved) => {
            let y = &solved.ys[0];
            let row: Vec<f64> = (0..m).map(|i| crate::lp::dot(&q[i * n..(i + 1) * n], y)).collect();
            let mut col = vec![0.0f64; n];
            for (i, xi) in solved.x.iter().enumerate() {
                for (c, v) in col.iter_mut().zip(&q[i * n..(i + 1) * n]) {
                    *c -= xi * v;
                }
            }
            ([row, col], Some(solved.value()))
        }
        Err(_) => {
            let col: Vec<f64> = col_means(q, m, n).into_iter().map(|v| -v).collect();
            ([row_means(q, m, n), col], None)
        }
    }
}

/// `narrow(..., rank=..., cover=False).actions`: the `width` highest, ties by choice text.
fn top(pool: &[SideAct], scores: &[f64], width: usize) -> Vec<usize> {
    let choices: Vec<String> = pool.iter().map(legal::choice).collect();
    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.sort_by(|&a, &b| {
        (-scores[a])
            .partial_cmp(&-scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| choices[a].as_bytes().cmp(choices[b].as_bytes()))
    });
    // The positive control of a board arm read through another executable (`candidate_exe.rs`).
    let width = if cfg!(feature = "ika458-arm-control") { width.saturating_sub(1).max(1) } else { width };
    order.truncate(width);
    order
}

/// `menus_of`'s answer: each position's two menus (both empty where a side has no legal
/// action), and what the server was asked.
pub(crate) struct QMenus {
    pub(crate) menus: Vec<[Vec<SideAct>; 2]>,
    pub(crate) stats: Stats,
}

/// Menus by the Q for typed positions (IKA-464: the port's deepening asks it for a refined
/// cell's children): each side's `width` best by the Q solved over both legal pools, no
/// cover, one `q_batch` request per `chunk` positions. A failure comes back as the answer's
/// fields (`invalid`, `tooBig` or `serverError`).
///
/// Each menu is in rank order (best first, ties by choice text), so a menu of `width` W is the
/// first W of a menu of any larger width over the same request: H2's child oracle
/// (`deepen.rs`' `childOracle`) asks for its `pool` and starts from the first `base`, with no
/// request more than the `base` menus' own.
#[allow(clippy::too_many_arguments)]
pub(crate) fn menus_of(
    reg: &Reg,
    encoder: &Encoder,
    positions: &[Position],
    width: usize,
    server: &Server,
    rules: EncodeRules,
    properties: bool,
    eps: f64,
    chunk: usize,
) -> Result<QMenus, Value> {
    let pools: Vec<[Vec<SideAct>; 2]> =
        positions.iter().map(|pos| [legal::legal_pool(reg, pos, 0), legal::legal_pool(reg, pos, 1)]).collect();
    let wanted: Vec<usize> = (0..positions.len()).filter(|&k| !pools[k][0].is_empty() && !pools[k][1].is_empty()).collect();
    let mut stats = Stats::default();
    let mut menus: Vec<[Vec<SideAct>; 2]> = vec![[Vec::new(), Vec::new()]; positions.len()];
    for group in wanted.chunks(chunk.max(1)) {
        let mut arrays = Vec::with_capacity(group.len());
        for &k in group {
            match pool_arrays(reg, encoder, rules, &positions[k], &pools[k], properties) {
                Ok(a) => arrays.push(a),
                Err(e) => return Err(json!({ "invalid": e })),
            }
        }
        let matrices = ask_chunk(server, &arrays, &mut stats, Op::Batch).map_err(|failed| match failed {
            Failed::Refused { error, oom, cap_gb } => json!({ "serverError": error, "oom": oom, "capGb": cap_gb }),
            Failed::Broken(error) => match error.strip_prefix("\u{0}tooBig ") {
                Some(text) => json!({ "tooBig": text }),
                None => json!({ "serverError": error, "broken": true }),
            },
        })?;
        for (&k, q) in group.iter().zip(&matrices) {
            let (m, n) = (pools[k][0].len(), pools[k][1].len());
            let (both, _solved) = scores(q, m, n, eps);
            for side in 0..2 {
                let kept = top(&pools[k][side], &both[side], width);
                menus[k][side] = kept.iter().map(|&i| pools[k][side][i].clone()).collect();
            }
        }
    }
    MENUS.fetch_add(positions.len() as u64, std::sync::atomic::Ordering::Relaxed);
    Ok(QMenus { menus, stats })
}

/// One position's two legal pools ranked by the Q (M-SM's expansion, `smmcts.rs`): each side's
/// first `width` actions in `menus_of`' order (best first, ties by choice text), their scores
/// (side 0's row values against the Q game's column mix; side 1's the negated column values
/// against its row mix: higher is better for that side), and the Q's matrix on the kept
/// actions, row-major in side 0's orientation.
pub(crate) struct Ranked {
    pub(crate) menus: [Vec<SideAct>; 2],
    pub(crate) scores: [Vec<f64>; 2],
    pub(crate) q: Vec<f64>,
    /// The value of the Q's game on the whole pools (side 0's), where it was solved.
    pub(crate) value: Option<f64>,
}

/// One position's half of a Q ranking before the server: its two legal pools and, where both
/// have an action, its arrays. It holds no part of the position, so another thread may make it
/// (M-SM's batch threads, `smmcts.rs`).
pub(crate) struct RankPrep {
    pools: [Vec<SideAct>; 2],
    arrays: Option<Arrays>,
}

/// `RankPrep` of `pos`; an error is `pool_arrays`'.
pub(crate) fn rank_prep(
    reg: &Reg,
    encoder: &Encoder,
    rules: EncodeRules,
    pos: &Position,
    properties: bool,
) -> Result<RankPrep, String> {
    let pools = [legal::legal_pool(reg, pos, 0), legal::legal_pool(reg, pos, 1)];
    let arrays = if pools[0].is_empty() || pools[1].is_empty() {
        None
    } else {
        Some(pool_arrays(reg, encoder, rules, pos, &pools, properties)?)
    };
    Ok(RankPrep { pools, arrays })
}

/// `rank_prep` of each of `states`, their positions encoded in one call: a Pokemon row equal to
/// one written earlier in the call is copied, not written again (IKA-472), so the arrays are
/// each position's own `rank_prep`'s, to the bit.
pub(crate) fn rank_preps(
    reg: &Reg,
    encoder: &Encoder,
    rules: EncodeRules,
    states: &[&Position],
    properties: bool,
) -> Vec<Result<RankPrep, String>> {
    let pools: Vec<[Vec<SideAct>; 2]> = states.iter().map(|pos| [legal::legal_pool(reg, pos, 0), legal::legal_pool(reg, pos, 1)]).collect();
    let wanted: Vec<&Position> =
        states.iter().zip(&pools).filter(|(_, p)| !p[0].is_empty() && !p[1].is_empty()).map(|(s, _)| *s).collect();
    let enc = if wanted.is_empty() { crate::encode::Encoded::default() } else { encoder.encode_positions_with(&wanted, rules) };
    let mut b = 0usize;
    states
        .iter()
        .zip(pools)
        .map(|(pos, pools)| {
            let arrays = if pools[0].is_empty() || pools[1].is_empty() {
                None
            } else {
                b += 1;
                Some(pool_arrays_at(reg, encoder, &enc, b - 1, pos, &pools, properties)?)
            };
            Ok(RankPrep { pools, arrays })
        })
        .collect()
}

/// The Q's matrix of each prep with arrays (None for the others), one `q_batch` request per
/// `chunk` of them.
pub(crate) fn rank_ask(server: &Server, preps: &[RankPrep], chunk: usize, stats: &mut Stats) -> Result<Vec<Option<Vec<f64>>>, Value> {
    let wanted: Vec<usize> = (0..preps.len()).filter(|&k| preps[k].arrays.is_some()).collect();
    let mut out: Vec<Option<Vec<f64>>> = (0..preps.len()).map(|_| None).collect();
    for group in wanted.chunks(chunk.max(1)) {
        let arrays: Vec<&Arrays> = group.iter().map(|&k| preps[k].arrays.as_ref().expect("wanted")).collect();
        let matrices = ask_chunk(server, &arrays, stats, Op::Batch).map_err(|failed| match failed {
            Failed::Refused { error, oom, cap_gb } => json!({ "serverError": error, "oom": oom, "capGb": cap_gb }),
            Failed::Broken(error) => match error.strip_prefix("\u{0}tooBig ") {
                Some(text) => json!({ "tooBig": text }),
                None => json!({ "serverError": error, "broken": true }),
            },
        })?;
        for (&k, q) in group.iter().zip(matrices) {
            out[k] = Some(q);
        }
    }
    Ok(out)
}

/// The pool's indices of the actions of choice texts `texts`, in that order (each pool action
/// stands for one text at most; a text the pool lacks is left out).
fn given(pool: &[SideAct], texts: &[String]) -> Vec<usize> {
    let own: Vec<String> = pool.iter().map(crate::legal::choice).collect();
    let mut used = vec![false; pool.len()];
    texts
        .iter()
        .filter_map(|t| {
            let i = (0..pool.len()).find(|&i| !used[i] && own[i] == *t)?;
            used[i] = true;
            Some(i)
        })
        .collect()
}

/// A prep's `Ranked` on its Q matrix `q`: the game solved, each side's first `width` by
/// score. Pure arithmetic: another thread may make it. With `forced`, side `forced.0`'s menu
/// is given (M-SM's information sets, Milestone 3-B): that side's actions are those of choice
/// texts `forced.1`, in that order.
pub(crate) fn rank_finish_with(prep: &RankPrep, q: &[f64], width: usize, eps: f64, forced: Option<(usize, &[String])>) -> Ranked {
    let pools = &prep.pools;
    let (m, n) = (pools[0].len(), pools[1].len());
    let (both, value) = scores_valued(q, m, n, eps);
    let pick = |side: usize| match forced {
        Some((own, texts)) if own == side => given(&pools[side], texts),
        _ => top(&pools[side], &both[side], width),
    };
    let rows = pick(0);
    let cols = pick(1);
    let sub: Vec<f64> = rows.iter().flat_map(|&i| cols.iter().map(move |&j| q[i * n + j])).collect();
    Ranked {
        menus: [rows.iter().map(|&i| pools[0][i].clone()).collect(), cols.iter().map(|&j| pools[1][j].clone()).collect()],
        scores: [rows.iter().map(|&i| both[0][i]).collect(), cols.iter().map(|&j| both[1][j]).collect()],
        q: sub,
        value,
    }
}

/// A served VPQ arm's answer for one position (Milestone 2A-1): side 0's win probability and
/// each side's policy logit of every action of its legal pool, in the pool's order.
pub(crate) struct VpOut {
    pub(crate) v: f64,
    pub(crate) logits: [Vec<f64>; 2],
}

/// The VPQ's answer for each prep with arrays (None for the others): `vp_batch` requests of at
/// most `chunk` positions and `max_acts` actions (both pools of every position) each.
pub(crate) fn vp_ask(
    server: &Server,
    preps: &[RankPrep],
    chunk: usize,
    max_acts: usize,
    stats: &mut Stats,
) -> Result<Vec<Option<VpOut>>, Value> {
    let mut out: Vec<Option<VpOut>> = (0..preps.len()).map(|_| None).collect();
    for group in vp_groups(preps, chunk, max_acts) {
        let arrays: Vec<&Arrays> = group.iter().map(|&k| preps[k].arrays.as_ref().expect("wanted")).collect();
        let answers = ask_chunk(server, &arrays, stats, Op::Vp).map_err(failed_answer)?;
        vp_outs(preps, &group, answers, &mut out);
    }
    Ok(out)
}

/// The groups `vp_ask` cuts `preps` into: at most `chunk` positions and `max_acts` actions each.
fn vp_groups(preps: &[RankPrep], chunk: usize, max_acts: usize) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut acts = 0usize;
    for k in (0..preps.len()).filter(|&k| preps[k].arrays.is_some()) {
        let (n0, n1) = preps[k].arrays.as_ref().expect("wanted").shape;
        let open = groups.last().is_some_and(|g| g.len() < chunk.max(1) && acts + n0 + n1 <= max_acts);
        if !open {
            groups.push(Vec::new());
            acts = 0;
        }
        groups.last_mut().expect("a group").push(k);
        acts += n0 + n1;
    }
    groups
}

/// A server failure as the port's answer fields (`serverError`, `tooBig`).
fn failed_answer(failed: Failed) -> Value {
    match failed {
        Failed::Refused { error, oom, cap_gb } => json!({ "serverError": error, "oom": oom, "capGb": cap_gb }),
        Failed::Broken(error) => match error.strip_prefix("\u{0}tooBig ") {
            Some(text) => json!({ "tooBig": text }),
            None => json!({ "serverError": error, "broken": true }),
        },
    }
}

/// The VPQ's answers of a chunk, each item's `VpOut` in the group's order.
fn vp_outs(preps: &[RankPrep], group: &[usize], answers: Vec<Vec<f64>>, out: &mut [Option<VpOut>]) {
    for (&k, got) in group.iter().zip(answers) {
        let (n0, _n1) = preps[k].arrays.as_ref().expect("wanted").shape;
        out[k] = Some(VpOut { v: got[0], logits: [got[1..1 + n0].to_vec(), got[1 + n0..].to_vec()] });
    }
}

/// `vp_ask` started (M-SM's overlap, `smmcts.rs`): every group but the last answered here, the
/// last sent and its reply left with the server, so the caller works while the card reads it.
/// `vp_receive` reads it; nothing may use the Q connection of `server` in between.
pub(crate) struct VpPending {
    groups: Vec<Vec<usize>>,
    out: Vec<Option<VpOut>>,
    last: Option<Laid>,
}

pub(crate) fn vp_send(
    server: &Server,
    preps: &[RankPrep],
    chunk: usize,
    max_acts: usize,
    stats: &mut Stats,
) -> Result<VpPending, Value> {
    let mut groups = vp_groups(preps, chunk, max_acts);
    let mut out: Vec<Option<VpOut>> = (0..preps.len()).map(|_| None).collect();
    let Some(last_group) = groups.pop() else {
        return Ok(VpPending { groups, out, last: None });
    };
    for group in &groups {
        let arrays: Vec<&Arrays> = group.iter().map(|&k| preps[k].arrays.as_ref().expect("wanted")).collect();
        let answers = ask_chunk(server, &arrays, stats, Op::Vp).map_err(failed_answer)?;
        vp_outs(preps, group, answers, &mut out);
    }
    let arrays: Vec<&Arrays> = last_group.iter().map(|&k| preps[k].arrays.as_ref().expect("wanted")).collect();
    let laid = served::with_q_client(server, |client| {
        let laid = lay_chunk(client, server, &arrays, stats, Op::Vp)?;
        served::send_line(client, &laid.line, stats)?;
        Ok(laid)
    })
    .map_err(failed_answer)?;
    groups.push(last_group);
    Ok(VpPending { groups, out, last: Some(laid) })
}

/// `vp_send`'s answers once its last reply is read: `vp_ask`'s, to the bit.
pub(crate) fn vp_receive(
    server: &Server,
    preps: &[RankPrep],
    mut pending: VpPending,
    stats: &mut Stats,
) -> Result<Vec<Option<VpOut>>, Value> {
    if let Some(laid) = pending.last.take() {
        let answers = served::with_q_client(server, |client| {
            served::read_reply(client, laid.listed, stats)?;
            read_answers(client, &laid)
        })
        .map_err(failed_answer)?;
        let group = pending.groups.last().expect("the last group");
        vp_outs(preps, group, answers, &mut pending.out);
    }
    Ok(pending.out)
}

/// A prep's `Ranked` by the VPQ's logits: each side's first `width` actions, highest logit first
/// (ties by choice text, as `top`), their logits as the scores; no matrix and no game (`q` empty,
/// `value` None). Pure arithmetic: another thread may make it. With `forced`, side `forced.0`'s
/// menu is given (`rank_finish_with`).
pub(crate) fn vp_finish_with(prep: &RankPrep, out: &VpOut, width: usize, forced: Option<(usize, &[String])>) -> Ranked {
    let pools = &prep.pools;
    let pick = |side: usize| match forced {
        Some((own, texts)) if own == side => given(&pools[side], texts),
        _ => top(&pools[side], &out.logits[side], width),
    };
    let rows = pick(0);
    let cols = pick(1);
    Ranked {
        menus: [rows.iter().map(|&i| pools[0][i].clone()).collect(), cols.iter().map(|&j| pools[1][j].clone()).collect()],
        scores: [rows.iter().map(|&i| out.logits[0][i]).collect(), cols.iter().map(|&j| out.logits[1][j]).collect()],
        q: Vec::new(),
        value: None,
    }
}

/// Milestone 2B-1: `menus_core` by a VPQ arm's policy logits (M-SM self-play's root menus, no
/// Q). Side `s` ranks its own legal pool on its view `views[s]` (its own side is the node's; only
/// the other side's unseen bench is a completion there) by the logits, highest first, ties by
/// choice text (`top`), and keeps `widths[s]`. Two views that are one (`same`) are one request.
#[allow(clippy::too_many_arguments)]
pub(crate) fn vp_menus(
    reg: &Reg,
    encoder: &Encoder,
    rules: EncodeRules,
    properties: bool,
    server: &Server,
    pos: &Position,
    views: [&Position; 2],
    same: bool,
    widths: [usize; 2],
) -> Result<(Value, [Vec<SideAct>; 2]), Value> {
    let fault = |e: String| json!({ "fault": e });
    for p in std::iter::once(pos).chain(views.iter().copied()) {
        if &*p.format != reg.format_id.as_str() {
            return Err(fault(format!("position is {} but the regulation is {}", p.format, reg.format_id)));
        }
    }
    let asked: Vec<&Position> = if same { vec![views[0]] } else { vec![views[0], views[1]] };
    let mut preps = Vec::with_capacity(asked.len());
    for view in &asked {
        preps.push(rank_prep(reg, encoder, rules, view, properties).map_err(|e| json!({ "invalid": e }))?);
    }
    let mut stats = Stats::default();
    let outs = vp_ask(server, &preps, 64, crate::infer_gpu::VP_ACTS, &mut stats)?;
    let mut kept: [Vec<SideAct>; 2] = [Vec::new(), Vec::new()];
    for s in 0..2 {
        let r = if same { 0 } else { s };
        let Some(out) = outs[r].as_ref() else {
            return Err(fault("a side has no legal action".into()));
        };
        let pool = &preps[r].pools[s];
        kept[s] = top(pool, &out.logits[s], widths[s]).into_iter().map(|i| pool[i].clone()).collect();
    }
    MENUS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok((json!({
        "kind": "rootMenus",
        "prior": "vp",
        "requests": asked.len(),
        "served": { "requests": stats.requests, "waitUs": stats.wait_ns as f64 / 1e3, "copyUs": stats.copy_ns as f64 / 1e3 },
    }), kept))
}

/// `legal`: both sides' legal pools of each position, as `qhead.legal_pool` lists them --
/// for the check that holds the port's to the Python's (`tests/test_port_menus.py`).
pub fn legal_command(reg: &Reg, value: &Value) -> Value {
    let Some(list) = value["requests"].as_array() else {
        return json!({ "error": "`legal` without a list of requests" });
    };
    let pools: Vec<Value> = list
        .iter()
        .map(|one| {
            let pos = crate::held::position(&one["position"]);
            let side_pool = |side: usize| -> Value {
                let pool = if one.get("raw").and_then(Value::as_bool) == Some(true) {
                    legal::side_actions(reg, &pos, side)
                } else {
                    legal::legal_pool(reg, &pos, side)
                };
                Value::Array(pool.iter().map(|a| Value::Array(a.iter().map(legal::Act::to_json).collect())).collect())
            };
            json!([side_pool(0), side_pool(1)])
        })
        .collect();
    json!({ "kind": "legal", "pools": pools })
}

/// `qArrays`: `qrank._pool_arrays` of each position with its legal pools, the arrays as
/// base64 -- for the check that holds them to the Python's bytes.
pub fn arrays_command(reg: &Reg, encoder: &Encoder, value: &Value) -> Value {
    let Some(list) = value["requests"].as_array() else {
        return json!({ "error": "`qArrays` without a list of requests" });
    };
    let properties = value.get("properties").and_then(Value::as_bool).unwrap_or(true);
    let rules = EncodeRules {
        mega_from_slots: value.get("megaFromSlots").and_then(Value::as_bool).unwrap_or(false),
    };
    let mut out = Vec::with_capacity(list.len());
    for one in list {
        let pos = crate::held::position(&one["position"]);
        let pools = [legal::legal_pool(reg, &pos, 0), legal::legal_pool(reg, &pos, 1)];
        match pool_arrays(reg, encoder, rules, &pos, &pools, properties) {
            Err(e) => out.push(json!({ "invalid": e })),
            Ok(arrays) => {
                let mut named = serde_json::Map::new();
                for (name, dtype, shape, bytes) in &arrays.named {
                    named.insert(
                        (*name).to_string(),
                        json!({ "dtype": dtype, "shape": shape, "data": crate::lp::b64_encode(bytes) }),
                    );
                }
                out.push(Value::Object(named));
            }
        }
    }
    json!({ "kind": "qArrays", "arrays": out })
}

/// `qScores`: `scores` and `top` of given matrices and pools' choice order, for the check
/// that the ranking is `_q_menus`' (the mean fallback, the tie order).
pub fn scores_command(value: &Value) -> Value {
    let eps = value.get("eps").and_then(Value::as_f64).unwrap_or(1e-9);
    let force_mean = value.get("mean").and_then(Value::as_bool).unwrap_or(false);
    let Some(games) = value["games"].as_array() else {
        return json!({ "error": "`qScores` without games" });
    };
    let mut out = Vec::with_capacity(games.len());
    for game in games {
        let m = game["rows"].as_u64().unwrap_or(0) as usize;
        let n = game["cols"].as_u64().unwrap_or(0) as usize;
        let data = match crate::lp::b64_decode(game["data"].as_str().unwrap_or("")) {
            Ok(d) => d,
            Err(e) => return json!({ "error": e }),
        };
        let q: Vec<f64> = data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        if q.len() != m * n || m == 0 || n == 0 {
            return json!({ "error": "`qScores`: a matrix of the wrong size" });
        }
        let (both, solved) = if force_mean {
            let col: Vec<f64> = col_means(&q, m, n).into_iter().map(|v| -v).collect();
            ([row_means(&q, m, n), col], false)
        } else {
            scores(&q, m, n, eps)
        };
        let bits = |v: &[f64]| crate::lp::b64_encode(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        out.push(json!({ "rows": bits(&both[0]), "cols": bits(&both[1]), "solved": solved }));
    }
    json!({ "kind": "qScores", "answers": out })
}

/// `narrow._slot_key` of one slot of an action: the identity of its option, for the cover.
fn slot_key(k: usize, act: &legal::Act) -> String {
    match act {
        legal::Act::Move { move_id, target, mega, .. } => {
            format!("{k}:move:{}:{target:?}:{}", move_id.as_str(), u8::from(*mega))
        }
        legal::Act::Switch { party, .. } => format!("{k}:switch:{party}"),
        legal::Act::Pass { .. } => format!("{k}:pass"),
    }
}

/// How many slot options of `pool` the `kept` actions leave off (`Narrowed.uncovered`'s length)
/// when the pool was cut (a pool within the limit is whole and leaves none).
fn uncovered(pool: &[SideAct], kept: &[usize], limit: usize) -> usize {
    if pool.len() <= limit {
        return 0;
    }
    let keys = |action: &SideAct| -> Vec<String> { action.iter().enumerate().map(|(k, a)| slot_key(k, a)).collect() };
    let all: std::collections::HashSet<String> = pool.iter().flat_map(keys).collect();
    let taken: std::collections::HashSet<String> = kept.iter().flat_map(|&i| keys(&pool[i])).collect();
    all.difference(&taken).count()
}

/// IKA-457 stage 2.3 `rootMenus`: a move node's two menus by the Q, in one crossing.
///
/// `_menus` with a `q-nocover` fill built them in the worker's Python: both sides' legal pools,
/// `qrank.prefetch`'s one or two requests (`RemoteQ.matrices`: side `s` asks its own pool on the
/// node against the other side's pool on the view it ranks from, the arrays of that view), the
/// Q's games (`engine_lp.solve_many`) and each side's ranking, `narrow(..., cover=False)` of it. Here
/// the port lists the pools (`legal.rs`), lays the arrays into the Q's block, sends the same `q`
/// or `q_many` request, solves the games, scores with numpy's BLAS and cuts each menu at its
/// width. The same bits as the Python road (`tests/test_root_menus_port.py`).
///
/// ```text
/// { "kind": "rootMenus", "position": P, "v0": P, "v1": P, "same": bool, "widths": [w0, w1],
///   "properties": bool, "megaFromSlots": bool, "server": S }
/// ```
///
/// `same` is whether the two sides rank from one view object (and so, with equal pools, from one
/// request). An empty pool, or a position of another regulation, is a `fault`.
///
/// With `"prior": "vp"` the menus are a served VPQ arm's (`vp_menus`: each side's pool on its view
/// ranked by the arm's policy logits, M-SM's own prior), asked of `vpServer` (`vpProperties`:
/// whether its arrays carry the port's features); no Q is asked and `server` is not read:
///
/// ```text
/// { "kind": "rootMenus", "position": P, "v0": P, "v1": P, "same": bool, "widths": [w0, w1],
///   "megaFromSlots": bool, "prior": "vp", "vpServer": S, "vpProperties": bool }
/// ```
pub fn root_menus(reg: &Reg, encoder: &Encoder, value: &Value) -> Value {
    match root_menus_node(reg, encoder, value) {
        Ok((answer, _kept)) => answer,
        Err(answer) => answer,
    }
}

/// `rootMenus`' answer and the two menus themselves (the actions, for `moveNode`, which solves
/// the node over them in the same request). The Q's server is `qServer` when the request names
/// one beside the node's own `server`.
pub(crate) fn root_menus_node(
    reg: &Reg,
    encoder: &Encoder,
    value: &Value,
) -> Result<(Value, [Vec<SideAct>; 2]), Value> {
    let pos = crate::held::position(&value["position"]);
    let views: Vec<Position> = [&value["v0"], &value["v1"]].into_iter().map(crate::held::position).collect();
    let same = value.get("same").and_then(Value::as_bool).unwrap_or(false);
    match value.get("prior").filter(|v| !v.is_null()).map(|v| v.as_str()) {
        None | Some(Some("q")) => {}
        Some(Some("vp")) => return vp_root_menus(reg, encoder, value, &pos, [&views[0], &views[1]], same),
        Some(_) => return Err(json!({ "fault": "`rootMenus`' prior is \"q\" or \"vp\"" })),
    }
    let args = MenusArgs::from_json(value)?;
    menus_core(reg, encoder, &args, &pos, [&views[0], &views[1]], same)
}

/// `rootMenus`' two widths, each at least 1.
fn widths_of(value: &Value) -> Result<[usize; 2], Value> {
    let fault = |e: &str| json!({ "fault": e });
    let widths: Vec<usize> = value["widths"]
        .as_array()
        .filter(|w| w.len() == 2)
        .and_then(|w| w.iter().map(|x| x.as_u64().map(|n| n as usize)).collect())
        .ok_or_else(|| fault("`rootMenus` without two widths"))?;
    if widths.iter().any(|w| *w < 1) {
        return Err(fault("`rootMenus`: a width must be at least 1"));
    }
    Ok([widths[0], widths[1]])
}

/// `rootMenus` with `"prior": "vp"`: `vp_menus` on the request's VPQ arm, its menus written as
/// `menus_core` writes them.
fn vp_root_menus(
    reg: &Reg,
    encoder: &Encoder,
    value: &Value,
    pos: &Position,
    views: [&Position; 2],
    same: bool,
) -> Result<(Value, [Vec<SideAct>; 2]), Value> {
    let widths = widths_of(value)?;
    let server = Server::from_json(value.get("vpServer").unwrap_or(&Value::Null))
        .map_err(|e| json!({ "fault": format!("`rootMenus`' vp prior needs a vpServer: {e}") }))?;
    let rules = EncodeRules { mega_from_slots: value.get("megaFromSlots").and_then(Value::as_bool).unwrap_or(false) };
    let properties = value.get("vpProperties").and_then(Value::as_bool).unwrap_or(true);
    let (mut answer, kept) = vp_menus(reg, encoder, rules, properties, &server, pos, views, same, widths)?;
    answer["menus"] = Value::Array(
        kept.iter()
            .map(|menu| Value::Array(menu.iter().map(|a| Value::Array(a.iter().map(legal::Act::to_json).collect())).collect()))
            .collect(),
    );
    Ok((answer, kept))
}

/// What `rootMenus` reads that does not change from node to node of a game: the cut widths, the
/// Q's server, the BLAS to score with, how the arrays are laid out. Typed, so a game's loop
/// (`playgame.rs`) builds it once and does not write a request for each node.
pub(crate) struct MenusArgs {
    pub(crate) widths: [usize; 2],
    pub(crate) eps: f64,
    pub(crate) properties: bool,
    pub(crate) rules: EncodeRules,
    pub(crate) server: Server,
}

impl MenusArgs {
    pub(crate) fn from_json(value: &Value) -> Result<MenusArgs, Value> {
        let fault = |e: String| json!({ "fault": e });
        let widths = widths_of(value)?;
        Ok(MenusArgs {
            widths,
            eps: value.get("eps").and_then(Value::as_f64).unwrap_or(1e-9),
            properties: value.get("properties").and_then(Value::as_bool).unwrap_or(true),
            rules: EncodeRules { mega_from_slots: value.get("megaFromSlots").and_then(Value::as_bool).unwrap_or(false) },
            server: Server::from_json(value.get("qServer").filter(|s| !s.is_null()).unwrap_or(&value["server"]))
                .map_err(fault)?,
        })
    }
}

/// `rootMenus` over a node's position and the two views each side ranks from. `same` is whether
/// the two sides rank from one view object (and so, with equal pools, from one request).
pub(crate) fn menus_core(
    reg: &Reg,
    encoder: &Encoder,
    args: &MenusArgs,
    pos: &Position,
    views: [&Position; 2],
    same: bool,
) -> Result<(Value, [Vec<SideAct>; 2]), Value> {
    let fault = |e: String| json!({ "fault": e });
    let MenusArgs { widths, eps, properties, rules, server } = args;
    let (eps, properties, rules) = (*eps, *properties, *rules);
    for p in std::iter::once(pos).chain(views.iter().copied()) {
        if &*p.format != reg.format_id.as_str() {
            return Err(fault(format!("position is {} but the regulation is {}", p.format, reg.format_id)));
        }
    }
    let started = std::time::Instant::now();
    // Side `s` ranks its pool on the node against the other side's pool on its view.
    let mut pools: Vec<[Vec<SideAct>; 2]> = Vec::with_capacity(2);
    for s in 0..2 {
        let own = legal::legal_pool(reg, &pos, s);
        let foe = legal::legal_pool(reg, &views[s], 1 - s);
        if own.is_empty() || foe.is_empty() {
            return Err(fault("a side has no legal action".into()));
        }
        pools.push(if s == 0 { [own, foe] } else { [foe, own] });
    }
    let legal_ns = started.elapsed().as_nanos() as u64;
    let choices = |p: &[Vec<SideAct>; 2]| -> [Vec<String>; 2] {
        [p[0].iter().map(legal::choice).collect(), p[1].iter().map(legal::choice).collect()]
    };
    let one_request = same && choices(&pools[0]) == choices(&pools[1]);
    let request_of = [0usize, if one_request { 0 } else { 1 }];
    let requests: Vec<usize> = if one_request { vec![0] } else { vec![0, 1] };
    let lps_before = crate::lp::LPS.load(std::sync::atomic::Ordering::Relaxed);
    let laid = std::time::Instant::now();
    let mut arrays = Vec::with_capacity(requests.len());
    for &r in &requests {
        arrays.push(
            pool_arrays(reg, encoder, rules, &views[r], &pools[r], properties).map_err(|e| json!({ "invalid": e }))?,
        );
    }
    let arrays_ns = laid.elapsed().as_nanos() as u64;
    let mut stats = Stats::default();
    let matrices = ask_chunk(&server, &arrays, &mut stats, Op::Matrices).map_err(|failed| match failed {
        Failed::Refused { error, oom, cap_gb } => json!({ "serverError": error, "oom": oom, "capGb": cap_gb }),
        Failed::Broken(error) => match error.strip_prefix("\u{0}tooBig ") {
            Some(text) => json!({ "tooBig": text }),
            None => json!({ "serverError": error, "broken": true }),
        },
    })?;
    let mut menus = Vec::with_capacity(2);
    let mut kept_actions: [Vec<SideAct>; 2] = [Vec::new(), Vec::new()];
    let mut cuts = Vec::with_capacity(2);
    let mut cells = Vec::with_capacity(2);
    let mut unsolved = 0u64;
    let mut solved_once: Vec<Option<([Vec<f64>; 2], bool)>> = vec![None; requests.len()];
    for s in 0..2 {
        let r = request_of[s];
        let (m, n) = (pools[r][0].len(), pools[r][1].len());
        if solved_once[r].is_none() {
            let got = scores(&matrices[r], m, n, eps);
            unsolved += u64::from(!got.1);
            solved_once[r] = Some(got);
        }
        let both = &solved_once[r].as_ref().expect("solved just above").0;
        let kept = top(&pools[r][s], &both[s], widths[s]);
        cuts.push(uncovered(&pools[r][s], &kept, widths[s]));
        kept_actions[s] = kept.iter().map(|&i| pools[r][s][i].clone()).collect();
        menus.push(Value::Array(
            kept.iter().map(|&i| Value::Array(pools[r][s][i].iter().map(legal::Act::to_json).collect())).collect(),
        ));
        cells.push(m * n);
    }
    MENUS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok((json!({
        "kind": "rootMenus",
        "menus": menus,
        "uncovered": cuts,
        "cells": cells,
        "requests": requests.len(),
        "unsolved": unsolved,
        "lps": crate::lp::LPS.load(std::sync::atomic::Ordering::Relaxed) - lps_before,
        "served": { "requests": stats.requests, "waitUs": stats.wait_ns as f64 / 1e3, "copyUs": stats.copy_ns as f64 / 1e3 },
        "legalUs": legal_ns as f64 / 1e3,
        "arraysUs": arrays_ns as f64 / 1e3,
    }), kept_actions))
}

/// A slot action as `engine_client.dump_action` writes it, which `parse_slot_action` reads.
pub(crate) fn act_json(act: &legal::Act) -> Value {
    match act {
        legal::Act::Move { slot, index, move_id, target, mega } => json!({
            "kind": "move", "slot": slot, "moveIndex": index, "moveId": move_id.as_str(),
            "target": target, "mega": mega,
        }),
        legal::Act::Switch { slot, party, species } => json!({
            "kind": "switch", "slot": slot, "partyIndex": party, "species": species.as_str(),
        }),
        legal::Act::Pass { slot } => json!({ "kind": "pass", "slot": slot }),
    }
}

/// Showdown's ID normalisation (`regulation.to_id`): lowercase, everything but letters and digits out.
fn to_id(name: &str) -> String {
    name.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()
}

/// What `beliefnode._action_features` reads off an action: whether it forces a switch, attacks,
/// and which party members its switches bring in.
pub(crate) fn action_feature(reg: &Reg, action: &SideAct) -> Value {
    const PHAZING: [&str; 4] = ["dragontail", "circlethrow", "whirlwind", "roar"];
    let mut phazes = false;
    let mut attacks = false;
    let mut switches: Vec<Value> = Vec::new();
    for act in action {
        match act {
            legal::Act::Move { move_id, .. } => {
                phazes |= PHAZING.contains(&move_id.as_str());
                attacks |= reg
                    .moves
                    .get(move_id)
                    .is_some_and(|m| m.category != crate::reg::Category::Status);
            }
            legal::Act::Switch { party, species, .. } => switches.push(json!([party, to_id(species.as_str())])),
            legal::Act::Pass { .. } => {}
        }
    }
    json!({ "p": phazes, "a": attacks, "s": switches })
}

/// IKA-457 stage 2.4 `moveNode`: a move node's menus and the node over them in one request.
///
/// `rootMenus`' request and `beliefNode`'s (minus `ours`, `theirs`, `rows`, `cols`, `rowFeat` and
/// `colFeat`, which come from the menus built here), with the Q's server named `qServer`. The
/// answer is `beliefNode`'s and `rootMenus`' under `rootMenus`. A fault in either is the answer.
pub fn move_node(reg: &Reg, encoder: &Encoder, value: &Value) -> Value {
    let got = match root_menus_node(reg, encoder, value) {
        Ok(got) => got,
        Err(answer) => return answer,
    };
    move_node_over(reg, encoder, got, value.clone())
}

/// `moveNode`'s second half: the node over the menus `got` (`menus_core`'s answer), asked as
/// `asked` says (`beliefNode`'s request without the actions).
pub(crate) fn move_node_over(
    reg: &Reg,
    encoder: &Encoder,
    got: (Value, [Vec<SideAct>; 2]),
    mut asked: Value,
) -> Value {
    let (menus_answer, kept) = got;
    asked["ours"] = Value::Array(kept[0].iter().map(|a| Value::Array(a.iter().map(act_json).collect())).collect());
    asked["theirs"] = Value::Array(kept[1].iter().map(|a| Value::Array(a.iter().map(act_json).collect())).collect());
    asked["rows"] = json!(kept[0].len());
    asked["cols"] = json!(kept[1].len());
    asked["rowFeat"] = Value::Array(kept[0].iter().map(|a| action_feature(reg, a)).collect());
    asked["colFeat"] = Value::Array(kept[1].iter().map(|a| action_feature(reg, a)).collect());
    let mut answer = crate::beliefplan::belief_node(reg, encoder, &asked);
    if crate::protocol::error_of(&answer).is_some() || crate::protocol::refused_cells_of(&answer).is_some() {
        return answer;
    }
    answer["rootMenus"] = menus_answer;
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `lay_chunk`'s request as it was built before it was written as text: `serde_json`'s object.
    fn request_value(server: &Server, chunk: &[&Arrays], op: Op) -> String {
        let mut items = Vec::new();
        let mut at = 0usize;
        for arrays in chunk {
            let mut layout = Vec::new();
            let mut offset = 0usize;
            for (name, dtype, shape, bytes) in &arrays.named {
                offset = align(offset);
                layout.push(json!({ "name": name, "offset": offset + at, "shape": shape, "dtype": dtype, "nbytes": bytes.len() }));
                offset += bytes.len();
            }
            let (n0, n1) = arrays.shape;
            let answer = match op {
                Op::Vp => 1 + n0 + n1,
                Op::Batch | Op::Matrices => n0 * n1,
            };
            let result_offset = align(at + offset);
            at = align(result_offset + answer * 8);
            items.push(json!({ "layout": layout, "shape": [n0, n1], "result_offset": result_offset }));
        }
        let request = match op {
            Op::Batch => json!({ "op": "q_batch", "model": server.model, "shm": server.shm, "items": items }),
            Op::Vp => json!({ "op": "vp_batch", "model": server.model, "shm": server.shm, "items": items }),
            Op::Matrices if items.len() == 1 => {
                let mut one = json!({ "op": "q", "model": server.model, "shm": server.shm });
                for (key, v) in items[0].as_object().expect("an item is an object") {
                    one[key] = v.clone();
                }
                one
            }
            Op::Matrices => json!({ "op": "q_many", "model": server.model, "shm": server.shm, "items": items }),
        };
        let mut line = request.to_string();
        line.push('\n');
        line
    }

    fn arrays(n0: usize, n1: usize, odd: usize) -> Arrays {
        let named = vec![
            ("species", "<i8", vec![1, 2, 6], vec![0u8; 96]),
            ("mon", "<f4", vec![1, 2, 6, 97], vec![0u8; 4656 + odd]),
            ("acts0", "<i4", vec![n0, legal::SLOTS, legal::ACTION_FIELDS], vec![0u8; 4 * n0 * legal::SLOTS * legal::ACTION_FIELDS]),
            ("feats1", "<f4", vec![n1, FEATURES], vec![0u8; 4 * n1 * FEATURES]),
        ];
        Arrays { named, shape: (n0, n1) }
    }

    /// Expansion positions encoded in one call (`rank_preps`) give each position's own
    /// `rank_prep` arrays, to the byte: the same position twice, positions sharing Pokemon, and
    /// one whose Pokemon differ.
    #[test]
    fn preps_encoded_together_are_each_positions_own() {
        use std::rc::Rc;
        let reg = Reg::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/regulations/gen9championsvgc2026regmc.json"))
            .expect("the committed M-C regulation dump");
        let encoder = Encoder::new(&reg);
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/ika472-leaf.json")).expect("the recorded leaf");
        let leaf = Position::from_json(&serde_json::from_str(&text).expect("the recorded leaf's JSON"));
        let mut hurt = leaf.clone();
        let mon = Rc::make_mut(&mut hurt.sides[1].pokemon[0]);
        mon.hp = (mon.hp / 2).max(1);
        let mut boosted = leaf.clone();
        Rc::make_mut(&mut boosted.sides[0].pokemon[1]).boosts[3] = 1;
        let states = [&leaf, &hurt, &leaf, &boosted, &hurt];
        for properties in [false, true] {
            let together = rank_preps(&reg, &encoder, EncodeRules::default(), &states, properties);
            assert_eq!(together.len(), states.len());
            for (k, (got, pos)) in together.into_iter().zip(states).enumerate() {
                let got = got.expect("prepared");
                let want = rank_prep(&reg, &encoder, EncodeRules::default(), pos, properties).expect("prepared");
                let texts = |p: &RankPrep| p.pools.iter().map(|l| l.iter().map(legal::choice).collect::<Vec<_>>()).collect::<Vec<_>>();
                assert_eq!(texts(&got), texts(&want), "position {k}: pools");
                let (a, b) = (got.arrays.expect("arrays"), want.arrays.expect("arrays"));
                assert_eq!(a.shape, b.shape);
                assert_eq!(a.named, b.named, "position {k}: arrays (properties {properties})");
            }
        }
    }

    /// The request lines written as text are `serde_json`'s, to the byte, for every op and a
    /// model name that needs escaping; the places are those `lay_chunk` writes the arrays at.
    #[test]
    fn request_lines_are_serde_json_s() {
        let chunk = [arrays(12, 30, 0), arrays(1, 47, 3), arrays(48, 2, 61)];
        for model in ["vpq", "v\"p\\q\u{7}"] {
            let server = Server { address: "127.0.0.1:1".into(), model: model.into(), shm: "psm_q".into(), capacity: 1 << 24, batch: 64, merge: false };
            for op in [Op::Batch, Op::Vp, Op::Matrices] {
                for n in 1..=chunk.len() {
                    let refs: Vec<&Arrays> = chunk[..n].iter().collect();
                    let Ok(placed) = place_chunk(&refs, server.capacity, op) else { panic!("{n} items do not fit") };
                    assert_eq!(request_line(&server, &refs, &placed, op), request_value(&server, &refs, op), "{n} items");
                }
            }
        }
        // Too big for the block: the caller's `tooBig`.
        let refs = [&chunk[0]];
        assert!(matches!(place_chunk(&refs, 1000, Op::Vp), Err(Failed::Broken(e)) if e.starts_with("\u{0}tooBig")));
    }
}
