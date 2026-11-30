//! Phase 2-B Part 2: AIVAT inside the Rust board worker's games.
//!
//! The luck of one game, taken out of its result from numbers the game already holds, so a
//! paired match is judged on fewer pairs (`src/pokeuraou/luck.py` is the Python half, for
//! `time_match`). Every correction is `g(X) - E[g(X) | before the draw]` with `g` fixed before
//! the draw `X`, so each is a martingale difference and its sum over a game has mean zero
//! whatever the reference function is; the reference's quality only decides how much variance
//! goes. Two terms, in side 0's win-probability units:
//!
//! * **the action term** (`action_term`): `Q(a*, b*) - sum_ab pi0(a) pi1(b) Q(a, b)`, with Q
//!   the mean over the two sides' own search matrices that hold the pair (each the belief
//!   average of that side's node). Split as `c0` (side 0's draw) and `c1` (side 1's draw given
//!   side 0's). A support pair no matrix holds leaves the decision at zero (`uncovered`), which
//!   the menus decide before the draw. No leaf is scored for it.
//! * **the chance term** (`mc_correction`): since IKA-469 a played turn is drawn chance point by
//!   chance point along one path (`resolve::sample_turn`), so there is no list of branches to
//!   take an expectation over. Instead `K` paths are drawn i.i.d. from the same
//!   `(position, actions, exact budget)` with a generator of their own
//!   (`Pcg64::seeded([seed, game, turn, AIVAT_TAG])`), never the game's. With `m` the non-pause
//!   samples and `E` the mean of V over them, `c = 1[X not a pause and m >= 1] (V(X) - E)`. Given
//!   `m >= 1` the non-pause samples are i.i.d. from the law of a non-pause landing, independent
//!   of the game's own draw X, so the term has mean zero for every `K` (the neutral pause rule:
//!   a pause corrects nothing). The resumed stage after a pause is left uncorrected (unbiased).
//!
//! `chance_exact_weights` is the alternative where the turn's enumeration is exact (then
//! `sample_turn` draws from `resolve_turn`'s branches): `E` is the branches' exact weighted mean.
//! It is legitimate (whether a turn's enumeration is exact depends on the position and the
//! actions only), but it costs the enumeration, which `sample_turn` was made to avoid.
//!
//! `aivatCheck` is the diagnostic the tests ask (`tests/test_aivat_rust.py`): for one turn, the
//! exact expectation and many replications of the MC term with V = hp-share, and the two
//! positive controls (samples at their weights squared; samples drawn from the game's generator).

use crate::advance::Pcg64;
use crate::encode::{EncodeRules, Encoder};
use crate::position::Position;
use crate::reg::Reg;
use crate::resolve::{resolve_turn, sample_turn, Budget, Chooser, Drawn, Sampler, SlotAction};
use crate::served::{Server, Stats};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

/// The last word of an AIVAT sample stream's key, so it never names a stream the game draws
/// from (`playgame::KeyedRng`'s keys end in a turn or a side, both far below this).
pub(crate) const AIVAT_TAG: u64 = 0x4149_5641;

/// One side's search matrix: side 0's win probability over (rows: side 0's actions, columns:
/// side 1's actions), row-major.
#[derive(Clone, Debug)]
pub(crate) struct QMat {
    pub(crate) rows: Vec<String>,
    pub(crate) cols: Vec<String>,
    pub(crate) values: Vec<f64>,
}

/// `action_term`'s answer: `c == c0 + c1` up to rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ActionTerm {
    pub(crate) status: &'static str,
    pub(crate) c: f64,
    pub(crate) c0: f64,
    pub(crate) c1: f64,
    pub(crate) pairs: usize,
}

impl ActionTerm {
    pub(crate) fn zero(status: &'static str) -> ActionTerm {
        ActionTerm { status, c: 0.0, c0: 0.0, c1: 0.0, pairs: 0 }
    }
}

/// A mixture as `advance::choice` draws from it: over its total, uniform when the total is not
/// positive (`luck._normalised`).
fn normalised(p: &[f64]) -> Vec<f64> {
    let total = crate::lp::sum_f64(p);
    if !(total > 0.0) {
        return vec![1.0 / p.len().max(1) as f64; p.len()];
    }
    p.iter().map(|x| x / total).collect()
}

/// The action term of one move decision (`luck.action_correction`): `pi0` is side 0's mixture
/// over `rows`, `pi1` side 1's over `cols`, `drawn` the indices the game drew. Q of a pair is
/// the mean over the matrices that hold it. Status `pure` (one support pair), `uncovered` (a
/// support pair is in no matrix), `undrawn` (the drawn pair is not in the support: a sanity
/// flag, never expected), `corrected`.
pub(crate) fn action_term(
    rows: &[String],
    pi0: &[f64],
    cols: &[String],
    pi1: &[f64],
    drawn: (usize, usize),
    mats: &[QMat],
) -> ActionTerm {
    let (pa_all, pb_all) = (normalised(pi0), normalised(pi1));
    let support_a: Vec<usize> = (0..pa_all.len()).filter(|i| pa_all[*i] > 0.0).collect();
    let support_b: Vec<usize> = (0..pb_all.len()).filter(|j| pb_all[*j] > 0.0).collect();
    let pairs = support_a.len() * support_b.len();
    if pairs <= 1 {
        return ActionTerm { pairs, ..ActionTerm::zero("pure") };
    }
    let looked: Vec<(HashMap<&str, usize>, HashMap<&str, usize>, &QMat)> = mats
        .iter()
        .map(|m| {
            (
                m.rows.iter().enumerate().map(|(i, a)| (a.as_str(), i)).collect(),
                m.cols.iter().enumerate().map(|(j, b)| (b.as_str(), j)).collect(),
                m,
            )
        })
        .collect();
    let mut q = vec![0.0f64; support_a.len() * support_b.len()];
    for (si, &i) in support_a.iter().enumerate() {
        for (sj, &j) in support_b.iter().enumerate() {
            let (a, b) = (rows[i].as_str(), cols[j].as_str());
            let mut sum = 0.0;
            let mut found = 0usize;
            for (ri, ci, m) in &looked {
                if let (Some(&r), Some(&c)) = (ri.get(a), ci.get(b)) {
                    sum += m.values[r * m.cols.len() + c];
                    found += 1;
                }
            }
            if found == 0 {
                return ActionTerm { pairs, ..ActionTerm::zero("uncovered") };
            }
            q[si * support_b.len() + sj] = sum / found as f64;
        }
    }
    let at_a = support_a.iter().position(|&i| i == drawn.0);
    let at_b = support_b.iter().position(|&j| j == drawn.1);
    let (Some(at_a), Some(at_b)) = (at_a, at_b) else {
        return ActionTerm { pairs, ..ActionTerm::zero("undrawn") };
    };
    let nb = support_b.len();
    let row_mean = |si: usize| -> f64 { (0..nb).map(|sj| q[si * nb + sj] * pb_all[support_b[sj]]).sum() };
    let expected: f64 = (0..support_a.len()).map(|si| pa_all[support_a[si]] * row_mean(si)).sum();
    let mean_drawn_row = row_mean(at_a);
    let hit = q[at_a * nb + at_b];
    ActionTerm { status: "corrected", c: hit - expected, c0: mean_drawn_row - expected, c1: hit - mean_drawn_row, pairs }
}

/// `K` outcomes of the turn drawn along one path each (`sample_turn`, as `advance_sampled`
/// draws the game's), from `sampler`'s chooser: the finished positions, None for a pause or no
/// outcome.
pub(crate) fn sample_paths(
    reg: &Reg,
    pos: &Position,
    actions: &[Vec<SlotAction>; 2],
    budget: Budget,
    k: usize,
    sampler: &Sampler,
) -> Result<Vec<Option<Position>>, String> {
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let sampled = sample_turn(reg, pos, actions, budget, sampler)?;
        out.push(match sampled.drawn {
            Drawn::Finished(landed) => Some(landed),
            Drawn::Paused(_) | Drawn::Nothing => None,
        });
    }
    Ok(out)
}

/// The generator of decision `turn`'s samples in game `game` of a run seeded `seed`.
pub(crate) fn sample_stream(seed: u64, game: u64, turn: u64) -> Pcg64 {
    Pcg64::seeded(&[seed, game, turn, AIVAT_TAG])
}

/// The chance term of one move decision from V of the game's landing (None: the turn's draw was
/// a pause, or had no outcome) and V of each sample (None: a pause or no outcome). Answers
/// (status, c, m, the samples' mean): `paused` and `empty` (no non-pause sample) correct nothing.
pub(crate) fn mc_correction(landed: Option<f64>, samples: &[Option<f64>]) -> (&'static str, f64, usize, f64) {
    let kept: Vec<f64> = samples.iter().filter_map(|v| *v).collect();
    let m = kept.len();
    let mean = if m > 0 { kept.iter().sum::<f64>() / m as f64 } else { f64::NAN };
    match landed {
        None => ("paused", 0.0, m, mean),
        Some(_) if m == 0 => ("empty", 0.0, m, mean),
        Some(v) => ("mc", v - mean, m, mean),
    }
}

/// The exact alternative: when `resolve_turn` under `budget` is exact, the branches' positions
/// and weights and the pauses' total weight (the law `sample_turn` draws from); None otherwise.
pub(crate) fn chance_exact_weights(
    reg: &Reg,
    pos: &Position,
    actions: &[Vec<SlotAction>; 2],
    budget: Budget,
) -> Result<Option<(Vec<Position>, Vec<f64>, f64)>, String> {
    let result = resolve_turn(reg, pos, actions, budget)?;
    if !result.exact {
        return Ok(None);
    }
    let paused: f64 = result.suspended.iter().map(|s| s.probability).sum();
    let weights: Vec<f64> = result.branches.iter().map(|b| b.probability).collect();
    let positions: Vec<Position> = result.branches.into_iter().map(|b| b.position).collect();
    Ok(Some((positions, weights, paused)))
}

/// The exact chance term: `V(X) - E_np` with `E_np` the branches' weighted mean of V (pauses
/// left out of it), zero for a pause landing.
pub(crate) fn exact_correction(landed: Option<f64>, values: &[f64], weights: &[f64]) -> (&'static str, f64) {
    let total: f64 = weights.iter().sum();
    match landed {
        None => ("paused", 0.0),
        Some(_) if !(total > 0.0) => ("empty", 0.0),
        Some(v) => ("exact", v - values.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>() / total),
    }
}

/// The reference leaf of the chance term: its server (its own block), its encoding rule, and
/// whether its net scores finished battles (else they are 1, 0 or 1/2).
pub(crate) struct Reference {
    pub(crate) server: Server,
    pub(crate) rules: EncodeRules,
    pub(crate) net_scores_ends: bool,
}

impl Reference {
    pub(crate) fn from_json(value: &Value) -> Result<Reference, String> {
        Ok(Reference {
            server: Server::from_json(value)?,
            rules: EncodeRules {
                mega_from_slots: value
                    .get("encoding")
                    .and_then(|e| e.get("megaFromSlots"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            },
            net_scores_ends: value.get("netScoresEnds").and_then(Value::as_bool).unwrap_or(false),
        })
    }

    /// Side 0's win probability of each position, in one batch (`selfswitch`'s scoring): the
    /// request sent (`begin`), its answer read later (`finish`), so the game goes on meanwhile.
    pub(crate) fn begin(&self, encoder: &Encoder, positions: &[&Position], stats: &mut Stats) -> Result<Scoring, String> {
        let encoded = encoder.encode_positions_with(positions, self.rules);
        let batch = crate::served::begin(&self.server, &encoder.widths, &[&encoded], &[positions.len()], stats)
            .map_err(failed)?;
        let decided = if self.net_scores_ends {
            Vec::new()
        } else {
            crate::objective::decided_leaves(positions.iter().copied())
        };
        Ok(Scoring { batch, decided })
    }

    pub(crate) fn finish(&self, scoring: Scoring, stats: &mut Stats) -> Result<Vec<f64>, String> {
        let mut values = crate::served::finish(&self.server, scoring.batch, stats).map_err(failed)?;
        for (i, v) in scoring.decided {
            if i < values.len() && !v.is_nan() {
                values[i] = v;
            }
        }
        Ok(values)
    }
}

fn failed(f: crate::served::Failed) -> String {
    match f {
        crate::served::Failed::Refused { error, .. } => format!("the AIVAT reference leaf refused: {error}"),
        crate::served::Failed::Broken(why) => format!("the AIVAT reference leaf: {why}"),
    }
}

/// A reference request sent and not yet read, with the finished battles' values to put over it.
pub(crate) struct Scoring {
    batch: crate::served::Batch,
    decided: Vec<(usize, f64)>,
}

/// A decision's chance term waiting for its values: the request, and how to read them. The answer
/// waits on the reference block's own connection (`served`'s per-block client), which nothing else
/// asks; a board holds at most three leaf connections (two arms and this one), well inside
/// `served::KEPT_CLIENTS`, so the connection is never dropped while an answer is pending.
pub(crate) struct Pending {
    scoring: Scoring,
    /// `Some(weights)`: the exact branches' values then the landing's; None: the samples'
    /// values then the landing's.
    exact: Option<Vec<f64>>,
}

/// How the chance term takes its expectation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChanceRule {
    /// `K` sampled paths on every turn.
    Mc,
    /// The exact branches where the enumeration is exact, `K` sampled paths elsewhere.
    ExactOrMc,
}

/// `playGame`'s `"aivat"` block: the reference leaf, the samples, the rule and the stream's key.
pub(crate) struct Config {
    pub(crate) reference: Reference,
    pub(crate) samples: usize,
    pub(crate) rule: ChanceRule,
    pub(crate) seed: u64,
    pub(crate) game: u64,
}

impl Config {
    pub(crate) fn from_json(value: &Value) -> Result<Option<Config>, String> {
        let Some(block) = value.get("aivat").filter(|a| !a.is_null()) else { return Ok(None) };
        let samples = block["samples"].as_u64().ok_or("`aivat` without samples")? as usize;
        if samples == 0 {
            return Err("`aivat.samples` is at least 1".into());
        }
        let rule = match block.get("chance").and_then(Value::as_str).unwrap_or("mc") {
            "mc" => ChanceRule::Mc,
            "exact" => ChanceRule::ExactOrMc,
            other => return Err(format!("`aivat.chance` is mc or exact, not {other}")),
        };
        let seed = block["seed"][0].as_u64().ok_or("`aivat.seed` is [seed, game]")?;
        let game = block["seed"][1].as_u64().ok_or("`aivat.seed` is [seed, game]")?;
        Ok(Some(Config { reference: Reference::from_json(&block["server"])?, samples, rule, seed, game }))
    }
}

/// A game's terms, summed over its move decisions (side 0's units), as the record's `aivat`.
#[derive(Default)]
pub(crate) struct Ledger {
    pub(crate) chance: f64,
    pub(crate) action: f64,
    pub(crate) action0: f64,
    pub(crate) action1: f64,
    pub(crate) status: BTreeMap<&'static str, u64>,
    pub(crate) seconds: f64,
    pub(crate) leaves: u64,
    pub(crate) paths: u64,
    pub(crate) stats: Stats,
    /// The last decision's chance term, its values not read yet (`settle`).
    pub(crate) pending: Option<Pending>,
}

impl Ledger {
    pub(crate) fn count(&mut self, status: &'static str) {
        *self.status.entry(status).or_insert(0) += 1;
    }

    pub(crate) fn add_action(&mut self, term: &ActionTerm) {
        self.action += term.c;
        self.action0 += term.c0;
        self.action1 += term.c1;
        self.count(term.status);
    }

    pub(crate) fn to_json(&self, rule: ChanceRule, samples: usize) -> Value {
        json!({
            "C": self.chance,
            // The resumed stages after a mid-turn replacement are left uncorrected here.
            "CR": 0.0,
            "A": self.action,
            "A0": self.action0,
            "A1": self.action1,
            "status": self.status,
            "seconds": (self.seconds * 1e4).round() / 1e4,
            "leaves": self.leaves,
            "paths": self.paths,
            "samples": samples,
            "chance": match rule { ChanceRule::Mc => "mc", ChanceRule::ExactOrMc => "exact" },
            "waitUs": self.stats.wait_ns as f64 / 1e3,
        })
    }
}

/// Reads the values of the decision whose request is pending and adds its chance term: before
/// the next decision's (so the terms are added in the decisions' order) and at the game's end.
pub(crate) fn settle(config: &Config, ledger: &mut Ledger) -> Result<(), String> {
    let Some(pending) = ledger.pending.take() else { return Ok(()) };
    let values = config.reference.finish(pending.scoring, &mut ledger.stats)?;
    let Some((&landed, before)) = values.split_last() else { return Err("the reference answered no values".into()) };
    let (status, c) = match &pending.exact {
        Some(weights) => exact_correction(Some(landed), before, weights),
        None => {
            let samples: Vec<Option<f64>> = before.iter().map(|v| Some(*v)).collect();
            let (status, c, _m, _mean) = mc_correction(Some(landed), &samples);
            (status, c)
        }
    };
    ledger.chance += c;
    ledger.count(status);
    Ok(())
}

/// The chance term of the turn the game just played: `landed` is where its draw finished (None
/// for a pause or no outcome). The request is sent here and the term is added to `ledger` once
/// the reference has answered (`settle`, at the next decision or at the game's end).
#[allow(clippy::too_many_arguments)]
pub(crate) fn chance_term(
    reg: &Reg,
    encoder: &Encoder,
    config: &Config,
    pos: &Position,
    actions: &[Vec<SlotAction>; 2],
    budget: Budget,
    landed: Option<&Position>,
    ledger: &mut Ledger,
) -> Result<(), String> {
    settle(config, ledger)?;
    // A pause landing corrects nothing whatever the expectation is, so none is taken for it (the
    // samples come from a generator of their own: drawing them or not moves nothing of the game).
    let Some(landed) = landed else {
        ledger.count("paused");
        return Ok(());
    };
    if config.rule == ChanceRule::ExactOrMc {
        if let Some((branches, weights, _paused)) = chance_exact_weights(reg, pos, actions, budget)? {
            let mut all: Vec<&Position> = Vec::with_capacity(branches.len() + 1);
            all.extend(branches.iter());
            all.push(landed);
            let scoring = config.reference.begin(encoder, &all, &mut ledger.stats)?;
            ledger.leaves += all.len() as u64;
            ledger.pending = Some(Pending { scoring, exact: Some(weights) });
            return Ok(());
        }
    }
    let sampler = crate::resolve::sampler(Box::new(sample_stream(config.seed, config.game, pos.turn.max(0) as u64)));
    let paths = sample_paths(reg, pos, actions, budget, config.samples, &sampler)?;
    ledger.paths += paths.len() as u64;
    let mut all: Vec<&Position> = Vec::with_capacity(paths.len() + 1);
    all.extend(paths.iter().flatten());
    if all.is_empty() {
        ledger.count("empty");
        return Ok(());
    }
    all.push(landed);
    // V of every non-pause sample and of the landing in one request (at most K + 1 rows).
    let scoring = config.reference.begin(encoder, &all, &mut ledger.stats)?;
    ledger.leaves += all.len() as u64;
    ledger.pending = Some(Pending { scoring, exact: None });
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `aivatCheck`: the chance term on one real turn, for the tests
// ---------------------------------------------------------------------------------------------

/// A chooser of the positive control: every option kept, at its weight squared.
struct Squared(Pcg64);

impl Chooser for Squared {
    fn pick(&mut self, weights: &[f64]) -> Result<usize, String> {
        let squared: Vec<f64> = weights.iter().map(|w| w * w).collect();
        self.0.pick(&squared)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// For one turn (`position`, `actions`, the game's `sampleBudget`): the exact expectation of
/// hp-share over a non-pause landing where the enumeration under `budget` is exact, and `reps`
/// replications of the MC chance term with `samples` paths, V = hp-share. Each replication draws
/// the game's landing from `[seed, 1, r]` and the samples from `[seed, 2, r]`; `control` is
/// `squared` (the samples at their weights squared) or `shared` (the samples drawn from the
/// game's own generator before its draw, as a term sharing the game's stream would).
pub fn aivat_check(reg: &Reg, value: &Value) -> Value {
    match check(reg, value) {
        Ok(answer) => answer,
        Err(why) => json!({ "refused": why }),
    }
}

fn check(reg: &Reg, value: &Value) -> Result<Value, String> {
    let position = crate::held::position(&value["position"]);
    if &*position.format != reg.format_id.as_str() {
        return Err("position is for another regulation".into());
    }
    let actions = [
        crate::resolve::parse_actions_list(&value["actions"][0]),
        crate::resolve::parse_actions_list(&value["actions"][1]),
    ];
    let budget = Budget::from_json(&value["budget"]);
    let drawn_budget = match value.get("sampleBudget").filter(|v| !v.is_null()) {
        Some(v) => Budget::from_json(v),
        None => budget,
    };
    let reps = value["reps"].as_u64().unwrap_or(0) as usize;
    let k = value["samples"].as_u64().unwrap_or(8).max(1) as usize;
    let seed = value["seed"].as_u64().unwrap_or(0);
    let control = value.get("control").and_then(Value::as_str).unwrap_or("");
    let v = crate::objective::hp_share;

    let exact = chance_exact_weights(reg, &position, &actions, budget)?;
    let (exact_flag, expected, pause_mass) = match &exact {
        Some((branches, weights, paused)) => {
            let total: f64 = weights.iter().sum::<f64>() + paused;
            let kept: f64 = weights.iter().sum();
            let e = if kept > 0.0 {
                branches.iter().zip(weights).map(|(p, w)| v(p) * w).sum::<f64>() / kept
            } else {
                f64::NAN
            };
            (true, e, if total > 0.0 { paused / total } else { f64::NAN })
        }
        None => (false, f64::NAN, f64::NAN),
    };
    let mut cs = Vec::with_capacity(reps);
    let mut means = Vec::with_capacity(reps);
    let (mut paused, mut empty, mut identical) = (0usize, 0usize, 0usize);
    let started = std::time::Instant::now();
    for r in 0..reps {
        let game_seed = [seed, 1, r as u64];
        // The game's draw without AIVAT, for the identity check.
        let plain = {
            let s = crate::resolve::sampler(Box::new(Pcg64::seeded(&game_seed)));
            sample_paths(reg, &position, &actions, drawn_budget, 1, &s)?.pop().flatten()
        };
        let (samples, landed) = if control == "shared" {
            // The positive control: the samples moved the game's own generator before its draw.
            let s = crate::resolve::sampler(Box::new(Pcg64::seeded(&game_seed)));
            let samples = sample_paths(reg, &position, &actions, drawn_budget, k, &s)?;
            let landed = sample_paths(reg, &position, &actions, drawn_budget, 1, &s)?.pop().flatten();
            (samples, landed)
        } else {
            let chooser: Box<dyn Chooser> = if control == "squared" {
                Box::new(Squared(Pcg64::seeded(&[seed, 2, r as u64])))
            } else {
                Box::new(Pcg64::seeded(&[seed, 2, r as u64]))
            };
            let s = crate::resolve::sampler(chooser);
            let samples = sample_paths(reg, &position, &actions, drawn_budget, k, &s)?;
            (samples, plain.clone())
        };
        let same = match (&plain, &landed) {
            (None, None) => true,
            (Some(a), Some(b)) => crate::resolve::same_branch(a, b),
            _ => false,
        };
        identical += usize::from(same);
        let values: Vec<Option<f64>> = samples.iter().map(|p| p.as_ref().map(v)).collect();
        let (status, c, _m, mean) = mc_correction(landed.as_ref().map(v), &values);
        match status {
            "paused" => paused += 1,
            "empty" => empty += 1,
            _ => {}
        }
        cs.push(c);
        if !mean.is_nan() {
            means.push(mean);
        }
    }
    Ok(json!({
        "exact": exact_flag,
        "expected": if expected.is_nan() { Value::Null } else { json!(expected) },
        "pauseMass": if pause_mass.is_nan() { Value::Null } else { json!(pause_mass) },
        "c": cs,
        "means": means,
        "paused": paused,
        "empty": empty,
        "identical": identical,
        "reps": reps,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(n: usize, prefix: &str) -> Vec<String> {
        (0..n).map(|i| format!("{prefix}{i}")).collect()
    }

    fn mat(rows: &[String], cols: &[String], f: impl Fn(usize, usize) -> f64) -> QMat {
        let mut values = Vec::new();
        for i in 0..rows.len() {
            for j in 0..cols.len() {
                values.push(f(i, j));
            }
        }
        QMat { rows: rows.to_vec(), cols: cols.to_vec(), values }
    }

    /// The expectation of the action term over the two mixtures is zero, `c0 + c1 == c`, and a
    /// chooser that draws at the weights squared (the positive control) has a non-zero mean.
    #[test]
    fn the_action_term_has_mean_zero_over_the_mixtures() {
        let rows = names(3, "a");
        let cols = names(4, "b");
        let pi0 = [0.5, 0.3, 0.2];
        let pi1 = [0.1, 0.4, 0.0, 0.5];
        let m0 = mat(&rows, &cols, |i, j| 0.1 + 0.07 * i as f64 + 0.13 * (j * j) as f64 / 9.0);
        let m1 = mat(&rows, &cols, |i, j| 0.2 + 0.05 * (i * j) as f64);
        let mats = [m0, m1];
        let mut mean = 0.0;
        let mut squared_mean = 0.0;
        let sq0: Vec<f64> = pi0.iter().map(|p| p * p).collect();
        let sq1: Vec<f64> = pi1.iter().map(|p| p * p).collect();
        let (z0, z1): (f64, f64) = (sq0.iter().sum(), sq1.iter().sum());
        for i in 0..3 {
            for j in 0..4 {
                if pi0[i] == 0.0 || pi1[j] == 0.0 {
                    continue;
                }
                let t = action_term(&rows, &pi0, &cols, &pi1, (i, j), &mats);
                assert_eq!(t.status, "corrected");
                assert!((t.c0 + t.c1 - t.c).abs() < 1e-15);
                mean += pi0[i] * pi1[j] * t.c;
                squared_mean += sq0[i] / z0 * sq1[j] / z1 * t.c;
            }
        }
        assert!(mean.abs() < 1e-15, "mean {mean}");
        assert!(squared_mean.abs() > 1e-3, "the control's mean {squared_mean} is not away from zero");
    }

    /// A drawn index shifted by one (the other positive control) is not mean zero either.
    #[test]
    fn a_shifted_draw_is_biased() {
        let rows = names(2, "a");
        let cols = names(3, "b");
        let pi0 = [0.6, 0.4];
        let pi1 = [0.2, 0.3, 0.5];
        let mats = [mat(&rows, &cols, |i, j| (i + 2 * j) as f64 / 10.0)];
        let mut mean = 0.0;
        for i in 0..2 {
            for j in 0..3 {
                mean += pi0[i] * pi1[j] * action_term(&rows, &pi0, &cols, &pi1, (i, (j + 1) % 3), &mats).c;
            }
        }
        assert!(mean.abs() > 1e-3, "{mean}");
    }

    #[test]
    fn pure_and_uncovered_decisions_correct_nothing() {
        let rows = names(2, "a");
        let cols = names(2, "b");
        let full = mat(&rows, &cols, |i, j| (i + j) as f64 / 3.0);
        let t = action_term(&rows, &[1.0, 0.0], &cols, &[0.0, 1.0], (0, 1), &[full.clone()]);
        assert_eq!((t.status, t.c, t.pairs), ("pure", 0.0, 1));
        // A matrix that misses a support pair, and no other holds it.
        let partial = mat(&rows[..1].to_vec(), &cols, |_, j| j as f64);
        let t = action_term(&rows, &[0.5, 0.5], &cols, &[0.5, 0.5], (0, 0), &[partial.clone()]);
        assert_eq!((t.status, t.c), ("uncovered", 0.0));
        // Another matrix holds the missing row: covered, Q the mean where both hold it.
        let t = action_term(&rows, &[0.5, 0.5], &cols, &[0.5, 0.5], (0, 0), &[partial, full]);
        assert_eq!(t.status, "corrected");
        // A mixture with no mass is drawn uniformly (`choice` would not draw, the term reads it so).
        let t = action_term(&rows, &[0.0, 0.0], &cols, &[0.5, 0.5], (1, 1), &[mat(&rows, &cols, |i, j| (i * j) as f64)]);
        assert_eq!(t.status, "corrected");
    }

    #[test]
    fn the_mc_correction_follows_the_neutral_pause_rule() {
        assert_eq!(mc_correction(None, &[Some(0.3), Some(0.5)]).0, "paused");
        assert_eq!(mc_correction(None, &[Some(0.3), Some(0.5)]).1, 0.0);
        assert_eq!(mc_correction(Some(0.9), &[None, None]).0, "empty");
        let (status, c, m, mean) = mc_correction(Some(0.9), &[Some(0.3), None, Some(0.5)]);
        assert_eq!((status, m), ("mc", 2));
        assert!((mean - 0.4).abs() < 1e-15 && (c - 0.5).abs() < 1e-15);
        let (status, c) = exact_correction(Some(0.9), &[0.3, 0.5], &[1.0, 3.0]);
        assert_eq!(status, "exact");
        assert!((c - (0.9 - 0.45)).abs() < 1e-15);
        assert_eq!(exact_correction(None, &[0.3], &[1.0]), ("paused", 0.0));
    }

    /// The MC term has mean zero on a toy chance law with pauses, for small K (the exact
    /// expectation over the game's landing and the samples, enumerated), and a sampler at the
    /// weights squared does not.
    #[test]
    fn the_mc_term_is_unbiased_for_every_k_on_a_law_with_pauses() {
        // Outcomes: values, with None a pause.
        let law: [(f64, Option<f64>); 4] = [(0.4, Some(0.2)), (0.3, Some(0.9)), (0.2, None), (0.1, Some(0.5))];
        for k in 1..=3usize {
            for squared in [false, true] {
                let q: Vec<f64> = law.iter().map(|(p, _)| if squared { p * p } else { *p }).collect();
                let zq: f64 = q.iter().sum();
                let mut expect = 0.0;
                // Every landing and every sequence of k samples.
                let n = law.len();
                for x in 0..n {
                    for code in 0..n.pow(k as u32) {
                        let mut c = code;
                        let mut prob = law[x].0;
                        let mut samples = Vec::new();
                        for _ in 0..k {
                            let s = c % n;
                            c /= n;
                            prob *= q[s] / zq;
                            samples.push(law[s].1);
                        }
                        expect += prob * mc_correction(law[x].1, &samples).1;
                    }
                }
                if squared {
                    assert!(expect.abs() > 1e-3, "k {k}: the control's mean {expect}");
                } else {
                    assert!(expect.abs() < 1e-14, "k {k}: mean {expect}");
                }
            }
        }
    }

    /// The test pool's regulation (the fixture's games are its).
    fn reg() -> Reg {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/regulations/gen9championsvgc2026regmb.json");
        Reg::load(path).expect("the committed M-B regulation dump")
    }

    /// Real move decisions of the worker's test games (`tests/fixtures/aivat-turns.json`): turns
    /// whose exact enumeration exists, one of them able to pause, and one that is not exact.
    fn turns() -> Value {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/aivat-turns.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("the fixture")).expect("its JSON")
    }

    fn checked(reg: &Reg, fixture: &Value, turn: &Value, seed: u64, control: &str, reps: usize) -> Value {
        let answer = aivat_check(
            reg,
            &json!({
                "position": turn["position"], "actions": turn["actions"], "budget": fixture["budget"],
                "sampleBudget": fixture["sampleBudget"], "reps": reps, "samples": 8, "seed": seed,
                "control": control,
            }),
        );
        assert!(answer.get("refused").is_none(), "{answer}");
        answer
    }

    fn z_of(values: &[f64]) -> Option<f64> {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
        (var > 1e-24).then(|| mean / (var / n).sqrt())
    }

    fn floats(value: &Value) -> Vec<f64> {
        value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    }

    /// On real turns: the MC chance term's mean is zero (each turn's z, and their squares summed,
    /// within bounds), the sampled mean of V is the exact mean where the enumeration is exact, and
    /// drawing the samples moves no landing. The positive controls fail: samples at their weights
    /// squared are not mean zero, and samples drawn from the game's generator move landings.
    #[test]
    fn the_mc_term_on_real_turns_is_unbiased_and_moves_nothing() {
        let reg = reg();
        let fixture = turns();
        let list = fixture["turns"].as_array().unwrap();
        assert!(list.iter().any(|t| t["canPause"] == json!(true)) && list.iter().any(|t| t["exact"] == json!(false)));
        let reps = 400;
        let (mut chi2, mut dof, mut control_chi2) = (0.0, 0usize, 0.0);
        let mut moved = 0u64;
        for (k, turn) in list.iter().enumerate() {
            let plain = checked(&reg, &fixture, turn, 700 + k as u64, "", reps);
            assert_eq!(plain["exact"], turn["exact"]);
            assert_eq!(plain["identical"].as_u64(), Some(reps as u64), "the samples moved a landing");
            if let Some(z) = z_of(&floats(&plain["c"])) {
                assert!(z.abs() < 4.0, "turn {k}: z {z}");
                chi2 += z * z;
                dof += 1;
            }
            if let Some(expected) = plain["expected"].as_f64() {
                let means = floats(&plain["means"]);
                let n = means.len() as f64;
                let mean = means.iter().sum::<f64>() / n;
                let sd = (means.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)).sqrt();
                assert!((mean - expected).abs() <= 4.0 * sd / n.sqrt() + 1e-12, "turn {k}: {mean} against {expected}");
            }
            let squared = checked(&reg, &fixture, turn, 700 + k as u64, "squared", reps);
            if let Some(z) = z_of(&floats(&squared["c"])) {
                control_chi2 += z * z;
            }
            let shared = checked(&reg, &fixture, turn, 700 + k as u64, "shared", reps);
            moved += reps as u64 - shared["identical"].as_u64().unwrap();
        }
        // Chi-square on `dof` degrees of freedom: its 1e-4 tail is below 4 dof + 25 here.
        assert!(dof >= 3 && chi2 < 4.0 * dof as f64 + 25.0, "chi2 {chi2} on {dof}");
        assert!(control_chi2 > 4.0 * dof as f64 + 25.0, "the squared control's chi2 {control_chi2} on {dof}");
        assert!(moved > 0, "a generator shared with the game never moved a landing");
    }

    #[test]
    fn the_sample_stream_is_its_own() {
        let a = sample_stream(4581, 7, 3);
        let keyed = crate::playgame::KeyedRng { seed: 4581, game: 7 };
        let mut b = keyed.move_draws(3);
        let mut a1 = a.clone();
        assert_ne!(a1.next_double(), b.chance.next_double());
        assert_ne!(sample_stream(4581, 7, 3).next_double(), sample_stream(4581, 8, 3).next_double());
        assert_ne!(sample_stream(4581, 7, 3).next_double(), sample_stream(4581, 7, 4).next_double());
    }
}
