//! The vp prior: its settings (`vp`), its expansions started early and the check of its V
//! against the node's leaf.

use super::*;

/// How an expansion ranks a node's pools: the Q's matrix and its game (the default), or a served
/// VPQ arm's per-action policy logits (Milestone 2A-1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Prior {
    Q,
    Vp,
}

/// The vp prior's settings: the VPQ arm's server, whether its arrays carry the port's features,
/// and the softmax's temperature on the logits.
pub(super) struct VpPrior {
    pub(super) server: crate::served::Server,
    pub(super) properties: bool,
    pub(super) temp: f64,
}

/// Most positions, and most actions of both pools of all of them, in one `vp_batch` request
/// (the server's `infer_gpu::VP_ITEMS` / `VP_ACTS` bound them).
pub(super) const VP_CHUNK: usize = 64;

pub(super) const VP_MAX_ACTS: usize = crate::infer_gpu::VP_ACTS;

/// The vp prior's V of each expanded position held to the node's leaf (the value arm's): how
/// many, the largest and summed absolute differences. A value arm of the VPQ arm's own trunk
/// (`rnet::same_value_net`) differs by float noise at most; another net shows here.
#[derive(Clone, Copy, Default)]
pub(super) struct VpCheck {
    pub(super) checked: u64,
    pub(super) max: f64,
    pub(super) sum: f64,
}

/// An expansion of the vp prior started before the batch's turns (`Env::expand_early`): the
/// positions' pools and arrays, and the request the server is answering.
pub(super) struct EarlyVp {
    pub(super) preps: Vec<crate::qmenus::RankPrep>,
    pub(super) pending: crate::qmenus::VpPending,
    pub(super) stats: crate::served::Stats,
}

/// The vp prior's settings of `smStart`'s `sm` (None for the Q's prior, the default).
pub(super) fn vp_of(value: &Value) -> Result<Option<VpPrior>, String> {
    let prior = match value.get("prior").filter(|v| !v.is_null()) {
        None => Prior::Q,
        Some(v) => match v.as_str() {
            Some("q") => Prior::Q,
            Some("vp") => Prior::Vp,
            _ => return Err(format!("sm's prior is \"q\" or \"vp\", not {v}")),
        },
    };
    if prior == Prior::Q {
        return Ok(None);
    }
    let server = crate::served::Server::from_json(value.get("vpServer").unwrap_or(&Value::Null))
        .map_err(|e| format!("sm's vp prior needs a vpServer: {e}"))?;
    let temp = match value.get("vpTemp").filter(|v| !v.is_null()) {
        None => 1.0,
        Some(v) => v.as_f64().filter(|t| t.is_finite() && *t > 0.0).ok_or("sm's vpTemp is a positive number")?,
    };
    let properties = value.get("vpProperties").and_then(Value::as_bool).unwrap_or(true);
    Ok(Some(VpPrior { server, properties, temp }))
}

/// The softmax of `scores / tau`.
pub(super) fn softmax(scores: &[f64], tau: f64) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let raw: Vec<f64> = scores.iter().map(|s| ((s - top) / tau.max(1e-9)).exp()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|r| r / total).collect()
}
