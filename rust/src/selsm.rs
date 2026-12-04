//! Phase S1: selection cells read by M-SM (`selectionSm`, `selection_deep`'s ``stage=sm``).
//!
//! A cell of the selection game is two ordered fours; its value is side 0's win probability of
//! the turn-1 position they make, both benches open (`selection_deep.read_cell`). A draw among
//! the leads' switch-ins makes several positions (branches), each at its weight; the cell's value
//! is their weighted mean. Here each branch is read as M-SM self-play reads an open turn
//! (`decide_sm`): the two root menus by the VPQ arm's policy logits (`qmenus::vp_menus`, each
//! side's `widths`), then one M-SM read of side 0 over them (`deepen::sm_decide`, `sims`
//! simulations, the tree's seed the branch's own), and the branch's value is the root game's.
//! No Q is asked anywhere (the vp prior's expansions, the leaf's root fill).
//!
//! ```text
//! { "kind": "selectionSm",
//!   "node": { widths, properties, megaFromSlots, budget, server, netScoresEnds, patch, encoding? },
//!   "sm": { ...smStart's sm with "prior": "vp", "vpServer", "vpProperties"?, "vpTemp"?, ... },
//!   "sims": n,
//!   "cells": [ [ { "weight": w, "position": P, "seed": s }, ... ], ... ] }
//! -> { "values": [v, ...], "cells": [ { "value": v, "branches": [ {...counts} ] } ], "seconds": t }
//! ```
//!
//! The cells are read one after the other in this process. Not on threads: a read's leaf and vp
//! requests go through the servers' shared-memory blocks the request names, one block a client,
//! so two reads at once on one block would write over each other; reads in parallel are worker
//! processes, each with its own blocks (`selection_deep.PoolReader`). The positions are written
//! out in the read's requests (not kept in this thread's store), so a read leaves nothing held.

use super::*;

/// `selectionSm`.
pub fn selection_sm(reg: &Reg, encoder: &Encoder, value: &Value) -> Value {
    match run_cells(reg, encoder, value) {
        Ok(answer) | Err(answer) => answer,
    }
}

/// What every branch of a request is read with.
struct Cells<'a> {
    base: &'a Value,
    args: MenusArgs,
    settings: Value,
    vp: crate::served::Server,
    properties: bool,
    sims: u64,
}

fn fault(e: impl Into<String>) -> Value {
    json!({ "fault": e.into() })
}

fn cells_of(value: &Value) -> Result<(Cells<'_>, &Vec<Value>), Value> {
    let base = value.get("node").filter(|n| n.is_object()).ok_or_else(|| fault("selectionSm without a node"))?;
    if base.get("sm").is_some_and(|s| !s.is_null()) {
        return Err(fault("selectionSm: the node's settings carry no sm (it is the request's)"));
    }
    let args = MenusArgs::from_json(base)?;
    let settings = value.get("sm").filter(|s| s.is_object()).cloned().ok_or_else(|| fault("selectionSm without sm"))?;
    if settings.get("prior").and_then(Value::as_str) != Some("vp") {
        return Err(fault("selectionSm reads by the vp prior (\"prior\": \"vp\")"));
    }
    let vp = crate::served::Server::from_json(settings.get("vpServer").unwrap_or(&Value::Null))
        .map_err(|e| fault(format!("selectionSm's vp prior needs a vpServer: {e}")))?;
    let properties = settings.get("vpProperties").and_then(Value::as_bool).unwrap_or(true);
    let sims = value.get("sims").and_then(Value::as_u64).filter(|s| *s >= 1).ok_or_else(|| fault("selectionSm's sims is a positive count"))?;
    let cells = value.get("cells").and_then(Value::as_array).ok_or_else(|| fault("selectionSm without cells"))?;
    for (c, cell) in cells.iter().enumerate() {
        let branches = cell.as_array().filter(|b| !b.is_empty()).ok_or_else(|| fault(format!("cell {c} has no branch")))?;
        for b in branches {
            if !b["weight"].as_f64().is_some_and(|w| w.is_finite() && w > 0.0) {
                return Err(fault(format!("cell {c}: a branch's weight is a positive number")));
            }
            if b["seed"].as_u64().is_none() {
                return Err(fault(format!("cell {c}: a branch without a seed")));
            }
            if !b["position"].is_object() || crate::held::held_id(&b["position"]).is_some() {
                return Err(fault(format!("cell {c}: a branch's position is written out (not held)")));
            }
        }
    }
    Ok((Cells { base, args, settings, vp, properties, sims }, cells))
}

fn run_cells(reg: &Reg, encoder: &Encoder, value: &Value) -> Result<Value, Value> {
    let (how, cells) = cells_of(value)?;
    let started = Instant::now();
    let mut values = Vec::with_capacity(cells.len());
    let mut out = Vec::with_capacity(cells.len());
    for cell in cells {
        let branches = cell.as_array().expect("checked");
        let (mut total, mut weight) = (0.0, 0.0);
        let mut rows = Vec::with_capacity(branches.len());
        for b in branches {
            let w = b["weight"].as_f64().expect("checked");
            let pos = crate::held::position(&b["position"]);
            if &*pos.format != reg.format_id.as_str() {
                return Err(fault(format!("position is {} but the regulation is {}", pos.format, reg.format_id)));
            }
            let (v, row) = read_branch(reg, encoder, &how, &pos, b["seed"].as_u64().expect("checked"))?;
            total += w * v;
            weight += w;
            rows.push(row);
        }
        let v = total / weight;
        values.push(v);
        out.push(json!({ "value": v, "branches": rows }));
    }
    Ok(json!({ "values": values, "cells": out, "seconds": started.elapsed().as_secs_f64() }))
}

/// One branch's value (side 0's win probability) and its read's counts.
fn read_branch(reg: &Reg, encoder: &Encoder, how: &Cells, pos: &Position, seed: u64) -> Result<(f64, Value), Value> {
    if pos.ended {
        return Err(fault("a selection cell's position has ended"));
    }
    let began = Instant::now();
    // Both benches open: one exact completion a side, so both sides rank from the position.
    let exact = vec![Item { exact: true, species: Vec::new(), slots: Vec::new(), weight: 1.0, position: None, pk: Vec::new() }];
    let open = Shape { jobs: [true, true], solve: [true, true], plain: true };
    let node = node_shaped(how.base, pos, [&exact, &exact], open);
    debug_assert!(node.same);
    let views = [&node.views[0], &node.views[1]];
    let (_, kept) = crate::qmenus::vp_menus(reg, encoder, how.args.rules, how.properties, &how.vp, pos, views, node.same, how.args.widths)?;
    if kept[0].is_empty() || kept[1].is_empty() {
        return Err(fault("a selection cell's menu is empty"));
    }
    let mut start = node.asked;
    start["kind"] = json!("smStart");
    start["side"] = json!(0);
    start["menus"] = json!([codes_of(&kept[0]), codes_of(&kept[1])]);
    start["weights"] = json!([1.0]);
    start["outside"] = Value::Null;
    let mut settings = how.settings.clone();
    settings["seed"] = json!(seed);
    start["sm"] = settings;
    let root = crate::deepen::sm_decide(reg, encoder, &start, how.sims)?;
    if root.side != 0 || choices(&root.own) != choices(&kept[0]) || choices(&root.other) != choices(&kept[1]) {
        return Err(fault("selectionSm: the read's root is not side 0's over the cell's menus"));
    }
    // Side 0's prices are its win probability; the LP's value is in them up to its tolerance.
    if !root.value.is_finite() || !(-1e-6..=1.0 + 1e-6).contains(&root.value) {
        return Err(fault(format!("selectionSm: the root's value {} is not a probability", root.value)));
    }
    let v = root.value.clamp(0.0, 1.0);
    Ok((v, json!({
        "value": v,
        "m": kept[0].len(),
        "n": kept[1].len(),
        "seconds": began.elapsed().as_secs_f64(),
        "read": root.stats,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Value {
        json!({
            "kind": "selectionSm",
            "node": { "widths": [4, 4], "server": { "address": "h:1", "model": "value", "shm": "a", "bytes": 64 } },
            "sm": { "prior": "vp", "vpServer": { "address": "h:1", "model": "vpq", "shm": "b", "bytes": 64 } },
            "sims": 8,
            "cells": [[{ "weight": 1.0, "seed": 3, "position": { "format": "x" } }]],
        })
    }

    /// The request is read before any server is asked: a good one passes, and each missing or
    /// bad key is refused by name (the control: the good request is not refused).
    #[test]
    fn a_request_is_checked_before_any_read() {
        let good = request();
        let (how, cells) = cells_of(&good).map_err(|e| e.to_string()).unwrap();
        assert_eq!((how.sims, cells.len(), how.args.widths, how.properties), (8, 1, [4, 4], true));
        let refused = |edit: &dyn Fn(&mut Value), why: &str| {
            let mut bad = request();
            edit(&mut bad);
            let got = cells_of(&bad).err().unwrap_or_else(|| panic!("not refused: {why}"));
            assert!(got["fault"].as_str().unwrap().contains(why), "{got} lacks {why}");
        };
        refused(&|v| v["node"] = Value::Null, "without a node");
        refused(&|v| v["node"]["sm"] = json!({}), "carry no sm");
        refused(&|v| v["sm"] = Value::Null, "without sm");
        refused(&|v| v["sm"]["prior"] = json!("q"), "vp prior");
        refused(&|v| v["sm"]["vpServer"] = Value::Null, "needs a vpServer");
        refused(&|v| v["sims"] = json!(0), "positive count");
        refused(&|v| v["cells"] = Value::Null, "without cells");
        refused(&|v| v["cells"] = json!([[]]), "no branch");
        refused(&|v| v["cells"][0][0]["weight"] = json!(0.0), "weight");
        refused(&|v| v["cells"][0][0]["seed"] = Value::Null, "without a seed");
        refused(&|v| v["cells"][0][0]["position"] = json!({ "held": 7 }), "written out");
    }
}
