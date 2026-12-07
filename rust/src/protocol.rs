//! The node's wire contract (Phase E-3a): the protocol version it answers a handshake with,
//! and the one structured envelope every error reply carries.
//!
//! An error reply is `{"err": {"class", "msg", ...}}` where `class` is one of
//! `protocol` (a malformed or unknown request), `refused` (a rule the port does not model),
//! `fault` (the port could not answer), `server` (the inference server failed), `tooBig`
//! (a request past a size cap) or `invalid` (a request input the port rejects). Optional
//! fields ride only when they mean something: `cells` (a refusal's `[i, j, why]` list),
//! `oom` and `capGb` (a server's CUDA OOM), `unknownKind` (a kind this binary lacks).
//!
//! The commands still build their replies with the old top-level keys (`error`, `refused`,
//! `fault`, `serverError`, `tooBig`, `invalid`), because Rust callers read those in-process
//! (`deepen::failed`, `playgame`, `worker`) and Python readers outside `engine_client`
//! (`beliefnode.py`, `rootmenus.py`, `selection.py`, `replacenode.py`, `qhead.py`,
//! `tools/diff_turn.py`) still read them off the wire. `envelope` adds `err` at the one
//! place a reply leaves the process, so every error reply carries it.
//!
//! A partial answer is not an error: a fill's `refused` list beside its payoffs, an `lp`
//! game's `invalid` inside `answers`, are payload and get no envelope.

use serde_json::{json, Map, Value};

/// The version `handshake` answers. Python (`engine_client.PROTOCOL_VERSION`) refuses a
/// binary that answers less. 2: the `err` envelope and the handshake itself.
pub const PROTOCOL_VERSION: u64 = 2;

/// The handshake's reply.
pub fn handshake() -> Value {
    json!({ "kind": "handshake", "protocolVersion": PROTOCOL_VERSION })
}

/// The message of a legacy key's value: a string as itself, anything else as its JSON.
fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Adds the `err` envelope to `reply` when it is an error reply; leaves it alone otherwise
/// (and when it already has one).
pub fn envelope(reply: &mut Value) {
    let Some(map) = reply.as_object_mut() else { return };
    if map.contains_key("err") {
        return;
    }
    let mut err = Map::new();
    if let Some(error) = map.get("error") {
        err.insert("class".into(), json!("protocol"));
        err.insert("msg".into(), json!(text(error)));
        if map.get("unknownKind").and_then(Value::as_bool) == Some(true) {
            err.insert("unknownKind".into(), json!(true));
        }
    } else if let Some(Value::String(reason)) = map.get("refused") {
        err.insert("class".into(), json!("refused"));
        err.insert("msg".into(), json!(reason));
    } else if let Some(fault) = map.get("fault") {
        err.insert("class".into(), json!("fault"));
        err.insert("msg".into(), json!(text(fault)));
    } else if let Some(error) = map.get("serverError") {
        err.insert("class".into(), json!("server"));
        err.insert("msg".into(), json!(text(error)));
        if let Some(oom) = map.get("oom").filter(|v| !v.is_null()) {
            err.insert("oom".into(), oom.clone());
        }
        if let Some(cap) = map.get("capGb").filter(|v| !v.is_null()) {
            err.insert("capGb".into(), cap.clone());
        }
    } else if let Some(text_) = map.get("tooBig") {
        err.insert("class".into(), json!("tooBig"));
        err.insert("msg".into(), json!(text(text_)));
    } else if let Some(invalid) = map.get("invalid") {
        err.insert("class".into(), json!("invalid"));
        err.insert("msg".into(), json!(text(invalid)));
    } else {
        return;
    }
    map.insert("err".into(), Value::Object(err));
}

/// A whole request refused cell by cell (`beliefNode`): the legacy `refused` list and the
/// envelope with the cells, `extra`'s keys beside them.
pub fn refused_cells(cells: &Value, extra: Value) -> Value {
    let count = cells.as_array().map_or(0, Vec::len);
    let mut reply = match extra {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    reply.insert("refused".into(), cells.clone());
    reply.insert(
        "err".into(),
        json!({
            "class": "refused",
            "msg": format!("the port refused {count} cell(s): {cells}"),
            "cells": cells,
        }),
    );
    Value::Object(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enveloped(mut reply: Value) -> Value {
        envelope(&mut reply);
        reply
    }

    #[test]
    fn each_legacy_key_gets_its_class() {
        let cases = [
            (json!({ "error": "bad line" }), "protocol", "bad line"),
            (json!({ "refused": "ability: iceface" }), "refused", "ability: iceface"),
            (json!({ "fault": "no tree" }), "fault", "no tree"),
            (json!({ "serverError": "cuda", "oom": true, "capGb": 12.0 }), "server", "cuda"),
            (json!({ "tooBig": "past the cap" }), "tooBig", "past the cap"),
            (json!({ "invalid": "a bad view" }), "invalid", "a bad view"),
        ];
        for (reply, class, msg) in cases {
            let got = enveloped(reply.clone());
            assert_eq!(got["err"]["class"], class, "{got}");
            assert_eq!(got["err"]["msg"], msg, "{got}");
            // The legacy keys stay for the readers that still take them.
            for (key, value) in reply.as_object().unwrap() {
                assert_eq!(&got[key], value, "{got}");
            }
        }
        let server = enveloped(json!({ "serverError": "cuda", "oom": true, "capGb": 12.0 }));
        assert_eq!(server["err"]["oom"], true);
        assert_eq!(server["err"]["capGb"], 12.0);
        let plain = enveloped(json!({ "serverError": "cuda" }));
        assert!(plain["err"].get("oom").is_none() && plain["err"].get("capGb").is_none(), "{plain}");
        let unknown = enveloped(json!({ "error": "unknown request kind \"x\"", "unknownKind": true }));
        assert_eq!(unknown["err"]["unknownKind"], true);
    }

    #[test]
    fn a_payload_is_left_alone() {
        // A fill's per-cell refusals are payload, as is an empty list.
        for reply in [
            json!({ "payoffs": [[0.5]], "refused": [[0, 1, "why"]] }),
            json!({ "payoffs": [[0.5]], "refused": [] }),
            json!({ "kind": "many", "answers": [{ "fault": "x" }] }),
            json!({ "answers": [{ "invalid": "x" }] }),
            json!([1, 2]),
        ] {
            assert_eq!(enveloped(reply.clone()), reply);
        }
    }

    #[test]
    fn an_envelope_is_not_rewritten() {
        let reply = json!({ "fault": "x", "err": { "class": "refused", "msg": "y" } });
        assert_eq!(enveloped(reply.clone()), reply);
    }

    #[test]
    fn cells_ride_in_the_envelope() {
        let cells = json!([[0, 1, "ability: iceface"]]);
        let got = refused_cells(&cells, json!({ "fills": [] }));
        assert_eq!(got["refused"], cells);
        assert_eq!(got["fills"], json!([]));
        assert_eq!(got["err"]["class"], "refused");
        assert_eq!(got["err"]["cells"], cells);
        assert!(got["err"]["msg"].as_str().unwrap().contains("iceface"));
    }

    #[test]
    fn the_handshake_names_the_version() {
        assert_eq!(handshake()["protocolVersion"], PROTOCOL_VERSION);
        assert!(PROTOCOL_VERSION >= 2);
    }
}
