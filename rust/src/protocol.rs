//! The node's wire contract: the protocol version it answers a handshake with, and the one
//! structured envelope every error reply carries.
//!
//! An error reply is `{"err": {"class", "msg", ...}}` where `class` is one of
//! `protocol` (a malformed or unknown request), `refused` (a rule the port does not model),
//! `fault` (the port could not answer), `server` (the inference server failed), `tooBig`
//! (a request past a size cap) or `invalid` (a request input the port rejects). Optional
//! fields ride only when they mean something: `cells` (a refusal's `[i, j, why]` list),
//! `oom` and `capGb` (a server's CUDA OOM), `broken` (a server that broke rather than
//! refused), `unknownKind` (a kind this binary lacks).
//!
//! The commands still build their replies in-process with the old top-level keys (`error`,
//! `refused`, `fault`, `serverError`, `tooBig`, `invalid`); in-process readers take them
//! through `error_of` / `refused_cells_of`, which read the envelope first and the old keys
//! after. `envelope` turns them into `err` at the one place a reply leaves the process and
//! (protocol 3) drops the old keys, so the wire carries the envelope alone.
//!
//! A partial answer is not an error: a fill's `refused` list beside its payoffs, an `lp`
//! game's `invalid` inside `answers`, a count named `refused`, are payload and get no envelope.

use serde_json::{json, Map, Value};

/// The version `handshake` answers. Python (`engine_client.PROTOCOL_VERSION`) refuses a
/// binary that answers less. 2: the `err` envelope and the handshake itself. 3: the legacy
/// top-level error keys are no longer on the wire beside `err`.
pub const PROTOCOL_VERSION: u64 = 3;

/// The handshake's reply.
pub fn handshake() -> Value {
    json!({ "kind": "handshake", "protocolVersion": PROTOCOL_VERSION })
}

/// Each legacy error key and the class it maps to, in the order a reply is read.
/// `refused` counts only as a string (a list is a fill's payload, a number a count).
const LEGACY_CLASSES: [(&str, &str); 6] = [
    ("error", "protocol"),
    ("refused", "refused"),
    ("fault", "fault"),
    ("serverError", "server"),
    ("tooBig", "tooBig"),
    ("invalid", "invalid"),
];

/// The keys an error reply's legacy form carries beside its message; dropped from an error
/// reply on the wire once the envelope holds what they said. `refused` is handled apart.
const LEGACY_KEYS: [&str; 9] =
    ["error", "fault", "serverError", "tooBig", "invalid", "unknownKind", "oom", "capGb", "broken"];

/// The message of a legacy key's value: a string as itself, anything else as its JSON.
fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The class and message of an error reply, or None for an answer. The envelope (`err`) is
/// read first; without one, the legacy top-level keys (an in-process reply, or a pre-v3
/// binary's through `candidate_exe`). A legacy value that is not a string has an empty
/// message (`text` of it is what `envelope` would carry).
pub(crate) fn error_of(reply: &Value) -> Option<(&str, &str)> {
    let map = reply.as_object()?;
    if let Some(err) = map.get("err") {
        let Some(err) = err.as_object() else {
            return Some(("protocol", "a malformed error envelope"));
        };
        let class = err.get("class").and_then(Value::as_str).unwrap_or("protocol");
        let msg = err.get("msg").and_then(Value::as_str).unwrap_or("");
        return Some((class, msg));
    }
    for (key, class) in LEGACY_CLASSES {
        match map.get(key) {
            None => {}
            Some(Value::String(msg)) => return Some((class, msg)),
            Some(_) if key == "refused" => {}
            Some(_) => return Some((class, "")),
        }
    }
    None
}

/// A whole request's cell-by-cell refusal (`beliefNode`): the envelope's `cells` when its
/// class is `refused`, else a legacy non-empty `refused` list on a reply without an envelope.
/// An empty list (a fill with nothing refused) is None.
pub(crate) fn refused_cells_of(reply: &Value) -> Option<&Vec<Value>> {
    let map = reply.as_object()?;
    if let Some(err) = map.get("err") {
        if err["class"].as_str() != Some("refused") {
            return None;
        }
        return err.get("cells").and_then(Value::as_array).filter(|c| !c.is_empty());
    }
    map.get("refused").and_then(Value::as_array).filter(|c| !c.is_empty())
}

/// Turns an error reply into its `err` envelope and drops the legacy keys it carried;
/// leaves an answer alone. A reply that already has an envelope keeps it (and loses any
/// legacy key beside it).
pub fn envelope(reply: &mut Value) {
    let Some(map) = reply.as_object_mut() else { return };
    if !map.contains_key("err") {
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
            for key in ["oom", "capGb", "broken"] {
                if let Some(value) = map.get(key).filter(|v| !v.is_null()) {
                    err.insert(key.into(), value.clone());
                }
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
    // An error reply from here on: the envelope says what the legacy keys said.
    for key in LEGACY_KEYS {
        map.remove(key);
    }
    let cell_refusal = map["err"]["class"].as_str() == Some("refused") && map["err"].get("cells").is_some();
    match map.get("refused") {
        Some(Value::String(_)) => {
            map.remove("refused");
        }
        Some(Value::Array(_)) if cell_refusal => {
            map.remove("refused");
        }
        _ => {}
    }
}

/// A whole request refused cell by cell (`beliefNode`): the envelope with the cells,
/// `extra`'s keys (`fills`, which Python books before it raises) beside it.
pub fn refused_cells(cells: &Value, extra: Value) -> Value {
    let count = cells.as_array().map_or(0, Vec::len);
    let mut reply = match extra {
        Value::Object(map) => map,
        _ => Map::new(),
    };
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
    fn each_legacy_key_gets_its_class_and_leaves_the_wire() {
        let cases = [
            (json!({ "error": "bad line", "unknownKind": true }), "protocol", "bad line"),
            (json!({ "refused": "ability: iceface" }), "refused", "ability: iceface"),
            (json!({ "fault": "no tree" }), "fault", "no tree"),
            (json!({ "serverError": "cuda", "oom": true, "capGb": 12.0 }), "server", "cuda"),
            (json!({ "serverError": "gone", "broken": true }), "server", "gone"),
            (json!({ "tooBig": "past the cap" }), "tooBig", "past the cap"),
            (json!({ "invalid": "a bad view" }), "invalid", "a bad view"),
        ];
        for (reply, class, msg) in cases {
            // The in-process reader reads the legacy form and the wire form alike.
            assert_eq!(error_of(&reply), Some((class, msg)), "{reply}");
            let got = enveloped(reply.clone());
            assert_eq!(got["err"]["class"], class, "{got}");
            assert_eq!(got["err"]["msg"], msg, "{got}");
            assert_eq!(error_of(&got), Some((class, msg)), "{got}");
            // Protocol 3: the envelope alone.
            assert_eq!(got.as_object().unwrap().keys().collect::<Vec<_>>(), vec!["err"], "{got}");
        }
        let server = enveloped(json!({ "serverError": "cuda", "oom": true, "capGb": 12.0 }));
        assert_eq!(server["err"]["oom"], true);
        assert_eq!(server["err"]["capGb"], 12.0);
        let broken = enveloped(json!({ "serverError": "gone", "broken": true }));
        assert_eq!(broken["err"]["broken"], true);
        let plain = enveloped(json!({ "serverError": "cuda", "oom": null }));
        assert!(plain["err"].get("oom").is_none() && plain["err"].get("capGb").is_none(), "{plain}");
        let unknown = enveloped(json!({ "error": "unknown request kind \"x\"", "unknownKind": true }));
        assert_eq!(unknown["err"]["unknownKind"], true);
    }

    #[test]
    fn metadata_beside_an_error_stays() {
        let got = enveloped(json!({ "fault": "no tree", "timings": { "us": 3 }, "lps": 2 }));
        assert_eq!(got, json!({ "err": { "class": "fault", "msg": "no tree" }, "timings": { "us": 3 }, "lps": 2 }));
    }

    #[test]
    fn a_payload_is_left_alone() {
        // A fill's per-cell refusals are payload, as is an empty list, a count, a game's error.
        for reply in [
            json!({ "payoffs": [[0.5]], "refused": [[0, 1, "why"]] }),
            json!({ "payoffs": [[0.5]], "refused": [] }),
            json!({ "expanded": 4, "refused": 2 }),
            json!({ "kind": "many", "answers": [{ "fault": "x" }] }),
            json!({ "answers": [{ "invalid": "x" }] }),
            json!([1, 2]),
        ] {
            assert_eq!(enveloped(reply.clone()), reply);
            assert_eq!(error_of(&reply), None, "{reply}");
        }
        // A fill's list is not a request's refusal unless an envelope says so...
        assert_eq!(refused_cells_of(&json!({ "payoffs": [], "refused": [] })), None);
        // ...but a non-empty legacy list (an in-process `beliefNode`) is.
        let legacy = json!({ "refused": [[0, 1, "why"]] });
        assert_eq!(refused_cells_of(&legacy), Some(&vec![json!([0, 1, "why"])]));
    }

    #[test]
    fn an_envelope_is_kept_and_its_legacy_keys_dropped() {
        let reply = json!({ "fault": "x", "fills": [], "err": { "class": "refused", "msg": "y" } });
        assert_eq!(enveloped(reply), json!({ "fills": [], "err": { "class": "refused", "msg": "y" } }));
        assert_eq!(error_of(&json!({ "err": { "class": "fault", "msg": "m" } })), Some(("fault", "m")));
        assert_eq!(error_of(&json!({ "err": "what" })), Some(("protocol", "a malformed error envelope")));
    }

    #[test]
    fn cells_ride_in_the_envelope() {
        let cells = json!([[0, 1, "ability: iceface"]]);
        let got = refused_cells(&cells, json!({ "fills": [] }));
        assert!(got.get("refused").is_none(), "{got}");
        assert_eq!(got["fills"], json!([]));
        assert_eq!(got["err"]["class"], "refused");
        assert_eq!(got["err"]["cells"], cells);
        assert!(got["err"]["msg"].as_str().unwrap().contains("iceface"));
        assert_eq!(refused_cells_of(&got), cells.as_array());
        assert_eq!(error_of(&got).map(|(c, _)| c), Some("refused"));
        // The wire keeps it as it is.
        assert_eq!(enveloped(got.clone()), got);
        // A cell refusal that also carried the old list loses the list on the wire.
        let mut old = got.clone();
        old["refused"] = cells.clone();
        assert_eq!(enveloped(old), got);
        // Another class's envelope has no cells to give.
        assert_eq!(refused_cells_of(&json!({ "err": { "class": "fault", "msg": "x" }, "refused": [[0, 0, "x"]] })), None);
    }

    #[test]
    fn the_handshake_names_the_version() {
        assert_eq!(handshake()["protocolVersion"], PROTOCOL_VERSION);
        assert_eq!(PROTOCOL_VERSION, 3);
    }
}
