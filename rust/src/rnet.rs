//! IKA-461: reads the `.rnet` file `src/pokeuraou/rustnet.py` writes (a trained value net as
//! raw float32 and a JSON header). Layout: `RNET0001`, the header's length as a
//! little-endian u64, the header, then the tensors at the offsets the header names (from
//! the end of the header).

use serde_json::Value;
use std::collections::HashMap;

pub struct RNet {
    pub header: Value,
    /// name -> (shape, values)
    pub tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    /// The `.pt` file the net came from (its name, for `describe`).
    pub source: String,
}

pub fn read(path: &str) -> Result<RNet, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() < 16 || &bytes[..8] != b"RNET0001" {
        return Err(format!("{path} is not an .rnet file"));
    }
    let len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let data_at = 16 + len;
    if bytes.len() < data_at {
        return Err(format!("{path}: the header is cut short"));
    }
    let header: Value = serde_json::from_slice(&bytes[16..data_at]).map_err(|e| format!("{path}: {e}"))?;
    let mut tensors = HashMap::new();
    for t in header["tensors"].as_array().ok_or("the header has no tensors")? {
        let name = t["name"].as_str().ok_or("a tensor without a name")?.to_string();
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .ok_or("a tensor without a shape")?
            .iter()
            .map(|n| n.as_u64().unwrap_or(0) as usize)
            .collect();
        let offset = t["offset"].as_u64().ok_or("a tensor without an offset")? as usize;
        let count: usize = shape.iter().product();
        let from = data_at + offset;
        let raw = bytes.get(from..from + count * 4).ok_or(format!("{path}: {name} is cut short"))?;
        let values = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        tensors.insert(name, (shape, values));
    }
    let source = header["source"].as_str().unwrap_or("").to_string();
    Ok(RNet { header, tensors, source })
}

/// Header fields that shape a value net's forward pass (`rustnet.net_header`).
const VALUE_FIELDS: [&str; 12] = [
    "dims", "mon_cut", "side_cut", "field_cut", "id_lo", "n_ids", "active_feature", "mon_in", "pooled",
    "head_in", "head_layers", "vocab_fingerprint",
];

/// A file's value net: its tensors by their value-net names (a VPQ file's trunk, under "trunk.",
/// with the prefix taken off), or None for a file with no value net (a Q has no value head).
fn value_tensors(r: &RNet) -> Option<Vec<(&str, &(Vec<usize>, Vec<f32>))>> {
    let mut out: Vec<(&str, &(Vec<usize>, Vec<f32>))> = match r.header.get("kind").and_then(|k| k.as_str()) {
        None | Some("value") => r.tensors.iter().map(|(n, t)| (n.as_str(), t)).collect(),
        Some("vpq") => r.tensors.iter().filter_map(|(n, t)| n.strip_prefix("trunk.").map(|n| (n, t))).collect(),
        Some(_) => return None,
    };
    out.sort_by(|a, b| a.0.cmp(b.0));
    Some(out)
}

/// IKA-FJ: whether two files hold the same value net bit for bit (a value file and a VPQ file
/// whose trunk it was exported from, or two copies of one value file): the fields that shape the
/// forward pass and every value tensor's shape and bits. The server runs such arms on one road
/// (`infer_server`), since the same kernels on the same weights give the same answers.
pub fn same_value_net(a: &RNet, b: &RNet) -> bool {
    for key in VALUE_FIELDS {
        let (x, y) = (a.header.get(key), b.header.get(key));
        let same = match key {
            // A header written before the field reads 2 (`infer_gpu::Net::upload`).
            "head_layers" => x.and_then(|v| v.as_u64()).unwrap_or(2) == y.and_then(|v| v.as_u64()).unwrap_or(2),
            _ => x == y,
        };
        if !same {
            return false;
        }
    }
    let (Some(x), Some(y)) = (value_tensors(a), value_tensors(b)) else { return false };
    x.len() == y.len()
        && x.iter().zip(&y).all(|((na, (sa, va)), (nb, (sb, vb)))| {
            na == nb && sa == sb && va.len() == vb.len() && va.iter().zip(vb).all(|(p, q)| p.to_bits() == q.to_bits())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = b"RNET0001".to_vec();
        bytes.extend((header.len() as u64).to_le_bytes());
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        bytes
    }

    #[test]
    fn reads_tensors_at_their_offsets() {
        let header = r#"{"source":"x.pt","tensors":[{"name":"a","shape":[2,2],"offset":0},{"name":"b","shape":[1],"offset":64}]}"#;
        let mut data = vec![0u8; 68];
        for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
            data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        data[64..68].copy_from_slice(&(-0.5f32).to_le_bytes());
        let path = std::env::temp_dir().join("pokeuraou-rnet-test.rnet");
        std::fs::write(&path, file(header, &data)).unwrap();
        let net = read(path.to_str().unwrap()).unwrap();
        assert_eq!(net.source, "x.pt");
        assert_eq!(net.tensors["a"], (vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(net.tensors["b"], (vec![1], vec![-0.5]));
        std::fs::write(&path, b"nonsense and then some").unwrap();
        assert!(read(path.to_str().unwrap()).is_err());
        // A tensor that runs past the end of the file is refused, not read short.
        std::fs::write(&path, file(header, &data[..66])).unwrap();
        match read(path.to_str().unwrap()) {
            Err(e) => assert!(e.contains("cut short"), "{e}"),
            Ok(_) => panic!("a tensor past the end of the file was read"),
        }
    }

    fn net(kind: Option<&str>, prefix: &str, head_layers: Option<u64>, w: f32) -> RNet {
        let mut header = serde_json::json!({
            "dims": {"mon": 8}, "mon_cut": 1, "side_cut": 2, "field_cut": 3, "id_lo": 4, "n_ids": 2,
            "active_feature": 5, "mon_in": 6, "pooled": 7, "head_in": 9, "vocab_fingerprint": "f",
        });
        if let Some(k) = kind {
            header["kind"] = k.into();
        }
        if let Some(h) = head_layers {
            header["head_layers"] = h.into();
        }
        let mut tensors = HashMap::new();
        tensors.insert(format!("{prefix}head.0.weight"), (vec![2], vec![w, -0.0]));
        tensors.insert(format!("{prefix}mon_mlp.0.weight"), (vec![1, 2], vec![1.0, 2.0]));
        if kind == Some("vpq") {
            tensors.insert("policy_head.0.weight".into(), (vec![1], vec![9.0]));
        }
        RNet { header, tensors, source: String::new() }
    }

    #[test]
    fn a_value_file_is_the_vpq_trunk_it_came_from_and_nothing_else() {
        let value = net(None, "", None, 0.5);
        let vpq = net(Some("vpq"), "trunk.", Some(2), 0.5);
        assert!(same_value_net(&value, &vpq) && same_value_net(&vpq, &value));
        assert!(same_value_net(&value, &net(None, "", Some(2), 0.5)), "a missing head_layers reads 2");
        // Controls that must fail: one weight one ULP off, a field that differs, another depth, a
        // -0.0 against a +0.0, and a Q (no value head).
        let ulp = f32::from_bits(0.5f32.to_bits() + 1);
        assert!(!same_value_net(&value, &net(Some("vpq"), "trunk.", None, ulp)));
        let mut other = net(Some("vpq"), "trunk.", None, 0.5);
        other.header["side_cut"] = 99.into();
        assert!(!same_value_net(&value, &other));
        assert!(!same_value_net(&value, &net(Some("vpq"), "trunk.", Some(3), 0.5)));
        let mut signed = net(None, "", None, 0.5);
        signed.tensors.get_mut("head.0.weight").unwrap().1[1] = 0.0;
        assert!(!same_value_net(&value, &signed));
        assert!(!same_value_net(&value, &net(Some("q"), "trunk.", None, 0.5)));
        // A VPQ file's trunk without the value file's tensor names is not the same net.
        let mut short = net(Some("vpq"), "trunk.", None, 0.5);
        short.tensors.remove("trunk.mon_mlp.0.weight");
        assert!(!same_value_net(&value, &short));
    }
}
