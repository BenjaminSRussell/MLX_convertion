//! Post-convert weight optimization (port of `scripts/optimize.py`): drop training-only tensors,
//! tie byte-identical duplicates, optional f32 -> f16 cast.

use crate::npy::{get, read_npz, write_npz, Array, Data, Weights};
use crate::pyjson::{dumps, Opts};
use anyhow::Result;
use half::f16;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;

pub const TRAINING_ONLY_TOKENS: [&str; 5] =
    ["optimizer", "ema_", "_ema", "num_batches_tracked", "grad_"];
pub const TIED_KEY: &str = "__tied__";

/// sha256 over dtype name + shape repr + raw bytes (same recipe as the Python `_digest`).
pub fn digest(a: &Array) -> String {
    let mut h = Sha256::new();
    h.update(a.dtype_name().as_bytes());
    h.update(a.shape_repr().as_bytes());
    h.update(a.bytes());
    format!("{:x}", h.finalize())
}

pub struct Report {
    pub dropped: Vec<String>,
    pub tied: Vec<(String, String)>,
    pub fp16: bool,
    pub tensors_in: usize,
    pub tensors_out: usize,
}

pub fn optimize_weights(w: &Weights, fp16: bool) -> (Weights, Report) {
    let mut names: Vec<&String> = w.iter().map(|(k, _)| k).collect();
    names.sort();
    let (mut dropped, mut tied) = (Vec::new(), Vec::new());
    let mut seen: HashMap<String, String> = HashMap::new();
    let mut out: Weights = Vec::new();
    for name in names {
        let mut arr = get(w, name).expect("name came from w").clone();
        let l = name.to_lowercase();
        if TRAINING_ONLY_TOKENS.iter().any(|t| l.contains(t)) {
            dropped.push(name.clone());
            continue;
        }
        if fp16 {
            if let Data::F32(v) = &arr.data {
                arr = Array {
                    shape: arr.shape.clone(),
                    data: Data::F16(v.iter().map(|x| f16::from_f32(*x)).collect()),
                };
            }
        }
        let d = digest(&arr);
        if let Some(src) = seen.get(&d) {
            tied.push((name.clone(), src.clone()));
            continue;
        }
        seen.insert(d, name.clone());
        out.push((name.clone(), arr));
    }
    let tensors_out = out.len();
    if !tied.is_empty() {
        out.push((
            TIED_KEY.into(),
            Array {
                shape: vec![],
                data: Data::Str(tied_json(&tied)),
            },
        ));
    }
    let report = Report {
        dropped,
        tied,
        fp16,
        tensors_in: w.len(),
        tensors_out,
    };
    (out, report)
}

fn tied_json(tied: &[(String, String)]) -> String {
    let m: Map<String, Value> = tied
        .iter()
        .map(|(a, s)| (a.clone(), Value::String(s.clone())))
        .collect();
    dumps(
        &Value::Object(m),
        Opts {
            indent: None,
            sort_keys: false,
            ensure_ascii: true,
        },
    )
}

pub fn restore_ties(w: &Weights) -> Result<Weights> {
    let mut out: Weights = w.iter().filter(|(k, _)| k != TIED_KEY).cloned().collect();
    if let Some(Array {
        data: Data::Str(s), ..
    }) = get(w, TIED_KEY)
    {
        let m: Map<String, Value> = serde_json::from_str(s)?;
        for (alias, source) in m {
            let src = source.as_str().unwrap_or_default();
            let a = get(&out, src)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("tied source {src} missing"))?;
            out.push((alias, a));
        }
    }
    Ok(out)
}

pub fn report_json(r: &Report, input_bytes: u64, output_bytes: u64) -> Value {
    let tied: Map<String, Value> = r.tied.iter().map(|(a, s)| (a.clone(), json!(s))).collect();
    json!({
        "dropped": r.dropped, "tied": tied, "fp16": r.fp16,
        "tensors_in": r.tensors_in, "tensors_out": r.tensors_out,
        "input_bytes": input_bytes, "output_bytes": output_bytes,
    })
}

pub fn optimize_npz(src: &Path, dst: &Path, fp16: bool) -> Result<Value> {
    let w = read_npz(src)?;
    let (o, rep) = optimize_weights(&w, fp16);
    let written = write_npz(dst, &o)?;
    Ok(report_json(
        &rep,
        std::fs::metadata(src)?.len(),
        std::fs::metadata(written)?.len(),
    ))
}
