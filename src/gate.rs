//! Quality gates: layer / task / parity / performance (port of `verification/*`).
//!
//! Differences from the Python original, all deliberate and covered by tests:
//! * a gate with data but **zero checked items** (no overlapping layers, no recognised perf keys)
//!   fails instead of passing vacuously (`all([])` was `True`);
//! * the KS p-value uses the asymptotic Smirnov series (no scipy); the statistic itself is exact;
//! * the layer gate dequantizes a real quantized `.npz` instead of taking pre-built scale arrays.

use crate::npy::{get, read_npz, Weights};
use crate::quant::dequantize_weights;
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const ALL_GATES: [&str; 4] = ["layer", "task", "parity", "performance"];

#[derive(Debug, Clone)]
pub struct GateResult {
    pub model_name: String,
    pub passed: bool,
    /// insertion-ordered like the Python dict
    pub gates_passed: Vec<(String, bool)>,
    pub summary: Value,
    pub details: Value,
}

// ---------------------------------------------------------------- stats helpers

pub fn accuracy(truth: &[String], pred: &[String]) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    truth.iter().zip(pred).filter(|(a, b)| a == b).count() as f64 / truth.len() as f64
}

/// sklearn `precision/recall/f1_score(average="macro", zero_division=0)`.
pub fn macro_prf(truth: &[String], pred: &[String]) -> (f64, f64, f64) {
    let mut labels: Vec<&String> = truth.iter().chain(pred.iter()).collect();
    labels.sort();
    labels.dedup();
    if labels.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let (mut ps, mut rs, mut fs) = (0.0, 0.0, 0.0);
    for l in &labels {
        let tp = truth
            .iter()
            .zip(pred)
            .filter(|(t, p)| t == l && p == l)
            .count() as f64;
        let pp = pred.iter().filter(|p| p == l).count() as f64;
        let tt = truth.iter().filter(|t| t == l).count() as f64;
        let p = if pp > 0.0 { tp / pp } else { 0.0 };
        let r = if tt > 0.0 { tp / tt } else { 0.0 };
        let f = if p + r > 0.0 {
            2.0 * p * r / (p + r)
        } else {
            0.0
        };
        ps += p;
        rs += r;
        fs += f;
    }
    let n = labels.len() as f64;
    (ps / n, rs / n, fs / n)
}

fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|a, b| v[*a].total_cmp(&v[*b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    if a.len() < 2 {
        return f64::NAN;
    }
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    if saa == 0.0 || sbb == 0.0 {
        return f64::NAN;
    }
    (sab / (saa.sqrt() * sbb.sqrt())).clamp(-1.0, 1.0)
}

pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&ranks(a), &ranks(b))
}

/// Two-sample Kolmogorov-Smirnov: exact statistic, asymptotic two-sided p-value.
pub fn ks_2samp(a: &[f64], b: &[f64]) -> (f64, f64) {
    if a.is_empty() || b.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let (mut x, mut y) = (a.to_vec(), b.to_vec());
    x.sort_by(f64::total_cmp);
    y.sort_by(f64::total_cmp);
    let (n, m) = (x.len() as f64, y.len() as f64);
    let (mut i, mut j, mut d) = (0usize, 0usize, 0.0f64);
    while i < x.len() && j < y.len() {
        let v = x[i].min(y[j]);
        while i < x.len() && x[i] <= v {
            i += 1;
        }
        while j < y.len() && y[j] <= v {
            j += 1;
        }
        d = d.max((i as f64 / n - j as f64 / m).abs());
    }
    let en = (n * m / (n + m)).sqrt();
    let lambda = (en + 0.12 + 0.11 / en) * d;
    if lambda < 1e-9 {
        return (d, 1.0);
    }
    let mut p = 0.0;
    for k in 1..=100 {
        let term = (-2.0 * (k as f64).powi(2) * lambda * lambda).exp();
        p += if k % 2 == 1 { term } else { -term };
        if term < 1e-16 {
            break;
        }
    }
    (d, (2.0 * p).clamp(0.0, 1.0))
}

// ---------------------------------------------------------------- JSON input helpers

fn strings(v: &Value, key: &str) -> Result<Vec<String>> {
    Ok(v.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("task_data.{key} must be an array"))?
        .iter()
        .map(|x| {
            x.as_str()
                .map(str::to_string)
                .unwrap_or_else(|| x.to_string())
        })
        .collect())
}

fn nested_strings(v: &Value, key: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for sent in v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("task_data.{key} must be an array"))?
    {
        for t in sent
            .as_array()
            .ok_or_else(|| anyhow!("task_data.{key} must be an array of arrays"))?
        {
            out.push(
                t.as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| t.to_string()),
            );
        }
    }
    Ok(out)
}

fn numbers(v: &Value, key: &str) -> Result<Vec<f64>> {
    v.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("{key} must be an array"))?
        .iter()
        .map(|x| x.as_f64().ok_or_else(|| anyhow!("{key} must hold numbers")))
        .collect()
}

/// Flatten a nested JSON array of numbers, returning (shape, values).
pub fn nested_numbers(v: &Value) -> Result<(Vec<usize>, Vec<f64>)> {
    fn rec(v: &Value, depth: usize, shape: &mut Vec<usize>, out: &mut Vec<f64>) -> Result<()> {
        match v {
            Value::Number(n) => {
                out.push(n.as_f64().ok_or_else(|| anyhow!("bad number"))?);
                Ok(())
            }
            Value::Array(a) => {
                if shape.len() <= depth {
                    shape.push(a.len());
                } else if shape[depth] != a.len() {
                    bail!("ragged array");
                }
                let nested = a.iter().filter(|x| x.is_array()).count();
                if nested != 0 && nested != a.len() {
                    bail!("ragged array (numbers mixed with sub-arrays)");
                }
                a.iter().try_for_each(|x| rec(x, depth + 1, shape, out))
            }
            _ => bail!("array must hold numbers"),
        }
    }
    let (mut shape, mut out) = (vec![], vec![]);
    rec(v, 0, &mut shape, &mut out)?;
    Ok((shape, out))
}

fn num(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

// ---------------------------------------------------------------- verifiers

/// Layer gate: dequantize `quantized` and compare each quantized tensor with `original`.
pub fn verify_layers(
    original: &Weights,
    quantized: &Weights,
    bits: u32,
    threshold: f64,
) -> Result<Vec<Value>> {
    let restored = dequantize_weights(quantized, bits)?;
    let mut out = Vec::new();
    for (name, orig) in original {
        if !quantized.iter().any(|(k, _)| k == &format!("{name}__q")) {
            continue;
        }
        let o = orig.to_f32()?;
        let r = get(&restored, name)
            .ok_or_else(|| anyhow!("no restored {name}"))?
            .to_f32()?;
        // numpy raises on the shape mismatch; zip would compare only a prefix.
        if o.len() != r.len() {
            bail!(
                "layer {name}: restored has {} elements, original has {}",
                r.len(),
                o.len()
            );
        }
        let n = o.len().max(1) as f64;
        let err = |a: &f32, b: &f32| (*a as f64 - *b as f64).abs();
        // np.max propagates NaN (f64::max would skip it and let a NaN layer pass)
        let nan_max = |m: f64, x: f64| {
            if m.is_nan() || x.is_nan() {
                f64::NAN
            } else {
                m.max(x)
            }
        };
        let max_err = o.iter().zip(&r).map(|(a, b)| err(a, b)).fold(0.0, nan_max);
        let mse = o
            .iter()
            .zip(&r)
            .map(|(a, b)| err(a, b).powi(2))
            .sum::<f64>()
            / n;
        let mae = o.iter().zip(&r).map(|(a, b)| err(a, b)).sum::<f64>() / n;
        let range = o.iter().map(|a| (*a as f64).abs()).fold(0.0, nan_max);
        // A NaN in the original made Python's `range > 0` False and `rel` 0.0 (a vacuous pass);
        // fail it instead: a quality gate must not pass a tensor it cannot measure.
        let rel = if range.is_nan() {
            f64::NAN
        } else if range > 0.0 {
            max_err / range
        } else {
            0.0
        };
        out.push(
            json!({"layer": name, "passed": rel <= threshold, "mse": mse, "mae": mae,
                        "max_error": max_err, "relative_error": rel, "threshold": threshold}),
        );
    }
    Ok(out)
}

pub fn verify_parity(reference: &Value, candidate: &Value, tolerance: f64) -> Result<Value> {
    let (s1, a) = nested_numbers(reference)?;
    let (s2, b) = nested_numbers(candidate)?;
    if s1 != s2 {
        return Ok(
            json!({"test": "output_parity", "passed": false, "cosine_similarity": 0.0,
                         "ks_pvalue": 0.0, "max_difference": "inf", "tolerance": tolerance, "error": "Shape mismatch"}),
        );
    }
    let dot: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    let (na, nb) = (
        a.iter().map(|x| x * x).sum::<f64>().sqrt(),
        b.iter().map(|x| x * x).sum::<f64>().sqrt(),
    );
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na * nb)
    } else {
        0.0
    };
    let max_diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    let (ks, p) = ks_2samp(&a, &b);
    let passed = cos > 0.99 && max_diff < tolerance && p > 0.01;
    Ok(
        json!({"test": "output_parity", "passed": passed, "cosine_similarity": cos, "ks_statistic": ks,
              "ks_pvalue": p, "max_difference": max_diff, "tolerance": tolerance}),
    )
}

struct TaskOut<'a> {
    task: &'a str,
    model: &'a str,
    dataset: &'a str,
    passed: bool,
    primary: &'a str,
    value: f64,
    baseline: f64,
    threshold: f64,
    metrics: Value,
}

impl TaskOut<'_> {
    fn json(self) -> Value {
        json!({"task_type": self.task, "model_name": self.model, "dataset_name": self.dataset, "passed": self.passed,
               "primary_metric": self.primary, "primary_metric_value": self.value, "baseline_value": self.baseline,
               "threshold": self.threshold, "metrics": self.metrics})
    }
}

/// Returns `Ok(None)` for an unknown task type.
pub fn verify_task(model: &str, t: &Value) -> Result<Option<Value>> {
    let kind = t
        .get("task_type")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("task_data.task_type is required"))?;
    let dataset = t
        .get("dataset_name")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let out = match kind {
        "nli" | "text_classification" => {
            let (truth, base, conv) = (
                strings(t, "ground_truth")?,
                strings(t, "baseline_predictions")?,
                strings(t, "converted_predictions")?,
            );
            let max_drop = num(
                t,
                "max_accuracy_drop",
                if kind == "nli" { 0.01 } else { 0.015 },
            );
            let (ba, ca) = (accuracy(&truth, &base), accuracy(&truth, &conv));
            let drop = ba - ca;
            let (cp, cr, cf) = macro_prf(&truth, &conv);
            let (_, _, bf) = macro_prf(&truth, &base);
            let metrics = if kind == "nli" {
                json!({"baseline_accuracy": ba, "converted_accuracy": ca, "accuracy_drop": drop, "accuracy_drop_pct": drop * 100.0,
                       "baseline_f1": bf, "converted_f1": cf, "precision": cp, "recall": cr})
            } else {
                json!({"baseline_accuracy": ba, "converted_accuracy": ca, "accuracy_drop": drop, "accuracy_drop_pct": drop * 100.0,
                       "f1": cf, "precision": cp, "recall": cr})
            };
            TaskOut {
                task: kind,
                model,
                dataset,
                passed: drop <= max_drop,
                primary: "accuracy",
                value: ca,
                baseline: ba,
                threshold: max_drop,
                metrics,
            }
        }
        "embedding" => {
            let (base, conv, truth) = (
                numbers(t, "baseline_scores")?,
                numbers(t, "converted_scores")?,
                numbers(t, "ground_truth_scores")?,
            );
            if base.len() != conv.len() || conv.len() != truth.len() {
                bail!("baseline_scores, converted_scores, and ground_truth_scores must have equal length");
            }
            let max_drop = t
                .get("max_spearman_drop")
                .and_then(Value::as_f64)
                .unwrap_or_else(|| num(t, "max_accuracy_drop", 0.01));
            let min_sp = num(t, "min_spearman", 0.0);
            let (bs, cs) = (spearman(&base, &truth), spearman(&conv, &truth));
            let drop = bs - cs;
            let mut passed = drop <= max_drop;
            if min_sp > 0.0 {
                passed = passed && cs >= min_sp;
            }
            let metrics = json!({"baseline_spearman": bs, "converted_spearman": cs, "spearman_drop": drop,
                                 "baseline_pearson": pearson(&base, &truth), "converted_pearson": pearson(&conv, &truth),
                                 "score_correlation": pearson(&base, &conv)});
            TaskOut {
                task: kind,
                model,
                dataset,
                passed,
                primary: "spearman_drop",
                value: drop,
                baseline: bs,
                threshold: max_drop,
                metrics,
            }
        }
        "ner" => {
            let (truth, base, conv) = (
                nested_strings(t, "ground_truth")?,
                nested_strings(t, "baseline_predictions")?,
                nested_strings(t, "converted_predictions")?,
            );
            let max_drop = num(t, "max_f1_drop", 0.02);
            let (_, _, bf) = macro_prf(&truth, &base);
            let (cp, cr, cf) = macro_prf(&truth, &conv);
            let drop = bf - cf;
            let metrics = json!({"baseline_f1": bf, "converted_f1": cf, "f1_drop": drop, "f1_drop_pct": drop * 100.0,
                                 "precision": cp, "recall": cr, "token_accuracy": accuracy(&truth, &conv)});
            TaskOut {
                task: kind,
                model,
                dataset,
                passed: drop <= max_drop,
                primary: "f1",
                value: cf,
                baseline: bf,
                threshold: max_drop,
                metrics,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(out.json()))
}

/// Performance regression checks against per-model baseline files (`<dir>/<model>.json`).
pub struct PerfVerifier {
    baselines: BTreeMap<String, Value>,
}

impl PerfVerifier {
    pub fn new(dir: Option<&Path>) -> Result<Self> {
        let mut baselines = BTreeMap::new();
        if let Some(d) = dir.filter(|d| d.exists()) {
            for e in std::fs::read_dir(d)? {
                let p = e?.path();
                if p.extension().is_some_and(|x| x == "json") {
                    let name = p.file_stem().unwrap().to_string_lossy().into_owned();
                    baselines.insert(name, serde_json::from_str(&std::fs::read_to_string(&p)?)?);
                }
            }
        }
        Ok(PerfVerifier { baselines })
    }

    fn check(
        &self,
        model: &str,
        metric: &str,
        current: f64,
        lower_is_better: bool,
        limit_pct: f64,
    ) -> Value {
        let baseline = self
            .baselines
            .get(model)
            .and_then(|b| b.get(metric))
            .and_then(Value::as_f64);
        let (improvement, passed, regression) = match baseline {
            None => (0.0, true, false),
            Some(b) => {
                let imp = if lower_is_better {
                    (b - current) / b * 100.0
                } else {
                    (current - b) / b * 100.0
                };
                let reg = imp < -limit_pct;
                (imp, !reg, reg)
            }
        };
        json!({"metric": metric, "current": current, "baseline": baseline, "threshold": limit_pct,
               "passed": passed, "regression": regression, "improvement_pct": improvement})
    }

    pub fn verify_all(&self, model: &str, m: &Value) -> Vec<Value> {
        let mut out = Vec::new();
        for p in ["p50", "p95", "p99"] {
            if let Some(v) = m.get(format!("latency_{p}_ms")).and_then(Value::as_f64) {
                out.push(self.check(model, &format!("latency_{p}"), v, true, 10.0));
            }
        }
        for k in ["qpm", "tokens_per_sec"] {
            if let Some(v) = m.get(k).and_then(Value::as_f64) {
                out.push(self.check(model, &format!("throughput_{k}"), v, false, 10.0));
            }
        }
        for k in ["peak", "avg"] {
            if let Some(v) = m.get(format!("memory_{k}_mb")).and_then(Value::as_f64) {
                out.push(self.check(model, &format!("memory_{k}_mb"), v, true, 15.0));
            }
        }
        out
    }

    pub fn save_baseline(dir: &Path, model: &str, metrics: &Value) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(
            dir.join(format!("{model}.json")),
            serde_json::to_string_pretty(metrics)?,
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------- enforcer

#[derive(Default)]
pub struct GateInputs {
    pub layer: Option<Value>,
    pub task: Option<Value>,
    pub parity: Option<Value>,
    pub performance: Option<Value>,
}

pub struct Enforcer {
    pub layer_threshold: f64,
    pub parity_tolerance: f64,
    pub baseline_dir: Option<PathBuf>,
}

impl Default for Enforcer {
    fn default() -> Self {
        Enforcer {
            layer_threshold: 0.01,
            parity_tolerance: 1e-3,
            baseline_dir: None,
        }
    }
}

fn present(v: &Option<Value>) -> Option<&Value> {
    v.as_ref().filter(|x| match x {
        Value::Null => false,
        Value::Object(m) => !m.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => true,
    })
}

fn verdict(ok: bool) -> &'static str {
    if ok {
        "passed"
    } else {
        "failed"
    }
}

impl Enforcer {
    pub fn enforce_all(
        &self,
        model: &str,
        inp: &GateInputs,
        required: Option<&[String]>,
    ) -> Result<GateResult> {
        let required: Vec<String> = required
            .map(<[String]>::to_vec)
            .unwrap_or_else(|| ALL_GATES.iter().map(|s| s.to_string()).collect());
        let has = |g: &str| required.iter().any(|r| r == g);
        let mut gates = Vec::<(String, bool)>::new();
        let mut status = Map::new();
        let mut details = Map::new();
        let mut mark = |g: &str, ok: bool, st: &str| {
            gates.retain(|(k, _)| k != g);
            gates.push((g.to_string(), ok));
            status.insert(g.to_string(), json!(st));
        };

        if has("layer") {
            match present(&inp.layer) {
                None => mark("layer", false, "missing"),
                Some(d) => {
                    let path = |k: &str| {
                        d[k].as_str()
                            .map(PathBuf::from)
                            .ok_or_else(|| anyhow!("layer.{k} (npz path) required"))
                    };
                    let (o, q) = (
                        read_npz(&path("original")?)?,
                        read_npz(&path("quantized")?)?,
                    );
                    let bits = d.get("bits").and_then(Value::as_u64).unwrap_or(8) as u32;
                    let res =
                        verify_layers(&o, &q, bits, num(d, "threshold", self.layer_threshold))?;
                    let ok = !res.is_empty() && res.iter().all(|r| r["passed"] == true);
                    details.insert("layer".into(), Value::Array(res));
                    mark("layer", ok, verdict(ok));
                }
            }
        }
        if has("task") {
            match present(&inp.task) {
                None => mark("task", false, "missing"),
                Some(d) => match verify_task(model, d)? {
                    None => mark("task", false, "failed"),
                    Some(r) => {
                        let ok = r["passed"] == true;
                        details.insert("task".into(), r);
                        mark("task", ok, verdict(ok));
                    }
                },
            }
        }
        if has("parity") {
            match present(&inp.parity) {
                None => mark("parity", false, "missing"),
                Some(d) => match (d.get("reference"), d.get("candidate")) {
                    (Some(a), Some(b)) => {
                        let r = verify_parity(a, b, num(d, "tolerance", self.parity_tolerance))?;
                        let ok = r["passed"] == true;
                        details.insert("parity".into(), r);
                        mark("parity", ok, verdict(ok));
                    }
                    _ => mark("parity", false, "missing"),
                },
            }
        }
        if has("performance") {
            match present(&inp.performance) {
                None => mark("performance", false, "missing"),
                Some(d) => {
                    let res = PerfVerifier::new(self.baseline_dir.as_deref())?.verify_all(model, d);
                    let ok = !res.is_empty() && res.iter().all(|r| r["passed"] == true);
                    details.insert("performance".into(), Value::Array(res));
                    mark("performance", ok, verdict(ok));
                }
            }
        }
        let is_true = |g: &String| gates.iter().any(|(k, v)| k == g && *v);
        let all_passed = required.iter().all(is_true);
        let passed_count = required.iter().filter(|g| is_true(g)).count();
        let summary = json!({
            "total_gates": required.len(), "gates_passed": passed_count, "gates_failed": required.len() - passed_count,
            "required_gates": required,
            "gate_status": gates.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<_, _>>(),
            "gate_status_detail": status,
        });
        Ok(GateResult {
            model_name: model.into(),
            passed: all_passed,
            gates_passed: gates,
            summary,
            details: Value::Object(details),
        })
    }
}
