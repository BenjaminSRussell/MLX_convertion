//! Reproducible eval datasets: canonical-JSONL fingerprint (port of `utils/dataset_lock.py`).

use crate::pyjson::{dumps, py_str, Opts};
use anyhow::{anyhow, Context, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const DEFAULT_FINGERPRINT_ROWS: usize = 256;

#[derive(Debug, PartialEq, Eq)]
pub struct DatasetChecksumError(pub String);
impl std::fmt::Display for DatasetChecksumError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for DatasetChecksumError {}

/// Rows -> canonical bytes: sorted keys, non-scalar values `str()`-ified, Python JSON separators.
pub fn canonical_rows(rows: &[Map<String, Value>]) -> Vec<u8> {
    let lines: Vec<String> = rows
        .iter()
        .map(|r| {
            let mut keys: Vec<&String> = r.keys().collect();
            keys.sort();
            let mut m = Map::new();
            for k in keys {
                let v = &r[k];
                let v = match v {
                    Value::Number(_) | Value::Bool(_) | Value::Null => v.clone(),
                    other => Value::String(py_str(other)),
                };
                m.insert(k.clone(), v);
            }
            dumps(
                &Value::Object(m),
                Opts {
                    indent: None,
                    sort_keys: true,
                    ensure_ascii: false,
                },
            )
        })
        .collect();
    (lines.join("\n") + "\n").into_bytes()
}

pub fn fingerprint_rows(rows: &[Map<String, Value>]) -> String {
    format!("{:x}", Sha256::digest(canonical_rows(rows)))
}

/// Mirrors the Python loop exactly (including how `n` interacts with blank lines).
pub fn fingerprint_jsonl(path: &Path, n: usize) -> Result<String> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut rows = Vec::new();
    for line in text.lines() {
        if !line.trim().is_empty() {
            match serde_json::from_str::<Value>(line)? {
                Value::Object(m) => rows.push(m),
                other => return Err(anyhow!("row is not an object: {other}")),
            }
        }
        if rows.len() >= n {
            break;
        }
    }
    Ok(fingerprint_rows(&rows))
}

/// An absent/empty expected value means "unpinned" and always passes.
pub fn verify(
    actual: &str,
    expected: Option<&str>,
    name: &str,
) -> Result<(), DatasetChecksumError> {
    match expected {
        Some(e) if !e.is_empty() && e != actual => {
            let cut = |s: &str| s.chars().take(12).collect::<String>();
            Err(DatasetChecksumError(format!(
                "{name}: sha256 mismatch (expected {}…, got {}…)",
                cut(e),
                cut(actual)
            )))
        }
        _ => Ok(()),
    }
}

pub fn verify_fixture(path: &Path, expected: &str, n: usize) -> Result<String> {
    let actual = fingerprint_jsonl(path, n)?;
    verify(&actual, Some(expected), &path.display().to_string())?;
    Ok(actual)
}

/// Minimal reader for the `fixtures:` map of `config/dataset_fixtures.yaml`
/// (`name:` / `path:` / `sha256:` lines only) so no YAML dependency is needed.
pub fn read_fixture_lock(text: &str) -> Vec<(String, String, String)> {
    let (mut out, mut in_fixtures) = (Vec::new(), false);
    let (mut name, mut path, mut sha) = (String::new(), String::new(), String::new());
    let mut flush = |name: &mut String, path: &mut String, sha: &mut String| {
        if !name.is_empty() && !path.is_empty() {
            out.push((
                std::mem::take(name),
                std::mem::take(path),
                std::mem::take(sha),
            ));
        }
        name.clear();
        path.clear();
        sha.clear();
    };
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim_end();
        if line.trim().is_empty() {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let t = line.trim();
        if indent == 0 {
            flush(&mut name, &mut path, &mut sha);
            in_fixtures = t == "fixtures:";
        } else if in_fixtures && indent == 2 && t.ends_with(':') {
            flush(&mut name, &mut path, &mut sha);
            name = t.trim_end_matches(':').to_string();
        } else if in_fixtures && indent > 2 {
            if let Some(v) = t.strip_prefix("path:") {
                path = v.trim().trim_matches('"').to_string();
            } else if let Some(v) = t.strip_prefix("sha256:") {
                sha = v.trim().trim_matches('"').to_string();
            }
        }
    }
    flush(&mut name, &mut path, &mut sha);
    out
}
