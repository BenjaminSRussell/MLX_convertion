//! Artifact layout + `metadata.json` (port of `utils/artifacts.py`).
//! Layout: `artifacts/{model_slug}/{bits}bit/{metadata.json, weights…}`.

use crate::pyjson::{dumps, Opts};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const METADATA_FILE: &str = "metadata.json";
pub const SCHEMA_VERSION: u32 = 1;

pub fn model_slug(model_id: &str) -> String {
    model_id.replace('/', "__")
}

pub fn artifact_dir(model_id: &str, bits: u32, root: &Path) -> PathBuf {
    root.join(model_slug(model_id)).join(format!("{bits}bit"))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut h = Sha256::new();
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            walk(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

/// `datetime.now(timezone.utc).isoformat(timespec="seconds")` without a date-time dependency.
pub fn now_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    iso_from_unix(secs)
}

/// Civil-from-days (Howard Hinnant) formatting of a unix timestamp as `YYYY-MM-DDTHH:MM:SS+00:00`.
pub fn iso_from_unix(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}+00:00",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// `files` is sorted by path and excludes `metadata.json`, exactly like the Python version.
pub fn build_metadata(
    model_id: &str,
    bits: u32,
    dir: &Path,
    strategy: Option<&str>,
    metrics: Option<Map<String, Value>>,
    git_sha: Option<&str>,
    run_id: Option<i64>,
) -> Result<Value> {
    let mut files = Vec::new();
    walk(dir, &mut files)?;
    files.retain(|p| p.file_name().is_none_or(|n| n != METADATA_FILE));
    files.sort();
    let entries: Result<Vec<Value>> = files
        .iter()
        .map(|p| {
            let rel = p.strip_prefix(dir)?.to_string_lossy().replace('\\', "/");
            Ok(json!({"path": rel, "bytes": std::fs::metadata(p)?.len(), "sha256": sha256_file(p)?}))
        })
        .collect();
    Ok(json!({
        "schema_version": SCHEMA_VERSION, "model_id": model_id, "bits": bits, "strategy": strategy,
        "metrics": metrics.unwrap_or_default(), "git_sha": git_sha, "run_id": run_id,
        "created_at": now_iso(), "files": entries?,
    }))
}

pub fn write_metadata(dir: &Path, meta: &Value) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let out = dir.join(METADATA_FILE);
    let text = dumps(
        meta,
        Opts {
            indent: Some(2),
            sort_keys: true,
            ensure_ascii: true,
        },
    ) + "\n";
    std::fs::write(&out, text)?;
    Ok(out)
}

pub fn read_metadata(dir: &Path) -> Result<Value> {
    let path = dir.join(METADATA_FILE);
    if !path.exists() {
        bail!("missing {METADATA_FILE} in {}", dir.display());
    }
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    for key in ["model_id", "bits", "files"] {
        if v.get(key).is_none() {
            bail!("{}: metadata missing '{key}'", path.display());
        }
    }
    Ok(v)
}

/// Problems found (missing file / sha mismatch); empty == OK. Entries whose path escapes the
/// directory are reported rather than followed.
pub fn verify_files(dir: &Path, meta: Option<&Value>) -> Result<Vec<String>> {
    let owned;
    let meta = match meta {
        Some(m) => m,
        None => {
            owned = read_metadata(dir)?;
            &owned
        }
    };
    let mut problems = Vec::new();
    for e in meta["files"]
        .as_array()
        .ok_or_else(|| anyhow!("files must be an array"))?
    {
        let rel = e["path"].as_str().unwrap_or_default();
        if rel.split(['/', '\\']).any(|c| c == "..") || Path::new(rel).is_absolute() {
            problems.push(format!("unsafe path: {rel}"));
            continue;
        }
        let p = dir.join(rel);
        if !p.exists() {
            problems.push(format!("missing: {rel}"));
        } else if Some(sha256_file(&p)?.as_str()) != e["sha256"].as_str() {
            problems.push(format!("sha256 mismatch: {rel}"));
        }
    }
    Ok(problems)
}
