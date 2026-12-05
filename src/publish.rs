//! Hugging Face publish plan + model card (port of `scripts/publish_hf.py`) and the tamper-evident
//! upload packaging (port of `scripts/upload.py`).
//!
//! Network upload to the Hub is intentionally not implemented here: `--execute` validates the
//! artifact and token and then refuses (exit 4) with the `huggingface-cli` command to run instead.

use crate::artifacts::{read_metadata, sha256_file, verify_files};
use crate::pyjson::{dumps, py_str, Opts};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const MODEL_CARD_TEMPLATE: &str = include_str!("../templates/model_card.md");

pub fn default_repo_id(meta: &Value, namespace: &str) -> String {
    let id = meta["model_id"].as_str().unwrap_or_default();
    let base = id.rsplit('/').next().unwrap_or(id);
    format!("{namespace}/{base}-mlx-{}bit", py_str(&meta["bits"]))
}

fn or_na(v: &Value) -> String {
    match v {
        Value::Null => "n/a".into(),
        Value::String(s) if s.is_empty() => "n/a".into(),
        other => py_str(other),
    }
}

pub fn render_model_card(meta: &Value, repo_id: &str, template: &str) -> String {
    let metrics = meta
        .get("metrics")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty());
    let metrics_table = match metrics {
        None => "_none recorded_".to_string(),
        Some(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut rows = vec![
                "| metric | value |".to_string(),
                "|--------|-------|".to_string(),
            ];
            rows.extend(
                keys.into_iter()
                    .map(|k| format!("| {k} | {} |", py_str(&m[k]))),
            );
            rows.join("\n")
        }
    };
    let mut rows = vec![
        "| file | bytes |".to_string(),
        "|------|-------|".to_string(),
    ];
    for f in meta
        .get("files")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        rows.push(format!(
            "| `{}` | {} |",
            py_str(&f["path"]),
            py_str(&f["bytes"])
        ));
    }
    let values = [
        ("repo_id", repo_id.to_string()),
        ("model_id", py_str(&meta["model_id"])),
        ("bits", py_str(&meta["bits"])),
        ("strategy", or_na(&meta["strategy"])),
        ("git_sha", or_na(&meta["git_sha"])),
        ("created_at", or_na(&meta["created_at"])),
        ("metrics_table", metrics_table),
        ("files_table", rows.join("\n")),
    ];
    // Python read the template in text mode (universal newlines); a CRLF checkout must render the same
    let mut text = template.replace("\r\n", "\n");
    for (k, v) in values {
        text = text.replace(&format!("{{{{{k}}}}}"), &v);
    }
    text
}

pub struct Plan {
    pub repo_id: String,
    pub files: Vec<String>,
    pub problems: Vec<String>,
    pub model_card: String,
}

pub fn plan(dir: &Path, namespace: &str, repo_id: Option<&str>) -> Result<Plan> {
    let meta = read_metadata(dir)?;
    let problems = verify_files(dir, Some(&meta))?;
    let rid = repo_id
        .map(str::to_string)
        .unwrap_or_else(|| default_repo_id(&meta, namespace));
    let mut files: Vec<String> = meta["files"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|f| py_str(&f["path"]))
        .collect();
    files.push("metadata.json".into());
    files.push("README.md".into());
    let model_card = render_model_card(&meta, &rid, MODEL_CARD_TEMPLATE);
    Ok(Plan {
        repo_id: rid,
        files,
        problems,
        model_card,
    })
}

/// `publish` command. Exit codes: 0 ok, 2 artifact problems, 3 no token, 4 upload unsupported here.
pub fn publish(
    dir: &Path,
    namespace: &str,
    repo_id: Option<&str>,
    execute: bool,
    token: Option<&str>,
) -> Result<u8> {
    let p = plan(dir, namespace, repo_id)?;
    println!("[publish] target repo: {}", p.repo_id);
    for f in &p.files {
        println!("[publish]   + {f}");
    }
    if !p.problems.is_empty() {
        for prob in &p.problems {
            eprintln!("[publish] ERROR {prob}");
        }
        return Ok(2);
    }
    if !execute {
        println!("[publish] dry-run: model card preview below (use --execute to upload)\n");
        println!("{}", p.model_card);
        return Ok(0);
    }
    if token.is_none_or(str::is_empty) {
        eprintln!("[publish] HF_TOKEN is not set; refusing to upload");
        return Ok(3);
    }
    std::fs::write(dir.join("README.md"), &p.model_card)?;
    eprintln!(
        "[publish] this build does not talk to the Hub; the model card was written. Upload with:\n  huggingface-cli upload {} {} .",
        p.repo_id,
        dir.display()
    );
    Ok(4)
}

/// `upload --artifact-dir DIR --dry-run`: integrity listing. Returns 2 on problems.
pub fn dry_run_artifact_dir(dir: &Path) -> Result<u8> {
    let meta = read_metadata(dir)?;
    let problems = verify_files(dir, Some(&meta))?;
    println!(
        "DRY RUN: {} ({}-bit, strategy={})",
        py_str(&meta["model_id"]),
        py_str(&meta["bits"]),
        if meta["strategy"].is_null() {
            "None".to_string()
        } else {
            py_str(&meta["strategy"])
        }
    );
    println!("  source: {}", dir.display());
    for f in meta["files"].as_array().into_iter().flatten() {
        let sha = py_str(&f["sha256"]);
        println!(
            "  + {}  {} bytes  sha256={}…",
            py_str(&f["path"]),
            py_str(&f["bytes"]),
            sha.chars().take(12).collect::<String>()
        );
    }
    for p in &problems {
        println!("  ERROR {p}");
    }
    Ok(if problems.is_empty() { 0 } else { 2 })
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            collect(&p, out)?;
        } else {
            out.push(p);
        }
    }
    Ok(())
}

pub struct UploadOpts<'a> {
    pub model_dir: &'a Path,
    pub label: &'a str,
    pub results_dir: &'a Path,
    pub package_dir: &'a Path,
    pub upload_cmd: &'a [String],
    pub dry_run: bool,
}

/// Build the manifest + zip package (and run the optional external upload command).
pub fn upload(o: &UploadOpts) -> Result<u8> {
    if !o.model_dir.exists() {
        bail!("Converted model not found: {}", o.model_dir.display());
    }
    let mut files = Vec::new();
    collect(o.model_dir, &mut files)?;
    files.sort();
    if files.is_empty() {
        bail!("No files to upload under {}", o.model_dir.display());
    }
    let rel = |f: &Path| {
        f.strip_prefix(o.model_dir)
            .unwrap_or(f)
            .to_string_lossy()
            .replace('\\', "/")
    };
    if o.dry_run {
        println!(
            "DRY RUN: would package {} files from {}",
            files.len(),
            o.model_dir.display()
        );
        for f in &files {
            println!("  + {}", rel(f));
        }
        return Ok(0);
    }
    let entries: Result<Vec<Value>> = files
        .iter()
        .map(|f| Ok(json!({"path": rel(f), "sha256": sha256_file(f)?})))
        .collect();
    let manifest = json!({"model": o.label, "files": entries?});
    std::fs::create_dir_all(o.results_dir)?;
    let manifest_path = o.results_dir.join(format!("{}_manifest.json", o.label));
    std::fs::write(
        &manifest_path,
        dumps(
            &manifest,
            Opts {
                indent: Some(2),
                sort_keys: false,
                ensure_ascii: true,
            },
        ),
    )?;

    std::fs::create_dir_all(o.package_dir)?;
    let package_path = o.package_dir.join(format!("{}.zip", o.label));
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&package_path)?);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for f in &files {
        zip.start_file(rel(f), opts)?;
        zip.write_all(&std::fs::read(f)?)?;
    }
    zip.finish()?;

    if let Some((exe, rest)) = o.upload_cmd.split_first() {
        let mut cmd = std::process::Command::new(exe);
        cmd.args(rest).arg(&package_path).arg(&manifest_path);
        println!("Running upload command: {} {}", exe, rest.join(" "));
        match cmd.status() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                bail!("Upload tool not found: {exe}")
            }
            Err(e) => bail!("Upload command failed to start: {e}"),
            Ok(s) if !s.success() => {
                bail!("Upload command failed with code {}", s.code().unwrap_or(-1))
            }
            Ok(_) => {}
        }
    }
    println!("Upload package: {}", package_path.display());
    println!("Manifest: {}", manifest_path.display());
    println!("Manifest SHA256: {}", sha256_file(&manifest_path)?);
    Ok(0)
}
