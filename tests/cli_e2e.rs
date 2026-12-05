//! End-to-end: the real `mlxconv` binary on a tiny, randomly initialised encoder (no real weights).
//! tiny-init -> optimize -> quantize -> metadata -> verify -> gate -> report -> pipeline, plus exit codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mlxconv"))
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().expect("run mlxconv")
}

fn p(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn out(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

fn tiny(dir: &Path) -> PathBuf {
    let w = dir.join("weights.npz");
    let o = run(&["tiny-init", p(&w), "--seed", "9"]);
    assert!(o.status.success(), "{}", out(&o));
    w
}

#[test]
fn optimize_quantize_check_chain() {
    let d = tempfile::tempdir().unwrap();
    let w = tiny(d.path());
    let (opt, q8, q4) = (
        d.path().join("opt.npz"),
        d.path().join("q8.npz"),
        d.path().join("q4.npz"),
    );

    let o = run(&[
        "optimize",
        p(&w),
        p(&opt),
        "--report",
        p(&d.path().join("rep.json")),
    ]);
    assert!(o.status.success(), "{}", out(&o));
    let rep: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(d.path().join("rep.json")).unwrap()).unwrap();
    assert_eq!(rep["dropped"][0], "optimizer.state.0.exp_avg");
    assert_eq!(
        rep["tied"]["lm_head.weight"],
        "embeddings.word_embeddings.weight"
    );
    assert!(rep["output_bytes"].as_u64() < rep["input_bytes"].as_u64());

    // 8-bit passes a strict gate and is smaller than the (already optimized) input
    let o = run(&[
        "quantize",
        p(&opt),
        p(&q8),
        "--bits",
        "8",
        "--min-cosine",
        "0.9999",
    ]);
    assert!(o.status.success(), "{}", out(&o));
    let meta: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(meta["output_bytes"].as_u64() < meta["input_bytes"].as_u64());
    assert!(
        meta.get("quantized").is_none() && meta.get("kept").is_none(),
        "lists are not printed"
    );
    // 4-bit: passes a lenient gate, fails (exit 1) a strict one
    assert_eq!(
        run(&[
            "quantize",
            p(&opt),
            p(&q4),
            "--bits",
            "4",
            "--min-cosine",
            "0.98"
        ])
        .status
        .code(),
        Some(0)
    );
    let strict = run(&[
        "quantize",
        p(&opt),
        p(&q4),
        "--bits",
        "4",
        "--min-cosine",
        "0.99999",
    ]);
    assert_eq!(strict.status.code(), Some(1));
    assert!(out(&strict).contains("FAIL min_cosine"));

    // forward-pass parity through candle
    let o = run(&[
        "tiny-check",
        p(&w),
        p(&q8),
        "--bits",
        "8",
        "--min-cosine",
        "0.999",
    ]);
    assert!(o.status.success(), "{}", out(&o));
    assert!(out(&o).contains("forward cosine"));
    // a quantized file checked against the wrong bit-width must not look healthy
    let o = run(&[
        "tiny-check",
        p(&w),
        p(&q4),
        "--bits",
        "8",
        "--min-cosine",
        "0.999",
    ]);
    assert_ne!(
        o.status.code(),
        Some(0),
        "wrong bits must fail: {}",
        out(&o)
    );
}

#[test]
fn metadata_then_verify_detects_tampering() {
    let d = tempfile::tempdir().unwrap();
    let w = tiny(d.path());
    let art = d.path().join("art");
    std::fs::create_dir_all(&art).unwrap();
    std::fs::copy(&w, art.join("weights.npz")).unwrap();
    let o = run(&[
        "metadata",
        p(&art),
        "--model-id",
        "acme/tiny",
        "--bits",
        "8",
        "--strategy",
        "npz-affine",
    ]);
    assert!(o.status.success(), "{}", out(&o));
    let o = run(&["verify", p(&art)]);
    assert!(
        o.status.success() && out(&o).contains("ok: 1 file(s) verified"),
        "{}",
        out(&o)
    );
    std::fs::write(art.join("weights.npz"), b"tampered").unwrap();
    let o = run(&["verify", p(&art)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(out(&o).contains("sha256 mismatch: weights.npz"));
    assert_eq!(
        run(&["verify", p(&d.path().join("nowhere"))]).status.code(),
        Some(2),
        "missing metadata is an error, not a pass"
    );
}

#[test]
fn gate_report_and_registry_round_trip() {
    let d = tempfile::tempdir().unwrap();
    let w = tiny(d.path());
    let q = d.path().join("q.npz");
    assert!(run(&["quantize", p(&w), p(&q), "--bits", "8"])
        .status
        .success());
    let db = d.path().join("runs.db");
    let task = d.path().join("task.json");
    std::fs::write(&task, r#"{"task_type": "text_classification", "ground_truth": [0,1,1,0], "baseline_predictions": [0,1,1,0], "converted_predictions": [0,1,1,0]}"#).unwrap();
    let parity = d.path().join("parity.json");
    std::fs::write(
        &parity,
        r#"{"reference": [0.1, 0.2, 0.3, 0.4], "candidate": [0.1, 0.2, 0.3, 0.4]}"#,
    )
    .unwrap();
    let perf = d.path().join("perf.json");
    std::fs::write(&perf, r#"{"latency_p50_ms": 12.0, "qpm": 500.0}"#).unwrap();

    let o = run(&[
        "gate",
        "--model",
        "tiny",
        "--original",
        p(&w),
        "--quantized",
        p(&q),
        "--bits",
        "8",
        "--task-json",
        p(&task),
        "--parity-json",
        p(&parity),
        "--performance-json",
        p(&perf),
        "--db",
        p(&db),
        "--strategy",
        "npz-affine",
    ]);
    assert!(o.status.success(), "{}", out(&o));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["passed"], true);
    assert_eq!(v["summary"]["gates_passed"], 4);

    let o = run(&["report", "--db", p(&db)]);
    assert!(
        o.status.success() && out(&o).contains("tiny") && out(&o).matches("PASS").count() == 4,
        "{}",
        out(&o)
    );

    // a failing gate (no inputs at all) exits 1, is recorded, and flips the report to exit 1
    let o = run(&["gate", "--model", "broken", "--db", p(&db)]);
    assert_eq!(o.status.code(), Some(1), "{}", out(&o));
    let o = run(&["report", "--db", p(&db)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(out(&o).contains("broken") && out(&o).contains("FAIL"));
    assert_eq!(
        run(&["report", "--db", p(&db), "--model", "tiny"])
            .status
            .code(),
        Some(0)
    );
    let empty = d.path().join("empty.db");
    let o = run(&["report", "--db", p(&empty)]);
    assert!(o.status.success() && out(&o).contains("No completed runs"));
}

#[test]
fn pipeline_subcommand_replaces_pipeline_sh_including_env_configuration() {
    let d = tempfile::tempdir().unwrap();
    let w = tiny(d.path());
    let root = d.path().join("artifacts");
    let db = d.path().join("db").join("runs.db");
    let o = bin()
        .args(["pipeline", "--artifacts-root", p(&root), "--db", p(&db)])
        .env("WEIGHTS_NPZ", &w)
        .env("BITS", "8")
        .env("MODEL_ID", "acme/tiny")
        .env("MIN_COSINE", "0.99")
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", out(&o));
    let art = root.join("acme__tiny").join("8bit");
    for f in ["weights.npz", "metadata.json", "optimize_report.json"] {
        assert!(art.join(f).exists(), "{f} missing: {}", out(&o));
    }
    assert!(run(&["verify", p(&art)]).status.success());
    assert!(run(&["report", "--db", p(&db)]).status.success());

    let dry = run(&[
        "pipeline",
        "--weights",
        p(&w),
        "--model-id",
        "x/y",
        "--artifacts-root",
        p(&root),
        "--dry-run",
    ]);
    assert!(
        dry.status.success() && out(&dry).contains("(dry-run)"),
        "{}",
        out(&dry)
    );

    // failing quality bar: exit non-zero, error names the cosine
    let bad = run(&[
        "pipeline",
        "--weights",
        p(&w),
        "--bits",
        "4",
        "--min-cosine",
        "0.9999999",
        "--model-id",
        "m/q4",
        "--artifacts-root",
        p(&root),
    ]);
    assert_ne!(bad.status.code(), Some(0));
    assert!(out(&bad).contains("min_cosine"), "{}", out(&bad));
}

#[test]
fn fingerprint_and_fixture_lock_cli() {
    let d = tempfile::tempdir().unwrap();
    let data = d.path().join("data").join("rows.jsonl");
    std::fs::create_dir_all(data.parent().unwrap()).unwrap();
    std::fs::write(
        &data,
        "{\"a\": 1, \"b\": \"x\"}\n{\"a\": 2, \"b\": \"y\"}\n",
    )
    .unwrap();
    let o = run(&["fingerprint", p(&data)]);
    let sha = String::from_utf8_lossy(&o.stdout).trim().to_string();
    assert_eq!(sha.len(), 64);
    let cfg = d.path().join("config");
    std::fs::create_dir_all(&cfg).unwrap();
    let lock = cfg.join("lock.yaml");
    std::fs::write(
        &lock,
        format!("fixtures:\n  rows:\n    path: data/rows.jsonl\n    sha256: {sha}\n"),
    )
    .unwrap();
    let o = run(&["verify-fixtures", p(&lock)]);
    assert!(
        o.status.success() && out(&o).contains("ok   rows"),
        "{}",
        out(&o)
    );
    std::fs::write(
        &data,
        "{\"a\": 1, \"b\": \"CHANGED\"}\n{\"a\": 2, \"b\": \"y\"}\n",
    )
    .unwrap();
    let o = run(&["verify-fixtures", p(&lock)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(out(&o).contains("FAIL rows") && out(&o).contains("sha256 mismatch"));

    // the repository's own committed fixture lock is clean
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let o = run(&[
        "verify-fixtures",
        p(&repo.join("config").join("dataset_fixtures.yaml")),
    ]);
    assert!(o.status.success(), "{}", out(&o));
}

#[test]
fn usage_errors_and_bad_input_exit_with_code_2() {
    assert_eq!(run(&[]).status.code(), Some(2));
    assert_eq!(run(&["no-such-command"]).status.code(), Some(2));
    assert_eq!(run(&["quantize"]).status.code(), Some(2), "missing args");
    let d = tempfile::tempdir().unwrap();
    let missing = d.path().join("nope.npz");
    let o = run(&["quantize", p(&missing), p(&d.path().join("o.npz"))]);
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).starts_with("error:"), "{}", out(&o));
    let w = tiny(d.path());
    let o = run(&["quantize", p(&w), p(&d.path().join("o.npz")), "--bits", "3"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("unsupported bits=3"));
    let garbage = d.path().join("garbage.npz");
    std::fs::write(&garbage, b"not a zip").unwrap();
    assert_eq!(
        run(&["optimize", p(&garbage), p(&d.path().join("o2.npz"))])
            .status
            .code(),
        Some(2)
    );
    let v = run(&["--version"]);
    assert!(v.status.success() && out(&v).contains("mlxconv"));
}

fn artifact(d: &Path) -> PathBuf {
    let art = d
        .join("artifacts")
        .join("typeform__distilbert-base-uncased-mnli")
        .join("8bit");
    std::fs::create_dir_all(&art).unwrap();
    std::fs::write(art.join("weights.npz"), vec![0u8; 128]).unwrap();
    std::fs::write(art.join("config.json"), r#"{"hidden": 768}"#).unwrap();
    let o = run(&[
        "metadata",
        p(&art),
        "--model-id",
        "typeform/distilbert-base-uncased-mnli",
        "--bits",
        "8",
        "--strategy",
        "encoder",
    ]);
    assert!(o.status.success(), "{}", out(&o));
    art
}

#[test]
fn publish_dry_run_prints_plan_and_card_and_writes_nothing() {
    let d = tempfile::tempdir().unwrap();
    let art = artifact(d.path());
    let o = bin()
        .args(["publish", p(&art), "--namespace", "someone"])
        .env_remove("HF_TOKEN")
        .output()
        .unwrap();
    let s = out(&o);
    assert!(o.status.success(), "{s}");
    assert!(
        s.contains("someone/distilbert-base-uncased-mnli-mlx-8bit"),
        "{s}"
    );
    assert!(
        s.contains("weights.npz") && s.contains("strategy") && !s.contains("{{"),
        "{s}"
    );
    assert!(!art.join("README.md").exists(), "dry-run writes nothing");
}

#[test]
fn publish_execute_requires_token_and_refuses_corrupt_artifacts() {
    let d = tempfile::tempdir().unwrap();
    let art = artifact(d.path());
    let o = bin()
        .args(["publish", p(&art), "--execute"])
        .env_remove("HF_TOKEN")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(3), "{}", out(&o));
    assert!(!art.join("README.md").exists());
    std::fs::write(art.join("weights.npz"), b"tampered").unwrap();
    let o = bin()
        .args(["publish", p(&art), "--execute"])
        .env("HF_TOKEN", "dummy")
        .output()
        .unwrap();
    assert_eq!(
        o.status.code(),
        Some(2),
        "integrity problems beat the token check: {}",
        out(&o)
    );
    assert!(out(&o).contains("sha256 mismatch"));
}

#[test]
fn publish_with_token_writes_the_card_but_never_uploads() {
    let d = tempfile::tempdir().unwrap();
    let art = artifact(d.path());
    let o = bin()
        .args(["publish", p(&art), "--execute", "--repo-id", "me/x"])
        .env("HF_TOKEN", "dummy")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(4), "{}", out(&o));
    assert!(std::fs::read_to_string(art.join("README.md"))
        .unwrap()
        .contains("# me/x"));
    assert!(out(&o).contains("huggingface-cli upload me/x"));
}

#[test]
fn upload_dry_run_lists_files_and_flags_tampering() {
    let d = tempfile::tempdir().unwrap();
    let art = artifact(d.path());
    let o = run(&["upload", "--artifact-dir", p(&art), "--dry-run"]);
    let s = out(&o);
    assert!(
        o.status.success()
            && s.contains("DRY RUN")
            && s.contains("weights.npz")
            && s.contains("strategy=encoder"),
        "{s}"
    );
    std::fs::write(art.join("config.json"), b"x").unwrap();
    let o = run(&["upload", "--artifact-dir", p(&art), "--dry-run"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("ERROR sha256 mismatch: config.json"));
}

#[test]
fn upload_packages_manifest_and_zip_and_runs_the_upload_command() {
    let d = tempfile::tempdir().unwrap();
    let art = artifact(d.path());
    let pkg = d.path().join("pkgs");
    let work = d.path().join("cwd");
    std::fs::create_dir_all(&work).unwrap();
    let o = bin()
        .current_dir(&work)
        .args(["upload", "--artifact-dir", p(&art), "--artifact", p(&pkg)])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", out(&o));
    let zip = pkg.join("typeform__distilbert-base-uncased-mnli_8bit.zip");
    assert!(zip.exists());
    let manifest = work
        .join("results")
        .join("comparisons")
        .join("typeform__distilbert-base-uncased-mnli_8bit_manifest.json");
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
    let paths: Vec<&str> = m["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert_eq!(paths, ["config.json", "metadata.json", "weights.npz"]);
    assert!(out(&o).contains("Manifest SHA256:"));
    let names: Vec<String> = {
        let z = zip::ZipArchive::new(std::fs::File::open(&zip).unwrap()).unwrap();
        z.file_names().map(|n| n.unwrap().to_string()).collect()
    };
    assert_eq!(names.len(), 3);

    // an upload command that does not exist / fails must fail the whole upload
    let o = bin()
        .current_dir(&work)
        .args([
            "upload",
            "--artifact-dir",
            p(&art),
            "--artifact",
            p(&pkg),
            "--upload-cmd",
            "definitely-not-a-real-tool-xyz",
        ])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("Upload tool not found"), "{}", out(&o));
    // legacy MODEL QUANT mode with nothing converted
    let o = bin()
        .current_dir(&work)
        .args(["upload", "nomodel", "q8"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("Converted model not found"));
    assert_eq!(
        run(&["upload"]).status.code(),
        Some(2),
        "needs MODEL QUANT or --artifact-dir"
    );
}

#[test]
fn runs_lists_table_and_json() {
    let d = tempfile::tempdir().unwrap();
    let w = tiny(d.path());
    let db = d.path().join("runs.db");
    let o = run(&[
        "pipeline",
        "--weights",
        p(&w),
        "--model-id",
        "acme/tiny",
        "--artifacts-root",
        p(&d.path().join("a")),
        "--db",
        p(&db),
    ]);
    assert!(o.status.success(), "{}", out(&o));
    let o = run(&["runs", "--db", p(&db)]);
    assert!(
        out(&o).contains("acme/tiny")
            && out(&o).contains("passed")
            && out(&o).contains("npz-affine"),
        "{}",
        out(&o)
    );
    let o = run(&["runs", "--db", p(&db), "--json", "--status", "passed"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v[0]["model_id"], "acme/tiny");
    assert!(v[0]["metrics"]["min_cosine"].as_f64().unwrap() > 0.99);
    let o = run(&["runs", "--db", p(&db), "--json", "--status", "failed"]);
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "[]");
    assert_eq!(
        run(&["runs", "--db", p(&db), "--status", "bogus"])
            .status
            .code(),
        Some(2)
    );
}
