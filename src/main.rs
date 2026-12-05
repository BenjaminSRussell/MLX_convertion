use anyhow::Result;
use clap::{Parser, Subcommand};
use mlxconv::artifacts::{build_metadata, read_metadata, verify_files, write_metadata};
use mlxconv::dataset_lock::{
    fingerprint_jsonl, read_fixture_lock, verify_fixture, DEFAULT_FINGERPRINT_ROWS,
};
use mlxconv::gate::{Enforcer, GateInputs};
use mlxconv::npy::{read_npz, write_npz};
use mlxconv::optimize::optimize_npz;
use mlxconv::pipeline::{pretty, run_pipeline, PipelineOpts};
use mlxconv::publish;
use mlxconv::pyjson::{dumps, Opts};
use mlxconv::quant::{dequantize_weights, quantize_npz};
use mlxconv::registry::{current_git_sha, default_db, RunRegistry};
use mlxconv::report::build_report;
use mlxconv::tiny::{cosine, forward, tiny_encoder_weights};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "mlxconv",
    version,
    about = "Weight optimize / quantize / artifact / gate pipeline"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Drop training-only tensors, tie duplicates, optional f32->f16 cast
    Optimize {
        src: PathBuf,
        dst: PathBuf,
        #[arg(long)]
        fp16: bool,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Group-wise affine int4/int8 quantization of a weights .npz
    Quantize {
        src: PathBuf,
        dst: PathBuf,
        #[arg(long, default_value_t = 8)]
        bits: u32,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        /// fail (exit 1) if the worst-tensor cosine falls below this
        #[arg(long)]
        min_cosine: Option<f64>,
    },
    /// Write artifacts/{model}/{bits}bit/metadata.json for a directory
    Metadata {
        dir: PathBuf,
        #[arg(long)]
        model_id: String,
        #[arg(long, default_value_t = 8)]
        bits: u32,
        #[arg(long)]
        strategy: Option<String>,
    },
    /// Verify a directory's files against its metadata.json (exit 1 on problems)
    Verify { dir: PathBuf },
    /// sha256 fingerprint of a JSONL dataset (first N rows)
    Fingerprint {
        file: PathBuf,
        #[arg(long, default_value_t = DEFAULT_FINGERPRINT_ROWS)]
        rows: usize,
    },
    /// Check every fixture in a dataset-lock yaml (exit 1 on drift)
    VerifyFixtures { lock: PathBuf },
    /// Run optimize -> quantize -> metadata as a resumable pipeline (replaces pipeline.sh)
    Pipeline {
        #[arg(long, env = "WEIGHTS_NPZ")]
        weights: PathBuf,
        #[arg(long, env = "BITS", default_value_t = 8)]
        bits: u32,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long, env = "MODEL_ID")]
        model_id: Option<String>,
        #[arg(long, env = "MIN_COSINE", default_value_t = 0.99)]
        min_cosine: f64,
        #[arg(long, default_value = "artifacts")]
        artifacts_root: PathBuf,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        fp16: bool,
    },
    /// Evaluate quality gates from JSON inputs; records to the run registry when --db is given
    Gate {
        #[arg(long)]
        model: String,
        /// original weights npz (layer gate)
        #[arg(long)]
        original: Option<PathBuf>,
        /// quantized weights npz (layer gate)
        #[arg(long)]
        quantized: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        bits: u32,
        #[arg(long)]
        task_json: Option<PathBuf>,
        #[arg(long)]
        parity_json: Option<PathBuf>,
        #[arg(long)]
        performance_json: Option<PathBuf>,
        #[arg(long)]
        baseline_dir: Option<PathBuf>,
        /// comma separated subset of layer,task,parity,performance
        #[arg(long, value_delimiter = ',')]
        required: Option<Vec<String>>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        strategy: Option<String>,
    },
    /// Table of the last N completed runs (exit 1 if any failed)
    Report {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(short = 'n', long, default_value_t = 20)]
        last: usize,
        #[arg(long)]
        model: Option<String>,
    },
    /// List runs from the registry (replaces scripts/list_runs.py)
    Runs {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, value_parser = ["running", "passed", "failed"])]
        status: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Plan (dry-run by default) a Hugging Face publish and render the model card
    Publish {
        artifact_dir: PathBuf,
        #[arg(long, env = "HF_NAMESPACE", default_value = "BenjaminSRussell")]
        namespace: String,
        #[arg(long)]
        repo_id: Option<String>,
        #[arg(long)]
        execute: bool,
    },
    /// Package an artifact/model directory with a tamper-evident manifest
    Upload {
        model: Option<String>,
        quant: Option<String>,
        #[arg(long)]
        artifact_dir: Option<PathBuf>,
        #[arg(long, default_value = "results/comparisons")]
        artifact: PathBuf,
        #[arg(long)]
        dry_run: bool,
        #[arg(long, num_args = 1.., allow_hyphen_values = true)]
        upload_cmd: Vec<String>,
    },
    /// Write a deterministic, randomly initialised tiny encoder (.npz); no real weights involved
    TinyInit {
        out: PathBuf,
        #[arg(long, default_value_t = 7)]
        seed: u64,
    },
    /// Forward-pass parity (cosine) between float and quantized tiny-encoder weights, via candle
    TinyCheck {
        original: PathBuf,
        quantized: PathBuf,
        #[arg(long, default_value_t = 8)]
        bits: u32,
        #[arg(long, default_value_t = 0.99)]
        min_cosine: f64,
    },
}

fn read_json(p: &Path) -> Result<Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?)
}

fn run(cli: Cli) -> Result<u8> {
    match cli.cmd {
        Cmd::Optimize {
            src,
            dst,
            fp16,
            report,
        } => {
            let rep = optimize_npz(&src, &dst, fp16)?;
            let text = pretty(&rep);
            if let Some(p) = report {
                std::fs::write(p, format!("{text}\n"))?;
            }
            println!("{text}");
            Ok(0)
        }
        Cmd::Quantize {
            src,
            dst,
            bits,
            group_size,
            min_cosine,
        } => {
            let (_, err, mut meta) = quantize_npz(&src, &dst, bits, group_size)?;
            if let Some(o) = meta.as_object_mut() {
                o.remove("quantized");
                o.remove("kept");
            }
            println!("{}", pretty(&meta));
            if min_cosine.is_some_and(|m| err.min_cosine < m) {
                eprintln!(
                    "[quantize] FAIL min_cosine {:.5} < {}",
                    err.min_cosine,
                    min_cosine.unwrap_or_default()
                );
                return Ok(1);
            }
            Ok(0)
        }
        Cmd::Metadata {
            dir,
            model_id,
            bits,
            strategy,
        } => {
            let meta = build_metadata(
                &model_id,
                bits,
                &dir,
                strategy.as_deref(),
                None,
                current_git_sha(None).as_deref(),
                None,
            )?;
            println!("wrote {}", write_metadata(&dir, &meta)?.display());
            Ok(0)
        }
        Cmd::Verify { dir } => {
            let meta = read_metadata(&dir)?;
            let problems = verify_files(&dir, Some(&meta))?;
            for p in &problems {
                println!("{p}");
            }
            if problems.is_empty() {
                println!(
                    "ok: {} file(s) verified",
                    meta["files"].as_array().map_or(0, Vec::len)
                );
            }
            Ok(u8::from(!problems.is_empty()))
        }
        Cmd::Fingerprint { file, rows } => {
            println!("{}", fingerprint_jsonl(&file, rows)?);
            Ok(0)
        }
        Cmd::VerifyFixtures { lock } => {
            let text = std::fs::read_to_string(&lock)?;
            let base = lock
                .parent()
                .and_then(Path::parent)
                .unwrap_or(Path::new("."));
            let mut bad = 0;
            for (name, path, sha) in read_fixture_lock(&text) {
                match verify_fixture(&base.join(&path), &sha, DEFAULT_FINGERPRINT_ROWS) {
                    Ok(_) => println!("ok   {name}"),
                    Err(e) => {
                        println!("FAIL {name}: {e}");
                        bad += 1;
                    }
                }
            }
            Ok(u8::from(bad > 0))
        }
        Cmd::Pipeline {
            weights,
            bits,
            group_size,
            model_id,
            min_cosine,
            artifacts_root,
            db,
            dry_run,
            fp16,
        } => {
            let out = run_pipeline(&PipelineOpts {
                weights,
                bits,
                group_size,
                model_id,
                min_cosine,
                artifacts_root,
                db,
                dry_run,
                fp16,
            })?;
            println!("[pipeline] done: {}", out.artifact_dir.display());
            Ok(0)
        }
        Cmd::Gate {
            model,
            original,
            quantized,
            bits,
            task_json,
            parity_json,
            performance_json,
            baseline_dir,
            required,
            db,
            strategy,
        } => {
            let mut inp = GateInputs::default();
            if let (Some(o), Some(q)) = (&original, &quantized) {
                let mut m = Map::new();
                m.insert("original".into(), o.display().to_string().into());
                m.insert("quantized".into(), q.display().to_string().into());
                m.insert("bits".into(), bits.into());
                inp.layer = Some(Value::Object(m));
            }
            inp.task = task_json.as_deref().map(read_json).transpose()?;
            inp.parity = parity_json.as_deref().map(read_json).transpose()?;
            inp.performance = performance_json.as_deref().map(read_json).transpose()?;
            let enforcer = Enforcer {
                baseline_dir,
                ..Enforcer::default()
            };
            let res = enforcer.enforce_all(&model, &inp, required.as_deref())?;
            if let Some(db) = db {
                let id = RunRegistry::open(&db)?.record_gate_result(
                    &res,
                    strategy.as_deref(),
                    Some(i64::from(bits)),
                    None,
                )?;
                eprintln!("[gate] recorded run {id} in {}", db.display());
            }
            let mut out = Map::new();
            out.insert("model".into(), model.into());
            out.insert("passed".into(), res.passed.into());
            out.insert("summary".into(), res.summary.clone());
            out.insert("details".into(), res.details.clone());
            println!(
                "{}",
                dumps(
                    &Value::Object(out),
                    Opts {
                        indent: Some(2),
                        sort_keys: false,
                        ensure_ascii: true
                    }
                )
            );
            Ok(u8::from(!res.passed))
        }
        Cmd::Report { db, last, model } => {
            let reg = RunRegistry::open(&db.unwrap_or_else(default_db))?;
            let runs: Vec<_> = reg
                .list_runs(last, model.as_deref(), None)?
                .into_iter()
                .filter(|r| r.status != "running")
                .collect();
            if runs.is_empty() {
                println!("No completed runs in registry.");
                return Ok(0);
            }
            let (lines, failed) = build_report(&runs);
            println!("{}", lines.join("\n"));
            Ok(u8::from(failed))
        }
        Cmd::Runs {
            db,
            limit,
            model,
            status,
            json,
        } => {
            let reg = RunRegistry::open(&db.unwrap_or_else(default_db))?;
            let runs = reg.list_runs(limit, model.as_deref(), status.as_deref())?;
            if json {
                let v = Value::Array(runs.iter().map(mlxconv::registry::Run::to_json).collect());
                println!("{}", pretty(&v));
                return Ok(0);
            }
            println!(
                "{:>4}  {:<8} {:<40} {:>4}  {:<14} created",
                "id", "status", "model", "bits", "strategy"
            );
            for r in runs {
                println!(
                    "{:>4}  {:<8} {:<40} {:>4}  {:<14} {}",
                    r.id,
                    r.status,
                    r.model_id.chars().take(40).collect::<String>(),
                    r.bits.map(|b| b.to_string()).unwrap_or_default(),
                    r.strategy
                        .as_deref()
                        .unwrap_or("")
                        .chars()
                        .take(14)
                        .collect::<String>(),
                    r.created_at
                );
            }
            Ok(0)
        }
        Cmd::Publish {
            artifact_dir,
            namespace,
            repo_id,
            execute,
        } => {
            let token = std::env::var("HF_TOKEN").ok();
            publish::publish(
                &artifact_dir,
                &namespace,
                repo_id.as_deref(),
                execute,
                token.as_deref(),
            )
        }
        Cmd::Upload {
            model,
            quant,
            artifact_dir,
            artifact,
            dry_run,
            upload_cmd,
        } => {
            if let Some(dir) = &artifact_dir {
                if dry_run {
                    return publish::dry_run_artifact_dir(dir);
                }
            }
            let (model_dir, label) = match (&artifact_dir, &model, &quant) {
                (Some(d), _, _) => {
                    let part = |p: Option<&std::ffi::OsStr>| {
                        p.map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    };
                    (
                        d.clone(),
                        format!(
                            "{}_{}",
                            part(d.parent().and_then(Path::file_name)),
                            part(d.file_name())
                        ),
                    )
                }
                (None, Some(m), Some(q)) => (
                    Path::new("models").join("mlx_converted").join(m).join(q),
                    format!("{m}_{q}"),
                ),
                _ => return Err(anyhow::anyhow!("give MODEL QUANT or --artifact-dir")),
            };
            let results = Path::new("results").join("comparisons");
            publish::upload(&publish::UploadOpts {
                model_dir: &model_dir,
                label: &label,
                results_dir: &results,
                package_dir: &artifact,
                upload_cmd: &upload_cmd,
                dry_run,
            })
        }
        Cmd::TinyInit { out, seed } => {
            let p = write_npz(&out, &tiny_encoder_weights(seed))?;
            println!("wrote {}", p.display());
            Ok(0)
        }
        Cmd::TinyCheck {
            original,
            quantized,
            bits,
            min_cosine,
        } => {
            let w = read_npz(&original)?;
            let restored = dequantize_weights(&read_npz(&quantized)?, bits)?;
            let ids: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 100).collect();
            let c = cosine(&forward(&w, &ids)?, &forward(&restored, &ids)?);
            println!("forward cosine {c:.6} (min {min_cosine})");
            Ok(u8::from(c < min_cosine))
        }
    }
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            let _ = e.print();
            return ExitCode::from(if e.use_stderr() { 2 } else { 0 });
        }
    };
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(2)
        }
    }
}
