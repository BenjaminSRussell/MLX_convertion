//! optimize -> quantize -> metadata, as one resumable pipeline (replaces the `pipeline.sh`
//! `run_optimize_quantize` stage). Stage state lives in the SQLite run registry.

use crate::artifacts::{artifact_dir, build_metadata, write_metadata};
use crate::optimize::optimize_npz;
use crate::pyjson::{dumps, Opts};
use crate::quant::quantize_npz;
use crate::registry::{current_git_sha, Metrics, RunRegistry};
use anyhow::{bail, Result};
use serde_json::{Map, Value};
use std::cell::RefCell;
use std::path::{Path, PathBuf};

pub struct PipelineOpts {
    pub weights: PathBuf,
    pub bits: u32,
    pub group_size: usize,
    pub model_id: Option<String>,
    pub min_cosine: f64,
    pub artifacts_root: PathBuf,
    pub db: Option<PathBuf>,
    pub dry_run: bool,
    pub fp16: bool,
}

#[derive(Debug)]
pub struct PipelineOutcome {
    pub artifact_dir: PathBuf,
    pub stages: Vec<(String, String)>,
    pub run_id: Option<i64>,
    pub min_cosine: Option<f64>,
}

/// Shell default: `basename(dirname(WEIGHTS_NPZ))`.
pub fn default_model_id(weights: &Path) -> String {
    weights
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub fn run_pipeline(o: &PipelineOpts) -> Result<PipelineOutcome> {
    let model_id = o
        .model_id
        .clone()
        .unwrap_or_else(|| default_model_id(&o.weights));
    let dir = artifact_dir(&model_id, o.bits, &o.artifacts_root);
    std::fs::create_dir_all(&dir)?;
    if o.dry_run {
        println!(
            "[pipeline] (dry-run) optimize {} -> quantize {}-bit -> {}",
            o.weights.display(),
            o.bits,
            dir.display()
        );
        return Ok(PipelineOutcome {
            artifact_dir: dir,
            stages: vec![],
            run_id: None,
            min_cosine: None,
        });
    }
    let reg = o.db.as_deref().map(RunRegistry::open).transpose()?;
    let run_id = match &reg {
        Some(r) => Some(r.start_run(
            &model_id,
            Some("npz-affine"),
            Some(i64::from(o.bits)),
            current_git_sha(None).as_deref(),
            None,
        )?),
        None => None,
    };
    let cosine = RefCell::new(None::<(f64, f64)>);
    let (optimized, weights_out) = (dir.join("optimized.npz"), dir.join("weights.npz"));

    let result = (|| -> Result<Vec<(String, String)>> {
        type Stage<'a> = (&'a str, Box<dyn FnMut() -> Result<Option<String>> + 'a>);
        let stages: Vec<Stage> = vec![
            (
                "optimize",
                Box::new(|| {
                    println!("[pipeline] Optimizing {}", o.weights.display());
                    let rep = optimize_npz(&o.weights, &optimized, o.fp16)?;
                    let text = dumps(
                        &rep,
                        Opts {
                            indent: Some(2),
                            sort_keys: false,
                            ensure_ascii: true,
                        },
                    );
                    std::fs::write(dir.join("optimize_report.json"), format!("{text}\n"))?;
                    println!("{text}");
                    Ok(Some(optimized.display().to_string()))
                }),
            ),
            (
                "quantize",
                Box::new(|| {
                    println!("[pipeline] Quantizing to {}-bit", o.bits);
                    let (_, err, _) = quantize_npz(&optimized, &weights_out, o.bits, o.group_size)?;
                    *cosine.borrow_mut() = Some((err.min_cosine, err.max_relative_error));
                    let _ = std::fs::remove_file(&optimized);
                    if err.min_cosine < o.min_cosine {
                        bail!("min_cosine {:.5} < {}", err.min_cosine, o.min_cosine);
                    }
                    Ok(Some(weights_out.display().to_string()))
                }),
            ),
            (
                "metadata",
                Box::new(|| {
                    let mut metrics = Map::new();
                    if let Some((c, r)) = *cosine.borrow() {
                        metrics.insert("min_cosine".into(), c.into());
                        metrics.insert("max_relative_error".into(), r.into());
                    }
                    let meta = build_metadata(
                        &model_id,
                        o.bits,
                        &dir,
                        Some("npz-affine"),
                        Some(metrics),
                        current_git_sha(None).as_deref(),
                        run_id,
                    )?;
                    let p = write_metadata(&dir, &meta)?;
                    println!("[pipeline] wrote {}", p.display());
                    Ok(Some(p.display().to_string()))
                }),
            ),
        ];
        match (&reg, run_id) {
            (Some(r), Some(id)) => r.run_stages(id, stages, true),
            _ => {
                let mut out = vec![];
                for (name, mut f) in stages {
                    f()?;
                    out.push((name.to_string(), "done".to_string()));
                }
                Ok(out)
            }
        }
    })();

    if let (Some(r), Some(id)) = (&reg, run_id) {
        let mut m: Metrics = Metrics::new();
        if let Some((c, e)) = *cosine.borrow() {
            m.insert("min_cosine".into(), Some(c));
            m.insert("max_relative_error".into(), Some(e));
        }
        r.add_artifact(id, "weights", &weights_out.display().to_string())?;
        r.finish_run(id, if result.is_ok() { "passed" } else { "failed" }, &m)?;
    }
    let stages = result?;
    let min_cosine = cosine.borrow().map(|c| c.0);
    Ok(PipelineOutcome {
        artifact_dir: dir,
        stages,
        run_id,
        min_cosine,
    })
}

/// Pretty JSON of an optional value for CLI output.
pub fn pretty(v: &Value) -> String {
    dumps(
        v,
        Opts {
            indent: Some(2),
            sort_keys: false,
            ensure_ascii: true,
        },
    )
}
