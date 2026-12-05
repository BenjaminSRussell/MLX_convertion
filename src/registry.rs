//! SQLite conversion run registry with resumable stages (port of `utils/run_registry.py`).

use crate::artifacts::now_iso;
use anyhow::{bail, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL, strategy TEXT, bits INTEGER,
    status TEXT NOT NULL DEFAULT 'running',
    created_at TEXT NOT NULL, finished_at TEXT, git_sha TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name TEXT NOT NULL, value REAL, PRIMARY KEY (run_id, name)
);
CREATE TABLE IF NOT EXISTS artifacts (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, path TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stages (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL, output TEXT,
    PRIMARY KEY (run_id, name)
);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model_id, created_at);
";

const STAGE_STATUSES: [&str; 4] = ["pending", "running", "done", "failed"];

#[derive(Debug, Clone, PartialEq)]
pub struct Stage {
    pub status: String,
    pub attempts: i64,
    pub output: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Run {
    pub id: i64,
    pub model_id: String,
    pub strategy: Option<String>,
    pub bits: Option<i64>,
    pub status: String,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub git_sha: Option<String>,
    pub notes: Option<String>,
    pub metrics: BTreeMap<String, Option<f64>>,
    pub artifacts: Vec<(String, String)>,
    pub stages: BTreeMap<String, Stage>,
}

impl Run {
    /// Same key order as the legacy `list_runs --json` (sqlite row order, then metrics).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "id": self.id, "model_id": self.model_id, "strategy": self.strategy, "bits": self.bits,
            "status": self.status, "created_at": self.created_at, "finished_at": self.finished_at,
            "git_sha": self.git_sha, "notes": self.notes, "metrics": self.metrics,
        })
    }
}

pub type Metrics = BTreeMap<String, Option<f64>>;
pub type StageFn<'a> = Box<dyn FnMut() -> Result<Option<String>> + 'a>;

pub fn default_db() -> PathBuf {
    std::env::var_os("MLX_CONVERTION_DB")
        .map(PathBuf::from)
        .unwrap_or_else(|| "mlx_convertion.db".into())
}

pub fn current_git_sha(cwd: Option<&Path>) -> Option<String> {
    let mut c = std::process::Command::new("git");
    c.args(["rev-parse", "--short", "HEAD"]);
    if let Some(d) = cwd {
        c.current_dir(d);
    }
    let out = c.output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

pub struct RunRegistry {
    pub db_path: PathBuf,
}

impl RunRegistry {
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(p) = db_path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p)?;
            }
        }
        let r = RunRegistry {
            db_path: db_path.to_path_buf(),
        };
        r.conn()?.execute_batch(SCHEMA)?;
        Ok(r)
    }

    fn conn(&self) -> Result<Connection> {
        let c = Connection::open(&self.db_path)?;
        c.execute_batch("PRAGMA foreign_keys = ON")?;
        Ok(c)
    }

    pub fn start_run(
        &self,
        model_id: &str,
        strategy: Option<&str>,
        bits: Option<i64>,
        git_sha: Option<&str>,
        notes: Option<&str>,
    ) -> Result<i64> {
        let c = self.conn()?;
        c.execute(
            "INSERT INTO runs(model_id, strategy, bits, status, created_at, git_sha, notes) VALUES (?, ?, ?, 'running', ?, ?, ?)",
            params![model_id, strategy, bits, now_iso(), git_sha, notes],
        )?;
        Ok(c.last_insert_rowid())
    }

    pub fn record_metrics(&self, run_id: i64, metrics: &Metrics) -> Result<()> {
        let c = self.conn()?;
        for (name, value) in metrics {
            c.execute(
                "INSERT OR REPLACE INTO metrics(run_id, name, value) VALUES (?, ?, ?)",
                params![run_id, name, value],
            )?;
        }
        Ok(())
    }

    pub fn finish_run(&self, run_id: i64, status: &str, metrics: &Metrics) -> Result<()> {
        if status != "passed" && status != "failed" {
            bail!("invalid final status: {status}");
        }
        self.conn()?.execute(
            "UPDATE runs SET status=?, finished_at=? WHERE id=?",
            params![status, now_iso(), run_id],
        )?;
        self.record_metrics(run_id, metrics)
    }

    pub fn add_artifact(&self, run_id: i64, kind: &str, path: &str) -> Result<()> {
        self.conn()?.execute(
            "INSERT INTO artifacts(run_id, kind, path) VALUES (?, ?, ?)",
            params![run_id, kind, path],
        )?;
        Ok(())
    }

    fn metrics_of(c: &Connection, id: i64) -> Result<Metrics> {
        let mut st = c.prepare("SELECT name, value FROM metrics WHERE run_id=?")?;
        let rows = st.query_map([id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?))
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    fn run_row(r: &rusqlite::Row) -> rusqlite::Result<Run> {
        Ok(Run {
            id: r.get(0)?,
            model_id: r.get(1)?,
            strategy: r.get(2)?,
            bits: r.get(3)?,
            status: r.get(4)?,
            created_at: r.get(5)?,
            finished_at: r.get(6)?,
            git_sha: r.get(7)?,
            notes: r.get(8)?,
            metrics: BTreeMap::new(),
            artifacts: vec![],
            stages: BTreeMap::new(),
        })
    }

    pub fn get_run(&self, id: i64) -> Result<Option<Run>> {
        let c = self.conn()?;
        let Some(mut run) = c
            .query_row(
                "SELECT id, model_id, strategy, bits, status, created_at, finished_at, git_sha, notes FROM runs WHERE id=?",
                [id],
                Self::run_row,
            )
            .optional()?
        else {
            return Ok(None);
        };
        run.metrics = Self::metrics_of(&c, id)?;
        let mut st = c.prepare("SELECT kind, path FROM artifacts WHERE run_id=?")?;
        run.artifacts = st
            .query_map([id], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?;
        let mut st =
            c.prepare("SELECT name, status, attempts, output FROM stages WHERE run_id=?")?;
        run.stages = st
            .query_map([id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    Stage {
                        status: r.get(1)?,
                        attempts: r.get(2)?,
                        output: r.get(3)?,
                    },
                ))
            })?
            .collect::<std::result::Result<_, _>>()?;
        Ok(Some(run))
    }

    pub fn list_runs(
        &self,
        limit: usize,
        model_id: Option<&str>,
        status: Option<&str>,
    ) -> Result<Vec<Run>> {
        let c = self.conn()?;
        let mut q = String::from("SELECT id, model_id, strategy, bits, status, created_at, finished_at, git_sha, notes FROM runs");
        let mut clauses: Vec<&str> = vec![];
        let mut args: Vec<rusqlite::types::Value> = vec![];
        if let Some(m) = model_id {
            clauses.push("model_id=?");
            args.push(m.to_string().into());
        }
        if let Some(s) = status {
            clauses.push("status=?");
            args.push(s.to_string().into());
        }
        if !clauses.is_empty() {
            q += &format!(" WHERE {}", clauses.join(" AND "));
        }
        q += " ORDER BY id DESC LIMIT ?";
        args.push((limit as i64).into());
        let mut st = c.prepare(&q)?;
        let mut runs: Vec<Run> = st
            .query_map(rusqlite::params_from_iter(args), Self::run_row)?
            .collect::<std::result::Result<_, _>>()?;
        for r in &mut runs {
            r.metrics = Self::metrics_of(&c, r.id)?;
        }
        Ok(runs)
    }

    /// Persist a quality-gate result (pass OR fail).
    pub fn record_gate_result(
        &self,
        g: &crate::gate::GateResult,
        strategy: Option<&str>,
        bits: Option<i64>,
        run_id: Option<i64>,
    ) -> Result<i64> {
        let run_id = match run_id {
            Some(r) => r,
            None => self.start_run(
                &g.model_name,
                strategy,
                bits,
                current_git_sha(None).as_deref(),
                None,
            )?,
        };
        let mut m: Metrics = BTreeMap::new();
        for (gate, ok) in &g.gates_passed {
            m.insert(format!("gate_{gate}"), Some(if *ok { 1.0 } else { 0.0 }));
        }
        if let Some(obj) = g.summary.as_object() {
            for (k, v) in obj {
                if let serde_json::Value::Number(n) = v {
                    m.insert(k.clone(), n.as_f64());
                }
            }
        }
        self.finish_run(run_id, if g.passed { "passed" } else { "failed" }, &m)?;
        Ok(run_id)
    }

    pub fn stage_status(&self, run_id: i64, name: &str) -> Result<Option<String>> {
        Ok(self
            .conn()?
            .query_row(
                "SELECT status FROM stages WHERE run_id=? AND name=?",
                params![run_id, name],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn set_stage(
        &self,
        run_id: i64,
        name: &str,
        status: &str,
        output: Option<&str>,
    ) -> Result<()> {
        if !STAGE_STATUSES.contains(&status) {
            bail!("invalid stage status: {status}");
        }
        self.conn()?.execute(
            "INSERT INTO stages(run_id, name, status, attempts, updated_at, output) VALUES (?, ?, ?, ?, ?, ?) \
             ON CONFLICT(run_id, name) DO UPDATE SET status=excluded.status, \
             attempts=stages.attempts + (CASE WHEN excluded.status='running' THEN 1 ELSE 0 END), \
             updated_at=excluded.updated_at, output=COALESCE(excluded.output, stages.output)",
            params![run_id, name, status, i64::from(status == "running"), now_iso(), output],
        )?;
        Ok(())
    }

    /// Run stages in order; `done` stages are skipped when resuming; a failing stage is marked
    /// `failed` and its error returned (a later call retries it).
    pub fn run_stages(
        &self,
        run_id: i64,
        stages: Vec<(&str, StageFn<'_>)>,
        resume: bool,
    ) -> Result<Vec<(String, String)>> {
        let mut outcome = Vec::new();
        for (name, mut run) in stages {
            if resume && self.stage_status(run_id, name)?.as_deref() == Some("done") {
                outcome.push((name.to_string(), "skipped".to_string()));
                continue;
            }
            self.set_stage(run_id, name, "running", None)?;
            match run() {
                Ok(out) => {
                    self.set_stage(run_id, name, "done", out.as_deref())?;
                    outcome.push((name.to_string(), "done".to_string()));
                }
                Err(e) => {
                    self.set_stage(run_id, name, "failed", None)?;
                    return Err(e);
                }
            }
        }
        Ok(outcome)
    }
}
