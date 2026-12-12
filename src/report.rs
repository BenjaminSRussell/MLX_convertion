//! Gate report across recent runs (port of `scripts/report_gates.py`).

use crate::registry::Run;

pub const GATES: [&str; 4] = ["layer", "task", "parity", "performance"];

fn cell(v: Option<f64>) -> &'static str {
    match v {
        None => "-",
        Some(x) if x >= 1.0 => "PASS",
        Some(_) => "FAIL",
    }
}

/// Table lines plus whether any listed run failed.
pub fn build_report(runs: &[Run]) -> (Vec<String>, bool) {
    let mut head = format!("{:>4}  {:<36} {:<7} ", "id", "model", "status");
    head += &GATES
        .iter()
        .map(|g| format!("{g:<11}"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut lines = vec![head];
    let mut any_failed = false;
    for r in runs {
        any_failed |= r.status == "failed";
        let model: String = r.model_id.chars().take(36).collect();
        let cells = GATES
            .iter()
            .map(|g| {
                format!(
                    "{:<11}",
                    cell(r.metrics.get(&format!("gate_{g}")).copied().flatten())
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        lines.push(format!(
            "{:>4}  {:<36} {:<7} {}",
            r.id, model, r.status, cells
        ));
    }
    (lines, any_failed)
}
