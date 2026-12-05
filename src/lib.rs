//! `mlxconv`: Rust port of the MLX_convertion weight tooling.
//!
//! Optimize -> quantize -> artifact metadata -> quality gate -> run registry, with numerically
//! identical results to the original Python (see `tests/golden`).

pub mod artifacts;
pub mod dataset_lock;
pub mod gate;
pub mod npy;
pub mod optimize;
pub mod pipeline;
pub mod publish;
pub mod pyjson;
pub mod quant;
pub mod registry;
pub mod report;
pub mod tiny;
