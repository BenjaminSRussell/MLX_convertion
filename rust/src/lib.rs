//! Rust port of `scripts/quantize.py` (phase 1: in-memory quantization math).
//!
//! Same scheme as `mlx.core.quantize`: each tensor is flattened and split into
//! groups of `group_size` values. Every group stores an f16 `scale` and `bias`
//! plus unsigned `bits`-bit codes; 4-bit codes are packed two per byte.

pub mod quantize;

pub use quantize::{
    dequantize_array, dequantize_weights, passes_cosine_gate, quantization_error,
    quantize_and_measure, quantize_array, quantize_weights, should_quantize, total_bytes,
    ErrorStats, PackedTensor, QuantReport, QuantSummary, QuantizeError, Stored, Tensor,
    DEFAULT_GROUP_SIZE, SUPPORTED_BITS,
};
