//! Group-wise affine weight quantization, ported from `scripts/quantize.py`.
//!
//! Numerics follow the Python original: quantization is computed in f32,
//! scales and biases are stored as f16, codes are rounded half-to-even, and a
//! constant group gets a scale of 1.0 so it still round-trips exactly.

use half::f16;
use std::collections::BTreeMap;
use thiserror::Error;

/// Bit widths the Python script accepts.
pub const SUPPORTED_BITS: [u8; 2] = [4, 8];
/// Default group size used by `scripts/quantize.py --group-size`.
pub const DEFAULT_GROUP_SIZE: usize = 64;

/// Name fragments that keep a tensor in float (norms and position tables).
const KEEP_FLOAT_TOKENS: [&str; 3] = ["norm", "layernorm", "position"];

#[derive(Debug, Error, PartialEq, Eq)]
pub enum QuantizeError {
    #[error("unsupported bits={0}; expected one of 4 or 8")]
    UnsupportedBits(u8),
    #[error("group_size must be positive, and even for 4-bit packing; got {0}")]
    InvalidGroupSize(usize),
    #[error("tensor data length {data} does not match shape {shape:?}")]
    ShapeMismatch { shape: Vec<usize>, data: usize },
    #[error("restored weights are missing tensor '{0}'")]
    MissingTensor(String),
    #[error("tensor '{name}' has {got} values after restore, expected {expected}")]
    LengthMismatch {
        name: String,
        expected: usize,
        got: usize,
    },
}

pub type Result<T> = std::result::Result<T, QuantizeError>;

/// A dense f32 tensor in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    /// Builds a tensor, checking that `data` holds exactly `prod(shape)` values.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(QuantizeError::ShapeMismatch {
                shape,
                data: data.len(),
            });
        }
        Ok(Self { shape, data })
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }
}

/// One quantized tensor: packed codes plus per-group f16 scale and bias.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedTensor {
    pub bits: u8,
    pub group_size: usize,
    /// Original (unpadded) shape, used to strip padding on restore.
    pub shape: Vec<usize>,
    /// `n_groups * packed_width()` codes, row-major by group.
    pub codes: Vec<u8>,
    /// One scale per group.
    pub scales: Vec<f16>,
    /// One bias (group minimum) per group.
    pub biases: Vec<f16>,
}

impl PackedTensor {
    pub fn n_groups(&self) -> usize {
        self.scales.len()
    }

    /// Bytes per group in `codes`: `group_size` for 8-bit, `group_size / 2` for 4-bit.
    pub fn packed_width(&self) -> usize {
        packed_width(self.bits, self.group_size)
    }

    /// Bytes this tensor occupies: packed codes plus f16 scales and biases.
    pub fn stored_bytes(&self) -> usize {
        self.codes.len() + 2 * (self.scales.len() + self.biases.len())
    }
}

fn packed_width(bits: u8, group_size: usize) -> usize {
    if bits == 4 {
        group_size / 2
    } else {
        group_size
    }
}

fn check_bits(bits: u8) -> Result<()> {
    if SUPPORTED_BITS.contains(&bits) {
        Ok(())
    } else {
        Err(QuantizeError::UnsupportedBits(bits))
    }
}

fn check_group_size(bits: u8, group_size: usize) -> Result<()> {
    if group_size == 0 || (bits == 4 && group_size % 2 != 0) {
        Err(QuantizeError::InvalidGroupSize(group_size))
    } else {
        Ok(())
    }
}

/// Quantizes one tensor into groups of `group_size` values.
pub fn quantize_array(w: &Tensor, bits: u8, group_size: usize) -> Result<PackedTensor> {
    check_bits(bits)?;
    check_group_size(bits, group_size)?;

    // Pad the flat data with zeros so it splits into whole groups.
    let mut flat = w.data.clone();
    let pad = (group_size - flat.len() % group_size) % group_size;
    flat.resize(flat.len() + pad, 0.0);

    let levels = ((1u32 << bits) - 1) as f32;
    let n_groups = flat.len() / group_size;
    let width = packed_width(bits, group_size);
    let mut codes = Vec::with_capacity(n_groups * width);
    let mut scales = Vec::with_capacity(n_groups);
    let mut biases = Vec::with_capacity(n_groups);
    let mut group_codes = vec![0u8; group_size];

    for group in flat.chunks_exact(group_size) {
        let lo = group.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut scale = (hi - lo) / levels;
        if scale == 0.0 {
            scale = 1.0;
        }
        for (code, &v) in group_codes.iter_mut().zip(group) {
            *code = ((v - lo) / scale).round_ties_even().clamp(0.0, levels) as u8;
        }
        if bits == 4 {
            codes.extend(group_codes.chunks_exact(2).map(|p| p[0] | (p[1] << 4)));
        } else {
            codes.extend_from_slice(&group_codes);
        }
        scales.push(f16::from_f32(scale));
        biases.push(f16::from_f32(lo));
    }

    Ok(PackedTensor {
        bits,
        group_size,
        shape: w.shape.clone(),
        codes,
        scales,
        biases,
    })
}

/// Restores a packed tensor to f32 and strips the padding added on quantize.
pub fn dequantize_array(p: &PackedTensor) -> Tensor {
    let width = p.packed_width();
    let n: usize = p.shape.iter().product();
    let mut out = Vec::with_capacity(p.n_groups() * p.group_size);

    for g in 0..p.n_groups() {
        let scale = p.scales[g].to_f32();
        let bias = p.biases[g].to_f32();
        let row = &p.codes[g * width..(g + 1) * width];
        if p.bits == 4 {
            for &byte in row {
                out.push((byte & 0x0F) as f32 * scale + bias);
                out.push((byte >> 4) as f32 * scale + bias);
            }
        } else {
            out.extend(row.iter().map(|&c| c as f32 * scale + bias));
        }
    }

    out.truncate(n);
    Tensor {
        shape: p.shape.clone(),
        data: out,
    }
}

/// True for 2-D+ tensors with at least one full group that are not norms or
/// position tables. Mirrors `should_quantize` in the Python script.
pub fn should_quantize(name: &str, t: &Tensor, group_size: usize) -> bool {
    if t.ndim() < 2 {
        return false;
    }
    let lowered = name.to_ascii_lowercase();
    if KEEP_FLOAT_TOKENS.iter().any(|tok| lowered.contains(tok)) {
        return false;
    }
    t.size() >= group_size
}

/// A stored entry: either quantized or kept in float.
#[derive(Debug, Clone, PartialEq)]
pub enum Stored {
    Quantized(PackedTensor),
    Float(Tensor),
}

impl Stored {
    pub fn stored_bytes(&self) -> usize {
        match self {
            Stored::Quantized(p) => p.stored_bytes(),
            Stored::Float(t) => 4 * t.size(),
        }
    }
}

/// Which tensors were quantized and which were kept in float.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantReport {
    pub bits: u8,
    pub group_size: usize,
    pub quantized: Vec<String>,
    pub kept: Vec<String>,
}

/// Worst-case reconstruction error across all tensors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorStats {
    pub min_cosine: f64,
    pub max_relative_error: f64,
}

/// Result of a full quantize-and-measure pass, like `quantize_npz` in Python.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantSummary {
    pub report: QuantReport,
    pub error: ErrorStats,
    pub input_bytes: usize,
    pub output_bytes: usize,
}

/// Quantizes every eligible tensor and keeps the rest in float.
pub fn quantize_weights(
    weights: &BTreeMap<String, Tensor>,
    bits: u8,
    group_size: usize,
) -> Result<(BTreeMap<String, Stored>, QuantReport)> {
    check_bits(bits)?;
    let mut out = BTreeMap::new();
    let mut report = QuantReport {
        bits,
        group_size,
        ..Default::default()
    };
    for (name, t) in weights {
        if should_quantize(name, t, group_size) {
            let packed = quantize_array(t, bits, group_size)?;
            out.insert(name.clone(), Stored::Quantized(packed));
            report.quantized.push(name.clone());
        } else {
            out.insert(name.clone(), Stored::Float(t.clone()));
            report.kept.push(name.clone());
        }
    }
    Ok((out, report))
}

/// Restores every entry of a quantized weight map to f32.
pub fn dequantize_weights(stored: &BTreeMap<String, Stored>) -> BTreeMap<String, Tensor> {
    stored
        .iter()
        .map(|(name, entry)| {
            let tensor = match entry {
                Stored::Quantized(p) => dequantize_array(p),
                Stored::Float(t) => t.clone(),
            };
            (name.clone(), tensor)
        })
        .collect()
}

/// Total bytes of a stored weight map.
pub fn total_bytes(stored: &BTreeMap<String, Stored>) -> usize {
    stored.values().map(Stored::stored_bytes).sum()
}

/// Worst cosine similarity and worst relative error between original and restored weights.
pub fn quantization_error(
    original: &BTreeMap<String, Tensor>,
    restored: &BTreeMap<String, Tensor>,
) -> Result<ErrorStats> {
    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f64;
    for (name, a) in original {
        let b = restored
            .get(name)
            .ok_or_else(|| QuantizeError::MissingTensor(name.clone()))?;
        if b.data.len() != a.data.len() {
            return Err(QuantizeError::LengthMismatch {
                name: name.clone(),
                expected: a.data.len(),
                got: b.data.len(),
            });
        }
        let (mut dot, mut norm_a2, mut norm_b2, mut diff2) = (0f64, 0f64, 0f64, 0f64);
        for (&x, &y) in a.data.iter().zip(&b.data) {
            let (x, y) = (x as f64, y as f64);
            dot += x * y;
            norm_a2 += x * x;
            norm_b2 += y * y;
            diff2 += (x - y) * (x - y);
        }
        let norm_a = norm_a2.sqrt();
        let denom = norm_a * norm_b2.sqrt();
        let cos = if denom != 0.0 { dot / denom } else { 1.0 };
        let rel = diff2.sqrt() / if norm_a != 0.0 { norm_a } else { 1.0 };
        worst_cos = worst_cos.min(cos);
        worst_rel = worst_rel.max(rel);
    }
    Ok(ErrorStats {
        min_cosine: worst_cos,
        max_relative_error: worst_rel,
    })
}

/// The `--min-cosine` gate from the CLI: passes when no threshold is set or the worst cosine meets it.
pub fn passes_cosine_gate(stats: &ErrorStats, min_cosine: Option<f64>) -> bool {
    min_cosine.map_or(true, |t| stats.min_cosine >= t)
}

/// Quantizes, restores and measures in one pass, mirroring `quantize_npz`.
pub fn quantize_and_measure(
    weights: &BTreeMap<String, Tensor>,
    bits: u8,
    group_size: usize,
) -> Result<(BTreeMap<String, Stored>, QuantSummary)> {
    let (stored, report) = quantize_weights(weights, bits, group_size)?;
    let restored = dequantize_weights(&stored);
    let error = quantization_error(weights, &restored)?;
    let input_bytes = weights.values().map(|t| 4 * t.size()).sum();
    let output_bytes = total_bytes(&stored);
    Ok((
        stored,
        QuantSummary {
            report,
            error,
            input_bytes,
            output_bytes,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic generator so tests do not need a random-number crate.
    struct Rng(u64);

    impl Rng {
        fn uniform(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }

        /// Approximately standard normal (Irwin-Hall with 12 uniforms).
        fn normal(&mut self) -> f32 {
            (0..12).map(|_| self.uniform()).sum::<f32>() - 6.0
        }

        fn tensor(&mut self, shape: &[usize]) -> Tensor {
            let n: usize = shape.iter().product();
            Tensor::new(shape.to_vec(), (0..n).map(|_| self.normal()).collect()).unwrap()
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    }

    fn encoder_fixture() -> BTreeMap<String, Tensor> {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut w = BTreeMap::new();
        w.insert(
            "embeddings.word_embeddings.weight".to_string(),
            rng.tensor(&[512, 128]),
        );
        w.insert(
            "encoder.layer.0.attention.query.weight".to_string(),
            rng.tensor(&[128, 128]),
        );
        w.insert(
            "encoder.layer.0.attention.query.bias".to_string(),
            rng.tensor(&[128]),
        );
        w.insert(
            "encoder.layer.0.output.LayerNorm.weight".to_string(),
            Tensor::new(vec![128], vec![1.0; 128]).unwrap(),
        );
        w
    }

    #[test]
    fn eight_bit_roundtrip_is_near_lossless() {
        let w = Rng(1).tensor(&[64, 256]);
        let restored = dequantize_array(&quantize_array(&w, 8, 64).unwrap());
        assert_eq!(restored.shape, w.shape);
        assert!(cosine(&w.data, &restored.data) >= 0.9999);
    }

    #[test]
    fn four_bit_roundtrip_meets_cosine_bound() {
        let w = Rng(1).tensor(&[64, 256]);
        let restored = dequantize_array(&quantize_array(&w, 4, 64).unwrap());
        assert_eq!(restored.shape, w.shape);
        assert!(cosine(&w.data, &restored.data) >= 0.99);
    }

    #[test]
    fn padding_is_stripped_on_restore() {
        // 15 values with group_size 64 forces 49 padding zeros.
        let w = Tensor::new(vec![3, 5], (0..15).map(|i| i as f32 * 0.25 - 1.0).collect()).unwrap();
        let packed = quantize_array(&w, 8, 64).unwrap();
        assert_eq!(packed.n_groups(), 1);
        let restored = dequantize_array(&packed);
        assert_eq!(restored.shape, vec![3, 5]);
        assert_eq!(restored.data.len(), 15);
    }

    #[test]
    fn constant_group_reconstructs_exactly() {
        // A flat group gets scale 1.0 and bias = value, so it comes back exactly.
        let w = Tensor::new(vec![64], vec![0.5; 64]).unwrap();
        let packed = quantize_array(&w, 8, 64).unwrap();
        assert_eq!(packed.scales[0].to_f32(), 1.0);
        assert_eq!(dequantize_array(&packed).data, w.data);
    }

    #[test]
    fn four_bit_packs_two_codes_per_byte() {
        let w = Rng(7).tensor(&[2, 64]);
        let packed = quantize_array(&w, 4, 64).unwrap();
        assert_eq!(packed.codes.len(), 128 / 2);
        assert_eq!(packed.n_groups(), 2);
    }

    #[test]
    fn rejects_unsupported_bits_and_group_sizes() {
        let w = Rng(3).tensor(&[4, 4]);
        assert_eq!(
            quantize_array(&w, 3, 64),
            Err(QuantizeError::UnsupportedBits(3))
        );
        assert_eq!(
            quantize_array(&w, 4, 5),
            Err(QuantizeError::InvalidGroupSize(5))
        );
        assert_eq!(
            quantize_array(&w, 8, 0),
            Err(QuantizeError::InvalidGroupSize(0))
        );
    }

    #[test]
    fn tensor_new_checks_shape() {
        assert!(matches!(
            Tensor::new(vec![2, 3], vec![0.0; 5]),
            Err(QuantizeError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn should_quantize_follows_python_rules() {
        let mat = Tensor::new(vec![8, 8], vec![0.0; 64]).unwrap();
        let vec1d = Tensor::new(vec![128], vec![0.0; 128]).unwrap();
        let small = Tensor::new(vec![4, 4], vec![0.0; 16]).unwrap();
        assert!(should_quantize("encoder.dense.weight", &mat, 64));
        assert!(!should_quantize("encoder.dense.bias", &vec1d, 64));
        assert!(!should_quantize("encoder.LayerNorm.weight", &mat, 64));
        assert!(!should_quantize("embeddings.position_embeddings", &mat, 64));
        assert!(!should_quantize("tiny.weight", &small, 64));
    }

    #[test]
    fn quantize_weights_splits_and_shrinks_payload() {
        let weights = encoder_fixture();
        let (stored, report) = quantize_weights(&weights, 8, 64).unwrap();
        assert!(report
            .quantized
            .contains(&"encoder.layer.0.attention.query.weight".to_string()));
        assert!(report
            .kept
            .contains(&"encoder.layer.0.output.LayerNorm.weight".to_string()));
        assert!(report
            .kept
            .contains(&"encoder.layer.0.attention.query.bias".to_string()));
        assert!(matches!(
            stored["embeddings.word_embeddings.weight"],
            Stored::Quantized(_)
        ));
        let float_bytes: usize = weights.values().map(|t| 4 * t.size()).sum();
        assert!(total_bytes(&stored) < float_bytes);
    }

    #[test]
    fn quantize_and_measure_reports_high_cosine_at_8_bits() {
        let weights = encoder_fixture();
        let (_, summary) = quantize_and_measure(&weights, 8, 64).unwrap();
        assert!(summary.error.min_cosine > 0.999);
        assert!(summary.output_bytes < summary.input_bytes);
    }

    #[test]
    fn cosine_gate_matches_cli_semantics() {
        let weights = encoder_fixture();
        let (_, summary) = quantize_and_measure(&weights, 4, 64).unwrap();
        assert!(passes_cosine_gate(&summary.error, None));
        assert!(passes_cosine_gate(&summary.error, Some(0.98)));
        assert!(!passes_cosine_gate(&summary.error, Some(0.99999)));
    }

    #[test]
    fn quantization_error_reports_missing_tensor() {
        let original = encoder_fixture();
        let restored = BTreeMap::new();
        assert!(matches!(
            quantization_error(&original, &restored),
            Err(QuantizeError::MissingTensor(_))
        ));
    }
}
