//! Group-wise affine weight quantization (int4 / int8), a bit-exact port of `scripts/quantize.py`.

use crate::npy::{get, read_npz, write_npz, Array, Data, Weights};
use anyhow::{anyhow, bail, Result};
use half::f16;
use serde_json::{json, Value};
use std::path::Path;

pub const SUPPORTED_BITS: [u32; 2] = [4, 8];
pub const QUANT_SUFFIXES: [&str; 4] = ["__q", "__scales", "__biases", "__shape"];

#[derive(Debug)]
pub struct Packed {
    pub q: Array,
    pub scales: Array,
    pub biases: Array,
    pub shape: Array,
}

fn check_bits(bits: u32) -> Result<()> {
    if !SUPPORTED_BITS.contains(&bits) {
        bail!("unsupported bits={bits}; expected one of {SUPPORTED_BITS:?}");
    }
    Ok(())
}

// numpy's min/max propagate NaN
fn nan_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.min(b)
    }
}
fn nan_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

pub fn quantize_array(w: &Array, bits: u32, group_size: usize) -> Result<Packed> {
    check_bits(bits)?;
    if group_size == 0 || (bits == 4 && group_size & 1 == 1) {
        bail!("group_size must be positive (and even for 4-bit), got {group_size}");
    }
    let mut flat = w.to_f32()?;
    let pad = (group_size - flat.len() % group_size) % group_size;
    flat.extend(std::iter::repeat_n(0.0f32, pad));
    let levels = ((1u32 << bits) - 1) as f32;
    let ngroups = flat.len() / group_size;
    let per = if bits == 4 {
        group_size / 2
    } else {
        group_size
    };
    let mut q = Vec::with_capacity(ngroups * per);
    let mut scales = Vec::with_capacity(ngroups);
    let mut biases = Vec::with_capacity(ngroups);
    for g in flat.chunks_exact(group_size) {
        let lo = g.iter().copied().fold(g[0], nan_min);
        let hi = g.iter().copied().fold(g[0], nan_max);
        let mut scale = (hi - lo) / levels;
        if scale == 0.0 {
            scale = 1.0;
        }
        let codes: Vec<u8> = g
            .iter()
            .map(|x| ((x - lo) / scale).round_ties_even().clamp(0.0, levels) as u8)
            .collect();
        if bits == 4 {
            q.extend((0..group_size / 2).map(|i| codes[2 * i] | (codes[2 * i + 1] << 4)));
        } else {
            q.extend(codes);
        }
        scales.push(f16::from_f32(scale));
        biases.push(f16::from_f32(lo));
    }
    Ok(Packed {
        q: Array {
            shape: vec![ngroups, per],
            data: Data::U8(q),
        },
        scales: Array {
            shape: vec![ngroups, 1],
            data: Data::F16(scales),
        },
        biases: Array {
            shape: vec![ngroups, 1],
            data: Data::F16(biases),
        },
        shape: Array {
            shape: vec![w.ndim()],
            data: Data::I64(w.shape.iter().map(|d| *d as i64).collect()),
        },
    })
}

pub fn dequantize_array(p: &Packed, bits: u32) -> Result<Array> {
    check_bits(bits)?;
    let Data::U8(codes) = &p.q.data else {
        bail!("q must be uint8")
    };
    let sc = p.scales.to_f32()?;
    let bi = p.biases.to_f32()?;
    let Data::I64(shape) = &p.shape.data else {
        bail!("shape must be int64")
    };
    let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
    let per = *p.q.shape.get(1).ok_or_else(|| anyhow!("q must be 2-D"))?;
    let gs = if bits == 4 { per * 2 } else { per };
    let ngroups = p.q.shape[0];
    if sc.len() != ngroups || bi.len() != ngroups {
        bail!("scales/biases do not match the number of groups");
    }
    let mut vals = Vec::with_capacity(ngroups * gs);
    for (gi, row) in codes.chunks_exact(per.max(1)).enumerate() {
        let (s, b) = (sc[gi], bi[gi]);
        if bits == 4 {
            for byte in row {
                vals.push((byte & 0x0f) as f32 * s + b);
                vals.push((byte >> 4) as f32 * s + b);
            }
        } else {
            vals.extend(row.iter().map(|c| *c as f32 * s + b));
        }
    }
    let n: usize = shape.iter().product();
    if vals.len() < n {
        bail!(
            "packed data holds {} values but shape needs {n}",
            vals.len()
        );
    }
    vals.truncate(n);
    Ok(Array {
        shape,
        data: Data::F32(vals),
    })
}

/// Quantize 2-D+ float weight matrices; keep norms/biases/positions in float.
pub fn should_quantize(name: &str, arr: &Array, group_size: usize) -> bool {
    if arr.ndim() < 2 || !arr.is_float() {
        return false;
    }
    let l = name.to_lowercase();
    if ["norm", "layernorm", "position"]
        .iter()
        .any(|t| l.contains(t))
    {
        return false;
    }
    arr.len() >= group_size
}

pub struct QuantMeta {
    pub bits: u32,
    pub group_size: usize,
    pub quantized: Vec<String>,
    pub kept: Vec<String>,
}

pub fn quantize_weights(w: &Weights, bits: u32, group_size: usize) -> Result<(Weights, QuantMeta)> {
    check_bits(bits)?;
    let (mut out, mut quantized, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    for (name, arr) in w {
        if should_quantize(name, arr, group_size) {
            let p = quantize_array(arr, bits, group_size)?;
            out.push((format!("{name}__q"), p.q));
            out.push((format!("{name}__scales"), p.scales));
            out.push((format!("{name}__biases"), p.biases));
            out.push((format!("{name}__shape"), p.shape));
            quantized.push(name.clone());
        } else {
            out.push((name.clone(), arr.clone()));
            kept.push(name.clone());
        }
    }
    Ok((
        out,
        QuantMeta {
            bits,
            group_size,
            quantized,
            kept,
        },
    ))
}

pub fn dequantize_weights(q: &Weights, bits: u32) -> Result<Weights> {
    let mut out = Vec::new();
    for (k, _) in q {
        if let Some(base) = k.strip_suffix("__q") {
            let part = |s: &str| {
                get(q, &format!("{base}__{s}"))
                    .cloned()
                    .ok_or_else(|| anyhow!("missing {base}__{s}"))
            };
            let p = Packed {
                q: part("q")?,
                scales: part("scales")?,
                biases: part("biases")?,
                shape: part("shape")?,
            };
            out.push((base.to_string(), dequantize_array(&p, bits)?));
        }
    }
    for (k, v) in q {
        if !QUANT_SUFFIXES.iter().any(|s| k.ends_with(s)) {
            out.push((k.clone(), v.clone()));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
pub struct QuantError {
    pub min_cosine: f64,
    pub max_relative_error: f64,
}

/// Worst per-tensor cosine similarity / relative L2 error. Non-numeric entries (e.g. the `__tied__`
/// string map) are skipped; the original raised `ValueError` on them.
pub fn quantization_error(original: &Weights, restored: &Weights) -> Result<QuantError> {
    let (mut worst_cos, mut worst_rel) = (1.0f64, 0.0f64);
    for (name, a) in original {
        if matches!(a.data, Data::Str(_)) {
            continue;
        }
        let b = get(restored, name).ok_or_else(|| anyhow!("restored weights lack {name}"))?;
        let (a, b) = (a.to_f32()?, b.to_f32()?);
        let dot: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let na = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nb = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nd = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let denom = na * nb;
        let cos = if denom != 0.0 { dot / denom } else { 1.0 };
        let rel = nd / if na != 0.0 { na } else { 1.0 };
        worst_cos = worst_cos.min(cos);
        worst_rel = worst_rel.max(rel);
    }
    Ok(QuantError {
        min_cosine: worst_cos,
        max_relative_error: worst_rel,
    })
}

/// `quantize_npz`: returns the metadata object (same keys as the Python version).
pub fn quantize_npz(
    src: &Path,
    dst: &Path,
    bits: u32,
    group_size: usize,
) -> Result<(QuantMeta, QuantError, Value)> {
    let weights = read_npz(src)?;
    let (q, meta) = quantize_weights(&weights, bits, group_size)?;
    let written = write_npz(dst, &q)?;
    let restored = dequantize_weights(&q, bits)?;
    let err = quantization_error(&weights, &restored)?;
    let v = json!({
        "bits": meta.bits, "group_size": meta.group_size,
        "quantized": meta.quantized, "kept": meta.kept,
        "min_cosine": err.min_cosine, "max_relative_error": err.max_relative_error,
        "input_bytes": std::fs::metadata(src)?.len(), "output_bytes": std::fs::metadata(written)?.len(),
    });
    Ok((meta, err, v))
}
