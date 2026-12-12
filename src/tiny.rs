//! A tiny, randomly initialised transformer encoder block run with `candle-core`.
//!
//! No real model weights are ever downloaded: this deterministic stand-in has the same weight
//! layout and naming as a BERT-style encoder, so the whole optimize -> quantize -> verify pipeline
//! (and a quantized-vs-float forward-pass parity check) can be proven end to end in CI.

use crate::npy::{get, Array, Weights};
use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor, D};

pub const VOCAB: usize = 100;
pub const HIDDEN: usize = 64;
pub const FFN: usize = 128;

/// xorshift64* -> roughly N(0, 1) by summing uniforms (deterministic, dependency-free).
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        (0..12).map(|_| self.uniform()).sum::<f32>() - 6.0
    }
    fn matrix(&mut self, shape: &[usize], scale: f32) -> Array {
        let n = shape.iter().product();
        Array::f32(shape, (0..n).map(|_| self.normal() * scale).collect())
    }
}

/// Weights of a 1-layer encoder (+ a tied `lm_head` and a junk optimizer tensor to be dropped).
pub fn tiny_encoder_weights(seed: u64) -> Weights {
    let mut r = Rng(seed.max(1));
    let emb = r.matrix(&[VOCAB, HIDDEN], 0.5);
    let mut w: Weights = vec![
        ("embeddings.word_embeddings.weight".into(), emb.clone()),
        ("lm_head.weight".into(), emb),
    ];
    for n in ["query", "key", "value"] {
        w.push((
            format!("encoder.layer.0.attention.{n}.weight"),
            r.matrix(&[HIDDEN, HIDDEN], 0.2),
        ));
        w.push((
            format!("encoder.layer.0.attention.{n}.bias"),
            r.matrix(&[HIDDEN], 0.1),
        ));
    }
    w.push((
        "encoder.layer.0.attention.output.dense.weight".into(),
        r.matrix(&[HIDDEN, HIDDEN], 0.2),
    ));
    w.push((
        "encoder.layer.0.intermediate.dense.weight".into(),
        r.matrix(&[FFN, HIDDEN], 0.2),
    ));
    w.push((
        "encoder.layer.0.output.dense.weight".into(),
        r.matrix(&[HIDDEN, FFN], 0.2),
    ));
    w.push((
        "encoder.layer.0.output.LayerNorm.weight".into(),
        Array::f32(&[HIDDEN], vec![1.0; HIDDEN]),
    ));
    w.push((
        "encoder.layer.0.output.LayerNorm.bias".into(),
        Array::f32(&[HIDDEN], vec![0.0; HIDDEN]),
    ));
    w.push((
        "optimizer.state.0.exp_avg".into(),
        Array::f32(&[4, 4], vec![0.0; 16]),
    ));
    w
}

fn tensor(w: &Weights, name: &str) -> Result<Tensor> {
    let a = get(w, name).ok_or_else(|| anyhow!("missing weight {name}"))?;
    if !a.is_float() {
        return Err(anyhow!("{name} is not a float tensor"));
    }
    Ok(Tensor::from_vec(
        a.to_f32()?,
        a.shape.clone(),
        &Device::Cpu,
    )?)
}

fn layer_norm(x: &Tensor, g: &Tensor, b: &Tensor) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let c = x.broadcast_sub(&mean)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(c.broadcast_div(&(var + 1e-5)?.sqrt()?)?
        .broadcast_mul(g)?
        .broadcast_add(b)?)
}

fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = x.matmul(&w.t()?)?;
    Ok(match b {
        Some(b) => y.broadcast_add(b)?,
        None => y,
    })
}

/// Forward pass over token ids; returns the flattened `[seq, hidden]` output.
pub fn forward(w: &Weights, ids: &[u32]) -> Result<Vec<f32>> {
    let dev = Device::Cpu;
    let ids_t = Tensor::new(ids, &dev)?;
    let x = tensor(w, "embeddings.word_embeddings.weight")?.index_select(&ids_t, 0)?;
    let p = "encoder.layer.0";
    let q = linear(
        &x,
        &tensor(w, &format!("{p}.attention.query.weight"))?,
        Some(&tensor(w, &format!("{p}.attention.query.bias"))?),
    )?;
    let k = linear(
        &x,
        &tensor(w, &format!("{p}.attention.key.weight"))?,
        Some(&tensor(w, &format!("{p}.attention.key.bias"))?),
    )?;
    let v = linear(
        &x,
        &tensor(w, &format!("{p}.attention.value.weight"))?,
        Some(&tensor(w, &format!("{p}.attention.value.bias"))?),
    )?;
    let scores = (q.matmul(&k.t()?)? / (HIDDEN as f64).sqrt())?;
    let attn = candle_core::D::Minus1;
    let probs = {
        let m = scores.max_keepdim(attn)?;
        let e = scores.broadcast_sub(&m)?.exp()?;
        e.broadcast_div(&e.sum_keepdim(attn)?)?
    };
    let ctx = probs.matmul(&v)?;
    let attn_out = linear(
        &ctx,
        &tensor(w, &format!("{p}.attention.output.dense.weight"))?,
        None,
    )?;
    let g = tensor(w, &format!("{p}.output.LayerNorm.weight"))?;
    let b = tensor(w, &format!("{p}.output.LayerNorm.bias"))?;
    let h = layer_norm(&(x + attn_out)?, &g, &b)?;
    let ff = linear(
        &h,
        &tensor(w, &format!("{p}.intermediate.dense.weight"))?,
        None,
    )?
    .gelu()?;
    let ff = linear(&ff, &tensor(w, &format!("{p}.output.dense.weight"))?, None)?;
    Ok(layer_norm(&(h + ff)?, &g, &b)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let n = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let d = n(a) * n(b);
    if d == 0.0 {
        1.0
    } else {
        dot / d
    }
}
