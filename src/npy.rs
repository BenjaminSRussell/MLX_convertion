//! Minimal, exact `.npy` / `.npz` reader and writer (numpy-compatible, stored zip entries).
//!
//! candle's own npz support cannot hold numpy unicode scalars (`<U..`, used for the `__tied__` map),
//! so the interchange layer lives here and `candle-core` is used for the model/tensor side
//! (see `tiny`).

use anyhow::{anyhow, bail, Context, Result};
use half::f16;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    F16(Vec<f16>),
    F64(Vec<f64>),
    U8(Vec<u8>),
    I64(Vec<i64>),
    /// 0-d numpy unicode scalar
    Str(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}

/// Insertion-ordered name -> array archive (same as a Python dict loaded from an npz).
pub type Weights = Vec<(String, Array)>;

impl Array {
    pub fn f32(shape: &[usize], v: Vec<f32>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), v.len());
        Array {
            shape: shape.to_vec(),
            data: Data::F32(v),
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn is_float(&self) -> bool {
        matches!(self.data, Data::F32(_) | Data::F16(_) | Data::F64(_))
    }
    /// numpy `str(arr.dtype)`
    pub fn dtype_name(&self) -> &'static str {
        match self.data {
            Data::F32(_) => "float32",
            Data::F16(_) => "float16",
            Data::F64(_) => "float64",
            Data::U8(_) => "uint8",
            Data::I64(_) => "int64",
            Data::Str(_) => "str",
        }
    }
    /// numpy `str(arr.shape)`: `(3, 4)`, `(5,)`, `()`
    pub fn shape_repr(&self) -> String {
        match self.shape.len() {
            0 => "()".into(),
            1 => format!("({},)", self.shape[0]),
            _ => format!(
                "({})",
                self.shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
    /// Little-endian bytes of the contiguous data (what `ndarray.tobytes()` returns).
    pub fn bytes(&self) -> Vec<u8> {
        match &self.data {
            Data::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::F16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::U8(v) => v.clone(),
            Data::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::Str(s) => s.chars().flat_map(|c| (c as u32).to_le_bytes()).collect(),
        }
    }
    /// Values as f32 (floats and small ints); strings are an error.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        Ok(match &self.data {
            Data::F32(v) => v.clone(),
            Data::F16(v) => v.iter().map(|x| x.to_f32()).collect(),
            Data::F64(v) => v.iter().map(|x| *x as f32).collect(),
            Data::U8(v) => v.iter().map(|x| *x as f32).collect(),
            Data::I64(v) => v.iter().map(|x| *x as f32).collect(),
            Data::Str(_) => bail!("cannot read a string array as numbers"),
        })
    }
    fn descr(&self) -> String {
        match &self.data {
            Data::F32(_) => "<f4".into(),
            Data::F16(_) => "<f2".into(),
            Data::F64(_) => "<f8".into(),
            Data::U8(_) => "|u1".into(),
            Data::I64(_) => "<i8".into(),
            Data::Str(s) => format!("<U{}", s.chars().count().max(1)),
        }
    }
}

/// Serialize one array as a version-1.0 `.npy` file image.
pub fn npy_bytes(a: &Array) -> Vec<u8> {
    let shape = match a.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", a.shape[0]),
        _ => format!(
            "({})",
            a.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        a.descr(),
        shape
    );
    // total (magic 6 + version 2 + len 2 + header + '\n') must be a multiple of 64
    let unpadded = 10 + header.len() + 1;
    let pad = (64 - unpadded % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + a.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    let mut body = a.bytes();
    if let Data::Str(s) = &a.data {
        if s.is_empty() {
            body = vec![0; 4]; // numpy stores '<U1' for the empty string
        }
    }
    out.extend_from_slice(&body);
    out
}

fn field<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let pat = format!("'{key}':");
    let i = header
        .find(&pat)
        .ok_or_else(|| anyhow!("npy header missing {key}"))?;
    Ok(header[i + pat.len()..].trim_start())
}

/// Parse a `.npy` file image.
pub fn parse_npy(buf: &[u8]) -> Result<Array> {
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
        bail!("not an npy file");
    }
    let (hlen, hstart) = match buf[6] {
        1 => (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10),
        2 | 3 => {
            if buf.len() < 12 {
                bail!("truncated npy header");
            }
            (
                u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize,
                12,
            )
        }
        v => bail!("unsupported npy version {v}"),
    };
    let header = std::str::from_utf8(
        buf.get(hstart..hstart + hlen)
            .ok_or_else(|| anyhow!("truncated npy header"))?,
    )?;
    let body = &buf[hstart + hlen..];
    let descr = {
        let f = field(header, "descr")?;
        let q = f.chars().next().ok_or_else(|| anyhow!("bad descr"))?;
        if q != '\'' && q != '"' {
            bail!("bad descr");
        }
        let rest = &f[q.len_utf8()..];
        let end = rest.find(q).ok_or_else(|| anyhow!("bad descr"))?;
        rest[..end].to_string()
    };
    if !field(header, "fortran_order")?.starts_with("False") {
        bail!("fortran-ordered arrays are not supported");
    }
    let shape: Vec<usize> = {
        let f = field(header, "shape")?;
        let inner = f.strip_prefix('(').ok_or_else(|| anyhow!("bad shape"))?;
        let end = inner.find(')').ok_or_else(|| anyhow!("bad shape"))?;
        inner[..end]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<usize>()
                    .map_err(|e| anyhow!("bad shape dim {s}: {e}"))
            })
            .collect::<Result<_>>()?
    };
    let n: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow!("npy shape {shape:?} is too large"))?;
    let need = |sz: usize| -> Result<()> {
        let bytes = n
            .checked_mul(sz)
            .ok_or_else(|| anyhow!("npy shape {shape:?} is too large"))?;
        if body.len() < bytes {
            bail!("npy body too short: {} < {}", body.len(), bytes);
        }
        Ok(())
    };
    let data = match descr.as_str() {
        "<f4" => {
            need(4)?;
            Data::F32(
                (0..n)
                    .map(|i| f32::from_le_bytes(body[i * 4..i * 4 + 4].try_into().unwrap()))
                    .collect(),
            )
        }
        "<f2" => {
            need(2)?;
            Data::F16(
                (0..n)
                    .map(|i| f16::from_le_bytes(body[i * 2..i * 2 + 2].try_into().unwrap()))
                    .collect(),
            )
        }
        "<f8" => {
            need(8)?;
            Data::F64(
                (0..n)
                    .map(|i| f64::from_le_bytes(body[i * 8..i * 8 + 8].try_into().unwrap()))
                    .collect(),
            )
        }
        "|u1" | "<u1" => Data::U8(body[..n].to_vec()),
        "<i8" => {
            need(8)?;
            Data::I64(
                (0..n)
                    .map(|i| i64::from_le_bytes(body[i * 8..i * 8 + 8].try_into().unwrap()))
                    .collect(),
            )
        }
        d if d.starts_with("<U") && shape.is_empty() => {
            let chars: usize = d[2..].parse().context("bad <U width")?;
            if chars.checked_mul(4).is_none_or(|bytes| body.len() < bytes) {
                bail!("npy string body too short");
            }
            let s: String = (0..chars)
                .map(|i| u32::from_le_bytes(body[i * 4..i * 4 + 4].try_into().unwrap()))
                .take_while(|&c| c != 0)
                .filter_map(char::from_u32)
                .collect();
            Data::Str(s)
        }
        d => bail!("unsupported dtype {d}"),
    };
    Ok(Array { shape, data })
}

pub fn read_npz(path: &Path) -> Result<Weights> {
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut zip = zip::ZipArchive::new(f)
        .with_context(|| format!("{} is not a valid npz", path.display()))?;
    let mut out = Vec::new();
    for i in 0..zip.len() {
        let mut e = zip.by_index(i)?;
        let name = e.name()?.to_string();
        let mut buf = Vec::new();
        e.read_to_end(&mut buf)?;
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        out.push((
            key,
            parse_npy(&buf).with_context(|| format!("entry {name}"))?,
        ));
    }
    Ok(out)
}

/// Write like `numpy.savez` (uncompressed). Returns the path actually written
/// (numpy appends `.npz` when the suffix is missing).
pub fn write_npz(path: &Path, w: &Weights) -> Result<std::path::PathBuf> {
    let path = if path.extension().is_some_and(|e| e == "npz") {
        path.to_path_buf()
    } else {
        let mut s = path.as_os_str().to_owned();
        s.push(".npz");
        s.into()
    };
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let f = std::fs::File::create(&path)?;
    let mut zip = zip::ZipWriter::new(f);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored)
        .large_file(true);
    for (name, a) in w {
        zip.start_file(format!("{name}.npy"), opts)?;
        zip.write_all(&npy_bytes(a))?;
    }
    zip.finish()?;
    Ok(path)
}

pub fn get<'a>(w: &'a Weights, name: &str) -> Option<&'a Array> {
    w.iter().find(|(k, _)| k == name).map(|(_, a)| a)
}
