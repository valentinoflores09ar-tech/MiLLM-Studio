//! Descuantizacion y operaciones sobre pesos GGML (F32, F16, Q4_0, Q8_0).
//!
//! El formato de pesos es el que exporta `millm_studio/export_gguf.py`:
//! - F32: 4 bytes por elemento little-endian.
//! - F16: `half::f16` little-endian.
//! - Q8_0: bloques de 32 elementos: `d: f16` + `qs: [i8; 32]`; `w = d * qs`.
//! - Q4_0: bloques de 32 elementos: `d: f16` + `qs: [u8; 16]`; nibble bajo =
//!   elementos 0..16, nibble alto = elementos 16..32; `w = d * (q - 8)`.
//!
//! Las matrices se almacenan por filas (equivalente a `Linear(out, in)` de
//! PyTorch): `rows = out_features`, `cols = in_features`.

use std::sync::OnceLock;

use half::f16;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, __m256, _mm256_castps256_ps128, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32,
    _mm256_cvtepu8_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
    _mm256_set1_epi32, _mm256_setzero_ps, _mm256_sub_epi32, _mm_add_ps, _mm_add_ss,
    _mm_and_si128, _mm_cvtss_f32, _mm_loadl_epi64, _mm_loadu_si128, _mm_set1_epi8,
    _mm_shuffle_ps, _mm_srli_epi16, _mm_unpackhi_epi64,
};

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q8_0: u32 = 8;

pub const QK: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 2 + 32;
const Q4_0_BLOCK_BYTES: usize = 2 + 16;
const PARALLEL_MATVEC_MIN_ROWS: usize = 256;
const DEFAULT_MAX_THREADS: usize = 4;
const LOW_RAM_THRESHOLD_MB: u64 = 4 * 1024;
const MAX_CONFIGURED_THREADS: usize = 64;

fn resolve_thread_count() -> usize {
    if let Ok(raw) = std::env::var("MILLM_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(MAX_CONFIGURED_THREADS);
            }
        }
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let total_ram_mb = crate::copilot::tools::detect_hardware().total_ram_mb;
    let is_constrained = cores <= 2 || total_ram_mb.is_some_and(|mb| mb <= LOW_RAM_THRESHOLD_MB);
    if is_constrained {
        cores.clamp(1, 2)
    } else {
        cores.clamp(1, DEFAULT_MAX_THREADS)
    }
}

fn matvec_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(resolve_thread_count)
}

fn matvec_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = matvec_threads();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("millm-mv-{i}"))
            .build()
            .unwrap_or_else(|_| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("rayon pool con 1 hilo debe construirse")
            })
    })
}

pub fn type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q8_0 => "Q8_0",
        _ => "desconocido",
    }
}

pub fn is_supported(ggml_type: u32) -> bool {
    matches!(
        ggml_type,
        GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_Q4_0 | GGML_TYPE_Q8_0
    )
}

/// Cantidad de bytes que ocupa un tensor con `n_elements` elementos.
pub fn tensor_nbytes(ggml_type: u32, n_elements: u64) -> Result<u64, String> {
    let nbytes = match ggml_type {
        GGML_TYPE_F32 => n_elements.checked_mul(4),
        GGML_TYPE_F16 => n_elements.checked_mul(2),
        GGML_TYPE_Q8_0 => {
            if !n_elements.is_multiple_of(QK as u64) {
                return Err(format!(
                    "Q8_0 requiere cantidad de elementos multiplo de {QK} (recibido: {n_elements})"
                ));
            }
            (n_elements / QK as u64).checked_mul(Q8_0_BLOCK_BYTES as u64)
        }
        GGML_TYPE_Q4_0 => {
            if !n_elements.is_multiple_of(QK as u64) {
                return Err(format!(
                    "Q4_0 requiere cantidad de elementos multiplo de {QK} (recibido: {n_elements})"
                ));
            }
            (n_elements / QK as u64).checked_mul(Q4_0_BLOCK_BYTES as u64)
        }
        other => {
            return Err(format!(
                "tipo GGML {other} no soportado (soportados: F32=0, F16=1, Q4_0=2, Q8_0=8)"
            ))
        }
    };
    nbytes.ok_or_else(|| format!("desbordamiento de tamanio para tensor de {n_elements} elementos"))
}

/// Bytes por fila de una matriz de `cols` columnas.
pub fn row_stride(ggml_type: u32, cols: usize) -> Result<usize, String> {
    match ggml_type {
        GGML_TYPE_F32 => cols
            .checked_mul(4)
            .ok_or_else(|| "desbordamiento en row_stride F32".to_string()),
        GGML_TYPE_F16 => cols
            .checked_mul(2)
            .ok_or_else(|| "desbordamiento en row_stride F16".to_string()),
        GGML_TYPE_Q8_0 => {
            if !cols.is_multiple_of(QK) {
                return Err(format!(
                    "Q8_0 requiere columnas multiplo de {QK} (recibido: {cols})"
                ));
            }
            Ok((cols / QK) * Q8_0_BLOCK_BYTES)
        }
        GGML_TYPE_Q4_0 => {
            if !cols.is_multiple_of(QK) {
                return Err(format!(
                    "Q4_0 requiere columnas multiplo de {QK} (recibido: {cols})"
                ));
            }
            Ok((cols / QK) * Q4_0_BLOCK_BYTES)
        }
        other => Err(format!(
            "tipo GGML {other} no soportado (soportados: F32=0, F16=1, Q4_0=2, Q8_0=8)"
        )),
    }
}

#[inline]
fn read_f16_le(bytes: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}

#[inline]
fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Descuantiza un vector de `out.len()` elementos en representacion lineal.
pub fn dequantize(ggml_type: u32, bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    match ggml_type {
        GGML_TYPE_F32 => {
            if bytes.len() < n * 4 {
                return Err(format!(
                    "F32: se esperaban {} bytes para {n} elementos y hay {}",
                    n * 4,
                    bytes.len()
                ));
            }
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = read_f32_le(&bytes[i * 4..i * 4 + 4]);
            }
            Ok(())
        }
        GGML_TYPE_F16 => {
            if bytes.len() < n * 2 {
                return Err(format!(
                    "F16: se esperaban {} bytes para {n} elementos y hay {}",
                    n * 2,
                    bytes.len()
                ));
            }
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = read_f16_le(&bytes[i * 2..i * 2 + 2]);
            }
            Ok(())
        }
        GGML_TYPE_Q8_0 => {
            if !n.is_multiple_of(QK) {
                return Err(format!(
                    "Q8_0: cantidad de elementos ({n}) no multiple de {QK}"
                ));
            }
            let need = (n / QK) * Q8_0_BLOCK_BYTES;
            if bytes.len() < need {
                return Err(format!(
                    "Q8_0: se esperaban {need} bytes para {n} elementos y hay {}",
                    bytes.len()
                ));
            }
            for (b, block) in bytes[..need]
                .as_chunks::<Q8_0_BLOCK_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let d = read_f16_le(&block[0..2]);
                let qs = &block[2..];
                let base = b * QK;
                for i in 0..QK {
                    out[base + i] = d * (qs[i] as i8) as f32;
                }
            }
            Ok(())
        }
        GGML_TYPE_Q4_0 => {
            if !n.is_multiple_of(QK) {
                return Err(format!(
                    "Q4_0: cantidad de elementos ({n}) no multiple de {QK}"
                ));
            }
            let need = (n / QK) * Q4_0_BLOCK_BYTES;
            if bytes.len() < need {
                return Err(format!(
                    "Q4_0: se esperaban {need} bytes para {n} elementos y hay {}",
                    bytes.len()
                ));
            }
            for (b, block) in bytes[..need]
                .as_chunks::<Q4_0_BLOCK_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let d = read_f16_le(&block[0..2]);
                let qs = &block[2..];
                let base = b * QK;
                for j in 0..16 {
                    let byte = qs[j];
                    let lo = (byte & 0x0f) as i32 - 8;
                    let hi = ((byte >> 4) & 0x0f) as i32 - 8;
                    out[base + j] = d * lo as f32;
                    out[base + 16 + j] = d * hi as f32;
                }
            }
            Ok(())
        }
        other => Err(format!(
            "tipo GGML {other} no soportado (soportados: F32=0, F16=1, Q4_0=2, Q8_0=8)"
        )),
    }
}

#[inline]
fn dot_f32_unrolled(row: &[u8], x: &[f32]) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let n_chunks = x_chunks.len();
    for (ci, xv) in x_chunks.iter().enumerate() {
        let base = ci * 16;
        a0 += read_f32_le(&row[base..base + 4]) * xv[0];
        a1 += read_f32_le(&row[base + 4..base + 8]) * xv[1];
        a2 += read_f32_le(&row[base + 8..base + 12]) * xv[2];
        a3 += read_f32_le(&row[base + 12..base + 16]) * xv[3];
    }
    let tail_base = n_chunks * 16;
    for (j, &xv) in x_rem.iter().enumerate() {
        let off = tail_base + j * 4;
        a0 += read_f32_le(&row[off..off + 4]) * xv;
    }
    (a0 + a1) + (a2 + a3)
}

#[inline]
fn dot_f16_unrolled(row: &[u8], x: &[f32]) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let n_chunks = x_chunks.len();
    for (ci, xv) in x_chunks.iter().enumerate() {
        let base = ci * 8;
        a0 += read_f16_le(&row[base..base + 2]) * xv[0];
        a1 += read_f16_le(&row[base + 2..base + 4]) * xv[1];
        a2 += read_f16_le(&row[base + 4..base + 6]) * xv[2];
        a3 += read_f16_le(&row[base + 6..base + 8]) * xv[3];
    }
    let tail_base = n_chunks * 8;
    for (j, &xv) in x_rem.iter().enumerate() {
        let off = tail_base + j * 2;
        a0 += read_f16_le(&row[off..off + 2]) * xv;
    }
    (a0 + a1) + (a2 + a3)
}

#[inline]
fn dot_q8_0_unrolled(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (block, xb) in row
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QK>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let qs = &block[2..];
        let (mut b0, mut b1, mut b2, mut b3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut i = 0usize;
        while i < QK {
            b0 += (qs[i] as i8) as f32 * xb[i];
            b1 += (qs[i + 1] as i8) as f32 * xb[i + 1];
            b2 += (qs[i + 2] as i8) as f32 * xb[i + 2];
            b3 += (qs[i + 3] as i8) as f32 * xb[i + 3];
            i += 4;
        }
        acc += d * ((b0 + b1) + (b2 + b3));
    }
    acc
}

#[inline]
fn dot_q4_0_unrolled(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (block, xb) in row
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QK>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let qs = &block[2..];
        let (mut b0, mut b1, mut b2, mut b3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut j = 0usize;
        while j < 16 {
            let byte0 = qs[j];
            let byte1 = qs[j + 1];
            let byte2 = qs[j + 2];
            let byte3 = qs[j + 3];
            b0 += ((byte0 & 0x0f) as i32 - 8) as f32 * xb[j]
                + (((byte0 >> 4) & 0x0f) as i32 - 8) as f32 * xb[j + 16];
            b1 += ((byte1 & 0x0f) as i32 - 8) as f32 * xb[j + 1]
                + (((byte1 >> 4) & 0x0f) as i32 - 8) as f32 * xb[j + 17];
            b2 += ((byte2 & 0x0f) as i32 - 8) as f32 * xb[j + 2]
                + (((byte2 >> 4) & 0x0f) as i32 - 8) as f32 * xb[j + 18];
            b3 += ((byte3 & 0x0f) as i32 - 8) as f32 * xb[j + 3]
                + (((byte3 >> 4) & 0x0f) as i32 - 8) as f32 * xb[j + 19];
            j += 4;
        }
        acc += d * ((b0 + b1) + (b2 + b3));
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
///
/// The caller must ensure the CPU supports `avx2` and `fma`.
unsafe fn hsum_m256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_shuffle_ps(sum128, sum128, 0b01_00_11_10);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 0b00_00_00_01);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
///
/// The caller must ensure:
/// 1. The CPU supports `avx2` and `fma`.
/// 2. `row.len() >= x.len() * 4`.
unsafe fn dot_f32_avx2_fma(row: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= cols {
        // SAFETY: `i + 16 <= cols` and `row.len() >= cols * 4`, so both 32-byte
        // windows in `row` and `x` are in bounds; `_mm256_loadu_ps` allows unaligned loads.
        let w0 = _mm256_loadu_ps(row[i * 4..].as_ptr().cast::<f32>());
        let x0 = _mm256_loadu_ps(x[i..].as_ptr());
        let w1 = _mm256_loadu_ps(row[(i + 8) * 4..].as_ptr().cast::<f32>());
        let x1 = _mm256_loadu_ps(x[i + 8..].as_ptr());
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        i += 16;
    }
    if i + 8 <= cols {
        // SAFETY: `i + 8 <= cols` and `row.len() >= cols * 4`, so the 32-byte window is in bounds.
        let w = _mm256_loadu_ps(row[i * 4..].as_ptr().cast::<f32>());
        let xv = _mm256_loadu_ps(x[i..].as_ptr());
        acc0 = _mm256_fmadd_ps(w, xv, acc0);
        i += 8;
    }
    let mut acc = hsum_m256(acc0) + hsum_m256(acc1);
    while i < cols {
        acc += read_f32_le(&row[i * 4..i * 4 + 4]) * x[i];
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
///
/// The caller must ensure:
/// 1. The CPU supports `avx2` and `fma`.
/// 2. `row.len() >= x.len() * 2`.
unsafe fn dot_f16_avx2_fma(row: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= cols {
        let mut wf = [0.0f32; 8];
        let base = i * 2;
        for (k, slot) in wf.iter_mut().enumerate() {
            *slot = read_f16_le(&row[base + k * 2..base + k * 2 + 2]);
        }
        // SAFETY: `wf` holds 8 initialized `f32` values and `i + 8 <= cols == x.len()`.
        let wv = _mm256_loadu_ps(wf.as_ptr());
        let xv = _mm256_loadu_ps(x[i..].as_ptr());
        acc = _mm256_fmadd_ps(wv, xv, acc);
        i += 8;
    }
    let mut sum = hsum_m256(acc);
    while i < cols {
        sum += read_f16_le(&row[i * 2..i * 2 + 2]) * x[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
///
/// The caller must ensure:
/// 1. The CPU supports `avx2` and `fma`.
/// 2. `x.len()` is a multiple of `QK` and `row.len() >= (x.len() / QK) * Q8_0_BLOCK_BYTES`.
unsafe fn dot_q8_0_avx2_fma(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let need = (x.len() / QK) * Q8_0_BLOCK_BYTES;
    for (block, xb) in row[..need]
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QK>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let qs = &block[2..];
        let mut bacc = _mm256_setzero_ps();
        for k in 0..4 {
            let q_off = k * 8;
            // SAFETY: `qs.len() == 32`, `xb.len() == 32`, and `q_off + 8 <= 32`;
            // `_mm_loadl_epi64` and `_mm256_loadu_ps` accept unaligned pointers.
            let q8 = _mm_loadl_epi64(qs[q_off..].as_ptr().cast::<__m128i>());
            let qi32 = _mm256_cvtepi8_epi32(q8);
            let qf32 = _mm256_cvtepi32_ps(qi32);
            let xv = _mm256_loadu_ps(xb[q_off..].as_ptr());
            bacc = _mm256_fmadd_ps(qf32, xv, bacc);
        }
        acc += d * hsum_m256(bacc);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
///
/// The caller must ensure:
/// 1. The CPU supports `avx2` and `fma`.
/// 2. `x.len()` is a multiple of `QK` and `row.len() >= (x.len() / QK) * Q4_0_BLOCK_BYTES`.
unsafe fn dot_q4_0_avx2_fma(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let mask_0f = _mm_set1_epi8(0x0f);
    let bias_8 = _mm256_set1_epi32(8);
    let need = (x.len() / QK) * Q4_0_BLOCK_BYTES;
    for (block, xb) in row[..need]
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QK>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let qs = &block[2..];
        // SAFETY: `qs.len() == 16` and `_mm_loadu_si128` allows unaligned 16-byte loads.
        let raw = _mm_loadu_si128(qs.as_ptr().cast::<__m128i>());
        let lo_bytes = _mm_and_si128(raw, mask_0f);
        let hi_bytes = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        let lo_hi = _mm_unpackhi_epi64(lo_bytes, lo_bytes);
        let hi_hi = _mm_unpackhi_epi64(hi_bytes, hi_bytes);

        let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_bytes), bias_8));
        let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_hi), bias_8));
        let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_bytes), bias_8));
        let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_hi), bias_8));

        // SAFETY: `xb.len() == 32`, so offsets 0, 8, 16, 24 each cover 8 in-bounds `f32` elements.
        let mut bacc = _mm256_fmadd_ps(q0, _mm256_loadu_ps(xb[0..].as_ptr()), _mm256_setzero_ps());
        bacc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb[8..].as_ptr()), bacc);
        bacc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb[16..].as_ptr()), bacc);
        bacc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb[24..].as_ptr()), bacc);
        acc += d * hsum_m256(bacc);
    }
    acc
}

/// Producto interno entre una fila de pesos cruda y un vector `x` de `cols` f32.
#[inline]
pub fn dot_row(ggml_type: u32, row: &[u8], x: &[f32]) -> Result<f32, String> {
    let cols = x.len();
    match ggml_type {
        GGML_TYPE_F32 => {
            if row.len() < cols * 4 {
                return Err("F32: fila de pesos truncada".to_string());
            }
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Feature detection above guarantees `avx2` + `fma`, and
                // `row.len() >= cols * 4` was validated above.
                return Ok(unsafe { dot_f32_avx2_fma(row, x) });
            }
            Ok(dot_f32_unrolled(row, x))
        }
        GGML_TYPE_F16 => {
            if row.len() < cols * 2 {
                return Err("F16: fila de pesos truncada".to_string());
            }
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Feature detection above guarantees `avx2` + `fma`, and
                // `row.len() >= cols * 2` was validated above.
                return Ok(unsafe { dot_f16_avx2_fma(row, x) });
            }
            Ok(dot_f16_unrolled(row, x))
        }
        GGML_TYPE_Q8_0 => {
            if !cols.is_multiple_of(QK) {
                return Err(format!("Q8_0: columnas ({cols}) no multiplo de {QK}"));
            }
            let need = (cols / QK) * Q8_0_BLOCK_BYTES;
            if row.len() < need {
                return Err("Q8_0: fila de pesos truncada".to_string());
            }
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Feature detection above guarantees `avx2` + `fma`; `cols % QK == 0`
                // and `row.len() >= need` were validated above.
                return Ok(unsafe { dot_q8_0_avx2_fma(&row[..need], x) });
            }
            Ok(dot_q8_0_unrolled(&row[..need], x))
        }
        GGML_TYPE_Q4_0 => {
            if !cols.is_multiple_of(QK) {
                return Err(format!("Q4_0: columnas ({cols}) no multiplo de {QK}"));
            }
            let need = (cols / QK) * Q4_0_BLOCK_BYTES;
            if row.len() < need {
                return Err("Q4_0: fila de pesos truncada".to_string());
            }
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Feature detection above guarantees `avx2` + `fma`; `cols % QK == 0`
                // and `row.len() >= need` were validated above.
                return Ok(unsafe { dot_q4_0_avx2_fma(&row[..need], x) });
            }
            Ok(dot_q4_0_unrolled(&row[..need], x))
        }
        other => Err(format!(
            "tipo GGML {other} no soportado (soportados: F32=0, F16=1, Q4_0=2, Q8_0=8)"
        )),
    }
}

/// Valida dimensiones de una matriz (`rows x cols`) y devuelve el stride por fila.
pub fn validate_matrix(
    ggml_type: u32,
    weights_len: usize,
    rows: usize,
    cols: usize,
) -> Result<usize, String> {
    if rows == 0 || cols == 0 {
        return Err(format!("matriz con dimension 0 ({rows}x{cols})"));
    }
    let stride = row_stride(ggml_type, cols)?;
    let need = rows
        .checked_mul(stride)
        .ok_or_else(|| "desbordamiento de tamanio de matriz".to_string())?;
    if weights_len < need {
        return Err(format!(
            "matriz {rows}x{cols} {} truncada: requiere {need} bytes y hay {weights_len}",
            type_name(ggml_type)
        ));
    }
    Ok(stride)
}

/// Multiplica una matriz de pesos GGML (`rows x cols`, por filas) por un vector.
pub fn matvec(
    ggml_type: u32,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if x.len() != cols {
        return Err(format!(
            "matvec: vector de entrada mide {} y se esperaba {cols}",
            x.len()
        ));
    }
    if out.len() != rows {
        return Err(format!(
            "matvec: vector de salida mide {} y se esperaba {rows}",
            out.len()
        ));
    }
    let stride = validate_matrix(ggml_type, weights.len(), rows, cols)?;
    let threads = matvec_threads();
    if rows >= PARALLEL_MATVEC_MIN_ROWS && threads > 1 {
        let chunk_rows = (rows / (threads * 4)).max(16);
        return matvec_pool().install(|| {
            out.par_chunks_mut(chunk_rows)
                .enumerate()
                .try_for_each(|(ci, out_chunk)| {
                    let start_r = ci * chunk_rows;
                    for (offset, slot) in out_chunk.iter_mut().enumerate() {
                        let r = start_r + offset;
                        let row = &weights[r * stride..(r + 1) * stride];
                        *slot = dot_row(ggml_type, row, x)?;
                    }
                    Ok(())
                })
        });
    }
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &weights[r * stride..(r + 1) * stride];
        *slot = dot_row(ggml_type, row, x)?;
    }
    Ok(())
}

/// Multiplica una matriz de pesos GGML por `seq` vectores (`x` de `seq * cols`).
/// La salida tiene `seq * rows` elementos en orden `[token][fila]`.
pub fn matmul(
    ggml_type: u32,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    seq: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if seq == 0 {
        return Ok(());
    }
    if x.len() != seq * cols {
        return Err(format!(
            "matmul: entrada mide {} y se esperaba {}",
            x.len(),
            seq * cols
        ));
    }
    if out.len() != seq * rows {
        return Err(format!(
            "matmul: salida mide {} y se esperaba {}",
            out.len(),
            seq * rows
        ));
    }
    if seq == 1 {
        return matvec(ggml_type, weights, rows, cols, x, out);
    }
    let stride = validate_matrix(ggml_type, weights.len(), rows, cols)?;
    for r in 0..rows {
        let row = &weights[r * stride..(r + 1) * stride];
        for t in 0..seq {
            let xv = &x[t * cols..(t + 1) * cols];
            out[t * rows + r] = dot_row(ggml_type, row, xv)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bytes(v: f32) -> [u8; 2] {
        f16::from_f32(v).to_le_bytes()
    }

    #[test]
    fn tensor_nbytes_matches_exporter() {
        assert_eq!(tensor_nbytes(GGML_TYPE_F32, 10).unwrap(), 40);
        assert_eq!(tensor_nbytes(GGML_TYPE_F16, 10).unwrap(), 20);
        assert_eq!(tensor_nbytes(GGML_TYPE_Q8_0, 64).unwrap(), 2 * 34);
        assert_eq!(tensor_nbytes(GGML_TYPE_Q4_0, 64).unwrap(), 2 * 18);
        assert!(tensor_nbytes(GGML_TYPE_Q8_0, 33).is_err());
        assert!(tensor_nbytes(GGML_TYPE_Q4_0, 31).is_err());
        assert!(tensor_nbytes(99, 32).is_err());
    }

    #[test]
    fn dequant_q8_0_known_block() {
        // Bloque con d = 0.5 y qs = [-2..=1 repetido], mas d = 0.25.
        let mut raw = Vec::new();
        raw.extend_from_slice(&f16_bytes(0.5));
        let mut expected = Vec::new();
        for i in 0..32i32 {
            let q = (i % 4) as i8 - 2; // -2,-1,0,1
            raw.push(q as u8);
            expected.push(0.5f32 * q as f32);
        }
        raw.extend_from_slice(&f16_bytes(0.25));
        for _ in 0..32 {
            raw.push(4i8 as u8);
            expected.push(0.25f32 * 4.0);
        }
        let mut out = vec![0f32; 64];
        dequantize(GGML_TYPE_Q8_0, &raw, &mut out).unwrap();
        for (a, b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        // dot_row debe coincidir con el producto interno de la dequantizacion.
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
        let dot = dot_row(GGML_TYPE_Q8_0, &raw, &x).unwrap();
        let reference: f32 = expected.iter().zip(x.iter()).map(|(w, xv)| w * xv).sum();
        assert!((dot - reference).abs() < 1e-3, "{dot} vs {reference}");
    }

    #[test]
    fn dequant_q4_0_known_block_nibble_order() {
        // d = 1.0; byte j tiene nibble bajo = j%16 -> q=0 => -8, nibble alto = 8 => 0.
        let mut raw = Vec::new();
        raw.extend_from_slice(&f16_bytes(1.0));
        for j in 0..16u8 {
            let lo = j & 0x0f; // q = 0..15 -> (q-8) = -8..7
            let hi = (j * 3) & 0x0f;
            raw.push(lo | (hi << 4));
        }
        let mut out = vec![0f32; 32];
        dequantize(GGML_TYPE_Q4_0, &raw, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], (j as i32 - 8) as f32);
            let hi = ((j * 3) & 0x0f) as i32;
            assert_eq!(out[16 + j], (hi - 8) as f32);
        }
        // Fila 2x32 con dos bloques distintos y matvec.
        let mut two_rows = raw.clone();
        two_rows.extend_from_slice(&f16_bytes(0.5));
        two_rows.resize(two_rows.len() + 16, 0x00); // q = 0 -> -8 * 0.5 = -4
        let x: Vec<f32> = (0..32).map(|i| 1.0 + (i as f32) * 0.01).collect();
        let mut y = vec![0f32; 2];
        matvec(GGML_TYPE_Q4_0, &two_rows, 2, 32, &x, &mut y).unwrap();
        let w0: Vec<f32> = out.clone();
        let r0: f32 = w0.iter().zip(x.iter()).map(|(w, xv)| w * xv).sum();
        let r1: f32 = x.iter().map(|xv| -4.0 * xv).sum();
        assert!((y[0] - r0).abs() < 1e-3);
        assert!((y[1] - r1).abs() < 1e-3);
    }

    #[test]
    fn f32_f16_roundtrip_and_matvec() {
        let rows = 3usize;
        let cols = 4usize;
        let w: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.25).collect();
        let mut f32_bytes = Vec::new();
        let mut f16_raw = Vec::new();
        for &v in &w {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
            f16_raw.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let mut deq = vec![0f32; 12];
        dequantize(GGML_TYPE_F16, &f16_raw, &mut deq).unwrap();
        for (a, b) in deq.iter().zip(w.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
        let x = vec![1.0f32, -2.0, 0.5, 3.0];
        let mut y32 = vec![0f32; rows];
        let mut y16 = vec![0f32; rows];
        matvec(GGML_TYPE_F32, &f32_bytes, rows, cols, &x, &mut y32).unwrap();
        matvec(GGML_TYPE_F16, &f16_raw, rows, cols, &x, &mut y16).unwrap();
        for r in 0..rows {
            let reference: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            assert!((y32[r] - reference).abs() < 1e-5);
            assert!((y16[r] - reference).abs() < 1e-2);
        }
        // matmul con seq=2 coincide con dos matvec.
        let x2: Vec<f32> = x
            .iter()
            .chain([0.25f32, 1.0, -1.5, 2.0].iter())
            .copied()
            .collect();
        let mut y2 = vec![0f32; 2 * rows];
        matmul(GGML_TYPE_F32, &f32_bytes, rows, cols, &x2, 2, &mut y2).unwrap();
        for t in 0..2 {
            let mut yt = vec![0f32; rows];
            matvec(
                GGML_TYPE_F32,
                &f32_bytes,
                rows,
                cols,
                &x2[t * cols..(t + 1) * cols],
                &mut yt,
            )
            .unwrap();
            assert_eq!(&y2[t * rows..(t + 1) * rows], &yt[..]);
        }
    }

    fn dot_row_scalar_ref(ggml_type: u32, row: &[u8], x: &[f32]) -> f32 {
        let cols = x.len();
        match ggml_type {
            GGML_TYPE_F32 => {
                let mut acc = 0.0f32;
                for (i, &xv) in x.iter().enumerate() {
                    acc += read_f32_le(&row[i * 4..i * 4 + 4]) * xv;
                }
                acc
            }
            GGML_TYPE_F16 => {
                let mut acc = 0.0f32;
                for (i, &xv) in x.iter().enumerate() {
                    acc += read_f16_le(&row[i * 2..i * 2 + 2]) * xv;
                }
                acc
            }
            GGML_TYPE_Q8_0 => {
                let need = (cols / QK) * Q8_0_BLOCK_BYTES;
                let mut acc = 0.0f32;
                for (block, xb) in row[..need]
                    .as_chunks::<Q8_0_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(x.as_chunks::<QK>().0.iter())
                {
                    let d = read_f16_le(&block[0..2]);
                    let qs = &block[2..];
                    let mut bsum = 0.0f32;
                    for i in 0..QK {
                        bsum += (qs[i] as i8) as f32 * xb[i];
                    }
                    acc += d * bsum;
                }
                acc
            }
            GGML_TYPE_Q4_0 => {
                let need = (cols / QK) * Q4_0_BLOCK_BYTES;
                let mut acc = 0.0f32;
                for (block, xb) in row[..need]
                    .as_chunks::<Q4_0_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(x.as_chunks::<QK>().0.iter())
                {
                    let d = read_f16_le(&block[0..2]);
                    let qs = &block[2..];
                    let mut bsum = 0.0f32;
                    for j in 0..16 {
                        let byte = qs[j];
                        let lo = ((byte & 0x0f) as i32 - 8) as f32;
                        let hi = (((byte >> 4) & 0x0f) as i32 - 8) as f32;
                        bsum += lo * xb[j] + hi * xb[j + 16];
                    }
                    acc += d * bsum;
                }
                acc
            }
            other => panic!("tipo no soportado: {other}"),
        }
    }

    fn synth_row(ggml_type: u32, cols: usize, seed: usize) -> Vec<u8> {
        let mut raw = Vec::new();
        match ggml_type {
            GGML_TYPE_F32 => {
                for i in 0..cols {
                    let v = ((i * 17 + seed * 31) as f32 * 0.09).sin() * 0.5;
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            GGML_TYPE_F16 => {
                for i in 0..cols {
                    let v = ((i * 13 + seed * 29) as f32 * 0.11).cos() * 0.5;
                    raw.extend_from_slice(&f16_bytes(v));
                }
            }
            GGML_TYPE_Q8_0 => {
                for b in 0..(cols / QK) {
                    let d = 0.02 + ((b + seed) % 5) as f32 * 0.01;
                    raw.extend_from_slice(&f16_bytes(d));
                    for i in 0..QK {
                        let q = ((i * 7 + b * 11 + seed * 3) % 21) as i8 - 10;
                        raw.push(q as u8);
                    }
                }
            }
            GGML_TYPE_Q4_0 => {
                for b in 0..(cols / QK) {
                    let d = 0.03 + ((b + seed) % 4) as f32 * 0.01;
                    raw.extend_from_slice(&f16_bytes(d));
                    for j in 0..16 {
                        let lo = ((j * 5 + b * 3 + seed) % 16) as u8;
                        let hi = ((j * 3 + b * 7 + seed * 2) % 16) as u8;
                        raw.push(lo | (hi << 4));
                    }
                }
            }
            other => panic!("tipo no soportado: {other}"),
        }
        raw
    }

    #[test]
    fn dispatched_dot_row_and_parallel_matvec_match_scalar_reference() {
        let cases = [
            (GGML_TYPE_F32, 37usize),
            (GGML_TYPE_F32, 64usize),
            (GGML_TYPE_F16, 37usize),
            (GGML_TYPE_F16, 64usize),
            (GGML_TYPE_Q8_0, 96usize),
            (GGML_TYPE_Q4_0, 96usize),
        ];
        for (ggml_type, cols) in cases {
            let row = synth_row(ggml_type, cols, 3);
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 19 + 5) as f32 * 0.07).sin() * 0.75)
                .collect();
            let scalar = dot_row_scalar_ref(ggml_type, &row, &x);
            let dispatched = dot_row(ggml_type, &row, &x).unwrap();
            assert!(
                (dispatched - scalar).abs() < 1e-4,
                "dot_row tipo {ggml_type} cols {cols}: {dispatched} vs {scalar}"
            );
            let unrolled = match ggml_type {
                GGML_TYPE_F32 => dot_f32_unrolled(&row, &x),
                GGML_TYPE_F16 => dot_f16_unrolled(&row, &x),
                GGML_TYPE_Q8_0 => dot_q8_0_unrolled(&row, &x),
                GGML_TYPE_Q4_0 => dot_q4_0_unrolled(&row, &x),
                _ => unreachable!(),
            };
            assert!(
                (unrolled - scalar).abs() < 1e-4,
                "unrolled tipo {ggml_type} cols {cols}: {unrolled} vs {scalar}"
            );
        }

        // Verificar matvec paralelo (rows >= 256) para los 4 formatos.
        let rows = 272usize;
        let cols = 64usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 23 + 1) as f32 * 0.08).cos() * 0.6)
            .collect();
        for ggml_type in [
            GGML_TYPE_F32,
            GGML_TYPE_F16,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_0,
        ] {
            let stride = row_stride(ggml_type, cols).unwrap();
            let mut weights = Vec::with_capacity(rows * stride);
            for r in 0..rows {
                weights.extend_from_slice(&synth_row(ggml_type, cols, r));
            }
            let mut out = vec![0.0f32; rows];
            matvec(ggml_type, &weights, rows, cols, &x, &mut out).unwrap();
            for (r, &got) in out.iter().enumerate() {
                let row = &weights[r * stride..(r + 1) * stride];
                let expected = dot_row_scalar_ref(ggml_type, row, &x);
                assert!(
                    (got - expected).abs() < 1e-4,
                    "matvec tipo {ggml_type} fila {r}: {got} vs {expected}"
                );
            }
        }
        assert!((1..=MAX_CONFIGURED_THREADS).contains(&matvec_threads()));
    }
}
