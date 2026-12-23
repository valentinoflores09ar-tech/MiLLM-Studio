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

use half::f16;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q8_0: u32 = 8;

pub const QK: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 2 + 32;
const Q4_0_BLOCK_BYTES: usize = 2 + 16;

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

/// Producto interno entre una fila de pesos cruda y un vector `x` de `cols` f32.
#[inline]
pub fn dot_row(ggml_type: u32, row: &[u8], x: &[f32]) -> Result<f32, String> {
    let cols = x.len();
    match ggml_type {
        GGML_TYPE_F32 => {
            if row.len() < cols * 4 {
                return Err("F32: fila de pesos truncada".to_string());
            }
            let mut acc = 0.0f32;
            for (i, &xv) in x.iter().enumerate() {
                acc += read_f32_le(&row[i * 4..i * 4 + 4]) * xv;
            }
            Ok(acc)
        }
        GGML_TYPE_F16 => {
            if row.len() < cols * 2 {
                return Err("F16: fila de pesos truncada".to_string());
            }
            let mut acc = 0.0f32;
            for (i, &xv) in x.iter().enumerate() {
                acc += read_f16_le(&row[i * 2..i * 2 + 2]) * xv;
            }
            Ok(acc)
        }
        GGML_TYPE_Q8_0 => {
            if !cols.is_multiple_of(QK) {
                return Err(format!("Q8_0: columnas ({cols}) no multiplo de {QK}"));
            }
            let need = (cols / QK) * Q8_0_BLOCK_BYTES;
            if row.len() < need {
                return Err("Q8_0: fila de pesos truncada".to_string());
            }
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
            Ok(acc)
        }
        GGML_TYPE_Q4_0 => {
            if !cols.is_multiple_of(QK) {
                return Err(format!("Q4_0: columnas ({cols}) no multiplo de {QK}"));
            }
            let need = (cols / QK) * Q4_0_BLOCK_BYTES;
            if row.len() < need {
                return Err("Q4_0: fila de pesos truncada".to_string());
            }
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
            Ok(acc)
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
}
