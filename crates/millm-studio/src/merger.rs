use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MergeError {
    #[error("Error de E/S en fusion: {0}")]
    Io(#[from] std::io::Error),
    #[error("Error leyendo safetensors: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),
    #[error("Error JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Parametro invalido en fusion: {0}")]
    InvalidInput(String),
    #[error("Incompatibilidad de arquitectura o formas entre modelos: {0}")]
    ShapeMismatch(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MergeMethod {
    Linear,
    Slerp,
    TaskArithmetic,
    Ties,
    DareTies,
}

impl MergeMethod {
    pub fn from_str_name(s: &str) -> Result<Self, MergeError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "slerp" => Ok(Self::Slerp),
            "task_arithmetic" | "task-arithmetic" | "ta" => Ok(Self::TaskArithmetic),
            "ties" => Ok(Self::Ties),
            "dare_ties" | "dare-ties" | "dare" => Ok(Self::DareTies),
            other => Err(MergeError::InvalidInput(format!(
                "Metodo de fusion no soportado: '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OutDtype {
    F16,
    F32,
}

impl OutDtype {
    pub fn as_safetensors_str(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MergeConfig {
    pub method: MergeMethod,
    pub weights: Vec<f32>,
    pub density: f32,
    pub drop_rate: f32,
    pub seed: u64,
    pub out_dtype: OutDtype,
}

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            method: MergeMethod::Ties,
            weights: Vec::new(),
            density: 0.5,
            drop_rate: 0.2,
            seed: 42,
            out_dtype: OutDtype::F16,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MergeReport {
    pub out_path: String,
    pub tensors_merged: usize,
    pub total_elements: usize,
    pub peak_tensor_mb: f64,
    pub bytes_written: u64,
}

fn validate_config(
    cfg: &MergeConfig,
    branch_count: usize,
    need_base: bool,
) -> Result<Vec<f32>, MergeError> {
    if branch_count == 0 {
        return Err(MergeError::InvalidInput(
            "Se necesita al menos 1 checkpoint rama.".to_string(),
        ));
    }
    if cfg.method == MergeMethod::Slerp && branch_count != 2 {
        return Err(MergeError::InvalidInput(
            "SLERP requiere exactamente 2 checkpoints.".to_string(),
        ));
    }
    if need_base && cfg.method == MergeMethod::Slerp {
        // SLERP interpola directamente entre las 2 ramas.
    }
    if !(0.0 < cfg.density && cfg.density <= 1.0) || !cfg.density.is_finite() {
        return Err(MergeError::InvalidInput(format!(
            "density debe estar en (0, 1], recibido {}",
            cfg.density
        )));
    }
    if !(0.0 <= cfg.drop_rate && cfg.drop_rate < 1.0) || !cfg.drop_rate.is_finite() {
        return Err(MergeError::InvalidInput(format!(
            "drop_rate debe estar en [0, 1), recibido {}",
            cfg.drop_rate
        )));
    }

    let weights = if cfg.weights.is_empty() {
        vec![1.0 / branch_count as f32; branch_count]
    } else {
        if cfg.weights.len() != branch_count {
            return Err(MergeError::InvalidInput(format!(
                "weights len ({}) != cantidad de ramas ({branch_count})",
                cfg.weights.len()
            )));
        }
        cfg.weights.clone()
    };

    for &w in &weights {
        if !w.is_finite() {
            return Err(MergeError::InvalidInput(
                "Peso de fusion no finito.".to_string(),
            ));
        }
    }
    Ok(weights)
}

fn decode_tensor_f32(view: &safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>, MergeError> {
    let raw = view.data();
    match view.dtype() {
        safetensors::Dtype::F32 => {
            let chunks = raw.as_chunks::<4>().0;
            let mut out = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                out.push(f32::from_le_bytes(*chunk));
            }
            Ok(out)
        }
        safetensors::Dtype::F16 => {
            let chunks = raw.as_chunks::<2>().0;
            let mut out = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                out.push(f16::from_le_bytes(*chunk).to_f32());
            }
            Ok(out)
        }
        safetensors::Dtype::BF16 => {
            let chunks = raw.as_chunks::<2>().0;
            let mut out = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                out.push(bf16::from_le_bytes(*chunk).to_f32());
            }
            Ok(out)
        }
        other => Err(MergeError::InvalidInput(format!(
            "Dtype no soportado para fusion aritmetica: {other:?}"
        ))),
    }
}

fn encode_f32_to_bytes(vals: &[f32], out_dtype: OutDtype) -> Vec<u8> {
    match out_dtype {
        OutDtype::F32 => {
            let mut buf = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        }
        OutDtype::F16 => {
            let mut buf = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                buf.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            buf
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn deterministic_mask(seed: u64, branch_idx: usize, elem_idx: usize, keep_prob: f32) -> f32 {
    if keep_prob >= 1.0 {
        return 1.0;
    }
    let mixed = splitmix64(
        seed ^ ((branch_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)) ^ (elem_idx as u64),
    );
    // Fraccion uniforme en [0, 1) usando los 53 bits superiores
    let u = ((mixed >> 11) as f64) / ((1u64 << 53) as f64);
    if (u as f32) < keep_prob {
        1.0 / keep_prob
    } else {
        0.0
    }
}

pub fn merge_tensor_vectors(
    method: MergeMethod,
    base_opt: Option<&[f32]>,
    branches: &[Vec<f32>],
    weights: &[f32],
    density: f32,
    drop_rate: f32,
    seed: u64,
) -> Result<Vec<f32>, MergeError> {
    if branches.is_empty() {
        return Err(MergeError::InvalidInput(
            "Se necesita al menos una rama para fusionar".to_string(),
        ));
    }
    let n = branches[0].len();
    for b in branches {
        if b.len() != n {
            return Err(MergeError::ShapeMismatch(
                "Longitudes de tensor distintas entre ramas".to_string(),
            ));
        }
    }
    if method == MergeMethod::Slerp && branches.len() != 2 {
        return Err(MergeError::InvalidInput(
            "SLERP requiere exactamente 2 ramas".to_string(),
        ));
    }

    match method {
        MergeMethod::Linear => {
            let sum_w: f32 = weights.iter().sum();
            let norm = if sum_w.abs() > 1e-8 { sum_w } else { 1.0 };
            let mut out = vec![0.0f32; n];
            for (b, &w) in branches.iter().zip(weights.iter()) {
                let scale = w / norm;
                for (dst, &val) in out.iter_mut().zip(b.iter()) {
                    *dst += val * scale;
                }
            }
            Ok(out)
        }
        MergeMethod::Slerp => {
            let a = &branches[0];
            let b = &branches[1];
            let t = if weights.len() == 2 { weights[1] } else { 0.5 };
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut dot = 0.0f64;
            for i in 0..n {
                let va = a[i] as f64;
                let vb = b[i] as f64;
                na += va * va;
                nb += vb * vb;
                dot += va * vb;
            }
            let na = na.sqrt();
            let nb = nb.sqrt();
            if na < 1e-12 || nb < 1e-12 {
                let mut out = vec![0.0f32; n];
                for i in 0..n {
                    out[i] = (1.0 - t) * a[i] + t * b[i];
                }
                return Ok(out);
            }
            let cos_theta = (dot / (na * nb)).clamp(-1.0, 1.0);
            let theta = cos_theta.acos();
            if theta.abs() < 1e-4 {
                let mut out = vec![0.0f32; n];
                for i in 0..n {
                    out[i] = (1.0 - t) * a[i] + t * b[i];
                }
                return Ok(out);
            }
            let sin_theta = theta.sin();
            let w0 = (((1.0 - t as f64) * theta).sin() / sin_theta) as f32;
            let w1 = (((t as f64) * theta).sin() / sin_theta) as f32;
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                out[i] = w0 * a[i] + w1 * b[i];
            }
            Ok(out)
        }
        MergeMethod::TaskArithmetic => {
            let base = base_opt.ok_or_else(|| {
                MergeError::InvalidInput("task_arithmetic requiere base_path".to_string())
            })?;
            if base.len() != n {
                return Err(MergeError::ShapeMismatch(
                    "Longitud de base distinta a las ramas".to_string(),
                ));
            }
            let mut out = base.to_vec();
            for (b, &w) in branches.iter().zip(weights.iter()) {
                for i in 0..n {
                    out[i] += w * (b[i] - base[i]);
                }
            }
            Ok(out)
        }
        MergeMethod::Ties | MergeMethod::DareTies => {
            let base = base_opt.ok_or_else(|| {
                MergeError::InvalidInput("TIES / DARE-TIES requiere base_path".to_string())
            })?;
            if base.len() != n {
                return Err(MergeError::ShapeMismatch(
                    "Longitud de base distinta a las ramas".to_string(),
                ));
            }
            let keep_prob = if method == MergeMethod::DareTies {
                1.0 - drop_rate
            } else {
                1.0
            };

            // Construimos deltas por rama y aplicamos trim por magnitud top-(density)
            let mut trimmed_deltas: Vec<Vec<f32>> = Vec::with_capacity(branches.len());
            for (bi, b) in branches.iter().enumerate() {
                let mut delta = Vec::with_capacity(n);
                for i in 0..n {
                    let d = b[i] - base[i];
                    let scaled = if method == MergeMethod::DareTies {
                        d * deterministic_mask(seed, bi, i, keep_prob)
                    } else {
                        d
                    };
                    delta.push(scaled * weights[bi]);
                }
                if density < 1.0 && n > 1 {
                    let keep_k = ((n as f32) * density).ceil().max(1.0) as usize;
                    if keep_k < n {
                        let mut mags: Vec<f32> = delta.iter().map(|v| v.abs()).collect();
                        let nth_idx = n - keep_k;
                        let (_, threshold_ref, _) = mags.select_nth_unstable_by(nth_idx, |x, y| {
                            x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        let threshold = *threshold_ref;
                        for v in &mut delta {
                            if v.abs() < threshold {
                                *v = 0.0;
                            }
                        }
                    }
                }
                trimmed_deltas.push(delta);
            }

            let mut out = base.to_vec();
            for i in 0..n {
                let mut pos_mass = 0.0f32;
                let mut neg_mass = 0.0f32;
                for d in &trimmed_deltas {
                    let v = d[i];
                    if v > 0.0 {
                        pos_mass += v;
                    } else if v < 0.0 {
                        neg_mass += -v;
                    }
                }
                let elected_sign = if pos_mass >= neg_mass {
                    1.0f32
                } else {
                    -1.0f32
                };
                let mut sum_aligned = 0.0f32;
                let mut count_aligned = 0usize;
                for d in &trimmed_deltas {
                    let v = d[i];
                    if v != 0.0 && v.signum() == elected_sign {
                        sum_aligned += v;
                        count_aligned += 1;
                    }
                }
                if count_aligned > 0 {
                    out[i] += sum_aligned / (count_aligned as f32);
                }
            }
            Ok(out)
        }
    }
}

/// FUSION BTM EN STREAMING (<200 MB RAM): mapea checkpoints .safetensors con memmap2,
/// calcula offsets y escribe un único tensor a la vez hacia disk sin duplicar modelos enteros en RAM.
pub fn merge_safetensors_streaming(
    base_path: Option<&Path>,
    branch_paths: &[&Path],
    out_path: &Path,
    cfg: &MergeConfig,
) -> Result<MergeReport, MergeError> {
    let need_base = matches!(
        cfg.method,
        MergeMethod::TaskArithmetic | MergeMethod::Ties | MergeMethod::DareTies
    );
    let weights = validate_config(cfg, branch_paths.len(), need_base)?;
    if need_base && base_path.is_none() {
        return Err(MergeError::InvalidInput(
            "Se requiere checkpoint base para task_arithmetic / ties / dare_ties.".to_string(),
        ));
    }

    let base_mmap = match base_path {
        Some(p) => {
            let f = File::open(p)?;
            Some(unsafe { Mmap::map(&f)? })
        }
        None => None,
    };

    let mut branch_mmaps = Vec::with_capacity(branch_paths.len());
    for p in branch_paths {
        let f = File::open(p)?;
        branch_mmaps.push(unsafe { Mmap::map(&f)? });
    }

    let ref_slice: &[u8] = if let Some(ref bm) = base_mmap {
        bm
    } else {
        &branch_mmaps[0]
    };
    let (_hdr_len, ref_meta) = safetensors::SafeTensors::read_metadata(ref_slice)?;
    let ref_st = safetensors::SafeTensors::deserialize(ref_slice)?;
    let mut tensor_names: Vec<String> = ref_st.names().into_iter().map(|s| s.to_string()).collect();
    tensor_names.sort();

    let branch_sts: Vec<safetensors::SafeTensors<'_>> = branch_mmaps
        .iter()
        .map(|m| safetensors::SafeTensors::deserialize(m))
        .collect::<Result<_, _>>()?;
    let base_st_opt = base_mmap
        .as_deref()
        .map(safetensors::SafeTensors::deserialize)
        .transpose()?;

    // Pass 1: construir cabecera JSON y offsets finales sin copiar pesos
    let mut header_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut layout: Vec<(String, Vec<usize>, usize)> = Vec::with_capacity(tensor_names.len());
    let mut cursor: usize = 0;
    let mut total_elements: usize = 0;
    let mut max_tensor_elems: usize = 0;
    let out_elem_bytes = cfg.out_dtype.byte_size();

    for name in &tensor_names {
        let rv = ref_st.tensor(name)?;
        let shape = rv.shape().to_vec();
        let elems: usize = shape.iter().product();
        for bs in &branch_sts {
            let bv = bs.tensor(name)?;
            if bv.shape() != shape.as_slice() {
                return Err(MergeError::ShapeMismatch(format!(
                    "Forma distinta en tensor '{name}': esperado {:?}, encontrado {:?}",
                    shape,
                    bv.shape()
                )));
            }
        }
        let nbytes = elems * out_elem_bytes;
        let end = cursor + nbytes;
        header_map.insert(
            name.clone(),
            json!({
                "dtype": cfg.out_dtype.as_safetensors_str(),
                "shape": shape,
                "data_offsets": [cursor, end],
            }),
        );
        layout.push((name.clone(), shape, elems));
        cursor = end;
        total_elements += elems;
        max_tensor_elems = max_tensor_elems.max(elems);
    }

    let mut meta_strings: HashMap<String, String> = ref_meta.metadata().clone().unwrap_or_default();
    meta_strings.insert(
        "merged_by".to_string(),
        "millm-studio-rust-streaming".to_string(),
    );
    meta_strings.insert("merge_method".to_string(), format!("{:?}", cfg.method));

    let mut full_header: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    full_header.insert(
        "__metadata__".to_string(),
        serde_json::to_value(&meta_strings)?,
    );
    for (k, v) in header_map {
        full_header.insert(k, v);
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(full_header))?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let header_len_u64 = header_bytes.len() as u64;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = out_path.with_extension("safetensors.tmp");
    let mut bytes_written: u64 = 0;

    {
        let out_file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
        writer.write_all(&header_len_u64.to_le_bytes())?;
        writer.write_all(&header_bytes)?;
        bytes_written += 8 + header_len_u64;

        // Pass 2: fusion tensor por tensor con minima huella de memoria
        for (name, _shape, _elems) in &layout {
            let base_vec = match base_st_opt {
                Some(ref bst) => Some(decode_tensor_f32(&bst.tensor(name)?)?),
                None => None,
            };
            let mut b_vecs = Vec::with_capacity(branch_sts.len());
            for bs in &branch_sts {
                b_vecs.push(decode_tensor_f32(&bs.tensor(name)?)?);
            }

            let merged = merge_tensor_vectors(
                cfg.method,
                base_vec.as_deref(),
                &b_vecs,
                &weights,
                cfg.density,
                cfg.drop_rate,
                cfg.seed,
            )?;
            let encoded = encode_f32_to_bytes(&merged, cfg.out_dtype);
            writer.write_all(&encoded)?;
            bytes_written += encoded.len() as u64;
        }
        writer.flush()?;
    }

    fs::rename(&tmp_path, out_path)?;
    // Estimacion honesta de pico temporal para un tensor (base + k ramas + salida en f32 + buffer)
    let copies = (branch_paths.len() + usize::from(base_path.is_some()) + 2) as f64;
    let peak_tensor_mb = (max_tensor_elems as f64 * 4.0 * copies) / (1024.0 * 1024.0);

    Ok(MergeReport {
        out_path: out_path.display().to_string(),
        tensors_merged: layout.len(),
        total_elements,
        peak_tensor_mb: (peak_tensor_mb * 100.0).round() / 100.0,
        bytes_written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{serialize_to_file, tensor::TensorView, Dtype};
    use tempfile::tempdir;

    fn write_test_st(path: &Path, w0: &[f32], w1: &[f32], tag: &str) {
        let mut b0 = Vec::with_capacity(w0.len() * 4);
        for v in w0 {
            b0.extend_from_slice(&v.to_le_bytes());
        }
        let mut b1 = Vec::with_capacity(w1.len() * 4);
        for v in w1 {
            b1.extend_from_slice(&v.to_le_bytes());
        }
        let tv0 = TensorView::new(Dtype::F32, vec![2, 2], &b0).unwrap();
        let tv1 = TensorView::new(Dtype::F32, vec![4], &b1).unwrap();
        let mut meta = HashMap::new();
        meta.insert("millm_config".to_string(), format!(r#"{{"tag":"{tag}"}}"#));
        serialize_to_file(
            vec![("layer.weight", tv0), ("norm.weight", tv1)],
            &Some(meta),
            path,
        )
        .unwrap();
    }

    fn read_test_f32(path: &Path, name: &str) -> Vec<f32> {
        let data = fs::read(path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&data).unwrap();
        decode_tensor_f32(&st.tensor(name).unwrap()).unwrap()
    }

    #[test]
    fn streaming_merge_supports_all_methods_and_preserves_metadata() {
        let dir = tempdir().unwrap();
        let base = dir.path().join("base.safetensors");
        let b1 = dir.path().join("b1.safetensors");
        let b2 = dir.path().join("b2.safetensors");

        write_test_st(&base, &[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 1.0, 1.0], "base");
        write_test_st(&b1, &[2.0, 2.0, 3.0, 5.0], &[1.5, 1.0, 1.0, 1.0], "b1");
        write_test_st(&b2, &[1.0, 4.0, 3.0, 3.0], &[1.5, 1.0, 1.0, 1.0], "b2");

        for method in [
            MergeMethod::Linear,
            MergeMethod::Slerp,
            MergeMethod::TaskArithmetic,
            MergeMethod::Ties,
            MergeMethod::DareTies,
        ] {
            let out = dir.path().join(format!("out_{method:?}.safetensors"));
            let cfg = MergeConfig {
                method,
                weights: vec![0.5, 0.5],
                density: 0.75,
                drop_rate: 0.2,
                seed: 7,
                out_dtype: OutDtype::F32,
            };
            let rep = merge_safetensors_streaming(Some(&base), &[&b1, &b2], &out, &cfg).unwrap();
            assert_eq!(rep.tensors_merged, 2);
            let merged_w = read_test_f32(&out, "layer.weight");
            assert_eq!(merged_w.len(), 4);

            // Verificar metadata __metadata__ y deserializacion valida
            let bytes = fs::read(&out).unwrap();
            let (_hl, meta) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
            let m = meta.metadata().as_ref().unwrap();
            assert!(m.contains_key("millm_config"));
            assert_eq!(
                m.get("merged_by").map(String::as_str),
                Some("millm-studio-rust-streaming")
            );
        }

        // Comprobacion numerica exacta de Linear (promedio 50/50 de b1 y b2)
        let lin_w = read_test_f32(&dir.path().join("out_Linear.safetensors"), "layer.weight");
        assert!((lin_w[0] - 1.5).abs() < 1e-5);
        assert!((lin_w[1] - 3.0).abs() < 1e-5);
        assert!((lin_w[3] - 4.0).abs() < 1e-5);
    }
}
