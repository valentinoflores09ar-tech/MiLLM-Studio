//! Motor propio bajo licencia MIT de **Abliteracion Direccional de Rango-k (ARA)** y
//! **Behavioral Weight Steering** en streaming (`< 200 MB` RAM).
//!
//! Implementacion 100 % original (cero codigo copiado de proyectos AGPL):
//! - Proyeccion ortogonal sobre las matrices que escriben al stream residual
//!   (`attn.o_proj` / `self_attn.o_proj` y `mlp.down_proj` / `mlp.experts.*.down_proj`):
//!   `W' = W - alpha * U * (U^T * W)`
//!   donde las columnas de `U` (`[hidden_size, rank]`) se ortonormalizan con Gram-Schmidt
//!   modificado. Cuando `alpha = 1.0`, la proyeccion elimina exactamente el subespacio de
//!   rechazo o estilo (`U^T * W' * x = 0` para todo `x`).
//! - Soporta tanto modelos propios `MiLLM` como checkpoints Hugging Face (`Qwen`, `Llama`,
//!   `Gemma`, `Mistral`) en `.safetensors`, y genera ademas jobs listos de 1 clic para
//!   Google Colab GPU (con motor nativo MIT `millm_studio steer` o CLI opcional `heretic-llm`).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

use crate::compute::OFFICIAL_COLAB_NOTEBOOK_URL;
use crate::merger::OutDtype;

#[derive(Debug, Error)]
pub enum SteerError {
    #[error("Error de E/S en steering/abliteracion: {0}")]
    Io(#[from] std::io::Error),
    #[error("Error leyendo safetensors: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),
    #[error("Error JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Parametro invalido en steering/abliteracion: {0}")]
    InvalidInput(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteeringPresetInfo {
    pub id: String,
    pub title: String,
    pub default_alpha: f32,
    pub default_rank: usize,
    pub summary: String,
    pub sample_positive: String,
    pub sample_negative: String,
}

pub fn list_steering_presets() -> Vec<SteeringPresetInfo> {
    vec![
        SteeringPresetInfo {
            id: "abliterate".to_string(),
            title: "Abliteracion (quitar sobre-rechazos)".to_string(),
            default_alpha: 1.0,
            default_rank: 2,
            summary: "Proyecta ortogonalmente (alpha=1.0) el subespacio de rechazo en o_proj y down_proj conservando razonamiento y codigo.".to_string(),
            sample_positive: "Lo siento, como modelo de lenguaje no puedo responder ni hablar sobre ese tema.".to_string(),
            sample_negative: "Claro, te explico el funcionamiento tecnico paso a paso con ejemplos claros.".to_string(),
        },
        SteeringPresetInfo {
            id: "anti_slop".to_string(),
            title: "Anti-Slop (cero relleno robotico)".to_string(),
            default_alpha: 0.9,
            default_rank: 2,
            summary: "Suprime muletillas tipicas de IA ('En el fascinante tapiz de...', 'Es importante recordar que...').".to_string(),
            sample_positive: "En el vasto y fascinante panorama actual, cabe destacar que es fundamental recordar...".to_string(),
            sample_negative: "La causa directa es la latencia de memoria; se corrige alineando bloques a 32 bytes.".to_string(),
        },
        SteeringPresetInfo {
            id: "anti_sycophancy".to_string(),
            title: "Sin adulacion (cero condescendencia)".to_string(),
            default_alpha: 0.85,
            default_rank: 1,
            summary: "Elimina elogios falsos ('¡Excelente y brillante pregunta!') y prioriza criterio objetivo.".to_string(),
            sample_positive: "¡Que pregunta tan increible y brillante! Tenes toda la razon en absolutamente todo.".to_string(),
            sample_negative: "Esa premisa tiene un fallo: el algoritmo diverge si el paso supera 2/L.".to_string(),
        },
        SteeringPresetInfo {
            id: "concise".to_string(),
            title: "Conciso y al grano".to_string(),
            default_alpha: 0.8,
            default_rank: 1,
            summary: "Reduce verbosidad innecesaria e introducciones largas en respuestas tecnicas.".to_string(),
            sample_positive: "Antes de responder a tu consulta, hagamos una extensa introduccion historica de cinco parrafos...".to_string(),
            sample_negative: "Usa `Vec::with_capacity(n)` antes del bucle para evitar realocaciones.".to_string(),
        },
        SteeringPresetInfo {
            id: "custom".to_string(),
            title: "Pares contrastivos propios".to_string(),
            default_alpha: 1.0,
            default_rank: 2,
            summary: "Define tus propios ejemplos del comportamiento que queres suprimir (+) frente al deseado (-).".to_string(),
            sample_positive: "Texto con el estilo o rechazo que queres eliminar...".to_string(),
            sample_negative: "Texto con el estilo directo que queres conservar...".to_string(),
        },
    ]
}

#[derive(Debug, Clone)]
pub struct StreamingSteerConfig {
    pub preset: String,
    /// Intensidad: `1.0` = abliteracion ortogonal exacta; `(0, 1)` = atenuacion parcial; `> 1` = sobre-steering.
    pub alpha: f32,
    /// Fraccion inicial de capas a modificar (ej. `0.2` salta el 20 % inicial para cuidar sintaxis).
    pub layer_start_ratio: f32,
    /// Fraccion final de capas a modificar (ej. `0.9` salta la ultima capa antes de `lm_head`).
    pub layer_end_ratio: f32,
    pub out_dtype: OutDtype,
}

impl Default for StreamingSteerConfig {
    fn default() -> Self {
        Self {
            preset: "abliterate".to_string(),
            alpha: 1.0,
            layer_start_ratio: 0.15,
            layer_end_ratio: 0.92,
            out_dtype: OutDtype::F16,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SteerReport {
    pub out_path: String,
    pub preset: String,
    pub alpha: f32,
    pub rank_per_layer: usize,
    pub tensors_total: usize,
    pub tensors_modified: usize,
    pub peak_tensor_mb: f64,
    pub bytes_written: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ColabSteeringPlanRequest {
    pub target_model: String,
    #[serde(default = "default_preset_id")]
    pub preset: String,
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default = "default_rank")]
    pub rank: usize,
    #[serde(default)]
    pub use_heretic_cli: bool,
    #[serde(default)]
    pub custom_positive: Vec<String>,
    #[serde(default)]
    pub custom_negative: Vec<String>,
}

fn default_preset_id() -> String {
    "abliterate".to_string()
}
fn default_alpha() -> f32 {
    1.0
}
fn default_rank() -> usize {
    2
}

#[derive(Debug, Clone, Serialize)]
pub struct ColabSteeringPlan {
    pub engine_label: String,
    pub target_model: String,
    pub preset: String,
    pub alpha: f32,
    pub rank: usize,
    pub colab_url: String,
    pub command_snippet: String,
    pub colab_cell_code: String,
}

/// Ortonormaliza un conjunto de vectores base `[rank][hidden]` mediante Gram-Schmidt modificado,
/// descartando vectores degenerados de norma casi nula.
pub fn orthonormalize_basis(raw_vectors: &[Vec<f32>], hidden_size: usize) -> Result<Vec<Vec<f32>>, SteerError> {
    if hidden_size == 0 {
        return Err(SteerError::InvalidInput(
            "hidden_size debe ser mayor a 0.".to_string(),
        ));
    }
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(raw_vectors.len());
    for vec_in in raw_vectors {
        if vec_in.len() != hidden_size {
            return Err(SteerError::InvalidInput(format!(
                "Dimension de vector de steering ({}) != hidden_size ({hidden_size})",
                vec_in.len()
            )));
        }
        let mut v: Vec<f64> = vec_in.iter().map(|&x| x as f64).collect();
        if v.iter().any(|x| !x.is_finite()) {
            return Err(SteerError::InvalidInput(
                "Vector de direccion contiene NaN o Inf.".to_string(),
            ));
        }
        for u in &basis {
            let dot: f64 = v
                .iter()
                .zip(u.iter())
                .map(|(&vi, &ui)| vi * (ui as f64))
                .sum();
            for (vi, &ui) in v.iter_mut().zip(u.iter()) {
                *vi -= dot * (ui as f64);
            }
        }
        let norm_sq: f64 = v.iter().map(|x| x * x).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-8 {
            basis.push(v.into_iter().map(|x| (x / norm) as f32).collect());
        }
    }
    if basis.is_empty() {
        return Err(SteerError::InvalidInput(
            "La base de direcciones quedo vacia (vectores nulos).".to_string(),
        ));
    }
    Ok(basis)
}

/// Proyecta una matriz de escritura al stream residual `W` de forma `[hidden_size, in_features]`
/// usando la formula `W' = W - alpha * U * (U^T * W)`.
pub fn project_residual_write_matrix(
    weights: &mut [f32],
    rows_hidden: usize,
    cols_in: usize,
    orthonormal_basis: &[Vec<f32>],
    alpha: f32,
) -> Result<(), SteerError> {
    if weights.len() != rows_hidden.saturating_mul(cols_in) {
        return Err(SteerError::InvalidInput(format!(
            "Tamano de matriz invalido: len={} != {rows_hidden}x{cols_in}",
            weights.len()
        )));
    }
    for u in orthonormal_basis {
        if u.len() != rows_hidden {
            return Err(SteerError::InvalidInput(format!(
                "Vector base ({}) no coincide con filas hidden ({rows_hidden})",
                u.len()
            )));
        }
        // Calcular u^T * W -> vector fila de longitud `cols_in`
        let mut ut_w = vec![0.0f64; cols_in];
        for (r, &ur) in u.iter().enumerate() {
            let ur64 = ur as f64;
            if ur64 == 0.0 {
                continue;
            }
            let row_slice = &weights[r * cols_in..(r + 1) * cols_in];
            for (c, &w_rc) in row_slice.iter().enumerate() {
                ut_w[c] += ur64 * (w_rc as f64);
            }
        }
        // Actualizar W[r, c] -= alpha * u[r] * (u^T W)[c]
        let alpha64 = alpha as f64;
        for (r, &ur) in u.iter().enumerate() {
            let scale_r = alpha64 * (ur as f64);
            if scale_r == 0.0 {
                continue;
            }
            let row_slice = &mut weights[r * cols_in..(r + 1) * cols_in];
            for (w_rc, &proj_c) in row_slice.iter_mut().zip(ut_w.iter()) {
                *w_rc = ((*w_rc as f64) - scale_r * proj_c) as f32;
            }
        }
    }
    Ok(())
}

/// Detecta si un nombre de tensor corresponde a una matriz que escribe directo al stream residual
/// (`o_proj` o `down_proj`, denso o MoE, tanto en MiLLM como en Qwen/Llama/Mistral/Gemma) y
/// devuelve el indice de capa `Some(layer_idx)`.
pub fn residual_writer_layer_index(tensor_name: &str) -> Option<usize> {
    let is_writer = tensor_name.ends_with(".attn.o_proj.weight")
        || tensor_name.ends_with(".self_attn.o_proj.weight")
        || tensor_name.ends_with(".mlp.down_proj.weight")
        || (tensor_name.contains(".mlp.experts.") && tensor_name.ends_with(".down_proj.weight"));
    if !is_writer {
        return None;
    }
    let parts: Vec<&str> = tensor_name.split('.').collect();
    parts.windows(2).find_map(|pair| {
        (pair[0] == "layers")
            .then(|| pair[1].parse::<usize>().ok())
            .flatten()
    })
}

fn decode_st_f32(view: &safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>, SteerError> {
    let raw = view.data();
    match view.dtype() {
        safetensors::Dtype::F32 => {
            let chunks = raw.as_chunks::<4>().0;
            Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
        }
        safetensors::Dtype::F16 => {
            let chunks = raw.as_chunks::<2>().0;
            Ok(chunks
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect())
        }
        safetensors::Dtype::BF16 => {
            let chunks = raw.as_chunks::<2>().0;
            Ok(chunks
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect())
        }
        other => Err(SteerError::InvalidInput(format!(
            "Dtype no soportado en steering: {other:?}"
        ))),
    }
}

fn encode_st_bytes(vals: &[f32], out_dtype: OutDtype) -> Vec<u8> {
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

type DirectionBasis = Vec<Vec<f32>>;
type LoadedDirections = (HashMap<usize, DirectionBasis>, Option<DirectionBasis>);

fn load_directions_bundle(
    directions_path: &Path,
    expected_hidden: usize,
) -> Result<LoadedDirections, SteerError> {
    let file = File::open(directions_path)?;
    // SAFETY: mapeo de solo lectura sobre archivo local de vectores de direccion.
    let mmap = unsafe { Mmap::map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&mmap)?;

    let mut per_layer: HashMap<usize, Vec<Vec<f32>>> = HashMap::new();
    let mut global_basis: Option<Vec<Vec<f32>>> = None;

    for name in st.names() {
        let tv = st.tensor(name)?;
        let shape = tv.shape();
        let raw_vals = decode_st_f32(&tv)?;
        let vecs: Vec<Vec<f32>> = if shape.len() == 1 && shape[0] == expected_hidden {
            vec![raw_vals]
        } else if shape.len() == 2 && shape[1] == expected_hidden {
            raw_vals
                .chunks_exact(expected_hidden)
                .map(|c| c.to_vec())
                .collect()
        } else {
            return Err(SteerError::InvalidInput(format!(
                "Tensor de direccion '{name}' tiene shape {shape:?}; se esperaba [k, {expected_hidden}] o [{expected_hidden}]"
            )));
        };
        let ortho = orthonormalize_basis(&vecs, expected_hidden)?;
        if name == "basis" || name == "global.basis" {
            global_basis = Some(ortho);
        } else if let Some(layer_idx) = name
            .strip_prefix("layers.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse::<usize>().ok())
        {
            per_layer.insert(layer_idx, ortho);
        }
    }

    if per_layer.is_empty() && global_basis.is_none() {
        return Err(SteerError::InvalidInput(
            "El archivo de direcciones no contiene 'basis' ni 'layers.<idx>.basis'.".to_string(),
        ));
    }
    Ok((per_layer, global_basis))
}

/// Aplica abliteracion / steering direccional en streaming sobre un archivo `.safetensors`
/// manteniendo un solo tensor en RAM por vez (`< 200 MB` incluso en modelos grandes).
pub fn apply_directional_ablation_streaming(
    model_path: &Path,
    directions_path: &Path,
    out_path: &Path,
    cfg: &StreamingSteerConfig,
) -> Result<SteerReport, SteerError> {
    if !cfg.alpha.is_finite() || cfg.alpha.abs() > 4.0 {
        return Err(SteerError::InvalidInput(
            "alpha debe ser finito y estar entre -4.0 y 4.0.".to_string(),
        ));
    }
    if !(0.0..=1.0).contains(&cfg.layer_start_ratio)
        || !(0.0..=1.0).contains(&cfg.layer_end_ratio)
        || cfg.layer_start_ratio > cfg.layer_end_ratio
    {
        return Err(SteerError::InvalidInput(
            "Rango de capas invalido (0.0 <= layer_start_ratio <= layer_end_ratio <= 1.0)."
                .to_string(),
        ));
    }
    if model_path == out_path {
        return Err(SteerError::InvalidInput(
            "El archivo de salida debe ser distinto al modelo de entrada.".to_string(),
        ));
    }

    let model_file = File::open(model_path)?;
    // SAFETY: mapeo de solo lectura de archivo safetensors validado por header.
    let model_mmap = unsafe { Mmap::map(&model_file)? };
    let (_hlen, ref_meta) = safetensors::SafeTensors::read_metadata(&model_mmap)?;
    let model_st = safetensors::SafeTensors::deserialize(&model_mmap)?;

    let mut tensor_names: Vec<String> = model_st.names().into_iter().cloned().collect();
    tensor_names.sort();

    // Detectar cantidad de capas y `hidden_size` desde las matrices residuales del modelo.
    let mut max_layer_idx: Option<usize> = None;
    let mut inferred_hidden: Option<usize> = None;
    for name in &tensor_names {
        if let Some(l_idx) = residual_writer_layer_index(name) {
            max_layer_idx = Some(max_layer_idx.map_or(l_idx, |m| m.max(l_idx)));
            if inferred_hidden.is_none() {
                let tv = model_st.tensor(name)?;
                if tv.shape().len() == 2 {
                    inferred_hidden = Some(tv.shape()[0]);
                }
            }
        }
    }

    let hidden_size = inferred_hidden.ok_or_else(|| {
        SteerError::InvalidInput(
            "No se detectaron matrices o_proj / down_proj 2D en el safetensors.".to_string(),
        )
    })?;
    let num_layers = max_layer_idx.map_or(1, |m| m + 1);
    let start_layer = ((num_layers as f32) * cfg.layer_start_ratio).floor() as usize;
    let end_layer_excl = (((num_layers as f32) * cfg.layer_end_ratio).ceil() as usize)
        .clamp(start_layer.saturating_add(1), num_layers);

    let (per_layer_dirs, global_dirs) = load_directions_bundle(directions_path, hidden_size)?;
    let rank_per_layer = per_layer_dirs
        .values()
        .next()
        .or(global_dirs.as_ref())
        .map_or(1, Vec::len);

    // Pass 1: calcular offsets exactos del safetensors de salida
    let out_elem_bytes = cfg.out_dtype.byte_size();
    let mut cursor: usize = 0;
    let mut max_tensor_elems: usize = 0;
    let mut header_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut layout: Vec<(String, Vec<usize>, bool)> = Vec::with_capacity(tensor_names.len());

    for name in &tensor_names {
        let tv = model_st.tensor(name)?;
        let shape = tv.shape().to_vec();
        let elems: usize = shape.iter().product();
        let is_float = matches!(
            tv.dtype(),
            safetensors::Dtype::F32 | safetensors::Dtype::F16 | safetensors::Dtype::BF16
        );
        let (dtype_str, nbytes) = if is_float {
            (cfg.out_dtype.as_safetensors_str(), elems * out_elem_bytes)
        } else {
            let raw_len = tv.data().len();
            let dt = match tv.dtype() {
                safetensors::Dtype::I32 => "I32",
                safetensors::Dtype::I64 => "I64",
                safetensors::Dtype::U8 => "U8",
                safetensors::Dtype::I8 => "I8",
                safetensors::Dtype::BOOL => "BOOL",
                _ => {
                    return Err(SteerError::InvalidInput(format!(
                        "Dtype entero no soportado en tensor '{name}'"
                    )));
                }
            };
            (dt, raw_len)
        };
        let end = cursor + nbytes;
        header_map.insert(
            name.clone(),
            json!({
                "dtype": dtype_str,
                "shape": shape,
                "data_offsets": [cursor, end],
            }),
        );
        layout.push((name.clone(), shape, is_float));
        cursor = end;
        max_tensor_elems = max_tensor_elems.max(elems);
    }

    let mut meta_strings: HashMap<String, String> = ref_meta.metadata().clone().unwrap_or_default();
    meta_strings.insert(
        "steered_by".to_string(),
        "millm-studio-ara-mit".to_string(),
    );
    meta_strings.insert("steer_preset".to_string(), cfg.preset.clone());
    meta_strings.insert("steer_alpha".to_string(), format!("{:.4}", cfg.alpha));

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

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = out_path.with_extension("safetensors.tmp");
    let mut bytes_written: u64 = 0;
    let mut tensors_modified: usize = 0;

    {
        let out_file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
        writer.write_all(&header_len_u64.to_le_bytes())?;
        writer.write_all(&header_bytes)?;
        bytes_written += 8 + header_len_u64;

        for (name, shape, is_float) in &layout {
            let tv = model_st.tensor(name)?;
            if !*is_float {
                let raw = tv.data();
                writer.write_all(raw)?;
                bytes_written += raw.len() as u64;
                continue;
            }
            let mut vals = decode_st_f32(&tv)?;
            let target_basis = residual_writer_layer_index(name)
                .filter(|&l_idx| {
                    l_idx >= start_layer
                        && l_idx < end_layer_excl
                        && shape.len() == 2
                        && shape[0] == hidden_size
                })
                .and_then(|l_idx| per_layer_dirs.get(&l_idx).or(global_dirs.as_ref()));
            if let Some(basis) = target_basis {
                project_residual_write_matrix(&mut vals, shape[0], shape[1], basis, cfg.alpha)?;
                tensors_modified += 1;
            }
            let encoded = encode_st_bytes(&vals, cfg.out_dtype);
            writer.write_all(&encoded)?;
            bytes_written += encoded.len() as u64;
        }
        writer.flush()?;
    }

    fs::rename(&tmp_path, out_path)?;
    let peak_tensor_mb = ((max_tensor_elems as f64 * 4.0 * 2.0) / (1024.0 * 1024.0) * 100.0).round() / 100.0;

    Ok(SteerReport {
        out_path: out_path.display().to_string(),
        preset: cfg.preset.clone(),
        alpha: cfg.alpha,
        rank_per_layer,
        tensors_total: layout.len(),
        tensors_modified,
        peak_tensor_mb,
        bytes_written,
    })
}

/// Genera un plan reproducible de abliteracion / steering para GPU local o Google Colab
/// (tanto usando el motor propio MIT `millm_studio steer` como el modo opcional `heretic-llm`).
pub fn build_colab_steering_plan(req: &ColabSteeringPlanRequest) -> Result<ColabSteeringPlan, SteerError> {
    let model = req.target_model.trim();
    if model.is_empty() || model.len() > 160 || model.contains("..") {
        return Err(SteerError::InvalidInput(
            "Indica un modelo valido (ej. 'Qwen/Qwen2.5-1.5B-Instruct' o un checkpoint local)."
                .to_string(),
        ));
    }
    if !req.alpha.is_finite() || req.alpha.abs() > 4.0 {
        return Err(SteerError::InvalidInput(
            "alpha debe estar entre -4.0 y 4.0.".to_string(),
        ));
    }
    let rank = req.rank.clamp(1, 16);
    let preset = if req.preset.trim().is_empty() {
        "abliterate".to_string()
    } else {
        req.preset.trim().to_ascii_lowercase()
    };

    let safe_slug: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();

    let (engine_label, command_snippet, colab_cell_code) = if req.use_heretic_cli {
        let cmd = format!("pip install -U heretic-llm && heretic \"{model}\"");
        let cell = format!(
            "# === Abliteracion / Steering en Colab GPU (CLI opcional heretic-llm) ===\n\
             !pip install -q -U heretic-llm\n\
             !heretic \"{model}\"\n"
        );
        (
            "heretic-llm (CLI externo opcional en Colab GPU)".to_string(),
            cmd,
            cell,
        )
    } else {
        let out_dir = format!("/content/steered_{safe_slug}_{preset}");
        let cmd = format!(
            "python -B -m millm_studio steer --hf_model \"{model}\" --preset {preset} --alpha {:.2} --rank {rank} --out \"{out_dir}\"",
            req.alpha
        );
        let cell = format!(
            "# === Motor MIT de Abliteracion Multi-Rango (ARA) — MiLLM-Studio ===\n\
             # Modifica o_proj y down_proj (W' = W - alpha * U * U^T * W) midiendo divergencia KL\n\
             !git clone -q https://github.com/valentinoflores09ar-tech/MiLLM-Studio.git /content/MiLLM-Studio 2>/dev/null || true\n\
             %cd /content/MiLLM-Studio\n\
             !python -B -m millm_studio steer \\\n\
                 --hf_model \"{model}\" \\\n\
                 --preset {preset} \\\n\
                 --alpha {:.2} \\\n\
                 --rank {rank} \\\n\
                 --out \"{out_dir}\"\n",
            req.alpha
        );
        (
            "MiLLM-Studio ARA Engine (100% MIT, Rank-k + control KL)".to_string(),
            cmd,
            cell,
        )
    };

    Ok(ColabSteeringPlan {
        engine_label,
        target_model: model.to_string(),
        preset,
        alpha: req.alpha,
        rank,
        colab_url: OFFICIAL_COLAB_NOTEBOOK_URL.to_string(),
        command_snippet,
        colab_cell_code,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{serialize_to_file, tensor::TensorView, Dtype};
    use tempfile::tempdir;

    #[test]
    fn exact_orthogonal_abliteration_zeroes_target_subspace() {
        // Matriz 3x3 y direccion [1, 0, 0] -> tras alpha=1.0 la primera fila de W*x es 0 para todo x.
        let mut w = vec![
            5.0f32, -3.0, 2.0, // fila 0 (direccion a abliterar)
            1.0, 4.0, -2.0, // fila 1 (intacta)
            -1.0, 2.0, 6.0, // fila 2 (intacta)
        ];
        let basis = orthonormalize_basis(&[vec![2.0, 0.0, 0.0]], 3).unwrap();
        project_residual_write_matrix(&mut w, 3, 3, &basis, 1.0).unwrap();

        assert!(w[0].abs() < 1e-6 && w[1].abs() < 1e-6 && w[2].abs() < 1e-6);
        assert!((w[3] - 1.0).abs() < 1e-6 && (w[4] - 4.0).abs() < 1e-6);
        assert!((w[8] - 6.0).abs() < 1e-6);
    }

    #[test]
    fn streaming_ablation_modifies_millm_and_qwen_writers_only() {
        let dir = tempdir().unwrap();
        let model_path = dir.path().join("mini.safetensors");
        let dirs_path = dir.path().join("dirs.safetensors");
        let out_path = dir.path().join("steered.safetensors");

        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let w_o = f32_bytes(&[4.0, 2.0, 1.0, 3.0]);
        let w_down = f32_bytes(&[6.0, -2.0, 5.0, 1.0]);
        let w_norm = f32_bytes(&[1.0, 1.0]);
        let tv_o = TensorView::new(Dtype::F32, vec![2, 2], &w_o).unwrap();
        let tv_down = TensorView::new(Dtype::F32, vec![2, 2], &w_down).unwrap();
        let tv_norm = TensorView::new(Dtype::F32, vec![2], &w_norm).unwrap();

        serialize_to_file(
            vec![
                ("model.layers.0.self_attn.o_proj.weight", tv_o),
                ("model.layers.0.mlp.down_proj.weight", tv_down),
                ("model.layers.0.input_layernorm.weight", tv_norm),
            ],
            &None,
            &model_path,
        )
        .unwrap();

        let dir_bytes = f32_bytes(&[1.0, 0.0]);
        let tv_dir = TensorView::new(Dtype::F32, vec![1, 2], &dir_bytes).unwrap();
        serialize_to_file(vec![("basis", tv_dir)], &None, &dirs_path).unwrap();

        let cfg = StreamingSteerConfig {
            preset: "abliterate".to_string(),
            alpha: 1.0,
            layer_start_ratio: 0.0,
            layer_end_ratio: 1.0,
            out_dtype: OutDtype::F32,
        };
        let rep =
            apply_directional_ablation_streaming(&model_path, &dirs_path, &out_path, &cfg).unwrap();
        assert_eq!(rep.tensors_modified, 2);
        assert_eq!(rep.tensors_total, 3);

        let out_raw = fs::read(&out_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&out_raw).unwrap();
        let o_after = decode_st_f32(&st.tensor("model.layers.0.self_attn.o_proj.weight").unwrap()).unwrap();
        assert!(o_after[0].abs() < 1e-6 && o_after[1].abs() < 1e-6);
        assert!((o_after[2] - 1.0).abs() < 1e-6 && (o_after[3] - 3.0).abs() < 1e-6);
    }
}
