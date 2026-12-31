//! Motor de inferencia nativo MiLLM-ES sobre GGUF v3 (sin llama.cpp, sin Python).
//!
//! Arquitectura soportada (la que exporta `millm_studio/export_gguf.py`):
//! Transformer denso decoder-only estilo Llama/Qwen3 con RMSNorm pre-norm,
//! GQA, RoPE split-half (NeoX) con escalado linear opcional, QK-Norm opcional,
//! SwiGLU y weight tying opcional (`output.weight` o `token_embd.weight`).
//!
//! Pesos leidos por mmap y dequantizados on-the-fly (F32/F16/Q4_0/Q8_0).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime};

use half::f16;
use millm_tokenizer::BpeTokenizer;

use crate::engine::{
    EchoTestBackend, EngineError, GenerateRequest, GenerateResponse, InferenceBackend,
    LocalLlamaCliBackend, TokenCandidate, TokenTrace,
};
use crate::gguf::GgufFile;
use crate::quant;
use crate::sampler::{SampleOutcome, Sampler, SamplingParams};

// Limites defensivos de configuracion para evitar allocaciones absurdas con
// GGUF manipulados.
const MAX_VOCAB: usize = 4_000_000;
const MAX_CONTEXT: usize = 1_000_000;
const MAX_EMBEDDING: usize = 65_536;
const MAX_LAYERS: usize = 2_048;
const MAX_FFN: usize = 2_000_000;
const MAX_HEADS: usize = 4_096;
const MAX_HEAD_DIM: usize = 4_096;

#[derive(Debug, Clone)]
pub struct NativeConfig {
    pub architecture: String,
    pub name: String,
    pub file_type: Option<u32>,
    pub vocab_size: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub block_count: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_scaling_factor: f32,
    pub rope_original_context_length: Option<usize>,
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidGguf(msg.into())
}

fn req_u64(gguf: &GgufFile, key: &str) -> Result<u64, EngineError> {
    let v = gguf.require(key)?;
    v.as_u64().ok_or_else(|| {
        invalid(format!(
            "El metadato '{key}' debe ser un entero no negativo"
        ))
    })
}

fn opt_u64(gguf: &GgufFile, key: &str) -> Result<Option<u64>, EngineError> {
    match gguf.get(key) {
        None => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            invalid(format!(
                "El metadato '{key}' debe ser un entero no negativo"
            ))
        }),
    }
}

fn dim_usize(v: u64, key: &str, max: usize) -> Result<usize, EngineError> {
    let x = usize::try_from(v)
        .map_err(|_| invalid(format!("El metadato '{key}' esta fuera de rango: {v}")))?;
    if x == 0 || x > max {
        return Err(invalid(format!(
            "El metadato '{key}' tiene un valor invalido: {v} (rango permitido 1..={max})"
        )));
    }
    Ok(x)
}

impl NativeConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let arch = gguf
            .require("general.architecture")?
            .as_str()
            .ok_or_else(|| invalid("El metadato 'general.architecture' debe ser un string"))?
            .to_string();
        if arch != "llama" && arch != "qwen3" {
            return Err(EngineError::UnsupportedGguf(format!(
                "arquitectura '{arch}' no soportada (solo modelos densos 'llama' o 'qwen3')"
            )));
        }
        if let Some(v) = gguf.get(&format!("{arch}.expert_count")) {
            if v.as_u64().unwrap_or(0) > 0 {
                return Err(EngineError::UnsupportedGguf(
                    "los modelos MoE (expert_count > 0) no estan soportados en Fase 6a".to_string(),
                ));
            }
        }
        let name = gguf
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("MiLLM-ES")
            .to_string();
        let file_type =
            opt_u64(gguf, "general.file_type")?.map(|v| u32::try_from(v).unwrap_or(u32::MAX));

        let vocab_size = dim_usize(
            req_u64(gguf, &format!("{arch}.vocab_size"))?,
            "vocab_size",
            MAX_VOCAB,
        )?;
        let context_length = dim_usize(
            req_u64(gguf, &format!("{arch}.context_length"))?,
            "context_length",
            MAX_CONTEXT,
        )?;
        if context_length < 2 {
            return Err(invalid(
                "context_length debe ser >= 2 para poder generar al menos un token",
            ));
        }
        let embedding_length = dim_usize(
            req_u64(gguf, &format!("{arch}.embedding_length"))?,
            "embedding_length",
            MAX_EMBEDDING,
        )?;
        let block_count = dim_usize(
            req_u64(gguf, &format!("{arch}.block_count"))?,
            "block_count",
            MAX_LAYERS,
        )?;
        let feed_forward_length = dim_usize(
            req_u64(gguf, &format!("{arch}.feed_forward_length"))?,
            "feed_forward_length",
            MAX_FFN,
        )?;
        let head_count = dim_usize(
            req_u64(gguf, &format!("{arch}.attention.head_count"))?,
            "attention.head_count",
            MAX_HEADS,
        )?;
        let head_count_kv = match opt_u64(gguf, &format!("{arch}.attention.head_count_kv"))? {
            Some(v) => dim_usize(v, "attention.head_count_kv", MAX_HEADS)?,
            None => head_count,
        };
        if !head_count.is_multiple_of(head_count_kv) {
            return Err(invalid(format!(
                "head_count ({head_count}) debe ser multiplo de head_count_kv ({head_count_kv})"
            )));
        }
        let key_length = opt_u64(gguf, &format!("{arch}.attention.key_length"))?;
        let value_length = opt_u64(gguf, &format!("{arch}.attention.value_length"))?;
        let head_dim = match key_length {
            Some(v) => dim_usize(v, "attention.key_length", MAX_HEAD_DIM)?,
            None => {
                if !embedding_length.is_multiple_of(head_count) {
                    return Err(invalid(format!(
                        "embedding_length ({embedding_length}) no es divisible por head_count ({head_count}) y falta attention.key_length"
                    )));
                }
                embedding_length / head_count
            }
        };
        if !head_dim.is_multiple_of(2) {
            return Err(invalid(format!(
                "head_dim ({head_dim}) debe ser par para RoPE split-half"
            )));
        }
        if let Some(v) = value_length {
            if v != head_dim as u64 {
                return Err(EngineError::UnsupportedGguf(format!(
                    "attention.value_length ({v}) distinto de key_length ({head_dim}) no soportado"
                )));
            }
        }
        match opt_u64(gguf, &format!("{arch}.rope.dimension_count"))? {
            Some(v) if v != head_dim as u64 => {
                return Err(EngineError::UnsupportedGguf(format!(
                    "rope.dimension_count ({v}) distinto de head_dim ({head_dim}) no soportado"
                )));
            }
            _ => {}
        }

        let rms_eps = match gguf.get(&format!("{arch}.attention.layer_norm_rms_epsilon")) {
            Some(v) => v
                .as_f32()
                .ok_or_else(|| invalid("attention.layer_norm_rms_epsilon debe ser numerico"))?,
            None => 1e-6,
        };
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(invalid(format!(
                "attention.layer_norm_rms_epsilon invalido: {rms_eps}"
            )));
        }
        let rope_freq_base = match gguf.get(&format!("{arch}.rope.freq_base")) {
            Some(v) => v
                .as_f32()
                .ok_or_else(|| invalid("rope.freq_base debe ser numerico"))?,
            None => 10_000.0,
        };
        if !rope_freq_base.is_finite() || rope_freq_base <= 0.0 {
            return Err(invalid(format!(
                "rope.freq_base invalido: {rope_freq_base}"
            )));
        }
        let scaling_type = gguf
            .get(&format!("{arch}.rope.scaling.type"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase());
        if let Some(ref t) = scaling_type {
            if t == "yarn" {
                return Err(EngineError::UnsupportedGguf(
                    "rope.scaling.type='yarn' no esta soportado en Rust (solo 'linear' o sin escalado)"
                        .to_string(),
                ));
            }
            if t != "linear" && t != "none" {
                return Err(EngineError::UnsupportedGguf(format!(
                    "rope.scaling.type '{t}' no soportado (solo 'linear' o sin escalado)"
                )));
            }
        }
        let rope_scaling_factor = match gguf.get(&format!("{arch}.rope.scaling.factor")) {
            Some(v) => v
                .as_f32()
                .ok_or_else(|| invalid("rope.scaling.factor debe ser numerico"))?,
            None => 1.0,
        };
        if !rope_scaling_factor.is_finite() || rope_scaling_factor < 1.0 {
            return Err(invalid(format!(
                "rope.scaling.factor invalido: {rope_scaling_factor} (debe ser >= 1.0)"
            )));
        }
        let rope_original_context_length = opt_u64(
            gguf,
            &format!("{arch}.rope.scaling.original_context_length"),
        )?
        .map(|v| v as usize);

        Ok(Self {
            architecture: arch,
            name,
            file_type,
            vocab_size,
            context_length,
            embedding_length,
            block_count,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            rms_eps,
            rope_freq_base,
            rope_scaling_factor,
            rope_original_context_length,
        })
    }

    /// Escala aplicada a la posicion antes de RoPE (linear scaling).
    pub fn rope_position_scale(&self) -> f32 {
        if self.rope_scaling_factor > 1.0 {
            self.rope_scaling_factor
        } else {
            1.0
        }
    }
}

struct ParsedTokenizer {
    tokenizer: BpeTokenizer,
    eos_ids: Vec<u32>,
    bos_id: Option<u32>,
    add_bos: bool,
}

fn push_unique(dst: &mut Vec<u32>, id: u32) {
    if !dst.contains(&id) {
        dst.push(id);
    }
}

fn parse_tokenizer(gguf: &GgufFile, vocab_size: usize) -> Result<ParsedTokenizer, EngineError> {
    if let Some(model) = gguf.get("tokenizer.ggml.model") {
        let m = model
            .as_str()
            .ok_or_else(|| invalid("tokenizer.ggml.model debe ser string"))?;
        if m != "gpt2" {
            return Err(EngineError::UnsupportedGguf(format!(
                "tokenizer.ggml.model '{m}' no soportado (solo 'gpt2' byte-level BPE)"
            )));
        }
    }
    let tokens_refs = gguf
        .require("tokenizer.ggml.tokens")?
        .as_str_slice()
        .ok_or_else(|| invalid("tokenizer.ggml.tokens debe ser un array de strings"))?;
    if tokens_refs.len() != vocab_size {
        return Err(invalid(format!(
            "tokenizer.ggml.tokens tiene {} entradas pero vocab_size es {vocab_size}",
            tokens_refs.len()
        )));
    }
    let tokens: Vec<String> = tokens_refs.into_iter().map(str::to_string).collect();
    let token_types: Vec<i32> = match gguf.get("tokenizer.ggml.token_type") {
        Some(v) => {
            let raw = v
                .as_i64_vec()
                .ok_or_else(|| invalid("tokenizer.ggml.token_type debe ser un array de enteros"))?;
            if raw.len() != tokens.len() {
                return Err(invalid(format!(
                    "tokenizer.ggml.token_type tiene {} entradas y hay {} tokens",
                    raw.len(),
                    tokens.len()
                )));
            }
            raw.into_iter()
                .map(|x| i32::try_from(x).unwrap_or(1))
                .collect()
        }
        None => vec![1i32; tokens.len()],
    };
    let merges: Vec<String> = match gguf.get("tokenizer.ggml.merges") {
        Some(v) => v
            .as_str_slice()
            .ok_or_else(|| invalid("tokenizer.ggml.merges debe ser un array de strings"))?
            .into_iter()
            .map(str::to_string)
            .collect(),
        None => Vec::new(),
    };
    let tokenizer = BpeTokenizer::from_gguf_parts(tokens, &token_types, merges)
        .map_err(|e| invalid(format!("Tokenizador GGUF invalido: {e}")))?;

    let get_id = |key: &str| -> Result<Option<u32>, EngineError> {
        match gguf.get(key) {
            None => Ok(None),
            Some(v) => {
                let raw = v
                    .as_u64()
                    .ok_or_else(|| invalid(format!("{key} debe ser un entero no negativo")))?;
                let id = u32::try_from(raw)
                    .map_err(|_| invalid(format!("{key} fuera de rango: {raw}")))?;
                if id as usize >= vocab_size {
                    return Err(invalid(format!(
                        "{key}={id} fuera del vocabulario ({vocab_size})"
                    )));
                }
                Ok(Some(id))
            }
        }
    };

    let bos_id = match get_id("tokenizer.ggml.bos_token_id")? {
        Some(id) => Some(id),
        None => tokenizer.token_to_id("<|bos|>"),
    };
    let add_bos = gguf
        .get("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let mut eos_ids = Vec::new();
    if let Some(id) = match get_id("tokenizer.ggml.eos_token_id")? {
        Some(id) => Some(id),
        None => tokenizer
            .token_to_id("<|eos|>")
            .or_else(|| (vocab_size > 2).then_some(2)),
    } {
        push_unique(&mut eos_ids, id);
    }
    if let Some(id) = match get_id("tokenizer.ggml.eot_token_id")? {
        Some(id) => Some(id),
        None => tokenizer
            .token_to_id("<|end|>")
            .or_else(|| (vocab_size > 6).then_some(6)),
    } {
        push_unique(&mut eos_ids, id);
    }
    // Validar ids opcionales presentes.
    let _ = get_id("tokenizer.ggml.padding_token_id")?;
    let _ = get_id("tokenizer.ggml.unknown_token_id")?;

    Ok(ParsedTokenizer {
        tokenizer,
        eos_ids,
        bos_id,
        add_bos,
    })
}

#[derive(Debug, Clone, Copy)]
struct TensorRef {
    idx: usize,
    ggml_type: u32,
    rows: usize,
    cols: usize,
}

#[derive(Debug)]
struct LayerWeights {
    attn_norm: Vec<f32>,
    attn_q: TensorRef,
    attn_k: TensorRef,
    attn_v: TensorRef,
    attn_output: TensorRef,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_gate: TensorRef,
    ffn_up: TensorRef,
    ffn_down: TensorRef,
}

fn require_tensor<'a>(
    gguf: &'a GgufFile,
    name: &str,
) -> Result<(usize, &'a crate::gguf::TensorInfo), EngineError> {
    let idx = gguf.tensor_index(name).ok_or_else(|| {
        invalid(format!(
            "Falta el tensor requerido '{name}' en el GGUF (se espera el esquema del exportador MiLLM)"
        ))
    })?;
    let info = gguf
        .tensor_info(idx)
        .ok_or_else(|| invalid(format!("Tensor '{name}' sin metadata")))?;
    Ok((idx, info))
}

fn bind_matrix(
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<TensorRef, EngineError> {
    let (idx, info) = require_tensor(gguf, name)?;
    if info.dims.len() != 2 || info.dims[0] != cols as u64 || info.dims[1] != rows as u64 {
        return Err(invalid(format!(
            "Tensor '{name}' con dimensiones {:?}; se esperaba [{cols}, {rows}] (in_features, out_features)",
            info.dims
        )));
    }
    let bytes = gguf
        .tensor_bytes(idx)
        .ok_or_else(|| invalid(format!("Tensor '{name}' sin bytes accesibles")))?;
    quant::validate_matrix(info.ggml_type, bytes.len(), rows, cols)
        .map_err(|why| invalid(format!("Tensor '{name}': {why}")))?;
    Ok(TensorRef {
        idx,
        ggml_type: info.ggml_type,
        rows,
        cols,
    })
}

fn bind_vector(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, EngineError> {
    let (idx, info) = require_tensor(gguf, name)?;
    if info.dims.len() != 1 || info.dims[0] != len as u64 {
        return Err(invalid(format!(
            "Tensor '{name}' con dimensiones {:?}; se esperaba [{len}]",
            info.dims
        )));
    }
    let bytes = gguf
        .tensor_bytes(idx)
        .ok_or_else(|| invalid(format!("Tensor '{name}' sin bytes accesibles")))?;
    let mut out = vec![0f32; len];
    quant::dequantize(info.ggml_type, bytes, &mut out)
        .map_err(|why| invalid(format!("Tensor '{name}': {why}")))?;
    Ok(out)
}

const KV_CHUNK_POSITIONS: usize = 128;

#[derive(Debug)]
struct KvChunk {
    positions: usize,
    k: Vec<i8>,
    v: Vec<i8>,
    k_scales: Vec<f16>,
    v_scales: Vec<f16>,
}

/// Cache KV dinamico por chunks de `128` posiciones con cuantizacion simetrica
/// `i8` por cabeza y escala `f16` (~4x menos RAM que `f32` prealocado).
#[derive(Debug)]
pub struct KvCache {
    layers: usize,
    max_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    allocated_len: usize,
    chunks: Vec<KvChunk>,
}

#[inline]
fn quantize_head_i8(src: &[f32], dst: &mut [i8]) -> f16 {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        dst.fill(0);
        return f16::ZERO;
    }
    let scale = f16::from_f32(amax / 127.0);
    let scale_f32 = scale.to_f32();
    if scale_f32 == 0.0 || !scale_f32.is_finite() {
        dst.fill(0);
        return f16::ZERO;
    }
    let inv = 1.0 / scale_f32;
    for (slot, &v) in dst.iter_mut().zip(src.iter()) {
        *slot = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

impl KvCache {
    fn new(
        layers: usize,
        max_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, EngineError> {
        let kv_dim = n_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| EngineError::Runtime("KV-cache: dimensiones desbordadas".to_string()))?;
        let total = layers
            .checked_mul(max_len)
            .and_then(|x| x.checked_mul(kv_dim))
            .ok_or_else(|| EngineError::Runtime("KV-cache: dimensiones desbordadas".to_string()))?;
        if total > 256 * 1024 * 1024 {
            return Err(EngineError::Runtime(format!(
                "KV-cache demasiado grande ({total} elementos); reduce max_tokens o usa un modelo mas chico"
            )));
        }
        Ok(Self {
            layers,
            max_len,
            n_kv_heads,
            head_dim,
            kv_dim,
            allocated_len: 0,
            chunks: Vec::new(),
        })
    }

    /// Posiciones actualmente reservadas en RAM (crece en chunks de 128).
    pub fn allocated_len(&self) -> usize {
        self.allocated_len
    }

    /// Cantidad de chunks actualmente reservados.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Capacidad maxima logica permitida.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Bytes de datos + escalas actualmente reservados por el KV-cache.
    pub fn allocated_bytes(&self) -> usize {
        self.chunks
            .iter()
            .map(|c| c.k.len() + c.v.len() + (c.k_scales.len() + c.v_scales.len()) * 2)
            .sum()
    }

    fn ensure_capacity(&mut self, required_len: usize) -> Result<(), EngineError> {
        if required_len > self.max_len {
            return Err(EngineError::Runtime(format!(
                "KV-cache: posicion requerida {required_len} excede max_len {}",
                self.max_len
            )));
        }
        while self.allocated_len < required_len {
            let positions = KV_CHUNK_POSITIONS.min(self.max_len - self.allocated_len);
            let data_len = self.layers * positions * self.kv_dim;
            let scale_len = self.layers * positions * self.n_kv_heads;
            self.chunks.push(KvChunk {
                positions,
                k: vec![0i8; data_len],
                v: vec![0i8; data_len],
                k_scales: vec![f16::ZERO; scale_len],
                v_scales: vec![f16::ZERO; scale_len],
            });
            self.allocated_len += positions;
        }
        Ok(())
    }

    #[inline]
    fn write_kv(
        &mut self,
        layer: usize,
        pos: usize,
        k_row: &[f32],
        v_row: &[f32],
    ) -> Result<(), EngineError> {
        self.ensure_capacity(pos + 1)?;
        let chunk_idx = pos / KV_CHUNK_POSITIONS;
        let local_pos = pos % KV_CHUNK_POSITIONS;
        let chunk = &mut self.chunks[chunk_idx];
        let base_slot = layer * chunk.positions + local_pos;
        let data_off = base_slot * self.kv_dim;
        let scale_off = base_slot * self.n_kv_heads;
        for h in 0..self.n_kv_heads {
            let h_src = h * self.head_dim..(h + 1) * self.head_dim;
            let h_dst = data_off + h * self.head_dim..data_off + (h + 1) * self.head_dim;
            chunk.k_scales[scale_off + h] =
                quantize_head_i8(&k_row[h_src.clone()], &mut chunk.k[h_dst.clone()]);
            chunk.v_scales[scale_off + h] = quantize_head_i8(&v_row[h_src], &mut chunk.v[h_dst]);
        }
        Ok(())
    }

    #[inline]
    fn dot_q_k_head(&self, layer: usize, pos: usize, head: usize, q_vec: &[f32]) -> f32 {
        let chunk = &self.chunks[pos / KV_CHUNK_POSITIONS];
        let local_pos = pos % KV_CHUNK_POSITIONS;
        let base_slot = layer * chunk.positions + local_pos;
        let head_off = base_slot * self.kv_dim + head * self.head_dim;
        let scale = chunk.k_scales[base_slot * self.n_kv_heads + head].to_f32();
        let k_slice = &chunk.k[head_off..head_off + self.head_dim];
        let mut sum = 0.0f32;
        for (&q, &kq) in q_vec.iter().zip(k_slice.iter()) {
            sum += q * (kq as f32);
        }
        sum * scale
    }

    #[inline]
    fn add_weighted_v_head(
        &self,
        layer: usize,
        pos: usize,
        head: usize,
        weight: f32,
        out: &mut [f32],
    ) {
        let chunk = &self.chunks[pos / KV_CHUNK_POSITIONS];
        let local_pos = pos % KV_CHUNK_POSITIONS;
        let base_slot = layer * chunk.positions + local_pos;
        let head_off = base_slot * self.kv_dim + head * self.head_dim;
        let scale = chunk.v_scales[base_slot * self.n_kv_heads + head].to_f32();
        let ws = weight * scale;
        let v_slice = &chunk.v[head_off..head_off + self.head_dim];
        for (dst, &vq) in out.iter_mut().zip(v_slice.iter()) {
            *dst += ws * (vq as f32);
        }
    }
}

/// Modelo MiLLM-ES cargado desde un GGUF v3 con pesos mapeados en memoria.
#[derive(Debug)]
pub struct NativeModel {
    gguf: GgufFile,
    config: NativeConfig,
    tokenizer: BpeTokenizer,
    eos_ids: Vec<u32>,
    bos_id: Option<u32>,
    add_bos: bool,
    embed: TensorRef,
    lm_head: TensorRef,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    rope_inv_freq: Vec<f32>,
    rope_half: usize,
    rope_scale: f32,
}

impl NativeModel {
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(gguf)
    }

    pub fn from_gguf(gguf: GgufFile) -> Result<Self, EngineError> {
        let config = NativeConfig::from_gguf(&gguf)?;
        if gguf
            .tensors()
            .iter()
            .any(|t| t.name.contains("_exps") || t.name.contains("ffn_gate_inp"))
        {
            return Err(EngineError::UnsupportedGguf(
                "el GGUF contiene tensores de mezcla de expertos (MoE); Fase 6a solo soporta modelos densos"
                    .to_string(),
            ));
        }
        let parsed_tok = parse_tokenizer(&gguf, config.vocab_size)?;
        let hidden = config.embedding_length;
        let ffn = config.feed_forward_length;
        let head_dim = config.head_dim;
        let q_dim = config
            .head_count
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("head_count * head_dim desbordado"))?;
        let kv_dim = config
            .head_count_kv
            .checked_mul(head_dim)
            .ok_or_else(|| invalid("head_count_kv * head_dim desbordado"))?;

        let embed = bind_matrix(&gguf, "token_embd.weight", config.vocab_size, hidden)?;
        let output_norm = bind_vector(&gguf, "output_norm.weight", hidden)?;
        let lm_head = if gguf.tensor_index("output.weight").is_some() {
            bind_matrix(&gguf, "output.weight", config.vocab_size, hidden)?
        } else {
            // Weight tying: se reutiliza la matriz de embeddings como lm_head.
            embed
        };

        let mut layers = Vec::with_capacity(config.block_count);
        for i in 0..config.block_count {
            let p = format!("blk.{i}.");
            let attn_norm = bind_vector(&gguf, &format!("{p}attn_norm.weight"), hidden)?;
            let attn_q = bind_matrix(&gguf, &format!("{p}attn_q.weight"), q_dim, hidden)?;
            let attn_k = bind_matrix(&gguf, &format!("{p}attn_k.weight"), kv_dim, hidden)?;
            let attn_v = bind_matrix(&gguf, &format!("{p}attn_v.weight"), kv_dim, hidden)?;
            let attn_output = bind_matrix(&gguf, &format!("{p}attn_output.weight"), hidden, q_dim)?;
            let qn_name = format!("{p}attn_q_norm.weight");
            let kn_name = format!("{p}attn_k_norm.weight");
            let has_qn = gguf.tensor_index(&qn_name).is_some();
            let has_kn = gguf.tensor_index(&kn_name).is_some();
            if has_qn != has_kn {
                return Err(invalid(format!(
                    "Capa {i}: attn_q_norm y attn_k_norm deben existir juntos"
                )));
            }
            let (q_norm, k_norm) = if has_qn {
                (
                    Some(bind_vector(&gguf, &qn_name, head_dim)?),
                    Some(bind_vector(&gguf, &kn_name, head_dim)?),
                )
            } else {
                (None, None)
            };
            let ffn_norm = bind_vector(&gguf, &format!("{p}ffn_norm.weight"), hidden)?;
            let ffn_gate = bind_matrix(&gguf, &format!("{p}ffn_gate.weight"), ffn, hidden)?;
            let ffn_up = bind_matrix(&gguf, &format!("{p}ffn_up.weight"), ffn, hidden)?;
            let ffn_down = bind_matrix(&gguf, &format!("{p}ffn_down.weight"), hidden, ffn)?;
            layers.push(LayerWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                q_norm,
                k_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let rope_half = head_dim / 2;
        let rope_inv_freq: Vec<f32> = (0..rope_half)
            .map(|j| {
                let exponent = (2 * j) as f32 / head_dim as f32;
                1.0f32 / config.rope_freq_base.powf(exponent)
            })
            .collect();
        let rope_scale = config.rope_position_scale();

        Ok(Self {
            gguf,
            config,
            tokenizer: parsed_tok.tokenizer,
            eos_ids: parsed_tok.eos_ids,
            bos_id: parsed_tok.bos_id,
            add_bos: parsed_tok.add_bos,
            embed,
            lm_head,
            output_norm,
            layers,
            rope_inv_freq,
            rope_half,
            rope_scale,
        })
    }

    pub fn config(&self) -> &NativeConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> &BpeTokenizer {
        &self.tokenizer
    }

    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    /// Codifica texto a ids reconociendo tokens especiales `<|...|>`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = self.tokenizer.encode(text, true);
        if self.add_bos {
            if let Some(bos) = self.bos_id {
                if ids.first().copied() != Some(bos) {
                    ids.insert(0, bos);
                }
            }
        }
        ids
    }

    /// Decodifica ids a texto UTF-8 (Byte-Level BPE). Los especiales se omiten
    /// por defecto en la salida del modelo.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        self.tokenizer.decode(ids, skip_special)
    }

    fn tensor_bytes(&self, t: &TensorRef) -> Result<&[u8], EngineError> {
        self.gguf.tensor_bytes(t.idx).ok_or_else(|| {
            invalid(format!(
                "Tensor idx {} sin bytes accesibles en el mmap",
                t.idx
            ))
        })
    }

    fn matmul(
        &self,
        t: &TensorRef,
        x: &[f32],
        seq: usize,
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        let bytes = self.tensor_bytes(t)?;
        quant::matmul(t.ggml_type, bytes, t.rows, t.cols, x, seq, out)
            .map_err(|why| EngineError::InvalidGguf(format!("Fallo matmul nativo: {why}")))
    }

    fn dequant_row(&self, t: &TensorRef, row: usize, out: &mut [f32]) -> Result<(), EngineError> {
        if row >= t.rows || out.len() != t.cols {
            return Err(EngineError::Runtime(format!(
                "Fila {row} fuera de rango para tensor de {}x{}",
                t.rows, t.cols
            )));
        }
        let stride = quant::row_stride(t.ggml_type, t.cols).map_err(EngineError::InvalidGguf)?;
        let start = row
            .checked_mul(stride)
            .ok_or_else(|| invalid("Offset de fila desbordado"))?;
        let end = start
            .checked_add(stride)
            .ok_or_else(|| invalid("Offset de fila desbordado"))?;
        let bytes = self.tensor_bytes(t)?;
        let row_bytes = bytes
            .get(start..end)
            .ok_or_else(|| invalid("Fila de tensor fuera de rango"))?;
        quant::dequantize(t.ggml_type, row_bytes, out)
            .map_err(|why| EngineError::InvalidGguf(format!("Fallo dequantizacion: {why}")))
    }

    fn rms_norm_slice(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len();
        let mut sumsq = 0.0f32;
        for &v in x {
            sumsq += v * v;
        }
        let inv = 1.0f32 / (sumsq / n as f32 + eps).sqrt();
        for i in 0..n {
            out[i] = (x[i] * inv) * weight[i];
        }
    }

    fn rms_norm_in_place(slice: &mut [f32], weight: &[f32], eps: f32) {
        let n = slice.len();
        let mut sumsq = 0.0f32;
        for &v in slice.iter() {
            sumsq += v * v;
        }
        let inv = 1.0f32 / (sumsq / n as f32 + eps).sqrt();
        for (v, &w) in slice.iter_mut().zip(weight.iter()) {
            *v = (*v * inv) * w;
        }
    }

    fn apply_rope(&self, v: &mut [f32], pos: usize) {
        let half = self.rope_half;
        let pos_scaled = if self.rope_scale > 1.0 {
            pos as f32 / self.rope_scale
        } else {
            pos as f32
        };
        for j in 0..half {
            let angle = pos_scaled * self.rope_inv_freq[j];
            let (sin, cos) = angle.sin_cos();
            let x1 = v[j];
            let x2 = v[j + half];
            v[j] = x1 * cos - x2 * sin;
            v[j + half] = x2 * cos + x1 * sin;
        }
    }

    /// Crea un KV-cache dinamico con capacidad logica para `max_len` posiciones
    /// (reserva memoria bajo demanda en chunks de `128` posiciones cuantizadas a `i8`).
    pub fn new_cache(&self, max_len: usize) -> Result<KvCache, EngineError> {
        KvCache::new(
            self.layers.len(),
            max_len,
            self.config.head_count_kv,
            self.config.head_dim,
        )
    }

    /// Forward autorregresivo con KV-cache. Procesa `token_ids` a partir de
    /// `start_pos` y devuelve los logits (tamano vocab) del ultimo token.
    pub fn forward_with_cache(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>, EngineError> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(EngineError::Runtime(
                "forward nativo llamado con secuencia vacia".to_string(),
            ));
        }
        let cfg = &self.config;
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or_else(|| EngineError::Runtime("Posicion de secuencia desbordada".to_string()))?;
        if end_pos > cfg.context_length || end_pos > cache.max_len {
            return Err(EngineError::Runtime(format!(
                "Secuencia (posiciones {start_pos}..{end_pos}) excede el maximo permitido (contexto {}, cache {})",
                cfg.context_length, cache.max_len
            )));
        }
        let hidden = cfg.embedding_length;
        let n_heads = cfg.head_count;
        let n_kv = cfg.head_count_kv;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let ffn = cfg.feed_forward_length;
        let n_rep = n_heads / n_kv;
        if cache.layers != self.layers.len()
            || cache.kv_dim != kv_dim
            || cache.n_kv_heads != n_kv
            || cache.head_dim != head_dim
        {
            return Err(EngineError::Runtime(
                "KV-cache incompatible con el modelo cargado".to_string(),
            ));
        }
        cache.ensure_capacity(end_pos)?;

        // Embeddings (lookup de filas de token_embd.weight).
        let mut x = vec![0f32; seq_len * hidden];
        for (t, &id) in token_ids.iter().enumerate() {
            if id as usize >= cfg.vocab_size {
                return Err(EngineError::Runtime(format!(
                    "Token id {id} fuera del vocabulario ({})",
                    cfg.vocab_size
                )));
            }
            let dst = &mut x[t * hidden..(t + 1) * hidden];
            self.dequant_row(&self.embed, id as usize, dst)?;
        }

        // Buffers reutilizados por capa.
        let mut h_norm = vec![0f32; seq_len * hidden];
        let mut q_buf = vec![0f32; seq_len * q_dim];
        let mut k_buf = vec![0f32; seq_len * kv_dim];
        let mut v_buf = vec![0f32; seq_len * kv_dim];
        let mut attn_out = vec![0f32; seq_len * q_dim];
        let mut proj_out = vec![0f32; seq_len * hidden];
        let mut gate_buf = vec![0f32; seq_len * ffn];
        let mut up_buf = vec![0f32; seq_len * ffn];
        let mut mlp_buf = vec![0f32; seq_len * ffn];
        let mut scores = vec![0f32; end_pos];
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Pre-norm de atencion.
            for t in 0..seq_len {
                Self::rms_norm_slice(
                    &x[t * hidden..(t + 1) * hidden],
                    &layer.attn_norm,
                    cfg.rms_eps,
                    &mut h_norm[t * hidden..(t + 1) * hidden],
                );
            }
            self.matmul(&layer.attn_q, &h_norm, seq_len, &mut q_buf)?;
            self.matmul(&layer.attn_k, &h_norm, seq_len, &mut k_buf)?;
            self.matmul(&layer.attn_v, &h_norm, seq_len, &mut v_buf)?;

            for t in 0..seq_len {
                let pos = start_pos + t;
                // QK-Norm por cabeza (si existe) antes de RoPE.
                if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                    for h in 0..n_heads {
                        let off = t * q_dim + h * head_dim;
                        Self::rms_norm_in_place(&mut q_buf[off..off + head_dim], qn, cfg.rms_eps);
                    }
                    for h in 0..n_kv {
                        let off = t * kv_dim + h * head_dim;
                        Self::rms_norm_in_place(&mut k_buf[off..off + head_dim], kn, cfg.rms_eps);
                    }
                }
                // RoPE split-half por cabeza en Q y K.
                for h in 0..n_heads {
                    let off = t * q_dim + h * head_dim;
                    self.apply_rope(&mut q_buf[off..off + head_dim], pos);
                }
                for h in 0..n_kv {
                    let off = t * kv_dim + h * head_dim;
                    self.apply_rope(&mut k_buf[off..off + head_dim], pos);
                }
                // Guardar K/V cuantizados por cabeza en cache (V no lleva RoPE ni QK-Norm).
                cache.write_kv(
                    layer_idx,
                    pos,
                    &k_buf[t * kv_dim..(t + 1) * kv_dim],
                    &v_buf[t * kv_dim..(t + 1) * kv_dim],
                )?;
            }

            // Atencion causal GQA para cada token de la secuencia.
            for t in 0..seq_len {
                let pos = start_pos + t;
                let kv_len = pos + 1;
                for hq in 0..n_heads {
                    let hkv = hq / n_rep;
                    let q_off = t * q_dim + hq * head_dim;
                    let q_vec = &q_buf[q_off..q_off + head_dim];
                    for (kp, slot) in scores[..kv_len].iter_mut().enumerate() {
                        let dot = cache.dot_q_k_head(layer_idx, kp, hkv, q_vec);
                        *slot = dot * inv_sqrt_d;
                    }
                    let mut max_s = f32::NEG_INFINITY;
                    for &s in &scores[..kv_len] {
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in scores[..kv_len].iter_mut() {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    if sum > 0.0 {
                        for s in scores[..kv_len].iter_mut() {
                            *s /= sum;
                        }
                    } else {
                        scores[..kv_len].fill(1.0 / kv_len as f32);
                    }
                    let out_slice = &mut attn_out[q_off..q_off + head_dim];
                    out_slice.fill(0.0);
                    for (kp, &w) in scores[..kv_len].iter().enumerate() {
                        if w == 0.0 {
                            continue;
                        }
                        cache.add_weighted_v_head(layer_idx, kp, hkv, w, out_slice);
                    }
                }
            }

            // Proyeccion de salida de atencion + residual.
            self.matmul(&layer.attn_output, &attn_out, seq_len, &mut proj_out)?;
            for (xv, &pv) in x.iter_mut().zip(proj_out.iter()) {
                *xv += pv;
            }

            // Pre-norm MLP + SwiGLU.
            for t in 0..seq_len {
                Self::rms_norm_slice(
                    &x[t * hidden..(t + 1) * hidden],
                    &layer.ffn_norm,
                    cfg.rms_eps,
                    &mut h_norm[t * hidden..(t + 1) * hidden],
                );
            }
            self.matmul(&layer.ffn_gate, &h_norm, seq_len, &mut gate_buf)?;
            self.matmul(&layer.ffn_up, &h_norm, seq_len, &mut up_buf)?;
            for (slot, (&g, &u)) in mlp_buf.iter_mut().zip(gate_buf.iter().zip(up_buf.iter())) {
                let clamped = if g > -80.0 { g } else { -80.0 };
                let silu = g / (1.0 + (-clamped).exp());
                *slot = silu * u;
            }
            self.matmul(&layer.ffn_down, &mlp_buf, seq_len, &mut proj_out)?;
            for (xv, &pv) in x.iter_mut().zip(proj_out.iter()) {
                *xv += pv;
            }
        }

        // Norm final y lm_head solo para el ultimo token.
        let last_x = &x[(seq_len - 1) * hidden..seq_len * hidden];
        let mut last_norm = vec![0f32; hidden];
        Self::rms_norm_slice(last_x, &self.output_norm, cfg.rms_eps, &mut last_norm);
        let mut logits = vec![0f32; cfg.vocab_size];
        self.matmul(&self.lm_head, &last_norm, 1, &mut logits)?;
        Ok(logits)
    }

    /// Ejecuta el forward completo sobre `token_ids` desde la posicion 0 y
    /// devuelve los logits del ultimo token (sin cache persistente).
    pub fn forward_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        if token_ids.is_empty() {
            return Err(EngineError::Runtime(
                "forward_logits requiere al menos un token".to_string(),
            ));
        }
        if token_ids.len() > self.config.context_length {
            return Err(EngineError::Runtime(format!(
                "La secuencia ({}) supera context_length ({})",
                token_ids.len(),
                self.config.context_length
            )));
        }
        let mut cache = self.new_cache(token_ids.len())?;
        self.forward_with_cache(token_ids, 0, &mut cache)
    }

    fn decode_token(&self, id: u32) -> String {
        let decoded = self.tokenizer.decode(&[id], false);
        if decoded.is_empty() {
            self.tokenizer.id_to_token(id).unwrap_or("").to_string()
        } else {
            decoded
        }
    }

    fn build_trace(&self, outcome: &SampleOutcome) -> TokenTrace {
        let token = self.decode_token(outcome.token_id);
        let top_k = outcome
            .top_k
            .iter()
            .map(|c| TokenCandidate {
                token: self.decode_token(c.token_id),
                prob: (c.prob * 1_000_000.0).round() / 1_000_000.0,
            })
            .collect();
        TokenTrace {
            token,
            prob: (outcome.prob * 1_000_000.0).round() / 1_000_000.0,
            entropy: outcome.entropy,
            top_k,
        }
    }

    /// Genera texto a partir de un prompt de texto libre (ya formateado o no).
    /// Aplica la misma logica que `numpy_engine.generate`: truncado a
    /// `context_length - 1`, prefill, muestreo, penalizacion por repeticion,
    /// corte en EOS/EOT y KV-cache incremental.
    pub fn generate(
        &self,
        prompt_text: &str,
        params: &SamplingParams,
        include_xray: bool,
    ) -> Result<NativeGenOutput, EngineError> {
        let t0 = Instant::now();
        let max_ctx = self.config.context_length;
        let mut prompt_ids = self.encode(prompt_text);
        if prompt_ids.is_empty() {
            return Err(EngineError::Runtime(
                "El prompt quedo vacio tras tokenizar".to_string(),
            ));
        }
        if prompt_ids.len() >= max_ctx {
            let keep = max_ctx - 1;
            prompt_ids = prompt_ids[prompt_ids.len() - keep..].to_vec();
        }
        for &id in &prompt_ids {
            if id as usize >= self.config.vocab_size {
                return Err(EngineError::Runtime(format!(
                    "Token id {id} del prompt fuera del vocabulario ({})",
                    self.config.vocab_size
                )));
            }
        }
        let max_tokens = params.max_tokens;
        if max_tokens == 0 {
            let elapsed_ms = t0.elapsed().as_millis().max(1) as u64;
            return Ok(NativeGenOutput {
                text: String::new(),
                prompt_tokens: prompt_ids.len(),
                prompt_ids,
                generated_ids: Vec::new(),
                xray: Vec::new(),
                elapsed_ms,
                tok_per_sec: 0.0,
            });
        }
        let needed = prompt_ids
            .len()
            .saturating_add(max_tokens)
            .min(max_ctx)
            .max(prompt_ids.len());
        let mut cache = self.new_cache(needed)?;
        let mut sampler = Sampler::new(params.clone());
        let mut next_logits = self.forward_with_cache(&prompt_ids, 0, &mut cache)?;
        let prompt_len = prompt_ids.len();
        let mut generated_ids: Vec<u32> = Vec::new();
        let mut context_ids: Vec<u32> = prompt_ids.clone();
        let mut xray: Vec<TokenTrace> = Vec::new();

        for step in 0..max_tokens {
            let pos = prompt_len + step;
            if pos >= max_ctx {
                break;
            }
            let (tok, outcome) = sampler.sample(&next_logits, &context_ids, include_xray)?;
            if self.eos_ids.contains(&tok) {
                break;
            }
            if let Some(out) = outcome {
                xray.push(self.build_trace(&out));
            }
            generated_ids.push(tok);
            context_ids.push(tok);
            if step + 1 < max_tokens && pos < max_ctx - 1 {
                next_logits = self.forward_with_cache(&[tok], pos, &mut cache)?;
            }
        }

        let text = self.decode(&generated_ids, true);
        let elapsed_ms = t0.elapsed().as_millis().max(1) as u64;
        let tok_per_sec = generated_ids.len() as f64 / (elapsed_ms as f64 / 1000.0);
        Ok(NativeGenOutput {
            text,
            prompt_tokens: prompt_ids.len(),
            prompt_ids,
            generated_ids,
            xray,
            elapsed_ms,
            tok_per_sec,
        })
    }
}

/// Salida de una generacion nativa con contadores y rastro X-Ray opcional.
#[derive(Debug, Clone)]
pub struct NativeGenOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    pub xray: Vec<TokenTrace>,
    pub elapsed_ms: u64,
    pub tok_per_sec: f64,
}

/// Formatea un prompt para el chat MiLLM-ES:
/// - Si ya viene con roles `<|...|>` (p.ej. servidor con varios mensajes), agrega
///   el encabezado `<|assistant|>\n` si falta.
/// - Si es texto libre (un solo mensaje), lo envuelve como
///   `<|user|>\n{trim}\n<|assistant|>\n` igual que `chat_cli.py` y el backend llama-cli.
pub fn format_chat_prompt(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("<|") {
        let mut s = trimmed.to_string();
        if s.ends_with("<|assistant|>\n") {
            return s;
        }
        if s.ends_with("<|assistant|>") {
            s.push('\n');
            return s;
        }
        if !s.ends_with('\n') {
            s.push('\n');
        }
        s.push_str("<|assistant|>\n");
        s
    } else {
        format!("<|user|>\n{trimmed}\n<|assistant|>\n")
    }
}

/// Backend nativo Rust para archivos GGUF de MiLLM-ES.
///
/// Mantiene un cache de un solo modelo (politica de reemplazo secuencial para
/// no retener dos modelos en PCs de 4 GB). El modelo se libera antes de cargar
/// otro distinto o si cambia el archivo en disco.
pub struct NativeGgufBackend {
    cache: Mutex<Option<CachedModel>>,
}

struct CachedModel {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    model: NativeModel,
}

impl NativeGgufBackend {
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(None),
        }
    }
}

impl Default for NativeGgufBackend {
    fn default() -> Self {
        Self::new()
    }
}

fn file_stamp(path: &Path) -> Result<(u64, Option<SystemTime>), EngineError> {
    let md = std::fs::metadata(path).map_err(|e| {
        EngineError::Io(std::io::Error::new(
            e.kind(),
            format!("no se pudo acceder a '{}': {e}", path.display()),
        ))
    })?;
    Ok((md.len(), md.modified().ok()))
}

impl InferenceBackend for NativeGgufBackend {
    fn backend_name(&self) -> &'static str {
        "rust-native-gguf"
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
        let t0 = Instant::now();
        let (len, modified) = file_stamp(&req.model_path)?;
        let mut guard = self
            .cache
            .lock()
            .map_err(|_| EngineError::Runtime("cache de modelos nativos envenenada".to_string()))?;
        let needs_load = match guard.as_ref() {
            Some(c) => c.path != req.model_path || c.len != len || c.modified != modified,
            None => true,
        };
        if needs_load {
            *guard = None;
            let model = NativeModel::load(&req.model_path)?;
            *guard = Some(CachedModel {
                path: req.model_path.clone(),
                len,
                modified,
                model,
            });
        }
        let cached = guard
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("modelo nativo ausente en cache".to_string()))?;
        let formatted = format_chat_prompt(&req.prompt);
        let params = SamplingParams {
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            repeat_penalty: req.repeat_penalty,
            seed: None,
            trace_top_k: 5,
        };
        let out = cached
            .model
            .generate(&formatted, &params, req.include_xray)?;
        let elapsed_ms = t0.elapsed().as_millis().max(1) as u64;
        let completion_tokens = out.generated_ids.len();
        Ok(GenerateResponse {
            model: req.model_name.clone(),
            text: out.text,
            prompt_tokens: out.prompt_tokens,
            completion_tokens,
            elapsed_ms,
            tok_per_sec: completion_tokens as f64 / (elapsed_ms as f64 / 1000.0),
            backend_used: self.backend_name().to_string(),
            xray: out.xray,
        })
    }
}

/// Selector por pedido: motor nativo Rust para GGUF soportados, `llama-cli`
/// para GGUF no soportados si esta disponible, y EchoTest como ultimo recurso.
/// `preview_only` fuerza siempre EchoTest (comportamiento de `--preview-only`).
pub struct AutoBackend {
    native: NativeGgufBackend,
    llama: LocalLlamaCliBackend,
    echo: EchoTestBackend,
    preview_only: bool,
}

impl AutoBackend {
    pub fn new(preview_only: bool) -> Self {
        Self {
            native: NativeGgufBackend::new(),
            llama: LocalLlamaCliBackend::default(),
            echo: EchoTestBackend,
            preview_only,
        }
    }
}

impl Default for AutoBackend {
    fn default() -> Self {
        Self::new(false)
    }
}

impl InferenceBackend for AutoBackend {
    fn backend_name(&self) -> &'static str {
        if self.preview_only {
            "rust-echo-preview"
        } else {
            "auto-gguf"
        }
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
        if self.preview_only {
            return self.echo.generate(req);
        }
        let is_gguf = req
            .model_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false);
        if !is_gguf {
            return self.llama.generate(req);
        }
        match self.native.generate(req) {
            Ok(resp) => Ok(resp),
            Err(EngineError::UnsupportedGguf(why)) => {
                tracing::warn!(
                    model = %req.model_path.display(),
                    reason = %why,
                    "GGUF no soportado por el motor nativo; aplicando fallback"
                );
                if self.llama.llama_cli_bin.is_some() {
                    self.llama.generate(req)
                } else {
                    self.echo.generate(req)
                }
            }
            Err(EngineError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                tracing::warn!(
                    model = %req.model_path.display(),
                    "modelo no encontrado; se mantiene el fallback previo (llama-cli o vista previa)"
                );
                self.llama.generate(req)
            }
            Err(err) => Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_grows_in_128_pos_chunks_and_matches_f32_attention() {
        let layers = 2usize;
        let max_len = 300usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_dim = n_kv_heads * head_dim;

        let mut cache = KvCache::new(layers, max_len, n_kv_heads, head_dim).unwrap();
        assert_eq!(cache.allocated_len(), 0);
        assert_eq!(cache.chunk_count(), 0);
        assert_eq!(cache.allocated_bytes(), 0);

        let full_f32_bytes = 2 * layers * max_len * kv_dim * std::mem::size_of::<f32>();

        // Escribir posiciones 0..140 en la capa 0 cruza el limite de 128 y debe
        // reservar exactamente 2 chunks (256 posiciones), sin reservar los 300.
        let mut ref_k = Vec::new();
        let mut ref_v = Vec::new();
        for pos in 0..140usize {
            let k_row: Vec<f32> = (0..kv_dim)
                .map(|d| ((pos * 13 + d * 7) as f32 * 0.05).sin())
                .collect();
            let v_row: Vec<f32> = (0..kv_dim)
                .map(|d| ((pos * 17 + d * 11) as f32 * 0.04).cos())
                .collect();
            cache.write_kv(0, pos, &k_row, &v_row).unwrap();
            ref_k.push(k_row);
            ref_v.push(v_row);
        }
        assert_eq!(cache.chunk_count(), 2);
        assert_eq!(cache.allocated_len(), 256);

        // Verificar ahorro de RAM (~4x respecto a f32 prealocado para la capacidad ocupada).
        let f32_same_cap = 2 * layers * 256 * kv_dim * std::mem::size_of::<f32>();
        let q_bytes = cache.allocated_bytes();
        assert!(
            q_bytes * 3 < f32_same_cap && q_bytes < full_f32_bytes / 3,
            "ahorro insuficiente: q_bytes={q_bytes}, f32_same_cap={f32_same_cap}"
        );

        // Comparar score de atencion y salida ponderada de V contra referencia f32.
        let head = 1usize;
        let q_vec: Vec<f32> = (0..head_dim)
            .map(|d| ((d * 23 + 3) as f32 * 0.07).sin() * 0.5)
            .collect();
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let mut scores_q = vec![0.0f32; 140];
        let mut scores_f = vec![0.0f32; 140];
        for pos in 0..140usize {
            scores_q[pos] = cache.dot_q_k_head(0, pos, head, &q_vec) * inv_sqrt_d;
            let k_ref = &ref_k[pos][head * head_dim..(head + 1) * head_dim];
            let dot: f32 = q_vec.iter().zip(k_ref.iter()).map(|(q, k)| q * k).sum();
            scores_f[pos] = dot * inv_sqrt_d;
        }
        let max_score_diff = scores_q
            .iter()
            .zip(scores_f.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(
            max_score_diff < 5e-3,
            "diferencia maxima de scores: {max_score_diff}"
        );

        let softmax = |src: &[f32]| -> Vec<f32> {
            let m = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = src.iter().map(|&s| (s - m).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum).collect()
        };
        let wq = softmax(&scores_q);
        let wf = softmax(&scores_f);
        let mut out_q = vec![0.0f32; head_dim];
        let mut out_f = vec![0.0f32; head_dim];
        for pos in 0..140usize {
            cache.add_weighted_v_head(0, pos, head, wq[pos], &mut out_q);
            let v_ref = &ref_v[pos][head * head_dim..(head + 1) * head_dim];
            for (dst, &v) in out_f.iter_mut().zip(v_ref.iter()) {
                *dst += wf[pos] * v;
            }
        }
        let max_out_diff = out_q
            .iter()
            .zip(out_f.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(
            max_out_diff < 5e-3,
            "diferencia maxima de salida de atencion: {max_out_diff}"
        );

        // El ultimo chunk queda acotado a `max_len` (300 = 128 + 128 + 44).
        cache.ensure_capacity(300).unwrap();
        assert_eq!(cache.chunk_count(), 3);
        assert_eq!(cache.allocated_len(), 300);
        assert!(cache.ensure_capacity(301).is_err());
    }
}
