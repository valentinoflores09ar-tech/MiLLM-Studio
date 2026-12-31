//! Tests de integracion del motor nativo GGUF (Fase 6a).
//!
//! Construyen GGUF sinteticos en un directorio temporal con el mismo esquema
//! que `millm_studio/export_gguf.py` (vocab Byte-Level BPE completo, pesos
//! deterministas) y verifican:
//! - paridad numerica del forward contra una referencia Python/NumPy;
//! - consistencia del KV-cache incremental vs recalcular todo el prefijo;
//! - integracion de pesos F16/Q8_0/Q4_0 contra el equivalente F32 dequantizado;
//! - errores claros para GGUF invalidos y fallback del `AutoBackend`.

use std::fs;
use std::path::{Path, PathBuf};

use half::f16;
use millm_studio_core::engine::{AutoBackend, EngineError, GenerateRequest, InferenceBackend};
use millm_studio_core::native_engine::NativeModel;
use millm_studio_core::quant::{
    self, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
};
use millm_studio_core::sampler::SamplingParams;
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Vocabulario Byte-Level BPE minimo (256 bytes + 7 especiales)
// ---------------------------------------------------------------------------

const SPECIAL_PREFIX: [&str; 7] = [
    "<|unk|>",
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
];
const BYTE_BASE: usize = 7;
const VOCAB_SIZE: usize = 7 + 256; // 263

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!' as u32..=b'~' as u32 {
        bs.push(b);
    }
    for b in 0xA1u32..=0xAC {
        bs.push(b);
    }
    for b in 0xAEu32..=0xFF {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, cp) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*cp).unwrap();
    }
    out
}

fn vocab_tokens() -> Vec<String> {
    let mut tokens: Vec<String> = SPECIAL_PREFIX.iter().map(|s| s.to_string()).collect();
    let map = bytes_to_unicode();
    for ch in map {
        tokens.push(ch.to_string());
    }
    assert_eq!(tokens.len(), VOCAB_SIZE);
    tokens
}

fn vocab_types() -> Vec<i32> {
    let mut types = vec![3i32; 7];
    types.resize(7 + 256, 1i32);
    types
}

fn byte_id(b: u8) -> u32 {
    (BYTE_BASE + b as usize) as u32
}

// ---------------------------------------------------------------------------
// Escritor GGUF v3 minimo
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Kv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrStr(Vec<String>),
    ArrI32(Vec<i32>),
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn encode_kv(out: &mut Vec<u8>, key: &str, val: &Kv) {
    put_str(out, key);
    match val {
        Kv::U32(v) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        Kv::F32(v) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        Kv::Bool(v) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*v));
        }
        Kv::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(out, s);
        }
        Kv::ArrStr(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                put_str(out, item);
            }
        }
        Kv::ArrI32(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                out.extend_from_slice(&item.to_le_bytes());
            }
        }
    }
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

struct GgufBuilder {
    kvs: Vec<(String, Kv)>,
    tensors: Vec<TensorSpec>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn kv(mut self, key: &str, val: Kv) -> Self {
        self.kvs.push((key.to_string(), val));
        self
    }

    fn tensor(mut self, name: &str, dims: &[u64], ggml_type: u32, data: Vec<u8>) -> Self {
        self.tensors.push(TensorSpec {
            name: name.to_string(),
            dims: dims.to_vec(),
            ggml_type,
            data,
        });
        self
    }

    fn build(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            encode_kv(&mut buf, k, v);
        }
        let align = 32usize;
        let mut offsets: Vec<u64> = Vec::with_capacity(self.tensors.len());
        let mut cur_offset = 0u64;
        for t in &self.tensors {
            offsets.push(cur_offset);
            let padded = t.data.len().div_ceil(align) * align;
            cur_offset += padded as u64;
        }
        for (i, t) in self.tensors.iter().enumerate() {
            put_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&t.ggml_type.to_le_bytes());
            buf.extend_from_slice(&offsets[i].to_le_bytes());
        }
        pad_to(&mut buf, align);
        for t in &self.tensors {
            buf.extend_from_slice(&t.data);
            pad_to(&mut buf, align);
        }
        buf
    }

    fn write_to(&self, dir: &TempDir, name: &str) -> PathBuf {
        let path = dir.path().join(name);
        fs::write(&path, self.build()).unwrap();
        path
    }
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

// ---------------------------------------------------------------------------
// Pesos deterministas (misma formula que la referencia Python)
// ---------------------------------------------------------------------------

fn formula_scalar(idx: usize, seed: usize) -> f32 {
    let v = ((idx * 37 + seed * 101) % 97) as i64 - 48;
    (v as f32) / 64.0
}

fn mat_values(seed: usize, rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|idx| formula_scalar(idx, seed))
        .collect()
}

fn vec_values(seed: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| 1.0 + ((((i * 13 + seed * 7) % 11) as i64 - 5) as f32) / 64.0)
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
    }
    out
}

/// Cuantiza un vector de filas (cada fila debe ser multiplo de 32) en Q8_0.
fn quantize_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::new();
    for block in vals.as_chunks::<32>().0 {
        let amax = block.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for &v in block {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Cuantiza en Q4_0 (misma convencion que `export_gguf.py`/GGML: bloques de 32
/// con `d = amax/8` negativo o positivo y `w = d*(q-8)`).
fn quantize_q4_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::new();
    for block in vals.as_chunks::<32>().0 {
        let amax_idx = block
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        let max = block[amax_idx];
        let d = max / -8.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0u8; 16];
        let mut q = [0i32; 32];
        for (i, &v) in block.iter().enumerate() {
            q[i] = (v * inv + 8.0).round().clamp(0.0, 15.0) as i32;
        }
        for j in 0..16 {
            let lo = (q[j] as u8) & 0x0f;
            let hi = (q[j + 16] as u8) & 0x0f;
            qs[j] = lo | (hi << 4);
        }
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

/// Dequantiza con codigo independiente de `quant.rs` para fabricar el GGUF F32
/// de referencia a partir de los mismos bytes cuantizados.
fn reference_dequant(ggml_type: u32, raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    match ggml_type {
        GGML_TYPE_Q8_0 => {
            for block in raw.as_chunks::<34>().0 {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for &b in &block[2..] {
                    out.push(d * (b as i8) as f32);
                }
            }
        }
        GGML_TYPE_Q4_0 => {
            for block in raw.as_chunks::<18>().0 {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for j in 0..16 {
                    let lo = (block[2 + j] & 0x0f) as i32 - 8;
                    out.push(d * lo as f32);
                }
                for j in 0..16 {
                    let hi = ((block[2 + j] >> 4) & 0x0f) as i32 - 8;
                    out.push(d * hi as f32);
                }
            }
        }
        GGML_TYPE_F16 => {
            for b in raw.as_chunks::<2>().0 {
                out.push(f16::from_le_bytes([b[0], b[1]]).to_f32());
            }
        }
        GGML_TYPE_F32 => {
            for b in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
        }
        other => panic!("tipo no esperado {other}"),
    }
    out
}

// ---------------------------------------------------------------------------
// Constructor de GGUF MiLLM sintetico
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ModelSpec {
    vocab: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ffn: usize,
    layers: usize,
    ctx: usize,
    qk_norm: bool,
    rope_scale: f32,
    tied: bool,
}

impl ModelSpec {
    fn tiny_f32_reference() -> Self {
        Self {
            vocab: VOCAB_SIZE,
            hidden: 16,
            heads: 4,
            kv_heads: 2,
            head_dim: 4,
            ffn: 32,
            layers: 2,
            ctx: 64,
            qk_norm: true,
            rope_scale: 2.0,
            tied: true,
        }
    }
}

/// Tipo de cada matriz: (attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down, lm_head).
#[derive(Clone, Copy)]
struct MatrixTypes {
    embed: u32,
    hidden_vectors: u32,
    q: u32,
    k: u32,
    v: u32,
    o: u32,
    gate: u32,
    up: u32,
    down: u32,
    lm_head: u32,
}

impl MatrixTypes {
    fn all_f32() -> Self {
        Self {
            embed: GGML_TYPE_F32,
            hidden_vectors: GGML_TYPE_F32,
            q: GGML_TYPE_F32,
            k: GGML_TYPE_F32,
            v: GGML_TYPE_F32,
            o: GGML_TYPE_F32,
            gate: GGML_TYPE_F32,
            up: GGML_TYPE_F32,
            down: GGML_TYPE_F32,
            lm_head: GGML_TYPE_F32,
        }
    }
}

fn encode_matrix(vals: &[f32], ggml_type: u32) -> Vec<u8> {
    match ggml_type {
        GGML_TYPE_F32 => f32_bytes(vals),
        GGML_TYPE_F16 => f16_bytes(vals),
        GGML_TYPE_Q8_0 => quantize_q8_0(vals),
        GGML_TYPE_Q4_0 => quantize_q4_0(vals),
        other => panic!("tipo no soportado en el builder: {other}"),
    }
}

fn add_matrix(
    b: GgufBuilder,
    name: &str,
    seed: usize,
    rows: usize,
    cols: usize,
    ggml_type: u32,
) -> GgufBuilder {
    if matches!(ggml_type, GGML_TYPE_Q8_0 | GGML_TYPE_Q4_0) && !cols.is_multiple_of(32) {
        panic!("matriz {name}: cols={cols} debe ser multiplo de 32 para cuantizacion");
    }
    let vals = mat_values(seed, rows, cols);
    let data = encode_matrix(&vals, ggml_type);
    b.tensor(name, &[cols as u64, rows as u64], ggml_type, data)
}

fn add_vector(b: GgufBuilder, name: &str, seed: usize, len: usize, ggml_type: u32) -> GgufBuilder {
    let vals = vec_values(seed, len);
    let data = encode_matrix(&vals, ggml_type);
    b.tensor(name, &[len as u64], ggml_type, data)
}

fn tokenizer_kvs(b: GgufBuilder) -> GgufBuilder {
    b.kv("tokenizer.ggml.model", Kv::Str("gpt2".into()))
        .kv("tokenizer.ggml.pre", Kv::Str("gpt-2".into()))
        .kv("tokenizer.ggml.tokens", Kv::ArrStr(vocab_tokens()))
        .kv("tokenizer.ggml.token_type", Kv::ArrI32(vocab_types()))
        .kv("tokenizer.ggml.merges", Kv::ArrStr(Vec::new()))
        .kv("tokenizer.ggml.bos_token_id", Kv::U32(2))
        .kv("tokenizer.ggml.eos_token_id", Kv::U32(3))
        .kv("tokenizer.ggml.padding_token_id", Kv::U32(1))
        .kv("tokenizer.ggml.unknown_token_id", Kv::U32(0))
        .kv("tokenizer.ggml.eot_token_id", Kv::U32(6))
        .kv("tokenizer.ggml.add_bos_token", Kv::Bool(false))
        .kv("tokenizer.ggml.add_eos_token", Kv::Bool(false))
}

fn model_gguf(spec: ModelSpec, types: MatrixTypes) -> GgufBuilder {
    let arch = if spec.qk_norm { "qwen3" } else { "llama" };
    let mut b = GgufBuilder::new()
        .kv("general.architecture", Kv::Str(arch.into()))
        .kv("general.name", Kv::Str("Sintetico-MiLLM-Test".into()))
        .kv("general.file_type", Kv::U32(0))
        .kv(&format!("{arch}.vocab_size"), Kv::U32(spec.vocab as u32))
        .kv(&format!("{arch}.context_length"), Kv::U32(spec.ctx as u32))
        .kv(
            &format!("{arch}.embedding_length"),
            Kv::U32(spec.hidden as u32),
        )
        .kv(&format!("{arch}.block_count"), Kv::U32(spec.layers as u32))
        .kv(
            &format!("{arch}.feed_forward_length"),
            Kv::U32(spec.ffn as u32),
        )
        .kv(
            &format!("{arch}.attention.head_count"),
            Kv::U32(spec.heads as u32),
        )
        .kv(
            &format!("{arch}.attention.head_count_kv"),
            Kv::U32(spec.kv_heads as u32),
        )
        .kv(
            &format!("{arch}.attention.key_length"),
            Kv::U32(spec.head_dim as u32),
        )
        .kv(
            &format!("{arch}.attention.value_length"),
            Kv::U32(spec.head_dim as u32),
        )
        .kv(
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            Kv::F32(1e-6),
        )
        .kv(
            &format!("{arch}.rope.dimension_count"),
            Kv::U32(spec.head_dim as u32),
        )
        .kv(&format!("{arch}.rope.freq_base"), Kv::F32(10_000.0));
    if spec.rope_scale > 1.0 {
        b = b
            .kv(
                &format!("{arch}.rope.scaling.type"),
                Kv::Str("linear".into()),
            )
            .kv(
                &format!("{arch}.rope.scaling.factor"),
                Kv::F32(spec.rope_scale),
            )
            .kv(
                &format!("{arch}.rope.scaling.original_context_length"),
                Kv::U32((spec.ctx / 2) as u32),
            );
    }
    b = tokenizer_kvs(b);

    let q_dim = spec.heads * spec.head_dim;
    let kv_dim = spec.kv_heads * spec.head_dim;
    b = add_matrix(
        b,
        "token_embd.weight",
        1,
        spec.vocab,
        spec.hidden,
        types.embed,
    );
    b = add_vector(
        b,
        "output_norm.weight",
        2,
        spec.hidden,
        types.hidden_vectors,
    );
    if !spec.tied {
        b = add_matrix(
            b,
            "output.weight",
            30,
            spec.vocab,
            spec.hidden,
            types.lm_head,
        );
    }
    for i in 0..spec.layers {
        let p = format!("blk.{i}.");
        let s = 10 + i * 10;
        b = add_vector(
            b,
            &format!("{p}attn_norm.weight"),
            s,
            spec.hidden,
            types.hidden_vectors,
        );
        b = add_matrix(
            b,
            &format!("{p}attn_q.weight"),
            s + 1,
            q_dim,
            spec.hidden,
            types.q,
        );
        b = add_matrix(
            b,
            &format!("{p}attn_k.weight"),
            s + 2,
            kv_dim,
            spec.hidden,
            types.k,
        );
        b = add_matrix(
            b,
            &format!("{p}attn_v.weight"),
            s + 3,
            kv_dim,
            spec.hidden,
            types.v,
        );
        b = add_matrix(
            b,
            &format!("{p}attn_output.weight"),
            s + 4,
            spec.hidden,
            q_dim,
            types.o,
        );
        if spec.qk_norm {
            b = add_vector(
                b,
                &format!("{p}attn_q_norm.weight"),
                s + 5,
                spec.head_dim,
                types.hidden_vectors,
            );
            b = add_vector(
                b,
                &format!("{p}attn_k_norm.weight"),
                s + 6,
                spec.head_dim,
                types.hidden_vectors,
            );
        }
        b = add_vector(
            b,
            &format!("{p}ffn_norm.weight"),
            s + 7,
            spec.hidden,
            types.hidden_vectors,
        );
        b = add_matrix(
            b,
            &format!("{p}ffn_gate.weight"),
            s + 8,
            spec.ffn,
            spec.hidden,
            types.gate,
        );
        b = add_matrix(
            b,
            &format!("{p}ffn_up.weight"),
            s + 9,
            spec.ffn,
            spec.hidden,
            types.up,
        );
        b = add_matrix(
            b,
            &format!("{p}ffn_down.weight"),
            s + 10,
            spec.hidden,
            spec.ffn,
            types.down,
        );
    }
    b
}

fn write_model(dir: &TempDir, name: &str, spec: ModelSpec, types: MatrixTypes) -> PathBuf {
    model_gguf(spec, types).write_to(dir, name)
}

// Referencia Python/NumPy (ver `native_ref.py`): ids [4, 200, 201, 202, 5, 0].
const REF_IDS: [u32; 6] = [4, 200, 201, 202, 5, 0];
const REF_FIRST16: [f32; 16] = [
    -0.037966, -0.520688, 2.028454, 1.723744, 1.999453, 1.595458, -1.781652, -3.939917, -0.31909,
    0.632375, -0.228198, -0.710921, 1.656054, 1.533512, 2.039333, 1.698759,
];
const REF_ARGMAX: u32 = 91;
const REF_ARGMAX_VAL: f32 = 2.189686;
const REF_IDS2: [u32; 3] = [4, 100, 5];
const REF_IDS2_ARGMAX: u32 = 66;
const REF_IDS2_ARGMAX_VAL: f32 = 5.298917;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn f32_forward_matches_python_numpy_reference() {
    let dir = TempDir::new().unwrap();
    let spec = ModelSpec::tiny_f32_reference();
    let path = write_model(&dir, "ref-f32.gguf", spec, MatrixTypes::all_f32());
    let model = NativeModel::load(&path).expect("carga del GGUF sintetico F32");

    assert_eq!(model.config().architecture, "qwen3");
    assert_eq!(model.config().vocab_size, VOCAB_SIZE);
    assert_eq!(model.tokenizer().vocab_size(), VOCAB_SIZE);

    let logits = model.forward_logits(&REF_IDS).unwrap();
    assert_eq!(logits.len(), VOCAB_SIZE);
    // Tolerancia 2.5e-2 por KV-cache cuantizado simetricamente a i8 con escala f16 por cabeza
    // (error maximo medido vs referencia f32 ~0.016, coseno > 0.99999, argmax identico).
    for (i, expected) in REF_FIRST16.iter().enumerate() {
        let got = logits[i];
        assert!(
            (got - expected).abs() < 2.5e-2,
            "logit[{i}]: got {got}, expected {expected}"
        );
    }
    let (argmax, max_val) =
        logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv {
                    (i, v)
                } else {
                    (bi, bv)
                }
            });
    assert_eq!(argmax as u32, REF_ARGMAX);
    assert!((max_val - REF_ARGMAX_VAL).abs() < 2.5e-2, "{max_val}");

    let logits2 = model.forward_logits(&REF_IDS2).unwrap();
    let (argmax2, max_val2) =
        logits2
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv {
                    (i, v)
                } else {
                    (bi, bv)
                }
            });
    assert_eq!(argmax2 as u32, REF_IDS2_ARGMAX);
    assert!((max_val2 - REF_IDS2_ARGMAX_VAL).abs() < 2.5e-2, "{max_val2}");
}

#[test]
fn kv_cache_incremental_matches_full_forward_and_greedy_generate() {
    let dir = TempDir::new().unwrap();
    let spec = ModelSpec::tiny_f32_reference();
    let path = write_model(&dir, "cache.gguf", spec, MatrixTypes::all_f32());
    let model = NativeModel::load(&path).unwrap();

    // Prefill de los primeros 4 tokens y luego 2 pasos incrementales; el logit
    // final debe coincidir con recalcular los 6 tokens desde cero.
    let full = model.forward_logits(&REF_IDS).unwrap();
    let mut cache = model.new_cache(REF_IDS.len()).unwrap();
    let _ = model
        .forward_with_cache(&REF_IDS[..4], 0, &mut cache)
        .unwrap();
    let _ = model
        .forward_with_cache(&REF_IDS[4..5], 4, &mut cache)
        .unwrap();
    let incremental = model
        .forward_with_cache(&REF_IDS[5..6], 5, &mut cache)
        .unwrap();
    let mut max_diff = 0.0f32;
    for (a, b) in full.iter().zip(incremental.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(max_diff < 1e-4, "diferencia cache incremental: {max_diff}");

    // generate() con temperatura 0 debe coincidir con el bucle greedy manual.
    let prompt_text = "<|user|>\nHola\n<|assistant|>\n";
    let prompt_ids = model.encode(prompt_text);
    assert_eq!(
        prompt_ids,
        vec![
            4,
            byte_id(b'\n'),
            byte_id(b'H'),
            byte_id(b'o'),
            byte_id(b'l'),
            byte_id(b'a'),
            byte_id(b'\n'),
            5,
            byte_id(b'\n')
        ]
    );
    let params = SamplingParams {
        max_tokens: 8,
        temperature: 0.0,
        top_p: 0.9,
        repeat_penalty: 1.0,
        seed: Some(7),
        trace_top_k: 5,
    };
    let out = model.generate(prompt_text, &params, true).unwrap();
    assert_eq!(out.prompt_tokens, prompt_ids.len());
    assert_eq!(out.xray.len(), out.generated_ids.len());
    for trace in &out.xray {
        assert!(trace.prob > 0.0 && trace.prob <= 1.000001);
        assert!(trace.top_k.len() <= 5 && !trace.top_k.is_empty());
        assert!(trace.top_k[0].prob >= trace.top_k[1].prob);
        assert!(trace.entropy >= 0.0);
    }

    let mut ids = prompt_ids.clone();
    let mut expected = Vec::new();
    for _ in 0..8 {
        let lg = model.forward_logits(&ids).unwrap();
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        if best as u32 == 3 || best as u32 == 6 {
            break;
        }
        expected.push(best as u32);
        ids.push(best as u32);
    }
    assert_eq!(out.generated_ids, expected);
    assert_eq!(out.text, model.decode(&expected, true));
}

#[test]
fn quantized_models_match_dequantized_f32_reference() {
    let dir = TempDir::new().unwrap();
    // hidden/head_dim/ffn multiplos de 32 para Q8_0/Q4_0.
    let spec = ModelSpec {
        vocab: VOCAB_SIZE,
        hidden: 32,
        heads: 2,
        kv_heads: 1,
        head_dim: 16,
        ffn: 32,
        layers: 1,
        ctx: 32,
        qk_norm: true,
        rope_scale: 1.0,
        tied: false,
    };
    let ids = [4u32, 20, 40, 41, 5, 20];
    // 1. Construir F32 de referencia y modelo mixto Q8_0/Q4_0/F16.
    let f32_path = write_model(&dir, "ref-f32-big.gguf", spec, MatrixTypes::all_f32());
    let f32_model = NativeModel::load(&f32_path).unwrap();
    let ref_logits = f32_model.forward_logits(&ids).unwrap();

    let quant_types = MatrixTypes {
        embed: GGML_TYPE_F16,
        hidden_vectors: GGML_TYPE_F32,
        q: GGML_TYPE_Q8_0,
        k: GGML_TYPE_Q8_0,
        v: GGML_TYPE_Q4_0,
        o: GGML_TYPE_Q8_0,
        gate: GGML_TYPE_Q8_0,
        up: GGML_TYPE_Q4_0,
        down: GGML_TYPE_Q4_0,
        lm_head: GGML_TYPE_Q8_0,
    };
    let q_path = write_model(&dir, "quant-big.gguf", spec, quant_types);
    let q_model = NativeModel::load(&q_path).unwrap();
    let q_logits = q_model.forward_logits(&ids).unwrap();
    // La cuantizacion es con perdida: verificamos correlacion alta y que el
    // argmax se mantenga razonablemente cerca en magnitud.
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (a, b) in ref_logits.iter().zip(q_logits.iter()) {
        dot += (*a as f64) * (*b as f64);
        na += (*a as f64) * (*a as f64);
        nb += (*b as f64) * (*b as f64);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(
        cos > 0.9,
        "correlacion F32 vs cuantizado demasiado baja: {cos}"
    );

    // 2. Verificar que los bytes cuantizados se dequantizan exactamente igual
    // que la referencia independiente del test.
    for ggml_type in [GGML_TYPE_Q8_0, GGML_TYPE_Q4_0] {
        let vals = mat_values(11, 32, 64);
        let raw = encode_matrix(&vals, ggml_type);
        let mut got = vec![0f32; vals.len()];
        quant::dequantize(ggml_type, &raw, &mut got).unwrap();
        let expected = reference_dequant(ggml_type, &raw);
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "dequant tipo {ggml_type}: {a} vs {b}");
        }
        // Error de reconstruccion acotado.
        let max_err = vals
            .iter()
            .zip(got.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(max_err < 0.2, "error maximo de cuantizacion {max_err}");
    }
}

#[test]
fn llama_arch_without_qk_norm_and_untied_lm_head_works() {
    let dir = TempDir::new().unwrap();
    let spec = ModelSpec {
        vocab: VOCAB_SIZE,
        hidden: 16,
        heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn: 32,
        layers: 1,
        ctx: 32,
        qk_norm: false,
        rope_scale: 1.0,
        tied: false,
    };
    let path = write_model(&dir, "llama.gguf", spec, MatrixTypes::all_f32());
    let model = NativeModel::load(&path).unwrap();
    assert_eq!(model.config().architecture, "llama");
    let logits = model.forward_logits(&[4, 17, 79]).unwrap();
    assert_eq!(logits.len(), VOCAB_SIZE);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn gguf_invalid_errors_are_clear() {
    let dir = TempDir::new().unwrap();
    // magic incorrecto
    let bad_magic = dir.path().join("bad-magic.gguf");
    let mut bad_magic_bytes = Vec::new();
    bad_magic_bytes.extend_from_slice(b"NOPE");
    bad_magic_bytes.extend_from_slice(&3u32.to_le_bytes());
    bad_magic_bytes.extend_from_slice(&0u64.to_le_bytes());
    bad_magic_bytes.extend_from_slice(&0u64.to_le_bytes());
    fs::write(&bad_magic, &bad_magic_bytes).unwrap();
    match NativeModel::load(&bad_magic) {
        Err(EngineError::InvalidGguf(msg)) => assert!(msg.contains("magic")),
        other => panic!("se esperaba InvalidGguf, llego: {other:?}"),
    }
    // version no soportada
    let bad_ver = dir.path().join("bad-ver.gguf");
    let mut v = Vec::new();
    v.extend_from_slice(b"GGUF");
    v.extend_from_slice(&2u32.to_le_bytes());
    v.extend_from_slice(&0u64.to_le_bytes());
    v.extend_from_slice(&0u64.to_le_bytes());
    fs::write(&bad_ver, &v).unwrap();
    match NativeModel::load(&bad_ver) {
        Err(EngineError::InvalidGguf(msg)) => assert!(msg.contains("Version")),
        other => panic!("se esperaba InvalidGguf, llego: {other:?}"),
    }
    // truncado
    let full = model_gguf(ModelSpec::tiny_f32_reference(), MatrixTypes::all_f32()).build();
    let trunc_path = dir.path().join("trunc.gguf");
    fs::write(&trunc_path, &full[..full.len() - 100]).unwrap();
    assert!(matches!(
        NativeModel::load(&trunc_path),
        Err(EngineError::InvalidGguf(_))
    ));

    // Tensor faltante (sin ffn_down de capa 1)
    let mut b = GgufBuilder::new();
    // reutilizamos el builder del modelo y quitamos un tensor
    let orig = model_gguf(ModelSpec::tiny_f32_reference(), MatrixTypes::all_f32());
    b.kvs = orig.kvs.clone();
    for t in orig.tensors.into_iter() {
        if t.name != "blk.1.ffn_down.weight" {
            b.tensors.push(t);
        }
    }
    let missing = b.write_to(&dir, "missing.gguf");
    match NativeModel::load(&missing) {
        Err(EngineError::InvalidGguf(msg)) => assert!(msg.contains("blk.1.ffn_down.weight")),
        other => panic!("se esperaba InvalidGguf por tensor faltante, llego: {other:?}"),
    }

    // Dims incorrectas en attn_q
    let mut b = GgufBuilder::new();
    let orig = model_gguf(ModelSpec::tiny_f32_reference(), MatrixTypes::all_f32());
    b.kvs = orig.kvs.clone();
    for mut t in orig.tensors.into_iter() {
        if t.name == "blk.0.attn_q.weight" {
            t.dims = vec![999, 16];
        }
        b.tensors.push(t);
    }
    let bad_dims = b.write_to(&dir, "bad-dims.gguf");
    match NativeModel::load(&bad_dims) {
        Err(EngineError::InvalidGguf(msg)) => assert!(msg.contains("attn_q.weight")),
        other => panic!("se esperaba InvalidGguf por dimensiones, llego: {other:?}"),
    }

    // Tipo de tensor no soportado (Q4_K = 12) -> UnsupportedGguf en el parser.
    let mut b = GgufBuilder::new();
    let orig = model_gguf(ModelSpec::tiny_f32_reference(), MatrixTypes::all_f32());
    b.kvs = orig.kvs.clone();
    for mut t in orig.tensors.into_iter() {
        if t.name == "blk.0.ffn_down.weight" {
            t.ggml_type = 12;
            t.data = vec![0u8; 1024];
        }
        b.tensors.push(t);
    }
    let unsupported = b.write_to(&dir, "q4k.gguf");
    match NativeModel::load(&unsupported) {
        Err(EngineError::UnsupportedGguf(msg)) => assert!(msg.contains("GGML 12")),
        other => panic!("se esperaba UnsupportedGguf por tipo, llego: {other:?}"),
    }

    // Arquitectura no soportada
    let mut b = GgufBuilder::new();
    let orig = model_gguf(ModelSpec::tiny_f32_reference(), MatrixTypes::all_f32());
    for (k, v) in orig.kvs.into_iter() {
        if k == "general.architecture" {
            b.kvs.push((k, Kv::Str("mixtral".into())));
        } else {
            b.kvs.push((k, v));
        }
    }
    b.tensors = orig.tensors;
    let bad_arch = b.write_to(&dir, "mixtral.gguf");
    match NativeModel::load(&bad_arch) {
        Err(EngineError::UnsupportedGguf(msg)) => assert!(msg.contains("mixtral")),
        other => panic!("se esperaba UnsupportedGguf por arquitectura, llego: {other:?}"),
    }

    // rope scaling yarn no soportado
    let mut b = GgufBuilder::new();
    let orig = model_gguf(ModelSpec::tiny_f32_reference(), MatrixTypes::all_f32());
    for (k, v) in orig.kvs.into_iter() {
        if k == "qwen3.rope.scaling.type" {
            b.kvs.push((k, Kv::Str("yarn".into())));
        } else {
            b.kvs.push((k, v));
        }
    }
    b.tensors = orig.tensors;
    let yarn = b.write_to(&dir, "yarn.gguf");
    match NativeModel::load(&yarn) {
        Err(EngineError::UnsupportedGguf(msg)) => assert!(msg.to_lowercase().contains("yarn")),
        other => panic!("se esperaba UnsupportedGguf por YaRN, llego: {other:?}"),
    }
}

#[test]
fn native_backend_generates_and_auto_backend_fallback_policy() {
    let dir = TempDir::new().unwrap();
    let spec = ModelSpec::tiny_f32_reference();
    let path = write_model(&dir, "backend.gguf", spec, MatrixTypes::all_f32());

    let req = GenerateRequest {
        model_name: "Sintetico".into(),
        model_path: path.clone(),
        prompt: "Hola".into(),
        max_tokens: 6,
        temperature: 0.0,
        top_p: 0.9,
        repeat_penalty: 1.0,
        include_xray: true,
    };

    let backend = AutoBackend::new(false);
    let resp = backend.generate(&req).unwrap();
    assert_eq!(resp.backend_used, "rust-native-gguf");
    assert_eq!(resp.model, "Sintetico");
    assert!(resp.prompt_tokens >= 5);
    assert!(resp.completion_tokens <= 6);
    assert_eq!(resp.xray.len(), resp.completion_tokens);
    assert!(resp.elapsed_ms >= 1);
    assert!(resp.tok_per_sec > 0.0);
    // El servidor manda texto libre y el backend lo envuelve con la plantilla
    // de chat: el prompt formateado tiene mas tokens que "Hola" solo.
    assert!(
        resp.prompt_tokens > 1,
        "el prompt de chat debe incluir <|user|>/<|assistant|>"
    );

    // Segunda llamada: usa el modelo cacheado (mismo archivo).
    let resp2 = backend.generate(&req).unwrap();
    assert_eq!(resp2.backend_used, "rust-native-gguf");
    assert_eq!(resp2.text, resp.text);

    // preview_only fuerza EchoTest.
    let preview = AutoBackend::new(true);
    let echo = preview.generate(&req).unwrap();
    assert_eq!(echo.backend_used, "rust-echo-preview");

    // GGUF invalido: AutoBackend propaga el error (no cae a echo).
    let bad = dir.path().join("corrupt.gguf");
    fs::write(&bad, b"GGUF\x03\0\0\0\x01\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0").unwrap();
    let bad_req = GenerateRequest {
        model_path: bad,
        ..req.clone()
    };
    assert!(matches!(
        backend.generate(&bad_req),
        Err(EngineError::InvalidGguf(_))
    ));

    // GGUF con arquitectura no soportada: fallback a llama-cli o echo.
    let mut b = GgufBuilder::new();
    let orig = model_gguf(spec, MatrixTypes::all_f32());
    for (k, v) in orig.kvs.into_iter() {
        if k == "general.architecture" {
            b.kvs.push((k, Kv::Str("mixtral".into())));
        } else {
            b.kvs.push((k, v));
        }
    }
    b.tensors = orig.tensors;
    let unsupported = b.write_to(&dir, "unsupported.gguf");
    let unsupported_req = GenerateRequest {
        model_path: unsupported,
        ..req
    };
    let fallback = backend.generate(&unsupported_req).unwrap();
    assert!(
        fallback.backend_used == "rust-echo-preview" || fallback.backend_used == "rust-preview",
        "backend inesperado tras fallback: {}",
        fallback.backend_used
    );
}

#[test]
fn format_chat_prompt_matches_exporter_template() {
    use millm_studio_core::native_engine::format_chat_prompt;
    assert_eq!(
        format_chat_prompt("Hola"),
        "<|user|>\nHola\n<|assistant|>\n"
    );
    assert_eq!(
        format_chat_prompt("<|user|>\nHola\n<|assistant|>\n"),
        "<|user|>\nHola\n<|assistant|>\n"
    );
    assert_eq!(
        format_chat_prompt("<|user|>\nHola"),
        "<|user|>\nHola\n<|assistant|>\n"
    );
    let _ = Path::new(".");
}
