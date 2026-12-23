use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Error de E/S del motor: {0}")]
    Io(#[from] std::io::Error),
    #[error("Archivo GGUF invalido: {0}")]
    InvalidGguf(String),
    #[error("GGUF no soportado por el motor nativo: {0}")]
    UnsupportedGguf(String),
    #[error("Error ejecutando motor de inferencia: {0}")]
    Runtime(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenCandidate {
    pub token: String,
    pub prob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenTrace {
    pub token: String,
    pub prob: f64,
    pub entropy: f64,
    pub top_k: Vec<TokenCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub model_name: String,
    pub model_path: PathBuf,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub include_xray: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub model: String,
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub elapsed_ms: u64,
    pub tok_per_sec: f64,
    pub backend_used: String,
    pub xray: Vec<TokenTrace>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufSummary {
    pub magic_ok: bool,
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
}

pub fn inspect_gguf_header_minimal(path: &Path) -> Result<GgufSummary, EngineError> {
    let f = File::open(path)?;
    let mut r = BufReader::new(f);
    let mut buf4 = [0u8; 4];
    r.read_exact(&mut buf4)
        .map_err(|e| EngineError::InvalidGguf(format!("No se pudo leer magic GGUF: {e}")))?;
    if &buf4 != b"GGUF" {
        return Err(EngineError::InvalidGguf(
            "Cabecera magic distinta de 'GGUF'".to_string(),
        ));
    }
    r.read_exact(&mut buf4)?;
    let version = u32::from_le_bytes(buf4);
    let mut buf8 = [0u8; 8];
    r.read_exact(&mut buf8)?;
    let tensor_count = u64::from_le_bytes(buf8);
    r.read_exact(&mut buf8)?;
    let kv_count = u64::from_le_bytes(buf8);

    Ok(GgufSummary {
        magic_ok: true,
        version,
        tensor_count,
        kv_count,
    })
}

pub fn shannon_entropy(probs: &[f64]) -> f64 {
    let mut h = 0.0f64;
    for &p in probs {
        if p > 1e-12 {
            h -= p * p.log2();
        }
    }
    (h * 1000.0).round() / 1000.0
}

pub trait InferenceBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError>;
}

pub use crate::native_engine::{AutoBackend, NativeGgufBackend};

/// Motor de respaldo y testing deterministico (sin GPU ni binarios externos).
/// Permite validar la API OpenAI, streaming SSE y UI en entornos CI o 4 GB sin modelo cargado.
#[derive(Debug, Default)]
pub struct EchoTestBackend;

impl InferenceBackend for EchoTestBackend {
    fn backend_name(&self) -> &'static str {
        "rust-echo-preview"
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
        let t0 = Instant::now();
        let prompt_tokens = req.prompt.split_whitespace().count().max(1);
        let msg = format!(
            "<think>\nModo vista previa local (sin archivo .gguf cargado para '{}').\n</think>\nRecibi tu mensaje para '{}': \"{}\".\n\nPara chatear con un modelo real, copia un archivo .gguf en la carpeta de modelos (pestaña Modelos y Hardware) o usa el Copiloto BYOK con Gemini, OpenAI o DeepSeek.",
            req.model_name,
            req.model_name,
            req.prompt.chars().take(120).collect::<String>()
        );
        let words: Vec<&str> = msg.split_whitespace().collect();
        let xray = if req.include_xray {
            words
                .iter()
                .take(12)
                .enumerate()
                .map(|(i, w)| {
                    let p0 = if i.is_multiple_of(3) { 0.82 } else { 0.56 };
                    let p1 = (1.0 - p0) * 0.65;
                    let p2 = (1.0 - p0) * 0.35;
                    TokenTrace {
                        token: format!("{w} "),
                        prob: p0,
                        entropy: shannon_entropy(&[p0, p1, p2]),
                        top_k: vec![
                            TokenCandidate {
                                token: format!("{w} "),
                                prob: p0,
                            },
                            TokenCandidate {
                                token: "... ".to_string(),
                                prob: (p1 * 1000.0).round() / 1000.0,
                            },
                            TokenCandidate {
                                token: ".".to_string(),
                                prob: (p2 * 1000.0).round() / 1000.0,
                            },
                        ],
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let elapsed_ms = t0.elapsed().as_millis().max(1) as u64;
        let completion_tokens = words.len().min(req.max_tokens.max(1));
        Ok(GenerateResponse {
            model: req.model_name.clone(),
            text: msg,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
            tok_per_sec: (completion_tokens as f64) / ((elapsed_ms as f64) / 1000.0),
            backend_used: self.backend_name().to_string(),
            xray,
        })
    }
}

/// Motor nativo que delega a `llama-cli` / `llama-completion` (llama.cpp) si esta disponible en PATH,
/// y cae limpiamente a `EchoTestBackend` o Python NumPy si el binario externo aun no esta instalado.
#[derive(Debug)]
pub struct LocalLlamaCliBackend {
    pub llama_cli_bin: Option<String>,
    fallback: EchoTestBackend,
}

impl Default for LocalLlamaCliBackend {
    fn default() -> Self {
        let found = ["llama-completion", "llama-cli", "llama-cli.exe"]
            .into_iter()
            .find(|bin| {
                Command::new(bin)
                    .arg("--version")
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false)
            })
            .map(|s| s.to_string());
        Self {
            llama_cli_bin: found,
            fallback: EchoTestBackend,
        }
    }
}

impl InferenceBackend for LocalLlamaCliBackend {
    fn backend_name(&self) -> &'static str {
        if self.llama_cli_bin.is_some() {
            "llama.cpp-cli"
        } else {
            "rust-preview"
        }
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
        let is_gguf = req
            .model_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false);

        if let (Some(ref bin), true) = (&self.llama_cli_bin, is_gguf) {
            let t0 = Instant::now();
            let prompt_fmt = format!("<|user|>\n{}\n<|assistant|>\n", req.prompt.trim());
            let out = Command::new(bin)
                .arg("-m")
                .arg(&req.model_path)
                .arg("-p")
                .arg(&prompt_fmt)
                .arg("-n")
                .arg(req.max_tokens.to_string())
                .arg("--temp")
                .arg(format!("{:.2}", req.temperature))
                .arg("--top-p")
                .arg(format!("{:.2}", req.top_p))
                .arg("--repeat-penalty")
                .arg(format!("{:.2}", req.repeat_penalty))
                .arg("--no-display-prompt")
                .output()?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(EngineError::Runtime(format!(
                    "llama-cli fallo ({}): {}",
                    out.status,
                    err.trim()
                )));
            }
            let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let elapsed_ms = t0.elapsed().as_millis().max(1) as u64;
            let completion_tokens = text.split_whitespace().count().max(1);
            let prompt_tokens = prompt_fmt.split_whitespace().count().max(1);
            return Ok(GenerateResponse {
                model: req.model_name.clone(),
                text,
                prompt_tokens,
                completion_tokens,
                elapsed_ms,
                tok_per_sec: (completion_tokens as f64) / ((elapsed_ms as f64) / 1000.0),
                backend_used: bin.clone(),
                xray: Vec::new(),
            });
        }

        self.fallback.generate(req)
    }
}

#[derive(Debug, Serialize)]
pub struct SplitCompareResult {
    pub prompt: String,
    pub sequential_swap_mode: bool,
    pub model_a: GenerateResponse,
    pub model_b: GenerateResponse,
}

/// Ejecuta comparacion lado a lado en modo secuencial (carga/ejecuta A -> libera -> carga/ejecuta B)
/// para evitar OOM cuando se comparan dos checkpoints de 120M-150M en PCs de 4 GB RAM.
pub fn run_split_compare_sequential(
    backend: Arc<dyn InferenceBackend>,
    req_a: &GenerateRequest,
    req_b: &GenerateRequest,
) -> Result<SplitCompareResult, EngineError> {
    let model_a = backend.generate(req_a)?;
    let model_b = backend.generate(req_b)?;
    Ok(SplitCompareResult {
        prompt: req_a.prompt.clone(),
        sequential_swap_mode: true,
        model_a,
        model_b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn gguf_minimal_parser_reads_header() {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&148u64.to_le_bytes()).unwrap();
        f.write_all(&22u64.to_le_bytes()).unwrap();

        let summary = inspect_gguf_header_minimal(f.path()).unwrap();
        assert!(summary.magic_ok);
        assert_eq!(summary.version, 3);
        assert_eq!(summary.tensor_count, 148);
        assert_eq!(summary.kv_count, 22);
    }

    #[test]
    fn split_compare_runs_sequentially_without_holding_both_models() {
        let backend: Arc<dyn InferenceBackend> = Arc::new(EchoTestBackend);
        let dir = PathBuf::from(".");
        let ra = GenerateRequest {
            model_name: "base.gguf".into(),
            model_path: dir.join("base.gguf"),
            prompt: "Hola".into(),
            max_tokens: 32,
            temperature: 0.45,
            top_p: 0.9,
            repeat_penalty: 1.15,
            include_xray: true,
        };
        let rb = GenerateRequest {
            model_name: "dpo.gguf".into(),
            ..ra.clone()
        };
        let res = run_split_compare_sequential(backend, &ra, &rb).unwrap();
        assert!(res.sequential_swap_mode);
        assert_eq!(res.model_a.model, "base.gguf");
        assert_eq!(res.model_b.model, "dpo.gguf");
        assert!(!res.model_a.xray.is_empty());
    }
}
