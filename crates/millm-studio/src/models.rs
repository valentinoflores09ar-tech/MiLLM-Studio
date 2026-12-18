use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize)]
pub struct ModelFileEntry {
    pub id: String,
    pub name: String,
    pub format: String,
    pub quantization: String,
    pub architecture: String,
    pub size_mb: f64,
    pub est_ram_mb_4gb: f64,
    pub fits_4gb_pc: bool,
    pub recommended_for_4gb: String,
}

pub fn sha256_file_hex(path: &Path) -> Result<String, std::io::Error> {
    let f = File::open(path)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, f);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{:02x}", b);
    }
    Ok(out)
}

pub fn is_valid_gguf_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    &magic == b"GGUF"
}

fn infer_quant_from_name(name: &str, format: &str) -> String {
    let low = name.to_ascii_lowercase();
    for tag in [
        "q4_k_m", "q4_k_s", "q5_k_m", "q8_0", "q4_0", "f16", "fp16", "bf16", "f32",
    ] {
        if low.contains(tag) {
            return tag.to_ascii_uppercase();
        }
    }
    if format == "safetensors" {
        "F16/F32".to_string()
    } else {
        "GGUF".to_string()
    }
}

pub fn scan_models_dir(models_dir: &Path) -> Result<Vec<ModelFileEntry>, std::io::Error> {
    let mut out = Vec::new();
    if !models_dir.is_dir() {
        return Ok(out);
    }
    for entry in fs::read_dir(models_dir)? {
        let Ok(ent) = entry else {
            continue;
        };
        let path = ent.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext != "gguf" && ext != "safetensors" {
            continue;
        }
        let name = ent.file_name().to_string_lossy().to_string();
        let meta = ent.metadata()?;
        let size_mb = (meta.len() as f64) / (1024.0 * 1024.0);
        let quant = infer_quant_from_name(&name, &ext);
        let est_ram_mb_4gb = if ext == "gguf" {
            size_mb + 64.0
        } else {
            size_mb * 2.0 + 48.0
        };
        let fits_4gb_pc = est_ram_mb_4gb <= 950.0;
        let recommended_for_4gb = if !fits_4gb_pc {
            "Ajustado en 4 GB: preferir GGUF Q4_K_M/Q8_0".to_string()
        } else if ext == "gguf" {
            "Optimo en 4 GB (mmap nativo)".to_string()
        } else {
            "Apto para merge streaming / conversion".to_string()
        };
        let arch = if ext == "gguf" && is_valid_gguf_magic(&path) {
            "qwen3/llama (GGUF v3)".to_string()
        } else if ext == "safetensors" {
            "MiLLM safetensors".to_string()
        } else {
            "desconocido".to_string()
        };

        out.push(ModelFileEntry {
            id: name.clone(),
            name,
            format: ext,
            quantization: quant,
            architecture: arch,
            size_mb: (size_mb * 100.0).round() / 100.0,
            est_ram_mb_4gb: (est_ram_mb_4gb * 10.0).round() / 10.0,
            fits_4gb_pc,
            recommended_for_4gb,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

pub fn render_ollama_modelfile(
    gguf_filename: &str,
    system_prompt: &str,
    temperature: f32,
) -> String {
    format!(
        "FROM ./{gguf_filename}\n\
PARAMETER temperature {temperature:.2}\n\
PARAMETER top_p 0.9\n\
PARAMETER repeat_penalty 1.15\n\
PARAMETER stop \"<|end|>\"\n\
PARAMETER stop \"<|eos|>\"\n\
SYSTEM \"{system_prompt}\"\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn scans_gguf_and_safetensors_and_estimates_4gb_fit() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("millm-es-150m-q8_0.gguf"), b"GGUFtest").unwrap();
        fs::write(dir.path().join("millm-es-150m.safetensors"), b"{}").unwrap();
        fs::write(dir.path().join("ignore.txt"), b"x").unwrap();

        let models = scan_models_dir(dir.path()).unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].format, "gguf");
        assert_eq!(models[0].quantization, "Q8_0");
        assert!(models[0].fits_4gb_pc);
    }
}
