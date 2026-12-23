use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use thiserror::Error;

pub const KEY_PREFIX: &str = "millm_sk_";

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("Error de E/S en autenticacion: {0}")]
    Io(#[from] std::io::Error),
    #[error("Error de formato JSON en keys.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Ruta invalida o fuera del directorio permitido: {0}")]
    InvalidPath(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredApiKey {
    pub id: String,
    pub label: String,
    pub prefix: String,
    pub sha256_hex: String,
    pub created_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct KeyStoreFile {
    pub keys: Vec<StoredApiKey>,
}

#[derive(Debug, Clone)]
pub struct GeneratedApiKey {
    pub record: StoredApiKey,
    pub plaintext_once: String,
}

pub fn hash_api_key(token: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(token.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{:02x}", b);
    }
    out
}

pub fn generate_api_key(label: &str) -> GeneratedApiKey {
    let mut raw = [0u8; 32];
    OsRng.fill_bytes(&mut raw);
    let secret = URL_SAFE_NO_PAD.encode(raw);
    let plaintext = format!("{KEY_PREFIX}{secret}");
    let sha256_hex = hash_api_key(&plaintext);
    let mut id_bytes = [0u8; 6];
    OsRng.fill_bytes(&mut id_bytes);
    let id = URL_SAFE_NO_PAD.encode(id_bytes);
    let created_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let clean_label = if label.trim().is_empty() {
        "local".to_string()
    } else {
        label.trim().chars().take(64).collect()
    };
    let prefix = plaintext.chars().take(16).collect::<String>();
    let record = StoredApiKey {
        id,
        label: clean_label,
        prefix,
        sha256_hex,
        created_unix,
    };
    GeneratedApiKey {
        record,
        plaintext_once: plaintext,
    }
}

pub fn load_key_store(path: &Path) -> Result<KeyStoreFile, AuthError> {
    if !path.is_file() {
        return Ok(KeyStoreFile::default());
    }
    let raw = fs::read_to_string(path)?;
    if raw.trim().is_empty() {
        return Ok(KeyStoreFile::default());
    }
    Ok(serde_json::from_str(&raw)?)
}

pub fn save_key_store(path: &Path, store: &KeyStoreFile) -> Result<(), AuthError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_string_pretty(store)?;
    fs::write(&tmp, body)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn verify_api_key(store: &KeyStoreFile, candidate: &str) -> bool {
    let trimmed = candidate.trim();
    if trimmed.is_empty() || !trimmed.starts_with(KEY_PREFIX) {
        return false;
    }
    let candidate_hash = hash_api_key(trimmed);
    let cand_bytes = candidate_hash.as_bytes();
    let mut matched = false;
    for k in &store.keys {
        let target_bytes = k.sha256_hex.as_bytes();
        if cand_bytes.len() == target_bytes.len() && cand_bytes.ct_eq(target_bytes).into() {
            matched = true;
        }
    }
    matched
}

pub fn is_allowed_host(host_header: Option<&str>, allow_lan: bool) -> bool {
    if allow_lan {
        return true;
    }
    let Some(raw) = host_header else {
        return false;
    };
    let h = raw.trim().to_ascii_lowercase();
    if h.is_empty()
        || h.contains('@')
        || h.contains('/')
        || h.contains('\\')
        || h.chars().any(char::is_whitespace)
    {
        return false;
    }
    let host_only = if h.starts_with('[') {
        let Some(end) = h.find(']') else {
            return false;
        };
        let after = &h[end + 1..];
        if !after.is_empty() {
            let Some(port) = after.strip_prefix(':') else {
                return false;
            };
            if port.is_empty() || port.parse::<u16>().is_err() {
                return false;
            }
        }
        &h[..=end]
    } else if let Some((left, port)) = h.split_once(':') {
        if port.is_empty() || port.parse::<u16>().is_err() {
            return false;
        }
        left
    } else {
        &h
    };
    matches!(host_only, "localhost" | "127.0.0.1" | "[::1]")
}

/// Valida que un nombre de archivo de salida sea un unico componente seguro (sin subcarpetas,
/// traversal ni prefijos de unidad de Windows como `C:evil.safetensors`).
pub fn is_safe_single_filename(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.contains('\0')
        || trimmed.contains("..")
    {
        return false;
    }
    let mut comps = Path::new(trimmed).components();
    matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
}

/// Origenes HTTPS confiables de MiLLM-Web que pueden conectarse por loopback al `.exe`.
pub const TRUSTED_WEB_ORIGINS: [&str; 2] = [
    "https://millm-studio-web.web.app",
    "https://millm-studio-web.firebaseapp.com",
];

pub fn is_allowed_origin(origin_header: Option<&str>, allow_lan: bool) -> bool {
    let Some(raw) = origin_header else {
        // Sin cabecera Origin (curl, CLI o mismo origen sin header) se permite si Host ya es valido.
        return true;
    };
    if allow_lan {
        return true;
    }
    let low = raw.trim().trim_end_matches('/').to_ascii_lowercase();
    if TRUSTED_WEB_ORIGINS.contains(&low.as_str()) {
        return true;
    }
    let without_scheme = low
        .strip_prefix("http://")
        .or_else(|| low.strip_prefix("https://"))
        .unwrap_or("");
    if without_scheme.is_empty() || without_scheme.contains('/') || without_scheme.contains('@') {
        return false;
    }
    is_allowed_host(Some(without_scheme), false)
}

/// Resuelve y valida una ruta relativa o absoluta garantizando que viva dentro de `models_dir`.
pub fn resolve_model_path(models_dir: &Path, requested: &str) -> Result<PathBuf, AuthError> {
    let clean_req = requested.trim();
    if clean_req.is_empty() {
        return Err(AuthError::InvalidPath("Nombre de modelo vacio".to_string()));
    }
    let base = fs::canonicalize(models_dir)?;
    let candidate = Path::new(clean_req);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        base.join(candidate)
    };
    let canonical = fs::canonicalize(&joined).map_err(|_| {
        AuthError::InvalidPath(format!("No existe el archivo de modelo '{clean_req}'"))
    })?;
    if !canonical.starts_with(&base) {
        return Err(AuthError::InvalidPath(format!(
            "Acceso denegado fuera de models_dir: '{clean_req}'"
        )));
    }
    Ok(canonical)
}

/// Valida un nombre de archivo de salida (nuevo) para escribir dentro de `models_dir`.
pub fn resolve_output_path(models_dir: &Path, filename: &str) -> Result<PathBuf, AuthError> {
    let trimmed = filename.trim();
    if !is_safe_single_filename(trimmed) {
        return Err(AuthError::InvalidPath(format!(
            "Nombre de salida invalido: '{filename}'"
        )));
    }
    let base = fs::canonicalize(models_dir)?;
    Ok(base.join(trimmed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn key_generation_stores_only_hash_and_verifies() {
        let gen = generate_api_key("vscode");
        assert!(gen.plaintext_once.starts_with(KEY_PREFIX));
        assert_ne!(gen.record.sha256_hex, gen.plaintext_once);
        assert_eq!(gen.record.sha256_hex.len(), 64);

        let store = KeyStoreFile {
            keys: vec![gen.record.clone()],
        };
        assert!(verify_api_key(&store, &gen.plaintext_once));
        assert!(!verify_api_key(&store, "millm_sk_invalid"));
        assert!(!verify_api_key(&store, ""));
    }

    #[test]
    fn host_and_origin_guards_block_dns_rebinding() {
        assert!(is_allowed_host(Some("127.0.0.1:7860"), false));
        assert!(is_allowed_host(Some("localhost:7860"), false));
        assert!(is_allowed_host(Some("[::1]:7860"), false));
        assert!(!is_allowed_host(Some("evil.attacker.com:7860"), false));
        assert!(!is_allowed_host(Some("localhost:7860@evil.com"), false));
        assert!(!is_allowed_host(Some("localhost:notaport"), false));
        assert!(!is_allowed_host(Some("[::1]:notaport"), false));
        assert!(!is_allowed_host(None, false));

        assert!(is_allowed_origin(Some("http://127.0.0.1:7860"), false));
        assert!(is_allowed_origin(Some("http://localhost:3000"), false));
        assert!(is_allowed_origin(
            Some("https://millm-studio-web.web.app"),
            false
        ));
        assert!(!is_allowed_origin(
            Some("https://millm-studio-web.web.app.evil.com"),
            false
        ));
        assert!(!is_allowed_origin(
            Some("http://millm-studio-web.web.app"),
            false
        ));
        assert!(!is_allowed_origin(Some("https://evil.com"), false));
    }

    #[test]
    fn model_path_canonicalization_blocks_traversal() {
        let dir = tempdir().expect("tempdir");
        let models = dir.path().join("models");
        fs::create_dir_all(&models).expect("mkdir");
        let ok_file = models.join("demo.gguf");
        fs::write(&ok_file, b"GGUF").expect("write");
        let outside = dir.path().join("secret.txt");
        fs::write(&outside, b"secret").expect("write outside");

        assert!(resolve_model_path(&models, "demo.gguf").is_ok());
        assert!(resolve_model_path(&models, "../secret.txt").is_err());
        assert!(resolve_output_path(&models, "../evil.safetensors").is_err());
        assert!(resolve_output_path(&models, "C:evil.safetensors").is_err());
        assert!(resolve_output_path(&models, "merged.safetensors").is_ok());
    }
}
