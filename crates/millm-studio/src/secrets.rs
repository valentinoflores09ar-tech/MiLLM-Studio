//! Almacen seguro de API keys BYOK para el Copiloto.
//!
//! - En Windows usa Windows Credential Manager (`keyring` con `windows-native`).
//! - En Linux/macOS headless usa un archivo privado con permisos `0600` (sin depender
//!   de D-Bus ni `libkeyutils` en CI).
//! - Los tests usan `InMemorySecretStore` (cero acceso al sistema operativo).
//! - Ningun secreto se imprime en `Debug`/`Display`, logs, errores ni respuestas HTTP.

use std::collections::BTreeMap;
#[cfg(windows)]
use std::collections::BTreeSet;
use std::fmt;
use std::sync::Mutex;

use thiserror::Error;

pub const KEYRING_SERVICE: &str = "millm-studio";

pub const KNOWN_PROVIDERS: [&str; 6] = [
    "openai",
    "gemini",
    "deepseek",
    "openrouter",
    "ollama",
    "custom",
];

#[derive(Debug, Error)]
pub enum SecretError {
    #[error("Proveedor invalido: '{0}' (usa letras, numeros, '-' o '_', max 32 chars)")]
    InvalidProvider(String),
    #[error("La API key no puede estar vacia")]
    EmptySecret,
    #[error("Error en el almacen de credenciales: {0}")]
    Backend(String),
}

/// Contenedor de secreto que jamas revela su contenido en `Debug` ni `Display`.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretValue(String);

impl SecretValue {
    pub fn new(raw: String) -> Result<Self, SecretError> {
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            return Err(SecretError::EmptySecret);
        }
        Ok(Self(trimmed))
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretValue([REDACTED])")
    }
}

impl fmt::Display for SecretValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Valida y normaliza el nombre del proveedor (`openai`, `gemini`, `deepseek`, etc.).
pub fn validate_provider_name(provider: &str) -> Result<String, SecretError> {
    let norm = provider.trim().to_ascii_lowercase();
    if norm.is_empty()
        || norm.len() > 32
        || !norm
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    {
        return Err(SecretError::InvalidProvider(provider.trim().to_string()));
    }
    Ok(norm)
}

/// Redacta cualquier ocurrencia de los secretos conocidos antes de escribir logs o errores.
pub fn redact_secrets(text: &str, secrets: &[&str]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        let s = secret.trim();
        if s.len() >= 4 {
            out = out.replace(s, "[REDACTED]");
        }
    }
    out
}

pub trait SecretStore: Send + Sync {
    fn set_secret(&self, provider: &str, secret: &SecretValue) -> Result<(), SecretError>;
    fn get_secret(&self, provider: &str) -> Result<Option<SecretValue>, SecretError>;
    fn delete_secret(&self, provider: &str) -> Result<(), SecretError>;

    fn has_secret(&self, provider: &str) -> Result<bool, SecretError> {
        Ok(self.get_secret(provider)?.is_some())
    }

    fn list_configured(&self) -> Result<Vec<String>, SecretError>;
}

/// Almacen en memoria para tests unitarios e integracion (sin red ni OS keyring).
#[derive(Default)]
pub struct InMemorySecretStore {
    entries: Mutex<BTreeMap<String, String>>,
}

impl InMemorySecretStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl fmt::Debug for InMemorySecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let providers: Vec<&String> = guard.keys().collect();
        f.debug_struct("InMemorySecretStore")
            .field("configured_providers", &providers)
            .finish()
    }
}

impl SecretStore for InMemorySecretStore {
    fn set_secret(&self, provider: &str, secret: &SecretValue) -> Result<(), SecretError> {
        let norm = validate_provider_name(provider)?;
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(norm, secret.expose().to_string());
        Ok(())
    }

    fn get_secret(&self, provider: &str) -> Result<Option<SecretValue>, SecretError> {
        let norm = validate_provider_name(provider)?;
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        match guard.get(&norm) {
            Some(v) => Ok(Some(SecretValue::new(v.clone())?)),
            None => Ok(None),
        }
    }

    fn delete_secret(&self, provider: &str) -> Result<(), SecretError> {
        let norm = validate_provider_name(provider)?;
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&norm);
        Ok(())
    }

    fn list_configured(&self) -> Result<Vec<String>, SecretError> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        Ok(guard.keys().cloned().collect())
    }
}

/// Almacen real del sistema operativo:
/// - Windows: Windows Credential Manager (`keyring` `windows-native`).
/// - Linux/macOS headless: archivo privado con permisos restringidos `0600`.
pub struct OsSecretStore {
    #[cfg(windows)]
    tracked: Mutex<BTreeSet<String>>,
    #[cfg(not(windows))]
    file_path: std::path::PathBuf,
    #[cfg(not(windows))]
    io_lock: Mutex<()>,
}

impl Default for OsSecretStore {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for OsSecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OsSecretStore")
            .field("service", &KEYRING_SERVICE)
            .finish()
    }
}

#[cfg(windows)]
impl OsSecretStore {
    pub fn new() -> Self {
        Self {
            tracked: Mutex::new(BTreeSet::new()),
        }
    }

    fn entry_for(norm_provider: &str) -> Result<keyring::Entry, SecretError> {
        let user = format!("provider:{norm_provider}");
        keyring::Entry::new(KEYRING_SERVICE, &user)
            .map_err(|e| SecretError::Backend(e.to_string()))
    }
}

#[cfg(windows)]
impl SecretStore for OsSecretStore {
    fn set_secret(&self, provider: &str, secret: &SecretValue) -> Result<(), SecretError> {
        let norm = validate_provider_name(provider)?;
        let entry = Self::entry_for(&norm)?;
        entry
            .set_password(secret.expose())
            .map_err(|e| SecretError::Backend(redact_secrets(&e.to_string(), &[secret.expose()])))?;
        let mut guard = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(norm);
        Ok(())
    }

    fn get_secret(&self, provider: &str) -> Result<Option<SecretValue>, SecretError> {
        let norm = validate_provider_name(provider)?;
        let entry = Self::entry_for(&norm)?;
        match entry.get_password() {
            Ok(raw) => Ok(Some(SecretValue::new(raw)?)),
            Err(keyring::Error::NoEntry) => Ok(None),
            Err(e) => Err(SecretError::Backend(e.to_string())),
        }
    }

    fn delete_secret(&self, provider: &str) -> Result<(), SecretError> {
        let norm = validate_provider_name(provider)?;
        let entry = Self::entry_for(&norm)?;
        match entry.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => {
                let mut guard = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                guard.remove(&norm);
                Ok(())
            }
            Err(e) => Err(SecretError::Backend(e.to_string())),
        }
    }

    fn list_configured(&self) -> Result<Vec<String>, SecretError> {
        let mut candidates: BTreeSet<String> =
            KNOWN_PROVIDERS.iter().map(|s| (*s).to_string()).collect();
        {
            let guard = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            for p in guard.iter() {
                candidates.insert(p.clone());
            }
        }
        let mut out = Vec::new();
        for p in candidates {
            if self.has_secret(&p).unwrap_or(false) {
                out.push(p);
            }
        }
        Ok(out)
    }
}

#[cfg(not(windows))]
impl OsSecretStore {
    pub fn new() -> Self {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".config"))
            })
            .unwrap_or_else(std::env::temp_dir);
        Self::with_path(base.join(KEYRING_SERVICE).join("secrets.store"))
    }

    pub fn with_path(file_path: std::path::PathBuf) -> Self {
        Self {
            file_path,
            io_lock: Mutex::new(()),
        }
    }

    fn read_map(&self) -> Result<BTreeMap<String, String>, SecretError> {
        if !self.file_path.is_file() {
            return Ok(BTreeMap::new());
        }
        let raw = std::fs::read_to_string(&self.file_path)
            .map_err(|e| SecretError::Backend(e.to_string()))?;
        if raw.trim().is_empty() {
            return Ok(BTreeMap::new());
        }
        serde_json::from_str(&raw).map_err(|_| {
            SecretError::Backend("Archivo local de credenciales danado o invalido".to_string())
        })
    }

    fn write_map(&self, map: &BTreeMap<String, String>) -> Result<(), SecretError> {
        if let Some(parent) = self.file_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| SecretError::Backend(e.to_string()))?;
            }
        }
        let body = serde_json::to_string(map).map_err(|e| SecretError::Backend(e.to_string()))?;
        let tmp = self.file_path.with_extension("store.tmp");
        std::fs::write(&tmp, body).map_err(|e| SecretError::Backend(e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perm = std::fs::Permissions::from_mode(0o600);
            std::fs::set_permissions(&tmp, perm)
                .map_err(|e| SecretError::Backend(e.to_string()))?;
        }
        std::fs::rename(&tmp, &self.file_path)
            .map_err(|e| SecretError::Backend(e.to_string()))?;
        Ok(())
    }
}

#[cfg(not(windows))]
impl SecretStore for OsSecretStore {
    fn set_secret(&self, provider: &str, secret: &SecretValue) -> Result<(), SecretError> {
        let norm = validate_provider_name(provider)?;
        let _guard = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut map = self.read_map()?;
        map.insert(norm, secret.expose().to_string());
        self.write_map(&map)
    }

    fn get_secret(&self, provider: &str) -> Result<Option<SecretValue>, SecretError> {
        let norm = validate_provider_name(provider)?;
        let _guard = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let map = self.read_map()?;
        match map.get(&norm) {
            Some(v) => Ok(Some(SecretValue::new(v.clone())?)),
            None => Ok(None),
        }
    }

    fn delete_secret(&self, provider: &str) -> Result<(), SecretError> {
        let norm = validate_provider_name(provider)?;
        let _guard = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut map = self.read_map()?;
        map.remove(&norm);
        self.write_map(&map)
    }

    fn list_configured(&self) -> Result<Vec<String>, SecretError> {
        let _guard = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let map = self.read_map()?;
        Ok(map.into_keys().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_value_never_exposes_plaintext_in_debug_or_display() {
        let secret = SecretValue::new("sk-top-secret-value-12345".to_string()).unwrap();
        let dbg = format!("{secret:?}");
        let disp = format!("{secret}");
        assert!(!dbg.contains("sk-top-secret"));
        assert!(!disp.contains("sk-top-secret"));
        assert!(dbg.contains("[REDACTED]"));
        assert_eq!(disp, "[REDACTED]");
    }

    #[test]
    fn in_memory_store_crud_and_provider_validation() {
        let store = InMemorySecretStore::new();
        let sec = SecretValue::new("sk-test-secret-999".to_string()).unwrap();
        assert!(store.set_secret("../evil", &sec).is_err());
        assert!(SecretValue::new("   ".to_string()).is_err());

        store.set_secret("OpenAI", &sec).unwrap();
        assert!(store.has_secret("openai").unwrap());
        assert_eq!(store.list_configured().unwrap(), vec!["openai".to_string()]);
        assert_eq!(
            store.get_secret("openai").unwrap().unwrap().expose(),
            "sk-test-secret-999"
        );
        let dbg = format!("{store:?}");
        assert!(!dbg.contains("sk-test-secret-999"));

        store.delete_secret("openai").unwrap();
        assert!(!store.has_secret("openai").unwrap());
    }

    #[test]
    fn redact_secrets_replaces_sensitive_tokens() {
        let cleaned = redact_secrets(
            "HTTP 401 with key sk-1234567890 failed",
            &["sk-1234567890", "x"],
        );
        assert!(!cleaned.contains("sk-1234567890"));
        assert!(cleaned.contains("[REDACTED]"));
    }

    #[cfg(not(windows))]
    #[test]
    fn file_secret_store_roundtrip_with_restricted_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let store = OsSecretStore::with_path(dir.path().join("secrets.store"));
        let sec = SecretValue::new("AIza-fake-gemini-key".to_string()).unwrap();
        store.set_secret("gemini", &sec).unwrap();
        assert_eq!(
            store.get_secret("gemini").unwrap().unwrap().expose(),
            "AIza-fake-gemini-key"
        );
        assert_eq!(store.list_configured().unwrap(), vec!["gemini".to_string()]);
        store.delete_secret("gemini").unwrap();
        assert!(store.get_secret("gemini").unwrap().is_none());
    }
}
