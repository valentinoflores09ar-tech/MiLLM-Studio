//! Vinculacion (pairing) por codigo de 6 digitos entre `MiLLM-Web` y `millm.exe`.
//!
//! - Solo opera en loopback (`127.0.0.1` / `localhost` / `[::1]`).
//! - El codigo de 6 digitos expira en 5 minutos (300 s) y es de un solo uso.
//! - Nunca se entregan ni copian API keys de proveedores LLM al navegador.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use thiserror::Error;

pub const PAIRING_TTL_SECS: u64 = 300;
pub const SESSION_TTL_SECS: u64 = 7200;
const MAX_PENDING_CODES: usize = 16;
const MAX_FAILED_CLAIM_ATTEMPTS: u32 = 5;
const LOCKOUT_SECS: u64 = 60;
const PAIR_TOKEN_PREFIX: &str = "millm_pair_";

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PairingError {
    #[error("El codigo debe tener exactamente 6 digitos numericos")]
    InvalidFormat,
    #[error("Codigo de vinculacion invalido o ya utilizado")]
    NotFound,
    #[error("El codigo de vinculacion expiro (TTL 5 minutos); genera uno nuevo")]
    Expired,
    #[error("Demasiados intentos fallidos de vinculacion; espera un minuto o genera un codigo nuevo")]
    TooManyAttempts,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairingStartResponse {
    pub code: String,
    pub expires_in_secs: u64,
    pub expires_at_unix: u64,
    pub loopback_only: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PairingClaimRequest {
    pub code: String,
    #[serde(default)]
    pub client_label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairingSessionView {
    pub session_id: String,
    pub session_token: String,
    pub client_label: String,
    pub scope: String,
    pub expires_at_unix: u64,
    pub secrets_shared: bool,
}

struct PendingCode {
    code_hash: String,
    expires_at: Instant,
}

struct ActiveSession {
    token_hash: String,
    expires_at: Instant,
}

#[derive(Default)]
struct PairingInner {
    pending: Vec<PendingCode>,
    sessions: HashMap<String, ActiveSession>,
    failed_attempts: u32,
    locked_until: Option<Instant>,
}

/// Gestor en memoria de codigos de vinculacion de 6 digitos y sesiones locales.
#[derive(Default)]
pub struct PairingManager {
    inner: Mutex<PairingInner>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn random_six_digits() -> String {
    let mut bytes = [0u8; 4];
    OsRng.fill_bytes(&mut bytes);
    let val = u32::from_le_bytes(bytes) % 1_000_000;
    format!("{val:06}")
}

fn random_token(prefix: &str, byte_len: usize) -> String {
    let mut raw = vec![0u8; byte_len];
    OsRng.fill_bytes(&mut raw);
    format!("{prefix}{}", URL_SAFE_NO_PAD.encode(raw))
}

impl PairingManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start_pairing(&self) -> PairingStartResponse {
        self.start_pairing_with_ttl(Duration::from_secs(PAIRING_TTL_SECS))
    }

    pub fn start_pairing_with_ttl(&self, ttl: Duration) -> PairingStartResponse {
        let code = random_six_digits();
        let code_hash = sha256_hex(&code);
        let now = Instant::now();
        let expires_at = now + ttl;
        let expires_in_secs = ttl.as_secs();
        let expires_at_unix = now_unix().saturating_add(expires_in_secs);

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.failed_attempts = 0;
        guard.locked_until = None;
        guard.pending.retain(|p| p.expires_at > now);
        if guard.pending.len() >= MAX_PENDING_CODES {
            let overflow = guard.pending.len() + 1 - MAX_PENDING_CODES;
            guard.pending.drain(0..overflow);
        }
        guard.pending.push(PendingCode {
            code_hash,
            expires_at,
        });

        PairingStartResponse {
            code,
            expires_in_secs,
            expires_at_unix,
            loopback_only: true,
        }
    }

    pub fn claim_pairing(
        &self,
        code: &str,
        client_label: Option<&str>,
    ) -> Result<PairingSessionView, PairingError> {
        let clean = code.trim();
        if clean.len() != 6 || !clean.bytes().all(|b| b.is_ascii_digit()) {
            return Err(PairingError::InvalidFormat);
        }
        let candidate_hash = sha256_hex(clean);
        let cand_bytes = candidate_hash.as_bytes();
        let now = Instant::now();

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(until) = guard.locked_until {
            if until > now {
                return Err(PairingError::TooManyAttempts);
            }
            guard.locked_until = None;
            guard.failed_attempts = 0;
        }
        let mut matched_idx: Option<usize> = None;
        for (idx, item) in guard.pending.iter().enumerate() {
            let target = item.code_hash.as_bytes();
            if cand_bytes.len() == target.len() && bool::from(cand_bytes.ct_eq(target)) {
                matched_idx = Some(idx);
            }
        }
        let Some(idx) = matched_idx else {
            guard.pending.retain(|p| p.expires_at > now);
            guard.failed_attempts = guard.failed_attempts.saturating_add(1);
            if guard.failed_attempts >= MAX_FAILED_CLAIM_ATTEMPTS {
                guard.pending.clear();
                guard.locked_until = Some(now + Duration::from_secs(LOCKOUT_SECS));
                return Err(PairingError::TooManyAttempts);
            }
            return Err(PairingError::NotFound);
        };
        let entry = guard.pending.remove(idx);
        guard.pending.retain(|p| p.expires_at > now);
        guard.failed_attempts = 0;
        guard.locked_until = None;
        if entry.expires_at <= now {
            return Err(PairingError::Expired);
        }

        let session_id = random_token("pair_", 8);
        let session_token = random_token(PAIR_TOKEN_PREFIX, 24);
        let token_hash = sha256_hex(&session_token);
        let label = client_label
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("MiLLM-Web")
            .chars()
            .take(48)
            .collect::<String>();
        let expires_at = now + Duration::from_secs(SESSION_TTL_SECS);
        let expires_at_unix = now_unix().saturating_add(SESSION_TTL_SECS);

        guard.sessions.retain(|_, s| s.expires_at > now);
        guard.sessions.insert(
            session_id.clone(),
            ActiveSession {
                token_hash,
                expires_at,
            },
        );

        Ok(PairingSessionView {
            session_id,
            session_token,
            client_label: label,
            scope: "loopback-control".to_string(),
            expires_at_unix,
            secrets_shared: false,
        })
    }

    pub fn verify_session(&self, token: &str) -> bool {
        let trimmed = token.trim();
        if !trimmed.starts_with(PAIR_TOKEN_PREFIX) {
            return false;
        }
        let cand_hash = sha256_hex(trimmed);
        let cand_bytes = cand_hash.as_bytes();
        let now = Instant::now();
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut ok = false;
        for session in guard.sessions.values() {
            if session.expires_at <= now {
                continue;
            }
            let target = session.token_hash.as_bytes();
            if cand_bytes.len() == target.len() && bool::from(cand_bytes.ct_eq(target)) {
                ok = true;
            }
        }
        ok
    }

    pub fn active_session_count(&self) -> usize {
        let now = Instant::now();
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .sessions
            .values()
            .filter(|s| s.expires_at > now)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairing_code_is_6_digits_one_time_and_verifies_session() {
        let mgr = PairingManager::new();
        let started = mgr.start_pairing();
        assert_eq!(started.code.len(), 6);
        assert!(started.code.bytes().all(|b| b.is_ascii_digit()));
        assert_eq!(started.expires_in_secs, PAIRING_TTL_SECS);

        assert_eq!(
            mgr.claim_pairing("abc", None).unwrap_err(),
            PairingError::InvalidFormat
        );

        let session = mgr
            .claim_pairing(&started.code, Some("MiLLM-Web Local"))
            .unwrap();
        assert!(session.session_token.starts_with(PAIR_TOKEN_PREFIX));
        assert!(!session.secrets_shared);
        assert!(mgr.verify_session(&session.session_token));
        assert!(!mgr.verify_session("millm_pair_wrong"));

        // Un solo uso: reintento con el mismo codigo falla.
        assert_eq!(
            mgr.claim_pairing(&started.code, None).unwrap_err(),
            PairingError::NotFound
        );
    }

    #[test]
    fn pairing_code_expires_cleanly() {
        let mgr = PairingManager::new();
        let started = mgr.start_pairing_with_ttl(Duration::from_millis(1));
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(
            mgr.claim_pairing(&started.code, None).unwrap_err(),
            PairingError::Expired
        );
    }

    #[test]
    fn pairing_locks_out_after_five_failed_attempts() {
        let mgr = PairingManager::new();
        let started = mgr.start_pairing();
        let wrong = if started.code == "000000" {
            "111111"
        } else {
            "000000"
        };
        for _ in 0..4 {
            assert_eq!(
                mgr.claim_pairing(wrong, None).unwrap_err(),
                PairingError::NotFound
            );
        }
        assert_eq!(
            mgr.claim_pairing(wrong, None).unwrap_err(),
            PairingError::TooManyAttempts
        );
        // Incluso el codigo original queda invalidado tras alcanzar el limite.
        assert_eq!(
            mgr.claim_pairing(&started.code, None).unwrap_err(),
            PairingError::TooManyAttempts
        );
    }
}
