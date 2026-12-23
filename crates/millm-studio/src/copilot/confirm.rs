//! Tokens de confirmacion de un solo uso con TTL (5 min) para herramientas 🟡/🔴.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub const DEFAULT_CONFIRM_TTL_SECS: u64 = 300;
const MAX_PENDING_CONFIRMATIONS: usize = 32;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfirmError {
    #[error("Token de confirmacion invalido o ya utilizado")]
    NotFound,
    #[error("El token de confirmacion expiro; volve a solicitar la accion")]
    Expired,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingConfirmation {
    pub token: String,
    pub tool_name: String,
    pub arguments: Value,
    pub summary: String,
    pub risk_level: String,
    pub expires_in_secs: u64,
    pub expires_at_unix: u64,
}

#[derive(Debug, Clone)]
pub struct PendingAction {
    pub tool_name: String,
    pub arguments: Value,
    pub summary: String,
    pub risk_level: String,
}

struct StoredAction {
    action: PendingAction,
    expires_at: Instant,
}

#[derive(Default)]
pub struct ConfirmationStore {
    entries: Mutex<HashMap<String, StoredAction>>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn generate_token() -> String {
    let mut raw = [0u8; 24];
    OsRng.fill_bytes(&mut raw);
    format!("cfm_{}", URL_SAFE_NO_PAD.encode(raw))
}

impl ConfirmationStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn issue(
        &self,
        tool_name: String,
        arguments: Value,
        summary: String,
        risk_level: String,
    ) -> PendingConfirmation {
        self.issue_with_ttl(
            tool_name,
            arguments,
            summary,
            risk_level,
            Duration::from_secs(DEFAULT_CONFIRM_TTL_SECS),
        )
    }

    pub fn issue_with_ttl(
        &self,
        tool_name: String,
        arguments: Value,
        summary: String,
        risk_level: String,
        ttl: Duration,
    ) -> PendingConfirmation {
        let token = generate_token();
        let now = Instant::now();
        let expires_at = now + ttl;
        let expires_in_secs = ttl.as_secs();
        let expires_at_unix = now_unix().saturating_add(expires_in_secs);

        let action = PendingAction {
            tool_name: tool_name.clone(),
            arguments: arguments.clone(),
            summary: summary.clone(),
            risk_level: risk_level.clone(),
        };

        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, v| v.expires_at > now);
        if guard.len() >= MAX_PENDING_CONFIRMATIONS {
            if let Some(oldest_key) = guard
                .iter()
                .min_by_key(|(_, v)| v.expires_at)
                .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        guard.insert(token.clone(), StoredAction { action, expires_at });

        PendingConfirmation {
            token,
            tool_name,
            arguments,
            summary,
            risk_level,
            expires_in_secs,
            expires_at_unix,
        }
    }

    /// Consume un token valido exactamente una vez (no se puede reutilizar).
    pub fn take_valid(&self, token: &str) -> Result<PendingAction, ConfirmError> {
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(stored) = guard.remove(token.trim()) else {
            guard.retain(|_, v| v.expires_at > now);
            return Err(ConfirmError::NotFound);
        };
        guard.retain(|_, v| v.expires_at > now);
        if stored.expires_at <= now {
            return Err(ConfirmError::Expired);
        }
        Ok(stored.action)
    }

    pub fn reject(&self, token: &str) -> Result<PendingAction, ConfirmError> {
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(stored) = guard.remove(token.trim()) else {
            guard.retain(|_, v| v.expires_at > now);
            return Err(ConfirmError::NotFound);
        };
        guard.retain(|_, v| v.expires_at > now);
        Ok(stored.action)
    }

    pub fn pending_count(&self) -> usize {
        let now = Instant::now();
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.values().filter(|v| v.expires_at > now).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn confirmation_token_is_one_time_and_rejects_replay() {
        let store = ConfirmationStore::new();
        let pending = store.issue(
            "prepare_training_run".to_string(),
            json!({"preset": "300m"}),
            "Preparar corrida 300M".to_string(),
            "yellow".to_string(),
        );
        assert!(pending.token.starts_with("cfm_"));
        assert_eq!(store.pending_count(), 1);

        let action = store.take_valid(&pending.token).unwrap();
        assert_eq!(action.tool_name, "prepare_training_run");
        assert_eq!(store.pending_count(), 0);
        assert_eq!(
            store.take_valid(&pending.token).unwrap_err(),
            ConfirmError::NotFound
        );
    }

    #[test]
    fn confirmation_token_expires_after_ttl() {
        let store = ConfirmationStore::new();
        let pending = store.issue_with_ttl(
            "merge_btm".to_string(),
            json!({}),
            "Fusion BTM".to_string(),
            "yellow".to_string(),
            Duration::from_millis(1),
        );
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(
            store.take_valid(&pending.token).unwrap_err(),
            ConfirmError::Expired
        );
    }
}
