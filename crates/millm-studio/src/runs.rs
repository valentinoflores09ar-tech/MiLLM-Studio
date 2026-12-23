//! Registro auditable de corridas (`runs/<run_id>/run.json` y `events.jsonl`).
//!
//! Todos los manifiestos y eventos se sanean antes de escribirse a disco:
//! nunca se persisten API keys, tokens, contraseñas ni encabezados `Authorization`.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::secrets::redact_secrets;

const SENSITIVE_KEY_FRAGMENTS: [&str; 6] = [
    "api_key",
    "apikey",
    "secret",
    "password",
    "authorization",
    "bearer",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunManifest {
    pub run_id: String,
    pub created_unix: u64,
    pub preset: String,
    pub backend: String,
    pub status: String,
    pub work_dir: String,
    pub recipe: String,
    #[serde(default)]
    pub dataset_sha256: Option<String>,
    pub seed: u64,
    #[serde(default)]
    pub config: Value,
    #[serde(default)]
    pub artifacts: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunEvent {
    pub timestamp_unix: u64,
    pub event_type: String,
    pub summary: String,
    #[serde(default)]
    pub data: Value,
}

impl RunEvent {
    pub fn now(event_type: impl Into<String>, summary: impl Into<String>, data: Value) -> Self {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            timestamp_unix: ts,
            event_type: event_type.into(),
            summary: summary.into(),
            data,
        }
    }
}

/// Valida que `run_id` sea seguro para nombre de carpeta (sin separadores ni `..`).
pub fn is_valid_run_id(run_id: &str) -> bool {
    !run_id.is_empty()
        && run_id.len() <= 64
        && run_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Elimina valores bajo claves sensibles y redacta secretos conocidos recursivamente.
pub fn sanitize_json_value(value: &Value, secrets: &[&str]) -> Value {
    match value {
        Value::String(s) => Value::String(redact_secrets(s, secrets)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|v| sanitize_json_value(v, secrets))
                .collect(),
        ),
        Value::Object(map) => {
            let mut clean = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                let low = k.to_ascii_lowercase();
                let is_sensitive = SENSITIVE_KEY_FRAGMENTS
                    .iter()
                    .any(|frag| low.contains(frag))
                    || low == "token"
                    || low == "key";
                if is_sensitive {
                    clean.insert(k.clone(), Value::String("[REDACTED]".to_string()));
                } else {
                    clean.insert(k.clone(), sanitize_json_value(v, secrets));
                }
            }
            Value::Object(clean)
        }
        other => other.clone(),
    }
}

#[derive(Debug, Clone)]
pub struct RunStore {
    root: PathBuf,
}

impl RunStore {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn run_dir(&self, run_id: &str) -> Result<PathBuf, std::io::Error> {
        if !is_valid_run_id(run_id) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("run_id invalido: '{run_id}'"),
            ));
        }
        Ok(self.root.join(run_id))
    }

    pub fn create_run(
        &self,
        manifest: &RunManifest,
        redact: &[&str],
    ) -> Result<PathBuf, std::io::Error> {
        let dir = self.run_dir(&manifest.run_id)?;
        fs::create_dir_all(&dir)?;
        let mut clean = manifest.clone();
        clean.config = sanitize_json_value(&clean.config, redact);
        clean.status = redact_secrets(&clean.status, redact);

        let path = dir.join("run.json");
        let tmp = dir.join("run.json.tmp");
        let body = serde_json::to_string_pretty(&clean).map_err(std::io::Error::other)?;
        fs::write(&tmp, body)?;
        fs::rename(&tmp, &path)?;
        Ok(path)
    }

    pub fn append_event(
        &self,
        run_id: &str,
        event: &RunEvent,
        redact: &[&str],
    ) -> Result<PathBuf, std::io::Error> {
        let dir = self.run_dir(run_id)?;
        fs::create_dir_all(&dir)?;
        let clean = RunEvent {
            timestamp_unix: event.timestamp_unix,
            event_type: redact_secrets(&event.event_type, redact),
            summary: redact_secrets(&event.summary, redact),
            data: sanitize_json_value(&event.data, redact),
        };
        let path = dir.join("events.jsonl");
        let line = serde_json::to_string(&clean).map_err(std::io::Error::other)?;
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        writeln!(file, "{line}")?;
        Ok(path)
    }

    pub fn load_manifest(&self, run_id: &str) -> Result<RunManifest, std::io::Error> {
        let path = self.run_dir(run_id)?.join("run.json");
        let raw = fs::read_to_string(path)?;
        serde_json::from_str(&raw).map_err(std::io::Error::other)
    }

    pub fn read_events(&self, run_id: &str) -> Result<Vec<RunEvent>, std::io::Error> {
        let path = self.run_dir(run_id)?.join("events.jsonl");
        if !path.is_file() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(path)?;
        let mut out = Vec::new();
        for line in BufReader::new(file).lines() {
            let Ok(raw) = line else {
                continue;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(ev) = serde_json::from_str::<RunEvent>(trimmed) {
                out.push(ev);
            }
        }
        Ok(out)
    }

    pub fn list_runs(&self) -> Result<Vec<RunManifest>, std::io::Error> {
        if !self.root.is_dir() {
            return Ok(Vec::new());
        }
        let mut runs = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let Ok(ent) = entry else {
                continue;
            };
            let manifest_path = ent.path().join("run.json");
            if !manifest_path.is_file() {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&manifest_path) {
                if let Ok(manifest) = serde_json::from_str::<RunManifest>(&raw) {
                    runs.push(manifest);
                }
            }
        }
        runs.sort_by(|a, b| {
            b.created_unix
                .cmp(&a.created_unix)
                .then_with(|| a.run_id.cmp(&b.run_id))
        });
        Ok(runs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn run_store_persists_manifest_and_redacts_secrets_from_events() {
        let dir = tempdir().unwrap();
        let store = RunStore::new(dir.path().join("runs"));
        let manifest = RunManifest {
            run_id: "run_300m_test".to_string(),
            created_unix: 1_700_000_000,
            preset: "300m".to_string(),
            backend: "colab-handoff".to_string(),
            status: "prepared".to_string(),
            work_dir: "/content/mi_llm_300m".to_string(),
            recipe: "47_pipeline_300m_a100_es.py".to_string(),
            dataset_sha256: None,
            seed: 42,
            config: json!({"steps": 5000, "api_key": "sk-never-save-me"}),
            artifacts: Vec::new(),
        };
        let mpath = store.create_run(&manifest, &["sk-never-save-me"]).unwrap();
        let raw_manifest = fs::read_to_string(mpath).unwrap();
        assert!(!raw_manifest.contains("sk-never-save-me"));

        let ev = RunEvent::now(
            "tool_call",
            "llamando con sk-never-save-me",
            json!({"token": "secret_tok", "nested": {"ok": true}}),
        );
        let epath = store
            .append_event("run_300m_test", &ev, &["sk-never-save-me"])
            .unwrap();
        let raw_events = fs::read_to_string(epath).unwrap();
        assert!(!raw_events.contains("sk-never-save-me"));
        assert!(!raw_events.contains("secret_tok"));

        let loaded = store.load_manifest("run_300m_test").unwrap();
        assert_eq!(loaded.preset, "300m");
        assert_eq!(store.list_runs().unwrap().len(), 1);
        assert_eq!(store.read_events("run_300m_test").unwrap().len(), 1);
    }
}
