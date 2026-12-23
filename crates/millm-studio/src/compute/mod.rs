//! Backends de computo remoto para entrenamiento de MiLLM-Studio.
//!
//! v1 implementa `ColabHandoffBackend` (handoff oficial con manifiesto `run.json`
//! y URL oficial de Google Colab, sin cookies ni CLI no oficial).

pub mod colab_handoff;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::runs::{RunManifest, RunStore};

pub use colab_handoff::{ColabHandoffBackend, OFFICIAL_COLAB_NOTEBOOK_URL};

#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("Preset o parametro de entrenamiento invalido: {0}")]
    InvalidConfig(String),
    #[error("Error de E/S en backend de computo: {0}")]
    Io(#[from] std::io::Error),
    #[error("Corrida no encontrada: '{0}'")]
    NotFound(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingRunRequest {
    pub preset: String,
    pub work_dir: String,
    pub creator_name: String,
    pub target_steps: u64,
    #[serde(default)]
    pub dataset_sha256: Option<String>,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreparedRunHandoff {
    pub run_id: String,
    pub backend: String,
    pub preset: String,
    pub recipe: String,
    pub manifest_path: String,
    pub colab_url: String,
    pub manual_step: String,
    pub recommended_gpu: String,
    pub estimated_params: u64,
    pub next_steps: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunStatusReport {
    pub manifest: RunManifest,
    pub event_count: usize,
    pub last_event_type: Option<String>,
}

pub trait ComputeBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    fn prepare_run(
        &self,
        req: &TrainingRunRequest,
        runs: &RunStore,
    ) -> Result<PreparedRunHandoff, ComputeError>;

    fn check_status(
        &self,
        run_id: &str,
        runs: &RunStore,
    ) -> Result<RunStatusReport, ComputeError>;
}
