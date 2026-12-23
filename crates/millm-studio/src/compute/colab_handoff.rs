//! `ColabHandoffBackend` (v1): prepara manifiesto `run.json` y URL oficial de Colab.
//!
//! Regla estricta del spec: nunca usa cookies, sesiones ajenas, `colab.exe` ni
//! `google-colab-cli`. El usuario abre el notebook oficial en su navegador y hace
//! el unico clic manual de "Conectar GPU".

use std::time::{SystemTime, UNIX_EPOCH};

use rand::rngs::OsRng;
use rand::RngCore;
use serde_json::json;

use crate::compute::{
    ComputeBackend, ComputeError, PreparedRunHandoff, RunStatusReport, TrainingRunRequest,
};
use crate::runs::{RunEvent, RunManifest, RunStore};

pub const OFFICIAL_COLAB_NOTEBOOK_URL: &str =
    "https://colab.research.google.com/github/valentinoflores09ar-tech/MiLLM-Studio/blob/main/notebooks/MiLLM_Studio_Colab.ipynb";

#[derive(Debug, Clone, Copy)]
struct PresetSpec {
    key: &'static str,
    recipe: &'static str,
    notebook_mode: &'static str,
    recommended_gpu: &'static str,
    estimated_params: u64,
}

const PRESET_SPECS: [PresetSpec; 6] = [
    PresetSpec {
        key: "53m",
        recipe: "training_scripts/05_pretrain_base_53m.py",
        notebook_mode: "53m",
        recommended_gpu: "T4 (fp16)",
        estimated_params: 53_508_480,
    },
    PresetSpec {
        key: "88m",
        recipe: "training_scripts/28_pretrain_88m_es.py",
        notebook_mode: "150m",
        recommended_gpu: "L4 / T4 (bf16/fp16)",
        estimated_params: 85_741_824,
    },
    PresetSpec {
        key: "120m",
        recipe: "training_scripts/21_pretrain_120m_es.py",
        notebook_mode: "150m",
        recommended_gpu: "L4 / A100 (bf16 + grad_checkpoint)",
        estimated_params: 122_710_784,
    },
    PresetSpec {
        key: "150m",
        recipe: "training_scripts/23_pipeline_razonamiento_es_150m.py",
        notebook_mode: "150m",
        recommended_gpu: "L4 / A100 (bf16 + grad_checkpoint)",
        estimated_params: 148_667_264,
    },
    PresetSpec {
        key: "250m",
        recipe: "training_scripts/46_pipeline_250m_a100_es.py",
        notebook_mode: "250m",
        recommended_gpu: "A100 40/80 GB (bf16 + compile + Drive)",
        estimated_params: 246_982_016,
    },
    PresetSpec {
        key: "300m",
        recipe: "training_scripts/47_pipeline_300m_a100_es.py",
        notebook_mode: "300m",
        recommended_gpu: "A100 40/80 GB (bf16 + compile + Drive)",
        estimated_params: 303_353_856,
    },
];

fn lookup_preset(raw: &str) -> Result<PresetSpec, ComputeError> {
    let low = raw.trim().to_ascii_lowercase();
    PRESET_SPECS
        .iter()
        .copied()
        .find(|p| p.key == low)
        .ok_or_else(|| {
            ComputeError::InvalidConfig(format!(
                "Preset '{raw}' no soportado (usa: 53m, 88m, 120m, 150m, 250m o 300m)"
            ))
        })
}

fn generate_run_id(preset: &str) -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut rnd = [0u8; 3];
    OsRng.fill_bytes(&mut rnd);
    format!(
        "run_{preset}_{ts}_{:02x}{:02x}{:02x}",
        rnd[0], rnd[1], rnd[2]
    )
}

#[derive(Debug, Clone)]
pub struct ColabHandoffBackend {
    notebook_url: String,
}

impl Default for ColabHandoffBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ColabHandoffBackend {
    pub fn new() -> Self {
        Self {
            notebook_url: OFFICIAL_COLAB_NOTEBOOK_URL.to_string(),
        }
    }

    pub fn notebook_url(&self) -> &str {
        &self.notebook_url
    }
}

impl ComputeBackend for ColabHandoffBackend {
    fn backend_name(&self) -> &'static str {
        "colab-handoff"
    }

    fn prepare_run(
        &self,
        req: &TrainingRunRequest,
        runs: &RunStore,
    ) -> Result<PreparedRunHandoff, ComputeError> {
        let spec = lookup_preset(&req.preset)?;
        if req.target_steps == 0 || req.target_steps > 500_000 {
            return Err(ComputeError::InvalidConfig(
                "target_steps debe estar entre 1 y 500000".to_string(),
            ));
        }
        let work_dir = if req.work_dir.trim().is_empty() {
            format!("/content/mi_llm_{}", spec.key)
        } else {
            req.work_dir.trim().to_string()
        };
        let creator = if req.creator_name.trim().is_empty() {
            "Valentino".to_string()
        } else {
            req.creator_name.trim().chars().take(64).collect()
        };
        let run_id = generate_run_id(spec.key);
        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let manifest = RunManifest {
            run_id: run_id.clone(),
            created_unix,
            preset: spec.key.to_string(),
            backend: self.backend_name().to_string(),
            status: "handoff_ready".to_string(),
            work_dir: work_dir.clone(),
            recipe: spec.recipe.to_string(),
            dataset_sha256: req.dataset_sha256.clone(),
            seed: req.seed,
            config: json!({
                "creator_name": creator,
                "target_steps": req.target_steps,
                "notebook_mode": spec.notebook_mode,
                "estimated_params": spec.estimated_params,
                "recommended_gpu": spec.recommended_gpu,
                "colab_url": self.notebook_url,
            }),
            artifacts: Vec::new(),
        };

        let manifest_path = runs.create_run(&manifest, &[])?;
        let ev = RunEvent::now(
            "handoff_prepared",
            format!(
                "Manifiesto listo para {} ({} pasos); listo para abrir Colab oficial.",
                spec.key, req.target_steps
            ),
            json!({
                "preset": spec.key,
                "recipe": spec.recipe,
                "work_dir": work_dir,
            }),
        );
        runs.append_event(&run_id, &ev, &[])?;

        let next_steps = vec![
            format!("Abri el notebook oficial: {}", self.notebook_url),
            format!(
                "En Colab elegi {} y hace clic en Conectar GPU.",
                spec.recommended_gpu
            ),
            format!(
                "En la Seccion 5 selecciona MODO = \"{}\" y corre las celdas en orden.",
                spec.notebook_mode
            ),
            "Al terminar, exporta GGUF q8_0/q4_0 o usa Colab Live QR con MiLLM-Box.".to_string(),
        ];

        Ok(PreparedRunHandoff {
            run_id,
            backend: self.backend_name().to_string(),
            preset: spec.key.to_string(),
            recipe: spec.recipe.to_string(),
            manifest_path: manifest_path.display().to_string(),
            colab_url: self.notebook_url.clone(),
            manual_step: "Abrir la URL oficial de Google Colab y hacer clic en Conectar GPU."
                .to_string(),
            recommended_gpu: spec.recommended_gpu.to_string(),
            estimated_params: spec.estimated_params,
            next_steps,
        })
    }

    fn check_status(
        &self,
        run_id: &str,
        runs: &RunStore,
    ) -> Result<RunStatusReport, ComputeError> {
        let manifest = runs.load_manifest(run_id).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                ComputeError::NotFound(run_id.to_string())
            } else {
                ComputeError::Io(e)
            }
        })?;
        let events = runs.read_events(run_id)?;
        let last_event_type = events.last().map(|e| e.event_type.clone());
        Ok(RunStatusReport {
            manifest,
            event_count: events.len(),
            last_event_type,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn colab_handoff_prepares_300m_manifest_with_official_url() {
        let dir = tempdir().unwrap();
        let store = RunStore::new(dir.path().join("runs"));
        let backend = ColabHandoffBackend::new();
        let req = TrainingRunRequest {
            preset: "300m".to_string(),
            work_dir: "/content/mi_llm_300m".to_string(),
            creator_name: "Valentino".to_string(),
            target_steps: 5000,
            dataset_sha256: None,
            seed: 42,
        };
        let handoff = backend.prepare_run(&req, &store).unwrap();
        assert_eq!(handoff.preset, "300m");
        assert_eq!(handoff.estimated_params, 303_353_856);
        assert!(handoff.colab_url.starts_with("https://colab.research.google.com/"));
        assert!(!handoff.colab_url.contains("colab.exe"));
        assert_eq!(handoff.recipe, "training_scripts/47_pipeline_300m_a100_es.py");

        let status = backend.check_status(&handoff.run_id, &store).unwrap();
        assert_eq!(status.event_count, 1);
        assert_eq!(status.last_event_type.as_deref(), Some("handoff_prepared"));
    }

    #[test]
    fn colab_handoff_rejects_unknown_preset() {
        let dir = tempdir().unwrap();
        let store = RunStore::new(dir.path().join("runs"));
        let backend = ColabHandoffBackend::new();
        let req = TrainingRunRequest {
            preset: "999b".to_string(),
            work_dir: String::new(),
            creator_name: "Valentino".to_string(),
            target_steps: 100,
            dataset_sha256: None,
            seed: 42,
        };
        assert!(backend.prepare_run(&req, &store).is_err());
    }
}
