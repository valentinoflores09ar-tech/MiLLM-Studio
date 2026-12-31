//! Hub exclusivo de **Entrenar y Crear Modelos** para `millm.exe`.
//!
//! Permite:
//! 1. Crear un modelo nuevo desde cero (`53m` a `300m`) describiendo en lenguaje natural
//!    que especialidad queres entrenar.
//! 2. Partir de un modelo local o de Hugging Face (ej. `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen3-4B`
//!    o un checkpoint `MiLLM` local) y **expandirlo / especializarlo** sumando parametros
//!    reales mediante:
//!    - `block_expansion` (estilo *Llama-Pro*: inserta capas nuevas inicializadas en cero
//!      en `o_proj`/`down_proj` para sumar millones o billones de parametros sin olvidar
//!      la base).
//!    - `moe_upcycling` (convierte bloques densos en `SparseMoE` de expertos especializados).
//!    - `lora_specialist` (adaptadores LoRA/QLoRA de dominio fusionables).
//! 3. Elegir destino de computo: **Google Colab GPU** (1 clic con celda y `run.json` listos)
//!    o **Mi GPU / PC local** (validando RAM real para nunca congelar una PC de 4 GB).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

use crate::compute::{ComputeBackend, OFFICIAL_COLAB_NOTEBOOK_URL, TrainingRunRequest};
use crate::copilot::tools::{detect_hardware, HardwareProfile};
use crate::models::{scan_models_dir, ModelFileEntry};
use crate::runs::{RunEvent, RunManifest, RunStore};

#[derive(Debug, Error)]
pub enum TrainerHubError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("Proteccion de RAM/Hardware: {0}")]
    HardwareGuard(String),
    #[error("Error de E/S preparando entrenamiento: {0}")]
    Io(#[from] std::io::Error),
    #[error("Error preparando corrida: {0}")]
    Compute(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainOrigin {
    FromScratch,
    FromExisting,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpansionStrategy {
    None,
    BlockExpansion,
    MoeUpcycling,
    LoraSpecialist,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeTarget {
    ColabGpu,
    LocalDevice,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreateTrainingJobRequest {
    pub project_name: String,
    /// Descripcion en lenguaje natural de lo que el usuario quiere que aprenda el modelo.
    pub goal_prompt: String,
    pub origin: TrainOrigin,
    /// Para `from_scratch`: `53m`, `88m`, `120m`, `150m`, `250m`, `300m`.
    #[serde(default = "default_preset")]
    pub scratch_preset: String,
    /// Para `from_existing`: nombre de archivo local o repo Hugging Face (ej. `Qwen/Qwen2.5-1.5B-Instruct`).
    #[serde(default)]
    pub base_model: String,
    #[serde(default = "default_expansion")]
    pub expansion: ExpansionStrategy,
    /// Cantidad objetivo de parametros nuevos a sumar (en millones, ej. `250` o `2000` para +2B).
    #[serde(default = "default_added_millions")]
    pub added_params_millions: u64,
    /// Cantidad de expertos cuando se elige `moe_upcycling` (ej. 4 u 8).
    #[serde(default = "default_experts")]
    pub num_experts: usize,
    pub compute_target: ComputeTarget,
    #[serde(default = "default_steps")]
    pub target_steps: u64,
    /// Notas, pares Q&A o corpus corto pegado directamente en el panel (opcional).
    #[serde(default)]
    pub inline_corpus: String,
    #[serde(default)]
    pub allow_local_override: bool,
}

fn default_preset() -> String {
    "88m".to_string()
}
fn default_expansion() -> ExpansionStrategy {
    ExpansionStrategy::BlockExpansion
}
fn default_added_millions() -> u64 {
    250
}
fn default_experts() -> usize {
    4
}
fn default_steps() -> u64 {
    1500
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainerOverview {
    pub hardware: HardwareProfile,
    pub local_python_detected: bool,
    pub local_torch_cuda_detected: bool,
    pub local_models: Vec<ModelFileEntry>,
    pub recent_runs: Vec<RunManifest>,
    pub domain_templates: Vec<DomainTemplate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DomainTemplate {
    pub id: String,
    pub title: String,
    pub prompt_example: String,
    pub recommended_base: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CreatedTrainingJob {
    pub run_id: String,
    pub status: String,
    pub origin: TrainOrigin,
    pub compute_target: ComputeTarget,
    pub detected_domain: String,
    pub base_summary: String,
    pub estimated_total_params_millions: u64,
    pub added_params_millions: u64,
    pub recommended_gpu: String,
    pub colab_url: String,
    pub manifest_path: String,
    pub dataset_path: Option<String>,
    pub local_command: String,
    pub colab_cell_code: String,
    pub local_started: bool,
    pub local_note: String,
}

pub fn list_domain_templates() -> Vec<DomainTemplate> {
    vec![
        DomainTemplate {
            id: "cybersec_defensive".to_string(),
            title: "Ciberseguridad Defensiva y Auditoria".to_string(),
            prompt_example: "Especialista en auditoria de codigo seguro, OWASP, hardening Linux/Windows, analisis de logs y deteccion de vulnerabilidades defensivas.".to_string(),
            recommended_base: "Qwen/Qwen2.5-Coder-1.5B-Instruct (+500M a +2B Block Expansion)".to_string(),
        },
        DomainTemplate {
            id: "code_rust_python".to_string(),
            title: "Programacion Rust, Python y Sistemas".to_string(),
            prompt_example: "Ingeniero experto en Rust seguro sin unwrap, Python cientifico, algoritmos y depuracion paso a paso en espanol.".to_string(),
            recommended_base: "MiLLM-ES 150M/300M o Qwen/Qwen2.5-Coder-3B".to_string(),
        },
        DomainTemplate {
            id: "reasoning_math".to_string(),
            title: "Razonamiento <think> y Matematica".to_string(),
            prompt_example: "Modelo con cadena de pensamiento <think> verificable para logica, algebra y resolucion estructurada de problemas.".to_string(),
            recommended_base: "MiLLM-ES 88M / 150M / 300M".to_string(),
        },
        DomainTemplate {
            id: "assistant_es".to_string(),
            title: "Asistente Conversacional en Espanol".to_string(),
            prompt_example: "Asistente claro, directo, sin muletillas ni relleno, adaptado a espanol rioplatense y neutro.".to_string(),
            recommended_base: "Desde cero 88M (ideal 4 GB RAM) o 300M v3".to_string(),
        },
    ]
}

const OVERVIEW_CACHE_TTL: Duration = Duration::from_secs(30);

struct CachedTrainerOverview {
    models_dir: PathBuf,
    runs_root: PathBuf,
    fetched_at: Instant,
    overview: TrainerOverview,
}

fn overview_cache() -> &'static RwLock<Option<CachedTrainerOverview>> {
    static CACHE: OnceLock<RwLock<Option<CachedTrainerOverview>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(None))
}

fn cached_overview_if_fresh(models_dir: &Path, runs_root: &Path) -> Option<TrainerOverview> {
    let guard = overview_cache().read().unwrap_or_else(|e| e.into_inner());
    let entry = guard.as_ref()?;
    if entry.models_dir == models_dir
        && entry.runs_root == runs_root
        && entry.fetched_at.elapsed() < OVERVIEW_CACHE_TTL
    {
        return Some(entry.overview.clone());
    }
    None
}

/// Limpia la cache TTL del overview (por ejemplo tras crear una corrida nueva).
pub fn invalidate_trainer_overview_cache() {
    let mut guard = overview_cache().write().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

pub fn build_trainer_overview(models_dir: &Path, runs: &RunStore) -> TrainerOverview {
    if let Some(cached) = cached_overview_if_fresh(models_dir, runs.root()) {
        return cached;
    }
    let hardware = detect_hardware();
    let local_models = scan_models_dir(models_dir).unwrap_or_default();
    let recent_runs = list_recent_runs(runs, 12);
    let (py_ok, cuda_ok) = probe_local_python_env();
    let overview = TrainerOverview {
        hardware,
        local_python_detected: py_ok,
        local_torch_cuda_detected: cuda_ok,
        local_models,
        recent_runs,
        domain_templates: list_domain_templates(),
    };
    let mut guard = overview_cache().write().unwrap_or_else(|e| e.into_inner());
    *guard = Some(CachedTrainerOverview {
        models_dir: models_dir.to_path_buf(),
        runs_root: runs.root().to_path_buf(),
        fetched_at: Instant::now(),
        overview: overview.clone(),
    });
    overview
}

/// Version async con cache TTL de `30 s`: evita lanzar `spawn_blocking` ni el
/// subproceso `python` en refrescos sucesivos de la UI.
pub async fn build_trainer_overview_async(
    models_dir: PathBuf,
    runs: Arc<RunStore>,
) -> Result<TrainerOverview, tokio::task::JoinError> {
    if let Some(cached) = cached_overview_if_fresh(&models_dir, runs.root()) {
        return Ok(cached);
    }
    tokio::task::spawn_blocking(move || build_trainer_overview(&models_dir, &runs)).await
}

fn probe_local_python_env() -> (bool, bool) {
    let out = Command::new("python")
        .args([
            "-B",
            "-c",
            "import importlib.util as u; t = u.find_spec('torch') is not None; c = False\nif t:\n import torch; c = bool(torch.cuda.is_available())\nprint(f'PY_OK|{int(t)}|{int(c)}')",
        ])
        .output();
    let Ok(res) = out else {
        return (false, false);
    };
    if !res.status.success() {
        return (false, false);
    }
    let txt = String::from_utf8_lossy(&res.stdout);
    let has_py = txt.contains("PY_OK|");
    let has_cuda = txt.trim().ends_with("|1");
    (has_py, has_cuda)
}

fn list_recent_runs(runs: &RunStore, max_items: usize) -> Vec<RunManifest> {
    let root = runs.root();
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(run_id) = name.to_str() else {
            continue;
        };
        if let Ok(m) = runs.load_manifest(run_id) {
            out.push(m);
        }
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.created_unix));
    out.truncate(max_items);
    out
}

pub fn infer_domain_slug(goal_prompt: &str) -> &'static str {
    let low = goal_prompt.to_ascii_lowercase();
    if low.contains("cyber")
        || low.contains("ciber")
        || low.contains("seguridad")
        || low.contains("owasp")
        || low.contains("auditor")
    {
        "ciberseguridad_defensiva"
    } else if low.contains("rust")
        || low.contains("python")
        || low.contains("codigo")
        || low.contains("program")
    {
        "programacion_sistemas"
    } else if low.contains("matem")
        || low.contains("razon")
        || low.contains("logica")
        || low.contains("think")
    {
        "razonamiento_verificable"
    } else {
        "especialista_espanol"
    }
}

fn estimate_base_params_millions(origin: TrainOrigin, scratch_preset: &str, base_model: &str) -> u64 {
    match origin {
        TrainOrigin::FromScratch => match scratch_preset.trim().to_ascii_lowercase().as_str() {
            "53m" => 54,
            "88m" => 86,
            "120m" => 123,
            "150m" => 149,
            "250m" => 247,
            "300m" => 303,
            "500m" => 501,
            _ => 86,
        },
        TrainOrigin::FromExisting => {
            let low = base_model.to_ascii_lowercase();
            if low.contains("14b") {
                14_000
            } else if low.contains("8b") {
                8_000
            } else if low.contains("7b") {
                7_000
            } else if low.contains("4b") {
                4_000
            } else if low.contains("3b") {
                3_000
            } else if low.contains("1.5b") || low.contains("1_5b") {
                1_500
            } else if low.contains("0.5b") || low.contains("500m") {
                500
            } else if low.contains("300m") {
                303
            } else if low.contains("150m") {
                149
            } else {
                1_000
            }
        }
    }
}

pub fn create_training_job(
    req: &CreateTrainingJobRequest,
    work_dir: &Path,
    runs: &RunStore,
    compute: &dyn ComputeBackend,
    user_email: &str,
) -> Result<CreatedTrainingJob, TrainerHubError> {
    let clean_name: String = req
        .project_name
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_' || *c == ' ')
        .take(64)
        .collect();
    if clean_name.trim().is_empty() {
        return Err(TrainerHubError::InvalidInput(
            "Ponele un nombre a tu modelo o proyecto (ej. 'MiQwen-CyberDef-3B').".to_string(),
        ));
    }
    let goal = req.goal_prompt.trim();
    if goal.len() < 8 {
        return Err(TrainerHubError::InvalidInput(
            "Describi en una oracion que queres que aprenda o haga tu modelo.".to_string(),
        ));
    }
    if req.target_steps == 0 || req.target_steps > 500_000 {
        return Err(TrainerHubError::InvalidInput(
            "Los pasos de entrenamiento deben estar entre 1 y 500000.".to_string(),
        ));
    }

    let domain = infer_domain_slug(goal);
    let base_m = estimate_base_params_millions(req.origin, &req.scratch_preset, &req.base_model);
    let added_m = match (req.origin, req.expansion) {
        (TrainOrigin::FromScratch, _) => 0,
        (TrainOrigin::FromExisting, ExpansionStrategy::None) => 0,
        (TrainOrigin::FromExisting, ExpansionStrategy::LoraSpecialist) => (base_m / 32).max(8),
        (TrainOrigin::FromExisting, ExpansionStrategy::BlockExpansion) => {
            req.added_params_millions.clamp(16, 16_000)
        }
        (TrainOrigin::FromExisting, ExpansionStrategy::MoeUpcycling) => {
            let extra_experts = req.num_experts.clamp(2, 16).saturating_sub(1) as u64;
            ((base_m * 2 / 3) * extra_experts).max(32)
        }
    };
    let total_m = base_m.saturating_add(added_m);

    // Verificar presupuesto de hardware si pidio correr en su propia PC/GPU
    let hw = detect_hardware();
    let (_, has_cuda) = probe_local_python_env();
    if req.compute_target == ComputeTarget::LocalDevice && !req.allow_local_override {
        let total_ram = hw.total_ram_mb.unwrap_or(4096);
        // Sin GPU CUDA dedicada, entrenar >150M parametros en una PC de 4 GB congela el sistema
        if !has_cuda && total_ram < 6144 && total_m > 160 {
            return Err(TrainerHubError::HardwareGuard(format!(
                "Tu modelo objetivo tendria ~{total_m}M parametros (~{:.1} GB en entrenamiento), pero esta PC tiene {:.1} GB de RAM sin GPU CUDA. Elegi 'Google Colab GPU' (gratis/nube) o un preset de 53M-88M para pruebas locales.",
                (total_m as f64 * 12.0) / 1024.0,
                total_ram as f64 / 1024.0
            )));
        }
    }

    let recommended_gpu = if total_m >= 2_500 {
        "A100 40/80 GB (bf16 + gradient_checkpointing + QLoRA/BlockFreeze)"
    } else if total_m >= 400 {
        "L4 24 GB o A100 40 GB (bf16)"
    } else {
        "T4 16 GB (Colab gratuito) o L4"
    };

    // Si escribio corpus inline o descripcion, guardar semilla SFT limpia en `work_dir/datasets/`
    let slug: String = clean_name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let datasets_dir = work_dir.join("datasets");
    fs::create_dir_all(&datasets_dir)?;
    let ds_path = datasets_dir.join(format!("{slug}_seed_sft.jsonl"));
    write_seed_dataset_jsonl(&ds_path, goal, domain, &req.inline_corpus)?;

    let (run_id, manifest_path, local_command, colab_cell_code, base_summary) = match req.origin {
        TrainOrigin::FromScratch => {
            let preset = req.scratch_preset.trim().to_ascii_lowercase();
            let handoff = compute
                .prepare_run(
                    &TrainingRunRequest {
                        preset: preset.clone(),
                        work_dir: format!("/content/mi_llm_{slug}"),
                        dataset_sha256: None,
                        target_steps: req.target_steps,
                        seed: 42,
                        creator_name: user_email.to_string(),
                    },
                    runs,
                )
                .map_err(|e| TrainerHubError::Compute(e.to_string()))?;

            let cmd = format!(
                "python -B training_scripts/48_expandir_y_especializar_modelo_es.py --mode scratch --preset {preset} --goal \"{}\" --steps {}",
                escape_quotes(goal),
                req.target_steps
            );
            let cell = format!(
                "# === Entrenar modelo propio desde cero ({preset}, ~{total_m}M params) ===\n\
                 # Objetivo: {goal}\n\
                 !git clone -q https://github.com/valentinoflores09ar-tech/MiLLM-Studio.git /content/MiLLM-Studio 2>/dev/null || true\n\
                 %cd /content/MiLLM-Studio\n\
                 !{cmd} --work_dir /content/mi_llm_{slug}\n"
            );
            (
                handoff.run_id,
                handoff.manifest_path,
                cmd,
                cell,
                format!("Nuevo desde cero ({preset}, ~{base_m}M params)"),
            )
        }
        TrainOrigin::FromExisting => {
            let base = req.base_model.trim();
            if base.is_empty() || base.contains("..") {
                return Err(TrainerHubError::InvalidInput(
                    "Elegi un modelo base local o escribe un ID de Hugging Face (ej. 'Qwen/Qwen2.5-1.5B-Instruct').".to_string(),
                ));
            }
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut rnd = [0u8; 3];
            OsRng.fill_bytes(&mut rnd);
            let run_id = format!("run_expand_{ts}_{:02x}{:02x}{:02x}", rnd[0], rnd[1], rnd[2]);

            let exp_flag = match req.expansion {
                ExpansionStrategy::BlockExpansion => "block_expansion",
                ExpansionStrategy::MoeUpcycling => "moe_upcycling",
                ExpansionStrategy::LoraSpecialist => "lora",
                ExpansionStrategy::None => "continual_sft",
            };
            let cmd = format!(
                "python -B -m millm_studio expand --base_model \"{}\" --strategy {exp_flag} --add_params_m {added_m} --num_experts {} --domain {domain} --goal \"{}\" --steps {} --out_dir \"out/{slug}\"",
                escape_quotes(base),
                req.num_experts.clamp(2, 16),
                escape_quotes(goal),
                req.target_steps
            );
            let cell = format!(
                "# === Expandir y especializar modelo base ({base} -> ~{total_m}M params) ===\n\
                 # Estrategia: {exp_flag} (+{added_m}M params nuevos) | Dominio: {domain}\n\
                 # Objetivo: {goal}\n\
                 !git clone -q https://github.com/valentinoflores09ar-tech/MiLLM-Studio.git /content/MiLLM-Studio 2>/dev/null || true\n\
                 %cd /content/MiLLM-Studio\n\
                 !{cmd}\n"
            );

            let manifest = RunManifest {
                run_id: run_id.clone(),
                created_unix: ts,
                preset: format!("expand_{exp_flag}_{total_m}m"),
                backend: match req.compute_target {
                    ComputeTarget::ColabGpu => "colab-handoff".to_string(),
                    ComputeTarget::LocalDevice => "local-device".to_string(),
                },
                status: "ready".to_string(),
                work_dir: format!("out/{slug}"),
                recipe: "training_scripts/48_expandir_y_especializar_modelo_es.py".to_string(),
                dataset_sha256: None,
                seed: 42,
                config: json!({
                    "project_name": clean_name,
                    "owner_email": user_email,
                    "base_model": base,
                    "expansion": exp_flag,
                    "base_params_m": base_m,
                    "added_params_m": added_m,
                    "estimated_total_params_m": total_m,
                    "domain": domain,
                    "goal_prompt": goal,
                    "target_steps": req.target_steps,
                    "recommended_gpu": recommended_gpu,
                }),
                artifacts: vec![ds_path.display().to_string()],
            };
            let mpath = runs
                .create_run(&manifest, &[])
                .map_err(TrainerHubError::Io)?;
            let ev = RunEvent::now(
                "expansion_job_created",
                format!(
                    "Proyecto '{}' preparado sobre '{}' (+{added_m}M params, total ~{total_m}M).",
                    clean_name, base
                ),
                json!({ "domain": domain, "strategy": exp_flag }),
            );
            let _ = runs.append_event(&run_id, &ev, &[]);

            (
                run_id,
                mpath.display().to_string(),
                cmd,
                cell,
                format!("{base} + {exp_flag} (+{added_m}M -> ~{total_m}M params)"),
            )
        }
    };

    let (local_started, local_note) = if req.compute_target == ComputeTarget::LocalDevice {
        let (py_ok, _) = probe_local_python_env();
        if py_ok {
            (
                false,
                "Manifiesto y dataset semilla listos en disco. Ejecuta el comando local o abrilo en Colab GPU.".to_string(),
            )
        } else {
            (
                false,
                "No se detecto Python/PyTorch con GPU en el PATH local; dejamos el paquete listo y el comando preparado.".to_string(),
            )
        }
    } else {
        (
            false,
            format!("Paquete listo para Google Colab ({recommended_gpu}). Hace clic en 'Abrir Google Colab' y pega la celda generada."),
        )
    };

    invalidate_trainer_overview_cache();
    Ok(CreatedTrainingJob {
        run_id,
        status: "ready".to_string(),
        origin: req.origin,
        compute_target: req.compute_target,
        detected_domain: domain.to_string(),
        base_summary,
        estimated_total_params_millions: total_m,
        added_params_millions: added_m,
        recommended_gpu: recommended_gpu.to_string(),
        colab_url: OFFICIAL_COLAB_NOTEBOOK_URL.to_string(),
        manifest_path,
        dataset_path: Some(ds_path.display().to_string()),
        local_command,
        colab_cell_code,
        local_started,
        local_note,
    })
}

fn escape_quotes(raw: &str) -> String {
    raw.replace('\\', " ")
        .replace('"', "'")
        .replace(['\r', '\n'], " ")
}

fn write_seed_dataset_jsonl(
    path: &Path,
    goal: &str,
    domain: &str,
    inline_corpus: &str,
) -> Result<(), std::io::Error> {
    let mut lines: Vec<String> = Vec::new();
    let sys = format!(
        "Sos un modelo especializado entrenado en MiLLM Studio. Dominio principal: {domain}. Objetivo: {goal}"
    );
    lines.push(
        json!({
            "system": sys,
            "user": "¿Cual es tu especialidad principal y como respondes?",
            "assistant": format!("Estoy especializado en {domain} ({goal}). Respondo en espanol claro, tecnico, verificable y sin relleno.")
        })
        .to_string(),
    );

    for raw_line in inline_corpus.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('{')
            && trimmed.ends_with('}')
            && serde_json::from_str::<serde_json::Value>(trimmed).is_ok()
        {
            lines.push(trimmed.to_string());
            continue;
        }
        if let Some((q, a)) = trimmed.split_once("->") {
            let qu = q.trim();
            let an = a.trim();
            if !qu.is_empty() && !an.is_empty() {
                lines.push(
                    json!({
                        "system": sys,
                        "user": qu,
                        "assistant": an,
                    })
                    .to_string(),
                );
                continue;
            }
        }
        lines.push(
            json!({
                "system": sys,
                "user": format!("Explica y aplica este concepto de {domain}:"),
                "assistant": trimmed,
            })
            .to_string(),
        );
    }

    fs::write(path, lines.join("\n") + "\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ColabHandoffBackend;
    use tempfile::tempdir;

    #[test]
    fn creates_qwen_block_expansion_job_with_2b_added_params_for_colab() {
        let dir = tempdir().unwrap();
        let runs = RunStore::new(dir.path().join("runs"));
        let compute = ColabHandoffBackend::new();

        let req = CreateTrainingJobRequest {
            project_name: "MiQwen CyberDef".to_string(),
            goal_prompt: "Especialista en ciberseguridad defensiva, OWASP y auditoria Rust".to_string(),
            origin: TrainOrigin::FromExisting,
            scratch_preset: "88m".to_string(),
            base_model: "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
            expansion: ExpansionStrategy::BlockExpansion,
            added_params_millions: 2000,
            num_experts: 4,
            compute_target: ComputeTarget::ColabGpu,
            target_steps: 2000,
            inline_corpus: "¿Como mitigar SQLi? -> Usa consultas parametrizadas y validacion estricta.".to_string(),
            allow_local_override: false,
        };

        let job = create_training_job(&req, dir.path(), &runs, &compute, "valen@example.com").unwrap();
        assert_eq!(job.detected_domain, "ciberseguridad_defensiva");
        assert_eq!(job.added_params_millions, 2000);
        assert_eq!(job.estimated_total_params_millions, 3500);
        assert!(job.colab_cell_code.contains("millm_studio expand"));
        assert!(Path::new(job.dataset_path.as_deref().unwrap()).is_file());
    }

    #[test]
    fn trainer_overview_cache_respects_ttl_and_invalidation() {
        let dir = tempdir().unwrap();
        let models_dir = dir.path().join("modelos");
        let runs_dir = dir.path().join("runs");
        fs::create_dir_all(&models_dir).unwrap();
        fs::create_dir_all(&runs_dir).unwrap();
        let runs = RunStore::new(runs_dir);

        invalidate_trainer_overview_cache();
        assert!(cached_overview_if_fresh(&models_dir, runs.root()).is_none());

        let sample = TrainerOverview {
            hardware: detect_hardware(),
            local_python_detected: true,
            local_torch_cuda_detected: false,
            local_models: Vec::new(),
            recent_runs: Vec::new(),
            domain_templates: list_domain_templates(),
        };
        {
            let mut guard = overview_cache().write().unwrap_or_else(|e| e.into_inner());
            *guard = Some(CachedTrainerOverview {
                models_dir: models_dir.clone(),
                runs_root: runs.root().to_path_buf(),
                fetched_at: Instant::now(),
                overview: sample.clone(),
            });
        }
        let hit = build_trainer_overview(&models_dir, &runs);
        assert_eq!(hit.local_python_detected, sample.local_python_detected);
        assert_eq!(hit.domain_templates.len(), sample.domain_templates.len());

        invalidate_trainer_overview_cache();
        assert!(cached_overview_if_fresh(&models_dir, runs.root()).is_none());
    }
}
