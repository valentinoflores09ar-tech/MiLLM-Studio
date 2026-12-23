use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use millm_studio_core::auth::{generate_api_key, load_key_store, save_key_store};
use millm_studio_core::engine::{AutoBackend, EchoTestBackend, InferenceBackend};
use millm_studio_core::merger::{merge_safetensors_streaming, MergeConfig, MergeMethod, OutDtype};
use millm_studio_core::models::{scan_models_dir, sha256_file_hex};
use millm_studio_core::native_engine::{format_chat_prompt, NativeModel};
use millm_studio_core::sampler::SamplingParams;
use millm_studio_core::server::{serve_http, AppState};

#[derive(Parser, Debug)]
#[command(
    name = "millm",
    version,
    about = "MiLLM-Studio v2.0 (Rust): API OpenAI, Web UI embebida y BTM Streaming Merger"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Inicia el servidor HTTP OpenAI-compatible y la Web UI embebida (default 127.0.0.1:7860)
    Serve {
        #[arg(long, default_value = "./modelos")]
        models_dir: PathBuf,
        #[arg(long, default_value = "./out/metrics.jsonl")]
        metrics: PathBuf,
        #[arg(long, default_value = "./.millm_keys.json")]
        keys_file: PathBuf,
        #[arg(long, default_value_t = 7860)]
        port: u16,
        #[arg(long)]
        allow_lan: bool,
        #[arg(long)]
        require_auth: bool,
        #[arg(long)]
        preview_only: bool,
    },
    /// Fusiona checkpoints .safetensors en streaming tensor-a-tensor (< 200 MB RAM)
    Merge {
        #[arg(long)]
        base: Option<PathBuf>,
        #[arg(long, required = true, num_args = 1..)]
        branches: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "ties")]
        method: String,
        #[arg(long, num_args = 0..)]
        weights: Vec<f32>,
        #[arg(long, default_value_t = 0.5)]
        density: f32,
        #[arg(long, default_value_t = 0.2)]
        drop_rate: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "f16")]
        dtype: String,
    },
    /// Lista modelos .gguf y .safetensors con presupuesto estimado para PCs de 4 GB
    Models {
        #[arg(long, default_value = "./modelos")]
        models_dir: PathBuf,
    },
    /// Genera una nueva API Key local (millm_sk_...) guardando unicamente su SHA-256
    Keygen {
        #[arg(long, default_value = "./.millm_keys.json")]
        keys_file: PathBuf,
        #[arg(long, default_value = "vscode")]
        label: String,
    },
    /// Calcula el SHA-256 de un archivo local sin cargarlo en RAM
    VerifySha256 {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        expected: Option<String>,
    },
    /// Genera texto con el motor nativo Rust (GGUF MiLLM-ES, sin llama.cpp ni Python)
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 1.15)]
        repeat_penalty: f32,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        xray: bool,
        /// Envia el prompt tal cual (sin plantilla de chat <|user|>/<|assistant|>)
        #[arg(long)]
        raw_prompt: bool,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Serve {
            models_dir,
            metrics,
            keys_file,
            port,
            allow_lan,
            require_auth,
            preview_only,
        } => {
            std::fs::create_dir_all(&models_dir)?;
            let backend: Arc<dyn InferenceBackend> = if preview_only {
                Arc::new(EchoTestBackend)
            } else {
                Arc::new(AutoBackend::new(false))
            };
            let state = AppState::new(
                models_dir,
                metrics,
                keys_file,
                allow_lan,
                require_auth,
                backend,
            )?;
            let host = if allow_lan { "0.0.0.0" } else { "127.0.0.1" };
            let addr = format!("{host}:{port}");
            serve_http(&addr, state).await?;
        }
        Commands::Merge {
            base,
            branches,
            out,
            method,
            weights,
            density,
            drop_rate,
            seed,
            dtype,
        } => {
            let parsed_method = MergeMethod::from_str_name(&method)?;
            let out_dtype = match dtype.to_ascii_lowercase().as_str() {
                "f32" | "fp32" => OutDtype::F32,
                _ => OutDtype::F16,
            };
            let cfg = MergeConfig {
                method: parsed_method,
                weights,
                density,
                drop_rate,
                seed,
                out_dtype,
            };
            let refs: Vec<&std::path::Path> = branches.iter().map(|p| p.as_path()).collect();
            let rep = merge_safetensors_streaming(base.as_deref(), &refs, &out, &cfg)?;
            println!(
                "OK merge streaming: {} tensores ({} elems) -> {} ({:.2} MB max tensor RAM, {} bytes)",
                rep.tensors_merged,
                rep.total_elements,
                rep.out_path,
                rep.peak_tensor_mb,
                rep.bytes_written
            );
        }
        Commands::Models { models_dir } => {
            let entries = scan_models_dir(&models_dir)?;
            if entries.is_empty() {
                println!(
                    "No se encontraron archivos .gguf o .safetensors en {}",
                    models_dir.display()
                );
            } else {
                for m in entries {
                    println!(
                        "{} | {} | {:.1} MB | est RAM {:.1} MB | 4GB={} | {}",
                        m.name,
                        m.quantization,
                        m.size_mb,
                        m.est_ram_mb_4gb,
                        m.fits_4gb_pc,
                        m.recommended_for_4gb
                    );
                }
            }
        }
        Commands::Keygen { keys_file, label } => {
            let mut store = load_key_store(&keys_file)?;
            let gen = generate_api_key(&label);
            store.keys.push(gen.record.clone());
            save_key_store(&keys_file, &store)?;
            println!("API Key creada (id={}):", gen.record.id);
            println!("{}", gen.plaintext_once);
            println!(
                "Guardado unicamente el hash SHA-256 en {}",
                keys_file.display()
            );
        }
        Commands::VerifySha256 { file, expected } => {
            let actual = sha256_file_hex(&file)?;
            println!("SHA256({}) = {}", file.display(), actual);
            if let Some(exp) = expected {
                if !actual.eq_ignore_ascii_case(exp.trim()) {
                    return Err(
                        format!("Mismatch SHA256: esperado {}, obtenido {}", exp, actual).into(),
                    );
                }
                println!("Verificacion SHA-256 OK.");
            }
        }
        Commands::Generate {
            model,
            prompt,
            max_tokens,
            temperature,
            top_p,
            repeat_penalty,
            seed,
            xray,
            raw_prompt,
        } => {
            let native = NativeModel::load(&model)?;
            let formatted = if raw_prompt {
                prompt
            } else {
                format_chat_prompt(&prompt)
            };
            let params = SamplingParams {
                max_tokens,
                temperature,
                top_p,
                repeat_penalty,
                seed,
                trace_top_k: 5,
            };
            let out = native.generate(&formatted, &params, xray)?;
            println!("{}", out.text);
            let cfg = native.config();
            eprintln!(
                "[rust-native-gguf] arch={} name={} vocab={} ctx={} layers={} prompt_tokens={} completion_tokens={} elapsed_ms={} tok_per_sec={:.2}",
                cfg.architecture,
                cfg.name,
                cfg.vocab_size,
                cfg.context_length,
                cfg.block_count,
                out.prompt_tokens,
                out.generated_ids.len(),
                out.elapsed_ms,
                out.tok_per_sec
            );
            if xray {
                for tr in &out.xray {
                    let top: Vec<String> = tr
                        .top_k
                        .iter()
                        .map(|c| format!("{:?}:{:.3}", c.token, c.prob))
                        .collect();
                    eprintln!(
                        "xray token={:?} prob={:.4} entropy={:.3} top=[{}]",
                        tr.token,
                        tr.prob,
                        tr.entropy,
                        top.join(", ")
                    );
                }
            }
        }
    }

    Ok(())
}
