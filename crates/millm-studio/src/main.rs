#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use millm_studio_core::auth::{generate_api_key, load_key_store, save_key_store};
use millm_studio_core::engine::{AutoBackend, EchoTestBackend, InferenceBackend};
use millm_studio_core::merger::{merge_safetensors_streaming, MergeConfig, MergeMethod, OutDtype};
use millm_studio_core::models::{scan_models_dir, sha256_file_hex};
use millm_studio_core::native_engine::{format_chat_prompt, NativeModel};
use millm_studio_core::sampler::SamplingParams;
use millm_studio_core::server::{bind_and_serve_local, serve_http, AppState};
use millm_studio_core::steering::{apply_directional_ablation_streaming, StreamingSteerConfig};
use tao::dpi::{LogicalPosition, LogicalSize};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::window::WindowBuilder;
use wry::{WebContext, WebViewBuilder};

#[derive(Parser, Debug)]
#[command(
    name = "millm",
    version,
    about = "MiLLM-Studio v2.0 (Rust): App de escritorio nativa, API OpenAI y BTM Streaming Merger"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Abre la ventana nativa de escritorio (modo predeterminado al hacer doble clic)
    Desktop {
        #[arg(long)]
        models_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 7860)]
        port: u16,
    },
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
    /// Aplica abliteracion / steering direccional en streaming (< 200 MB RAM, 100% MIT)
    Steer {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        directions: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "abliterate")]
        preset: String,
        #[arg(long, default_value_t = 1.0)]
        alpha: f32,
        #[arg(long, default_value_t = 0.15)]
        layer_start: f32,
        #[arg(long, default_value_t = 0.92)]
        layer_end: f32,
        #[arg(long, default_value = "f16")]
        dtype: String,
    },
}

#[cfg(windows)]
fn attach_parent_console_if_cli() {
    if std::env::args_os().len() > 1 {
        extern "system" {
            fn AttachConsole(dw_process_id: u32) -> i32;
        }
        const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
        // SAFETY: AttachConsole takes a constant sentinel DWORD and is safe to invoke once at startup.
        unsafe {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn resolve_desktop_data_dir() -> PathBuf {
    if let Some(dirs) = directories::ProjectDirs::from("dev", "MiLLM", "MiLLM-Studio") {
        return dirs.data_local_dir().to_path_buf();
    }
    PathBuf::from(".millm-studio-data")
}

fn has_local_models(dir: &std::path::Path) -> bool {
    std::fs::read_dir(dir)
        .ok()
        .map(|entries| {
            entries.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "gguf" | "safetensors"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

fn find_existing_scratch_models_dir() -> Option<PathBuf> {
    if let Ok(raw_env) = std::env::var("MILLM_MODEL_DIRS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for part in raw_env.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
            let candidate = PathBuf::from(part);
            if has_local_models(&candidate) {
                return Some(candidate);
            }
        }
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let scratch = PathBuf::from(home)
        .join(".gemini")
        .join("antigravity")
        .join("scratch");
    for sub in [
        "mi-llm-es-v2-chat",
        "mi-llm-pro-88m",
        "mi-llm-pro-53m",
        "mi-llm-desde-cero",
    ] {
        let dir = scratch.join(sub);
        if has_local_models(&dir) {
            return Some(dir);
        }
    }
    None
}

fn run_desktop(models_dir_opt: Option<PathBuf>, preferred_port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let data_dir = resolve_desktop_data_dir();
    std::fs::create_dir_all(&data_dir)?;

    let local_models = PathBuf::from("./modelos");
    let appdata_models = data_dir.join("modelos");
    let exe_models = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("modelos")))
        .filter(|p| has_local_models(p));
    let models_dir = if let Some(explicit) = models_dir_opt {
        explicit
    } else if has_local_models(&local_models) {
        local_models
    } else if let Some(em) = exe_models {
        em
    } else if has_local_models(&appdata_models) {
        appdata_models
    } else if let Some(scratch_dir) = find_existing_scratch_models_dir() {
        scratch_dir
    } else {
        appdata_models
    };
    std::fs::create_dir_all(&models_dir)?;

    let metrics_path = data_dir.join("out").join("metrics.jsonl");
    let keys_path = data_dir.join(".millm_keys.json");
    let webview_dir = data_dir.join("webview");

    let backend: Arc<dyn InferenceBackend> = Arc::new(AutoBackend::new(false));
    let state = AppState::new(models_dir, metrics_path, keys_path, false, false, backend)?;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let (local_addr, server_handle) =
        runtime.block_on(bind_and_serve_local(preferred_port, state))?;
    let url = format!("http://{local_addr}");

    let event_loop = EventLoop::new();
    let monitor_opt = event_loop
        .primary_monitor()
        .or_else(|| event_loop.available_monitors().next());

    let mut win_builder = WindowBuilder::new()
        .with_title("MiLLM Studio")
        .with_min_inner_size(LogicalSize::new(820.0, 520.0));

    if let Some(mon) = monitor_opt {
        let scale = mon.scale_factor();
        let mon_size = mon.size().to_logical::<f64>(scale);
        let mon_pos = mon.position().to_logical::<f64>(scale);
        // Reservar margen real para barra de tareas (~48 px) y decoracion de ventana (~44 px)
        // de modo que la caja inferior del chat nunca quede tapada en monitores 1600x900 o 1366x768.
        let safe_max_w = (mon_size.width - 72.0).max(820.0);
        let safe_max_h = (mon_size.height - 128.0).max(520.0);
        let target_w = 1220.0_f64.min(safe_max_w);
        let target_h = 740.0_f64.min(safe_max_h);
        let usable_h = (mon_size.height - 48.0).max(target_h + 36.0);
        let pos_x = mon_pos.x + ((mon_size.width - target_w) / 2.0).max(12.0);
        let pos_y = mon_pos.y + ((usable_h - target_h - 36.0) / 2.0).max(12.0);
        win_builder = win_builder
            .with_inner_size(LogicalSize::new(target_w, target_h))
            .with_position(LogicalPosition::new(pos_x, pos_y));
    } else {
        win_builder = win_builder.with_inner_size(LogicalSize::new(1180.0, 700.0));
    }

    let window = win_builder.build(&event_loop)?;

    let mut web_ctx = WebContext::new(Some(webview_dir));
    let builder = WebViewBuilder::with_web_context(&mut web_ctx)
        .with_url(&url)
        .with_background_color((11, 14, 20, 255))
        .with_clipboard(true)
        .with_devtools(cfg!(debug_assertions));

    #[cfg(target_os = "linux")]
    let webview = {
        use tao::platform::unix::WindowExtUnix;
        use wry::WebViewBuilderExtUnix;
        let vbox = window
            .default_vbox()
            .ok_or("la ventana GTK no expone default_vbox")?;
        builder.build_gtk(vbox)?
    };
    #[cfg(not(target_os = "linux"))]
    let webview = builder.build(&window)?;

    let mut server_handle = Some(server_handle);
    let mut runtime = Some(runtime);

    event_loop.run(move |event, _, control_flow| {
        let _ = (&window, &webview, &web_ctx);
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            if let Some(handle) = server_handle.take() {
                handle.abort();
            }
            if let Some(rt) = runtime.take() {
                rt.shutdown_background();
            }
            *control_flow = ControlFlow::Exit;
        }
    });
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(windows)]
    attach_parent_console_if_cli();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let command = match cli.command {
        None => return run_desktop(None, 7860),
        Some(Commands::Desktop { models_dir, port }) => return run_desktop(models_dir, port),
        Some(cmd) => cmd,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(run_cli(command))
}

async fn run_cli(command: Commands) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        Commands::Desktop { .. } => unreachable!("handled before Tokio runtime"),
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
        Commands::Steer {
            model,
            directions,
            out,
            preset,
            alpha,
            layer_start,
            layer_end,
            dtype,
        } => {
            let out_dtype = match dtype.to_ascii_lowercase().as_str() {
                "f32" | "fp32" => OutDtype::F32,
                _ => OutDtype::F16,
            };
            let cfg = StreamingSteerConfig {
                preset,
                alpha,
                layer_start_ratio: layer_start,
                layer_end_ratio: layer_end,
                out_dtype,
            };
            let rep = apply_directional_ablation_streaming(&model, &directions, &out, &cfg)?;
            println!(
                "OK steering ARA ({}, alpha={:.2}, rank={}): {}/{} tensores modificados -> {} ({:.2} MB max tensor RAM)",
                rep.preset,
                rep.alpha,
                rep.rank_per_layer,
                rep.tensors_modified,
                rep.tensors_total,
                rep.out_path,
                rep.peak_tensor_mb
            );
        }
    }

    Ok(())
}
