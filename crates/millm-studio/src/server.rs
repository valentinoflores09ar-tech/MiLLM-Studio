use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use async_stream::stream;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::auth::{
    generate_api_key, is_allowed_host, is_allowed_origin, load_key_store, resolve_model_path,
    resolve_output_path, save_key_store, verify_api_key, KeyStoreFile, StoredApiKey,
};
use crate::colab_sync::{load_metrics_jsonl, ColabSyncSummary};
use crate::engine::{
    run_split_compare_sequential, GenerateRequest, InferenceBackend, SplitCompareResult,
};
use crate::merger::{merge_safetensors_streaming, MergeConfig, MergeMethod, OutDtype};
use crate::models::{render_ollama_modelfile, scan_models_dir};

#[derive(RustEmbed)]
#[folder = "web/"]
struct EmbeddedAssets;

#[derive(Clone)]
pub struct AppState {
    pub models_dir: PathBuf,
    pub metrics_path: PathBuf,
    pub keys_path: PathBuf,
    pub allow_lan: bool,
    pub require_auth: bool,
    pub key_store: Arc<Mutex<KeyStoreFile>>,
    pub backend: Arc<dyn InferenceBackend>,
}

impl AppState {
    pub fn new(
        models_dir: PathBuf,
        metrics_path: PathBuf,
        keys_path: PathBuf,
        allow_lan: bool,
        require_auth: bool,
        backend: Arc<dyn InferenceBackend>,
    ) -> Result<Self, std::io::Error> {
        let store = load_key_store(&keys_path).map_err(std::io::Error::other)?;
        if allow_lan && store.keys.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "--allow-lan requiere al menos una API Key configurada (ejecuta `millm keygen`).",
            ));
        }
        Ok(Self {
            models_dir,
            metrics_path,
            keys_path,
            allow_lan,
            require_auth,
            key_store: Arc::new(Mutex::new(store)),
            backend,
        })
    }

    pub fn is_auth_enforced(&self) -> bool {
        if self.allow_lan || self.require_auth {
            return true;
        }
        let guard = self.key_store.lock().expect("key_store lock");
        !guard.keys.is_empty()
    }
}

fn json_error(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": code
            }
        })),
    )
        .into_response()
}

pub async fn host_and_origin_guard(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok());
    if !is_allowed_host(host, state.allow_lan) {
        return json_error(
            StatusCode::FORBIDDEN,
            "invalid_host",
            "Cabecera Host rechazada (solo localhost/127.0.0.1 por defecto).",
        );
    }

    let origin_header = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    if !is_allowed_origin(origin_header.as_deref(), state.allow_lan) {
        return json_error(
            StatusCode::FORBIDDEN,
            "invalid_origin",
            "Origen CORS bloqueado fuera de localhost.",
        );
    }

    let mut resp = if req.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };

    if let Some(orig) = origin_header {
        if let Ok(val) = HeaderValue::from_str(&orig) {
            let hdrs = resp.headers_mut();
            hdrs.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, val);
            hdrs.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("authorization, content-type"),
            );
            hdrs.insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, OPTIONS"),
            );
            hdrs.insert(header::VARY, HeaderValue::from_static("Origin"));
        }
    }
    resp
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    raw.strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .map(str::trim)
}

pub async fn bearer_auth_guard(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if !state.is_auth_enforced() {
        return next.run(req).await;
    }
    let Some(token) = extract_bearer_token(req.headers()) else {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "missing_api_key",
            "Falta Authorization: Bearer millm_sk_...",
        );
    };
    let ok = {
        let store = state.key_store.lock().expect("key_store lock");
        verify_api_key(&store, token)
    };
    if !ok {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "invalid_api_key",
            "API key invalida.",
        );
    }
    next.run(req).await
}

pub fn build_router(state: AppState) -> Router {
    let open_api = Router::new()
        .route("/health", get(health_handler))
        .route("/api/models", get(api_models_handler))
        .route("/api/colab-metrics", get(api_colab_metrics_handler))
        .route("/api/modelfile", post(api_modelfile_handler))
        .route(
            "/api/keys",
            get(api_list_keys_handler).post(api_create_key_handler),
        )
        .route("/api/merge", post(api_merge_handler))
        .route("/api/compare", post(api_compare_handler))
        .route("/", get(ui_index_handler))
        .route("/assets/*path", get(ui_asset_handler));

    let v1_protected = Router::new()
        .route("/v1/models", get(v1_models_handler))
        .route("/v1/chat/completions", post(v1_chat_completions_handler))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            bearer_auth_guard,
        ));

    Router::new()
        .merge(open_api)
        .merge(v1_protected)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            host_and_origin_guard,
        ))
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "backend": state.backend.backend_name(),
        "auth_enforced": state.is_auth_enforced(),
    }))
}

async fn ui_index_handler() -> Response {
    match EmbeddedAssets::get("index.html") {
        Some(file) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            file.data,
        )
            .into_response(),
        None => (StatusCode::NOT_FOUND, "UI index.html no embebido").into_response(),
    }
}

async fn ui_asset_handler(axum::extract::Path(path): axum::extract::Path<String>) -> Response {
    let clean = path.trim_start_matches('/');
    match EmbeddedAssets::get(clean) {
        Some(file) => {
            let mime = mime_guess::from_path(clean).first_or_octet_stream();
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, mime.as_ref())],
                file.data,
            )
                .into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn api_models_handler(State(state): State<AppState>) -> Response {
    match scan_models_dir(&state.models_dir) {
        Ok(models) => Json(json!({
            "models_dir": state.models_dir.display().to_string(),
            "models": models,
        }))
        .into_response(),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "scan_error",
            &e.to_string(),
        ),
    }
}

async fn v1_models_handler(State(state): State<AppState>) -> Response {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    match scan_models_dir(&state.models_dir) {
        Ok(models) => {
            let data: Vec<serde_json::Value> = if models.is_empty() {
                vec![json!({
                    "id": "millm-es-150m",
                    "object": "model",
                    "created": created,
                    "owned_by": "millm-studio"
                })]
            } else {
                models
                    .into_iter()
                    .map(|m| {
                        json!({
                            "id": m.id,
                            "object": "model",
                            "created": created,
                            "owned_by": "millm-studio"
                        })
                    })
                    .collect()
            };
            Json(json!({ "object": "list", "data": data })).into_response()
        }
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "scan_error",
            &e.to_string(),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatMessageIn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default = "default_model_name")]
    pub model: String,
    pub messages: Vec<ChatMessageIn>,
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub include_xray: bool,
}

fn default_model_name() -> String {
    "millm-es-150m".to_string()
}
fn default_temp() -> f32 {
    0.45
}
fn default_top_p() -> f32 {
    0.9
}
fn default_max_tokens() -> usize {
    160
}
fn default_repeat_penalty() -> f32 {
    1.15
}

fn last_user_prompt(messages: &[ChatMessageIn]) -> String {
    let mut parts = Vec::new();
    for m in messages {
        if !m.content.trim().is_empty() {
            parts.push(format!("<|{}|>\n{}", m.role.trim(), m.content.trim()));
        }
    }
    if parts.is_empty() {
        "Hola".to_string()
    } else if messages.len() == 1 {
        messages[0].content.trim().to_string()
    } else {
        parts.join("\n")
    }
}

fn resolve_target_model_or_fallback(
    models_dir: &Path,
    requested: &str,
) -> Result<PathBuf, Response> {
    match resolve_model_path(models_dir, requested) {
        Ok(p) => Ok(p),
        Err(_) => {
            if let Ok(entries) = scan_models_dir(models_dir) {
                if let Some(first) = entries.first() {
                    if let Ok(p) = resolve_model_path(models_dir, &first.name) {
                        return Ok(p);
                    }
                }
            }
            if requested.contains("..") || requested.contains('/') || requested.contains('\\') {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_model_path",
                    "Ruta de modelo no permitida fuera de models_dir.",
                ));
            }
            Ok(models_dir.join(requested))
        }
    }
}

async fn v1_chat_completions_handler(
    State(state): State<AppState>,
    Json(payload): Json<ChatCompletionRequest>,
) -> Response {
    if payload.messages.is_empty() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "empty_messages",
            "messages no puede estar vacio.",
        );
    }
    let model_path = match resolve_target_model_or_fallback(&state.models_dir, &payload.model) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let req = GenerateRequest {
        model_name: payload.model.clone(),
        model_path,
        prompt: last_user_prompt(&payload.messages),
        max_tokens: payload.max_tokens.clamp(1, 2048),
        temperature: payload.temperature.clamp(0.0, 2.0),
        top_p: payload.top_p.clamp(0.05, 1.0),
        repeat_penalty: payload.repeat_penalty.clamp(1.0, 2.0),
        include_xray: payload.include_xray,
    };

    let backend = state.backend.clone();
    let gen_res = tokio::task::spawn_blocking(move || backend.generate(&req)).await;
    let out = match gen_res {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference_error",
                &e.to_string(),
            )
        }
        Err(e) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                &e.to_string(),
            )
        }
    };

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if payload.stream {
        let model_id = out.model.clone();
        let tokens: Vec<String> = out
            .text
            .split_inclusive(' ')
            .map(|s| s.to_string())
            .collect();
        let s = stream! {
            for tok in tokens {
                let chunk = json!({
                    "id": format!("chatcmpl-millm-{created}"),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": tok },
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
            }
            let done_chunk = json!({
                "id": format!("chatcmpl-millm-{created}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            });
            yield Ok(Event::default().data(done_chunk.to_string()));
            yield Ok(Event::default().data("[DONE]"));
        };
        return Sse::new(s).into_response();
    }

    Json(json!({
        "id": format!("chatcmpl-millm-{created}"),
        "object": "chat.completion",
        "created": created,
        "model": out.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": out.text
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "total_tokens": out.prompt_tokens + out.completion_tokens
        },
        "millm_meta": {
            "backend": out.backend_used,
            "tok_per_sec": out.tok_per_sec,
            "xray": out.xray
        }
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct CreateKeyReq {
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Serialize)]
pub struct PublicKeyView {
    pub id: String,
    pub label: String,
    pub prefix: String,
    pub created_unix: u64,
}

impl From<&StoredApiKey> for PublicKeyView {
    fn from(k: &StoredApiKey) -> Self {
        Self {
            id: k.id.clone(),
            label: k.label.clone(),
            prefix: k.prefix.clone(),
            created_unix: k.created_unix,
        }
    }
}

async fn api_list_keys_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let guard = state.key_store.lock().expect("key_store lock");
    let views: Vec<PublicKeyView> = guard.keys.iter().map(PublicKeyView::from).collect();
    Json(json!({
        "auth_enforced": state.is_auth_enforced(),
        "keys": views
    }))
}

async fn api_create_key_handler(
    State(state): State<AppState>,
    Json(req): Json<CreateKeyReq>,
) -> Response {
    let gen = generate_api_key(&req.label);
    let mut guard = state.key_store.lock().expect("key_store lock");
    guard.keys.push(gen.record.clone());
    if let Err(e) = save_key_store(&state.keys_path, &guard) {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "save_key_error",
            &e.to_string(),
        );
    }
    Json(json!({
        "id": gen.record.id,
        "label": gen.record.label,
        "prefix": gen.record.prefix,
        "plaintext_once": gen.plaintext_once,
        "note": "Guarda esta API key ahora: en disco se almacena unicamente su hash SHA-256."
    }))
    .into_response()
}

async fn api_colab_metrics_handler(State(state): State<AppState>) -> Response {
    match load_metrics_jsonl(&state.metrics_path) {
        Ok(summary) => Json(summary).into_response(),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "metrics_error",
            &e.to_string(),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct ModelfileReq {
    pub filename: String,
    #[serde(default = "default_sys_prompt")]
    pub system_prompt: String,
    #[serde(default = "default_temp")]
    pub temperature: f32,
}

fn default_sys_prompt() -> String {
    "Sos MiLLM-ES, un asistente compacto entrenado desde cero en espanol y Python por Valentino."
        .to_string()
}

async fn api_modelfile_handler(
    State(state): State<AppState>,
    Json(req): Json<ModelfileReq>,
) -> Response {
    if let Err(e) = resolve_model_path(&state.models_dir, &req.filename) {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_model_path",
            &e.to_string(),
        );
    }
    let content = render_ollama_modelfile(&req.filename, &req.system_prompt, req.temperature);
    Json(json!({
        "filename": req.filename,
        "modelfile": content
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct MergeApiReq {
    #[serde(default)]
    pub base: Option<String>,
    pub branches: Vec<String>,
    pub out_name: String,
    #[serde(default = "default_merge_method")]
    pub method: String,
    #[serde(default)]
    pub weights: Vec<f32>,
    #[serde(default = "default_density")]
    pub density: f32,
    #[serde(default = "default_drop")]
    pub drop_rate: f32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_out_dtype")]
    pub out_dtype: String,
}

fn default_merge_method() -> String {
    "ties".to_string()
}
fn default_density() -> f32 {
    0.5
}
fn default_drop() -> f32 {
    0.2
}
fn default_seed() -> u64 {
    42
}
fn default_out_dtype() -> String {
    "f16".to_string()
}

async fn api_merge_handler(
    State(state): State<AppState>,
    Json(req): Json<MergeApiReq>,
) -> Response {
    let method = match MergeMethod::from_str_name(&req.method) {
        Ok(m) => m,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_method", &e.to_string()),
    };
    let out_dtype = match req.out_dtype.to_ascii_lowercase().as_str() {
        "f32" | "fp32" => OutDtype::F32,
        _ => OutDtype::F16,
    };
    let base_path = match &req.base {
        Some(b) if !b.trim().is_empty() => match resolve_model_path(&state.models_dir, b) {
            Ok(p) => Some(p),
            Err(e) => {
                return json_error(StatusCode::BAD_REQUEST, "invalid_base_path", &e.to_string())
            }
        },
        _ => None,
    };
    let mut branch_paths = Vec::with_capacity(req.branches.len());
    for br in &req.branches {
        match resolve_model_path(&state.models_dir, br) {
            Ok(p) => branch_paths.push(p),
            Err(e) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_branch_path",
                    &e.to_string(),
                )
            }
        }
    }
    let out_path = match resolve_output_path(&state.models_dir, &req.out_name) {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_out_path", &e.to_string()),
    };

    let cfg = MergeConfig {
        method,
        weights: req.weights,
        density: req.density,
        drop_rate: req.drop_rate,
        seed: req.seed,
        out_dtype,
    };

    let res = tokio::task::spawn_blocking(move || {
        let refs: Vec<&Path> = branch_paths.iter().map(|p| p.as_path()).collect();
        merge_safetensors_streaming(base_path.as_deref(), &refs, &out_path, &cfg)
    })
    .await;

    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => json_error(StatusCode::BAD_REQUEST, "merge_failed", &e.to_string()),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            &e.to_string(),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct CompareReq {
    pub model_a: String,
    pub model_b: String,
    pub prompt: String,
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
}

async fn api_compare_handler(
    State(state): State<AppState>,
    Json(req): Json<CompareReq>,
) -> Response {
    let path_a = match resolve_target_model_or_fallback(&state.models_dir, &req.model_a) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let path_b = match resolve_target_model_or_fallback(&state.models_dir, &req.model_b) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let ra = GenerateRequest {
        model_name: req.model_a,
        model_path: path_a,
        prompt: req.prompt.clone(),
        max_tokens: req.max_tokens.clamp(1, 1024),
        temperature: req.temperature.clamp(0.0, 2.0),
        top_p: 0.9,
        repeat_penalty: 1.15,
        include_xray: true,
    };
    let rb = GenerateRequest {
        model_name: req.model_b,
        model_path: path_b,
        ..ra.clone()
    };
    let backend = state.backend.clone();
    let res: Result<Result<SplitCompareResult, _>, _> =
        tokio::task::spawn_blocking(move || run_split_compare_sequential(backend, &ra, &rb)).await;
    match res {
        Ok(Ok(cmp)) => Json(cmp).into_response(),
        Ok(Err(e)) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "compare_error",
            &e.to_string(),
        ),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            &e.to_string(),
        ),
    }
}

pub async fn serve_http(addr: &str, state: AppState) -> Result<(), std::io::Error> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("MiLLM-Studio v2.0 Rust escuchando en http://{addr}");
    axum::serve(listener, build_router(state)).await
}

// Re-export ColabSyncSummary for external callers
pub type MetricsPayload = ColabSyncSummary;
