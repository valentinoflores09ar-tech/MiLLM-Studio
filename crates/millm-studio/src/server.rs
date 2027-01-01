use std::convert::Infallible;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use async_stream::stream;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response, Sse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::auth::{
    generate_api_key, is_allowed_host, is_allowed_origin, is_safe_single_filename, load_key_store,
    resolve_model_path, resolve_output_path, save_key_store, verify_api_key, KeyStoreFile,
    StoredApiKey,
};
use crate::colab_sync::{load_metrics_jsonl, ColabSyncSummary};
use crate::compute::{ColabHandoffBackend, ComputeBackend};
use crate::copilot::providers::{validate_endpoint_url_for_provider, LlmProvider};
use crate::copilot::tools::{detect_hardware, ToolContext};
use crate::copilot::{
    CopilotChatRequest, CopilotConfirmRequest, CopilotError, CopilotSecretSetRequest, CopilotState,
};
use crate::engine::{
    run_split_compare_sequential, GenerateRequest, InferenceBackend, SplitCompareResult,
};
use crate::firebase_auth::{
    EmailLoginRequest, EmailRegisterRequest, FirebaseAuthError, FirebaseAuthManager,
    IdTokenLoginRequest,
};
use crate::merger::{merge_safetensors_streaming, MergeConfig, MergeMethod, OutDtype};
use crate::models::{render_ollama_modelfile, scan_models_dir};
use crate::pairing::{PairingClaimRequest, PairingError, PairingManager};
use crate::runs::RunStore;
use crate::secrets::{validate_provider_name, OsSecretStore, SecretError, SecretStore, SecretValue};
use crate::steering::{
    apply_directional_ablation_streaming, build_colab_steering_plan, list_steering_presets,
    ColabSteeringPlanRequest, StreamingSteerConfig,
};
use crate::trainer_hub::{
    build_trainer_overview_async, create_training_job, CreateTrainingJobRequest, TrainerHubError,
};
use crate::update_check::{check_for_update, GITHUB_LATEST_RELEASE_URL};

#[derive(RustEmbed)]
#[folder = "web/"]
struct EmbeddedAssets;

#[derive(Clone)]
pub struct AppState {
    pub models_dir: PathBuf,
    pub metrics_path: PathBuf,
    pub keys_path: PathBuf,
    pub work_dir: PathBuf,
    pub allow_lan: bool,
    pub require_auth: bool,
    pub key_store: Arc<Mutex<KeyStoreFile>>,
    pub backend: Arc<dyn InferenceBackend>,
    /// URL de la API de GitHub Releases que consulta `GET /api/update-check`.
    pub update_check_url: String,
    pub copilot: Arc<CopilotState>,
    pub secrets: Arc<dyn SecretStore>,
    pub runs: Arc<RunStore>,
    pub pairing: Arc<PairingManager>,
    pub compute: Arc<dyn ComputeBackend>,
    pub firebase_auth: Arc<FirebaseAuthManager>,
    /// Rutas seleccionadas explícitamente por el usuario con el diálogo nativo (`rfd`).
    pub picked_paths: Arc<Mutex<std::collections::HashSet<PathBuf>>>,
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
        let work_dir = models_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let runs_dir = work_dir.join("runs");
        Ok(Self {
            models_dir,
            metrics_path,
            keys_path,
            work_dir,
            allow_lan,
            require_auth,
            key_store: Arc::new(Mutex::new(store)),
            backend,
            update_check_url: GITHUB_LATEST_RELEASE_URL.to_string(),
            copilot: Arc::new(CopilotState::new()),
            secrets: Arc::new(OsSecretStore::new()),
            runs: Arc::new(RunStore::new(runs_dir)),
            pairing: Arc::new(PairingManager::new()),
            compute: Arc::new(ColabHandoffBackend::new()),
            firebase_auth: Arc::new(FirebaseAuthManager::new()),
            picked_paths: Arc::new(Mutex::new(std::collections::HashSet::new())),
        })
    }

    pub fn resolve_input_model(&self, requested: &str) -> Result<PathBuf, crate::auth::AuthError> {
        match resolve_model_path(&self.models_dir, requested) {
            Ok(p) => Ok(p),
            Err(orig_err) => {
                let cand = Path::new(requested.trim());
                if cand.is_absolute() {
                    if let Ok(canon) = std::fs::canonicalize(cand) {
                        if self
                            .picked_paths
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .contains(&canon)
                        {
                            return Ok(canon);
                        }
                    }
                }
                Err(orig_err)
            }
        }
    }

    pub fn resolve_output_model(&self, requested: &str) -> Result<PathBuf, crate::auth::AuthError> {
        match resolve_output_path(&self.models_dir, requested) {
            Ok(p) => Ok(p),
            Err(orig_err) => {
                let cand = Path::new(requested.trim());
                if cand.is_absolute() {
                    let resolved = if cand.exists() {
                        std::fs::canonicalize(cand).ok()
                    } else if let (Some(parent), Some(fname)) = (cand.parent(), cand.file_name()) {
                        std::fs::canonicalize(parent).ok().map(|p| p.join(fname))
                    } else {
                        None
                    };
                    if let Some(r) = resolved {
                        if self
                            .picked_paths
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .contains(&r)
                        {
                            return Ok(r);
                        }
                    }
                }
                Err(orig_err)
            }
        }
    }

    /// Sobrescribe la URL del chequeo de actualizaciones (tests con servidor mock).
    pub fn with_update_check_url(mut self, url: impl Into<String>) -> Self {
        self.update_check_url = url.into();
        self
    }

    /// Sobrescribe el almacen de secretos (tests con `InMemorySecretStore`).
    pub fn with_secret_store(mut self, secrets: Arc<dyn SecretStore>) -> Self {
        self.secrets = secrets;
        self
    }

    /// Sobrescribe el estado del copiloto (tests con proveedor mock o limites custom).
    pub fn with_copilot_state(mut self, copilot: Arc<CopilotState>) -> Self {
        self.copilot = copilot;
        self
    }

    /// Inyecta un proveedor LLM falso para tests offline del copiloto.
    pub fn with_copilot_provider(mut self, provider: Arc<dyn LlmProvider>) -> Self {
        self.copilot = Arc::new(CopilotState::new().with_override_provider(provider));
        self
    }

    /// Sobrescribe el directorio `work_dir` permitido para datasets y corridas.
    pub fn with_work_dir(mut self, work_dir: PathBuf) -> Self {
        let runs_dir = work_dir.join("runs");
        self.work_dir = work_dir;
        self.runs = Arc::new(RunStore::new(runs_dir));
        self
    }

    /// Sobrescribe el gestor Firebase Auth (para tests offline con servidor mock).
    pub fn with_firebase_auth(mut self, firebase_auth: Arc<FirebaseAuthManager>) -> Self {
        self.firebase_auth = firebase_auth;
        self
    }

    pub fn is_auth_enforced(&self) -> bool {
        if self.allow_lan || self.require_auth {
            return true;
        }
        let guard = self.key_store.lock().unwrap_or_else(|e| e.into_inner());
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
                HeaderValue::from_static("authorization, content-type, x-pairing-token"),
            );
            hdrs.insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
            );
            hdrs.insert(header::VARY, HeaderValue::from_static("Origin"));
        }
    }
    resp
}

fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            if v6.is_loopback() {
                return true;
            }
            let o = v6.octets();
            o[..12] == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff] && o[12] == 127
        }
    }
}

fn is_loopback_peer(req: &Request<Body>) -> bool {
    match req.extensions().get::<ConnectInfo<SocketAddr>>() {
        Some(ConnectInfo(addr)) => is_loopback_ip(addr.ip()),
        // En tests unitarios con tower::ServiceExt::oneshot sin socket TCP real.
        None => true,
    }
}

/// Bloquea rutas sensibles (Copiloto BYOK, API keys y Pairing) fuera de loopback incluso con `--allow-lan`.
pub async fn loopback_only_guard(req: Request<Body>, next: Next) -> Response {
    if !is_loopback_peer(&req) {
        return json_error(
            StatusCode::FORBIDDEN,
            "loopback_only",
            "Copiloto, API keys y Pairing solo estan habilitados desde loopback real.",
        );
    }
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok());
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok());
    if !is_allowed_host(host, false) || !is_allowed_origin(origin, false) {
        return json_error(
            StatusCode::FORBIDDEN,
            "loopback_only",
            "Copiloto, API keys y Pairing solo estan habilitados en loopback (127.0.0.1 / localhost).",
        );
    }
    next.run(req).await
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    raw.strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .map(str::trim)
}

fn extract_pairing_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("x-pairing-token")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub async fn bearer_auth_guard(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if !state.is_auth_enforced() {
        return next.run(req).await;
    }
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok());
    let is_real_loopback = is_loopback_peer(&req) && is_allowed_host(host, false);
    if is_real_loopback {
        if let Some(pair_tok) = extract_pairing_token(req.headers()) {
            if state.pairing.verify_session(pair_tok) {
                return next.run(req).await;
            }
        }
    }
    let Some(token) = extract_bearer_token(req.headers()) else {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "missing_api_key",
            "Falta Authorization: Bearer millm_sk_...",
        );
    };
    if is_real_loopback && state.pairing.verify_session(token) {
        return next.run(req).await;
    }
    let ok = {
        let store = state.key_store.lock().unwrap_or_else(|e| e.into_inner());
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
        .route("/", get(ui_index_handler))
        .route("/favicon.ico", get(ui_favicon_handler))
        .route("/assets/*path", get(ui_asset_handler));

    let protected_api = Router::new()
        .route("/api/hardware", get(api_hardware_handler))
        .route("/api/models", get(api_models_handler))
        .route("/api/colab-metrics", get(api_colab_metrics_handler))
        .route("/api/update-check", get(api_update_check_handler))
        .route("/api/modelfile", post(api_modelfile_handler))
        .route("/api/merge", post(api_merge_handler))
        .route("/api/compare", post(api_compare_handler))
        .route("/api/steer/presets", get(api_steer_presets_handler))
        .route("/api/steer/plan", post(api_steer_plan_handler))
        .route("/api/steer/streaming", post(api_steer_streaming_handler))
        .route("/v1/models", get(v1_models_handler))
        .route("/v1/chat/completions", post(v1_chat_completions_handler))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            bearer_auth_guard,
        ));

    let loopback_admin_api = Router::new()
        .route(
            "/api/keys",
            get(api_list_keys_handler).post(api_create_key_handler),
        )
        .route("/api/models/open-dir", post(api_open_models_dir_handler))
        .route("/api/models/import", post(api_models_import_handler))
        .route("/api/dialog/open", post(api_dialog_open_handler))
        .route("/api/dialog/save", post(api_dialog_save_handler))
        .route("/api/auth/status", get(api_auth_status_handler))
        .route("/api/auth/login-email", post(api_auth_login_email_handler))
        .route(
            "/api/auth/register-email",
            post(api_auth_register_email_handler),
        )
        .route(
            "/api/auth/browser-start",
            post(api_auth_browser_start_handler),
        )
        .route("/api/auth/login-token", post(api_auth_login_token_handler))
        .route("/api/auth/logout", post(api_auth_logout_handler))
        .route("/api/train/overview", get(api_train_overview_handler))
        .route("/api/train/create", post(api_train_create_handler))
        .route("/api/copilot/status", get(api_copilot_status_handler))
        .route("/api/copilot/chat", post(api_copilot_chat_handler))
        .route("/api/copilot/confirm", post(api_copilot_confirm_handler))
        .route("/api/copilot/cancel", post(api_copilot_cancel_handler))
        .route("/api/copilot/secrets", post(api_copilot_set_secret_handler))
        .route(
            "/api/copilot/secrets/:provider",
            delete(api_copilot_delete_secret_handler),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            bearer_auth_guard,
        ))
        .route_layer(middleware::from_fn(loopback_only_guard));

    let pairing_api = Router::new()
        .route("/api/pairing/start", post(api_pairing_start_handler))
        .route("/api/pairing/claim", post(api_pairing_claim_handler))
        .route_layer(middleware::from_fn(loopback_only_guard));

    Router::new()
        .merge(open_api)
        .merge(protected_api)
        .merge(loopback_admin_api)
        .merge(pairing_api)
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

async fn api_update_check_handler(State(state): State<AppState>) -> Response {
    match check_for_update(env!("CARGO_PKG_VERSION"), &state.update_check_url).await {
        Ok(result) => Json(result).into_response(),
        Err(e) => json_error(
            StatusCode::BAD_GATEWAY,
            "update_check_failed",
            &e.to_string(),
        ),
    }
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

async fn ui_favicon_handler() -> Response {
    match EmbeddedAssets::get("assets/favicon.ico") {
        Some(file) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "image/x-icon")],
            file.data,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn ui_asset_handler(axum::extract::Path(path): axum::extract::Path<String>) -> Response {
    let clean = path.trim_start_matches('/');
    let prefixed = format!("assets/{clean}");
    let asset = EmbeddedAssets::get(&prefixed).or_else(|| EmbeddedAssets::get(clean));
    match asset {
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

async fn api_hardware_handler() -> Json<serde_json::Value> {
    let hw = detect_hardware();
    Json(serde_json::to_value(hw).unwrap_or_else(|_| json!({})))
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
        let content = m.content.trim();
        if content.is_empty() {
            continue;
        }
        let role = m.role.trim().to_ascii_lowercase();
        if role == "assistant" {
            parts.push(format!("<|assistant|>\n{content}\n<|end|>"));
        } else {
            parts.push(format!("<|{role}|>\n{content}"));
        }
    }
    if parts.is_empty() {
        "Hola".to_string()
    } else if messages.len() == 1 && messages[0].role.trim().eq_ignore_ascii_case("user") {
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
            if !is_safe_single_filename(requested) {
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
    let guard = state.key_store.lock().unwrap_or_else(|e| e.into_inner());
    let views: Vec<PublicKeyView> = guard.keys.iter().map(PublicKeyView::from).collect();
    let auth_enforced = state.allow_lan || state.require_auth || !guard.keys.is_empty();
    Json(json!({
        "auth_enforced": auth_enforced,
        "keys": views
    }))
}

async fn api_create_key_handler(
    State(state): State<AppState>,
    Json(req): Json<CreateKeyReq>,
) -> Response {
    let gen = generate_api_key(&req.label);
    let mut guard = state.key_store.lock().unwrap_or_else(|e| e.into_inner());
    guard.keys.push(gen.record.clone());
    if let Err(e) = save_key_store(&state.keys_path, &guard) {
        guard.keys.pop();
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
        Some(b) if !b.trim().is_empty() => match state.resolve_input_model(b) {
            Ok(p) => Some(p),
            Err(e) => {
                return json_error(StatusCode::BAD_REQUEST, "invalid_base_path", &e.to_string())
            }
        },
        _ => None,
    };
    let mut branch_paths = Vec::with_capacity(req.branches.len());
    for br in &req.branches {
        match state.resolve_input_model(br) {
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
    let out_path = match state.resolve_output_model(&req.out_name) {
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

fn copilot_error_response(err: CopilotError) -> Response {
    let (status, code) = match &err {
        CopilotError::MissingSecret(_) => (StatusCode::BAD_REQUEST, "missing_provider_secret"),
        CopilotError::EmptyMessage => (StatusCode::BAD_REQUEST, "empty_message"),
        CopilotError::Secret(SecretError::InvalidProvider(_) | SecretError::EmptySecret) => {
            (StatusCode::BAD_REQUEST, "invalid_secret_request")
        }
        CopilotError::Secret(SecretError::Backend(_)) => {
            (StatusCode::INTERNAL_SERVER_ERROR, "secret_store_error")
        }
        CopilotError::Confirm(crate::copilot::confirm::ConfirmError::NotFound) => {
            (StatusCode::NOT_FOUND, "confirmation_not_found")
        }
        CopilotError::Confirm(crate::copilot::confirm::ConfirmError::Expired) => {
            (StatusCode::GONE, "confirmation_expired")
        }
        CopilotError::Budget(_) => (StatusCode::TOO_MANY_REQUESTS, "budget_exceeded"),
        CopilotError::Cancelled => (StatusCode::CONFLICT, "copilot_cancelled"),
        CopilotError::Provider(_) => (StatusCode::BAD_GATEWAY, "provider_error"),
        CopilotError::ToolFailed(_) => (StatusCode::BAD_REQUEST, "tool_failed"),
    };
    json_error(status, code, &err.to_string())
}

async fn api_copilot_status_handler(State(state): State<AppState>) -> Response {
    match state.copilot.status(state.secrets.as_ref()) {
        Ok(view) => Json(view).into_response(),
        Err(err) => copilot_error_response(err),
    }
}

async fn api_copilot_chat_handler(
    State(state): State<AppState>,
    Json(req): Json<CopilotChatRequest>,
) -> Response {
    let ctx = ToolContext {
        models_dir: &state.models_dir,
        metrics_path: &state.metrics_path,
        work_dir: &state.work_dir,
        runs: &state.runs,
        compute: &state.compute,
    };
    match state
        .copilot
        .run_chat_turn(req, state.secrets.as_ref(), &ctx)
        .await
    {
        Ok(turn) => Json(turn).into_response(),
        Err(err) => copilot_error_response(err),
    }
}

async fn api_copilot_confirm_handler(
    State(state): State<AppState>,
    Json(req): Json<CopilotConfirmRequest>,
) -> Response {
    let ctx = ToolContext {
        models_dir: &state.models_dir,
        metrics_path: &state.metrics_path,
        work_dir: &state.work_dir,
        runs: &state.runs,
        compute: &state.compute,
    };
    match state.copilot.confirm_action(req, &ctx) {
        Ok(res) => Json(res).into_response(),
        Err(err) => copilot_error_response(err),
    }
}

async fn api_copilot_cancel_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    state.copilot.cancel();
    Json(json!({ "cancelled": true }))
}

async fn api_copilot_set_secret_handler(
    State(state): State<AppState>,
    Json(req): Json<CopilotSecretSetRequest>,
) -> Response {
    let norm = match validate_provider_name(&req.provider) {
        Ok(p) => p,
        Err(err) => return copilot_error_response(CopilotError::Secret(err)),
    };
    let validated_base_url = match req
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(url) => match validate_endpoint_url_for_provider(&norm, url) {
            Ok(v) => Some(v),
            Err(err) => return copilot_error_response(CopilotError::Provider(err)),
        },
        None => None,
    };
    let secret = match SecretValue::new(req.api_key) {
        Ok(s) => s,
        Err(err) => return copilot_error_response(CopilotError::Secret(err)),
    };
    if let Err(err) = state.secrets.set_secret(&norm, &secret) {
        return copilot_error_response(CopilotError::Secret(err));
    }
    drop(secret);
    if req.set_active || req.model.is_some() || validated_base_url.is_some() {
        if let Err(err) =
            state
                .copilot
                .update_provider_config(&norm, req.model, validated_base_url)
        {
            return copilot_error_response(err);
        }
    }
    let configured_providers: Vec<String> = state
        .secrets
        .list_configured()
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p != "firebase_session")
        .collect();
    Json(json!({
        "configured": true,
        "provider": norm,
        "configured_providers": configured_providers
    }))
    .into_response()
}

async fn api_copilot_delete_secret_handler(
    State(state): State<AppState>,
    axum::extract::Path(provider): axum::extract::Path<String>,
) -> Response {
    let norm = match validate_provider_name(&provider) {
        Ok(p) => p,
        Err(err) => return copilot_error_response(CopilotError::Secret(err)),
    };
    if let Err(err) = state.secrets.delete_secret(&norm) {
        return copilot_error_response(CopilotError::Secret(err));
    }
    let configured_providers: Vec<String> = state
        .secrets
        .list_configured()
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p != "firebase_session")
        .collect();
    Json(json!({
        "configured": false,
        "provider": norm,
        "configured_providers": configured_providers
    }))
    .into_response()
}

fn firebase_auth_error_response(err: FirebaseAuthError) -> Response {
    let (status, code) = match err {
        FirebaseAuthError::InvalidInput(_) => (StatusCode::BAD_REQUEST, "invalid_auth_input"),
        FirebaseAuthError::Unauthorized(_) => (StatusCode::UNAUTHORIZED, "auth_required"),
        FirebaseAuthError::Network(_) => (StatusCode::BAD_GATEWAY, "firebase_network_error"),
        FirebaseAuthError::Storage(_) => (StatusCode::INTERNAL_SERVER_ERROR, "auth_storage_error"),
    };
    json_error(status, code, &err.to_string())
}

async fn api_open_models_dir_handler(State(state): State<AppState>) -> Response {
    if let Err(e) = std::fs::create_dir_all(&state.models_dir) {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "mkdir_failed",
            &e.to_string(),
        );
    }
    let canonical = std::fs::canonicalize(&state.models_dir)
        .unwrap_or_else(|_| state.models_dir.clone());

    #[cfg(windows)]
    let launch_res = std::process::Command::new("explorer.exe")
        .arg(&canonical)
        .spawn();

    #[cfg(target_os = "macos")]
    let launch_res = std::process::Command::new("open").arg(&canonical).spawn();

    #[cfg(all(not(windows), not(target_os = "macos")))]
    let launch_res = std::process::Command::new("xdg-open")
        .arg(&canonical)
        .spawn();

    match launch_res {
        Ok(_) => Json(json!({
            "opened": true,
            "models_dir": canonical.display().to_string()
        }))
        .into_response(),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "open_dir_failed",
            &format!("No se pudo abrir el explorador de archivos: {e}"),
        ),
    }
}

async fn api_auth_status_handler(State(state): State<AppState>) -> Response {
    match state.firebase_auth.current_status(&state.secrets).await {
        Ok(view) => Json(view).into_response(),
        Err(err) => firebase_auth_error_response(err),
    }
}

async fn api_auth_login_email_handler(
    State(state): State<AppState>,
    Json(req): Json<EmailLoginRequest>,
) -> Response {
    match state
        .firebase_auth
        .login_with_email(&req, &state.secrets)
        .await
    {
        Ok(view) => Json(view).into_response(),
        Err(err) => firebase_auth_error_response(err),
    }
}

async fn api_auth_register_email_handler(
    State(state): State<AppState>,
    Json(req): Json<EmailRegisterRequest>,
) -> Response {
    match state
        .firebase_auth
        .register_with_email(&req, &state.secrets)
        .await
    {
        Ok(view) => Json(view).into_response(),
        Err(err) => firebase_auth_error_response(err),
    }
}

async fn api_auth_browser_start_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let ch = state.firebase_auth.start_browser_login();
    Json(serde_json::to_value(ch).unwrap_or_else(|_| json!({})))
}

async fn api_auth_login_token_handler(
    State(state): State<AppState>,
    Json(req): Json<IdTokenLoginRequest>,
) -> Response {
    match state
        .firebase_auth
        .login_with_id_token(&req, &state.secrets)
        .await
    {
        Ok(view) => Json(view).into_response(),
        Err(err) => firebase_auth_error_response(err),
    }
}

async fn api_auth_logout_handler(State(state): State<AppState>) -> Response {
    match state.firebase_auth.logout(&state.secrets) {
        Ok(view) => Json(view).into_response(),
        Err(err) => firebase_auth_error_response(err),
    }
}

async fn api_train_overview_handler(State(state): State<AppState>) -> Response {
    let auth_view = match state.firebase_auth.current_status(&state.secrets).await {
        Ok(v) => v,
        Err(err) => return firebase_auth_error_response(err),
    };
    let models_dir = state.models_dir.clone();
    let runs = state.runs.clone();
    let overview_res = build_trainer_overview_async(models_dir, runs).await;
    match overview_res {
        Ok(overview) => Json(json!({
            "auth": auth_view,
            "overview": overview,
        }))
        .into_response(),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "overview_join_error",
            &e.to_string(),
        ),
    }
}

async fn api_train_create_handler(
    State(state): State<AppState>,
    Json(req): Json<CreateTrainingJobRequest>,
) -> Response {
    let user = match state
        .firebase_auth
        .require_authenticated(&state.secrets)
        .await
    {
        Ok(u) => u,
        Err(err) => return firebase_auth_error_response(err),
    };
    let email = user.email.unwrap_or_else(|| "usuario@millm".to_string());
    let work_dir = state.work_dir.clone();
    let runs = state.runs.clone();
    let compute = state.compute.clone();

    let res = tokio::task::spawn_blocking(move || {
        create_training_job(&req, &work_dir, &runs, compute.as_ref(), &email)
    })
    .await;

    match res {
        Ok(Ok(created)) => Json(created).into_response(),
        Ok(Err(TrainerHubError::InvalidInput(msg))) => {
            json_error(StatusCode::BAD_REQUEST, "invalid_train_request", &msg)
        }
        Ok(Err(TrainerHubError::HardwareGuard(msg))) => {
            json_error(StatusCode::UNPROCESSABLE_ENTITY, "hardware_ram_guard", &msg)
        }
        Ok(Err(err)) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "train_create_failed",
            &err.to_string(),
        ),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "train_task_failed",
            &err.to_string(),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct SteerStreamingApiReq {
    pub model: String,
    pub directions: String,
    pub out_name: String,
    #[serde(default = "default_steer_preset")]
    pub preset: String,
    #[serde(default = "default_steer_alpha")]
    pub alpha: f32,
    #[serde(default = "default_steer_start")]
    pub layer_start_ratio: f32,
    #[serde(default = "default_steer_end")]
    pub layer_end_ratio: f32,
    #[serde(default = "default_out_dtype")]
    pub out_dtype: String,
}

fn default_steer_preset() -> String {
    "abliterate".to_string()
}
fn default_steer_alpha() -> f32 {
    1.0
}
fn default_steer_start() -> f32 {
    0.15
}
fn default_steer_end() -> f32 {
    0.92
}

async fn api_steer_presets_handler() -> Json<serde_json::Value> {
    Json(json!({ "presets": list_steering_presets() }))
}

async fn api_steer_plan_handler(Json(req): Json<ColabSteeringPlanRequest>) -> Response {
    match build_colab_steering_plan(&req) {
        Ok(plan) => Json(plan).into_response(),
        Err(e) => json_error(StatusCode::BAD_REQUEST, "invalid_steer_plan", &e.to_string()),
    }
}

async fn api_steer_streaming_handler(
    State(state): State<AppState>,
    Json(req): Json<SteerStreamingApiReq>,
) -> Response {
    let model_path = match state.resolve_input_model(&req.model) {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_model_path", &e.to_string()),
    };
    let dirs_path = match state.resolve_input_model(&req.directions) {
        Ok(p) => p,
        Err(e) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_directions_path",
                &e.to_string(),
            )
        }
    };
    let out_path = match state.resolve_output_model(&req.out_name) {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_out_path", &e.to_string()),
    };
    let out_dtype = match req.out_dtype.to_ascii_lowercase().as_str() {
        "f32" | "fp32" => OutDtype::F32,
        _ => OutDtype::F16,
    };
    let cfg = StreamingSteerConfig {
        preset: req.preset,
        alpha: req.alpha,
        layer_start_ratio: req.layer_start_ratio,
        layer_end_ratio: req.layer_end_ratio,
        out_dtype,
    };

    let res = tokio::task::spawn_blocking(move || {
        apply_directional_ablation_streaming(&model_path, &dirs_path, &out_path, &cfg)
    })
    .await;

    match res {
        Ok(Ok(rep)) => Json(rep).into_response(),
        Ok(Err(e)) => json_error(StatusCode::BAD_REQUEST, "steer_failed", &e.to_string()),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "steer_join_error",
            &e.to_string(),
        ),
    }
}

async fn api_pairing_start_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let started = state.pairing.start_pairing();
    Json(serde_json::to_value(started).unwrap_or_else(|_| json!({})))
}

async fn api_pairing_claim_handler(
    State(state): State<AppState>,
    Json(req): Json<PairingClaimRequest>,
) -> Response {
    match state
        .pairing
        .claim_pairing(&req.code, req.client_label.as_deref())
    {
        Ok(session) => Json(session).into_response(),
        Err(err) => {
            let (status, code) = match err {
                PairingError::InvalidFormat => (StatusCode::BAD_REQUEST, "invalid_pairing_code"),
                PairingError::NotFound => (StatusCode::NOT_FOUND, "pairing_code_not_found"),
                PairingError::Expired => (StatusCode::GONE, "pairing_code_expired"),
                PairingError::TooManyAttempts => {
                    (StatusCode::TOO_MANY_REQUESTS, "pairing_too_many_attempts")
                }
            };
            json_error(status, code, &err.to_string())
        }
    }
}

#[derive(Debug, Deserialize)]
struct DialogOpenReq {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    filters: Vec<(String, Vec<String>)>,
    #[serde(default)]
    multiple: bool,
}

#[derive(Debug, Deserialize)]
struct DialogSaveReq {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    default_name: Option<String>,
    #[serde(default)]
    filters: Vec<(String, Vec<String>)>,
}

async fn api_dialog_open_handler(
    State(state): State<AppState>,
    Json(req): Json<DialogOpenReq>,
) -> Response {
    let res = tokio::task::spawn_blocking(move || {
        let mut dlg = rfd::FileDialog::new();
        if let Some(t) = req.title.filter(|s| !s.trim().is_empty()) {
            dlg = dlg.set_title(&t);
        }
        for (label, exts) in &req.filters {
            let ext_refs: Vec<&str> = exts.iter().map(String::as_str).collect();
            if !ext_refs.is_empty() {
                dlg = dlg.add_filter(label, &ext_refs);
            }
        }
        if req.multiple {
            dlg.pick_files().unwrap_or_default()
        } else {
            dlg.pick_file().into_iter().collect()
        }
    })
    .await;

    let files = match res {
        Ok(f) => f,
        Err(e) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "dialog_open_error",
                &e.to_string(),
            )
        }
    };
    if files.is_empty() {
        return Json(json!({ "canceled": true, "path": null, "paths": [] })).into_response();
    }
    let mut paths = Vec::with_capacity(files.len());
    {
        let mut guard = state.picked_paths.lock().unwrap_or_else(|e| e.into_inner());
        for f in files {
            let canon = std::fs::canonicalize(&f).unwrap_or(f);
            paths.push(canon.display().to_string());
            guard.insert(canon);
        }
    }
    let first = paths.first().cloned();
    Json(json!({ "canceled": false, "path": first, "paths": paths })).into_response()
}

async fn api_dialog_save_handler(
    State(state): State<AppState>,
    Json(req): Json<DialogSaveReq>,
) -> Response {
    let res = tokio::task::spawn_blocking(move || {
        let mut dlg = rfd::FileDialog::new();
        if let Some(t) = req.title.filter(|s| !s.trim().is_empty()) {
            dlg = dlg.set_title(&t);
        }
        if let Some(dn) = req.default_name.filter(|s| !s.trim().is_empty()) {
            dlg = dlg.set_file_name(&dn);
        }
        for (label, exts) in &req.filters {
            let ext_refs: Vec<&str> = exts.iter().map(String::as_str).collect();
            if !ext_refs.is_empty() {
                dlg = dlg.add_filter(label, &ext_refs);
            }
        }
        dlg.save_file()
    })
    .await;

    let Some(file) = (match res {
        Ok(f) => f,
        Err(e) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "dialog_save_error",
                &e.to_string(),
            )
        }
    }) else {
        return Json(json!({ "canceled": true, "path": null })).into_response();
    };
    let resolved = if file.exists() {
        std::fs::canonicalize(&file).unwrap_or(file)
    } else if let (Some(parent), Some(fname)) = (file.parent(), file.file_name()) {
        std::fs::canonicalize(parent)
            .map(|p| p.join(fname))
            .unwrap_or(file)
    } else {
        file
    };
    state
        .picked_paths
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(resolved.clone());
    Json(json!({ "canceled": false, "path": resolved.display().to_string() })).into_response()
}

async fn api_models_import_handler(State(state): State<AppState>) -> Response {
    let models_dir = state.models_dir.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Option<(String, PathBuf, u64)>, String> {
        let Some(src) = rfd::FileDialog::new()
            .set_title("Importar modelo (.gguf / .safetensors)")
            .add_filter("Modelos IA", &["gguf", "safetensors"])
            .pick_file()
        else {
            return Ok(None);
        };
        let raw_name = src
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| "Nombre de archivo inválido".to_string())?
            .to_string();
        if !is_safe_single_filename(&raw_name) {
            return Err("Nombre de archivo inseguro".to_string());
        }
        std::fs::create_dir_all(&models_dir).map_err(|e| e.to_string())?;
        let mut dst = models_dir.join(&raw_name);
        let mut final_name = raw_name.clone();
        if dst.exists() {
            let src_canon = std::fs::canonicalize(&src).ok();
            let dst_canon = std::fs::canonicalize(&dst).ok();
            if src_canon.is_some() && src_canon == dst_canon {
                let bytes = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
                return Ok(Some((final_name, dst, bytes)));
            }
            let stem = Path::new(&raw_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("modelo");
            let ext = Path::new(&raw_name)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("gguf");
            for idx in 1..=999 {
                let candidate_name = format!("{stem}-{idx}.{ext}");
                let candidate_path = models_dir.join(&candidate_name);
                if !candidate_path.exists() {
                    final_name = candidate_name;
                    dst = candidate_path;
                    break;
                }
            }
        }
        let bytes = std::fs::copy(&src, &dst).map_err(|e| e.to_string())?;
        Ok(Some((final_name, dst, bytes)))
    })
    .await;

    match res {
        Ok(Ok(None)) => Json(json!({ "canceled": true })).into_response(),
        Ok(Ok(Some((imported, path, bytes)))) => Json(json!({
            "canceled": false,
            "imported": imported,
            "path": path.display().to_string(),
            "bytes": bytes
        }))
        .into_response(),
        Ok(Err(e)) => json_error(StatusCode::BAD_REQUEST, "import_failed", &e),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "import_join_error",
            &e.to_string(),
        ),
    }
}

pub async fn serve_http(addr: &str, state: AppState) -> Result<(), std::io::Error> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("MiLLM-Studio v2.0 Rust escuchando en http://{addr}");
    axum::serve(
        listener,
        build_router(state).into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await
}

/// Bindea en `127.0.0.1:<preferred_port>` (o puerto libre `:0` si está ocupado)
/// y lanza el servidor HTTP en segundo plano para la ventana de escritorio nativa.
pub async fn bind_and_serve_local(
    preferred_port: u16,
    state: AppState,
) -> Result<(SocketAddr, tokio::task::JoinHandle<Result<(), std::io::Error>>), std::io::Error> {
    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", preferred_port)).await {
        Ok(l) => l,
        Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
            tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?
        }
        Err(err) => return Err(err),
    };
    let local_addr = listener.local_addr()?;
    tracing::info!("MiLLM-Studio desktop escuchando en http://{local_addr}");
    let handle = tokio::spawn(async move {
        axum::serve(
            listener,
            build_router(state).into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
    });
    Ok((local_addr, handle))
}

// Re-export ColabSyncSummary for external callers
pub type MetricsPayload = ColabSyncSummary;
