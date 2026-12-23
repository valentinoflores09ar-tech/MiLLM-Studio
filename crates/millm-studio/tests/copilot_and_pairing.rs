//! Tests de integracion offline para Copiloto BYOK (Etapas 1-2), Pairing loopback,
//! seguridad de secretos y assets embebidos.

use std::collections::VecDeque;
use std::fs;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use millm_studio_core::copilot::providers::{
    BoxFuture, LlmProvider, Message, ProviderError, ProviderReply, ToolCall, ToolSpec, Usage,
};
use millm_studio_core::copilot::CopilotState;
use millm_studio_core::engine::EchoTestBackend;
use millm_studio_core::secrets::{InMemorySecretStore, SecretValue};
use millm_studio_core::server::{build_router, AppState};
use serde_json::{json, Value};
use tempfile::tempdir;
use tower::ServiceExt;

struct ScriptedMockProvider {
    replies: Mutex<VecDeque<ProviderReply>>,
    seen_tool_messages: Mutex<Vec<String>>,
}

impl ScriptedMockProvider {
    fn new(replies: Vec<ProviderReply>) -> Self {
        Self {
            replies: Mutex::new(VecDeque::from(replies)),
            seen_tool_messages: Mutex::new(Vec::new()),
        }
    }

    fn tool_messages(&self) -> Vec<String> {
        self.seen_tool_messages.lock().unwrap().clone()
    }
}

impl LlmProvider for ScriptedMockProvider {
    fn provider_name(&self) -> &str {
        "mock-openai"
    }

    fn complete<'a>(
        &'a self,
        messages: &'a [Message],
        _tools: &'a [ToolSpec],
        api_key: &'a SecretValue,
    ) -> BoxFuture<'a, Result<ProviderReply, ProviderError>> {
        assert!(!api_key.expose().is_empty());
        {
            let mut guard = self.seen_tool_messages.lock().unwrap();
            for m in messages {
                if m.role == millm_studio_core::copilot::providers::Role::Tool {
                    guard.push(m.content.clone());
                }
            }
        }
        let next = self.replies.lock().unwrap().pop_front();
        Box::pin(async move {
            next.ok_or_else(|| {
                ProviderError::InvalidResponse("Mock provider sin respuestas restantes".to_string())
            })
        })
    }
}

fn build_test_app(
    provider: Arc<dyn LlmProvider>,
) -> (tempfile::TempDir, axum::Router, Arc<CopilotState>) {
    let dir = tempdir().unwrap();
    let models_dir = dir.path().join("modelos");
    fs::create_dir_all(&models_dir).unwrap();
    fs::write(models_dir.join("millm-es-v3-300m-q8_0.gguf"), b"GGUFdemo").unwrap();

    let metrics_path = dir.path().join("metrics.jsonl");
    fs::write(
        &metrics_path,
        "{\"event\":\"train\",\"step\":200,\"loss\":3.9,\"tok_s\":21000}\n",
    )
    .unwrap();
    let keys_path = dir.path().join("keys.json");

    let copilot = Arc::new(CopilotState::new().with_override_provider(provider));
    let state = AppState::new(
        models_dir,
        metrics_path,
        keys_path,
        false,
        false,
        Arc::new(EchoTestBackend),
    )
    .unwrap()
    .with_work_dir(dir.path().to_path_buf())
    .with_secret_store(Arc::new(InMemorySecretStore::new()))
    .with_copilot_state(copilot.clone());

    (dir, build_router(state), copilot)
}

async fn body_json(resp: axum::response::Response) -> (StatusCode, String, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8(bytes.to_vec()).unwrap();
    let parsed: Value = serde_json::from_str(&raw).unwrap_or_else(|_| json!({ "raw": raw }));
    (status, raw, parsed)
}

#[tokio::test]
async fn copilot_stage1_lists_models_and_never_leaks_secret() {
    let secret_str = "sk-super-secret-do-not-leak-987654";
    let mock = Arc::new(ScriptedMockProvider::new(vec![
        ProviderReply {
            content: None,
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                name: "list_models".to_string(),
                arguments: json!({}),
            }],
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 20,
            },
        },
        ProviderReply {
            content: Some(format!(
                "Tenes millm-es-v3-300m-q8_0.gguf listo (prueba fuga {secret_str})."
            )),
            tool_calls: Vec::new(),
            usage: Usage {
                prompt_tokens: 150,
                completion_tokens: 30,
            },
        },
    ]));
    let (dir, app, _copilot) = build_test_app(mock.clone());

    // 1. Guardar API key BYOK: la respuesta solo informa configured=true, jamas el valor.
    let set_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/secrets")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "provider": "openai",
                "api_key": secret_str,
                "model": "gpt-4o-mini",
                "set_active": true
            })
            .to_string(),
        ))
        .unwrap();
    let (st_set, raw_set, json_set) = body_json(app.clone().oneshot(set_req).await.unwrap()).await;
    assert_eq!(st_set, StatusCode::OK);
    assert_eq!(json_set["configured"], true);
    assert!(!raw_set.contains(secret_str));

    // 2. Status nunca devuelve el secreto.
    let status_req = Request::builder()
        .uri("/api/copilot/status")
        .header(header::HOST, "127.0.0.1:7860")
        .body(Body::empty())
        .unwrap();
    let (st_s, raw_s, json_s) = body_json(app.clone().oneshot(status_req).await.unwrap()).await;
    assert_eq!(st_s, StatusCode::OK);
    assert_eq!(json_s["configured"], true);
    assert!(!raw_s.contains(secret_str));

    // 3. Turno de chat: llama list_models (verde) y responde sin filtrar el secreto.
    let chat_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/chat")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "message": "¿qué modelos tengo?" }).to_string(),
        ))
        .unwrap();
    let (st_c, raw_c, json_c) = body_json(app.clone().oneshot(chat_req).await.unwrap()).await;
    assert_eq!(st_c, StatusCode::OK);
    assert_eq!(json_c["steps_used"], 2);
    assert_eq!(json_c["tool_events"][0]["tool"], "list_models");
    assert_eq!(json_c["tool_events"][0]["status"], "executed");
    assert!(!raw_c.contains(secret_str));
    assert!(json_c["reply"].as_str().unwrap().contains("[REDACTED]"));

    // Verificar prompt-injection fencing en el mensaje enviado al proveedor.
    let tool_msgs = mock.tool_messages();
    assert!(!tool_msgs.is_empty());
    assert!(tool_msgs[0].contains("[UNTRUSTED_TOOL_DATA tool=\"list_models\""));
    assert!(tool_msgs[0].contains("millm-es-v3-300m-q8_0.gguf"));

    // Verificar events.jsonl sin secretos.
    let audit_log = dir.path().join("runs").join("copilot_audit").join("events.jsonl");
    let audit_raw = fs::read_to_string(audit_log).unwrap();
    assert!(!audit_raw.contains(secret_str));

    // 4. DELETE secret limpia la clave.
    let del_req = Request::builder()
        .method(Method::DELETE)
        .uri("/api/copilot/secrets/openai")
        .header(header::HOST, "127.0.0.1:7860")
        .body(Body::empty())
        .unwrap();
    let (st_d, _, json_d) = body_json(app.oneshot(del_req).await.unwrap()).await;
    assert_eq!(st_d, StatusCode::OK);
    assert_eq!(json_d["configured"], false);
}

#[tokio::test]
async fn copilot_stage2_yellow_tool_requires_one_time_confirmation_and_handles_expiry() {
    let mock = Arc::new(ScriptedMockProvider::new(vec![ProviderReply {
        content: Some("Preparo la corrida 300M en Colab si la aprobas.".to_string()),
        tool_calls: vec![ToolCall {
            id: "call_y1".to_string(),
            name: "prepare_training_run".to_string(),
            arguments: json!({
                "preset": "300m",
                "target_steps": 5000,
                "creator_name": "Valentino"
            }),
        }],
        usage: Usage {
            prompt_tokens: 110,
            completion_tokens: 24,
        },
    }]));
    let (dir, app, copilot) = build_test_app(mock);

    // Configurar secreto en memoria
    let set_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/secrets")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "provider": "openai", "api_key": "sk-mock-key-1234", "set_active": true })
                .to_string(),
        ))
        .unwrap();
    let (st_s, _, _) = body_json(app.clone().oneshot(set_req).await.unwrap()).await;
    assert_eq!(st_s, StatusCode::OK);

    // Pedir entrenamiento -> pausa con pending_confirmation (sin crear run.json aun)
    let chat_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/chat")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "message": "Entrena el modelo 300M en Colab" }).to_string(),
        ))
        .unwrap();
    let (st_c, _, json_c) = body_json(app.clone().oneshot(chat_req).await.unwrap()).await;
    assert_eq!(st_c, StatusCode::OK);
    let token = json_c["pending_confirmation"]["token"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        json_c["pending_confirmation"]["tool_name"],
        "prepare_training_run"
    );
    assert!(!dir.path().join("runs").join("run_300m").exists());

    // Aprobar una vez -> ejecuta ColabHandoffBackend con URL oficial (nunca colab.exe)
    let confirm_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/confirm")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "token": token, "approve": true }).to_string(),
        ))
        .unwrap();
    let (st_ok, raw_ok, json_ok) = body_json(app.clone().oneshot(confirm_req).await.unwrap()).await;
    assert_eq!(st_ok, StatusCode::OK);
    assert_eq!(json_ok["approved"], true);
    assert_eq!(json_ok["result"]["preset"], "300m");
    assert_eq!(json_ok["result"]["estimated_params"], 303_353_856);
    assert!(json_ok["result"]["colab_url"]
        .as_str()
        .unwrap()
        .starts_with("https://colab.research.google.com/"));
    assert!(!raw_ok.contains("colab.exe"));

    // Reutilizar el mismo token -> 404 (un solo uso)
    let replay_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/confirm")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "token": token, "approve": true }).to_string(),
        ))
        .unwrap();
    let (st_rep, _, _) = body_json(app.clone().oneshot(replay_req).await.unwrap()).await;
    assert_eq!(st_rep, StatusCode::NOT_FOUND);

    // Token expirado -> 410 GONE
    let short_pending = copilot.confirmations().issue_with_ttl(
        "open_colab_notebook".to_string(),
        json!({ "preset": "300m" }),
        "Abrir Colab".to_string(),
        "yellow".to_string(),
        Duration::from_millis(1),
    );
    std::thread::sleep(Duration::from_millis(15));
    let exp_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/confirm")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "token": short_pending.token, "approve": true }).to_string(),
        ))
        .unwrap();
    let (st_exp, _, _) = body_json(app.oneshot(exp_req).await.unwrap()).await;
    assert_eq!(st_exp, StatusCode::GONE);
}

#[tokio::test]
async fn pairing_origin_cors_and_embedded_assets_work_safely() {
    let mock = Arc::new(ScriptedMockProvider::new(Vec::new()));
    let (_dir, app, _) = build_test_app(mock);

    // 1. Pairing 6 digitos + canje de un solo uso desde origen MiLLM-Web oficial
    let start_req = Request::builder()
        .method(Method::POST)
        .uri("/api/pairing/start")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::ORIGIN, "https://millm-studio-web.web.app")
        .body(Body::empty())
        .unwrap();
    let start_resp = app.clone().oneshot(start_req).await.unwrap();
    assert_eq!(
        start_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("https://millm-studio-web.web.app")
    );
    let (st_start, _, json_start) = body_json(start_resp).await;
    assert_eq!(st_start, StatusCode::OK);
    let code = json_start["code"].as_str().unwrap().to_string();
    assert_eq!(code.len(), 6);

    let claim_req = Request::builder()
        .method(Method::POST)
        .uri("/api/pairing/claim")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::ORIGIN, "https://millm-studio-web.web.app")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "code": code, "client_label": "MiLLM-Web" }).to_string(),
        ))
        .unwrap();
    let (st_claim, _, json_claim) = body_json(app.clone().oneshot(claim_req).await.unwrap()).await;
    assert_eq!(st_claim, StatusCode::OK);
    assert_eq!(json_claim["secrets_shared"], false);
    assert!(json_claim["session_token"]
        .as_str()
        .unwrap()
        .starts_with("millm_pair_"));

    // 2. Origen malicioso con prefijo enganoso bloqueado con 403
    let evil_origin = Request::builder()
        .uri("/api/hardware")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::ORIGIN, "https://millm-studio-web.web.app.evil.com")
        .body(Body::empty())
        .unwrap();
    let evil_resp = app.clone().oneshot(evil_origin).await.unwrap();
    assert_eq!(evil_resp.status(), StatusCode::FORBIDDEN);

    // 3. Hardware endpoint devuelve perfil real cross-PC
    let hw_req = Request::builder()
        .uri("/api/hardware")
        .header(header::HOST, "127.0.0.1:7860")
        .body(Body::empty())
        .unwrap();
    let (st_hw, _, json_hw) = body_json(app.clone().oneshot(hw_req).await.unwrap()).await;
    assert_eq!(st_hw, StatusCode::OK);
    assert!(json_hw["cpu_cores"].as_u64().unwrap() >= 1);

    // 4. Assets embebidos (/assets/favicon.ico, /assets/logo-mark.png, /favicon.ico) -> 200 OK
    for uri in ["/assets/favicon.ico", "/assets/logo-mark.png", "/favicon.ico"] {
        let req = Request::builder()
            .uri(uri)
            .header(header::HOST, "127.0.0.1:7860")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "asset {uri}");
    }
}

#[tokio::test]
async fn blocks_remote_pairing_spoofed_host_and_chat_base_url_override() {
    let mock = Arc::new(ScriptedMockProvider::new(Vec::new()));
    let (_dir, app, _) = build_test_app(mock);

    // ST-03: Peer no-loopback con Host: 127.0.0.1 falso -> 403 FORBIDDEN.
    let mut spoof_req = Request::builder()
        .method(Method::POST)
        .uri("/api/pairing/start")
        .header(header::HOST, "127.0.0.1:7860")
        .body(Body::empty())
        .unwrap();
    spoof_req
        .extensions_mut()
        .insert(axum::extract::ConnectInfo(std::net::SocketAddr::from((
            [192, 168, 1, 50],
            12345,
        ))));
    let spoof_resp = app.clone().oneshot(spoof_req).await.unwrap();
    assert_eq!(spoof_resp.status(), StatusCode::FORBIDDEN);

    // ST-04: /api/copilot/chat no permite redirigir base_url a otro host.
    let set_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/secrets")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "provider": "openai",
                "api_key": "sk-mock-secret-no-exfil",
                "set_active": true
            })
            .to_string(),
        ))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(set_req).await.unwrap().status(),
        StatusCode::OK
    );

    let hijack_req = Request::builder()
        .method(Method::POST)
        .uri("/api/copilot/chat")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "message": "hola",
                "provider": "openai",
                "base_url": "https://attacker.example/v1"
            })
            .to_string(),
        ))
        .unwrap();
    let (st_hijack, raw_hijack, _) = body_json(app.oneshot(hijack_req).await.unwrap()).await;
    assert!(!st_hijack.is_success());
    assert!(raw_hijack.contains("base_url"));
    assert!(!raw_hijack.contains("sk-mock-secret-no-exfil"));
}
