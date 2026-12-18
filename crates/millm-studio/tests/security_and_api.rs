use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use millm_studio_core::auth::generate_api_key;
use millm_studio_core::auth::{save_key_store, KeyStoreFile};
use millm_studio_core::engine::EchoTestBackend;
use millm_studio_core::server::{build_router, AppState};
use safetensors::{serialize_to_file, tensor::TensorView, Dtype};
use serde_json::{json, Value};
use tempfile::tempdir;
use tower::ServiceExt;

fn setup_app(with_key: bool) -> (tempfile::TempDir, axum::Router, Option<String>) {
    let dir = tempdir().unwrap();
    let models_dir = dir.path().join("modelos");
    fs::create_dir_all(&models_dir).unwrap();
    fs::write(models_dir.join("millm-es-150m-q8_0.gguf"), b"GGUFtest").unwrap();

    let metrics_path = dir.path().join("metrics.jsonl");
    fs::write(
        &metrics_path,
        "{\"event\":\"train\",\"step\":100,\"loss\":4.8,\"tok_s\":19500}\n\
         {\"event\":\"val\",\"step\":500,\"val_loss\":4.1,\"val_ppl\":60.3,\"val_bpb\":1.48}\n",
    )
    .unwrap();

    let keys_path = dir.path().join("keys.json");
    let mut plaintext = None;
    if with_key {
        let gen = generate_api_key("ci-test");
        plaintext = Some(gen.plaintext_once.clone());
        let store = KeyStoreFile {
            keys: vec![gen.record],
        };
        save_key_store(&keys_path, &store).unwrap();
    }

    let state = AppState::new(
        models_dir,
        metrics_path,
        keys_path,
        false,
        with_key,
        Arc::new(EchoTestBackend),
    )
    .unwrap();
    (dir, build_router(state), plaintext)
}

fn write_dummy_st(path: &Path, vals: &[f32]) {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let tv = TensorView::new(Dtype::F32, vec![vals.len()], &raw).unwrap();
    let mut meta = HashMap::new();
    meta.insert("arch".to_string(), "millm".to_string());
    serialize_to_file(vec![("embed.weight", tv)], &Some(meta), path).unwrap();
}

#[tokio::test]
async fn blocks_invalid_host_and_external_origin() {
    let (_dir, app, _) = setup_app(false);

    let bad_host = Request::builder()
        .uri("/health")
        .header(header::HOST, "attacker.example.com:7860")
        .body(Body::empty())
        .unwrap();
    let res = app.clone().oneshot(bad_host).await.unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);

    let bad_origin = Request::builder()
        .uri("/health")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::ORIGIN, "https://evil.example.com")
        .body(Body::empty())
        .unwrap();
    let ok_preflight = Request::builder()
        .method(Method::OPTIONS)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::ORIGIN, "http://127.0.0.1:8080")
        .body(Body::empty())
        .unwrap();
    let r_opt = app.clone().oneshot(ok_preflight).await.unwrap();
    assert_eq!(r_opt.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        r_opt
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("http://127.0.0.1:8080")
    );

    let res2 = app.oneshot(bad_origin).await.unwrap();
    assert_eq!(res2.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn enforces_bearer_key_and_supports_openai_sse_and_non_stream() {
    let (_dir, app, key_opt) = setup_app(true);
    let key = key_opt.unwrap();

    // Sin token -> 401
    let unauth = Request::builder()
        .uri("/v1/models")
        .header(header::HOST, "127.0.0.1:7860")
        .body(Body::empty())
        .unwrap();
    let r_unauth = app.clone().oneshot(unauth).await.unwrap();
    assert_eq!(r_unauth.status(), StatusCode::UNAUTHORIZED);

    // Token incorrecto -> 401
    let wrong = Request::builder()
        .uri("/v1/models")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::AUTHORIZATION, "Bearer millm_sk_wrong")
        .body(Body::empty())
        .unwrap();
    let r_wrong = app.clone().oneshot(wrong).await.unwrap();
    assert_eq!(r_wrong.status(), StatusCode::UNAUTHORIZED);

    // Token valido -> 200
    let ok_models = Request::builder()
        .uri("/v1/models")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::AUTHORIZATION, format!("Bearer {key}"))
        .body(Body::empty())
        .unwrap();
    let r_ok = app.clone().oneshot(ok_models).await.unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);
    let bytes = r_ok.into_body().collect().await.unwrap().to_bytes();
    let json_models: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json_models["object"], "list");

    // Chat completions JSON con X-Ray
    let chat_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, format!("Bearer {key}"))
        .body(Body::from(
            json!({
                "model": "millm-es-150m-q8_0.gguf",
                "messages": [{"role": "user", "content": "Hola"}],
                "include_xray": true,
                "stream": false
            })
            .to_string(),
        ))
        .unwrap();
    let r_chat = app.clone().oneshot(chat_req).await.unwrap();
    assert_eq!(r_chat.status(), StatusCode::OK);
    let chat_bytes = r_chat.into_body().collect().await.unwrap().to_bytes();
    let chat_json: Value = serde_json::from_slice(&chat_bytes).unwrap();
    assert!(chat_json["choices"][0]["message"]["content"].is_string());
    assert!(!chat_json["millm_meta"]["xray"]
        .as_array()
        .unwrap()
        .is_empty());

    // Chat completions SSE stream: true
    let sse_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, format!("Bearer {key}"))
        .body(Body::from(
            json!({
                "model": "millm-es-150m-q8_0.gguf",
                "messages": [{"role": "user", "content": "Hola"}],
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();
    let r_sse = app.oneshot(sse_req).await.unwrap();
    assert_eq!(r_sse.status(), StatusCode::OK);
    let sse_bytes = r_sse.into_body().collect().await.unwrap().to_bytes();
    let sse_txt = String::from_utf8(sse_bytes.to_vec()).unwrap();
    assert!(sse_txt.contains("chat.completion.chunk"));
    assert!(sse_txt.contains("[DONE]"));
}

#[tokio::test]
async fn api_merge_blocks_path_traversal_and_merges_valid_safetensors() {
    let (dir, app, _) = setup_app(false);
    let models_dir = dir.path().join("modelos");
    write_dummy_st(&models_dir.join("base.safetensors"), &[1.0, 2.0, 3.0, 4.0]);
    write_dummy_st(&models_dir.join("b1.safetensors"), &[2.0, 2.0, 4.0, 4.0]);
    write_dummy_st(&models_dir.join("b2.safetensors"), &[1.0, 4.0, 4.0, 6.0]);

    // Path traversal bloqueado
    let bad_merge = Request::builder()
        .method(Method::POST)
        .uri("/api/merge")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "base": "../secret.safetensors",
                "branches": ["b1.safetensors", "b2.safetensors"],
                "out_name": "evil.safetensors",
                "method": "ties"
            })
            .to_string(),
        ))
        .unwrap();
    let r_bad = app.clone().oneshot(bad_merge).await.unwrap();
    assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST);

    // Merge TIES valido
    let ok_merge = Request::builder()
        .method(Method::POST)
        .uri("/api/merge")
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "base": "base.safetensors",
                "branches": ["b1.safetensors", "b2.safetensors"],
                "out_name": "merged_ties.safetensors",
                "method": "ties",
                "density": 0.75,
                "out_dtype": "f16"
            })
            .to_string(),
        ))
        .unwrap();
    let r_ok = app.clone().oneshot(ok_merge).await.unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);
    assert!(models_dir.join("merged_ties.safetensors").is_file());

    // Colab Sync metrics endpoint
    let metrics_req = Request::builder()
        .uri("/api/colab-metrics")
        .header(header::HOST, "127.0.0.1:7860")
        .body(Body::empty())
        .unwrap();
    let r_metrics = app.oneshot(metrics_req).await.unwrap();
    assert_eq!(r_metrics.status(), StatusCode::OK);
    let m_bytes = r_metrics.into_body().collect().await.unwrap().to_bytes();
    let m_json: Value = serde_json::from_slice(&m_bytes).unwrap();
    assert_eq!(m_json["latest_step"], 500);
}
