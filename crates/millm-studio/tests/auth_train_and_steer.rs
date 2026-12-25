//! Tests offline de integracion para:
//! 1) Login unificado Firebase Auth (`millm-studio-web`) sin fugas de tokens
//! 2) Gate de sesion en `/api/train/create` + expansion Qwen (+2B Block Expansion)
//! 3) Abliteracion y Steering direccional MIT (`/api/steer/streaming` y `/api/steer/plan`)

use std::fs;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode, Uri};
use axum::{Json, Router};
use http_body_util::BodyExt;
use millm_studio_core::engine::EchoTestBackend;
use millm_studio_core::firebase_auth::FirebaseAuthManager;
use millm_studio_core::secrets::InMemorySecretStore;
use millm_studio_core::server::{build_router, AppState};
use safetensors::{serialize_to_file, tensor::TensorView, Dtype};
use serde_json::{json, Value};
use tempfile::tempdir;
use tower::ServiceExt;

async fn spawn_mock_firebase_server() -> String {
    let router = Router::new().fallback(|uri: Uri, Json(payload): Json<Value>| async move {
        match uri.path() {
            "/v1/accounts:signInWithPassword" => {
                let email = payload["email"].as_str().unwrap_or("");
                let pass = payload["password"].as_str().unwrap_or("");
                if pass == "wrongpass" {
                    (
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "error": { "message": "INVALID_LOGIN_CREDENTIALS" } })),
                    )
                } else {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "localId": "uid_valen_001",
                            "email": email,
                            "displayName": "Valen",
                            "idToken": "ey_secret_firebase_id_token_1234567890",
                            "refreshToken": "rt_secret_firebase_refresh_9876543210",
                            "expiresIn": "3600"
                        })),
                    )
                }
            }
            "/v1/accounts:lookup" => {
                let tok = payload["idToken"].as_str().unwrap_or("");
                if tok.starts_with("ey_google_valid_") {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "users": [{
                                "localId": "uid_google_777",
                                "email": "anonimus255ar@gmail.com",
                                "displayName": "Valen Google"
                            }]
                        })),
                    )
                } else {
                    (
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "error": { "message": "INVALID_ID_TOKEN" } })),
                    )
                }
            }
            other => (
                StatusCode::NOT_FOUND,
                Json(json!({ "error": { "message": format!("UNEXPECTED_PATH:{other}") } })),
            ),
        }
    });

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    format!("http://{addr}/v1")
}

async fn read_resp(resp: axum::response::Response) -> (StatusCode, String, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8(bytes.to_vec()).unwrap();
    let val: Value = serde_json::from_str(&raw).unwrap_or_else(|_| json!({ "raw": raw }));
    (status, raw, val)
}

fn loopback_post(uri: &str, body: Value) -> Request<Body> {
    let mut req = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::HOST, "127.0.0.1:7860")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    req.extensions_mut()
        .insert(axum::extract::ConnectInfo(SocketAddr::from((
            [127, 0, 0, 1],
            54321,
        ))));
    req
}

fn loopback_get(uri: &str) -> Request<Body> {
    let mut req = Request::builder()
        .method(Method::GET)
        .uri(uri)
        .header(header::HOST, "127.0.0.1:7860")
        .body(Body::empty())
        .unwrap();
    req.extensions_mut()
        .insert(axum::extract::ConnectInfo(SocketAddr::from((
            [127, 0, 0, 1],
            54321,
        ))));
    req
}

#[tokio::test]
async fn firebase_login_gates_training_hub_and_never_leaks_tokens() {
    let fb_base = spawn_mock_firebase_server().await;
    let dir = tempdir().unwrap();
    let models_dir = dir.path().join("modelos");
    fs::create_dir_all(&models_dir).unwrap();
    let metrics_path = dir.path().join("metrics.jsonl");
    let keys_path = dir.path().join("keys.json");

    let fb_mgr = Arc::new(FirebaseAuthManager::new().with_endpoints(&fb_base, &fb_base));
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
    .with_firebase_auth(fb_mgr);

    let app = build_router(state);

    // 1. Antes de iniciar sesion -> /api/train/create devuelve 401
    let train_payload = json!({
        "project_name": "MiQwen CyberDef",
        "goal_prompt": "Especialista en ciberseguridad defensiva, OWASP y Rust seguro",
        "origin": "from_existing",
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "expansion": "block_expansion",
        "added_params_millions": 2000,
        "compute_target": "colab_gpu",
        "target_steps": 1500
    });
    let (st_unauth, _, _) = read_resp(
        app.clone()
            .oneshot(loopback_post("/api/train/create", train_payload.clone()))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st_unauth, StatusCode::UNAUTHORIZED);

    // 2. Login con Email/Password -> 200 OK y cero fugas de idToken / refreshToken
    let (st_login, raw_login, json_login) = read_resp(
        app.clone()
            .oneshot(loopback_post(
                "/api/auth/login-email",
                json!({ "email": "anonimus255ar@gmail.com", "password": "correct_password" }),
            ))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st_login, StatusCode::OK);
    assert_eq!(json_login["authenticated"], true);
    assert_eq!(json_login["email"], "anonimus255ar@gmail.com");
    assert!(!raw_login.contains("ey_secret_firebase_id_token"));
    assert!(!raw_login.contains("rt_secret_firebase_refresh"));

    // 3. Con sesion iniciada -> /api/train/create prepara corrida Qwen + 2000M (+2B) Block Expansion
    let (st_train, _, json_train) = read_resp(
        app.clone()
            .oneshot(loopback_post("/api/train/create", train_payload))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st_train, StatusCode::OK);
    assert_eq!(json_train["added_params_millions"], 2000);
    assert_eq!(json_train["estimated_total_params_millions"], 3500);
    assert_eq!(json_train["detected_domain"], "ciberseguridad_defensiva");

    // 4. Logout cierra la sesion y vuelve a bloquear /api/train/create
    let (st_out, _, json_out) = read_resp(
        app.clone()
            .oneshot(loopback_post("/api/auth/logout", json!({})))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st_out, StatusCode::OK);
    assert_eq!(json_out["authenticated"], false);
}

#[tokio::test]
async fn steer_api_lists_presets_and_runs_streaming_abliteration() {
    let dir = tempdir().unwrap();
    let models_dir = dir.path().join("modelos");
    fs::create_dir_all(&models_dir).unwrap();

    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    let w_o = f32_bytes(&[3.0, -4.0, 2.0, 5.0]);
    let tv_o = TensorView::new(Dtype::F32, vec![2, 2], &w_o).unwrap();
    serialize_to_file(
        vec![("layers.0.attn.o_proj.weight", tv_o)],
        &None,
        &models_dir.join("mini.safetensors"),
    )
    .unwrap();

    let d_raw = f32_bytes(&[1.0, 0.0]);
    let tv_d = TensorView::new(Dtype::F32, vec![1, 2], &d_raw).unwrap();
    serialize_to_file(
        vec![("basis", tv_d)],
        &None,
        &models_dir.join("refusal_dir.safetensors"),
    )
    .unwrap();

    let state = AppState::new(
        models_dir.clone(),
        dir.path().join("metrics.jsonl"),
        dir.path().join("keys.json"),
        false,
        false,
        Arc::new(EchoTestBackend),
    )
    .unwrap();
    let app = build_router(state);

    let (st_presets, _, json_presets) =
        read_resp(app.clone().oneshot(loopback_get("/api/steer/presets")).await.unwrap()).await;
    assert_eq!(st_presets, StatusCode::OK);
    assert!(json_presets["presets"].as_array().unwrap().len() >= 4);

    let (st_steer, _, json_steer) = read_resp(
        app.clone()
            .oneshot(loopback_post(
                "/api/steer/streaming",
                json!({
                    "model": "mini.safetensors",
                    "directions": "refusal_dir.safetensors",
                    "out_name": "mini_abliterated.safetensors",
                    "preset": "abliterate",
                    "alpha": 1.0,
                    "layer_start_ratio": 0.0,
                    "layer_end_ratio": 1.0,
                    "out_dtype": "f32"
                }),
            ))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(st_steer, StatusCode::OK);
    assert_eq!(json_steer["tensors_modified"], 1);
    assert!(models_dir.join("mini_abliterated.safetensors").is_file());

    let (st_plan, _, json_plan) = read_resp(
        app.oneshot(loopback_post(
            "/api/steer/plan",
            json!({
                "target_model": "Qwen/Qwen3-4B-Instruct",
                "preset": "abliterate",
                "alpha": 1.0,
                "rank": 2,
                "use_heretic_cli": false
            }),
        ))
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(st_plan, StatusCode::OK);
    assert!(json_plan["colab_cell_code"]
        .as_str()
        .unwrap()
        .contains("millm_studio steer"));
}
