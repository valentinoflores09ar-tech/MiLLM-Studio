//! Autenticacion unificada de `millm.exe` contra el proyecto Firebase de `MiLLM-Web`
//! (`millm-studio-web`).
//!
//! - Comparte exactamente la misma cuenta de usuario que `MiLLM-Web`:
//!   1. Ingreso y registro directo con Email + Contrasena via Firebase Identity Toolkit REST.
//!   2. Ingreso con Google / navegador mediante puente loopback o pegado de token verificado
//!      contra `accounts:lookup`.
//! - Guarda la sesion unicamente en `SecretStore` (`Windows Credential Manager` en Windows,
//!   archivo `0600` en Linux, `InMemorySecretStore` en tests).
//! - Ningun `id_token`, `refresh_token` ni contrasena se escribe en logs ni se devuelve al cliente.

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use subtle::ConstantTimeEq;
use thiserror::Error;

use crate::secrets::{SecretStore, SecretValue};

/// Configuracion publica del proyecto web Firebase `millm-studio-web`
/// (identificador publico de cliente web, igual que en `MiLLM-Web/js/firebase-config.js`).
pub const FIREBASE_PROJECT_ID: &str = "millm-studio-web";
pub const FIREBASE_WEB_API_KEY: &str = "AIzaSyC26Px4RVgsyAwLaMzMp3Bcgs_kIbx5kF4";
pub const FIREBASE_WEB_APP_URL: &str = "https://millm-studio-web.web.app/app.html";
pub const DEFAULT_IDENTITY_BASE_URL: &str = "https://identitytoolkit.googleapis.com/v1";
pub const DEFAULT_SECURETOKEN_BASE_URL: &str = "https://securetoken.googleapis.com/v1";

const SESSION_SECRET_PROVIDER: &str = "firebase_session";
const BROWSER_NONCE_TTL_SECS: u64 = 300;

#[derive(Debug, Error)]
pub enum FirebaseAuthError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    Unauthorized(String),
    #[error("Error de red consultando Firebase Auth: {0}")]
    Network(String),
    #[error("Error guardando sesion segura: {0}")]
    Storage(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthUserView {
    pub authenticated: bool,
    pub uid: Option<String>,
    pub email: Option<String>,
    pub display_name: Option<String>,
    pub provider_method: Option<String>,
    pub project_id: String,
    pub cached_offline: bool,
}

impl AuthUserView {
    pub fn signed_out() -> Self {
        Self {
            authenticated: false,
            uid: None,
            email: None,
            display_name: None,
            provider_method: None,
            project_id: FIREBASE_PROJECT_ID.to_string(),
            cached_offline: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredFirebaseSession {
    uid: String,
    email: String,
    display_name: Option<String>,
    provider_method: String,
    id_token: String,
    refresh_token: Option<String>,
    expires_at_unix: u64,
}

#[derive(Debug, Clone)]
struct PendingBrowserLogin {
    nonce: String,
    expires_at_unix: u64,
}

#[derive(Debug, Deserialize)]
pub struct EmailLoginRequest {
    pub email: String,
    pub password: String,
}

#[derive(Debug, Deserialize)]
pub struct EmailRegisterRequest {
    pub email: String,
    pub password: String,
    #[serde(default)]
    pub display_name: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct IdTokenLoginRequest {
    pub id_token: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub nonce: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BrowserLoginChallenge {
    pub nonce: String,
    pub expires_in_secs: u64,
    pub web_login_url: String,
    pub instructions: String,
}

pub struct FirebaseAuthManager {
    identity_base_url: String,
    securetoken_base_url: String,
    api_key: String,
    pending_browser: Mutex<Option<PendingBrowserLogin>>,
}

impl Default for FirebaseAuthManager {
    fn default() -> Self {
        Self::new()
    }
}

impl FirebaseAuthManager {
    pub fn new() -> Self {
        Self {
            identity_base_url: DEFAULT_IDENTITY_BASE_URL.to_string(),
            securetoken_base_url: DEFAULT_SECURETOKEN_BASE_URL.to_string(),
            api_key: FIREBASE_WEB_API_KEY.to_string(),
            pending_browser: Mutex::new(None),
        }
    }

    pub fn with_endpoints(
        mut self,
        identity_base_url: impl Into<String>,
        securetoken_base_url: impl Into<String>,
    ) -> Self {
        self.identity_base_url = identity_base_url.into().trim_end_matches('/').to_string();
        self.securetoken_base_url = securetoken_base_url
            .into()
            .trim_end_matches('/')
            .to_string();
        self
    }

    fn build_http_client(&self) -> Result<reqwest::Client, FirebaseAuthError> {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| FirebaseAuthError::Network(e.to_string()))
    }

    fn load_stored_session(
        &self,
        secrets: &Arc<dyn SecretStore>,
    ) -> Result<Option<StoredFirebaseSession>, FirebaseAuthError> {
        let Some(raw) = secrets
            .get_secret(SESSION_SECRET_PROVIDER)
            .map_err(|e| FirebaseAuthError::Storage(e.to_string()))?
        else {
            return Ok(None);
        };
        match serde_json::from_str::<StoredFirebaseSession>(raw.expose()) {
            Ok(sess) if !sess.uid.trim().is_empty() => Ok(Some(sess)),
            _ => Ok(None),
        }
    }

    fn save_stored_session(
        &self,
        secrets: &Arc<dyn SecretStore>,
        sess: &StoredFirebaseSession,
    ) -> Result<(), FirebaseAuthError> {
        let encoded = serde_json::to_string(sess)
            .map_err(|e| FirebaseAuthError::Storage(e.to_string()))?;
        let val = SecretValue::new(encoded)
            .map_err(|e| FirebaseAuthError::Storage(e.to_string()))?;
        secrets
            .set_secret(SESSION_SECRET_PROVIDER, &val)
            .map_err(|e| FirebaseAuthError::Storage(e.to_string()))
    }

    pub fn logout(&self, secrets: &Arc<dyn SecretStore>) -> Result<AuthUserView, FirebaseAuthError> {
        secrets
            .delete_secret(SESSION_SECRET_PROVIDER)
            .map_err(|e| FirebaseAuthError::Storage(e.to_string()))?;
        let mut guard = self
            .pending_browser
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = None;
        Ok(AuthUserView::signed_out())
    }

    pub async fn current_status(
        &self,
        secrets: &Arc<dyn SecretStore>,
    ) -> Result<AuthUserView, FirebaseAuthError> {
        let Some(mut sess) = self.load_stored_session(secrets)? else {
            return Ok(AuthUserView::signed_out());
        };

        let now = unix_now();
        let mut cached_offline = false;
        if now + 60 >= sess.expires_at_unix {
            if let Some(ref rt) = sess.refresh_token.clone() {
                match self.refresh_id_token(rt).await {
                    Ok((new_id, new_rt, expires_in)) => {
                        sess.id_token = new_id;
                        sess.refresh_token = Some(new_rt);
                        sess.expires_at_unix = now.saturating_add(expires_in);
                        let _ = self.save_stored_session(secrets, &sess);
                    }
                    Err(FirebaseAuthError::Unauthorized(_)) => {
                        let _ = self.logout(secrets);
                        return Ok(AuthUserView::signed_out());
                    }
                    Err(_) => {
                        cached_offline = true;
                    }
                }
            } else {
                cached_offline = true;
            }
        }

        Ok(session_to_view(&sess, cached_offline))
    }

    pub async fn require_authenticated(
        &self,
        secrets: &Arc<dyn SecretStore>,
    ) -> Result<AuthUserView, FirebaseAuthError> {
        let view = self.current_status(secrets).await?;
        if !view.authenticated {
            return Err(FirebaseAuthError::Unauthorized(
                "Debes iniciar sesion con tu cuenta de MiLLM Studio para entrenar o crear modelos."
                    .to_string(),
            ));
        }
        Ok(view)
    }

    pub async fn login_with_email(
        &self,
        req: &EmailLoginRequest,
        secrets: &Arc<dyn SecretStore>,
    ) -> Result<AuthUserView, FirebaseAuthError> {
        let email = validate_email(&req.email)?;
        if req.password.is_empty() {
            return Err(FirebaseAuthError::InvalidInput(
                "Escribi tu contrasena.".to_string(),
            ));
        }

        let url = format!(
            "{}/accounts:signInWithPassword?key={}",
            self.identity_base_url, self.api_key
        );
        let client = self.build_http_client()?;
        let resp = client
            .post(&url)
            .json(&json!({
                "email": email,
                "password": req.password,
                "returnSecureToken": true
            }))
            .send()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        if !status.is_success() {
            return Err(map_firebase_error(&body));
        }

        let sess = parse_identity_response(&body, "email")?;
        self.save_stored_session(secrets, &sess)?;
        Ok(session_to_view(&sess, false))
    }

    pub async fn register_with_email(
        &self,
        req: &EmailRegisterRequest,
        secrets: &Arc<dyn SecretStore>,
    ) -> Result<AuthUserView, FirebaseAuthError> {
        let email = validate_email(&req.email)?;
        if req.password.chars().count() < 6 {
            return Err(FirebaseAuthError::InvalidInput(
                "La contrasena debe tener al menos 6 caracteres.".to_string(),
            ));
        }

        let url = format!(
            "{}/accounts:signUp?key={}",
            self.identity_base_url, self.api_key
        );
        let client = self.build_http_client()?;
        let resp = client
            .post(&url)
            .json(&json!({
                "email": email,
                "password": req.password,
                "returnSecureToken": true
            }))
            .send()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        if !status.is_success() {
            return Err(map_firebase_error(&body));
        }

        let mut sess = parse_identity_response(&body, "email")?;

        if let Some(raw_name) = req.display_name.as_deref() {
            let clean_name: String = raw_name.trim().chars().take(64).collect();
            if !clean_name.is_empty() {
                let update_url = format!(
                    "{}/accounts:update?key={}",
                    self.identity_base_url, self.api_key
                );
                let _ = client
                    .post(&update_url)
                    .json(&json!({
                        "idToken": sess.id_token,
                        "displayName": clean_name,
                        "returnSecureToken": false
                    }))
                    .send()
                    .await;
                sess.display_name = Some(clean_name);
            }
        }

        self.save_stored_session(secrets, &sess)?;
        Ok(session_to_view(&sess, false))
    }

    /// Inicia un desafio de vinculacion con el navegador (para cuentas con Google Sign-In en `MiLLM-Web`).
    pub fn start_browser_login(&self) -> BrowserLoginChallenge {
        let mut bytes = [0u8; 16];
        OsRng.fill_bytes(&mut bytes);
        let nonce: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let expires_at_unix = unix_now().saturating_add(BROWSER_NONCE_TTL_SECS);
        {
            let mut guard = self
                .pending_browser
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *guard = Some(PendingBrowserLogin {
                nonce: nonce.clone(),
                expires_at_unix,
            });
        }
        let web_login_url = format!("{FIREBASE_WEB_APP_URL}?desktop_nonce={nonce}");
        BrowserLoginChallenge {
            nonce,
            expires_in_secs: BROWSER_NONCE_TTL_SECS,
            web_login_url,
            instructions: "Inicia sesion con Google en MiLLM-Web y pega el token de vinculacion (o ingresa directo con Email y Contrasena).".to_string(),
        }
    }

    /// Verifica un `id_token` emitido por Firebase (`Google` o `MiLLM-Web`) contra `accounts:lookup`.
    pub async fn login_with_id_token(
        &self,
        req: &IdTokenLoginRequest,
        secrets: &Arc<dyn SecretStore>,
    ) -> Result<AuthUserView, FirebaseAuthError> {
        let token = req.id_token.trim();
        if token.len() < 16 {
            return Err(FirebaseAuthError::InvalidInput(
                "El token de sesion de Firebase es invalido.".to_string(),
            ));
        }

        if let Some(trimmed) = req
            .nonce
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let mut guard = self
                .pending_browser
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref pending) = *guard {
                if unix_now() > pending.expires_at_unix {
                    *guard = None;
                    return Err(FirebaseAuthError::Unauthorized(
                        "El intento de login en navegador expiro. Inicia uno nuevo.".to_string(),
                    ));
                }
                let ok: bool = pending.nonce.as_bytes().ct_eq(trimmed.as_bytes()).into();
                if !ok {
                    return Err(FirebaseAuthError::Unauthorized(
                        "El codigo de estado del navegador no coincide.".to_string(),
                    ));
                }
                *guard = None;
            }
        }

        let url = format!(
            "{}/accounts:lookup?key={}",
            self.identity_base_url, self.api_key
        );
        let client = self.build_http_client()?;
        let resp = client
            .post(&url)
            .json(&json!({ "idToken": token }))
            .send()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        if !status.is_success() {
            return Err(map_firebase_error(&body));
        }

        let user_obj = body
            .get("users")
            .and_then(|u| u.as_array())
            .and_then(|arr| arr.first())
            .ok_or_else(|| {
                FirebaseAuthError::Unauthorized(
                    "Firebase no devolvio un usuario valido para ese token.".to_string(),
                )
            })?;

        let uid = user_obj
            .get("localId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if uid.is_empty() {
            return Err(FirebaseAuthError::Unauthorized(
                "Token de Firebase sin UID valido.".to_string(),
            ));
        }
        let email = user_obj
            .get("email")
            .and_then(Value::as_str)
            .unwrap_or("usuario@millm")
            .to_string();
        let display_name = user_obj
            .get("displayName")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let sess = StoredFirebaseSession {
            uid,
            email,
            display_name,
            provider_method: "google_or_token".to_string(),
            id_token: token.to_string(),
            refresh_token: req
                .refresh_token
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            expires_at_unix: unix_now().saturating_add(3600),
        };
        self.save_stored_session(secrets, &sess)?;
        Ok(session_to_view(&sess, false))
    }

    async fn refresh_id_token(
        &self,
        refresh_token: &str,
    ) -> Result<(String, String, u64), FirebaseAuthError> {
        let url = format!(
            "{}/token?key={}",
            self.securetoken_base_url, self.api_key
        );
        let client = self.build_http_client()?;
        let resp = client
            .post(&url)
            .json(&json!({
                "grant_type": "refresh_token",
                "refresh_token": refresh_token
            }))
            .send()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| FirebaseAuthError::Network(sanitize_err(&e.to_string(), &self.api_key)))?;

        if !status.is_success() {
            return Err(FirebaseAuthError::Unauthorized(
                "La sesion expiro; volve a iniciar sesion.".to_string(),
            ));
        }

        let new_id = body
            .get("id_token")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let new_rt = body
            .get("refresh_token")
            .and_then(Value::as_str)
            .unwrap_or(refresh_token)
            .to_string();
        let expires_in = body
            .get("expires_in")
            .and_then(|v| {
                v.as_str()
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| v.as_u64())
            })
            .unwrap_or(3600);

        if new_id.is_empty() {
            return Err(FirebaseAuthError::Unauthorized(
                "Respuesta invalida al renovar token.".to_string(),
            ));
        }
        Ok((new_id, new_rt, expires_in))
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn validate_email(raw: &str) -> Result<String, FirebaseAuthError> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let Some((local, domain)) = trimmed.split_once('@') else {
        return Err(FirebaseAuthError::InvalidInput(
            "Ingresa un email valido.".to_string(),
        ));
    };
    if local.is_empty() || domain.len() < 3 || !domain.contains('.') || trimmed.len() > 160 {
        return Err(FirebaseAuthError::InvalidInput(
            "Ingresa un email valido.".to_string(),
        ));
    }
    Ok(trimmed)
}

fn sanitize_err(msg: &str, api_key: &str) -> String {
    if api_key.len() >= 4 {
        msg.replace(api_key, "[FIREBASE_KEY]")
    } else {
        msg.to_string()
    }
}

fn map_firebase_error(body: &Value) -> FirebaseAuthError {
    let raw_code = body
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("AUTH_ERROR");
    let code = raw_code.split(':').next().unwrap_or(raw_code).trim();
    match code {
        "INVALID_EMAIL" => FirebaseAuthError::InvalidInput("El email no es valido.".to_string()),
        "MISSING_PASSWORD" => {
            FirebaseAuthError::InvalidInput("Escribi tu contrasena.".to_string())
        }
        "WEAK_PASSWORD" => FirebaseAuthError::InvalidInput(
            "La contrasena es muy corta (minimo 6 caracteres).".to_string(),
        ),
        "EMAIL_EXISTS" => FirebaseAuthError::InvalidInput(
            "Ese email ya tiene cuenta en MiLLM-Web. Usa Iniciar sesion.".to_string(),
        ),
        "EMAIL_NOT_FOUND" | "INVALID_PASSWORD" | "INVALID_LOGIN_CREDENTIALS" => {
            FirebaseAuthError::Unauthorized("Email o contrasena incorrectos.".to_string())
        }
        "USER_DISABLED" => {
            FirebaseAuthError::Unauthorized("Esta cuenta fue deshabilitada.".to_string())
        }
        "TOO_MANY_ATTEMPTS_TRY_LATER" => FirebaseAuthError::Unauthorized(
            "Demasiados intentos seguidos. Espera unos minutos.".to_string(),
        ),
        "INVALID_ID_TOKEN" | "TOKEN_EXPIRED" => FirebaseAuthError::Unauthorized(
            "El token de sesion expiro o no es valido.".to_string(),
        ),
        _ => FirebaseAuthError::Unauthorized(format!("No se pudo autenticar ({code}).")),
    }
}

fn parse_identity_response(
    body: &Value,
    method: &str,
) -> Result<StoredFirebaseSession, FirebaseAuthError> {
    let uid = body
        .get("localId")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let id_token = body
        .get("idToken")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if uid.is_empty() || id_token.is_empty() {
        return Err(FirebaseAuthError::Unauthorized(
            "Respuesta incompleta de Firebase Auth.".to_string(),
        ));
    }
    let email = body
        .get("email")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let display_name = body
        .get("displayName")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let refresh_token = body
        .get("refreshToken")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let expires_in = body
        .get("expiresIn")
        .and_then(|v| {
            v.as_str()
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| v.as_u64())
        })
        .unwrap_or(3600);

    Ok(StoredFirebaseSession {
        uid,
        email,
        display_name,
        provider_method: method.to_string(),
        id_token,
        refresh_token,
        expires_at_unix: unix_now().saturating_add(expires_in),
    })
}

fn session_to_view(sess: &StoredFirebaseSession, cached_offline: bool) -> AuthUserView {
    AuthUserView {
        authenticated: true,
        uid: Some(sess.uid.clone()),
        email: Some(sess.email.clone()),
        display_name: sess.display_name.clone(),
        provider_method: Some(sess.provider_method.clone()),
        project_id: FIREBASE_PROJECT_ID.to_string(),
        cached_offline,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::InMemorySecretStore;

    #[tokio::test]
    async fn signed_out_by_default_and_rejects_require_authenticated() {
        let mgr = FirebaseAuthManager::new();
        let store: Arc<dyn SecretStore> = Arc::new(InMemorySecretStore::new());
        let st = mgr.current_status(&store).await.unwrap();
        assert!(!st.authenticated);
        assert!(mgr.require_authenticated(&store).await.is_err());
    }

    #[test]
    fn validates_email_and_creates_browser_challenge() {
        assert!(validate_email("valen@example.com").is_ok());
        assert!(validate_email("no-arroba").is_err());
        let mgr = FirebaseAuthManager::new();
        let ch = mgr.start_browser_login();
        assert_eq!(ch.nonce.len(), 32);
        assert!(ch.web_login_url.contains(&ch.nonce));
    }
}
