//! Verificación de actualizaciones contra GitHub Releases.
//!
//! El chequeo es explícito (lo dispara el botón “Buscar actualización” de la Web UI):
//! no hay telemetría ni consultas periódicas en segundo plano. Solo se hace un
//! `GET` a la API pública de GitHub con el `User-Agent` del binario.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// URL por defecto de la última release publicada del repo.
pub const GITHUB_LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/valentinoflores09ar-tech/MiLLM-Studio/releases/latest";

#[derive(Debug, Error)]
pub enum UpdateCheckError {
    #[error("no se pudo consultar GitHub Releases: {0}")]
    Network(String),
    #[error("respuesta inválida de GitHub Releases: {0}")]
    InvalidResponse(String),
    #[error("GitHub Releases respondió HTTP {0}")]
    Upstream(u16),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub latest_version: Option<String>,
    pub latest_tag: Option<String>,
    pub update_available: bool,
    /// `update_available` | `up_to_date` | `no_releases`
    pub status: String,
    pub release_name: Option<String>,
    pub release_url: Option<String>,
    pub published_at: Option<String>,
    pub notes: Option<String>,
    pub assets: Vec<ReleaseAsset>,
}

impl UpdateCheckResult {
    fn without_release(current_version: &str) -> Self {
        Self {
            current_version: current_version.to_string(),
            latest_version: None,
            latest_tag: None,
            update_available: false,
            status: "no_releases".to_string(),
            release_name: None,
            release_url: None,
            published_at: None,
            notes: None,
            assets: Vec::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    html_url: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

/// Acepta `v2.0.0-alpha.1`, `V2.0.0` o `2.0.0` y devuelve la versión semver.
pub fn parse_version(raw: &str) -> Option<semver::Version> {
    let trimmed = raw.trim();
    let without_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    semver::Version::parse(without_v).ok()
}

/// Devuelve `true` si `latest` es estrictamente más nueva que `current`.
pub fn is_newer_version(current: &str, latest: &str) -> Result<bool, UpdateCheckError> {
    let current_v = parse_version(current).ok_or_else(|| {
        UpdateCheckError::InvalidResponse(format!("versión actual inválida: {current}"))
    })?;
    let latest_v = parse_version(latest).ok_or_else(|| {
        UpdateCheckError::InvalidResponse(format!("versión remota inválida: {latest}"))
    })?;
    Ok(latest_v > current_v)
}

fn result_from_release(
    current_version: &str,
    release: GithubRelease,
) -> Result<UpdateCheckResult, UpdateCheckError> {
    let current_v = parse_version(current_version).ok_or_else(|| {
        UpdateCheckError::InvalidResponse(format!("versión actual inválida: {current_version}"))
    })?;
    let latest_v = parse_version(&release.tag_name).ok_or_else(|| {
        UpdateCheckError::InvalidResponse(format!("tag de release inválido: {}", release.tag_name))
    })?;
    let update_available = latest_v > current_v;
    let status = if update_available {
        "update_available"
    } else {
        "up_to_date"
    };
    Ok(UpdateCheckResult {
        current_version: current_version.to_string(),
        latest_version: Some(latest_v.to_string()),
        latest_tag: Some(release.tag_name),
        update_available,
        status: status.to_string(),
        release_name: release.name,
        release_url: release.html_url,
        published_at: release.published_at,
        notes: release.body,
        assets: release
            .assets
            .into_iter()
            .map(|a| ReleaseAsset {
                name: a.name,
                download_url: a.browser_download_url,
                size: a.size,
            })
            .collect(),
    })
}

/// Consulta `api_url` (por defecto la última release del repo) y la compara con
/// `current_version`. Un 404 de GitHub significa que todavía no hay releases publicadas.
pub async fn check_for_update(
    current_version: &str,
    api_url: &str,
) -> Result<UpdateCheckResult, UpdateCheckError> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(8))
        .connect_timeout(std::time::Duration::from_secs(5))
        .user_agent(format!("millm-studio/{current_version}"))
        .build()
        .map_err(|e| UpdateCheckError::Network(e.to_string()))?;

    let response = client
        .get(api_url)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .send()
        .await
        .map_err(|e| UpdateCheckError::Network(e.to_string()))?;

    let status = response.status();
    if status == reqwest::StatusCode::NOT_FOUND {
        return Ok(UpdateCheckResult::without_release(current_version));
    }
    if !status.is_success() {
        return Err(UpdateCheckError::Upstream(status.as_u16()));
    }

    let release: GithubRelease = response
        .json()
        .await
        .map_err(|e| UpdateCheckError::InvalidResponse(e.to_string()))?;
    result_from_release(current_version, release)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_version_accepts_v_prefix_and_pre_releases() {
        assert_eq!(
            parse_version("v2.0.0-alpha.1").unwrap().to_string(),
            "2.0.0-alpha.1"
        );
        assert_eq!(parse_version("V1.2.3").unwrap().to_string(), "1.2.3");
        assert_eq!(parse_version(" 0.9.0 ").unwrap().to_string(), "0.9.0");
        assert!(parse_version("no-es-version").is_none());
    }

    #[test]
    fn newer_version_ordering() {
        assert!(is_newer_version("2.0.0-alpha.1", "v2.0.0-alpha.2").unwrap());
        assert!(is_newer_version("2.0.0-alpha.1", "2.0.0").unwrap());
        assert!(is_newer_version("1.0.0", "1.0.1").unwrap());
        assert!(!is_newer_version("2.0.0-alpha.1", "v2.0.0-alpha.1").unwrap());
        assert!(!is_newer_version("2.0.0", "2.0.0-alpha.1").unwrap());
        assert!(!is_newer_version("1.1.0", "1.0.9").unwrap());
        assert!(is_newer_version("2.0.0-alpha.1", "basura").is_err());
    }

    #[test]
    fn release_result_maps_github_payload() {
        let raw = r#"{
            "tag_name": "v2.0.0-alpha.2",
            "name": "MiLLM-Studio 2.0.0-alpha.2",
            "html_url": "https://github.com/valentinoflores09ar-tech/MiLLM-Studio/releases/tag/v2.0.0-alpha.2",
            "body": "Notas de la release",
            "published_at": "2026-12-20T12:00:00Z",
            "assets": [
                {
                    "name": "millm-windows-x64-portable.exe",
                    "browser_download_url": "https://example.invalid/millm.exe",
                    "size": 123456
                }
            ]
        }"#;
        let release: GithubRelease = serde_json::from_str(raw).unwrap();
        let result = result_from_release("2.0.0-alpha.1", release).unwrap();
        assert_eq!(result.status, "update_available");
        assert!(result.update_available);
        assert_eq!(result.latest_version.as_deref(), Some("2.0.0-alpha.2"));
        assert_eq!(result.latest_tag.as_deref(), Some("v2.0.0-alpha.2"));
        assert_eq!(result.assets.len(), 1);
        assert_eq!(result.assets[0].name, "millm-windows-x64-portable.exe");
        assert_eq!(result.notes.as_deref(), Some("Notas de la release"));
    }

    #[test]
    fn same_or_older_release_is_up_to_date() {
        let raw = r#"{"tag_name": "v2.0.0-alpha.1"}"#;
        let release: GithubRelease = serde_json::from_str(raw).unwrap();
        let result = result_from_release("2.0.0-alpha.1", release).unwrap();
        assert_eq!(result.status, "up_to_date");
        assert!(!result.update_available);
        assert!(result.assets.is_empty());
    }

    #[test]
    fn no_releases_result_is_well_formed() {
        let result = UpdateCheckResult::without_release("2.0.0-alpha.1");
        assert_eq!(result.status, "no_releases");
        assert!(!result.update_available);
        assert!(result.latest_version.is_none());
    }
}
