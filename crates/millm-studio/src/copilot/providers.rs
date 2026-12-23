//! Adaptadores de proveedores LLM para el Copiloto BYOK (OpenAI-compatible y Gemini).
//!
//! - Timeout de 60 s por llamada.
//! - Gemini recibe la clave en la cabecera `x-goog-api-key` (nunca en la URL).
//! - Todos los errores redactan el secreto antes de propagarse.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

use crate::secrets::{redact_secrets, validate_provider_name, SecretValue};

pub const PROVIDER_TIMEOUT_SECS: u64 = 60;
pub const DEFAULT_COPILOT_MAX_TOKENS: u32 = 2048;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("Configuracion de proveedor invalida: {0}")]
    Config(String),
    #[error("Error de red consultando al proveedor LLM: {0}")]
    Network(String),
    #[error("El proveedor LLM respondio HTTP {status}: {detail}")]
    Upstream { status: u16, detail: String },
    #[error("Respuesta JSON invalida del proveedor LLM: {0}")]
    InvalidResponse(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_call_id: None,
            tool_name: None,
            tool_calls: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_call_id: None,
            tool_name: None,
            tool_calls: Vec::new(),
        }
    }

    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_name: None,
            tool_calls,
        }
    }

    pub fn tool(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_call_id: Some(tool_call_id.into()),
            tool_name: Some(tool_name.into()),
            tool_calls: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub risk_level: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderReply {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub base_url: Option<String>,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            base_url: None,
        }
    }
}

pub trait LlmProvider: Send + Sync {
    fn provider_name(&self) -> &str;

    fn complete<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        api_key: &'a SecretValue,
    ) -> BoxFuture<'a, Result<ProviderReply, ProviderError>>;
}

pub fn default_base_url_for(provider: &str) -> &'static str {
    match provider {
        "deepseek" => "https://api.deepseek.com/v1",
        "openrouter" => "https://openrouter.ai/api/v1",
        "ollama" => "http://127.0.0.1:11434/v1",
        "gemini" => "https://generativelanguage.googleapis.com/v1beta",
        _ => "https://api.openai.com/v1",
    }
}

pub fn default_model_for(provider: &str) -> &'static str {
    match provider {
        "deepseek" => "deepseek-chat",
        "gemini" => "gemini-2.5-flash",
        "openrouter" => "openai/gpt-4o-mini",
        "ollama" => "llama3.2",
        _ => "gpt-4o-mini",
    }
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "[::1]")
}

pub fn validate_endpoint_url_for_provider(
    provider: &str,
    url: &str,
) -> Result<String, ProviderError> {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(ProviderError::Config(
            "base_url invalida o con espacios".to_string(),
        ));
    }
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return Err(ProviderError::Config(
            "base_url debe incluir esquema https:// (o http:// solo en loopback)".to_string(),
        ));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return Err(ProviderError::Config(
            "base_url contiene una autoridad invalida".to_string(),
        ));
    }
    let lower_auth = authority.to_ascii_lowercase();
    let host = if lower_auth.starts_with('[') {
        let Some(end) = lower_auth.find(']') else {
            return Err(ProviderError::Config(
                "Host IPv6 invalido en base_url".to_string(),
            ));
        };
        let after = &lower_auth[end + 1..];
        if !after.is_empty() {
            let Some(port) = after.strip_prefix(':') else {
                return Err(ProviderError::Config("Puerto invalido en base_url".to_string()));
            };
            if port.is_empty() || port.parse::<u16>().is_err() {
                return Err(ProviderError::Config("Puerto invalido en base_url".to_string()));
            }
        }
        lower_auth[..=end].to_string()
    } else if let Some((h, port)) = lower_auth.split_once(':') {
        if port.is_empty() || port.parse::<u16>().is_err() {
            return Err(ProviderError::Config("Puerto invalido en base_url".to_string()));
        }
        h.to_string()
    } else {
        lower_auth
    };
    if host.is_empty() {
        return Err(ProviderError::Config("Host vacio en base_url".to_string()));
    }
    let is_https = scheme.eq_ignore_ascii_case("https");
    let is_http = scheme.eq_ignore_ascii_case("http");
    let is_local = is_loopback_host(&host);
    if !(is_https || (is_http && is_local)) {
        return Err(ProviderError::Config(
            "base_url debe usar https:// (o http:// exactamente en 127.0.0.1, localhost o [::1])"
                .to_string(),
        ));
    }

    let norm_provider = provider.trim().to_ascii_lowercase();
    let pinned_ok = match norm_provider.as_str() {
        "openai" => host == "api.openai.com" || is_local,
        "deepseek" => host == "api.deepseek.com" || is_local,
        "openrouter" => host == "openrouter.ai" || is_local,
        "gemini" => host == "generativelanguage.googleapis.com" || is_local,
        "ollama" => is_local || is_https,
        _ => true,
    };
    if !pinned_ok {
        return Err(ProviderError::Config(format!(
            "Host '{host}' no permitido para el proveedor '{norm_provider}'; usa 'custom' para endpoints propios"
        )));
    }
    Ok(trimmed.to_string())
}

pub fn build_provider(cfg: &ProviderConfig) -> Result<Arc<dyn LlmProvider>, ProviderError> {
    let norm = validate_provider_name(&cfg.provider)
        .map_err(|e| ProviderError::Config(e.to_string()))?;
    let model = if cfg.model.trim().is_empty() {
        default_model_for(&norm).to_string()
    } else {
        cfg.model.trim().to_string()
    };
    let raw_url = cfg
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_base_url_for(&norm));
    let base_url = validate_endpoint_url_for_provider(&norm, raw_url)?;

    if norm == "gemini" {
        Ok(Arc::new(GeminiProvider { base_url, model }))
    } else {
        Ok(Arc::new(OpenAiCompatProvider {
            provider: norm,
            base_url,
            model,
        }))
    }
}

pub struct OpenAiCompatProvider {
    pub provider: String,
    pub base_url: String,
    pub model: String,
}

impl OpenAiCompatProvider {
    fn build_request_body(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        let msgs: Vec<Value> = messages
            .iter()
            .map(|m| match m.role {
                Role::System => json!({ "role": "system", "content": m.content }),
                Role::User => json!({ "role": "user", "content": m.content }),
                Role::Assistant => {
                    if m.tool_calls.is_empty() {
                        json!({ "role": "assistant", "content": m.content })
                    } else {
                        let tcs: Vec<Value> = m
                            .tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments.to_string()
                                    }
                                })
                            })
                            .collect();
                        let content_val = if m.content.is_empty() {
                            Value::Null
                        } else {
                            Value::String(m.content.clone())
                        };
                        json!({
                            "role": "assistant",
                            "content": content_val,
                            "tool_calls": tcs
                        })
                    }
                }
                Role::Tool => json!({
                    "role": "tool",
                    "tool_call_id": m.tool_call_id.as_deref().unwrap_or("call_0"),
                    "content": m.content
                }),
            })
            .collect();

        let tool_defs: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                    }
                })
            })
            .collect();

        let mut body = json!({
            "model": self.model,
            "messages": msgs,
            "temperature": 0.2,
            "max_tokens": DEFAULT_COPILOT_MAX_TOKENS
        });
        if !tool_defs.is_empty() {
            body["tools"] = Value::Array(tool_defs);
            body["tool_choice"] = Value::String("auto".to_string());
        }
        body
    }
}

pub fn parse_openai_response(body: &Value) -> Result<ProviderReply, ProviderError> {
    let message = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|item| item.get("message"))
        .ok_or_else(|| {
            ProviderError::InvalidResponse(
                "Falta choices[0].message en respuesta OpenAI".to_string(),
            )
        })?;

    let content = message
        .get("content")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());

    let mut tool_calls = Vec::new();
    if let Some(arr) = message.get("tool_calls").and_then(|v| v.as_array()) {
        for (idx, item) in arr.iter().enumerate() {
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{idx}"));
            let func = item.get("function").ok_or_else(|| {
                ProviderError::InvalidResponse("tool_call sin objeto function".to_string())
            })?;
            let name = func
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ProviderError::InvalidResponse("tool_call sin function.name".to_string())
                })?
                .to_string();
            let arguments = match func.get("arguments") {
                Some(Value::String(raw)) => {
                    if raw.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!({ "raw": raw }))
                    }
                }
                Some(Value::Object(map)) => Value::Object(map.clone()),
                _ => json!({}),
            };
            tool_calls.push(ToolCall {
                id,
                name,
                arguments,
            });
        }
    }

    let usage = Usage {
        prompt_tokens: body
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        completion_tokens: body
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
    };

    Ok(ProviderReply {
        content,
        tool_calls,
        usage,
    })
}

impl LlmProvider for OpenAiCompatProvider {
    fn provider_name(&self) -> &str {
        &self.provider
    }

    fn complete<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        api_key: &'a SecretValue,
    ) -> BoxFuture<'a, Result<ProviderReply, ProviderError>> {
        let endpoint = format!("{}/chat/completions", self.base_url);
        let body = self.build_request_body(messages, tools);
        let key_copy = api_key.expose().to_string();

        Box::pin(async move {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(PROVIDER_TIMEOUT_SECS))
                .connect_timeout(Duration::from_secs(10))
                .user_agent(format!("millm-studio/{}", env!("CARGO_PKG_VERSION")))
                .build()
                .map_err(|e| {
                    ProviderError::Network(redact_secrets(&e.to_string(), &[&key_copy]))
                })?;

            let resp = client
                .post(&endpoint)
                .header(reqwest::header::AUTHORIZATION, format!("Bearer {key_copy}"))
                .json(&body)
                .send()
                .await
                .map_err(|e| {
                    ProviderError::Network(redact_secrets(&e.to_string(), &[&key_copy]))
                })?;

            let status = resp.status();
            let raw_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                let safe_detail = redact_secrets(
                    &raw_text.chars().take(240).collect::<String>(),
                    &[&key_copy],
                );
                return Err(ProviderError::Upstream {
                    status: status.as_u16(),
                    detail: safe_detail,
                });
            }
            let parsed: Value = serde_json::from_str(&raw_text).map_err(|e| {
                ProviderError::InvalidResponse(redact_secrets(&e.to_string(), &[&key_copy]))
            })?;
            parse_openai_response(&parsed)
        })
    }
}

pub struct GeminiProvider {
    pub base_url: String,
    pub model: String,
}

impl GeminiProvider {
    fn build_request_body(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        let mut system_parts = Vec::new();
        let mut contents = Vec::new();

        for m in messages {
            match m.role {
                Role::System => {
                    if !m.content.trim().is_empty() {
                        system_parts.push(json!({ "text": m.content }));
                    }
                }
                Role::User => {
                    contents.push(json!({
                        "role": "user",
                        "parts": [{ "text": m.content }]
                    }));
                }
                Role::Assistant => {
                    let mut parts = Vec::new();
                    if !m.content.trim().is_empty() {
                        parts.push(json!({ "text": m.content }));
                    }
                    for tc in &m.tool_calls {
                        parts.push(json!({
                            "functionCall": {
                                "name": tc.name,
                                "args": tc.arguments
                            }
                        }));
                    }
                    if !parts.is_empty() {
                        contents.push(json!({
                            "role": "model",
                            "parts": parts
                        }));
                    }
                }
                Role::Tool => {
                    let fname = m.tool_name.as_deref().unwrap_or("tool");
                    contents.push(json!({
                        "role": "user",
                        "parts": [{
                            "functionResponse": {
                                "name": fname,
                                "response": { "result": m.content }
                            }
                        }]
                    }));
                }
            }
        }

        let mut body = json!({
            "contents": contents,
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": DEFAULT_COPILOT_MAX_TOKENS
            }
        });
        if !system_parts.is_empty() {
            body["systemInstruction"] = json!({ "parts": system_parts });
        }
        if !tools.is_empty() {
            let decls: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                    })
                })
                .collect();
            body["tools"] = json!([{ "functionDeclarations": decls }]);
        }
        body
    }
}

pub fn parse_gemini_response(body: &Value) -> Result<ProviderReply, ProviderError> {
    let parts = body
        .get("candidates")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|cand| cand.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
        .ok_or_else(|| {
            ProviderError::InvalidResponse(
                "Falta candidates[0].content.parts en respuesta Gemini".to_string(),
            )
        })?;

    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
            if !txt.trim().is_empty() {
                texts.push(txt.to_string());
            }
        }
        if let Some(fc) = part.get("functionCall") {
            let name = fc
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    ProviderError::InvalidResponse("functionCall Gemini sin name".to_string())
                })?
                .to_string();
            let arguments = fc.get("args").cloned().unwrap_or_else(|| json!({}));
            tool_calls.push(ToolCall {
                id: format!("gemini_call_{idx}"),
                name,
                arguments,
            });
        }
    }

    let content = if texts.is_empty() {
        None
    } else {
        Some(texts.join("\n"))
    };

    let usage = Usage {
        prompt_tokens: body
            .get("usageMetadata")
            .and_then(|u| u.get("promptTokenCount"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        completion_tokens: body
            .get("usageMetadata")
            .and_then(|u| u.get("candidatesTokenCount"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
    };

    Ok(ProviderReply {
        content,
        tool_calls,
        usage,
    })
}

impl LlmProvider for GeminiProvider {
    fn provider_name(&self) -> &str {
        "gemini"
    }

    fn complete<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        api_key: &'a SecretValue,
    ) -> BoxFuture<'a, Result<ProviderReply, ProviderError>> {
        let endpoint = format!("{}/models/{}:generateContent", self.base_url, self.model);
        let body = self.build_request_body(messages, tools);
        let key_copy = api_key.expose().to_string();

        Box::pin(async move {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(PROVIDER_TIMEOUT_SECS))
                .connect_timeout(Duration::from_secs(10))
                .user_agent(format!("millm-studio/{}", env!("CARGO_PKG_VERSION")))
                .build()
                .map_err(|e| {
                    ProviderError::Network(redact_secrets(&e.to_string(), &[&key_copy]))
                })?;

            // La clave va en cabecera x-goog-api-key, jamas en query string.
            let resp = client
                .post(&endpoint)
                .header("x-goog-api-key", &key_copy)
                .json(&body)
                .send()
                .await
                .map_err(|e| {
                    ProviderError::Network(redact_secrets(&e.to_string(), &[&key_copy]))
                })?;

            let status = resp.status();
            let raw_text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                let safe_detail = redact_secrets(
                    &raw_text.chars().take(240).collect::<String>(),
                    &[&key_copy],
                );
                return Err(ProviderError::Upstream {
                    status: status.as_u16(),
                    detail: safe_detail,
                });
            }
            let parsed: Value = serde_json::from_str(&raw_text).map_err(|e| {
                ProviderError::InvalidResponse(redact_secrets(&e.to_string(), &[&key_copy]))
            })?;
            parse_gemini_response(&parsed)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_tool_call_and_usage() {
        let payload = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "list_models",
                            "arguments": "{}"
                        }
                    }]
                }
            }],
            "usage": { "prompt_tokens": 120, "completion_tokens": 25 }
        });
        let reply = parse_openai_response(&payload).unwrap();
        assert!(reply.content.is_none());
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].name, "list_models");
        assert_eq!(reply.usage.prompt_tokens, 120);
        assert_eq!(reply.usage.completion_tokens, 25);
    }

    #[test]
    fn parses_gemini_function_call_and_text() {
        let payload = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Voy a inspeccionar el hardware." },
                        { "functionCall": { "name": "inspect_hardware", "args": {} } }
                    ]
                }
            }],
            "usageMetadata": { "promptTokenCount": 90, "candidatesTokenCount": 18 }
        });
        let reply = parse_gemini_response(&payload).unwrap();
        assert_eq!(
            reply.content.as_deref(),
            Some("Voy a inspeccionar el hardware.")
        );
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].name, "inspect_hardware");
        assert_eq!(reply.usage.prompt_tokens, 90);
        assert_eq!(reply.usage.completion_tokens, 18);
    }

    #[test]
    fn rejects_non_https_remote_base_url() {
        let cfg = ProviderConfig {
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            base_url: Some("http://attacker.example.com/v1".to_string()),
        };
        assert!(build_provider(&cfg).is_err());

        let prefix_spoof = ProviderConfig {
            provider: "custom".to_string(),
            model: "m".to_string(),
            base_url: Some("http://localhost.attacker.example/v1".to_string()),
        };
        assert!(build_provider(&prefix_spoof).is_err());

        let ip_spoof = ProviderConfig {
            provider: "custom".to_string(),
            model: "m".to_string(),
            base_url: Some("http://127.0.0.1.attacker.example/v1".to_string()),
        };
        assert!(build_provider(&ip_spoof).is_err());

        let wrong_host_for_openai = ProviderConfig {
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            base_url: Some("https://attacker.example/v1".to_string()),
        };
        assert!(build_provider(&wrong_host_for_openai).is_err());

        let valid_local = ProviderConfig {
            provider: "ollama".to_string(),
            model: "llama3.2".to_string(),
            base_url: Some("http://127.0.0.1:11434/v1".to_string()),
        };
        assert!(build_provider(&valid_local).is_ok());
    }
}
