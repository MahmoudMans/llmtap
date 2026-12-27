use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, LlmtapError>;

#[derive(Debug, Error)]
pub enum LlmtapError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("refusing to bind non-loopback address '{bind}' without --allow-lan")]
    UnsafeBindAddress { bind: String },

    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("no healthy backends available: {0}")]
    NoHealthyBackends(String),

    #[error("upstream returned HTTP {status}: {body}")]
    UpstreamHttp { status: u16, body: String },

    #[error("upstream transport error: {0}")]
    UpstreamTransport(String),

    #[error("upstream timeout: {0}")]
    UpstreamTimeout(String),

    #[error("storage error: {0}")]
    Storage(String),

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("HTTP client error: {0}")]
    HttpClient(#[from] reqwest::Error),

    #[error("not implemented: {0}")]
    NotImplemented(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl LlmtapError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::Config(_) | Self::Storage(_) | Self::Serialization(_) | Self::Io(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
            Self::UnsafeBindAddress { .. } | Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::NoHealthyBackends(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::UpstreamHttp { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY)
            }
            Self::UpstreamTransport(_) => StatusCode::BAD_GATEWAY,
            Self::UpstreamTimeout(_) => StatusCode::GATEWAY_TIMEOUT,
            Self::HttpClient(err) => {
                if err.is_timeout() {
                    StatusCode::GATEWAY_TIMEOUT
                } else {
                    StatusCode::BAD_GATEWAY
                }
            }
            Self::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn error_code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config_error",
            Self::UnsafeBindAddress { .. } => "unsafe_bind_address",
            Self::BadRequest(_) => "bad_request",
            Self::NotFound(_) => "not_found",
            Self::NoHealthyBackends(_) => "no_healthy_backends",
            Self::UpstreamHttp { .. } => "upstream_http_error",
            Self::UpstreamTransport(_) => "upstream_transport_error",
            Self::UpstreamTimeout(_) => "upstream_timeout",
            Self::Storage(_) => "storage_error",
            Self::Serialization(_) => "serialization_error",
            Self::Io(_) => "io_error",
            Self::HttpClient(_) => "http_client_error",
            Self::NotImplemented(_) => "not_implemented",
            Self::Internal(_) => "internal_error",
        }
    }
}

impl IntoResponse for LlmtapError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = json!({
            "error": {
                "message": self.to_string(),
                "type": "llmtap_error",
                "code": self.error_code(),
            }
        });
        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    #[test]
    fn status_codes_and_error_codes_match_expected_mapping() {
        assert_eq!(
            LlmtapError::Config("bad".into()).status_code(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            LlmtapError::UnsafeBindAddress {
                bind: "0.0.0.0:8080".into()
            }
            .status_code(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            LlmtapError::BadRequest("missing model".into()).status_code(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            LlmtapError::NotFound("trace-1".into()).status_code(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            LlmtapError::NoHealthyBackends("all down".into()).status_code(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            LlmtapError::UpstreamHttp {
                status: 503,
                body: "busy".into()
            }
            .status_code(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            LlmtapError::UpstreamHttp {
                status: 9999,
                body: "invalid".into()
            }
            .status_code(),
            StatusCode::BAD_GATEWAY
        );
        assert_eq!(
            LlmtapError::UpstreamTransport("conn reset".into()).status_code(),
            StatusCode::BAD_GATEWAY
        );
        assert_eq!(
            LlmtapError::UpstreamTimeout("timed out".into()).status_code(),
            StatusCode::GATEWAY_TIMEOUT
        );
        assert_eq!(
            LlmtapError::Storage("sqlite err".into()).status_code(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            LlmtapError::NotImplemented("soon".into()).status_code(),
            StatusCode::NOT_IMPLEMENTED
        );
        assert_eq!(
            LlmtapError::Internal("boom".into()).status_code(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[tokio::test]
    async fn into_response_emits_openai_style_json_error() {
        let err = LlmtapError::UnsafeBindAddress {
            bind: "0.0.0.0:8080".into(),
        };
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let bytes = to_bytes(response.into_body(), 1024 * 64)
            .await
            .expect("body bytes");
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).expect("valid json");

        assert_eq!(parsed["error"]["type"], "llmtap_error");
        assert_eq!(parsed["error"]["code"], "unsafe_bind_address");
        let msg = parsed["error"]["message"].as_str().expect("string message");
        assert!(msg.contains("--allow-lan"), "unexpected message: {msg}");
    }
}
