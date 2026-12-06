//! Optional deployment-level Bearer API key authentication (`GPT_SOVITS_API_KEY`).

use super::response::json_error;
use axum::{
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::Next,
    response::Response,
};
use rand::RngCore;
use sha2::{Digest, Sha256};
use std::{fmt, sync::Arc};

pub(crate) const API_KEY_ENV: &str = "GPT_SOVITS_API_KEY";

const UNAUTHORIZED_MESSAGE: &str = "Unauthorized: missing or invalid Bearer API key";

/// Deployment-level Bearer key verifier.
///
/// Stores only a per-process random salt and SHA-256 digest so the raw secret
/// is neither retained in heap memory nor compared with length-leaking timing.
#[derive(Clone)]
pub(super) struct ApiKey {
    inner: Arc<ApiKeyInner>,
}

struct ApiKeyInner {
    salt: [u8; 32],
    digest: [u8; 32],
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey([REDACTED])")
    }
}

impl ApiKey {
    /// Parse an optional raw `GPT_SOVITS_API_KEY` value.
    ///
    /// `None` or an empty string disables authentication. Non-empty values that
    /// are blank, have leading/trailing whitespace, or contain ASCII control
    /// characters are rejected so misconfigured secrets fail fast at startup.
    pub(super) fn parse(raw: Option<&str>) -> Result<Option<Self>, String> {
        let Some(value) = raw else {
            return Ok(None);
        };
        if value.is_empty() {
            return Ok(None);
        }
        if value.trim() != value || value.bytes().any(|b| b.is_ascii_control()) {
            return Err(format!(
                "{API_KEY_ENV} must not contain leading/trailing whitespace or control characters"
            ));
        }

        let mut salt = [0u8; 32];
        rand::rng().fill_bytes(&mut salt);
        let digest = salted_digest(&salt, value.as_bytes());
        Ok(Some(Self {
            inner: Arc::new(ApiKeyInner { salt, digest }),
        }))
    }

    pub(super) fn matches(&self, token: &str) -> bool {
        let provided = salted_digest(&self.inner.salt, token.as_bytes());
        constant_time_eq_32(&self.inner.digest, &provided)
    }

    pub(super) fn authorize_headers(&self, headers: &HeaderMap) -> bool {
        let mut values = headers.get_all(header::AUTHORIZATION).iter();
        let Some(first) = values.next() else {
            return false;
        };
        if values.next().is_some() {
            return false;
        }
        let Ok(raw) = first.to_str() else {
            return false;
        };
        let Some((scheme, rest)) = raw.split_once(' ') else {
            return false;
        };
        if !scheme.eq_ignore_ascii_case("bearer") {
            return false;
        }
        let token = rest.trim_start_matches(' ');
        if token.is_empty() {
            return false;
        }
        self.matches(token)
    }
}

fn salted_digest(salt: &[u8; 32], secret: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(salt);
    hasher.update(secret);
    hasher.finalize().into()
}

fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

fn unauthorized_response() -> Response<Body> {
    let mut response = json_error(StatusCode::UNAUTHORIZED, UNAUTHORIZED_MESSAGE);
    response.headers_mut().insert(
        header::WWW_AUTHENTICATE,
        header::HeaderValue::from_static("Bearer"),
    );
    response
}

pub(super) async fn require_bearer_auth(
    State(api_key): State<Option<ApiKey>>,
    request: Request,
    next: Next,
) -> Response<Body> {
    if let Some(expected) = api_key.as_ref()
        && !expected.authorize_headers(request.headers())
    {
        return unauthorized_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn empty_or_missing_env_disables_auth() {
        assert!(ApiKey::parse(None).unwrap().is_none());
        assert!(ApiKey::parse(Some("")).unwrap().is_none());
    }

    #[test]
    fn rejects_whitespace_and_control_characters_without_leaking_secret() {
        for bad in [
            "   ", " secret", "secret ", "sec\nret", "sec\rret", "sec\0ret",
        ] {
            let err = ApiKey::parse(Some(bad)).unwrap_err();
            assert!(err.contains(API_KEY_ENV), "{err}");
            assert!(!err.contains("secret"), "error must not echo secret: {err}");
        }
    }

    #[test]
    fn debug_representation_redacts_secret() {
        let key = ApiKey::parse(Some("super-secret-value")).unwrap().unwrap();
        let formatted = format!("{key:?}");
        assert_eq!(formatted, "ApiKey([REDACTED])");
        assert!(!formatted.contains("super-secret-value"));
    }

    #[test]
    fn authorizes_valid_bearer_and_rejects_malformed_headers() {
        let key = ApiKey::parse(Some("sk-local-12345")).unwrap().unwrap();

        for valid in [
            "Bearer sk-local-12345",
            "bearer sk-local-12345",
            "BEARER  sk-local-12345",
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(header::AUTHORIZATION, HeaderValue::from_str(valid).unwrap());
            assert!(key.authorize_headers(&headers), "expected valid: {valid}");
        }

        let empty = HeaderMap::new();
        assert!(!key.authorize_headers(&empty));

        for invalid in [
            "sk-local-12345",
            "Basic sk-local-12345",
            "Bearer ",
            "Bearer sk-local-1234",
            "Bearer sk-local-123456",
            "Bearer sk-local-12345 ",
            "Bearer wrong",
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(
                header::AUTHORIZATION,
                HeaderValue::from_str(invalid).unwrap(),
            );
            assert!(
                !key.authorize_headers(&headers),
                "expected rejected: {invalid}"
            );
        }

        // Duplicate Authorization headers must be rejected.
        let mut dup = HeaderMap::new();
        dup.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer sk-local-12345"),
        );
        dup.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer sk-local-12345"),
        );
        assert!(!key.authorize_headers(&dup));
    }
}
