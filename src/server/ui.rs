//! Embedded zero-CDN local Web workbench served at `GET /`.

use axum::{
    body::Body,
    http::{StatusCode, header},
    response::Response,
};
use std::sync::LazyLock;

const RAW_HTML: &str = include_str!("ui/workbench.html");

const CONTENT_SECURITY_POLICY: &str = "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self' blob:; connect-src 'self'; img-src 'self' data:";

static WORKBENCH_HTML: LazyLock<String> =
    LazyLock::new(|| RAW_HTML.replace("__VERSION__", env!("CARGO_PKG_VERSION")));

pub(super) async fn workbench_handler() -> Response<Body> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .header(header::CONTENT_SECURITY_POLICY, CONTENT_SECURITY_POLICY)
        .body(Body::from(WORKBENCH_HTML.as_str()))
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn workbench_serves_embedded_html_with_strict_zero_cdn_csp() {
        let response = workbench_handler().await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/html; charset=utf-8"
        );
        assert_eq!(
            response.headers()[header::X_CONTENT_TYPE_OPTIONS],
            "nosniff"
        );
        assert!(
            response.headers()[header::CONTENT_SECURITY_POLICY]
                .to_str()
                .unwrap()
                .contains("default-src 'self'")
        );

        let bytes = axum::body::to_bytes(response.into_body(), 256 * 1024)
            .await
            .unwrap();
        let html = std::str::from_utf8(&bytes).unwrap();
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains(&format!("v{}", env!("CARGO_PKG_VERSION"))));
        assert!(!html.contains("__VERSION__"));
        assert!(
            !html.contains("http://") && !html.contains("https://"),
            "embedded workbench must not reference external URLs"
        );
    }
}
