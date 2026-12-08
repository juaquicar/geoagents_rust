//! What surrounds the views: host check, security headers, slash redirects,
//! error pages and the viewer with its static files.

use std::path::PathBuf;

use axum::http::{Method, StatusCode};

use crate::common::{Call, Harness};

/// A built viewer, as `frontend/dist` after `npm run build`.
fn fake_dist(tag: &str) -> PathBuf {
    let dist = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("dist-{tag}"));
    std::fs::create_dir_all(dist.join("viewer")).unwrap();
    std::fs::write(dist.join("index.html"), "<!doctype html><title>GeoAgents</title><script src=\"/static/viewer/viewer.js\"></script>").unwrap();
    std::fs::write(dist.join("viewer/viewer.js"), "console.log('viewer');").unwrap();
    std::fs::write(dist.join("viewer/index.css"), "body{}").unwrap();
    dist
}

#[tokio::test]
async fn hosts_are_checked_and_answers_carry_the_security_headers() {
    let Some(h) = Harness::new().await else { return };
    let (_, token) = h.user("ana", false).await;
    let ok = Call::get("/api/agents/").token(&token).send(&h.app).await;
    assert_eq!(ok.status, StatusCode::OK);
    assert_eq!(ok.header("content-type"), "application/json");
    for (name, value) in [("x-content-type-options", "nosniff"), ("x-frame-options", "DENY"),
                          ("referrer-policy", "same-origin"), ("cross-origin-opener-policy", "same-origin")] {
        assert_eq!(ok.header(name), value, "{name}");
    }
    assert_eq!(Call::get("/api/agents/").token(&token).host("localhost:8000").send(&h.app).await.status, StatusCode::OK);

    for host in ["evil.example.com", "localhost.evil.com", "bad host", "calm-river-12.trycloudflare.com"] {
        let rejected = Call::get("/mcp/health").host(host).send(&h.app).await;
        assert_eq!(rejected.status, StatusCode::BAD_REQUEST, "{host}");
        assert!(rejected.header("content-type").starts_with("text/html"));
        assert_eq!(rejected.header("x-frame-options"), "DENY");
    }
    // `.example.com` allows the domain and its subdomains; `*` everything.
    let wide = h.app_with(|s| s.allowed_hosts = vec![".example.com".into()]);
    assert_eq!(Call::get("/mcp/health").host("gis.example.com").send(&wide).await.status, StatusCode::OK);
    assert_eq!(Call::get("/mcp/health").host("example.com").send(&wide).await.status, StatusCode::OK);
    assert_eq!(Call::get("/mcp/health").host("example.org").send(&wide).await.status, StatusCode::BAD_REQUEST);
    h.cleanup().await;
}

#[tokio::test]
async fn unknown_urls_and_missing_slashes() {
    let Some(h) = Harness::new().await else { return };
    let missing = Call::get("/nope/").send(&h.app).await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert!(missing.header("content-type").starts_with("text/html"));
    assert_eq!(Call::get("/admin/").send(&h.app).await.status, StatusCode::NOT_FOUND);

    // Django's APPEND_SLASH.
    let redirect = Call::get("/api/agents").send(&h.app).await;
    assert_eq!((redirect.status, redirect.header("location")), (StatusCode::MOVED_PERMANENTLY, "/api/agents/"));
    let redirect = Call::get("/api/runs/7/progress?after=3").send(&h.app).await;
    assert_eq!(redirect.header("location"), "/api/runs/7/progress/?after=3");
    assert_eq!(Call::get("/api/nope").send(&h.app).await.status, StatusCode::NOT_FOUND);
    // The MCP routes have no slash: nothing to add.
    assert_eq!(Call::get("/mcp/health/").send(&h.app).await.status, StatusCode::NOT_FOUND);
    h.cleanup().await;
}

#[tokio::test]
async fn viewer_and_its_static_files() {
    let Some(h) = Harness::new().await else { return };
    let dist = fake_dist(&h.tag);
    let app = h.app_with(|s| s.frontend_dist = dist.clone());

    let index = Call::get("/").send(&app).await;
    assert_eq!(index.status, StatusCode::OK);
    assert!(index.header("content-type").starts_with("text/html"));
    assert!(index.text().contains("/static/viewer/viewer.js"));
    assert_eq!(index.header("x-frame-options"), "DENY");
    assert_eq!(Call::post("/").send(&app).await.status, StatusCode::METHOD_NOT_ALLOWED);

    let script = Call::get("/static/viewer/viewer.js").send(&app).await;
    assert_eq!(script.status, StatusCode::OK);
    assert_eq!(script.text(), "console.log('viewer');");
    assert!(script.header("content-type").contains("javascript"), "{}", script.header("content-type"));
    assert_eq!(script.header("access-control-allow-origin"), "*");
    assert_eq!(script.header("cache-control"), "max-age=0, public");
    assert_eq!(script.header("x-content-type-options"), "nosniff");
    let css = Call::get("/static/viewer/index.css").send(&app).await;
    assert!(css.header("content-type").starts_with("text/css"));
    let head = Call::new(Method::HEAD, "/static/viewer/viewer.js").send(&app).await;
    assert_eq!((head.status, head.body.len()), (StatusCode::OK, 0));
    // Static files are served for any host, as WhiteNoise did.
    assert_eq!(Call::get("/static/viewer/viewer.js").host("other.example.com").send(&app).await.status, StatusCode::OK);

    for path in ["/static/nope.js", "/static/viewer/", "/static/", "/static/../Cargo.toml", "/static/%2e%2e/Cargo.toml"] {
        assert_eq!(Call::get(path).send(&app).await.status, StatusCode::NOT_FOUND, "{path}");
    }
    assert_eq!(Call::post("/static/viewer/viewer.js").send(&app).await.status, StatusCode::METHOD_NOT_ALLOWED);

    // Outside debug the assets are cached for a minute.
    let production = h.app_with(|s| {
        s.frontend_dist = dist.clone();
        s.debug = false;
    });
    assert_eq!(Call::get("/static/viewer/viewer.js").send(&production).await.header("cache-control"), "max-age=60, public");

    // Without a built viewer the page fails, the API does not.
    let unbuilt = h.app_with(|s| s.frontend_dist = dist.join("missing"));
    assert_eq!(Call::get("/").send(&unbuilt).await.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(Call::get("/mcp/health").send(&unbuilt).await.status, StatusCode::OK);
    std::fs::remove_dir_all(&dist).unwrap();
    h.cleanup().await;
}
