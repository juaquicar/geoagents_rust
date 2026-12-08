//! Browser state of the OAuth authorize page, without server-side storage.
//!
//! Django kept a session and a CSRF cookie. Here both are signed with the
//! secret key:
//!
//! - The login is a cookie `ga_mcp_session` = `<user id>.<expiry>.<MAC>`. The
//!   MAC covers the password hash of the user, so changing the password ends
//!   the sessions, as in Django.
//! - Each form carries a token: a MAC over a random cookie of the browser
//!   (`ga_mcp_csrf`), the logged-in user, the authorization parameters shown
//!   on the page and an expiry. A POST is accepted only with the token of a
//!   page this server rendered for this browser, this user and this request,
//!   so another site cannot make the browser approve a connection.

use axum::http::HeaderMap;
use base64::Engine;
use chrono::Utc;
use geoagents_common::models::User;
use hmac::{Hmac, Mac};
use rand::Rng;
use sha2::Sha256;
use subtle::ConstantTimeEq;

pub const SESSION_COOKIE: &str = "ga_mcp_session";
pub const CSRF_COOKIE: &str = "ga_mcp_csrf";
/// The cookies only travel to the authorize endpoint.
pub const COOKIE_PATH: &str = "/mcp/oauth";
/// A stateless session cannot be revoked one by one, so it is short: enough
/// to finish connecting a client.
pub const SESSION_TTL_S: i64 = 12 * 3600;
pub const FORM_TTL_S: i64 = 2 * 3600;

fn mac(secret: &str, purpose: &str, parts: &[&str]) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("HMAC accepts keys of any length");
    mac.update(b"geoagents.mcp.");
    mac.update(purpose.as_bytes());
    for part in parts {
        // Length-prefixed, so two different lists never give the same input.
        mac.update(&(part.len() as u64).to_be_bytes());
        mac.update(part.as_bytes());
    }
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes())
}

fn same(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

pub fn random_token() -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(rand::thread_rng().gen::<[u8; 24]>())
}

/// Value of a cookie of the request.
pub fn cookie(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get_all("cookie")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(';'))
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(key, _)| *key == name)
        .map(|(_, value)| value.to_string())
}

/// `Set-Cookie` value. `max_age` 0 deletes the cookie.
pub fn set_cookie(name: &str, value: &str, max_age: i64, secure: bool) -> String {
    let secure = if secure { "; Secure" } else { "" };
    format!("{name}={value}; Path={COOKIE_PATH}; Max-Age={max_age}; HttpOnly; SameSite=Lax{secure}")
}

/// Session cookie value for a user who has just logged in.
pub fn session_value(secret: &str, user: &User) -> String {
    let expires = Utc::now().timestamp() + SESSION_TTL_S;
    let signature = mac(secret, "session", &[&user.id.to_string(), &expires.to_string(), &user.password_hash]);
    format!("{}.{expires}.{signature}", user.id)
}

/// User id of a session cookie, if it is well formed and not expired. The
/// signature is checked by [`session_matches`] once the user is loaded.
pub fn session_user_id(value: &str) -> Option<i64> {
    let mut parts = value.splitn(3, '.');
    let user_id: i64 = parts.next()?.parse().ok()?;
    let expires: i64 = parts.next()?.parse().ok()?;
    (expires > Utc::now().timestamp()).then_some(user_id)
}

pub fn session_matches(secret: &str, value: &str, user: &User) -> bool {
    let parts: Vec<&str> = value.splitn(3, '.').collect();
    let [user_id, expires, signature] = parts[..] else { return false };
    user_id == user.id.to_string()
        && same(signature, &mac(secret, "session", &[user_id, expires, &user.password_hash]))
}

fn form_mac(secret: &str, browser: &str, user_id: Option<i64>, params: &[(&str, String)], expires: &str) -> String {
    let user = user_id.map(|id| id.to_string()).unwrap_or_default();
    let mut parts: Vec<&str> = vec![browser, &user, expires];
    for (name, value) in params {
        parts.push(name);
        parts.push(value);
    }
    mac(secret, "form", &parts)
}

/// Token of a form rendered for this browser, user and authorization request.
pub fn form_token(secret: &str, browser: &str, user_id: Option<i64>, params: &[(&str, String)]) -> String {
    let expires = (Utc::now().timestamp() + FORM_TTL_S).to_string();
    format!("{expires}.{}", form_mac(secret, browser, user_id, params, &expires))
}

pub fn form_token_valid(
    secret: &str,
    token: &str,
    browser: &str,
    user_id: Option<i64>,
    params: &[(&str, String)],
) -> bool {
    let Some((expires, signature)) = token.split_once('.') else { return false };
    let Ok(expires_at) = expires.parse::<i64>() else { return false };
    !browser.is_empty()
        && expires_at > Utc::now().timestamp()
        && same(signature, &form_mac(secret, browser, user_id, params, expires))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(id: i64, password_hash: &str) -> User {
        User {
            id,
            username: "ana".into(),
            password_hash: password_hash.into(),
            email: String::new(),
            is_active: true,
            is_staff: false,
            is_superuser: false,
            created_at: Utc::now(),
        }
    }

    #[test]
    fn session_is_bound_to_user_secret_and_password() {
        let ana = user(7, "pbkdf2_sha256$1$a$b");
        let value = session_value("secret", &ana);
        assert_eq!(session_user_id(&value), Some(7));
        assert!(session_matches("secret", &value, &ana));
        assert!(!session_matches("other-secret", &value, &ana));
        assert!(!session_matches("secret", &value, &user(8, "pbkdf2_sha256$1$a$b")));
        // Changing the password ends the session.
        assert!(!session_matches("secret", &value, &user(7, "pbkdf2_sha256$1$a$c")));
        // A forged user id or an expired cookie are worth nothing.
        let forged = value.replacen("7.", "8.", 1);
        assert!(!session_matches("secret", &forged, &user(8, "pbkdf2_sha256$1$a$b")));
        assert_eq!(session_user_id("7.1.signature"), None);
        assert_eq!(session_user_id("garbage"), None);
    }

    #[test]
    fn form_token_is_bound_to_browser_user_and_parameters() {
        let params = vec![("client_id", "gac_1".to_string()), ("redirect_uri", "https://a/cb".to_string())];
        let token = form_token("secret", "browser-1", Some(7), &params);
        assert!(form_token_valid("secret", &token, "browser-1", Some(7), &params));
        assert!(!form_token_valid("secret", &token, "browser-2", Some(7), &params));
        assert!(!form_token_valid("secret", &token, "browser-1", None, &params));
        assert!(!form_token_valid("secret", &token, "browser-1", Some(8), &params));
        assert!(!form_token_valid("other", &token, "browser-1", Some(7), &params));
        let other = vec![("client_id", "gac_1".to_string()), ("redirect_uri", "https://evil/cb".to_string())];
        assert!(!form_token_valid("secret", &token, "browser-1", Some(7), &other));
        // Values cannot be shifted between parameters.
        let shifted = vec![("client_id", "gac_1redirect_uri".to_string()), ("", "https://a/cb".to_string())];
        assert!(!form_token_valid("secret", &token, "browser-1", Some(7), &shifted));
        assert!(!form_token_valid("secret", "1.signature", "browser-1", Some(7), &params));
        assert!(!form_token_valid("secret", "", "browser-1", Some(7), &params));
    }

    #[test]
    fn cookies_are_read_from_the_header() {
        let mut headers = HeaderMap::new();
        headers.insert("cookie", "a=1; ga_mcp_csrf=abc; ga_mcp_session=7.9.x".parse().unwrap());
        assert_eq!(cookie(&headers, CSRF_COOKIE).as_deref(), Some("abc"));
        assert_eq!(cookie(&headers, SESSION_COOKIE).as_deref(), Some("7.9.x"));
        assert_eq!(cookie(&headers, "missing"), None);
        assert!(set_cookie("n", "v", 60, true).ends_with("; Secure"));
    }
}
