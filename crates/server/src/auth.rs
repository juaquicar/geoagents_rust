//! Users, passwords and API tokens.
//!
//! Passwords use Django's `pbkdf2_sha256$<iterations>$<salt>$<b64 hash>`
//! format, so the hashes of a Python installation keep working. API tokens
//! are the ones of DRF's TokenAuthentication: `Authorization: Token <key>`.

use axum::http::HeaderMap;
use base64::Engine;
use geoagents_common::models::User;
use hmac::Hmac;
use rand::Rng;
use sha2::Sha256;
use sqlx::PgPool;
use subtle::ConstantTimeEq;

use crate::resp::{authentication_failed, not_authenticated, Fail};
use crate::AppState;

/// Django 6.0 default.
pub const PBKDF2_ITERATIONS: u32 = 1_200_000;
const ALGORITHM: &str = "pbkdf2_sha256";
const SALT_CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

fn pbkdf2_b64(password: &str, salt: &str, iterations: u32) -> String {
    let mut digest = [0u8; 32];
    pbkdf2::pbkdf2::<Hmac<Sha256>>(password.as_bytes(), salt.as_bytes(), iterations, &mut digest)
        .expect("HMAC accepts keys of any length");
    base64::engine::general_purpose::STANDARD.encode(digest)
}

fn random_salt() -> String {
    let mut rng = rand::thread_rng();
    (0..22).map(|_| SALT_CHARS[rng.gen_range(0..SALT_CHARS.len())] as char).collect()
}

/// Hash of a password with a given salt (what Django's `make_password` returns).
pub fn hash_password_with_salt(password: &str, salt: &str, iterations: u32) -> String {
    format!("{ALGORITHM}${iterations}${salt}${}", pbkdf2_b64(password, salt, iterations))
}

pub fn hash_password(password: &str, iterations: u32) -> String {
    hash_password_with_salt(password, &random_salt(), iterations)
}

/// Iteration count of a stored hash, if it is one this module understands.
fn hash_iterations(encoded: &str) -> Option<u32> {
    let mut parts = encoded.splitn(4, '$');
    (parts.next()? == ALGORITHM).then_some(())?;
    parts.next()?.parse().ok()
}

/// True if the password matches the stored hash. Empty, unusable ("!...") and
/// unknown formats never match.
pub fn verify_password(password: &str, encoded: &str) -> bool {
    let parts: Vec<&str> = encoded.splitn(4, '$').collect();
    let [algorithm, iterations, salt, hash] = parts[..] else { return false };
    if algorithm != ALGORITHM {
        return false;
    }
    let Ok(iterations) = iterations.parse::<u32>() else { return false };
    if iterations == 0 {
        return false;
    }
    pbkdf2_b64(password, salt, iterations).as_bytes().ct_eq(hash.as_bytes()).into()
}

/// 40 hexadecimal characters, as DRF's `Token.generate_key`.
pub fn generate_token_key() -> String {
    hex::encode(rand::thread_rng().gen::<[u8; 20]>())
}

pub struct NewUser<'a> {
    pub username: &'a str,
    /// None = a user that cannot log in with a password.
    pub password: Option<&'a str>,
    pub email: &'a str,
    pub is_staff: bool,
    pub is_superuser: bool,
}

pub async fn create_user(pool: &PgPool, user: NewUser<'_>, iterations: u32) -> anyhow::Result<User> {
    let username = user.username.trim();
    anyhow::ensure!(!username.is_empty(), "The username cannot be empty");
    anyhow::ensure!(username.chars().count() <= 150, "The username is too long (150 characters at most)");
    let password_hash = match user.password {
        Some(password) => hash_in_background(password.to_string(), iterations).await?,
        None => String::new(),
    };
    let created = sqlx::query_as(
        "INSERT INTO users (username, password_hash, email, is_staff, is_superuser) \
         VALUES ($1, $2, $3, $4, $5) RETURNING *",
    )
    .bind(username)
    .bind(password_hash)
    .bind(user.email)
    .bind(user.is_staff)
    .bind(user.is_superuser)
    .fetch_one(pool)
    .await;
    match created {
        Ok(user) => Ok(user),
        Err(sqlx::Error::Database(err)) if err.code().as_deref() == Some("23505") => {
            anyhow::bail!("That username is already taken: {username}")
        }
        Err(err) => Err(err.into()),
    }
}

pub async fn set_password(pool: &PgPool, user_id: i64, password: &str, iterations: u32) -> anyhow::Result<()> {
    let password_hash = hash_in_background(password.to_string(), iterations).await?;
    sqlx::query("UPDATE users SET password_hash = $1 WHERE id = $2")
        .bind(password_hash)
        .bind(user_id)
        .execute(pool)
        .await?;
    Ok(())
}

/// Key derivation takes a few hundred milliseconds: off the async threads.
async fn hash_in_background(password: String, iterations: u32) -> anyhow::Result<String> {
    Ok(tokio::task::spawn_blocking(move || hash_password(&password, iterations)).await?)
}

/// The active user with that username and password, or None (Django's
/// `authenticate` with the model backend).
pub async fn authenticate_password(state: &AppState, username: &str, password: &str) -> anyhow::Result<Option<User>> {
    let user = User::by_username(state.db(), username).await?;
    let iterations = state.password_iterations;
    let encoded = user.as_ref().map(|user| user.password_hash.clone());
    let password_owned = password.to_string();
    let matches = tokio::task::spawn_blocking(move || match encoded {
        Some(encoded) => verify_password(&password_owned, &encoded),
        None => {
            // Same work for an unknown user, so the answer time does not
            // reveal which usernames exist.
            hash_password_with_salt(&password_owned, "geoagentsunknownuser00", iterations);
            false
        }
    })
    .await?;
    let Some(user) = user.filter(|user| matches && user.is_active) else { return Ok(None) };
    // A hash from an older, weaker setting is upgraded on login.
    if hash_iterations(&user.password_hash).is_some_and(|stored| stored < iterations) {
        set_password(state.db(), user.id, password, iterations).await?;
    }
    Ok(Some(user))
}

/// The API token of a user, created if it does not exist yet.
pub async fn get_or_create_token(pool: &PgPool, user_id: i64) -> sqlx::Result<String> {
    sqlx::query("INSERT INTO auth_tokens (key, user_id) VALUES ($1, $2) ON CONFLICT (user_id) DO NOTHING")
        .bind(generate_token_key())
        .bind(user_id)
        .execute(pool)
        .await?;
    sqlx::query_scalar("SELECT key FROM auth_tokens WHERE user_id = $1")
        .bind(user_id)
        .fetch_one(pool)
        .await
}

/// Replaces the API token of a user and returns the new one.
pub async fn regenerate_token(pool: &PgPool, user_id: i64) -> sqlx::Result<String> {
    sqlx::query("DELETE FROM auth_tokens WHERE user_id = $1").bind(user_id).execute(pool).await?;
    get_or_create_token(pool, user_id).await
}

pub async fn user_for_token(pool: &PgPool, key: &str) -> sqlx::Result<Option<User>> {
    sqlx::query_as("SELECT u.* FROM users u JOIN auth_tokens t ON t.user_id = u.id WHERE t.key = $1")
        .bind(key)
        .fetch_optional(pool)
        .await
}

/// DRF's TokenAuthentication: None without a `Token` header, the user with a
/// valid one, 401 with a malformed or unknown one.
pub async fn authenticate(state: &AppState, headers: &HeaderMap) -> Result<Option<User>, Fail> {
    let Some(header) = headers.get("authorization") else { return Ok(None) };
    let raw = header.as_bytes();
    let parts: Vec<&[u8]> = raw.split(|b| b.is_ascii_whitespace()).filter(|part| !part.is_empty()).collect();
    if parts.is_empty() || !parts[0].eq_ignore_ascii_case(b"token") {
        return Ok(None);
    }
    if parts.len() == 1 {
        return Err(Fail(authentication_failed(
            "Cabecera token inválida. Las credenciales no fueron suministradas.",
        )));
    }
    if parts.len() > 2 {
        return Err(Fail(authentication_failed(
            "Cabecera token inválida. La cadena token no debe contener espacios.",
        )));
    }
    let Ok(key) = std::str::from_utf8(parts[1]) else {
        return Err(Fail(authentication_failed(
            "Cabecera token inválida. La cadena token no debe contener caracteres inválidos.",
        )));
    };
    let Some(user) = user_for_token(state.db(), key).await? else {
        return Err(Fail(authentication_failed("Token inválido.")));
    };
    if !user.is_active {
        return Err(Fail(authentication_failed("Usuario inactivo o borrado.")));
    }
    Ok(Some(user))
}

/// The authenticated user, or the 401 DRF answers (`IsAuthenticated`).
pub async fn require_user(state: &AppState, headers: &HeaderMap) -> Result<User, Fail> {
    authenticate(state, headers).await?.ok_or_else(|| Fail(not_authenticated()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_are_compatible_with_django() {
        // make_password("pw-ana-1", salt="abcdefghijklmnopqrstuv") in Django 6.0.
        let django = "pbkdf2_sha256$1200000$abcdefghijklmnopqrstuv$ecUFu6fvEe3J7HoNix6XUBwF7lgjFQfP6E+m0R2ZWv8=";
        assert!(verify_password("pw-ana-1", django));
        assert!(!verify_password("pw-ana-2", django));
        assert_eq!(hash_password_with_salt("pw-ana-1", "abcdefghijklmnopqrstuv", PBKDF2_ITERATIONS), django);
    }

    #[test]
    fn unusable_and_foreign_hashes_never_match() {
        for encoded in ["", "!unusable", "plain", "argon2$x$y$z", "pbkdf2_sha256$0$salt$hash", "pbkdf2_sha256$x$salt$hash"] {
            assert!(!verify_password("", encoded), "{encoded}");
            assert!(!verify_password("x", encoded), "{encoded}");
        }
    }

    #[test]
    fn new_hashes_verify_and_use_a_fresh_salt() {
        let first = hash_password("secreto", 1000);
        let second = hash_password("secreto", 1000);
        assert_ne!(first, second);
        assert!(first.starts_with("pbkdf2_sha256$1000$"));
        assert!(verify_password("secreto", &first));
        assert!(!verify_password("Secreto", &first));
        assert_eq!(hash_iterations(&first), Some(1000));
        assert_eq!(generate_token_key().len(), 40);
    }
}
