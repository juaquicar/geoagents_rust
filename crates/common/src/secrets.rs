//! Encryption of the secrets stored in the database: the LLM key and the
//! passwords of the agents' GIS connections.
//!
//! An encrypted value is `enc:v1:<Fernet token>`, the same format as the
//! Python GeoAgents. The key comes from `AGENTS_SECRETS_KEY` or, if empty,
//! from the secret key. Changing it makes the stored secrets unreadable.
//!
//! A value without the prefix is taken as plain text, so `decrypt` accepts both.

use base64::Engine;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::Settings;

pub const PREFIX: &str = "enc:v1:";

fn fernet(settings: &Settings) -> fernet::Fernet {
    let secret = if settings.secrets_key.is_empty() { &settings.secret_key } else { &settings.secrets_key };
    let mut hasher = Sha256::new();
    hasher.update(b"geoagents.secrets:");
    hasher.update(secret.as_bytes());
    let key = base64::engine::general_purpose::URL_SAFE.encode(hasher.finalize());
    fernet::Fernet::new(&key).expect("a SHA-256 digest is a valid Fernet key")
}

pub fn is_encrypted(value: &str) -> bool {
    value.starts_with(PREFIX)
}

/// Encrypts a text. Empty and already encrypted values are returned as they are.
pub fn encrypt(settings: &Settings, value: &str) -> String {
    if value.is_empty() || is_encrypted(value) {
        return value.to_string();
    }
    format!("{PREFIX}{}", fernet(settings).encrypt(value.as_bytes()))
}

/// Plain text of a stored value. If it cannot be decrypted (the key changed),
/// returns "" and logs it: the caller sees a missing secret, not an encrypted
/// token sent as a password.
pub fn decrypt(settings: &Settings, value: &str) -> String {
    if !is_encrypted(value) {
        return value.to_string();
    }
    match fernet(settings)
        .decrypt(&value[PREFIX.len()..])
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
    {
        Some(text) => text,
        None => {
            tracing::warn!(
                "Stored secret cannot be decrypted: AGENTS_SECRETS_KEY / GEOAGENTS_SECRET_KEY \
                 changed since it was saved. Enter it again."
            );
            String::new()
        }
    }
}

/// Copy of `gis_db_connections` with the passwords encrypted.
pub fn encrypt_connections(settings: &Settings, connections: &Value) -> Value {
    let Some(list) = connections.as_array() else { return Value::Array(vec![]) };
    Value::Array(
        list.iter()
            .map(|conn| {
                let mut conn = conn.clone();
                if let Some(obj) = conn.as_object_mut() {
                    if let Some(password) = obj.get("password").and_then(Value::as_str) {
                        if !password.is_empty() {
                            let encrypted = encrypt(settings, password);
                            obj.insert("password".into(), Value::String(encrypted));
                        }
                    }
                }
                conn
            })
            .collect(),
    )
}
