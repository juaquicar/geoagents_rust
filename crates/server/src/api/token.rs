//! `POST /api/token/`: username and password for the API token (DRF's
//! `obtain_auth_token`). The viewer logs in here and keeps the token.

use axum::extract::State;
use axum::http::Method;
use serde_json::{json, Value};

use super::{add_error, options_response, require_object, FieldErrors, NULL, REQUIRED};
use crate::auth::{authenticate, authenticate_password, get_or_create_token};
use crate::resp::{self, HttpResult, Req};
use crate::AppState;

/// A text field of the login form. The password is not trimmed.
fn text_field(value: Option<&Value>, trim: bool) -> Result<String, &'static str> {
    let text = match value {
        None => return Err(REQUIRED),
        Some(Value::Null) => return Err(NULL),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        Some(_) => return Err("No es una cadena válida."),
    };
    let text = if trim { text.trim().to_string() } else { text };
    if text.trim().is_empty() {
        return Err("Este campo no puede estar en blanco.");
    }
    Ok(text)
}

pub async fn obtain(State(state): State<AppState>, req: Req) -> HttpResult {
    const ALLOW: &str = "POST, OPTIONS";
    // No permission is needed here, but a malformed or unknown token in the
    // request is still an authentication error.
    authenticate(&state, &req.headers).await?;
    match req.method {
        Method::POST => {}
        Method::OPTIONS => return Ok(options_response("Obtain Auth Token", ALLOW)),
        _ => return Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
    let data = req.data()?;
    let data = require_object(&data)?;

    let mut errors = FieldErrors::new();
    let username = text_field(data.get("username"), true).map_err(|message| add_error(&mut errors, "username", message));
    let password = text_field(data.get("password"), false).map_err(|message| add_error(&mut errors, "password", message));
    let (Ok(username), Ok(password)) = (username, password) else {
        return Ok(resp::validation_error(errors));
    };

    let Some(user) = authenticate_password(&state, &username, &password).await? else {
        add_error(
            &mut errors,
            "non_field_errors",
            "No puede iniciar sesión con las credenciales proporcionadas.",
        );
        return Ok(resp::validation_error(errors));
    };
    let token = get_or_create_token(state.db(), user.id).await?;
    Ok(resp::ok(&json!({"token": token})))
}
