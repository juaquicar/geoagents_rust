//! REST API of the viewer: login, agents, runs, tools, GIS and LLM settings.
//! Ports of the HTTP parts of tests/test_api_core.py, test_async_runs.py,
//! test_security_hardening.py and test_llm_settings.py.

use axum::http::{Method, StatusCode};
use geoagents_common::secrets;
use serde_json::{json, Value};

use crate::common::{Background, Call, Harness};

const NOT_AUTHENTICATED: &str = "Las credenciales de autenticación no se proveyeron.";

fn conn_main() -> Value {
    json!({"alias": "main", "host": "db1.example.com", "port": 5432, "db_name": "gis", "user": "reader",
           "password": "s3cret", "schema": "public", "is_default": true})
}

fn ids(list: &Value) -> Vec<i64> {
    list.as_array().unwrap().iter().map(|item| item["id"].as_i64().unwrap()).collect()
}

// ── Login and token authentication ─────────────────────────────────────────

#[tokio::test]
async fn login_returns_the_token_of_the_user() {
    let Some(h) = Harness::new().await else { return };
    let (user, token) = h.user("ana", false).await;
    let login = |body: Value| Call::post("/api/token/").json(body);

    let ok = login(json!({"username": user.username, "password": "pw-ana-1"})).send(&h.app).await;
    assert_eq!(ok.status, StatusCode::OK);
    assert_eq!(ok.json(), json!({"token": token}));
    assert_eq!(token.len(), 40);
    // A form works as well as JSON.
    let form = Call::post("/api/token/")
        .form(&[("username", &user.username), ("password", "pw-ana-1")])
        .send(&h.app)
        .await;
    assert_eq!(form.json(), json!({"token": token}));

    let wrong = login(json!({"username": user.username, "password": "nope"})).send(&h.app).await;
    assert_eq!(wrong.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        wrong.json(),
        json!({"non_field_errors": ["No puede iniciar sesión con las credenciales proporcionadas."]})
    );
    let unknown = login(json!({"username": h.name("nadie"), "password": "pw-ana-1"})).send(&h.app).await;
    assert_eq!(unknown.status, StatusCode::BAD_REQUEST);
    let missing = login(json!({"username": user.username})).send(&h.app).await;
    assert_eq!(missing.json(), json!({"password": ["Este campo es requerido."]}));
    let blank = login(json!({"username": "", "password": null})).send(&h.app).await;
    assert_eq!(
        blank.json(),
        json!({"username": ["Este campo no puede estar en blanco."], "password": ["Este campo no puede ser nulo."]})
    );
    let list = login(json!([1])).send(&h.app).await;
    assert_eq!(list.json(), json!({"non_field_errors": ["Datos inválidos. Se esperaba un diccionario pero es un list."]}));
    let broken = Call::post("/api/token/").raw("application/json", "{nope").send(&h.app).await;
    assert_eq!(broken.status, StatusCode::BAD_REQUEST);
    assert!(broken.json()["detail"].as_str().unwrap().starts_with("JSON parse error - "));
    let xml = Call::post("/api/token/").raw("text/xml", "<a/>").send(&h.app).await;
    assert_eq!(xml.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(xml.json(), json!({"detail": "Tipo de medio \"text/xml\" incompatible en la solicitud."}));
    let get = Call::get("/api/token/").send(&h.app).await;
    assert_eq!(get.status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(get.json(), json!({"detail": "Método \"GET\" no permitido."}));
    assert_eq!(get.header("allow"), "POST, OPTIONS");

    // A disabled user cannot log in.
    sqlx::query("UPDATE users SET is_active = FALSE WHERE id = $1").bind(user.id).execute(h.db()).await.unwrap();
    let disabled = login(json!({"username": user.username, "password": "pw-ana-1"})).send(&h.app).await;
    assert_eq!(disabled.status, StatusCode::BAD_REQUEST);
    h.cleanup().await;
}

#[tokio::test]
async fn endpoints_require_a_valid_token() {
    let Some(h) = Harness::new().await else { return };
    let (user, token) = h.user("ana", false).await;
    for path in ["/api/", "/api/agents/", "/api/runs/", "/api/tools/", "/api/gis/layers/", "/api/llm/settings/",
                 "/api/runs/1/steps/", "/api/gis/tiles/1/x/0/0/0.mvt"] {
        let response = Call::get(path).send(&h.app).await;
        assert_eq!(response.status, StatusCode::UNAUTHORIZED, "{path}");
        assert_eq!(response.json(), json!({"detail": NOT_AUTHENTICATED}), "{path}");
        assert_eq!(response.header("www-authenticate"), "Token");
    }
    // 401 comes before 405.
    assert_eq!(Call::new(Method::PUT, "/api/runs/").send(&h.app).await.status, StatusCode::UNAUTHORIZED);

    let with = |value: &str| Call::get("/api/runs/").header("authorization", value);
    assert_eq!(with(&format!("Token {token}")).send(&h.app).await.status, StatusCode::OK);
    assert_eq!(with(&format!("token {token}")).send(&h.app).await.status, StatusCode::OK);
    assert_eq!(with("Token nope").send(&h.app).await.json(), json!({"detail": "Token inválido."}));
    assert_eq!(
        with("Token").send(&h.app).await.json(),
        json!({"detail": "Cabecera token inválida. Las credenciales no fueron suministradas."})
    );
    assert_eq!(
        with("Token a b").send(&h.app).await.json(),
        json!({"detail": "Cabecera token inválida. La cadena token no debe contener espacios."})
    );
    // Another scheme is no credentials at all.
    assert_eq!(with(&format!("Bearer {token}")).send(&h.app).await.json(), json!({"detail": NOT_AUTHENTICATED}));

    sqlx::query("UPDATE users SET is_active = FALSE WHERE id = $1").bind(user.id).execute(h.db()).await.unwrap();
    let inactive = with(&format!("Token {token}")).send(&h.app).await;
    assert_eq!(inactive.status, StatusCode::UNAUTHORIZED);
    assert_eq!(inactive.json(), json!({"detail": "Usuario inactivo o borrado."}));
    h.cleanup().await;
}

// ── Agents ─────────────────────────────────────────────────────────────────

struct Access {
    h: Harness,
    owner: String,
    other: String,
    other_id: i64,
    staff: String,
    owned: i64,
    shared: i64,
}

impl Access {
    async fn new() -> Option<Access> {
        let h = Harness::new().await?;
        let (owner, owner_token) = h.user("owner", false).await;
        let (other, other_token) = h.user("other", false).await;
        let (_, staff_token) = h.user("staff", true).await;
        let connections = secrets::encrypt_connections(h.state.settings(), &json!([conn_main()]));
        let owned = h.agent("propio", Some(owner.id), json!({"gis_db_connections": connections})).await.id;
        let shared = h.agent("compartido", None, json!({"gis_db_connections": connections})).await.id;
        Some(Access { h, owner: owner_token, other: other_token, other_id: other.id, staff: staff_token, owned, shared })
    }

    async fn patch(&self, token: &str, agent: i64, body: Value) -> crate::common::Response {
        Call::new(Method::PATCH, &format!("/api/agents/{agent}/")).token(token).json(body).send(&self.h.app).await
    }
}

#[tokio::test]
async fn password_is_never_returned() {
    let Some(t) = Access::new().await else { return };
    for token in [&t.owner, &t.staff, &t.other] {
        let response = Call::get("/api/agents/").token(token).send(&t.h.app).await;
        assert_eq!(response.status, StatusCode::OK);
        assert!(!response.text().contains("s3cret"));
        assert!(!response.text().contains("\"password\""));
    }
    // Stored encrypted.
    let stored = t.h.stored_agent(t.owned).await;
    let password = stored.gis_db_connections[0]["password"].as_str().unwrap();
    assert_ne!(password, "s3cret");
    assert_eq!(secrets::decrypt(t.h.state.settings(), password), "s3cret");

    let data = Call::get(&format!("/api/agents/{}/", t.owned)).token(&t.owner).send(&t.h.app).await.json();
    let conn = &data["gis_db_connections"][0];
    assert_eq!(data["can_manage"], true);
    assert_eq!(conn["host"], "db1.example.com");
    assert_eq!(conn["has_password"], true);
    assert!(conn.get("password").is_none());
    let keys: Vec<&str> = data.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["id", "name", "owner", "can_manage", "system_prompt", "is_active", "tool_allowlist", "profile", "llm_model",
         "created_at", "gis_db_connections", "gis_layers_catalog", "gis_catalog_updated_at", "gis_layers_count"]
    );
    assert!(data["created_at"].as_str().unwrap().ends_with('Z'));

    // Who only uses a shared agent sees the alias, not where it connects.
    let data = Call::get(&format!("/api/agents/{}/", t.shared)).token(&t.other).send(&t.h.app).await.json();
    assert_eq!(data["can_manage"], false);
    assert_eq!(data["gis_db_connections"], json!([{"alias": "main", "schema": "public", "is_default": true}]));
    t.h.cleanup().await;
}

#[tokio::test]
async fn other_user_cannot_see_or_edit_owned_agent() {
    let Some(t) = Access::new().await else { return };
    let listed = ids(&Call::get("/api/agents/").token(&t.other).send(&t.h.app).await.json());
    assert!(!listed.contains(&t.owned));
    assert!(listed.contains(&t.shared));
    let hidden = Call::get(&format!("/api/agents/{}/", t.owned)).token(&t.other).send(&t.h.app).await;
    assert_eq!(hidden.status, StatusCode::NOT_FOUND);
    assert_eq!(hidden.json(), json!({"detail": "No Agent matches the given query."}));
    assert_eq!(t.patch(&t.other, t.owned, json!({"name": "x"})).await.status, StatusCode::NOT_FOUND);
    let text_pk = Call::get("/api/agents/abc/").token(&t.other).send(&t.h.app).await;
    assert_eq!((text_pk.status, text_pk.json()), (StatusCode::NOT_FOUND, json!({"detail": "No encontrado."})));

    // A shared agent is read-only for whoever is not staff.
    let denied = t.patch(&t.other, t.shared, json!({"name": "x"})).await;
    assert_eq!(denied.status, StatusCode::FORBIDDEN);
    assert_eq!(
        denied.json(),
        json!({"detail": "Solo el propietario del agente o un administrador puede modificarlo."})
    );
    let path = format!("/api/agents/{}/", t.shared);
    assert_eq!(Call::new(Method::DELETE, &path).token(&t.other).send(&t.h.app).await.status, StatusCode::FORBIDDEN);
    let inspect = Call::post(&format!("{path}inspect/")).token(&t.other).send(&t.h.app).await;
    assert_eq!(inspect.status, StatusCode::FORBIDDEN);
    assert!(t.h.engine.inspected.lock().unwrap().is_empty());

    let response = t.patch(&t.staff, t.shared, json!({"system_prompt": "nuevo"})).await;
    assert_eq!(response.status, StatusCode::OK);
    assert_eq!(response.json()["system_prompt"], "nuevo");
    // Staff sees every agent.
    let listed = ids(&Call::get("/api/agents/").token(&t.staff).send(&t.h.app).await.json());
    assert!(listed.contains(&t.owned) && listed.contains(&t.shared));
    t.h.cleanup().await;
}

#[tokio::test]
async fn create_validates_and_assigns_the_owner() {
    let Some(t) = Access::new().await else { return };
    let create = |body: Value| Call::post("/api/agents/").token(&t.other).json(body);
    let name = t.h.name("nuevo");
    let created = create(json!({"name": name})).send(&t.h.app).await;
    assert_eq!(created.status, StatusCode::CREATED, "{}", created.text());
    let created = created.json();
    assert_eq!(created["owner"], t.other_id);
    assert_eq!(created["can_manage"], true);
    assert_eq!(created["profile"], "compact");
    assert_eq!(created["is_active"], true);
    assert_eq!(created["gis_catalog_updated_at"], Value::Null);
    assert_eq!(t.h.stored_agent(created["id"].as_i64().unwrap()).await.owner_id, Some(t.other_id));

    assert_eq!(create(json!({"name": name})).send(&t.h.app).await.json(), json!({"name": ["Este campo debe ser único."]}));
    assert_eq!(create(json!({})).send(&t.h.app).await.json(), json!({"name": ["Este campo es requerido."]}));
    let invalid = create(json!({"name": "", "profile": "huge", "is_active": "maybe", "llm_model": "m".repeat(201)}))
        .send(&t.h.app)
        .await;
    assert_eq!(invalid.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        invalid.json(),
        json!({
            "name": ["Este campo no puede estar en blanco."],
            "is_active": ["Debe ser un booleano válido."],
            "profile": ["\"huge\" no es una elección válida."],
            "llm_model": ["Asegúrese de que este campo no tenga más de 200 caracteres."],
        })
    );
    let bad_conn = create(json!({"name": t.h.name("otro"), "gis_db_connections": "nope"})).send(&t.h.app).await;
    assert_eq!(bad_conn.json(), json!({"gis_db_connections": ["Debe ser una lista de conexiones."]}));

    // PUT needs every required field; PATCH does not.
    let id = created["id"].as_i64().unwrap();
    let put = Call::new(Method::PUT, &format!("/api/agents/{id}/")).token(&t.other).json(json!({"profile": "rich"}));
    assert_eq!(put.send(&t.h.app).await.json(), json!({"name": ["Este campo es requerido."]}));
    let patched = t.patch(&t.other, id, json!({"profile": "rich", "tool_allowlist": ["utils.ping"]})).await.json();
    assert_eq!((patched["profile"].clone(), patched["tool_allowlist"].clone()), (json!("rich"), json!(["utils.ping"])));

    // An agent with runs is protected (Django's ProtectedError: a plain 500).
    let path = format!("/api/agents/{id}/");
    t.h.run(id, t.other_id, json!({})).await;
    let protected = Call::new(Method::DELETE, &path).token(&t.other).send(&t.h.app).await;
    assert_eq!(protected.status, StatusCode::INTERNAL_SERVER_ERROR);
    sqlx::query("DELETE FROM runs WHERE agent_id = $1").bind(id).execute(t.h.db()).await.unwrap();
    assert_eq!(Call::new(Method::DELETE, &path).token(&t.other).send(&t.h.app).await.status, StatusCode::NO_CONTENT);
    assert_eq!(Call::get(&path).token(&t.other).send(&t.h.app).await.status, StatusCode::NOT_FOUND);
    t.h.cleanup().await;
}

#[tokio::test]
async fn connection_passwords_are_kept_only_for_the_same_target() {
    let Some(t) = Access::new().await else { return };
    let mut conn = conn_main();
    conn.as_object_mut().unwrap().remove("password");
    let mut same = conn.clone();
    same["schema"] = json!("catastro");
    same["has_password"] = json!(true);
    same["_open"] = json!(true);
    let response = t.patch(&t.owner, t.owned, json!({"system_prompt": "x", "gis_db_connections": [same]})).await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    // Saving the connections runs the introspection and stores its catalog.
    assert_eq!(response.json()["gis_layers_count"], 1);
    assert!(response.json()["gis_catalog_updated_at"].is_string());
    assert_eq!(*t.h.engine.inspected.lock().unwrap(), vec![t.owned]);
    let stored = t.h.stored_agent(t.owned).await.gis_db_connections[0].clone();
    assert_eq!(secrets::decrypt(t.h.state.settings(), stored["password"].as_str().unwrap()), "s3cret");
    assert_eq!(stored["schema"], "catastro");
    assert!(stored.get("has_password").is_none() && stored.get("_open").is_none());

    // Without connections in the payload nothing is inspected again.
    t.patch(&t.owner, t.owned, json!({"system_prompt": "y"})).await;
    assert_eq!(t.h.engine.inspected.lock().unwrap().len(), 1);

    // Another host: the stored password does not travel there.
    let mut moved = conn.clone();
    moved["host"] = json!("attacker.example.com");
    let response = t.patch(&t.owner, t.owned, json!({"gis_db_connections": [moved]})).await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    assert_eq!(t.h.stored_agent(t.owned).await.gis_db_connections[0]["password"], "");
    t.h.cleanup().await;
}

#[tokio::test]
async fn inspect_action_stores_the_catalog_or_reports_the_error() {
    let Some(t) = Access::new().await else { return };
    let inspect = |agent: i64| Call::post(&format!("/api/agents/{agent}/inspect/")).token(&t.staff);
    let ok = inspect(t.shared).send(&t.h.app).await;
    assert_eq!(ok.status, StatusCode::OK);
    assert_eq!(ok.json()["gis_layers_catalog"][0]["name"], "inspected");
    assert!(ok.json().get("inspect_error").is_none());

    let mut unreachable = conn_main();
    unreachable["host"] = json!("unreachable.example.com");
    t.patch(&t.staff, t.owned, json!({"gis_db_connections": [unreachable]})).await;
    let failed = inspect(t.owned).send(&t.h.app).await;
    assert_eq!(failed.status, StatusCode::OK);
    assert_eq!(failed.json()["inspect_error"], "could not connect to the GIS database");

    let (_, token) = t.h.user("solo", false).await;
    let plain = t.h.agent("sin-gis", None, json!({})).await.id;
    let none = inspect(plain).send(&t.h.app).await;
    assert_eq!(none.status, StatusCode::BAD_REQUEST);
    assert_eq!(none.json(), json!({"error": "The agent has no GIS connections configured."}));
    let get = Call::get(&format!("/api/agents/{plain}/inspect/")).token(&token).send(&t.h.app).await;
    assert_eq!(get.status, StatusCode::METHOD_NOT_ALLOWED);
    t.h.cleanup().await;
}

// ── Runs ───────────────────────────────────────────────────────────────────

struct Runs {
    h: Harness,
    user_id: i64,
    token: String,
    other_id: i64,
    other_token: String,
    agent: i64,
}

impl Runs {
    async fn new() -> Option<Runs> {
        let h = Harness::new().await?;
        let (user, token) = h.user("ana", false).await;
        let (other, other_token) = h.user("luis", false).await;
        let agent = h.agent("demo", None, json!({})).await.id;
        Some(Runs { h, user_id: user.id, token, other_id: other.id, other_token, agent })
    }

    fn get(&self, path: &str) -> Call {
        Call::get(path).token(&self.token)
    }

    fn post(&self, path: &str) -> Call {
        Call::post(path).token(&self.token)
    }
}

#[tokio::test]
async fn runs_belong_to_who_creates_them() {
    let Some(t) = Runs::new().await else { return };
    let created = t
        .post("/api/runs/")
        .json(json!({"agent": t.agent, "input_json": {"goal": "contar"}, "session_id": "s-1", "user": t.other_id}))
        .send(&t.h.app)
        .await;
    assert_eq!(created.status, StatusCode::CREATED, "{}", created.text());
    let created = created.json();
    assert_eq!(created["user"], t.user_id);
    assert_eq!(created["status"], "queued");
    assert_eq!(created["agent_name"], t.h.name("demo"));
    assert_eq!(created["session_id"], "s-1");
    assert_eq!(created["input_json"], json!({"goal": "contar"}));
    // Contract defaults of a run that has not executed.
    assert_eq!(created["replan_count"], 0);
    assert_eq!(created["plan_history"], json!([]));
    assert_eq!(created["executed_outputs"], json!([]));
    assert_eq!(created["run_memory"], Value::Null);
    assert_eq!(created["episode"], Value::Null);
    assert_eq!(created["verification_summary"]["counts"]["verified"], 0);
    let keys: Vec<&str> = created.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["id", "agent", "agent_name", "user", "session_id", "status", "input_json", "output_json", "final_text",
         "error", "verification_summary", "replan_count", "plan_history", "executed_outputs", "run_memory",
         "episode", "created_at", "started_at", "ended_at", "enqueued_at"]
    );
    let id = created["id"].as_i64().unwrap();

    let foreign = t.h.run(t.agent, t.other_id, json!({"goal": "ajeno"})).await.id;
    let listed = ids(&t.get("/api/runs/").send(&t.h.app).await.json());
    assert_eq!(listed, vec![id]);
    for action in ["", "steps/", "trace/", "progress/", "geojson/"] {
        let response = t.get(&format!("/api/runs/{foreign}/{action}")).send(&t.h.app).await;
        assert_eq!(response.status, StatusCode::NOT_FOUND, "{action}");
        assert_eq!(response.json(), json!({"detail": "No Run matches the given query."}));
    }
    for action in ["execute/", "feedback/"] {
        let response = t.post(&format!("/api/runs/{foreign}/{action}")).send(&t.h.app).await;
        assert_eq!(response.status, StatusCode::NOT_FOUND, "{action}");
    }
    assert!(t.h.engine.executed.lock().unwrap().is_empty());

    // Validation.
    let post = |body: Value| t.post("/api/runs/").json(body);
    assert_eq!(post(json!({})).send(&t.h.app).await.json(), json!({"agent": ["Este campo es requerido."]}));
    assert_eq!(
        post(json!({"agent": 0})).send(&t.h.app).await.json(),
        json!({"agent": ["Clave primaria \"0\" inválida - objeto no existe."]})
    );
    assert_eq!(
        post(json!({"agent": [1], "session_id": "s".repeat(65)})).send(&t.h.app).await.json(),
        json!({
            "agent": ["Tipo incorrecto. Se esperaba valor de clave primaria y se recibió list."],
            "session_id": ["Asegúrese de que este campo no tenga más de 64 caracteres."],
        })
    );

    // Update and delete.
    let path = format!("/api/runs/{id}/");
    let patched = Call::new(Method::PATCH, &path).token(&t.token).json(json!({"input_json": {"goal": "otra"}}));
    assert_eq!(patched.send(&t.h.app).await.json()["input_json"], json!({"goal": "otra"}));
    assert_eq!(Call::new(Method::DELETE, &path).token(&t.token).send(&t.h.app).await.status, StatusCode::NO_CONTENT);
    assert_eq!(t.get(&path).send(&t.h.app).await.status, StatusCode::NOT_FOUND);
    t.h.cleanup().await;
}

#[tokio::test]
async fn cannot_create_run_on_invisible_agent() {
    let Some(t) = Runs::new().await else { return };
    let private = t.h.agent("privado", Some(t.other_id), json!({})).await.id;
    let denied = t.post("/api/runs/").json(json!({"agent": private, "input_json": {}})).send(&t.h.app).await;
    assert_eq!(denied.status, StatusCode::FORBIDDEN);
    assert_eq!(denied.json(), json!({"detail": "No tienes acceso a este agente."}));
    let count: i64 =
        sqlx::query_scalar("SELECT count(*) FROM runs WHERE agent_id = $1").bind(private).fetch_one(t.h.db()).await.unwrap();
    assert_eq!(count, 0);
    let shared = t.post("/api/runs/").json(json!({"agent": t.agent, "input_json": {}})).send(&t.h.app).await;
    assert_eq!(shared.status, StatusCode::CREATED);
    t.h.cleanup().await;
}

#[tokio::test]
async fn execute_runs_and_returns_the_enriched_run() {
    let Some(t) = Runs::new().await else { return };
    let run = t.h.run(t.agent, t.user_id, json!({"goal": "¿Cuántos tramos hay?"})).await.id;
    let response = t.post(&format!("/api/runs/{run}/execute/")).send(&t.h.app).await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    let data = response.json();
    assert_eq!(*t.h.engine.executed.lock().unwrap(), vec![run]);
    assert_eq!(data["status"], "succeeded");
    assert_eq!(data["final_text"], "Hay 3 tramos.");
    assert!(data["started_at"].is_string() && data["ended_at"].is_string());
    // The steps of the output come with the defaults of the contract.
    let step = &data["executed_outputs"][0];
    assert_eq!(step["attempt_count"], 0);
    assert_eq!(step["depends_on"], json!([]));
    assert_eq!(step["verification"]["status"], "not_evaluated");
    // The counts are those of the lists, whatever the stored summary says.
    assert_eq!(data["verification_summary"]["counts"], json!({"verified": 0, "refuted": 0, "inconclusive": 0, "not_evaluated": 0}));
    assert_eq!(data["verification_summary"]["verified"], json!([]));

    // A finished run can be executed again; one that is running cannot.
    assert_eq!(t.post(&format!("/api/runs/{run}/execute/")).send(&t.h.app).await.status, StatusCode::OK);
    sqlx::query("UPDATE runs SET status = 'running', started_at = now() WHERE id = $1")
        .bind(run)
        .execute(t.h.db())
        .await
        .unwrap();
    let busy = t.post(&format!("/api/runs/{run}/execute/")).send(&t.h.app).await;
    assert_eq!(busy.status, StatusCode::CONFLICT);
    assert_eq!(busy.json(), json!({"error": "The run is already executing."}));
    assert_eq!(t.get(&format!("/api/runs/{run}/execute/")).send(&t.h.app).await.status, StatusCode::METHOD_NOT_ALLOWED);

    // An engine failure is a 500, not a hung request.
    let failing = t.h.run(t.agent, t.user_id, json!({"fail": true})).await.id;
    let failed = t.post(&format!("/api/runs/{failing}/execute/")).send(&t.h.app).await;
    assert_eq!(failed.status, StatusCode::INTERNAL_SERVER_ERROR);
    t.h.cleanup().await;
}

#[tokio::test]
async fn async_execute_answers_at_once() {
    let Some(t) = Runs::new().await else { return };
    let run = t.h.run(t.agent, t.user_id, json!({"goal": "x"})).await.id;
    let path = format!("/api/runs/{run}/execute/");

    let started = t.post(&format!("{path}?async=true")).send(&t.h.app).await;
    assert_eq!(started.status, StatusCode::ACCEPTED, "{}", started.text());
    assert_eq!(started.json()["status"], "running");
    assert_eq!(*t.h.engine.executed.lock().unwrap(), vec![run]);
    // Claimed: a second launch is a conflict.
    assert_eq!(t.post(&format!("{path}?async=1")).send(&t.h.app).await.status, StatusCode::CONFLICT);

    *t.h.engine.background.lock().unwrap() = Background::Busy;
    let busy = t.post(&path).json(json!({"async": true})).send(&t.h.app).await;
    assert_eq!(busy.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(busy.json(), json!({"error": "Too many runs are executing. Try again in a few seconds."}));
    *t.h.engine.background.lock().unwrap() = Background::AlreadyRunning;
    assert_eq!(t.post(&format!("{path}?async=yes")).send(&t.h.app).await.status, StatusCode::CONFLICT);

    // With the worker executor the run is only queued.
    *t.h.engine.background.lock().unwrap() = Background::Queue;
    let other = t.h.run(t.agent, t.user_id, json!({"goal": "y"})).await.id;
    let queued = t.post(&format!("/api/runs/{other}/execute/?async=true")).send(&t.h.app).await;
    assert_eq!(queued.status, StatusCode::ACCEPTED);
    assert_eq!(queued.json()["status"], "queued");
    assert!(queued.json()["enqueued_at"].is_string());
    // `?async=false` wins over the body and runs in the request.
    let sync = t.post(&format!("/api/runs/{other}/execute/?async=false")).json(json!({"async": true})).send(&t.h.app).await;
    assert_eq!((sync.status, sync.json()["status"].clone()), (StatusCode::OK, json!("succeeded")));
    t.h.cleanup().await;
}

#[tokio::test]
async fn steps_trace_and_progress() {
    let Some(t) = Runs::new().await else { return };
    let run = t.h.run(t.agent, t.user_id, json!({"goal": "contar"})).await.id;
    let pool = t.h.db().clone();
    let log = |kind: &'static str, name: &'static str, output: Value, error: &'static str| {
        let pool = pool.clone();
        async move {
            geoagents_common::steps::log_step(&pool, run, kind, name, json!({"in": 1}), output, 7, error).await.unwrap();
        }
    };
    log("llm", "planner", json!({"ok": true}), "").await;
    log("tool", "spatial.query_layer", json!({"ok": true, "reused": true}), "").await;
    log("tool", "spatial.nearby", json!({"ok": false}), "boom").await;

    let steps = t.get(&format!("/api/runs/{run}/steps/")).send(&t.h.app).await.json();
    let steps = steps.as_array().unwrap();
    assert_eq!(steps.len(), 3);
    let keys: Vec<&str> = steps[0].as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["id", "run", "idx", "kind", "name", "input_json", "output_json", "latency_ms", "error", "created_at"]);
    assert_eq!((steps[0]["run"].clone(), steps[0]["name"].clone(), steps[0]["input_json"].clone()), (json!(run), json!("planner"), json!({"in": 1})));
    let first_idx = steps[0]["idx"].as_i64().unwrap();

    let progress = t.get(&format!("/api/runs/{run}/progress/")).send(&t.h.app).await.json();
    assert_eq!(progress["status"], "queued");
    assert_eq!(progress["done"], false);
    assert_eq!(progress["steps"].as_array().unwrap().len(), 3);
    assert_eq!(progress["last_idx"], first_idx + 2);
    // Light steps: no inputs or outputs.
    assert_eq!(
        progress["steps"][1].as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(),
        ["idx", "kind", "name", "ok", "reused", "latency_ms", "error", "created_at"]
    );
    assert_eq!((progress["steps"][1]["ok"].clone(), progress["steps"][1]["reused"].clone()), (json!(true), json!(true)));
    assert_eq!((progress["steps"][2]["ok"].clone(), progress["steps"][2]["error"].clone()), (json!(false), json!("boom")));

    let after = t.get(&format!("/api/runs/{run}/progress/?after={}", first_idx + 1)).send(&t.h.app).await.json();
    assert_eq!(after["steps"].as_array().unwrap().len(), 1);
    assert_eq!(after["steps"][0]["name"], "spatial.nearby");
    let none = t.get(&format!("/api/runs/{run}/progress/?after={}", first_idx + 2)).send(&t.h.app).await.json();
    assert_eq!((none["steps"].clone(), none["last_idx"].clone()), (json!([]), json!(first_idx + 2)));
    let garbage = t.get(&format!("/api/runs/{run}/progress/?after=abc")).send(&t.h.app).await.json();
    assert_eq!(garbage["steps"].as_array().unwrap().len(), 3);

    t.post(&format!("/api/runs/{run}/execute/")).send(&t.h.app).await;
    let done = t.get(&format!("/api/runs/{run}/progress/?after=999999")).send(&t.h.app).await.json();
    assert_eq!((done["done"].clone(), done["final_text"].clone()), (json!(true), json!("Hay 3 tramos.")));

    let trace = t.get(&format!("/api/runs/{run}/trace/")).send(&t.h.app).await.json();
    assert_eq!(trace["trace"]["goal"], "contar");
    assert_eq!(trace["trace"]["stats"]["tool_steps_executed"], 1);
    assert_eq!(trace["trace"]["stats"]["persisted_steps"], 4);
    assert_eq!(trace["trace"]["plan"], json!({}));
    assert_eq!(trace["trace"]["executed_outputs"][0]["name"], "spatial.query_layer");
    assert_eq!(trace["steps"].as_array().unwrap().len(), 4);

    // Progress is private to the owner of the run.
    let foreign = Call::get(&format!("/api/runs/{run}/progress/")).token(&t.other_token).send(&t.h.app).await;
    assert_eq!(foreign.status, StatusCode::NOT_FOUND);
    t.h.cleanup().await;
}

#[tokio::test]
async fn runs_list_filters() {
    let Some(t) = Runs::new().await else { return };
    let other_agent = t.h.agent("otro", None, json!({})).await.id;
    let first = t.h.run(t.agent, t.user_id, json!({"goal": "a"})).await.id;
    let second = t.h.run(other_agent, t.user_id, json!({"goal": "b"})).await.id;
    sqlx::query("UPDATE runs SET status = 'succeeded', session_id = 'ses-1' WHERE id = $1")
        .bind(first)
        .execute(t.h.db())
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO run_memories (run_id, domain, verification_status, tools_used, tools_search, layers, layers_search, \
         analysis_types, analysis_types_search, failure_modes, failure_modes_search) \
         VALUES ($1, 'network', 'refuted', '[\"spatial.network_trace\"]', '|spatial.network_trace|', '[\"tramos_100%\"]', \
         '|tramos_100%|', '[\"trace\"]', '|trace|', '[\"hypothesis_refuted\"]', '|hypothesis_refuted|')",
    )
    .bind(first)
    .execute(t.h.db())
    .await
    .unwrap();

    let list = |query: &str| {
        let path = format!("/api/runs/?{query}");
        let (app, token) = (t.h.app.clone(), t.token.clone());
        async move { ids(&Call::get(&path).token(&token).send(&app).await.json()) }
    };
    assert_eq!(list("").await, vec![second, first]);
    // Only the fields of the run memory filter; anything else is ignored.
    assert_eq!(list("status=succeeded").await, vec![second, first]);
    assert_eq!(list("goal_signature=nope").await, Vec::<i64>::new());
    assert_eq!(list("verification_status=refuted").await, vec![first]);
    assert_eq!(list("domain=network").await, vec![first]);
    assert_eq!(list("domain=other").await, Vec::<i64>::new());
    assert_eq!(list("tool=spatial.network_trace").await, vec![first]);
    assert_eq!(list("layer=tramos_100%25").await, vec![first]);
    // LIKE wildcards in the value are literal text.
    assert_eq!(list("layer=tramos_1%25%25").await, Vec::<i64>::new());
    assert_eq!(list("analysis_type=trace&domain=network").await, vec![first]);
    assert_eq!(list("analysis_type=buffer").await, Vec::<i64>::new());

    let listed = t.get("/api/runs/?domain=network").send(&t.h.app).await.json();
    assert_eq!(listed[0]["run_memory"]["tools_used"], json!(["spatial.network_trace"]));
    assert_eq!(listed[0]["run_memory"]["verification_status"], "refuted");
    t.h.cleanup().await;
}

#[tokio::test]
async fn feedback_is_stored_and_teaches_the_episode() {
    let Some(t) = Runs::new().await else { return };
    let run = t.h.run(t.agent, t.user_id, json!({"goal": "a"})).await.id;
    let signature = t.h.name("goal");
    sqlx::query(
        "INSERT INTO episodes (run_id, goal_signature, domain, tool_sequence_signature, success) \
         VALUES ($1, $2, 'network', 'a>b', TRUE)",
    )
    .bind(run)
    .bind(&signature)
    .execute(t.h.db())
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO episode_patterns (goal_signature, domain, tool_sequence_signature, sample_size, success_count, \
         success_rate) VALUES ($1, 'network', 'a>b', 1, 1, 1.0)",
    )
    .bind(&signature)
    .execute(t.h.db())
    .await
    .unwrap();

    let path = format!("/api/runs/{run}/feedback/");
    let bad = t.post(&path).json(json!({"rating": 5})).send(&t.h.app).await;
    assert_eq!((bad.status, bad.json()), (StatusCode::BAD_REQUEST, json!({"error": "rating must be 1 or -1"})));
    let down = t.post(&path).json(json!({"rating": -1, "comment": "  mal  "})).send(&t.h.app).await;
    assert_eq!(down.status, StatusCode::OK);
    assert_eq!(down.json(), json!({"run": run, "rating": -1, "comment": "mal"}));
    let pattern: (i32, i32, i32, f64) = sqlx::query_as(
        "SELECT sample_size, success_count, failure_count, success_rate FROM episode_patterns WHERE goal_signature = $1",
    )
    .bind(&signature)
    .fetch_one(t.h.db())
    .await
    .unwrap();
    assert_eq!(pattern, (1, 0, 1, 0.0));

    // A second rating replaces the first.
    t.post(&path).json(json!({"rating": 1})).send(&t.h.app).await;
    let stored: Vec<(i16, String)> =
        sqlx::query_as("SELECT rating, comment FROM run_feedback WHERE run_id = $1").bind(run).fetch_all(t.h.db()).await.unwrap();
    assert_eq!(stored, vec![(1, String::new())]);
    let success: bool = sqlx::query_scalar("SELECT success FROM episodes WHERE run_id = $1").bind(run).fetch_one(t.h.db()).await.unwrap();
    assert!(success);

    sqlx::query("DELETE FROM episode_patterns WHERE goal_signature = $1").bind(&signature).execute(t.h.db()).await.unwrap();
    t.h.cleanup().await;
}

// ── Tools, GIS and LLM settings ────────────────────────────────────────────

#[tokio::test]
async fn tools_catalog_lists_every_registered_tool() {
    let Some(t) = Runs::new().await else { return };
    let tools = t.get("/api/tools/").send(&t.h.app).await.json();
    let names: Vec<&str> = tools.as_array().unwrap().iter().map(|tool| tool["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"utils.ping") && names.contains(&"spatial.query_layer"), "{names:?}");
    assert_eq!(names.len(), t.h.state.app.registry.names().len());
    assert!(tools[0].get("input_schema").is_some() || tools[0].get("description").is_some());

    let root = t.get("/api/").send(&t.h.app).await.json();
    assert_eq!(root, json!({"agents": "http://localhost/api/agents/", "runs": "http://localhost/api/runs/"}));
    let options = Call::new(Method::OPTIONS, "/api/tools/").token(&t.token).send(&t.h.app).await;
    assert_eq!((options.status, options.header("allow")), (StatusCode::OK, "GET, HEAD, OPTIONS"));
    t.h.cleanup().await;
}

#[tokio::test]
async fn gis_endpoints_hide_what_the_user_cannot_use() {
    let Some(t) = Runs::new().await else { return };
    let layer = json!({"name": "puntos", "table": "puntos", "geom_col": "geom", "id_col": "id", "geometry_kind": "point"});
    let private = t.h.agent("privado", Some(t.other_id), json!({"gis_layers_catalog": [layer]})).await.id;
    let mine = t.h.agent("mio", Some(t.user_id), json!({"gis_layers_catalog": [layer]})).await.id;
    let bbox = "west=0&south=0&east=1&north=1";

    let hidden = t.get(&format!("/api/gis/features/?agent_id={private}&layer=x&{bbox}")).send(&t.h.app).await;
    assert_eq!((hidden.status, hidden.json()), (StatusCode::NOT_FOUND, json!({"error": "Agent not found"})));
    let no_layer = t.get(&format!("/api/gis/features/?agent_id={mine}&{bbox}")).send(&t.h.app).await;
    assert_eq!(no_layer.json(), json!({"error": "Parameter 'layer' is required"}));
    let unknown = t.get(&format!("/api/gis/features/?agent_id={mine}&layer=nope&{bbox}")).send(&t.h.app).await;
    assert_eq!((unknown.status, unknown.json()), (StatusCode::NOT_FOUND, json!({"error": "Capa 'nope' no encontrada"})));
    let no_bbox = t.get(&format!("/api/gis/features/?agent_id={mine}&layer=puntos&west=a")).send(&t.h.app).await;
    assert_eq!(no_bbox.json(), json!({"error": "bbox parameters required: west, south, east, north"}));

    // Tiles: same access rules, and the path must be a tile.
    let tile = |agent: i64, rest: &str| t.get(&format!("/api/gis/tiles/{agent}/{rest}"));
    assert_eq!(tile(private, "puntos/14/1/1.mvt").send(&t.h.app).await.status, StatusCode::NOT_FOUND);
    let out = tile(mine, "puntos/2/9/0.mvt").send(&t.h.app).await;
    assert_eq!((out.status, out.json()), (StatusCode::BAD_REQUEST, json!({"error": "Tile out of range"})));
    assert_eq!(tile(mine, "nope/14/1/1.mvt").send(&t.h.app).await.status, StatusCode::NOT_FOUND);
    let not_a_tile = tile(mine, "puntos/14/1/1.png").send(&t.h.app).await;
    assert_eq!(not_a_tile.status, StatusCode::NOT_FOUND);
    assert!(not_a_tile.header("content-type").starts_with("text/html"));
    // Below the minimum zoom the tile is empty and nothing is queried.
    let low = tile(mine, "puntos/0/0/0.mvt").send(&t.h.app).await;
    assert_eq!(low.status, StatusCode::NO_CONTENT);
    assert_eq!(low.header("cache-control"), "private, max-age=60");

    let bridge = t.get(&format!("/api/gis/mvt/bridge/?agent_id={mine}")).send(&t.h.app).await;
    assert_eq!(bridge.status, StatusCode::OK);
    assert!(bridge.text().contains(&format!("/api/gis/tiles/{mine}/puntos/")), "{}", bridge.text());
    assert_eq!(t.get(&format!("/api/gis/mvt/bridge/?agent_id={private}")).send(&t.h.app).await.status, StatusCode::NOT_FOUND);

    // Testing a connection: missing data is reported, not raised; the stored
    // password is only used by who manages the agent.
    let probe = |body: Value| t.post("/api/gis/connections/test/").json(body);
    let missing = probe(json!({"connection": {"host": "db"}})).send(&t.h.app).await;
    assert_eq!(missing.json(), json!({"ok": false, "error": "Missing: db_name, user"}));
    assert_eq!(probe(json!({"connection": "x"})).send(&t.h.app).await.status, StatusCode::BAD_REQUEST);
    let foreign = probe(json!({"connection": {"host": "db", "db_name": "g", "user": "u"}, "agent_id": private}));
    assert_eq!(foreign.send(&t.h.app).await.status, StatusCode::NOT_FOUND);
    t.h.cleanup().await;
}

#[tokio::test]
async fn llm_settings_are_for_staff_and_never_return_the_key() {
    use futures::FutureExt;
    let Some(h) = Harness::with(false, |s| s.llm_settings_from_db = true).await else { return };

    // The settings row is a singleton of the database: it is put back at the
    // end, also when an assertion fails.
    type Row = (String, String, String, String, String);
    let saved: Option<Row> = sqlx::query_as("SELECT provider, api_key, base_url, model, effort FROM llm_settings")
        .fetch_optional(h.db())
        .await
        .unwrap();
    sqlx::query("DELETE FROM llm_settings").execute(h.db()).await.unwrap();
    let outcome = std::panic::AssertUnwindSafe(llm_settings_flow(&h)).catch_unwind().await;
    sqlx::query("DELETE FROM llm_settings").execute(h.db()).await.unwrap();
    if let Some((provider, api_key, base_url, model, effort)) = saved {
        sqlx::query(
            "INSERT INTO llm_settings (id, provider, api_key, base_url, model, effort) VALUES ($1, $2, $3, $4, $5, $6)",
        )
        .bind(geoagents_common::models::LLM_SETTINGS_ID)
        .bind(provider)
        .bind(api_key)
        .bind(base_url)
        .bind(model)
        .bind(effort)
        .execute(h.db())
        .await
        .unwrap();
    }
    h.cleanup().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

async fn llm_settings_flow(h: &Harness) {
    let (_, user) = h.user("ana", false).await;
    let (_, staff) = h.user("jefa", true).await;
    let path = "/api/llm/settings/";

    let read = Call::get(path).token(&user).send(&h.app).await;
    assert_eq!(read.status, StatusCode::OK, "{}", read.text());
    let read = read.json();
    assert_eq!(read["can_manage"], false);
    assert_ne!(read["source"], "database");
    assert!(read["providers"].as_array().is_some_and(|providers| !providers.is_empty()));

    // Only staff changes, lists models or tests.
    let body = json!({"provider": "openai-compatible", "api_key": "sk-test-123", "base_url": "http://127.0.0.1:9/v1",
                      "model": "modelo-x", "effort": "low"});
    for (method, url) in [(Method::PUT, path), (Method::DELETE, path), (Method::POST, "/api/llm/models/"),
                          (Method::POST, "/api/llm/test/"), (Method::POST, "/api/llm/evals/")] {
        let denied = Call::new(method, url).token(&user).json(body.clone()).send(&h.app).await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN, "{url}");
        assert_eq!(denied.json(), json!({"detail": "Only staff users can change or test the LLM configuration."}));
    }

    let put = |body: Value| Call::new(Method::PUT, path).token(&staff).json(body);
    let stored = put(body.clone()).send(&h.app).await;
    assert_eq!(stored.status, StatusCode::OK, "{}", stored.text());
    assert!(!stored.text().contains("sk-test-123"));
    let stored = stored.json();
    assert_eq!(stored["provider"], "openai-compatible");
    assert_eq!(stored["model"], "modelo-x");
    assert_eq!(stored["effective_model"], "modelo-x");
    assert_eq!(stored["base_url"], "http://127.0.0.1:9/v1");
    assert_eq!(stored["has_api_key"], true);
    assert_eq!(stored["source"], "database");
    assert_eq!(stored["can_manage"], true);
    // Encrypted at rest.
    let at_rest: String = sqlx::query_scalar("SELECT api_key FROM llm_settings").fetch_one(h.db()).await.unwrap();
    assert_ne!(at_rest, "sk-test-123");
    assert_eq!(secrets::decrypt(h.state.settings(), &at_rest), "sk-test-123");

    // An empty key keeps the stored one only for the same provider and URL.
    let mut same = body.clone();
    same["api_key"] = json!("");
    same["model"] = json!("modelo-y");
    assert_eq!(put(same.clone()).send(&h.app).await.json()["has_api_key"], true);
    let at_rest: String = sqlx::query_scalar("SELECT api_key FROM llm_settings").fetch_one(h.db()).await.unwrap();
    assert_eq!(secrets::decrypt(h.state.settings(), &at_rest), "sk-test-123");
    same["base_url"] = json!("http://127.0.0.1:9/other");
    put(same).send(&h.app).await;
    let at_rest: String = sqlx::query_scalar("SELECT api_key FROM llm_settings").fetch_one(h.db()).await.unwrap();
    assert_eq!(secrets::decrypt(h.state.settings(), &at_rest), "");

    for (bad, message) in [
        (json!({"provider": "openai", "effort": "huge"}), "Unknown effort 'huge'"),
        (json!({"provider": "openai", "base_url": "ftp://x"}), "base_url must start with http:// or https://"),
        (json!({"provider": "openai-compatible"}), "base_url is required for openai-compatible"),
    ] {
        let response = put(bad).send(&h.app).await;
        assert_eq!((response.status, response.json()), (StatusCode::BAD_REQUEST, json!({"error": message})));
    }
    assert_eq!(put(json!({"provider": "nope"})).send(&h.app).await.status, StatusCode::BAD_REQUEST);

    // A provider that cannot be reached is reported, not raised.
    let models = Call::post("/api/llm/models/").token(&staff).json(body.clone()).send(&h.app).await;
    assert_eq!(models.status, StatusCode::OK);
    let models = models.json();
    assert_eq!((models["ok"].clone(), models["models"].clone()), (json!(false), json!([])));
    assert!(models["error"].as_str().is_some_and(|error| !error.is_empty() && error.chars().count() <= 600));
    let test = Call::post("/api/llm/test/").token(&staff).json(body.clone()).send(&h.app).await.json();
    assert_eq!(test["ok"], false);
    assert!(test["latency_ms"].is_number());

    // Deleting goes back to the environment.
    let deleted = Call::new(Method::DELETE, path).token(&staff).send(&h.app).await.json();
    assert_ne!(deleted["source"], "database");

}
