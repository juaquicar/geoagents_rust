-- GeoAgents (Rust) — initial schema.

CREATE TABLE users (
    id            BIGSERIAL PRIMARY KEY,
    username      VARCHAR(150) NOT NULL UNIQUE,
    password_hash TEXT NOT NULL DEFAULT '',
    email         VARCHAR(254) NOT NULL DEFAULT '',
    is_active     BOOLEAN NOT NULL DEFAULT TRUE,
    is_staff      BOOLEAN NOT NULL DEFAULT FALSE,
    is_superuser  BOOLEAN NOT NULL DEFAULT FALSE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- API tokens (`Authorization: Token <key>`). One per user.
CREATE TABLE auth_tokens (
    key        VARCHAR(40) PRIMARY KEY,
    user_id    BIGINT NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE agents (
    id                     BIGSERIAL PRIMARY KEY,
    name                   VARCHAR(120) NOT NULL UNIQUE,
    owner_id               BIGINT REFERENCES users(id) ON DELETE SET NULL,
    system_prompt          TEXT NOT NULL DEFAULT '',
    is_active              BOOLEAN NOT NULL DEFAULT TRUE,
    profile                VARCHAR(20) NOT NULL DEFAULT 'compact',
    llm_model              VARCHAR(200) NOT NULL DEFAULT '',
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    tool_allowlist         JSONB NOT NULL DEFAULT '[]',
    -- Passwords inside are stored encrypted (enc:v1:...).
    gis_db_connections     JSONB NOT NULL DEFAULT '[]',
    gis_layers_catalog     JSONB NOT NULL DEFAULT '[]',
    gis_catalog_updated_at TIMESTAMPTZ
);

-- Single row (id = 1). api_key is stored encrypted.
CREATE TABLE llm_settings (
    id         BIGINT PRIMARY KEY,
    provider   VARCHAR(32) NOT NULL,
    api_key    TEXT NOT NULL DEFAULT '',
    base_url   VARCHAR(500) NOT NULL DEFAULT '',
    model      VARCHAR(200) NOT NULL DEFAULT '',
    effort     VARCHAR(16) NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_by BIGINT REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE runs (
    id          BIGSERIAL PRIMARY KEY,
    agent_id    BIGINT NOT NULL REFERENCES agents(id) ON DELETE RESTRICT,
    user_id     BIGINT REFERENCES users(id) ON DELETE SET NULL,
    status      VARCHAR(16) NOT NULL DEFAULT 'queued',
    input_json  JSONB NOT NULL DEFAULT '{}',
    output_json JSONB NOT NULL DEFAULT '{}',
    error       TEXT NOT NULL DEFAULT '',
    started_at  TIMESTAMPTZ,
    ended_at    TIMESTAMPTZ,
    enqueued_at TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    step_seq    INTEGER NOT NULL DEFAULT 0,
    final_text  TEXT NOT NULL DEFAULT '',
    session_id  VARCHAR(64) NOT NULL DEFAULT ''
);
CREATE INDEX runs_agent_idx ON runs (agent_id);
CREATE INDEX runs_user_idx ON runs (user_id);
CREATE INDEX runs_enqueued_idx ON runs (enqueued_at);
CREATE INDEX runs_session_idx ON runs (session_id);

CREATE TABLE run_steps (
    id          BIGSERIAL PRIMARY KEY,
    run_id      BIGINT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    idx         INTEGER NOT NULL DEFAULT 0,
    kind        VARCHAR(16) NOT NULL,
    name        VARCHAR(120) NOT NULL DEFAULT '',
    input_json  JSONB NOT NULL DEFAULT '{}',
    output_json JSONB NOT NULL DEFAULT '{}',
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    error       TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX run_steps_run_idx ON run_steps (run_id, idx);
CREATE INDEX run_steps_run_kind ON run_steps (run_id, kind);

CREATE TABLE run_memories (
    id                      BIGSERIAL PRIMARY KEY,
    run_id                  BIGINT NOT NULL UNIQUE REFERENCES runs(id) ON DELETE CASCADE,
    normalized_goal         TEXT NOT NULL DEFAULT '',
    goal_signature          VARCHAR(255) NOT NULL DEFAULT '',
    domain                  VARCHAR(64) NOT NULL DEFAULT '',
    analysis_types          JSONB NOT NULL DEFAULT '[]',
    analysis_types_search   TEXT NOT NULL DEFAULT '',
    layers                  JSONB NOT NULL DEFAULT '[]',
    layers_search           TEXT NOT NULL DEFAULT '',
    tools_used              JSONB NOT NULL DEFAULT '[]',
    tools_search            TEXT NOT NULL DEFAULT '',
    tool_sequence_signature VARCHAR(255) NOT NULL DEFAULT '',
    final_plan              JSONB NOT NULL DEFAULT '{}',
    plan_history            JSONB NOT NULL DEFAULT '[]',
    structured_results      JSONB NOT NULL DEFAULT '{}',
    verification_summary    JSONB NOT NULL DEFAULT '{}',
    verification_status     VARCHAR(32) NOT NULL DEFAULT '',
    outcome                 JSONB NOT NULL DEFAULT '{}',
    errors                  JSONB NOT NULL DEFAULT '[]',
    failure_modes           JSONB NOT NULL DEFAULT '[]',
    failure_modes_search    TEXT NOT NULL DEFAULT '',
    replans                 JSONB NOT NULL DEFAULT '[]',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX run_memories_goal_sig ON run_memories (goal_signature, tool_sequence_signature);
CREATE INDEX run_memories_domain ON run_memories (domain, verification_status);
CREATE INDEX run_memories_tool_seq ON run_memories (tool_sequence_signature);
CREATE INDEX run_memories_verif ON run_memories (verification_status);

CREATE TABLE episodes (
    id                      BIGSERIAL PRIMARY KEY,
    run_id                  BIGINT NOT NULL UNIQUE REFERENCES runs(id) ON DELETE CASCADE,
    normalized_goal         TEXT NOT NULL DEFAULT '',
    goal_signature          VARCHAR(255) NOT NULL DEFAULT '',
    domain                  VARCHAR(64) NOT NULL DEFAULT '',
    analysis_types          JSONB NOT NULL DEFAULT '[]',
    tools_used              JSONB NOT NULL DEFAULT '[]',
    tool_sequence           JSONB NOT NULL DEFAULT '[]',
    tool_sequence_signature VARCHAR(255) NOT NULL DEFAULT '',
    outcome_status          VARCHAR(32) NOT NULL DEFAULT '',
    verification_status     VARCHAR(32) NOT NULL DEFAULT '',
    success                 BOOLEAN NOT NULL DEFAULT FALSE,
    failure_mode            VARCHAR(255) NOT NULL DEFAULT '',
    failure_modes           JSONB NOT NULL DEFAULT '[]',
    recommended_strategy    TEXT NOT NULL DEFAULT '',
    verification_summary    JSONB NOT NULL DEFAULT '{}',
    evidence                JSONB NOT NULL DEFAULT '{}',
    replan_count            INTEGER NOT NULL DEFAULT 0,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX episodes_goal_domain ON episodes (goal_signature, domain);
CREATE INDEX episodes_tool_seq ON episodes (tool_sequence_signature, success);
CREATE INDEX episodes_domain ON episodes (domain);
CREATE INDEX episodes_outcome ON episodes (outcome_status);
CREATE INDEX episodes_verif ON episodes (verification_status);

CREATE TABLE episode_patterns (
    id                      BIGSERIAL PRIMARY KEY,
    goal_signature          VARCHAR(255) NOT NULL DEFAULT '',
    domain                  VARCHAR(64) NOT NULL DEFAULT '',
    tool_sequence_signature VARCHAR(255) NOT NULL DEFAULT '',
    tool_sequence           JSONB NOT NULL DEFAULT '[]',
    sample_size             INTEGER NOT NULL DEFAULT 0,
    success_count           INTEGER NOT NULL DEFAULT 0,
    failure_count           INTEGER NOT NULL DEFAULT 0,
    success_rate            DOUBLE PRECISION NOT NULL DEFAULT 0,
    last_outcome_status     VARCHAR(32) NOT NULL DEFAULT '',
    last_failure_mode       VARCHAR(255) NOT NULL DEFAULT '',
    recommended_strategy    TEXT NOT NULL DEFAULT '',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (goal_signature, domain, tool_sequence_signature)
);
CREATE INDEX episode_patterns_domain ON episode_patterns (domain, success_rate);
CREATE INDEX episode_patterns_goal ON episode_patterns (goal_signature, success_rate);

CREATE TABLE run_feedback (
    id         BIGSERIAL PRIMARY KEY,
    run_id     BIGINT NOT NULL UNIQUE REFERENCES runs(id) ON DELETE CASCADE,
    user_id    BIGINT REFERENCES users(id) ON DELETE SET NULL,
    rating     SMALLINT NOT NULL,
    comment    TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- OAuth 2.1 authorization server of the MCP endpoint. Secrets, codes and
-- tokens are stored only as SHA-256 hashes.
CREATE TABLE oauth_clients (
    id                         BIGSERIAL PRIMARY KEY,
    client_id                  VARCHAR(80) NOT NULL UNIQUE,
    client_secret_hash         VARCHAR(64) NOT NULL DEFAULT '',
    client_name                VARCHAR(200) NOT NULL DEFAULT '',
    redirect_uris              JSONB NOT NULL DEFAULT '[]',
    token_endpoint_auth_method VARCHAR(32) NOT NULL DEFAULT 'none',
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at               TIMESTAMPTZ
);

CREATE TABLE oauth_codes (
    id             BIGSERIAL PRIMARY KEY,
    code_hash      VARCHAR(64) NOT NULL UNIQUE,
    client_id      BIGINT NOT NULL REFERENCES oauth_clients(id) ON DELETE CASCADE,
    user_id        BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    redirect_uri   VARCHAR(500) NOT NULL,
    code_challenge VARCHAR(128) NOT NULL,
    scope          VARCHAR(100) NOT NULL DEFAULT 'geoagents',
    resource       VARCHAR(500) NOT NULL DEFAULT '',
    expires_at     TIMESTAMPTZ NOT NULL,
    consumed_at    TIMESTAMPTZ,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE oauth_tokens (
    id                 BIGSERIAL PRIMARY KEY,
    access_token_hash  VARCHAR(64) NOT NULL UNIQUE,
    refresh_token_hash VARCHAR(64) NOT NULL UNIQUE,
    client_id          BIGINT NOT NULL REFERENCES oauth_clients(id) ON DELETE CASCADE,
    user_id            BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    scope              VARCHAR(100) NOT NULL DEFAULT 'geoagents',
    resource           VARCHAR(500) NOT NULL DEFAULT '',
    access_expires_at  TIMESTAMPTZ NOT NULL,
    refresh_expires_at TIMESTAMPTZ NOT NULL,
    revoked_at         TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at       TIMESTAMPTZ
);
