# GeoAgents (Rust)

Rust port of [GeoAgents](https://github.com/juaquicar/GeoAgents): a framework of AI agents
that plan, execute and verify geospatial (GIS) analysis on PostGIS.

It is a single binary, `geoagents`, with the same HTTP API, MCP server, planner and
synthesizer prompts, tools and map viewer as the Python/Django version.

```text
plan -> execute -> verify -> optional replan -> synthesize -> persist memory
```

## What is in it

- **27 tools**: `spatial.*` (query, nearby, intersects, aggregate, buffer, dissolve, clip,
  overlay, spatial join, DBSCAN clusters, Voronoi, topology check…), network tools
  (`spatial.network_trace`, `spatial.route_cost`, `spatial.network_service_area`) and `utils.*`.
- **Planner and synthesizer** over OpenAI, Anthropic, OpenCode Go or any OpenAI-compatible
  endpoint, with structured outputs, plan validation and normalization, and planner evals.
- **Runner**: parallel waves of steps, `$step:` references, success criteria, retries,
  timeouts enforced in PostgreSQL, replanning, and run memory / episodes.
- **REST API** with token auth, agents with their own PostGIS connections (passwords
  encrypted at rest), background runs (in-process or a database queue with workers).
- **MCP server** (`POST /mcp`) with an OAuth 2.1 authorization server and a Cloudflare tunnel command.
- **Viewer** (chat + MapLibre map with vector tiles), served from `frontend/dist`.

## Quick start

Requirements: Rust (stable) and a PostgreSQL with PostGIS. `docker compose up -d` starts one
on port 5433 with the default credentials.

```bash
cp .env.example .env            # set the LLM key; GEOAGENTS_DEBUG=true for local use
cargo build --release
BIN=target/release/geoagents

$BIN migrate                    # create the tables
$BIN bootstrap-db               # demo layers and the demo agent
$BIN seed-demo-network          # optional: a fictional fibre network to play with
$BIN createuser --username admin --staff
$BIN serve                      # http://127.0.0.1:8000
```

Open `http://127.0.0.1:8000/`, log in and ask the demo agent something.

From the API:

```bash
TOKEN=$(curl -s -X POST localhost:8000/api/token/ -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"..."}' | jq -r .token)

curl -s -X POST localhost:8000/api/runs/ -H "Authorization: Token $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"agent": 1, "input_json": {"goal": "How many points are inside each zone?"}}'

curl -s -X POST localhost:8000/api/runs/1/execute/ -H "Authorization: Token $TOKEN"
```

## Commands

| Command | Purpose |
|---|---|
| `serve [--host] [--port] [--no-migrate]` | HTTP server: API, MCP and viewer |
| `migrate` | Apply pending database migrations |
| `createuser`, `changepassword`, `token` | Users and API tokens |
| `run-worker` | Execute queued runs (`AGENTS_RUN_EXECUTOR=worker`) |
| `mcp-tunnel` | Publish the MCP server through a Cloudflare tunnel |
| `eval-planner` | Run the planner eval suite against the real LLM |
| `inspect-gis` | Inspect a PostGIS database and print its layer catalog |
| `bootstrap-db`, `seed-demo-network` | Demo data |

`geoagents <command> --help` lists the options of each one.

## Configuration

Everything is read from the environment or `.env` (see [`.env.example`](.env.example)). The
variable names are the ones of the Python version, so an existing `.env` works;
`DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS` and `DJANGO_BEHIND_PROXY` are
accepted as aliases of the `GEOAGENTS_*` names.

## Layout

| Crate | Contents |
|---|---|
| `crates/common` | Settings, models and migrations, secrets, execution context, tool contract, GIS database access |
| `crates/gis` | Core spatial and network tools, database inspection, vector tiles |
| `crates/geoproc` | Geoprocessing tools |
| `crates/llm` | LLM client, planner, plan validation and postprocessing, synthesizer, heuristics, evals |
| `crates/core` | Runner, run memory, map selection, background runs |
| `crates/server` | HTTP API, MCP + OAuth, viewer, CLI (`geoagents` binary) |

## Tests

```bash
cargo test --workspace
```

Integration tests need the database of `.env` (PostgreSQL + PostGIS); without it they are
skipped. They create their fixtures in schemas of their own and remove them. No test calls a
real LLM: the provider is a local fake server.

## Differences from the Python version

The HTTP contract, the tools and the prompts are the same; the documentation of the original
project ([API](https://github.com/juaquicar/GeoAgents/blob/main/docs/api.md),
[tools](https://github.com/juaquicar/GeoAgents/blob/main/docs/tools.md),
[agents](https://github.com/juaquicar/GeoAgents/blob/main/docs/agents.md),
[MCP](https://github.com/juaquicar/GeoAgents/blob/main/docs/mcp.md)) applies, with
`python manage.py <command>` replaced by `geoagents <command>`. What differs:

- **Own database schema** (`users`, `agents`, `runs`…), not Django's tables. There is no
  data migration from a Python installation. Password hashes and encrypted secrets use the
  same formats, so they can be copied over if the secret key is the same.
- **No Django admin** and no session login for the API; users are managed with the CLI.
- **Datetimes** in API responses are UTC (`...Z`), not Europe/Madrid offsets.
- **Error texts** carry the message without the Python exception class
  (`Unknown layer: x`, not `ValueError: Unknown layer: x`).
- **GIS sessions are always read-only**, also on the global GIS database.
- **OAuth login state** of the MCP authorization pages is held in signed cookies, and rate
  limits are kept per process.
- Background runs in `thread` mode are tokio tasks of the server process.

## License

MIT. See [LICENSE](LICENSE).
