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

## Performance vs the Python version

Both servers were measured on the same machine against the same PostgreSQL
and the same demo data (158 points, 109 lines, 7 zones). Full dossier with
charts (in Spanish): [`docs/benchmark.html`](docs/benchmark.html). Raw
medians: [`bench/results.json`](bench/results.json).

**Short answer:** the Rust server does the same work with about 5x the run
throughput, 12-33x the HTTP throughput, about 1/30 of the memory and 1/7 of
the CPU. It does **not** make a real planned run feel faster: with a real
LLM, 98-99 % of the wall time is the model answering.

### Setup

| | Python | Rust |
|---|---|---|
| Server | Django + gunicorn, 8 workers x 4 threads, `DEBUG=false` | `geoagents serve`, release build |
| Runtime | Python 3.13 | single 25.8 MB binary |
| Machine | i7-9700K (8 cores), 31 GB RAM, PostgreSQL 18 + PostGIS on localhost | same |

To leave the model out of the measurement, planned runs talk to a fake
OpenAI-compatible server that answers at once with a fixed plan and a fixed
synthesis (`bench/fake_llm.py`). Every figure is the median of 5 rounds
(3 for the HTTP endpoints); run history is emptied before each case.

### Run pipeline (create + execute, through the HTTP API)

16 concurrent clients for 8 s; "sequential" is one client, 150 runs.

| Case | Runs/s Python | Runs/s Rust | | p50 sequential Python | p50 sequential Rust | Server CPU per run Python | Server CPU per run Rust |
|---|---:|---:|---|---:|---:|---:|---:|
| Tool run: `spatial.query_layer` | 107 | 538 | **5.0x** | 121 ms | 59 ms | 27.6 ms | 3.9 ms |
| Tool run: `spatial.spatial_join` | 96 | 557 | **5.8x** | 85 ms | 58 ms | 28.0 ms | 3.6 ms |
| Tool run: `spatial.network_trace` | 138 | 711 | **5.2x** | 110 ms | 47 ms | 25.7 ms | 2.8 ms |
| Planned run (fake LLM: plan + tool + synthesis) | 86 | 301 | **3.5x** | 124 ms | 102 ms | 37.5 ms | 9.3 ms |

Sequential latency is mostly PostgreSQL: a run writes about a dozen rows
(steps, episode, memory, pattern), each in its own synchronous commit, and
both servers pay that. It was bimodal on this machine, which was also busy
with other work: on a quieter run the same Rust tool cases took 18-22 ms and
the Python ones 44-60 ms.

Under concurrency the Python server failed 64 of 20 112 runs (0.3 %) with a
check-constraint error on `agents_core_episodepattern` (`failure_count`
going to -1): two workers updating the same pattern row at once. The Rust
port updates that row with one atomic upsert and had 0 errors in 85 548 runs.

### HTTP endpoints (`ab`, keep-alive, 8 s each)

| Endpoint | Req/s Python (c=64) | Req/s Rust (c=64) | | p99 Python | p99 Rust |
|---|---:|---:|---|---:|---:|
| `GET /api/tools/` (26 KB JSON) | 746 | 11 359 | **15x** | 178 ms | 12 ms |
| `GET /api/agents/{id}/` | 657 | 21 858 | **33x** | 237 ms | 5 ms |
| `GET /api/gis/features/` (PostGIS, 14 KB GeoJSON) | 313 | 3 670 | **12x** | 452 ms | 21 ms |
| MVT tile (PostGIS `ST_AsMVT`) | 218 | 6 504 | **30x** | 714 ms | 12 ms |
| `GET /api/gis/mvt/bridge/` | 707 | 18 957 | **27x** | 189 ms | 5 ms |

With a single client the gap is 3x to 24x (for instance the MVT tile:
47 req/s vs 209 req/s).

### Footprint

| | Python | Rust |
|---|---:|---:|
| Start to first healthy response | ~800 ms | ~25 ms |
| Memory, idle | 846 MB (8 workers; 156 MB with 1) | 14 MB |
| Memory after the whole benchmark | 1 449 MB | 44 MB |
| What gets deployed | interpreter + 167 MB virtualenv | one 25.8 MB binary |

### With a real LLM

Three planned runs against the real model on each server:

| Goal | Python total | of which LLM | Rust total | of which LLM |
|---|---:|---:|---:|---:|
| Count points and the zones that contain them | 8.4 s | 8.2 s | 10.2 s | 10.1 s |
| Lines that cross a zone | 7.3 s | 6.7 s | 5.6 s | 5.5 s |
| What is within 100 m of the map centre | 6.6 s | 6.5 s | 7.1 s | 7.0 s |

Everything that is not the model takes 94-110 ms in Rust and 112-568 ms in
Python. The differences between the totals are the model's own variance.

### Is it worth it?

- **Yes** when the server has to hold many users, serve map tiles or
  GeoJSON at volume, run on a small VPS or start instantly: a tenth of the
  hardware does the job, and the tail latency under load is 10-50x lower.
- **No** if the goal is a faster answer to one user asking one question:
  the model is the bottleneck and both servers wait for it equally.
- The cost is a second codebase to keep in step with the Python one, which
  remains the reference implementation and has had more real use.

To repeat it: start both servers pointing at `bench/fake_llm.py`, then run
`bench/runs_bench.py <port> <token> <agent_id>` and
`bench/ab_bench.sh <port> <token> <agent_id>` against each. `runs_bench.py`
reads `SERVER_PID` (to count server CPU) and `RESET_CMD` (a shell command
that empties the run history) from the environment.

## License

Copyright (C) 2026 Juanma Quijada

geoagents_rust is **dual-licensed**:

* **Open source: [GNU AGPL-3.0-or-later](LICENSE), free of charge.** You may use,
  study, change and share it for any purpose, including commercial work. If you
  distribute it, or let people use a modified version over a network, you must
  offer them the complete source of your version under the same licence.
* **Commercial licence, on request.** If you want to build geoagents_rust into a
  proprietary product or a closed online service without publishing your
  source, you can buy a commercial licence from the copyright holder, Juan
  Manuel Quijada. Contact him through [GitHub](https://github.com/juaquicar).

The AGPL is a deliberate choice: geoagents_rust is mostly used as a network service,
and under a permissive licence anyone could turn it into a closed SaaS without
giving anything back. The AGPL keeps every improvement open; the commercial
licence covers those who cannot work under it.

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md), including
the licensing terms for contributions.
