//! Demo data in GeoAgents own database: `bootstrap-db` (tables, a few
//! features and the demo agent) and `seed-demo-network` (a richer fictional
//! fibre network). Ports of scripts/bootstrap_geoagents_db.py and
//! scripts/seed_demo_network.py.

use geoagents_common::gis::quote_col;
use geoagents_common::models::Agent;
use serde_json::{json, Value};
use sqlx::PgPool;

use crate::AppState;

pub const AGENT_NAME: &str = "demo-gis-agent";

const AGENT_SYSTEM_PROMPT: &str = "You are a demo GIS agent.\n\
Your job is to analyse spatial context, query layers and trace network routes\n\
using only the allowed tools.";

/// Instructions of the demo agent for the fibre network: its vocabulary, so
/// that the planner knows in which layer and with which filter to look.
const NETWORK_INSTRUCTIONS: &str = "\
You are a demo GIS agent for a fictional fibre (FTTH) network. Analyse spatial
context, query layers and trace network routes using only the allowed tools.

Domain:
- demo_points holds the network equipment; `category` tells the kind:
  \"olt\" (the head-end, OLT-CENTRAL), \"cto\" (distribution boxes, named CTO-07),
  \"ont\" (customer terminals: a client, customer or subscriber is an ONT, named
  ONT-07-2 = second client of CTO-07) and \"manhole\" (named MH-34).
- demo_lines holds the cable routes along the streets (named \"Street E3-2\");
  `category` is \"trunk\" or \"distribution\". It is the network for route tools.
- demo_polygons holds the zones (Old Town, Riverside...); `category` is the
  land use: residential, commercial, industrial or park.
When a question is about one kind of equipment, filter demo_points by category.";

const DEMO_LAYERS: [(&str, &str); 3] =
    [("demo_points", "point"), ("demo_lines", "line"), ("demo_polygons", "polygon")];

const VECTOR_SQL: &str = "
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS demo_points (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    the_geom geometry(Point, 4326)
);
ALTER TABLE demo_points ADD COLUMN IF NOT EXISTS category VARCHAR(50);
CREATE INDEX IF NOT EXISTS demo_points_geom_gix ON demo_points USING GIST (the_geom);

CREATE TABLE IF NOT EXISTS demo_lines (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    the_geom geometry(LineString, 4326)
);
ALTER TABLE demo_lines ADD COLUMN IF NOT EXISTS category VARCHAR(50);
CREATE INDEX IF NOT EXISTS demo_lines_geom_gix ON demo_lines USING GIST (the_geom);

CREATE TABLE IF NOT EXISTS demo_polygons (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    the_geom geometry(Polygon, 4326)
);
ALTER TABLE demo_polygons ADD COLUMN IF NOT EXISTS category VARCHAR(50);
CREATE INDEX IF NOT EXISTS demo_polygons_geom_gix ON demo_polygons USING GIST (the_geom);
";

const RESET_SQL: &str = "TRUNCATE TABLE demo_points, demo_lines, demo_polygons RESTART IDENTITY;";

const SEED_SQL: &str = "
INSERT INTO demo_polygons (name, category, the_geom) VALUES
('Zona Norte', 'coverage', ST_GeomFromText(
    'POLYGON((-6.0600 37.3260, -6.0530 37.3260, -6.0530 37.3300, -6.0600 37.3300, -6.0600 37.3260))', 4326)),
('Zona Sur', 'coverage', ST_GeomFromText(
    'POLYGON((-6.0600 37.3200, -6.0530 37.3200, -6.0530 37.3260, -6.0600 37.3260, -6.0600 37.3200))', 4326));

-- Lines connected end to end, for the network trace.
INSERT INTO demo_lines (name, category, the_geom) VALUES
('Tramo 1', 'fiber', ST_GeomFromText('LINESTRING(-6.0595 37.3210, -6.0585 37.3220)', 4326)),
('Tramo 2', 'fiber', ST_GeomFromText('LINESTRING(-6.0585 37.3220, -6.0570 37.3235)', 4326)),
('Tramo 3', 'fiber', ST_GeomFromText('LINESTRING(-6.0570 37.3235, -6.0555 37.3250)', 4326)),
('Tramo 4', 'fiber', ST_GeomFromText('LINESTRING(-6.0555 37.3250, -6.0540 37.3270)', 4326));

INSERT INTO demo_points (name, category, the_geom) VALUES
('CTO-01', 'cto', ST_GeomFromText('POINT(-6.0592 37.3212)', 4326)),
('CTO-02', 'cto', ST_GeomFromText('POINT(-6.0571 37.3236)', 4326)),
('CTO-03', 'cto', ST_GeomFromText('POINT(-6.0554 37.3251)', 4326)),
('ONT-01', 'ont', ST_GeomFromText('POINT(-6.0542 37.3269)', 4326));
";

// Limits of the sampling of category values (as agents_gis.inspect).
const VALUES_SCAN_ROWS: i64 = 5000;
const VALUES_MAX_DISTINCT: usize = 12;
const VALUES_MAX_LENGTH: usize = 40;

/// Distinct values of a column that works as a category (few, short values).
/// The planner needs them to write filters that match the real data.
async fn sample_category_values(pool: &PgPool, table: &str, column: &str) -> sqlx::Result<Option<Vec<String>>> {
    let (col, tbl) = (quote_col(column), quote_col(table));
    let sql = format!(
        "SELECT DISTINCT v FROM (SELECT {col}::text AS v FROM public.{tbl} WHERE {col} IS NOT NULL LIMIT $1) s LIMIT $2"
    );
    let mut found: Vec<String> = sqlx::query_scalar(&sql)
        .bind(VALUES_SCAN_ROWS)
        .bind(VALUES_MAX_DISTINCT as i64 + 1)
        .fetch_all(pool)
        .await?;
    let is_category = !found.is_empty()
        && found.len() <= VALUES_MAX_DISTINCT
        && found.iter().all(|value| value.chars().count() <= VALUES_MAX_LENGTH);
    found.sort();
    Ok(is_category.then_some(found))
}

/// Demo catalog with the real values of `category`. The tools only see the
/// layers of the agent's catalog, so without it the agent could query nothing.
pub async fn demo_layers_catalog(pool: &PgPool) -> sqlx::Result<Vec<Value>> {
    let mut catalog = Vec::new();
    for (name, kind) in DEMO_LAYERS {
        let mut layer = json!({
            "name": name,
            "table": name,
            "geom_col": "the_geom",
            "id_col": "id",
            "fields": ["name", "category"],
            "filter_fields": ["name", "category"],
            "geometry_kind": kind,
        });
        if let Some(values) = sample_category_values(pool, name, "category").await? {
            layer["field_values"] = json!({"category": values});
        }
        catalog.push(layer);
    }
    Ok(catalog)
}

async fn bootstrap_vector_data(pool: &PgPool, reset: bool) -> anyhow::Result<()> {
    let mut tx = pool.begin().await?;
    println!(">> Creating the demo tables...");
    sqlx::raw_sql(VECTOR_SQL).execute(&mut *tx).await?;
    if reset {
        println!(">> Removing previous demo data...");
        sqlx::raw_sql(RESET_SQL).execute(&mut *tx).await?;
    }
    println!(">> Inserting the demo features...");
    sqlx::raw_sql(SEED_SQL).execute(&mut *tx).await?;
    tx.commit().await?;
    Ok(())
}

async fn bootstrap_agent(state: &AppState) -> anyhow::Result<Agent> {
    println!(">> Creating/updating the demo agent...");
    // Every registered tool.
    let tools = state.app.registry.names();
    let catalog = Value::Array(demo_layers_catalog(state.db()).await?);
    let existed: bool = sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM agents WHERE name = $1)")
        .bind(AGENT_NAME)
        .fetch_one(state.db())
        .await?;
    let agent: Agent = sqlx::query_as(
        "INSERT INTO agents (name, system_prompt, is_active, profile, tool_allowlist, gis_layers_catalog) \
         VALUES ($1, $2, TRUE, 'rich', $3, $4) \
         ON CONFLICT (name) DO UPDATE SET system_prompt = EXCLUDED.system_prompt, is_active = TRUE, \
         profile = 'rich', tool_allowlist = EXCLUDED.tool_allowlist, gis_layers_catalog = EXCLUDED.gis_layers_catalog \
         RETURNING *",
    )
    .bind(AGENT_NAME)
    .bind(AGENT_SYSTEM_PROMPT)
    .bind(json!(tools))
    .bind(catalog)
    .fetch_one(state.db())
    .await?;
    let verb = if existed { "updated" } else { "created" };
    println!("   - Agent {verb}: {} (id={})", agent.name, agent.id);
    Ok(agent)
}

fn print_test_payloads(agent: &Agent) {
    let bbox = json!({"west": -6.0605, "south": 37.3205, "east": -6.0530, "north": 37.3275});
    println!("Test payloads (POST /api/runs/):\n");
    println!("1) General spatial summary");
    println!(
        "{}",
        json!({
            "agent": agent.id,
            "input_json": {
                "goal": "Analiza espacialmente esta zona y resume los elementos detectados",
                "map_context": {"bbox": bbox, "zoom": 18},
            },
        })
    );
    println!("\n2) Network trace");
    println!(
        "{}",
        json!({
            "agent": agent.id,
            "input_json": {
                "goal": "Traza una ruta por la red",
                "map_context": {"bbox": bbox, "zoom": 18},
                "trace_context": {
                    "start_point": {"lon": -6.0595, "lat": 37.3210},
                    "end_point": {"lon": -6.0540, "lat": 37.3270},
                },
            },
        })
    );
    println!("\n3) Direct tool");
    println!(
        "{}",
        json!({
            "agent": agent.id,
            "input_json": {
                "tool_call": {"name": "spatial.query_layer", "args": {"layer": "demo_points", "bbox": bbox, "limit": 20}},
            },
        })
    );
}

/// `geoagents bootstrap-db`
pub async fn bootstrap(state: &AppState, reset: bool) -> anyhow::Result<()> {
    println!("=== BOOTSTRAP GEOAGENTS ===");
    bootstrap_vector_data(state.db(), reset).await?;
    let agent = bootstrap_agent(state).await?;
    print_test_payloads(&agent);
    println!("\nBootstrap completed.");
    Ok(())
}

// ── Demo network ───────────────────────────────────────────────────────────

/// Mersenne Twister with the algorithms of Python's `random.Random`, so the
/// seeded demo network is the same one the Python script generates.
struct PyRandom {
    state: [u32; 624],
    index: usize,
}

impl PyRandom {
    /// `random.Random(seed)` for a seed that fits in 32 bits.
    fn new(seed: u32) -> PyRandom {
        let mut mt = [0u32; 624];
        mt[0] = 19650218;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        // init_by_array with the single-word key [seed].
        let mut i = 1;
        for _ in 0..624 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525)).wrapping_add(seed);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        PyRandom { state: mt, index: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for k in 0..624 {
                let y = (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % 624] & 0x7fff_ffff);
                let mut next = self.state[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    next ^= 0x9908_b0df;
                }
                self.state[k] = next;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `random()`: 53 random bits in [0, 1).
    fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random()
    }

    /// `randint(low, high)`, both ends included.
    fn randint(&mut self, low: u32, high: u32) -> u32 {
        let span = high - low + 1;
        let bits = 32 - span.leading_zeros();
        loop {
            let value = self.next_u32() >> (32 - bits);
            if value < span {
                return low + value;
            }
        }
    }
}

const WEST: f64 = -6.0600;
const SOUTH: f64 = 37.3200;
const COLS: usize = 8;
const ROWS: usize = 9;
// ~88 m x ~122 m per block.
const DX: f64 = 0.0010;
const DY: f64 = 0.0011;
/// North-south trunk street.
const SPINE_COL: usize = 3;

/// name, category, columns [c0, c1] and rows [r0, r1] of the nodes it spans.
const ZONES: [(&str, &str, (f64, f64), (f64, f64)); 7] = [
    ("Old Town", "residential", (0.0, 2.0), (0.0, 2.0)),
    ("Riverside", "residential", (3.0, 7.0), (0.0, 2.0)),
    ("Market Quarter", "commercial", (0.0, 2.0), (3.0, 5.0)),
    ("Central Park", "park", (3.0, 4.0), (3.0, 5.0)),
    ("Tech Campus", "commercial", (5.0, 7.0), (3.0, 5.0)),
    ("North Works", "industrial", (0.0, 3.0), (6.0, 8.0)),
    ("Hillside", "residential", (4.0, 7.0), (6.0, 8.0)),
];

/// Python's `round(value, 6)`.
fn round6(value: f64) -> f64 {
    format!("{value:.6}").parse().unwrap_or(value)
}

fn node(col: f64, row: f64) -> (f64, f64) {
    (round6(WEST + col * DX), round6(SOUTH + row * DY))
}

pub struct DemoPoint {
    pub name: String,
    pub category: &'static str,
    pub x: f64,
    pub y: f64,
}

pub struct DemoLine {
    pub name: String,
    pub category: &'static str,
    pub from: (f64, f64),
    pub to: (f64, f64),
}

pub struct DemoZone {
    pub name: &'static str,
    pub category: &'static str,
    pub min: (f64, f64),
    pub max: (f64, f64),
}

/// A fictional fibre network over a grid of streets, with its boxes,
/// customers and zones. Synthetic and deterministic.
pub fn build_network() -> (Vec<DemoPoint>, Vec<DemoLine>, Vec<DemoZone>) {
    let mut rng = PyRandom::new(42);
    let (mut lines, mut points) = (Vec::new(), Vec::new());

    for row in 0..ROWS {
        for col in 0..COLS {
            let from = node(col as f64, row as f64);
            // East-west streets: all. North-south: the trunk and two of every three.
            if col + 1 < COLS {
                lines.push(DemoLine {
                    name: format!("Street E{}-{}", row + 1, col + 1),
                    category: "distribution",
                    from,
                    to: node((col + 1) as f64, row as f64),
                });
            }
            if row + 1 < ROWS && (col == SPINE_COL || (col + row) % 3 != 0) {
                lines.push(DemoLine {
                    name: format!("Street N{}-{}", col + 1, row + 1),
                    category: if col == SPINE_COL { "trunk" } else { "distribution" },
                    from,
                    to: node(col as f64, (row + 1) as f64),
                });
            }
        }
    }

    let (x, y) = node(SPINE_COL as f64, 0.0);
    points.push(DemoPoint { name: "OLT-CENTRAL".into(), category: "olt", x, y });
    let mut cto = 0;
    for row in 0..ROWS {
        for col in 0..COLS {
            let (x, y) = node(col as f64, row as f64);
            if (col, row) == (SPINE_COL, 0) {
                continue;
            }
            if (col + row) % 2 == 0 {
                cto += 1;
                points.push(DemoPoint { name: format!("CTO-{cto:02}"), category: "cto", x, y });
                // Customers connected to the box, a few metres away.
                for n in 0..rng.randint(1, 4) {
                    let px = round6(x + rng.uniform(-0.00035, 0.00035));
                    let py = round6(y + rng.uniform(-0.00040, 0.00040));
                    points.push(DemoPoint { name: format!("ONT-{cto:02}-{}", n + 1), category: "ont", x: px, y: py });
                }
            } else {
                points.push(DemoPoint { name: format!("MH-{}{}", col + 1, row + 1), category: "manhole", x, y });
            }
        }
    }

    let zones = ZONES
        .iter()
        .map(|(name, category, (c0, c1), (r0, r1))| DemoZone {
            name,
            category,
            // Half a block of margin: the nodes fall inside their zone, not on the edge.
            min: node(c0 - 0.5, r0 - 0.5),
            max: node(c1 + 0.5, r1 + 0.5),
        })
        .collect();
    (points, lines, zones)
}

/// `geoagents seed-demo-network`: replaces the content of demo_points,
/// demo_lines and demo_polygons.
pub async fn seed_network(state: &AppState) -> anyhow::Result<()> {
    let (points, lines, zones) = build_network();
    let pool = state.db();
    let mut tx = pool.begin().await?;
    sqlx::query("TRUNCATE TABLE demo_points, demo_lines, demo_polygons RESTART IDENTITY")
        .execute(&mut *tx)
        .await?;
    for point in &points {
        sqlx::query(
            "INSERT INTO demo_points (name, category, the_geom) \
             VALUES ($1, $2, ST_SetSRID(ST_MakePoint($3, $4), 4326))",
        )
        .bind(&point.name)
        .bind(point.category)
        .bind(point.x)
        .bind(point.y)
        .execute(&mut *tx)
        .await?;
    }
    for line in &lines {
        sqlx::query(
            "INSERT INTO demo_lines (name, category, the_geom) VALUES ($1, $2, \
             ST_SetSRID(ST_MakeLine(ST_MakePoint($3, $4), ST_MakePoint($5, $6)), 4326))",
        )
        .bind(&line.name)
        .bind(line.category)
        .bind(line.from.0)
        .bind(line.from.1)
        .bind(line.to.0)
        .bind(line.to.1)
        .execute(&mut *tx)
        .await?;
    }
    for zone in &zones {
        sqlx::query(
            "INSERT INTO demo_polygons (name, category, the_geom) \
             VALUES ($1, $2, ST_MakeEnvelope($3, $4, $5, $6, 4326))",
        )
        .bind(zone.name)
        .bind(zone.category)
        .bind(zone.min.0)
        .bind(zone.min.1)
        .bind(zone.max.0)
        .bind(zone.max.1)
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    println!("Demo network: {} points, {} lines, {} zones.", points.len(), lines.len(), zones.len());

    // The catalog of the demo agent carries the values of `category`: it is
    // refreshed, together with the instructions that describe this network.
    let catalog = Value::Array(demo_layers_catalog(pool).await?);
    let updated = sqlx::query("UPDATE agents SET gis_layers_catalog = $1, system_prompt = $2 WHERE name = $3")
        .bind(catalog)
        .bind(NETWORK_INSTRUCTIONS)
        .bind(AGENT_NAME)
        .execute(pool)
        .await?
        .rows_affected();
    if updated > 0 {
        println!("Layer catalog and instructions of '{AGENT_NAME}' refreshed.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// Python's `repr(float)` for the coordinates of the network.
    fn py_float(value: f64) -> String {
        let text = format!("{value}");
        if text.contains('.') {
            text
        } else {
            format!("{text}.0")
        }
    }

    #[test]
    fn mersenne_twister_matches_python() {
        // random.Random(42): the first values of random() and randint(1, 4).
        let mut rng = PyRandom::new(42);
        assert_eq!(rng.random(), 0.6394267984578837);
        assert_eq!(rng.random(), 0.025010755222666936);
        let mut rng = PyRandom::new(42);
        assert_eq!(rng.randint(1, 4), 1);
    }

    #[test]
    fn network_is_the_one_of_the_python_script() {
        let (points, lines, zones) = build_network();
        assert_eq!((points.len(), lines.len(), zones.len()), (158, 109, 7));
        assert_eq!(points.iter().filter(|p| p.category == "ont").count(), 86);
        assert_eq!(points.iter().filter(|p| p.category == "cto").count(), 36);
        assert_eq!((points[2].name.as_str(), points[2].x, points[2].y), ("ONT-01-1", -6.060332, 37.31982));
        assert_eq!((zones[0].min, zones[0].max), ((-6.0605, 37.31945), (-6.0575, 37.32275)));

        // json.dumps([points, lines, polygons]) of the Python build().
        let quoted = |text: &str| format!("\"{text}\"");
        let points: Vec<String> = points
            .iter()
            .map(|p| format!("[{}, {}, {}, {}]", quoted(&p.name), quoted(p.category), py_float(p.x), py_float(p.y)))
            .collect();
        let lines: Vec<String> = lines
            .iter()
            .map(|l| {
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    quoted(&l.name),
                    quoted(l.category),
                    py_float(l.from.0),
                    py_float(l.from.1),
                    py_float(l.to.0),
                    py_float(l.to.1)
                )
            })
            .collect();
        let zones: Vec<String> = zones
            .iter()
            .map(|z| {
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    quoted(z.name),
                    quoted(z.category),
                    py_float(z.min.0),
                    py_float(z.min.1),
                    py_float(z.max.0),
                    py_float(z.max.1)
                )
            })
            .collect();
        let blob = format!("[[{}], [{}], [{}]]", points.join(", "), lines.join(", "), zones.join(", "));
        assert_eq!(
            hex::encode(Sha256::digest(blob.as_bytes())),
            "c15013abb457da2dcb5e8fe5d2b26733417dc165925437b0399cc9d6d95085b9"
        );
    }
}
