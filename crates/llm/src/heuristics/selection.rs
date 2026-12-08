//! Heuristic selection of GIS tools from a goal in natural language.
//!
//! Each tool has a list of `(keyword fragment, weight)`. The goal is
//! normalized and the weights of the fragments found are added; the tools
//! that score come back ordered by score. Phrases weigh more than single
//! words: 1 = weak or generic signal, 2 = medium, 3 = strong or specific.

use super::text::normalize_goal;

/// "ruta" and "camino" alone weigh little in network_trace so that they do
/// not collide with route_cost.
const TOOL_KEYWORDS: &[(&str, &[(&str, i32)])] = &[
    (
        "spatial.network_trace",
        &[
            ("traza", 2), ("trace", 2), ("camino de red", 3), ("conexion de red", 3), ("recorre la red", 3),
            ("siguiendo la red", 3), ("ruta de red", 3), ("camino topolog", 3), ("conectividad", 2),
            ("grafo", 2), ("propaga", 2), ("flujo de red", 3), ("red desde", 2), ("conecta con", 2),
            ("conecta a", 2), ("ruta", 1), ("camino", 1),
        ],
    ),
    (
        "spatial.route_cost",
        &[
            ("coste", 2), ("costo", 2), ("penaliz", 2), ("restric", 2), ("ruta optima", 3), ("ruta minima", 3),
            ("menor coste", 3), ("camino optimo", 3), ("evitar tramo", 3), ("ruta evit", 2),
            ("ruta con coste", 3), ("peso de red", 3), ("ponderado", 2), ("con restriccion", 3),
            ("segmento prohibido", 3), ("tramo prohibido", 3),
        ],
    ),
    (
        "spatial.network_service_area",
        &[
            ("area de servicio", 3), ("service area", 3), ("isocron", 3), ("area alcanzable", 3),
            ("zona alcanzable", 3), ("hasta donde llega", 3), ("cuanto se puede alcanzar", 3),
            ("desde un punto hasta", 2), ("cobertura de red", 3), ("alcanzable por red", 3), ("alcanzable", 2),
            ("servicio", 1),
        ],
    ),
    (
        "spatial.intersects",
        &[
            ("interse", 2), ("solap", 2), ("cruce", 1), ("contiene", 1), ("donde se cruzan", 3),
            ("que cruzan", 2), ("que intersectan", 3), ("que se solapan", 3), ("que caen en", 2),
            ("que coinciden con", 2), ("superpone con", 2), ("dentro de la zona", 2),
        ],
    ),
    (
        "spatial.overlay",
        &[
            ("superposicion", 3), ("overlay", 3), ("zona comun entre", 3), ("zona comun de", 3),
            ("interseccion de capas", 3), ("union de capas", 3), ("diferencia de capas", 3),
            ("combina capas", 3), ("superpone capas", 3), ("une capas", 2), ("superpone", 2),
        ],
    ),
    (
        "spatial.spatial_join",
        &[
            ("adjunta", 2), ("enriquece", 2), ("añade atributo", 3), ("incorpora datos de", 3),
            ("en que zona", 3), ("en que barrio", 3), ("a que barrio", 3), ("a que zona", 3),
            ("pertenece a", 3), ("asigna zona", 3), ("a que pertenece", 3), ("join espacial", 3),
            ("atributo de la zona", 3),
        ],
    ),
    (
        "spatial.nearby",
        &[
            ("cerca", 2), ("proxim", 2), ("nearby", 3), ("alrededor de", 2), ("en torno a", 2), ("junto a", 2),
            ("junto al", 2), ("puntos cercanos", 3), ("elementos cercanos", 3), ("busca cerca", 2),
            ("entorno de", 2), ("adyacente", 1),
        ],
    ),
    (
        "spatial.within_distance",
        &[
            ("a menos de", 3), ("dentro de un radio", 3), ("en un radio de", 3), ("a distancia de", 3),
            ("within distance", 3), ("cerca de otra capa", 3), ("metros de otra", 2), ("a x metros", 2),
            ("en el radio de", 3), ("a menos de x", 3), ("elementos a ", 2), ("features a ", 2),
        ],
    ),
    (
        "spatial.nearest_neighbor",
        &[
            ("mas cercano", 3), ("mas cercana", 3), ("mas proximo", 3), ("mas proxima", 3), ("vecino mas", 3),
            ("vecino cercano", 3), ("nearest neighbor", 3), ("nearest neighbour", 3),
            ("feature mas cercano", 3), ("feature mas cercana", 3), ("punto mas proximo", 3),
            ("punto mas cercano", 3), ("asigna el mas cercano", 3), ("parea con", 2),
            ("enlaza con el mas cercano", 3), ("cual es la", 1),
        ],
    ),
    (
        "spatial.buffer",
        &[
            ("buffer", 3), ("zona de influencia de metros", 3), ("area de influencia de metros", 3),
            ("ampliar geomet", 2), ("expandir geomet", 2), ("expandir poligon", 2), ("offset de", 2),
            ("radio de metros", 2), ("a metros de", 2), ("radio", 2),
        ],
    ),
    (
        "spatial.cluster_dbscan",
        &[
            ("cluster", 3), ("agrupacion", 2), ("concentracion", 2), ("foco", 2), ("hotspot", 3),
            ("donde se concentran", 3), ("zonas de alta", 2), ("puntos agrupados", 3), ("grupos de", 2),
            ("patron espacial", 2), ("nucleos de", 2), ("aglomeracion", 2), ("densidad de", 2),
            ("concentran los", 2),
        ],
    ),
    (
        "spatial.grid_stats",
        &[
            ("cuadricula", 3), ("grid", 2), ("densidad espacial", 3), ("mapa de calor", 3), ("heatmap", 3),
            ("distribucion espacial", 3), ("rejilla", 3), ("celda", 2), ("calor espacial", 3),
        ],
    ),
    (
        "spatial.aggregate",
        &[
            ("por categoria", 3), ("por tipo", 2), ("predomina", 2), ("agrup", 2), ("suma de", 2),
            ("total de", 2), ("promedio", 2), ("estadistic", 2), ("distribucion de", 2), ("recuento por", 3),
            ("media de", 2), ("cuantos hay", 2),
        ],
    ),
    (
        "spatial.count_within",
        &[
            ("cuantos hay en", 3), ("cuantos por", 3), ("por zona", 2), ("por parcela", 2), ("por rodal", 2),
            ("contenidos en", 3), ("dentro de cada", 3), ("contar dentro", 3), ("numero de por", 2),
            ("cuantos elementos", 2), ("conteo por", 3), ("cuenta por", 3),
        ],
    ),
    (
        "spatial.query_layer",
        &[
            ("inventario", 2), ("lista", 1), ("listar", 2), ("tipos de", 1), ("que campos", 3),
            ("que atributos", 3), ("muestra los", 2), ("consulta la capa", 3), ("dame los", 1),
            ("obten los", 2), ("registros de", 2), ("detalle de", 2), ("elementos de la capa", 3),
        ],
    ),
    (
        "spatial.summary",
        &[
            ("resumen", 1), ("summary", 2), ("estadisticas de capas", 3), ("capas disponibles", 3),
            ("que capas hay", 3), ("cuantos registros tiene", 3), ("describe la capa", 3), ("info de capa", 2),
        ],
    ),
    (
        "spatial.context_pack",
        &[
            ("contexto espacial", 3), ("entorno", 2), ("overview", 3), ("que hay en", 2),
            ("resumen general", 3), ("descripcion general", 3), ("que existe en", 3),
            ("que contiene esta zona", 3), ("vision general", 3), ("analisis general", 2),
        ],
    ),
    (
        "spatial.dissolve",
        &[
            ("fusiona", 3), ("fusionar", 3), ("disuelve", 3), ("disolver", 3), ("dissolve", 3), ("une las", 2),
            ("combina geomet", 3), ("merge geomet", 3), ("agrega geomet", 3), ("unir poligonos", 3),
            ("unir por campo", 3),
        ],
    ),
    (
        "spatial.centroid",
        &[
            ("centroide", 3), ("centroid", 3), ("punto central", 3), ("coordenadas central", 3),
            ("punto representativo", 3), ("representativ", 2), ("centro de cada", 3),
            ("centro del poligon", 3),
        ],
    ),
    (
        "spatial.convex_hull",
        &[
            ("envolvente", 3), ("convex hull", 3), ("casco convexo", 3), ("hull", 2),
            ("contorno que envuelve", 3), ("extension de", 2), ("area que ocupa", 3), ("perimetro externo", 3),
            ("forma que engloba", 3),
        ],
    ),
    (
        "spatial.voronoi",
        &[
            ("voronoi", 3), ("thiessen", 3), ("diagrama de voronoi", 3), ("region mas cercana", 3),
            ("zona de influencia", 3), ("zonas de influencia", 3), ("area de influencia", 3),
            ("areas de influencia", 3), ("zona de cobertura", 3), ("zonas de cobertura", 3), ("tesela", 3),
            ("teselacion", 3),
        ],
    ),
    (
        "spatial.measure",
        &[
            ("longitud total", 3), ("area total", 3), ("perimetro", 3), ("cuantos metros", 3),
            ("longitud media", 3), ("superficie total", 3), ("metros lineales", 3), ("km de red", 3),
            ("extension total", 3), ("metros de red", 3), ("calcular longitud", 3), ("calcular area", 3),
            ("calcular superficie", 3), ("mide la", 2), ("cuanto mide", 3), ("cuanto ocupa", 2),
        ],
    ),
    (
        "spatial.difference",
        &[
            ("area libre", 3), ("zona libre", 3), ("no cubierto", 3), ("diferencia geomet", 3),
            ("resta geomet", 3), ("suelo disponible", 3), ("espacio disponible", 2), ("hueco", 2),
            ("lo que no esta", 3), ("zona sin cobertura", 3), ("area sin", 2),
        ],
    ),
    (
        "spatial.topology_check",
        &[
            ("topolog", 2), ("invalida", 2), ("geometria invalida", 3), ("geometrias invalidas", 3),
            ("solapamiento", 3), ("solapamientos", 3), ("integridad", 2), ("integridad geomet", 3),
            ("validez", 2), ("errores geomet", 3), ("geometrias rotas", 3), ("inconsistencia geomet", 3),
            ("duplicados geomet", 3), ("calidad geomet", 3), ("invalidas", 2),
        ],
    ),
];

/// Suggested when nothing scores.
const DEFAULT_TOOL: &str = "spatial.query_layer";
const MIN_SCORE: i32 = 1;

/// Tools the goal suggests, best first. With a non-empty `allowlist` only
/// those are returned (its first tool when none of the suggested is allowed).
pub fn select_initial_tools<S: AsRef<str>>(goal: &str, allowlist: &[S]) -> Vec<String> {
    let normalized = normalize_goal(goal);
    let mut scored: Vec<(&str, i32)> = TOOL_KEYWORDS
        .iter()
        .map(|(tool, rules)| {
            let score: i32 =
                rules.iter().filter(|(keyword, _)| normalized.contains(keyword)).map(|(_, weight)| weight).sum();
            (*tool, score)
        })
        .filter(|(_, score)| *score >= MIN_SCORE)
        .collect();
    // Stable: ties keep the order of the table.
    scored.sort_by(|a, b| b.1.cmp(&a.1));

    let mut ranked: Vec<String> = scored.into_iter().map(|(tool, _)| tool.to_string()).collect();
    if ranked.is_empty() {
        ranked.push(DEFAULT_TOOL.to_string());
    }
    if allowlist.is_empty() {
        return ranked;
    }
    let filtered: Vec<String> =
        ranked.into_iter().filter(|tool| allowlist.iter().any(|allowed| allowed.as_ref() == tool)).collect();
    if filtered.is_empty() {
        return allowlist.iter().take(1).map(|tool| tool.as_ref().to_string()).collect();
    }
    filtered
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools(goal: &str) -> Vec<String> {
        select_initial_tools::<&str>(goal, &[])
    }

    fn suggests(goal: &str, tool: &str) -> bool {
        tools(goal).iter().any(|t| t == tool)
    }

    #[test]
    fn basic_selection() {
        assert_eq!(tools("Traza una ruta de red")[0], "spatial.network_trace");
        assert!(suggests("Busca puntos cercanos", "spatial.nearby"));
        assert_eq!(
            select_initial_tools("Traza una ruta de red", &["spatial.query_layer"]),
            vec!["spatial.query_layer"]
        );
        assert!(suggests("Optimiza la ruta con coste y penalizaciones", "spatial.route_cost"));
        assert!(suggests("Calcula la cobertura de servicio alcanzable en red", "spatial.network_service_area"));
        assert!(suggests("Cuántos hay por tipo en la zona", "spatial.aggregate"));
        assert!(suggests("Dame la distribución por categoría", "spatial.aggregate"));
        assert!(suggests("Busca elementos en un radio de 100 metros", "spatial.buffer"));
        assert!(suggests("Lista todos los elementos de la capa", "spatial.query_layer"));
        // Infrastructure jargon and layer names do not pick the tool: the LLM does.
        assert!(!suggests("Analiza la canalización de fibra", "spatial.network_trace"));
        assert!(!tools("Dame los span de esta zona").is_empty());
        assert_eq!(tools("hola"), vec!["spatial.query_layer"]);
    }

    #[test]
    fn every_operation_is_recognised() {
        let cases: &[(&str, &[&str])] = &[
            (
                "spatial.convex_hull",
                &[
                    "¿Cuál es el área que ocupan todos los incidentes?",
                    "Dame el contorno que envuelve todos los activos de la zona",
                    "Calcula la envolvente exterior de los puntos de inspección",
                    "Compute convex hull of the layer",
                    "¿Cuál es la extensión de las farolas del barrio?",
                ],
            ),
            (
                "spatial.voronoi",
                &[
                    "Genera polígonos de Voronoi para los sensores",
                    "¿Cuál es la zona de influencia de cada farola?",
                    "Calcula el área de influencia de cada punto de servicio",
                    "Dibuja las zonas de cobertura de los sensores",
                    "Crea una teselación a partir de los puntos de control",
                ],
            ),
            (
                "spatial.measure",
                &[
                    "¿Cuántos metros de red hay en esta zona?",
                    "Dame la longitud total de los tramos",
                    "¿Cuál es el área total de las parcelas?",
                    "Calcula la superficie total de las zonas verdes",
                    "Dame la longitud media de los tramos por categoría",
                    "¿Cuál es el perímetro de los rodales forestales?",
                    "¿Cuántos metros de fibra hay instalados?",
                ],
            ),
            (
                "spatial.overlay",
                &[
                    "Calcula la superposición entre parcelas y zona de protección",
                    "¿Qué área se superpone entre los dos polígonos?",
                    "Perform overlay analysis between both layers",
                    "Dame la zona común entre las parcelas y el parque",
                    "Obtén la intersección de capas entre edificios y zonificación",
                    "Calcula la diferencia de capas entre parcelas y zona inundable",
                ],
            ),
            (
                "spatial.nearest_neighbor",
                &[
                    "Para cada incidencia, ¿cuál es la farola más cercana?",
                    "Busca el vecino más próximo de cada sensor",
                    "Find the nearest neighbor for each feature",
                    "¿Cuál es el punto más próximo a cada edificio?",
                    "Asigna a cada árbol el feature más cercano de la capa riegos",
                ],
            ),
            (
                "spatial.within_distance",
                &[
                    "¿Qué farolas están a menos de 50 metros de una incidencia?",
                    "Muestra los activos dentro de un radio de 100m de la zona de obras",
                    "Features en un radio de 200 metros del punto contaminante",
                    "Tramos a distancia de 30m de edificios catalogados",
                    "Get all assets within distance of the reference layer",
                ],
            ),
            (
                "spatial.topology_check",
                &[
                    "¿Hay geometrías inválidas en la capa de parcelas?",
                    "Comprueba la integridad de la capa de rodales",
                    "¿Existen solapamientos entre los polígonos de zonificación?",
                    "Verifica la validez de las geometrías de la red",
                    "Analiza la calidad topológica de la capa de tramos",
                    "Detecta errores geométricos en la capa de edificios",
                    "La capa tiene features inválidas, compruébalo",
                ],
            ),
            ("spatial.cluster_dbscan", &["¿Dónde se concentran los incidentes?"]),
            ("spatial.count_within", &["¿Cuántos hay por zona?"]),
            ("spatial.spatial_join", &["¿A qué barrio pertenece cada farola?"]),
            ("spatial.difference", &["¿Cuál es el área libre de la parcela?"]),
            ("spatial.grid_stats", &["Dame un mapa de calor de la distribución espacial"]),
            ("spatial.dissolve", &["Fusiona las parcelas del mismo propietario"]),
            ("spatial.centroid", &["Dame el centroide de cada zona"]),
            ("spatial.buffer", &["Busca elementos en un radio de 100 metros"]),
            ("spatial.nearby", &["Busca puntos cercanos al origen"]),
            ("spatial.aggregate", &["¿Cuántos hay por tipo en la zona?"]),
            ("spatial.network_trace", &["Traza la ruta de red"]),
        ];
        for (tool, goals) in cases {
            for goal in *goals {
                assert!(suggests(goal, tool), "{tool}: {goal} -> {:?}", tools(goal));
            }
        }
    }
}
