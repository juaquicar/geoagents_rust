//! Strategy recommended for similar goals, from how a run went.

use geoagents_common::util::truthy;
use serde_json::Value;

use super::replan::select_fallback_tools;
use super::selection::select_initial_tools;

pub fn recommend_strategy<T: AsRef<str>, E: AsRef<str>, A: AsRef<str>>(
    goal: &str,
    tools_used: &[T],
    verification_summary: Option<&Value>,
    errors: &[E],
    allowlist: &[A],
) -> String {
    let count = |key: &str| {
        verification_summary.and_then(|summary| summary.get("counts")).and_then(|counts| counts.get(key)).is_some_and(truthy)
    };
    let has_errors = errors.iter().any(|error| !error.as_ref().is_empty());

    let initial_tools = select_initial_tools(goal, allowlist).join(", ");
    let failed_tool = tools_used.iter().rev().map(AsRef::as_ref).find(|tool| !tool.is_empty());
    let fallback_tools = select_fallback_tools(goal, failed_tool, allowlist).join(", ");

    if count("refuted") {
        return format!(
            "Hipótesis refutada: conviene replanificar con una tool alternativa. \
             Inicio sugerido: {initial_tools}. Fallback sugerido: {fallback_tools}."
        );
    }
    if count("inconclusive") || has_errors {
        return format!(
            "Evidencia inconclusa o error operativo: repetir con verificación explícita y fallback controlado. \
             Inicio sugerido: {initial_tools}. Fallback sugerido: {fallback_tools}."
        );
    }
    if !tools_used.is_empty() {
        let sequence = tools_used.iter().map(AsRef::as_ref).collect::<Vec<_>>().join(" -> ");
        return format!(
            "Secuencia efectiva detectada: {sequence}. Próximo arranque recomendado: {initial_tools}."
        );
    }
    format!("Arranque recomendado: {initial_tools}.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const NONE: &[&str] = &[];

    #[test]
    fn strategy_texts() {
        assert_eq!(
            recommend_strategy("Traza una ruta de red", NONE, None, NONE, NONE),
            "Arranque recomendado: spatial.network_trace."
        );
        assert_eq!(
            recommend_strategy("Busca puntos cercanos", &["spatial.query_layer", "spatial.nearby"], None, NONE, NONE),
            "Secuencia efectiva detectada: spatial.query_layer -> spatial.nearby. \
             Próximo arranque recomendado: spatial.nearby."
        );
        let refuted = json!({"counts": {"refuted": 1}});
        assert_eq!(
            recommend_strategy("Traza una ruta de red", &["spatial.network_trace"], Some(&refuted), NONE, NONE),
            "Hipótesis refutada: conviene replanificar con una tool alternativa. \
             Inicio sugerido: spatial.network_trace. \
             Fallback sugerido: spatial.route_cost, spatial.query_layer, spatial.context_pack."
        );
        let text = recommend_strategy("hola", NONE, Some(&json!({"counts": {"refuted": 0}})), &["boom"], NONE);
        assert!(text.starts_with("Evidencia inconclusa o error operativo"), "{text}");
    }
}
