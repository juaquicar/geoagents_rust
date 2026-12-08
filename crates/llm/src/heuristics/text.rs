//! Normalization of the goal text.

use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::UnicodeNormalization;

pub const STOPWORDS: &[&str] = &[
    "a", "al", "and", "con", "de", "del", "el", "en", "esta", "este", "for", "la", "las", "los", "mapa",
    "por", "que", "quiero", "sobre", "the", "un", "una", "ver", "zona",
];

pub fn strip_accents(value: &str) -> String {
    value.nfkd().filter(|ch| canonical_combining_class(*ch) == 0).collect()
}

/// Lowercase, without accents, only `a-z0-9` and single spaces.
pub fn normalize_goal(goal: &str) -> String {
    let cleaned: String = strip_accents(&goal.to_lowercase())
        .chars()
        .map(|ch| if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch.is_whitespace() { ch } else { ' ' })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Distinct significant words of the goal, in order, up to `limit`.
pub fn goal_keywords(goal: &str, limit: usize) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    for token in normalize_goal(goal).split(' ') {
        if token.chars().count() <= 2 || STOPWORDS.contains(&token) || tokens.iter().any(|t| t == token) {
            continue;
        }
        tokens.push(token.to_string());
        if tokens.len() >= limit {
            break;
        }
    }
    tokens
}

pub fn build_goal_signature(goal: &str) -> String {
    let keywords = goal_keywords(goal, 6);
    if keywords.is_empty() {
        "generic".to_string()
    } else {
        keywords.join("|")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_goal_removes_accents() {
        assert_eq!(normalize_goal("Trázame una ruta"), "trazame una ruta");
        assert_eq!(normalize_goal("  ¿Cuántos   hay, por-zona?  "), "cuantos hay por zona");
        assert_eq!(normalize_goal(""), "");
        assert_eq!(strip_accents("Ñandú línea"), "Nandu linea");
    }

    #[test]
    fn goal_signature_uses_keywords() {
        let signature = build_goal_signature("Traza una ruta de red entre dos puntos");
        assert_eq!(signature, "traza|ruta|red|entre|dos|puntos");
        assert_eq!(build_goal_signature("de la el"), "generic");
        assert_eq!(goal_keywords("ruta ruta ruta coste", 8), vec!["ruta", "coste"]);
        assert_eq!(goal_keywords("uno dos tres cuatro", 2), vec!["uno", "dos"]);
    }
}
