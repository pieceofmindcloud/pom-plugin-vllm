//! The engine settings this plugin offers to a deployment.
//!
//! The POM knows no engine: an inference service publishes the settings it
//! takes (`host.services`, field `settings`), the deploy inspector draws
//! them, and the chosen values come back in `engine.load`
//! (`params.settings`). `launch::command` maps them to the engine's flags.
//! Publish only settings the engine really reads, with the engine's own
//! limits; `placement: "pom"` puts one in the POM settings card instead of
//! the engine's.

use serde_json::{json, Map, Value};

pub struct Setting {
    pub key: &'static str,
    /// `number`, `integer`, `boolean` or `select`.
    pub kind: &'static str,
    pub en: (&'static str, &'static str),
    pub pt: (&'static str, &'static str),
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub options: &'static [&'static str],
    pub pom: bool,
}

/// The engine's settings: `(label, description)` in English and Portuguese.
pub fn all() -> Vec<Setting> {
    vec![
        Setting {
            key: "gpu_memory_utilization",
            kind: "number",
            en: (
                "GPU memory share",
                "Fraction of each GPU's memory vLLM takes for weights and KV cache.",
            ),
            pt: (
                "Fatia da memória da GPU",
                "Fração da memória de cada GPU que o vLLM usa para pesos e cache KV.",
            ),
            min: Some(0.1),
            max: Some(0.98),
            options: &[],
            pom: false,
        },
        Setting {
            key: "kv_cache_dtype",
            kind: "select",
            en: (
                "KV cache type",
                "auto keeps the model's type; fp8 halves the KV cache.",
            ),
            pt: (
                "Tipo do cache KV",
                "auto mantém o tipo do modelo; fp8 reduz o cache KV à metade.",
            ),
            min: None,
            max: None,
            options: &["auto", "fp8"],
            pom: false,
        },
        Setting {
            key: "enforce_eager",
            kind: "boolean",
            en: (
                "Eager mode",
                "Skip CUDA graphs: slower decode, faster start and less memory.",
            ),
            pt: (
                "Modo eager",
                "Sem CUDA graphs: decode mais lento, início mais rápido e menos memória.",
            ),
            min: None,
            max: None,
            options: &[],
            pom: false,
        },
    ]
}

pub fn schema() -> Value {
    Value::Array(
        all()
            .into_iter()
            .map(|setting| {
                let mut entry = json!({
                    "key": setting.key,
                    "type": setting.kind,
                    "label": {"en": setting.en.0, "pt-BR": setting.pt.0},
                    "description": {"en": setting.en.1, "pt-BR": setting.pt.1},
                });
                if let Some(min) = setting.min {
                    entry["min"] = json!(min);
                }
                if let Some(max) = setting.max {
                    entry["max"] = json!(max);
                }
                if !setting.options.is_empty() {
                    entry["options"] = json!(setting.options);
                }
                if setting.pom {
                    entry["placement"] = json!("pom");
                }
                entry
            })
            .collect(),
    )
}

/// The values of a load request that name a published key and have its type;
/// the rest are dropped, never passed to the engine.
pub fn select(values: &Value) -> Map<String, Value> {
    let Some(values) = values.as_object() else {
        return Map::new();
    };
    all()
        .into_iter()
        .filter_map(|setting| {
            let value = values.get(setting.key)?;
            let in_range = |number: f64| {
                setting.min.is_none_or(|min| number >= min)
                    && setting.max.is_none_or(|max| number <= max)
            };
            let valid = match setting.kind {
                "integer" => value.as_i64().is_some_and(|number| in_range(number as f64)),
                "number" => value.as_f64().is_some_and(in_range),
                "boolean" => value.is_boolean(),
                "select" => value
                    .as_str()
                    .is_some_and(|choice| setting.options.contains(&choice)),
                _ => false,
            };
            valid.then(|| (setting.key.to_owned(), value.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_has_both_languages_and_a_known_type() {
        for setting in all() {
            assert!(["number", "integer", "boolean", "select"].contains(&setting.kind));
            assert!(!setting.en.0.is_empty() && !setting.pt.0.is_empty());
            assert_eq!(setting.kind == "select", !setting.options.is_empty());
        }
    }

    #[test]
    fn only_published_and_valid_values_reach_the_engine() {
        let chosen = select(&json!({"gpu_memory_utilization": 0.8, "unknown": 1}));
        assert_eq!(chosen.get("gpu_memory_utilization"), Some(&json!(0.8)));
        assert!(chosen.get("unknown").is_none());
        assert!(select(&json!({"gpu_memory_utilization": 2.0})).is_empty());
        assert!(select(&json!({"gpu_memory_utilization": "0.8"})).is_empty());
        assert!(select(&Value::Null).is_empty());
    }
}
