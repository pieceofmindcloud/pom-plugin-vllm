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

#[allow(clippy::too_many_arguments)]
fn setting(
    key: &'static str,
    kind: &'static str,
    en: (&'static str, &'static str),
    pt: (&'static str, &'static str),
    min: Option<f64>,
    max: Option<f64>,
    options: &'static [&'static str],
) -> Setting {
    Setting {
        key,
        kind,
        en,
        pt,
        min,
        max,
        options,
        pom: false,
    }
}

/// The engine's settings: `(label, description)` in English and Portuguese.
/// Each key is a vLLM flag in snake case (`launch::command` maps it); a
/// select's `auto`/`none` leaves vLLM's own default.
pub fn all() -> Vec<Setting> {
    vec![
        setting("gpu_memory_utilization", "number",
            ("GPU memory share", "Fraction of each GPU's memory vLLM takes for weights and KV cache (default 0.9)."),
            ("Fatia da memória da GPU", "Fração da memória de cada GPU que o vLLM usa para pesos e cache KV (padrão 0,9)."),
            Some(0.1), Some(0.98), &[]),
        setting("max_num_batched_tokens", "integer",
            ("Tokens per step", "Most tokens one scheduler step processes (prompt chunks plus decodes)."),
            ("Tokens por passo", "Máximo de tokens que um passo do escalonador processa (pedaços de prompt mais decodes)."),
            Some(64.0), Some(262144.0), &[]),
        setting("max_num_seqs", "integer",
            ("Concurrent sequences", "Sequences decoded together; empty uses the deployment's sessions."),
            ("Sequências simultâneas", "Sequências decodificadas juntas; vazio usa as sessões da implantação."),
            Some(1.0), Some(2048.0), &[]),
        setting("dtype", "select",
            ("Weights type", "Compute type of the weights and activations."),
            ("Tipo dos pesos", "Tipo de cálculo dos pesos e ativações."),
            None, None, &["auto", "bfloat16", "float16", "float32"]),
        setting("quantization", "select",
            ("Quantization", "Quantization method of the weights; auto reads it from the model."),
            ("Quantização", "Método de quantização dos pesos; auto lê do modelo."),
            None, None, &["auto", "fp8", "awq", "gptq", "compressed-tensors", "bitsandbytes", "gguf", "mxfp4"]),
        setting("kv_cache_dtype", "select",
            ("KV cache type", "auto keeps the model's type; fp8 halves the KV cache."),
            ("Tipo do cache KV", "auto mantém o tipo do modelo; fp8 reduz o cache KV à metade."),
            None, None, &["auto", "fp8", "fp8_e4m3", "fp8_e5m2"]),
        setting("block_size", "select",
            ("KV block size", "Tokens per KV cache block."),
            ("Tamanho do bloco KV", "Tokens por bloco do cache KV."),
            None, None, &["auto", "8", "16", "32", "64", "128"]),
        setting("swap_space", "integer",
            ("CPU swap (GiB)", "CPU memory per GPU for preempted sequences."),
            ("Swap na CPU (GiB)", "Memória de CPU por GPU para sequências preemptadas."),
            Some(0.0), Some(512.0), &[]),
        setting("cpu_offload_gb", "number",
            ("Weights on CPU (GiB)", "Weights kept in CPU memory per GPU, to fit a model larger than the VRAM."),
            ("Pesos na CPU (GiB)", "Pesos mantidos na memória da CPU por GPU, para caber um modelo maior que a VRAM."),
            Some(0.0), Some(2048.0), &[]),
        setting("enforce_eager", "boolean",
            ("Eager mode", "Skip CUDA graphs: slower decode, faster start and less memory."),
            ("Modo eager", "Sem CUDA graphs: decode mais lento, início mais rápido e menos memória."),
            None, None, &[]),
        setting("async_scheduling", "boolean",
            ("Async scheduling", "Overlap scheduling with the GPU work."),
            ("Escalonamento assíncrono", "Sobrepõe o escalonamento ao trabalho da GPU."),
            None, None, &[]),
        setting("enable_expert_parallel", "boolean",
            ("Expert parallelism", "MoE models: spread the experts over the GPUs instead of splitting each."),
            ("Paralelismo de experts", "Modelos MoE: distribui os experts entre as GPUs em vez de dividir cada um."),
            None, None, &[]),
        setting("trust_remote_code", "boolean",
            ("Trust model code", "Run the Python code a model folder ships (needed by some architectures)."),
            ("Confiar no código do modelo", "Executa o código Python que a pasta do modelo traz (necessário em algumas arquiteturas)."),
            None, None, &[]),
        setting("tool_call_parser", "select",
            ("Tool call parser", "Turns the model's tool calls into OpenAI tool calls."),
            ("Parser de chamadas de ferramenta", "Converte as chamadas de ferramenta do modelo em tool calls OpenAI."),
            None, None, &["none", "hermes", "qwen3_coder", "qwen3_xml", "llama3_json", "mistral", "deepseek_v3", "openai", "pythonic"]),
        setting("reasoning_parser", "select",
            ("Reasoning parser", "Separates the model's reasoning from the answer."),
            ("Parser de raciocínio", "Separa o raciocínio do modelo da resposta."),
            None, None, &["none", "qwen3", "deepseek_r1", "gpt_oss", "glm45"]),
        setting("speculative_method", "select",
            ("Speculative decoding", "Drafts tokens to verify in one step: ngram (prompt lookup) or the model's MTP head."),
            ("Decodificação especulativa", "Rascunha tokens verificados num passo: ngram (busca no prompt) ou a cabeça MTP do modelo."),
            None, None, &["none", "ngram", "mtp"]),
        setting("num_speculative_tokens", "integer",
            ("Draft tokens", "Tokens drafted per step when speculative decoding is on."),
            ("Tokens de rascunho", "Tokens rascunhados por passo com decodificação especulativa."),
            Some(1.0), Some(16.0), &[]),
        setting("seed", "integer",
            ("Seed", "Random seed of the engine."),
            ("Semente", "Semente aleatória do motor."),
            Some(0.0), Some(4294967295.0), &[]),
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
