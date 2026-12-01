//! What is particular to vLLM: where its runtime is, how its server is
//! started for one deployment, and what it can do. Everything else in the
//! plugin (supervision, the POM generation route, the service, the status)
//! is engine-agnostic. Adapt this file first; `feature-levels.md` of the
//! `pom-inference-engine` skill lists what each constant unlocks.
//!
//! vLLM is the official release (`engine.lock` pins the tag), installed in a
//! Python environment under `build/runtime` (`scripts/build-runtime.sh`).
//! `bin/server` runs `vllm.entrypoints.openai.api_server` on loopback; the
//! server opens its port only once the model is loaded, so `/health` answering
//! 200 means ready. vLLM reads a GGUF only for the architectures below.

use crate::engine::LoadRequest;
use std::path::{Path, PathBuf};

/// GGUF `general.architecture` values this engine runs; the POM's deploy
/// screen offers the service only for these. Empty = the engine reads no
/// GGUF and the service is offered for nothing until this is filled.
/// vLLM 0.34 dropped its generic GGUF loader. The one GGUF it still reads
/// (`flint`) must be NVFP4 and sit in a folder beside its `config.json`, which
/// a POM GGUF deployment is not, so no GGUF is offered: vLLM needs the Hugging
/// Face folder (safetensors), which the POM's deploy catalog does not list yet.
pub const ARCHITECTURES: &[&str] = &[];
/// Hugging Face `model_type`s of the model folders (safetensors) vLLM runs
/// whole: the POM offers a folder for this engine when its `config.json`
/// names one of these (`hf_architectures` of the service).
pub const HF_ARCHITECTURES: &[&str] = &[
    "llama",
    "mistral",
    "mistral3",
    "mixtral",
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_moe",
    "qwen3_next",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_exp",
    "gemma2",
    "gemma3",
    "gemma3_text",
    "gemma4",
    "gemma4_text",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "deepseek_v4",
    "deepseek_v41",
    "glm4",
    "glm4_moe",
    "gpt_oss",
    "phi3",
    "minimax_m2",
    "kimi_k2",
    "flint",
];
/// The engine reads images through the deployment's projector (`mmproj_path`).
pub const VISION: bool = false;
/// The engine runs a POM layer slice as one stage of a split (feature L6).
pub const STAGES: bool = true;
/// Architectures whose stages this engine cuts itself from the whole model
/// (`range` in `engine.load`, announced as `stage_ranges`). Leave empty when
/// the engine reads the node's header-only virtual slice instead (a llama.cpp
/// derivative with the external tensor data loader).
pub const STAGE_RANGES: &[&str] = HF_ARCHITECTURES;
/// POM settings that apply to this engine's deployments (`pom_settings`).
pub const POM_SETTINGS: &[&str] = &[];
/// How long a model may take to load before the load is an error.
pub const LOAD_TIMEOUT_SECS: u64 = 1800;
/// The environment variable an operator sets to a runtime built by hand.
pub const RUNTIME_ENV: &str = "POM_VLLM_RUNTIME_DIR";

/// One start of the engine's server.
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    pub program: PathBuf,
    pub args: Vec<String>,
    /// Added to a cleared environment (`PATH`, `HOME` and `TMPDIR` are kept).
    pub env: Vec<(String, String)>,
    /// A GET that answers 200 once the model is loaded.
    pub health_path: String,
    /// The model name the engine's OpenAI API expects in requests.
    pub served_model: String,
}

/// What a usable runtime directory holds.
pub fn is_runtime(dir: &Path) -> bool {
    dir.join("bin/server").is_file()
}

/// The runtime, first match wins: the operator's directory, then the
/// `build/runtime` of the source this library was built from (the POM's
/// development rebuild compiles the mounted source, so the node reads the
/// runtime straight from the mount), then the plugin directory's copy.
pub fn find_runtime(plugin_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        std::env::var_os(RUNTIME_ENV).map(PathBuf::from),
        Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("build/runtime")),
        Some(plugin_dir.join("runtime")),
    ];
    candidates.into_iter().flatten().find(|dir| is_runtime(dir))
}

/// The version a runtime reports, for the dashboard (`RUNTIME.json`).
pub fn runtime_version(runtime: &Path) -> Option<String> {
    let text = std::fs::read_to_string(runtime.join("RUNTIME.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value["version"].as_str().map(str::to_owned)
}

/// This machine's part of a model split across machines (the fork's stream
/// pipeline, two stages): the earlier stage listens for the later one on
/// `listen`; the later stage (the engine with the API) reaches the earlier
/// one through `prev`. Both are loopback ports of this plugin's link
/// (`crate::stage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageRole {
    First { listen: u16 },
    Last { prev: u16 },
}

/// The engine options both stages share, so they build the same model.
fn engine_args(request: &LoadRequest, stage: bool) -> Vec<String> {
    let mut args = vec![
        "--max-model-len".into(),
        request.context.to_string(),
        "--max-num-seqs".into(),
        request.sessions.max(1).to_string(),
        "--enable-prefix-caching".into(),
    ];
    // Several GPUs of a machine run as tensor-parallel ranks, also inside a
    // stage of a split (the stage's rank 0 holds the stream).
    if request.gpus.len() > 1 {
        args.extend([
            "--tensor-parallel-size".into(),
            request.gpus.len().to_string(),
        ]);
    }
    let mut settings = request.settings.clone();
    if stage {
        // The API's options and what one stage alone would decide differently.
        for key in [
            "tool_call_parser",
            "reasoning_parser",
            "speculative_method",
            "num_speculative_tokens",
            "async_scheduling",
        ] {
            settings.remove(key);
        }
    }
    args.extend(setting_flags(&settings));
    args
}

fn stage_args(request: &LoadRequest, role: StageRole) -> Result<Vec<String>, String> {
    let (start, end) = request
        .range
        .ok_or("a vLLM stage needs the layer range of the whole model")?;
    let mut args = vec![
        "--pipeline-parallel-size".into(),
        "2".into(),
        "--pipeline-stream-layers".into(),
        format!("{start}:{}", end + 1),
        "--pipeline-stream-wire-dtype".into(),
        "float16".into(),
    ];
    match role {
        StageRole::First { listen } => args.extend([
            "--pipeline-stream-stage".into(),
            "0".into(),
            "--pipeline-stream-listen".into(),
            format!("127.0.0.1:{listen}"),
        ]),
        StageRole::Last { prev } => args.extend([
            "--pipeline-stream-stage".into(),
            "1".into(),
            "--pipeline-stream-prev".into(),
            format!("127.0.0.1:{prev}"),
        ]),
    }
    Ok(args)
}

fn engine_env(request: &LoadRequest) -> Vec<(String, String)> {
    let mut env = vec![
        ("VLLM_NO_USAGE_STATS".into(), "1".into()),
        ("DO_NOT_TRACK".into(), "1".into()),
        ("HF_HUB_OFFLINE".into(), "1".into()),
    ];
    if !request.gpus.is_empty() {
        // The POM numbers GPUs like the driver and nvidia-smi (PCI bus order);
        // CUDA's default puts the fastest first, so on a node with mixed GPUs
        // the same index would pick another card.
        env.push(("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into()));
        let gpus: Vec<String> = request.gpus.iter().map(u32::to_string).collect();
        env.push(("CUDA_VISIBLE_DEVICES".into(), gpus.join(",")));
        env.push(("HIP_VISIBLE_DEVICES".into(), gpus.join(",")));
    }
    env
}

/// The earlier stage: no API, only its layers and the stream to the later one.
pub fn first_stage_command(
    runtime: &Path,
    request: &LoadRequest,
    listen: u16,
) -> Result<Launch, String> {
    let mut args = vec![request.model_path.display().to_string()];
    args.extend(engine_args(request, true));
    args.extend(stage_args(request, StageRole::First { listen })?);
    Ok(Launch {
        program: runtime.join("bin/stage"),
        args,
        env: engine_env(request),
        health_path: String::new(),
        served_model: request.model_label.clone(),
    })
}

/// The whole model, or the later stage of a split (`stage`): the API server.
pub fn server_command(
    runtime: &Path,
    request: &LoadRequest,
    port: u16,
    stage: Option<StageRole>,
) -> Result<Launch, String> {
    let mut launch = command(runtime, request, port)?;
    if let Some(role) = stage {
        // Rebuilt with the stage-safe engine options and the stage's own.
        let mut args = vec![
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "--model".into(),
            request.model_path.display().to_string(),
            "--served-model-name".into(),
            request.model_label.clone(),
            "--disable-log-requests".into(),
        ];
        args.extend(engine_args(request, true));
        for key in ["tool_call_parser", "reasoning_parser"] {
            if let Some(value) = request.settings.get(key) {
                let one = serde_json::Map::from_iter([(key.to_string(), value.clone())]);
                args.extend(setting_flags(&one));
            }
        }
        args.extend(stage_args(request, role)?);
        launch.args = args;
        launch.env = engine_env(request);
    }
    Ok(launch)
}

pub fn command(runtime: &Path, request: &LoadRequest, port: u16) -> Result<Launch, String> {
    let mut args = vec![
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--model".into(),
        request.model_path.display().to_string(),
        "--served-model-name".into(),
        request.model_label.clone(),
        "--max-model-len".into(),
        request.context.to_string(),
        "--max-num-seqs".into(),
        request.sessions.max(1).to_string(),
        "--enable-prefix-caching".into(),
        "--disable-log-requests".into(),
    ];
    if request.gpus.len() > 1 {
        args.extend([
            "--tensor-parallel-size".into(),
            request.gpus.len().to_string(),
        ]);
    }
    args.extend(setting_flags(&request.settings));
    let env = engine_env(request);
    Ok(Launch {
        program: runtime.join("bin/server"),
        args,
        env,
        health_path: "/health".into(),
        served_model: request.model_label.clone(),
    })
}

/// The deployment's settings (`settings.rs`) as vLLM flags: a key is the flag
/// in snake case; `auto`/`none` and `false` leave vLLM's default; the
/// speculative pair becomes one `--speculative-config`; a tool parser also
/// turns on automatic tool choice.
pub fn setting_flags(settings: &serde_json::Map<String, serde_json::Value>) -> Vec<String> {
    use serde_json::Value;
    let mut args = Vec::new();
    for (key, value) in settings {
        if matches!(
            key.as_str(),
            "speculative_method" | "num_speculative_tokens" | "ngram_table" | "vision_encoder"
        ) {
            continue;
        }
        let flag = format!("--{}", key.replace('_', "-"));
        match value {
            Value::Bool(true) => args.push(flag),
            Value::String(choice) if choice == "auto" || choice == "none" => {}
            Value::String(choice) => {
                args.extend([flag, choice.clone()]);
                if key == "tool_call_parser" {
                    args.push("--enable-auto-tool-choice".into());
                }
            }
            Value::Number(number) => args.extend([flag, number.to_string()]),
            _ => {}
        }
    }
    match settings.get("vision_encoder").and_then(Value::as_str) {
        Some("replicated") => args.extend(["--mm-encoder-tp-mode".into(), "data".into()]),
        Some("off") => args.push("--language-model-only".into()),
        _ => {}
    }
    match settings.get("ngram_table").and_then(Value::as_str) {
        Some("ram") => args.extend(["--engram-config".into(), r#"{"cpu_offload":true}"#.into()]),
        Some("disk") => args.extend(["--engram-config".into(), r#"{"disk_offload":true}"#.into()]),
        _ => {}
    }
    if let Some(method) = settings
        .get("speculative_method")
        .and_then(Value::as_str)
        .filter(|method| *method != "none")
    {
        let tokens = settings
            .get("num_speculative_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(if method == "mtp" { 1 } else { 4 });
        let mut config = serde_json::json!({"method": method, "num_speculative_tokens": tokens});
        if method == "ngram" {
            config["prompt_lookup_max"] = 4.into();
        }
        args.extend(["--speculative-config".into(), config.to_string()]);
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_server_listens_on_loopback_on_the_given_port() {
        let request = LoadRequest::from_json(
            &json!({"model_path": crate::test_abs("/models/m.gguf"), "gpus": [1]}),
        )
        .unwrap();
        let launch = command(Path::new("/rt"), &request, 4242).unwrap();
        let args = launch.args.join(" ");
        assert!(args.contains("--host 127.0.0.1 --port 4242"));
        assert!(args.contains(&format!("--model {}", crate::test_abs("/models/m.gguf"))));
        assert!(args.contains("--enable-prefix-caching"));
        assert!(launch
            .env
            .contains(&("CUDA_VISIBLE_DEVICES".into(), "1".into())));
        assert!(launch
            .env
            .contains(&("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into())));
        assert!(!args.contains("key"), "no secret on the command line");
    }

    #[test]
    fn the_two_stages_of_a_split_share_the_model_options_and_cut_their_layers() {
        let request = LoadRequest::from_json(&json!({
            "model_path": crate::test_abs("/models/qwen"), "n_ctx": 4096, "gpus": [1, 0],
            "range": {"start_layer": 0, "end_layer": 13},
            "settings": {"tool_call_parser": "hermes", "enforce_eager": true}
        }))
        .unwrap();
        let first = first_stage_command(Path::new("/rt"), &request, 47000).unwrap();
        let args = first.args.join(" ");
        assert!(first.program.ends_with("bin/stage"));
        assert!(args.starts_with(&format!("{} ", crate::test_abs("/models/qwen"))));
        assert!(args.contains("--pipeline-stream-stage 0 --pipeline-stream-listen 127.0.0.1:47000"));
        assert!(args.contains("--pipeline-stream-layers 0:14"));
        assert!(args.contains("--enforce-eager") && !args.contains("tool-call"));
        let mut last = request.clone();
        last.range = Some((14, 27));
        let server = server_command(
            Path::new("/rt"),
            &last,
            8000,
            Some(StageRole::Last { prev: 47001 }),
        )
        .unwrap();
        let args = server.args.join(" ");
        assert!(args.contains("--pipeline-stream-stage 1 --pipeline-stream-prev 127.0.0.1:47001"));
        assert!(args.contains("--pipeline-stream-layers 14:28"));
        assert!(args.contains("--tool-call-parser hermes --enable-auto-tool-choice"));
        assert!(args.contains("--max-model-len 4096"));
        // both GPUs of each stage run as tensor-parallel ranks
        for launch in [&first, &server] {
            assert!(launch.args.join(" ").contains("--tensor-parallel-size 2"));
            assert!(launch
                .env
                .contains(&("CUDA_VISIBLE_DEVICES".into(), "1,0".into())));
        }
    }

    #[test]
    fn settings_become_vllm_flags() {
        let settings = json!({"enforce_eager": true, "async_scheduling": false, "dtype": "auto",
            "kv_cache_dtype": "fp8", "max_num_batched_tokens": 8192, "tool_call_parser": "hermes",
            "speculative_method": "ngram", "num_speculative_tokens": 3, "ngram_table": "disk"});
        let args = setting_flags(settings.as_object().unwrap()).join(" ");
        assert!(args.contains(r#"--engram-config {"disk_offload":true}"#));
        assert!(!args.contains("--ngram-table"));
        let replicated =
            setting_flags(json!({"vision_encoder": "replicated"}).as_object().unwrap()).join(" ");
        assert_eq!(replicated, "--mm-encoder-tp-mode data");
        let off = setting_flags(json!({"vision_encoder": "off"}).as_object().unwrap()).join(" ");
        assert_eq!(off, "--language-model-only");
        assert!(setting_flags(json!({"vision_encoder": "auto"}).as_object().unwrap()).is_empty());
        assert!(args.contains("--enforce-eager"));
        assert!(!args.contains("async"));
        assert!(!args.contains("--dtype"));
        assert!(args.contains("--kv-cache-dtype fp8"));
        assert!(args.contains("--max-num-batched-tokens 8192"));
        assert!(args.contains("--tool-call-parser hermes --enable-auto-tool-choice"));
        assert!(args.contains(r#"--speculative-config {"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4}"#));
    }
}
