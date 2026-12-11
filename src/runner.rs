use crate::config::{
    expand_tilde, write_llama_router_preset_ini, AppConfig, EngineKind, GlobalSettings,
    ModelSourceMode, ServerProfile,
};
use crate::discovery::{
    augmented_path_env, detect_backend_suffix, discover_strata_install_roots,
};
use crate::flatpak::{host_aware_command, is_running_in_flatpak};
use crate::gpu::{GpuDevice, GpuVendor};
use crate::hf::{build_hf_env, HfModelHit};
use async_channel::Sender;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerStatus {
    Stopped,
    Starting,
    Running,
    Error(String),
}

impl ServerStatus {
    pub fn label(&self) -> &str {
        match self {
            Self::Stopped => "Durdu",
            Self::Starting => "Yükleniyor…",
            Self::Running => "Çalışıyor",
            Self::Error(_) => "Hata",
        }
    }

    pub fn css_class(&self) -> &'static str {
        match self {
            Self::Stopped => "dim-label",
            Self::Starting => "warning",
            Self::Running => "success",
            Self::Error(_) => "error",
        }
    }

    pub fn is_active(&self) -> bool {
        matches!(self, Self::Starting | Self::Running)
    }
}

#[derive(Debug, Clone)]
pub enum RuntimeEvent {
    StatusChanged {
        profile_id: String,
        status: ServerStatus,
        pid: Option<u32>,
    },
    LogLine {
        profile_id: String,
        line: String,
    },
    ModelsUpdated {
        profile_id: String,
        models: Vec<String>,
    },
    HfSearchFinished(Result<Vec<HfModelHit>, String>),
    HfDownloadFinished {
        profile_id: String,
        result: Result<PathBuf, String>,
    },
}

#[derive(Debug, Clone)]
pub struct LaunchPlan {
    pub program: String,
    pub args: Vec<String>,
    pub envs: Vec<(String, String)>,
    pub working_dir: Option<PathBuf>,
    pub use_flatpak_host: bool,
    pub json_config_preview: Option<(PathBuf, String)>,
    pub engine_log_path: Option<PathBuf>,
    pub notes: Vec<String>,
}

impl LaunchPlan {
    pub fn format_shell_preview(&self, mask_secrets: bool) -> String {
        let mut parts = Vec::new();
        let via_flatpak = self.use_flatpak_host && is_running_in_flatpak();

        if via_flatpak {
            parts.push("flatpak-spawn".to_string());
            parts.push("--host".to_string());
            parts.push("--watch-bus".to_string());
            if let Some(wd) = &self.working_dir {
                parts.push(shell_quote(&format!("--directory={}", wd.display())));
            }
            for (k, v) in &self.envs {
                let is_secret = k.contains("TOKEN") || k.contains("KEY") || k.contains("SECRET");
                let val = if mask_secrets && is_secret && !v.is_empty() {
                    "••••••••".to_string()
                } else {
                    v.clone()
                };
                parts.push(shell_quote(&format!("--env={k}={val}")));
            }
        } else {
            if let Some(wd) = &self.working_dir {
                parts.push(format!("cd {} &&", shell_quote(&wd.display().to_string())));
            }
            for (k, v) in &self.envs {
                let is_secret = k.contains("TOKEN") || k.contains("KEY") || k.contains("SECRET");
                let val = if mask_secrets && is_secret && !v.is_empty() {
                    "••••••••".to_string()
                } else {
                    v.clone()
                };
                parts.push(format!("{k}={}", shell_quote(&val)));
            }
        }

        parts.push(shell_quote(&self.program));

        let mut mask_next = false;
        for arg in &self.args {
            if mask_next {
                mask_next = false;
                if mask_secrets && !arg.is_empty() {
                    parts.push("'••••••••'".to_string());
                    continue;
                }
            }
            if arg == "--api-key" || arg == "-hft" {
                mask_next = true;
            }
            parts.push(shell_quote(arg));
        }

        parts.join(" ")
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | ',' | '=')
        })
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// İkili dosya adını önce `~/.local/bin`, `~/bin` ve `extra_bin_dirs` içinde arar.
pub fn resolve_binary_path(
    profile_override: &str,
    global_default: &str,
    fallback_name: &str,
    settings: &GlobalSettings,
) -> String {
    let raw = if !profile_override.trim().is_empty() {
        profile_override.trim()
    } else if !global_default.trim().is_empty() {
        global_default.trim()
    } else {
        fallback_name
    };

    let expanded = expand_tilde(raw);
    if raw.contains('/') {
        return expanded.display().to_string();
    }

    let mut candidate_dirs = Vec::new();
    if let Some(home) = dirs::home_dir() {
        candidate_dirs.push(home.join(".local/bin"));
        candidate_dirs.push(home.join("bin"));
    }
    for d in settings
        .extra_bin_dirs
        .split([',', ':', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        candidate_dirs.push(expand_tilde(d));
    }

    for dir in candidate_dirs {
        let full = dir.join(raw);
        if full.is_file() || fs::symlink_metadata(&full).is_ok() {
            return full.display().to_string();
        }
    }

    raw.to_string()
}

pub fn build_launch_plan(
    profile: &ServerProfile,
    settings: &GlobalSettings,
    gpus: &[GpuDevice],
    materialize_files: bool,
) -> Result<LaunchPlan, String> {
    let mut envs = build_hf_env(settings);
    let mut notes = Vec::new();
    let mut json_config_preview: Option<(PathBuf, String)> = None;
    let mut engine_log_path: Option<PathBuf> = None;

    let mut user_env_keys = Vec::new();
    let mut user_envs = Vec::new();
    for line in profile.extra_env.split(['\n', ';']) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(tokens) = shlex::split(trimmed) {
            for tok in tokens {
                if let Some((k, v)) = tok.split_once('=') {
                    let key = k.trim();
                    if !key.is_empty() {
                        user_env_keys.push(key.to_string());
                        user_envs.push((key.to_string(), v.to_string()));
                    }
                }
            }
        } else if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if !key.is_empty() {
                user_env_keys.push(key.to_string());
                user_envs.push((key.to_string(), val.to_string()));
            }
        }
    }

    let mut args = Vec::new();
    let mut working_dir = if !profile.working_dir_override.trim().is_empty() {
        Some(expand_tilde(&profile.working_dir_override))
    } else {
        None
    };

    let program: String;
    let mut uses_intel_sycl_wrapper = false;
    let intel_gpu_active = has_intel_gpu_selected(profile, gpus);

    match profile.engine {
        EngineKind::LlamaServer => {
            program = resolve_binary_path(
                &profile.binary_override,
                &settings.llama_server_bin,
                "llama-server",
                settings,
            );

            let lower_prog = Path::new(&program)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&program)
                .to_ascii_lowercase();
            let is_bench_or_cli = lower_prog.starts_with("llama-bench")
                || lower_prog.starts_with("llama-cli")
                || lower_prog.starts_with("llama-simple");

            if !is_bench_or_cli {
                args.push("--host".to_string());
                args.push(profile.host.trim().to_string());
                args.push("--port".to_string());
                args.push(profile.port.to_string());

                if !profile.api_key.trim().is_empty() {
                    args.push("--api-key".to_string());
                    args.push(profile.api_key.trim().to_string());
                }
            }

            if settings.offline_mode && !lower_prog.starts_with("llama-bench") {
                args.push("--offline".to_string());
            }

            match profile.source_mode {
                ModelSourceMode::HuggingFace => {
                    let repo = profile.hf_repo.trim();
                    if !repo.is_empty() {
                        args.push("-hf".to_string());
                        args.push(repo.to_string());
                    } else if is_bench_or_cli {
                        return Err(
                            "Bu CLI/Bench ikilisi için Hugging Face depo kimliği (-hf) gereklidir."
                                .to_string(),
                        );
                    }
                    if profile.llama.no_mmproj && !lower_prog.starts_with("llama-bench") {
                        args.push("--no-mmproj".to_string());
                    }
                }
                ModelSourceMode::LocalPath => {
                    let p = profile.local_model_path.trim();
                    if !p.is_empty() {
                        args.push("-m".to_string());
                        args.push(expand_tilde(p).display().to_string());
                    } else if is_bench_or_cli {
                        return Err(
                            "Bu CLI/Bench ikilisi için yerel GGUF model yolu (-m) gereklidir."
                                .to_string(),
                        );
                    }
                    if profile.llama.no_mmproj && !lower_prog.starts_with("llama-bench") {
                        args.push("--no-mmproj".to_string());
                    }
                }
                ModelSourceMode::MultiModelRouter => {
                    if !profile.router_models.is_empty() {
                        let preset_path = if materialize_files {
                            write_llama_router_preset_ini(profile)?
                        } else {
                            AppConfig::presets_dir().join(format!("{}.ini", profile.id))
                        };
                        args.push("--models-preset".to_string());
                        args.push(preset_path.display().to_string());
                    }
                    if !profile.models_dir.trim().is_empty() {
                        args.push("--models-dir".to_string());
                        args.push(expand_tilde(&profile.models_dir).display().to_string());
                    }
                    if profile.models_max > 0 {
                        args.push("--models-max".to_string());
                        args.push(profile.models_max.to_string());
                    }
                    if profile.models_memory_margin_mib > 0 {
                        args.push("--models-memory-margin".to_string());
                        args.push(profile.models_memory_margin_mib.to_string());
                    }
                }
            }

            if !lower_prog.starts_with("llama-bench") {
                args.push("-c".to_string());
                args.push(profile.ctx_size.to_string());
            }

            if !is_bench_or_cli {
                if profile.parallel_slots > 0 {
                    args.push("-np".to_string());
                    args.push(profile.parallel_slots.to_string());
                }
                if profile.sleep_idle_seconds > 0 {
                    args.push("--sleep-idle-seconds".to_string());
                    args.push(profile.sleep_idle_seconds.to_string());
                }
            }

            if !profile.llama.device_override.trim().is_empty() {
                args.push("--device".to_string());
                args.push(profile.llama.device_override.trim().to_string());
            } else if !profile.selected_gpus.is_empty()
                && (!profile.isolate_gpu_env || lower_prog.contains("sycl"))
            {
                let mut dev_names = Vec::new();
                for &idx in &profile.selected_gpus {
                    if let Some(d) = gpus.iter().find(|g| g.index == idx) {
                        dev_names.push(d.llama_id_for_binary(&program));
                    } else if lower_prog.contains("vulkan") {
                        dev_names.push(format!("Vulkan{idx}"));
                    } else if lower_prog.contains("sycl") {
                        dev_names.push(format!("SYCL{idx}"));
                    } else {
                        dev_names.push(format!("CUDA{idx}"));
                    }
                }
                if !dev_names.is_empty() {
                    args.push("--device".to_string());
                    args.push(dev_names.join(","));
                }
            }

            if !profile.llama.gpu_layers.trim().is_empty() {
                args.push("-ngl".to_string());
                args.push(profile.llama.gpu_layers.trim().to_string());
            }

            if !lower_prog.starts_with("llama-bench") {
                if !profile.llama.split_mode.trim().is_empty() {
                    args.push("--split-mode".to_string());
                    args.push(profile.llama.split_mode.trim().to_string());
                }
                if !profile.llama.tensor_split.trim().is_empty() {
                    args.push("--tensor-split".to_string());
                    args.push(profile.llama.tensor_split.trim().to_string());
                }
            }

            if !is_bench_or_cli {
                args.push("--fit".to_string());
                args.push(if profile.llama.fit_memory { "on" } else { "off" }.to_string());
                if profile.llama.fit_ctx_enabled && profile.llama.fit_ctx_min > 0 {
                    args.push("--fit-ctx".to_string());
                    args.push(profile.llama.fit_ctx_min.to_string());
                }
                if profile.llama.fit_target_mib >= 0 {
                    args.push("--fit-target".to_string());
                    args.push(profile.llama.fit_target_mib.to_string());
                }
                if profile.llama.no_mmproj_offload {
                    args.push("--no-mmproj-offload".to_string());
                }
                if profile.llama.no_op_offload {
                    args.push("--no-op-offload".to_string());
                }
                if !profile.llama.flash_attn.trim().is_empty() {
                    args.push("-fa".to_string());
                    args.push(profile.llama.flash_attn.trim().to_string());
                }
                if profile.llama.kv_unified {
                    args.push("--kv-unified".to_string());
                }
                if !profile.llama.cache_type_k.trim().is_empty()
                    && profile.llama.cache_type_k != "auto"
                {
                    args.push("--cache-type-k".to_string());
                    args.push(profile.llama.cache_type_k.trim().to_string());
                }
                if !profile.llama.cache_type_v.trim().is_empty()
                    && profile.llama.cache_type_v != "auto"
                {
                    args.push("--cache-type-v".to_string());
                    args.push(profile.llama.cache_type_v.trim().to_string());
                }
                if !profile.llama.reasoning_format.trim().is_empty()
                    && profile.llama.reasoning_format != "auto"
                {
                    args.push("--reasoning-format".to_string());
                    args.push(profile.llama.reasoning_format.trim().to_string());
                }
                if profile.llama.reasoning_budget >= 0 {
                    args.push("--reasoning-budget".to_string());
                    args.push(profile.llama.reasoning_budget.to_string());
                }
                if !profile.llama.jinja {
                    args.push("--no-jinja".to_string());
                }
                if profile.llama.metrics {
                    args.push("--metrics".to_string());
                }
                if profile.llama.no_webui {
                    args.push("--no-ui".to_string());
                }
                if !profile.llama.mcp_config_path.trim().is_empty() {
                    args.push("--mcp-servers-config".to_string());
                    args.push(
                        expand_tilde(&profile.llama.mcp_config_path)
                            .display()
                            .to_string(),
                    );
                }
                let tools_val = profile.llama.builtin_tools.trim();
                if !tools_val.is_empty() {
                    args.push("--tools".to_string());
                    args.push(tools_val.to_string());
                    if tools_val != "none" {
                        notes.push(format!(
                            "Uyarı: --tools {tools_val} modelin yerel araçlara erişmesine izin verir (--cors-origins varsayılan olarak localhost ile sınırlanır)."
                        ));
                    }
                }

                // Spekülatif Çözümleme (Speculative Decoding) ve Taslak (Draft) Model Bayrakları (llama.cpp Aralık 2026 Git)
                let spec_t = profile.llama.spec_type.trim();
                let draft_local = profile.llama.draft_model_path.trim();
                let draft_hf = profile.llama.draft_hf_repo.trim();
                let is_router = profile.source_mode == ModelSourceMode::MultiModelRouter;
                let has_single_draft = !is_router && (!draft_local.is_empty() || !draft_hf.is_empty());
                let any_router_draft = is_router
                    && profile
                        .router_models
                        .iter()
                        .any(|m| !m.draft_source.trim().is_empty());

                if spec_t == "default" {
                    args.push("--spec-default".to_string());
                } else if !spec_t.is_empty() && spec_t != "auto" {
                    args.push("--spec-type".to_string());
                    args.push(spec_t.to_string());
                }

                if !is_router && spec_t != "none" {
                    if !draft_local.is_empty() {
                        args.push("--model-draft".to_string());
                        args.push(expand_tilde(draft_local).display().to_string());
                    } else if !draft_hf.is_empty() {
                        args.push("--hf-repo-draft".to_string());
                        args.push(draft_hf.to_string());
                    }
                }

                let spec_active = spec_t != "none"
                    && (has_single_draft
                        || any_router_draft
                        || (!spec_t.is_empty() && spec_t != "auto"));

                if has_single_draft && spec_t != "none" {
                    if !profile.llama.draft_device.trim().is_empty() {
                        args.push("--device-draft".to_string());
                        args.push(profile.llama.draft_device.trim().to_string());
                    }
                    let ngld = profile.llama.draft_gpu_layers.trim();
                    if !ngld.is_empty() && ngld != "auto" {
                        args.push("--gpu-layers-draft".to_string());
                        args.push(ngld.to_string());
                    }
                    if profile.llama.draft_ctx_size > 0 {
                        if profile.ctx_size > 0 && profile.llama.draft_ctx_size < profile.ctx_size {
                            notes.push(
                                "Uyarı: --ctx-size-draft değeri ana bağlamdan (-c) küçük olduğunda llama-server hata verebilir (0 bırakırsanız otomatik eşitlenir)."
                                    .to_string(),
                            );
                        }
                        args.push("--ctx-size-draft".to_string());
                        args.push(profile.llama.draft_ctx_size.to_string());
                    }
                    let ctkd = profile.llama.draft_cache_type_k.trim();
                    if !ctkd.is_empty() && ctkd != "auto" {
                        args.push("--cache-type-k-draft".to_string());
                        args.push(ctkd.to_string());
                    }
                    let ctvd = profile.llama.draft_cache_type_v.trim();
                    if !ctvd.is_empty() && ctvd != "auto" {
                        args.push("--cache-type-v-draft".to_string());
                        args.push(ctvd.to_string());
                    }
                    if profile.llama.draft_n_cpu_moe > 0 {
                        args.push("--n-cpu-moe-draft".to_string());
                        args.push(profile.llama.draft_n_cpu_moe.to_string());
                    }
                    if !profile.llama.spec_replace.trim().is_empty() {
                        let pairs = shlex::split(profile.llama.spec_replace.trim()).ok_or_else(|| {
                            "--spec-replace alanında eşleşmeyen tırnak işareti var.".to_string()
                        })?;
                        if pairs.len() < 2 || pairs.len() % 2 != 0 {
                            return Err(
                                "--spec-replace alanı 'HEDEF TASLAK' çifti şeklinde iki dizge içermelidir."
                                    .to_string(),
                            );
                        }
                        for pair in pairs.chunks_exact(2) {
                            args.push("--spec-replace".to_string());
                            args.push(pair[0].clone());
                            args.push(pair[1].clone());
                        }
                    }
                }

                if spec_active {
                    let is_ngram_mod = spec_t == "ngram-mod" || spec_t == "default";
                    if profile.llama.draft_n_max > 0 {
                        args.push(
                            if is_ngram_mod {
                                "--spec-ngram-mod-n-max"
                            } else {
                                "--spec-draft-n-max"
                            }
                            .to_string(),
                        );
                        args.push(profile.llama.draft_n_max.to_string());
                    }
                    if profile.llama.draft_n_min > 0 {
                        args.push(
                            if is_ngram_mod {
                                "--spec-ngram-mod-n-min"
                            } else {
                                "--spec-draft-n-min"
                            }
                            .to_string(),
                        );
                        args.push(profile.llama.draft_n_min.to_string());
                    }
                    if profile.llama.draft_p_min > 0.001 {
                        args.push("--spec-draft-p-min".to_string());
                        args.push(format!("{:.2}", profile.llama.draft_p_min));
                    }
                    if profile.llama.draft_p_split > 0.001 {
                        args.push("--spec-draft-p-split".to_string());
                        args.push(format!("{:.2}", profile.llama.draft_p_split));
                    }
                    let dsamp = profile.llama.draft_sampling.trim();
                    if !dsamp.is_empty() && dsamp != "greedy" {
                        args.push("--spec-draft-sampling".to_string());
                        args.push(dsamp.to_string());
                    }
                    if !profile.llama.draft_backend_sampling {
                        args.push("--no-spec-draft-backend-sampling".to_string());
                    }
                }
            }
        }

        EngineKind::Strata => {
            let selected_bin = resolve_binary_path(
                &profile.binary_override,
                &settings.strata_bin,
                "strata-server",
                settings,
            );
            uses_intel_sycl_wrapper = script_mentions_sycl_or_intel(&selected_bin);
            let prefer_sycl_strata = uses_intel_sycl_wrapper || intel_gpu_active;

            if working_dir.is_none() && !settings.strata_dir.trim().is_empty() {
                let sdir = expand_tilde(&settings.strata_dir);
                if sdir.is_dir() {
                    working_dir = Some(sdir);
                }
            }

            let bin_fname = Path::new(&selected_bin)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&selected_bin)
                .to_ascii_lowercase();

            let local_is_gguf = profile
                .local_model_path
                .trim()
                .to_ascii_lowercase()
                .ends_with(".gguf");

            let mut implied_engine_exe: Option<String> = None;
            let (resolved_prog, effective_style) = match profile.strata.launch_style.as_str() {
                "launch" => (selected_bin, "launch"),
                "server" => (selected_bin, "server"),
                "engine_direct" => (selected_bin, "engine_direct"),
                "raw" => (selected_bin, "raw"),
                _ => {
                    if bin_fname.contains("server") || script_mentions_server_py(&selected_bin) {
                        (selected_bin, "server")
                    } else if bin_fname != "strata"
                        && is_valid_strata_engine_exe(Path::new(&selected_bin))
                    {
                        if let Some(srv) = find_companion_http_server(
                            EngineKind::Strata,
                            prefer_sycl_strata,
                            settings,
                        ) {
                            // Ham .gguf dosyaları yalnızca strata-poly* motoruyla doğrudan (--model) yüklenebilir;
                            // strata-sycl yalnızca --pack / --native (.strata) kabul eder.
                            if !local_is_gguf || bin_fname.contains("strata-poly") {
                                implied_engine_exe = Some(selected_bin);
                            }
                            uses_intel_sycl_wrapper =
                                uses_intel_sycl_wrapper || script_mentions_sycl_or_intel(&srv);
                            (srv, "server")
                        } else {
                            (selected_bin, "launch")
                        }
                    } else {
                        (selected_bin, "launch")
                    }
                }
            };
            program = resolved_prog;

            match effective_style {
                "raw" => {}
                "server" => {
                    // strata-server / strata-server-sycl (server.py / server_intel.py):
                    // DİKKAT: `--engine` varsayılanı `mock` olduğu için mutlaka `--engine strata` geçilmelidir!
                    // Ayrıca Strata `server.py` CLI üzerinde `--parallel` kabul etmez ("parallel" JSON içinde iletilir).
                    let strata_sycl_active = uses_intel_sycl_wrapper || intel_gpu_active;
                    let (cfg_path, cfg_json_str, elog_path) = build_or_patch_strata_json_config(
                        profile,
                        settings,
                        &program,
                        implied_engine_exe.as_deref(),
                        strata_sycl_active,
                        materialize_files,
                        &mut notes,
                    )?;
                    args.push("--engine".to_string());
                    args.push("strata".to_string());
                    args.push("--config".to_string());
                    args.push(cfg_path.display().to_string());
                    json_config_preview = Some((cfg_path, cfg_json_str));
                    engine_log_path = Some(elog_path);

                    args.push("--host".to_string());
                    args.push(profile.host.trim().to_string());
                    args.push("--port".to_string());
                    args.push(profile.port.to_string());

                    if !profile.strata.tokenizer_path.trim().is_empty() {
                        args.push("--tokenizer".to_string());
                        args.push(
                            expand_tilde(&profile.strata.tokenizer_path)
                                .display()
                                .to_string(),
                        );
                    }
                    if !profile.api_key.trim().is_empty() {
                        args.push("--api-key".to_string());
                        args.push(profile.api_key.trim().to_string());
                    }
                    if !profile.selected_gpus.is_empty()
                        && (!profile.isolate_gpu_env || strata_sycl_active)
                    {
                        let csv = profile.selected_gpus
                            .iter()
                            .map(|i| i.to_string())
                            .collect::<Vec<_>>()
                            .join(",");
                        args.push("--gpu".to_string());
                        args.push(csv);
                    }
                    if profile.sleep_idle_seconds > 0 {
                        args.push("--idle-unload".to_string());
                        args.push(profile.sleep_idle_seconds.to_string());
                    }
                }
                "engine_direct" => {
                    let p = profile.local_model_path.trim();
                    if p.is_empty() {
                        return Err(
                            "Doğrudan motor kipi için yerel GGUF/.strata model yolu seçilmelidir."
                                .to_string(),
                        );
                    }
                    let exp_p = expand_tilde(p);
                    if p.to_ascii_lowercase().ends_with(".strata") {
                        args.push("--native".to_string());
                    } else if exp_p.is_dir() {
                        args.push("--pack".to_string());
                    } else {
                        args.push("--model".to_string());
                    }
                    args.push(exp_p.display().to_string());
                    if profile.ctx_size > 0 {
                        args.push("--max-context".to_string());
                        args.push(profile.ctx_size.to_string());
                    }
                    args.push("--kv".to_string());
                    args.push(profile.strata.kv_format.trim().to_string());
                }
                _ => {
                    args.push("launch".to_string());
                    args.push("--no-tui".to_string());
                    args.push("--yes".to_string());

                    if profile.strata.restart_existing {
                        args.push("--restart".to_string());
                    }

                    match profile.source_mode {
                        ModelSourceMode::LocalPath => {
                            let p = profile.local_model_path.trim();
                            if p.is_empty() {
                                return Err(
                                    "Strata --model-path için yerel .gguf / .strata / klasör yolu seçin."
                                        .to_string(),
                                );
                            }
                            args.push("--model-path".to_string());
                            args.push(expand_tilde(p).display().to_string());
                            if !profile.strata.custom_label.trim().is_empty() {
                                args.push("--custom-label".to_string());
                                args.push(profile.strata.custom_label.trim().to_string());
                            }
                        }
                        ModelSourceMode::HuggingFace | ModelSourceMode::MultiModelRouter => {
                            if !profile.local_model_path.trim().is_empty()
                                && expand_tilde(&profile.local_model_path).exists()
                            {
                                args.push("--model-path".to_string());
                                args.push(
                                    expand_tilde(&profile.local_model_path)
                                        .display()
                                        .to_string(),
                                );
                            } else {
                                args.push("--family".to_string());
                                args.push(profile.strata.family.trim().to_string());
                                if !profile.strata.model_tag.trim().is_empty() {
                                    args.push("--model".to_string());
                                    args.push(profile.strata.model_tag.trim().to_string());
                                }
                            }
                        }
                    }

                    args.push("--port".to_string());
                    args.push(profile.port.to_string());

                    let access =
                        if profile.host.trim() == "0.0.0.0" && profile.strata.access == "local" {
                            "lan"
                        } else {
                            profile.strata.access.trim()
                        };
                    args.push("--access".to_string());
                    args.push(access.to_string());

                    if !profile.api_key.trim().is_empty() {
                        args.push("--api-key".to_string());
                        args.push(profile.api_key.trim().to_string());
                    } else if access != "local" {
                        args.push("--no-api-key".to_string());
                    }

                    if !profile.selected_gpus.is_empty()
                        && (!profile.isolate_gpu_env || prefer_sycl_strata)
                    {
                        let gpu_csv = profile.selected_gpus
                            .iter()
                            .map(|i| i.to_string())
                            .collect::<Vec<_>>()
                            .join(",");
                        args.push("--gpu".to_string());
                        args.push(gpu_csv);
                    }
                    if !profile.strata.gpu_roles.trim().is_empty() {
                        args.push("--gpu-roles".to_string());
                        args.push(profile.strata.gpu_roles.trim().to_string());
                    }
                    if profile.ctx_size > 0 {
                        args.push("--context".to_string());
                        args.push(profile.ctx_size.to_string());
                    }
                    if profile.parallel_slots > 0 {
                        args.push("--parallel".to_string());
                        args.push(profile.parallel_slots.to_string());
                    }

                    let kv_str = profile.strata.kv_format.trim();
                    if !kv_str.is_empty() && kv_str != "auto" {
                        args.push("--kv".to_string());
                        args.push(kv_str.to_string());
                    }
                    if !profile.strata.drafting.trim().is_empty()
                        && profile.strata.drafting.trim() != "auto"
                    {
                        args.push("--drafting".to_string());
                        args.push(profile.strata.drafting.trim().to_string());
                    }
                    args.push("--mtp".to_string());
                    args.push(if profile.strata.mtp { "on" } else { "off" }.to_string());
                    args.push("--vision".to_string());
                    args.push(profile.strata.vision.trim().to_string());
                    args.push("--tune".to_string());
                    args.push(profile.strata.tune.trim().to_string());

                    if profile.sleep_idle_seconds > 0 {
                        args.push("--set".to_string());
                        args.push(format!("idle-unload={}", profile.sleep_idle_seconds));
                    }
                    if profile.strata.ram_keep_gib > 0 {
                        args.push("--set".to_string());
                        args.push(format!("ram-keep-gib={}", profile.strata.ram_keep_gib));
                    }
                    if !profile.strata.shared_expert_arena.trim().is_empty() {
                        args.push("--set".to_string());
                        args.push(format!(
                            "shared-expert-arena={}",
                            profile.strata.shared_expert_arena.trim()
                        ));
                    }
                }
            }
        }

        EngineKind::PolyStrata => {
            let poly_root = if let Some(wd) = &working_dir {
                wd.clone()
            } else {
                let p = expand_tilde(&settings.polystrata_dir);
                if p.is_dir() {
                    working_dir = Some(p.clone());
                }
                p
            };

            if profile.polystrata.ram_keep_gib > 0
                && !user_env_keys.iter().any(|k| k == "STRATA_RAM_KEEP_GIB")
            {
                envs.push((
                    "STRATA_RAM_KEEP_GIB".to_string(),
                    profile.polystrata.ram_keep_gib.to_string(),
                ));
            }

            if profile.polystrata.loopcd_hidden > 0.001
                && !user_env_keys
                    .iter()
                    .any(|k| k == "STRATA_INK_LOOPCD_HIDDEN")
            {
                envs.push((
                    "STRATA_INK_LOOPCD_HIDDEN".to_string(),
                    format!("{:.2}", profile.polystrata.loopcd_hidden),
                ));
            }

            let mut resolved_bin = resolve_binary_path(
                &profile.binary_override,
                &settings.polystrata_bin,
                "polystrata-server",
                settings,
            );
            uses_intel_sycl_wrapper = script_mentions_sycl_or_intel(&resolved_bin);
            let prefer_sycl_poly = (uses_intel_sycl_wrapper
                || intel_gpu_active
                || profile.polystrata.backend == "sycl")
                && profile.polystrata.backend != "cuda"
                && profile.polystrata.backend != "hip";

            let bin_fname = Path::new(&resolved_bin)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&resolved_bin)
                .to_ascii_lowercase();

            let mut implied_poly_exe: Option<String> = None;
            let effective_mode = match profile.polystrata.launch_mode.as_str() {
                "polystrata_server" => "polystrata_server",
                "polystrata_bin" => "polystrata_bin",
                "strata_poly_engine" => "strata_poly_engine",
                "server_py" => "server_py",
                "setup_sh" => "setup_sh",
                "raw" => "raw",
                _ => {
                    if bin_fname.starts_with("strata-poly") {
                        // Kullanıcı doğrudan motor ikilisini (strata-poly-sycl / strata-poly) seçtiyse ve
                        // sistemde HTTP sunucu sarmalayıcısı varsa HTTP /v1 sunucusunu o motorla başlat!
                        if let Some(srv) = find_companion_http_server(
                            EngineKind::PolyStrata,
                            prefer_sycl_poly,
                            settings,
                        ) {
                            implied_poly_exe = Some(resolved_bin);
                            resolved_bin = srv;
                            uses_intel_sycl_wrapper =
                                uses_intel_sycl_wrapper || script_mentions_sycl_or_intel(&resolved_bin);
                            "polystrata_server"
                        } else if poly_root.join("terminal/serve/server.py").is_file()
                            || poly_root.join("serve/server.py").is_file()
                        {
                            implied_poly_exe = Some(resolved_bin.clone());
                            "server_py"
                        } else {
                            "strata_poly_engine"
                        }
                    } else if bin_fname.ends_with("setup.sh") {
                        "setup_sh"
                    } else if bin_fname.ends_with("server.py")
                        || bin_fname.ends_with("server_intel.py")
                    {
                        "server_py"
                    } else if bin_fname.contains("server")
                        || script_mentions_server_py(&resolved_bin)
                    {
                        "polystrata_server"
                    } else if bin_fname.starts_with("polystrata")
                        && (Path::new(&resolved_bin).is_file()
                            || fs::symlink_metadata(&resolved_bin).is_ok())
                    {
                        "polystrata_bin"
                    } else if poly_root.join("terminal/serve/server.py").is_file()
                        || poly_root.join("serve/server.py").is_file()
                    {
                        "server_py"
                    } else {
                        "polystrata_server"
                    }
                }
            };

            match effective_mode {
                "raw" => {
                    program = resolved_bin;
                }
                "strata_poly_engine" => {
                    program = resolved_bin;
                    let model_p = profile.local_model_path.trim();
                    if model_p.is_empty() {
                        return Err(
                            "strata-poly motoru için 'Modeller ve Önbellek' sekmesinden yerel bir .gguf dosyası seçin."
                                .to_string(),
                        );
                    }
                    args.push("--model".to_string());
                    args.push(expand_tilde(model_p).display().to_string());
                    append_poly_engine_cli_flags(&mut args, profile);
                }
                "polystrata_bin" => {
                    program = resolved_bin;
                    if profile.source_mode == ModelSourceMode::LocalPath
                        && !profile.local_model_path.trim().is_empty()
                    {
                        let lp = expand_tilde(&profile.local_model_path);
                        if bin_fname.contains("-cli") {
                            args.push("--model".to_string());
                            args.push(lp.display().to_string());
                        } else {
                            // polystrata başlatıcısı (setup/launch): özel GGUF için --custom-gguf veya --model
                            args.push("--family".to_string());
                            args.push(profile.polystrata.family.trim().to_string());
                            if lp.is_dir() {
                                args.push("--gguf-dir".to_string());
                            } else {
                                args.push("--custom-gguf".to_string());
                            }
                            args.push(lp.display().to_string());
                            args.push("--yes".to_string());
                        }
                    } else if !profile.polystrata.model_tag.trim().is_empty() {
                        args.push("--model".to_string());
                        args.push(profile.polystrata.model_tag.trim().to_string());
                    }

                    if !bin_fname.contains("-cli") {
                        args.push("--host".to_string());
                        args.push(profile.host.trim().to_string());
                        args.push("--port".to_string());
                        args.push(profile.port.to_string());
                    }
                    if !profile.api_key.trim().is_empty() && !bin_fname.contains("-cli") {
                        args.push("--api-key".to_string());
                        args.push(profile.api_key.trim().to_string());
                    }
                    if profile.ctx_size > 0 && !bin_fname.contains("-cli") {
                        args.push("--context".to_string());
                        args.push(profile.ctx_size.to_string());
                    }
                    if !profile.selected_gpus.is_empty() && !profile.isolate_gpu_env {
                        if profile.selected_gpus.len() == 1 {
                            args.push("--gpu".to_string());
                            args.push(profile.selected_gpus[0].to_string());
                        } else {
                            let csv = profile
                                .selected_gpus
                                .iter()
                                .map(|i| i.to_string())
                                .collect::<Vec<_>>()
                                .join(",");
                            args.push("--gpus".to_string());
                            args.push(csv);
                        }
                    }
                    if profile.polystrata.vram_reserve_mib > 0 && !bin_fname.contains("-cli") {
                        args.push("--vram-reserve-mib".to_string());
                        args.push(profile.polystrata.vram_reserve_mib.to_string());
                    }
                }
                "polystrata_server" => {
                    // `~/.local/bin/polystrata-server` veya `polystrata-server-sycl` (`server_intel.py` / `server.py`):
                    // DİKKAT: `server_intel.py` ve `server.py` içinde `--engine` varsayılanı `mock` (`MockEngine`)
                    // olduğundan gerçek C++ motorunu başlatmak için mutlaka `--engine strata` geçilmelidir!
                    program = resolved_bin.clone();
                    let (cfg_path, cfg_json_str, elog_path) = build_or_patch_strata_json_config(
                        profile,
                        settings,
                        &resolved_bin,
                        implied_poly_exe.as_deref(),
                        prefer_sycl_poly || uses_intel_sycl_wrapper,
                        materialize_files,
                        &mut notes,
                    )?;
                    args.push("--engine".to_string());
                    args.push("strata".to_string());
                    args.push("--config".to_string());
                    args.push(cfg_path.display().to_string());
                    json_config_preview = Some((cfg_path, cfg_json_str));
                    engine_log_path = Some(elog_path);

                    append_strata_http_server_flags(
                        &mut args,
                        profile,
                        settings,
                        gpus,
                        prefer_sycl_poly || uses_intel_sycl_wrapper,
                        &mut notes,
                    );
                }
                "setup_sh" => {
                    program = if bin_fname.ends_with(".sh") {
                        resolved_bin
                    } else {
                        "./setup.sh".to_string()
                    };
                    args.push("--yes".to_string());
                    args.push("--family".to_string());
                    args.push(profile.polystrata.family.trim().to_string());
                    if !profile.polystrata.model_tag.trim().is_empty() {
                        args.push("--model".to_string());
                        args.push(profile.polystrata.model_tag.trim().to_string());
                    }
                    if profile.source_mode == ModelSourceMode::LocalPath
                        && !profile.local_model_path.trim().is_empty()
                    {
                        let local_p = expand_tilde(&profile.local_model_path);
                        if local_p.is_dir() {
                            args.push("--gguf-dir".to_string());
                        } else {
                            args.push("--custom-gguf".to_string());
                        }
                        args.push(local_p.display().to_string());
                    }
                    args.push("--host".to_string());
                    args.push(profile.host.trim().to_string());
                    args.push("--port".to_string());
                    args.push(profile.port.to_string());

                    if !profile.api_key.trim().is_empty() {
                        args.push("--api-key".to_string());
                        args.push(profile.api_key.trim().to_string());
                    }
                    if profile.ctx_size > 0 {
                        args.push("--context".to_string());
                        args.push(profile.ctx_size.to_string());
                    }
                    if profile.polystrata.backend != "auto"
                        && !profile.polystrata.backend.is_empty()
                    {
                        args.push("--backend".to_string());
                        args.push(profile.polystrata.backend.trim().to_string());
                    }
                    if !profile.selected_gpus.is_empty() && !profile.isolate_gpu_env {
                        if profile.selected_gpus.len() == 1 {
                            args.push("--gpu".to_string());
                            args.push(profile.selected_gpus[0].to_string());
                        } else {
                            let csv = profile
                                .selected_gpus
                                .iter()
                                .map(|i| i.to_string())
                                .collect::<Vec<_>>()
                                .join(",");
                            args.push("--gpus".to_string());
                            args.push(csv);
                        }
                    }
                    if profile.polystrata.vram_reserve_mib > 0 {
                        args.push("--vram-reserve-mib".to_string());
                        args.push(profile.polystrata.vram_reserve_mib.to_string());
                    }
                    if profile.polystrata.warm_start {
                        args.push("--warm-start".to_string());
                    }
                }
                _ => {
                    // server_py (terminal/serve/server.py veya server_intel.py)
                    let venv_py = poly_root.join("terminal/.venv/bin/python");
                    program = if venv_py.exists() {
                        venv_py.display().to_string()
                    } else {
                        "python3".to_string()
                    };

                    let server_script = if poly_root.join("engine/sycl/serve/server_intel.py").exists()
                        && profile.polystrata.backend == "sycl"
                    {
                        uses_intel_sycl_wrapper = true;
                        "engine/sycl/serve/server_intel.py"
                    } else if poly_root.join("terminal/serve/server.py").exists() {
                        "terminal/serve/server.py"
                    } else {
                        "serve/server.py"
                    };
                    args.push(server_script.to_string());

                    let (cfg_path, cfg_json_str, elog_path) = build_or_patch_strata_json_config(
                        profile,
                        settings,
                        server_script,
                        implied_poly_exe.as_deref(),
                        prefer_sycl_poly || uses_intel_sycl_wrapper,
                        materialize_files,
                        &mut notes,
                    )?;
                    args.push("--engine".to_string());
                    args.push("strata".to_string());
                    args.push("--config".to_string());
                    args.push(cfg_path.display().to_string());
                    json_config_preview = Some((cfg_path, cfg_json_str));
                    engine_log_path = Some(elog_path);

                    append_strata_http_server_flags(
                        &mut args,
                        profile,
                        settings,
                        gpus,
                        prefer_sycl_poly || uses_intel_sycl_wrapper,
                        &mut notes,
                    );
                }
            }
        }
    }

    let detected_backend = detect_backend_suffix(&program);
    let is_sycl = detected_backend == Some("SYCL")
        || uses_intel_sycl_wrapper
        || (profile.engine == EngineKind::PolyStrata && profile.polystrata.backend == "sycl")
        || (intel_gpu_active
            && profile.engine != EngineKind::LlamaServer
            && !(profile.engine == EngineKind::PolyStrata
                && (profile.polystrata.backend == "cuda" || profile.polystrata.backend == "hip")));

    if is_sycl && profile.sycl_env_auto {
        if !user_env_keys.iter().any(|k| k == "ZES_ENABLE_SYSMAN") {
            envs.push(("ZES_ENABLE_SYSMAN".to_string(), "1".to_string()));
        }
        if !user_env_keys
            .iter()
            .any(|k| k == "UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS")
        {
            envs.push((
                "UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS".to_string(),
                "1".to_string(),
            ));
        }
        if !user_env_keys.iter().any(|k| k == "ONEAPI_DEVICE_SELECTOR") {
            // DİKKAT: Hibrit Intel sistemlerde `level_zero:0` tümleşik iGPU veya NPU'yu seçebilir;
            // her zaman `level_zero:gpu` filtresi kullanılmalı, kart indisi sunucuya `--gpu` / `--device` ile geçilmelidir.
            envs.push((
                "ONEAPI_DEVICE_SELECTOR".to_string(),
                "level_zero:gpu".to_string(),
            ));
        }
    }

    if profile.isolate_gpu_env && !profile.selected_gpus.is_empty() {
        let gpu_csv = profile
            .selected_gpus
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");

        if detected_backend == Some("Vulkan") {
            if !user_env_keys
                .iter()
                .any(|k| k == "GGML_VK_VISIBLE_DEVICES")
            {
                envs.push(("GGML_VK_VISIBLE_DEVICES".to_string(), gpu_csv));
            }
        } else if !is_sycl {
            if !user_env_keys.iter().any(|k| k == "CUDA_VISIBLE_DEVICES") {
                envs.push(("CUDA_VISIBLE_DEVICES".to_string(), gpu_csv.clone()));
            }
            if !user_env_keys.iter().any(|k| k == "HIP_VISIBLE_DEVICES") {
                envs.push(("HIP_VISIBLE_DEVICES".to_string(), gpu_csv.clone()));
            }
            if !user_env_keys.iter().any(|k| k == "ROCR_VISIBLE_DEVICES") {
                envs.push(("ROCR_VISIBLE_DEVICES".to_string(), gpu_csv));
            }
        }
    }

    envs.extend(user_envs);

    if !profile.extra_args.trim().is_empty() {
        let extra = shlex::split(profile.extra_args.trim()).ok_or_else(|| {
            "Ek başlangıç parametrelerinde eşleşmeyen tırnak işareti var.".to_string()
        })?;
        args.extend(extra);
    }

    Ok(LaunchPlan {
        program,
        args,
        envs,
        working_dir,
        use_flatpak_host: settings.flatpak_host_spawn,
        json_config_preview,
        engine_log_path,
        notes,
    })
}

fn append_strata_http_server_flags(
    args: &mut Vec<String>,
    profile: &ServerProfile,
    settings: &GlobalSettings,
    gpus: &[GpuDevice],
    prefer_sycl: bool,
    notes: &mut Vec<String>,
) {
    args.push("--host".to_string());
    args.push(profile.host.trim().to_string());
    args.push("--port".to_string());
    args.push(profile.port.to_string());

    if !profile.polystrata.tokenizer_path.trim().is_empty() {
        args.push("--tokenizer".to_string());
        args.push(
            expand_tilde(&profile.polystrata.tokenizer_path)
                .display()
                .to_string(),
        );
    }
    if settings.offline_mode {
        args.push("--offline".to_string());
    }
    if !profile.api_key.trim().is_empty() {
        args.push("--api-key".to_string());
        args.push(profile.api_key.trim().to_string());
    }
    let _ = (gpus, notes);
    if !profile.selected_gpus.is_empty() && (!profile.isolate_gpu_env || prefer_sycl) {
        let csv = profile.selected_gpus
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        args.push("--gpu".to_string());
        args.push(csv);
    }
    if profile.polystrata.switch_on_request
        || profile.source_mode == ModelSourceMode::MultiModelRouter
    {
        args.push("--switch-on-request".to_string());
    }
    if profile.polystrata.lazy_load {
        args.push("--lazy".to_string());
    }
    if profile.polystrata.api_monitor {
        args.push("--api-monitor".to_string());
    }
    if profile.sleep_idle_seconds > 0 {
        args.push("--idle-unload".to_string());
        args.push(profile.sleep_idle_seconds.to_string());
    }
    if profile.polystrata.min_free_vram_mib > 0 {
        args.push("--min-free-vram-mib".to_string());
        args.push(profile.polystrata.min_free_vram_mib.to_string());
    }
}

fn append_poly_engine_cli_flags(args: &mut Vec<String>, profile: &ServerProfile) {
    if profile.ctx_size > 0 {
        args.push("--max-context".to_string());
        args.push(profile.ctx_size.to_string());
    }
    if profile.polystrata.vram_reserve_mib > 0 {
        args.push("--vram-reserve-mib".to_string());
        args.push(profile.polystrata.vram_reserve_mib.to_string());
    }
    if profile.polystrata.ram_experts_mib != 0 {
        args.push("--ram-experts-mib".to_string());
        args.push(profile.polystrata.ram_experts_mib.to_string());
    }
    if profile.polystrata.lock_experts {
        args.push("--lock-experts".to_string());
    }
    if profile.polystrata.kv_whole {
        args.push("--kv-whole".to_string());
    }
    let kv_str = profile.polystrata.kv_format.trim();
    if !kv_str.is_empty() && kv_str != "auto" {
        args.push("--kv".to_string());
        args.push(kv_str.to_string());
    }
    if profile.polystrata.basinkv {
        args.push("--basinkv".to_string());
    }
    if profile.polystrata.no_draft {
        args.push("--no-draft".to_string());
    }
    if profile.polystrata.no_graphs {
        args.push("--no-graphs".to_string());
    }
    if profile.polystrata.prompt_batch > 0 {
        args.push("--prompt-batch".to_string());
        args.push(profile.polystrata.prompt_batch.to_string());
    }
    if profile.polystrata.expert_swaps >= 0 {
        args.push("--expert-swaps".to_string());
        args.push(profile.polystrata.expert_swaps.to_string());
    }
    if !profile.polystrata.cpu_share.trim().is_empty() {
        args.push("--cpu-share".to_string());
        args.push(profile.polystrata.cpu_share.trim().to_string());
    }
    if profile.polystrata.stage_ahead >= 0 {
        args.push("--stage-ahead".to_string());
        args.push(profile.polystrata.stage_ahead.to_string());
    }
    if profile.polystrata.loopcd_hidden > 0.001 {
        args.push("--loopcd-hidden".to_string());
        args.push(format!("{:.2}", profile.polystrata.loopcd_hidden));
    }
    if profile.polystrata.loop_passes > 0 {
        args.push("--loop-passes".to_string());
        args.push(profile.polystrata.loop_passes.to_string());
    }
    if !profile.polystrata.loop_adapter_path.trim().is_empty() {
        args.push("--loop-adapter".to_string());
        args.push(
            expand_tilde(&profile.polystrata.loop_adapter_path)
                .display()
                .to_string(),
        );
    }
    if !profile.polystrata.layer_split.trim().is_empty() {
        args.push("--layer-split".to_string());
        args.push(profile.polystrata.layer_split.trim().to_string());
    } else if profile.selected_gpus.len() > 1 {
        args.push("--layer-split".to_string());
        args.push("auto".to_string());
    }
}

fn has_intel_gpu_selected(profile: &ServerProfile, gpus: &[GpuDevice]) -> bool {
    if profile.selected_gpus.is_empty() {
        gpus.iter().any(|g| g.vendor == GpuVendor::Intel)
    } else {
        profile.selected_gpus.iter().any(|&idx| {
            gpus.iter()
                .any(|g| g.index == idx && g.vendor == GpuVendor::Intel)
        })
    }
}


/// Kullanıcı `Keşfedilen İkili` listesinden doğrudan C++ motorunu (`strata-poly-sycl`, `strata-sycl` vb.)
/// seçtiğinde HTTP `/v1` API sunucusunu ayağa kaldıracak eşlikçi `polystrata-server*` / `strata-server*` ikilisini bulur.
fn find_companion_http_server(
    engine: EngineKind,
    prefer_sycl: bool,
    settings: &GlobalSettings,
) -> Option<String> {
    let names: &[&str] = match (engine, prefer_sycl) {
        (EngineKind::PolyStrata, true) => &[
            "polystrata-server-sycl",
            "polystrata-server",
            "strata-server-sycl",
            "strata-server",
        ],
        (EngineKind::PolyStrata, false) => &[
            "polystrata-server",
            "polystrata-server-sycl",
            "strata-server",
            "strata-server-sycl",
        ],
        (_, true) => &[
            "strata-server-sycl",
            "strata-server",
            "polystrata-server-sycl",
            "polystrata-server",
        ],
        (_, false) => &[
            "strata-server",
            "strata-server-sycl",
            "polystrata-server",
            "polystrata-server-sycl",
        ],
    };

    let mut dirs = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".local/bin"));
        dirs.push(home.join("bin"));
    }
    for d in settings
        .extra_bin_dirs
        .split([',', ':', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        dirs.push(expand_tilde(d));
    }

    for name in names {
        for dir in &dirs {
            let full = dir.join(name);
            if full.is_file() || fs::symlink_metadata(&full).is_ok() {
                return Some(full.display().to_string());
            }
        }
    }
    None
}

/// Sarmalayıcı betik veya sembolik bağ `server_intel.py` ya da `server.py` içeriyor mu kontrol eder.
fn script_mentions_server_py(bin_path: &str) -> bool {
    let p = Path::new(bin_path);
    if let Ok(link_target) = fs::read_link(p) {
        let lt = link_target.to_string_lossy().to_ascii_lowercase();
        if lt.contains("server_intel.py") || lt.contains("serve/server.py") {
            return true;
        }
    }
    let Ok(meta) = fs::metadata(p) else {
        return false;
    };
    if meta.is_file() && meta.len() <= 65536 {
        if let Ok(txt) = fs::read_to_string(p) {
            return txt.contains("server_intel.py") || txt.contains("serve/server.py");
        }
    }
    false
}

/// Sarmalayıcı betik veya sembolik bağ `server_intel.py`, `sycl`, `oneapi` ya da `level_zero` içeriyor mu kontrol eder.
fn script_mentions_sycl_or_intel(bin_path: &str) -> bool {
    let lower_path = bin_path.to_ascii_lowercase();
    if lower_path.contains("sycl") || lower_path.contains("server_intel") {
        return true;
    }
    let p = Path::new(bin_path);
    if let Ok(link_target) = fs::read_link(p) {
        let lt = link_target.to_string_lossy().to_ascii_lowercase();
        if lt.contains("sycl") || lt.contains("server_intel") || lt.contains("oneapi") {
            return true;
        }
    }
    let Ok(meta) = fs::metadata(p) else {
        return false;
    };
    if meta.is_file() && meta.len() <= 65536 {
        if let Ok(txt) = fs::read_to_string(p) {
            let lower = txt.to_ascii_lowercase();
            return lower.contains("server_intel.py")
                || lower.contains("sycl")
                || lower.contains("oneapi")
                || lower.contains("level_zero");
        }
    }
    false
}

/// Verilen dosyanın `setup.py`, `server.py` veya `strata launch` TUI betiği DEĞİL,
/// gerçek C++ motor ikilisi (`strata-poly*`, `strata*` ELF veya `strata-sycl.sh` motor koşucusu) olduğunu doğrular.
fn is_valid_strata_engine_exe(path: &Path) -> bool {
    if let Ok(link_target) = fs::read_link(path) {
        let lt = link_target.to_string_lossy().to_ascii_lowercase();
        if lt.ends_with(".py")
            || lt.contains("server_intel")
            || lt.contains("serve/server")
            || lt.contains("setup")
            || lt.contains("strata_cli")
            || lt.contains("polystrata.py")
        {
            return false;
        }
    }
    if let Ok(meta) = fs::metadata(path) {
        if !meta.is_file() {
            return false;
        }
        if meta.len() > 65536 {
            // Büyük derlenmiş ELF ikilisi
            return true;
        }
        if let Ok(bytes) = fs::read(path) {
            if bytes.starts_with(&[0x7f, b'E', b'L', b'F']) {
                return true;
            }
            if let Ok(txt) = String::from_utf8(bytes) {
                let lower = txt.to_ascii_lowercase();
                if lower.contains("server.py")
                    || lower.contains("server_intel.py")
                    || lower.contains("setup.py")
                    || lower.contains("setup_intel.py")
                    || lower.contains("polystrata.py")
                    || lower.contains("strata_cli")
                {
                    return false;
                }
            }
        }
        return true;
    }
    // Flatpak içinde ana makineye işaret eden sembolik bağ ise kabul et
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}


/// `polystrata-server*` ve `strata-server*` (`server.py` / `server_intel.py`) için
/// mevcut bir `strata-*.json` şablonunu günceller VEYA seçilen `.gguf` dosyasından
/// tam uyumlu bir JSON çalışma yapılandırması üretir.
fn build_or_patch_strata_json_config(
    profile: &ServerProfile,
    settings: &GlobalSettings,
    server_program: &str,
    implied_engine_exe: Option<&str>,
    prefer_sycl: bool,
    materialize_files: bool,
    notes: &mut Vec<String>,
) -> Result<(PathBuf, String, PathBuf), String> {
    let install_roots = discover_strata_install_roots(settings);

    let explicit_cfg = if profile.engine == EngineKind::PolyStrata {
        profile.polystrata.config_json_path.trim()
    } else {
        profile.strata.config_json_path.trim()
    };

    let local_p_raw = profile.local_model_path.trim();
    let local_is_json = local_p_raw.to_ascii_lowercase().ends_with(".json");
    let local_is_gguf = local_p_raw.to_ascii_lowercase().ends_with(".gguf");

    let family = if profile.engine == EngineKind::PolyStrata {
        profile.polystrata.family.trim()
    } else {
        profile.strata.family.trim()
    };

    // 1. Taban alınacak mevcut bir strata-*.json varsa bul (farklı aile şablonunu yanlışlıkla miras alma)
    let (base_json_path, sibling_cfg_dir): (Option<PathBuf>, Option<PathBuf>) =
        if !explicit_cfg.is_empty() {
            let resolved = resolve_existing_json(explicit_cfg, &install_roots);
            let parent = resolved.parent().map(|d| d.to_path_buf());
            (Some(resolved), parent)
        } else if local_is_json {
            let resolved = resolve_existing_json(local_p_raw, &install_roots);
            let parent = resolved.parent().map(|d| d.to_path_buf());
            (Some(resolved), parent)
        } else {
            find_matching_template_json(family, &install_roots)
        };

    let mut obj: Map<String, Value> = base_json_path
        .as_ref()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    // Şablondan geçersiz bir `cwd` geldiyse ve yerel makinede mevcut değilse temizle
    if !is_running_in_flatpak() {
        if let Some(cwd_s) = obj.get("cwd").and_then(|v| v.as_str()) {
            if !Path::new(cwd_s).is_dir() {
                obj.remove("cwd");
            }
        }
    }

    // 2. Motor ikilisini ("exe") belirle
    let exe_override = if profile.engine == EngineKind::PolyStrata {
        profile.polystrata.engine_exe_override.trim()
    } else {
        profile.strata.engine_exe_override.trim()
    };

    let effective_sycl = prefer_sycl || server_program.to_ascii_lowercase().contains("sycl");

    if !exe_override.is_empty() {
        obj.insert(
            "exe".to_string(),
            Value::String(resolve_binary_path(exe_override, "", exe_override, settings)),
        );
    } else if let Some(imp) = implied_engine_exe {
        obj.insert("exe".to_string(), Value::String(imp.to_string()));
    } else if !obj.contains_key("exe") || (!local_p_raw.is_empty() && !local_is_json) {
        let auto_exe = detect_engine_exe_for_json(
            profile.engine,
            family,
            local_is_gguf,
            effective_sycl,
            server_program,
            settings,
            &install_roots,
        );
        obj.insert("exe".to_string(), Value::String(auto_exe));
    }

    if !obj.contains_key("engine") {
        obj.insert("engine".to_string(), Value::String("strata".to_string()));
    }

    // 3. Model GGUF dosyasını ve "args" listesini oluştur / güncelle
    let mut engine_args: Vec<String> = obj
        .get("args")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let exe_val = obj
        .get("exe")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_poly_exe = exe_val.contains("strata-poly");

    if !local_p_raw.is_empty() && !local_is_json {
        let exp_model = expand_tilde(local_p_raw);
        let model_full = exp_model.display().to_string();
        let lower_model = local_p_raw.to_ascii_lowercase();
        upsert_engine_flag(&mut engine_args, "--pack", None);
        upsert_engine_flag(&mut engine_args, "--native", None);
        upsert_engine_flag(&mut engine_args, "--model", None);

        if lower_model.ends_with(".strata") {
            upsert_engine_flag(&mut engine_args, "--native", Some(model_full.clone()));
        } else if exp_model.is_dir() {
            upsert_engine_flag(&mut engine_args, "--pack", Some(model_full.clone()));
        } else {
            upsert_engine_flag(&mut engine_args, "--model", Some(model_full.clone()));
            if !is_poly_exe {
                notes.push(
                    "Uyarı: Ham .gguf modelleri doğrudan --model ile yalnızca strata-poly / strata-poly-sycl motoru tarafından yüklenir. Klasik strata için 'launch' şablonunu seçin veya strata-poly kurun."
                        .to_string(),
                );
            }
        }

        let model_stem = Path::new(&model_full)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_string();
        obj.insert("model_name".to_string(), Value::String(model_stem));
    } else if !engine_args
        .iter()
        .any(|a| a == "--model" || a == "--pack" || a == "--native")
    {
        return Err(
            "Strata/PolyStrata sunucusu (--config JSON) için 'Modeller ve Önbellek' sekmesinden bir yerel .gguf/.strata modeli veya mevcut strata-*.json seçin."
                .to_string(),
        );
    }

    // 4. Strata Tokenizer dizinini belirle (vocab.json içeren geçerli klasör veya GGUF içinden otomatik çıkarma!)
    let tok_override = if profile.engine == EngineKind::PolyStrata {
        profile.polystrata.tokenizer_path.trim()
    } else {
        profile.strata.tokenizer_path.trim()
    };

    if !tok_override.is_empty() {
        let tp = expand_tilde(tok_override);
        let normalized_tp = if tp.join("tokenizer/vocab.json").is_file() {
            tp.join("tokenizer")
        } else {
            tp
        };
        obj.insert(
            "tokenizer".to_string(),
            Value::String(normalized_tp.display().to_string()),
        );
    } else {
        let existing_in_obj_valid = obj
            .get("tokenizer")
            .and_then(|v| v.as_str())
            .map(|s| is_valid_strata_tokenizer_dir(Path::new(s)))
            .unwrap_or(false);

        if (!local_p_raw.is_empty() && !local_is_json) || !existing_in_obj_valid {
            if let Some(tok_dir) = resolve_or_extract_strata_tokenizer(
                family,
                local_p_raw,
                server_program,
                &install_roots,
                settings,
                materialize_files,
                notes,
            ) {
                obj.insert(
                    "tokenizer".to_string(),
                    Value::String(tok_dir.display().to_string()),
                );
            }
        }
    }

    // 5. Ortak ve motora özgü parametreleri JSON'a işle
    if profile.ctx_size > 0 {
        upsert_engine_flag(
            &mut engine_args,
            "--max-context",
            Some(profile.ctx_size.to_string()),
        );
    }
    if profile.parallel_slots > 0 {
        obj.insert(
            "parallel".to_string(),
            Value::Number(serde_json::Number::from(profile.parallel_slots)),
        );
    }

    if profile.engine == EngineKind::PolyStrata {
        obj.insert(
            "switch_on_request".to_string(),
            Value::Bool(
                profile.polystrata.switch_on_request
                    || profile.source_mode == ModelSourceMode::MultiModelRouter,
            ),
        );
        obj.insert(
            "warm_start".to_string(),
            Value::Bool(profile.polystrata.warm_start),
        );
        obj.insert(
            "vram_elastic".to_string(),
            Value::Bool(profile.polystrata.vram_elastic),
        );

        upsert_engine_flag(
            &mut engine_args,
            "--vram-reserve-mib",
            if profile.polystrata.vram_reserve_mib > 0 {
                Some(profile.polystrata.vram_reserve_mib.to_string())
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--ram-experts-mib",
            if profile.polystrata.ram_experts_mib != 0 {
                Some(profile.polystrata.ram_experts_mib.to_string())
            } else {
                None
            },
        );

        let kv_raw = profile.polystrata.kv_format.trim();
        let kv_opt = if !kv_raw.is_empty() && kv_raw != "auto" {
            Some(kv_raw.to_string())
        } else {
            None
        };
        upsert_engine_flag(&mut engine_args, "--kv", kv_opt);

        let kv_stream_raw = profile.polystrata.kv_streaming.trim();
        upsert_engine_flag(
            &mut engine_args,
            "--kv-streaming",
            if !kv_stream_raw.is_empty() && kv_stream_raw != "auto" {
                Some(kv_stream_raw.to_string())
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--pinned-session",
            if !profile.polystrata.pinned_session_file.trim().is_empty() {
                Some(
                    expand_tilde(&profile.polystrata.pinned_session_file)
                        .display()
                        .to_string(),
                )
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--loopcd-hidden",
            if profile.polystrata.loopcd_hidden > 0.001 {
                Some(format!("{:.2}", profile.polystrata.loopcd_hidden))
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--loop-passes",
            if profile.polystrata.loop_passes > 0 {
                Some(profile.polystrata.loop_passes.to_string())
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--loop-adapter",
            if !profile.polystrata.loop_adapter_path.trim().is_empty() {
                Some(
                    expand_tilde(&profile.polystrata.loop_adapter_path)
                        .display()
                        .to_string(),
                )
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--layer-split",
            if !profile.polystrata.layer_split.trim().is_empty() {
                Some(profile.polystrata.layer_split.trim().to_string())
            } else if profile.selected_gpus.len() > 1 {
                Some("auto".to_string())
            } else {
                None
            },
        );

        set_boolean_flag(
            &mut engine_args,
            "--lock-experts",
            profile.polystrata.lock_experts,
        );
        set_boolean_flag(
            &mut engine_args,
            "--kv-whole",
            profile.polystrata.kv_whole && !profile.polystrata.kv_grow,
        );
        set_boolean_flag(&mut engine_args, "--kv-grow", profile.polystrata.kv_grow);
        set_boolean_flag(
            &mut engine_args,
            "--vram-elastic",
            profile.polystrata.vram_elastic,
        );
        set_boolean_flag(&mut engine_args, "--basinkv", profile.polystrata.basinkv);
        set_boolean_flag(&mut engine_args, "--no-draft", profile.polystrata.no_draft);
        set_boolean_flag(&mut engine_args, "--no-graphs", profile.polystrata.no_graphs);
        upsert_engine_flag(
            &mut engine_args,
            "--prompt-batch",
            if profile.polystrata.prompt_batch > 0 {
                Some(profile.polystrata.prompt_batch.to_string())
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--expert-swaps",
            if profile.polystrata.expert_swaps >= 0 {
                Some(profile.polystrata.expert_swaps.to_string())
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--cpu-share",
            if !profile.polystrata.cpu_share.trim().is_empty() {
                Some(profile.polystrata.cpu_share.trim().to_string())
            } else {
                None
            },
        );
        upsert_engine_flag(
            &mut engine_args,
            "--stage-ahead",
            if profile.polystrata.stage_ahead >= 0 {
                Some(profile.polystrata.stage_ahead.to_string())
            } else {
                None
            },
        );
    } else {
        obj.insert("warm_start".to_string(), Value::Bool(false));
        let kv_raw = profile.strata.kv_format.trim();
        let kv_opt = if !kv_raw.is_empty() && kv_raw != "auto" {
            Some(kv_raw.to_string())
        } else {
            None
        };
        upsert_engine_flag(&mut engine_args, "--kv", kv_opt);
    }

    let safe_id: String = profile
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();

    let engine_log_file = AppConfig::generated_configs_dir().join(format!("engine-{safe_id}.log"));
    obj.insert(
        "log".to_string(),
        Value::String(engine_log_file.display().to_string()),
    );

    obj.insert(
        "args".to_string(),
        Value::Array(engine_args.into_iter().map(Value::String).collect()),
    );

    let json_val = Value::Object(obj);
    let pretty = serde_json::to_string_pretty(&json_val)
        .map_err(|e| format!("JSON yapılandırması üretilemedi: {e}"))?;

    let target_dir = sibling_cfg_dir
        .filter(|d| d.is_dir())
        .unwrap_or_else(AppConfig::generated_configs_dir);

    let out_file = if target_dir == AppConfig::generated_configs_dir() {
        target_dir.join(format!("strata-{safe_id}.json"))
    } else {
        target_dir.join(format!("strata-conductor-{safe_id}.json"))
    };

    if materialize_files {
        let _ = fs::create_dir_all(AppConfig::generated_configs_dir());
        let _ = fs::write(&engine_log_file, "");
        if profile.engine != EngineKind::PolyStrata || !profile.polystrata.warm_start {
            // Eski warm_start önbellek dosyası varsa açılışta 9.010 tokenlik sahte istem okumasını önlemek için temizle
            let warm1 = PathBuf::from(format!("{}.warm-start", out_file.display()));
            let warm2 = out_file.with_extension("warm-start");
            let _ = fs::remove_file(warm1);
            let _ = fs::remove_file(warm2);
        }
        let _ = fs::create_dir_all(&target_dir);
        if fs::write(&out_file, &pretty).is_err() {
            let fallback_dir = AppConfig::generated_configs_dir();
            fs::create_dir_all(&fallback_dir)
                .map_err(|e| format!("JSON yapılandırma dizini oluşturulamadı: {e}"))?;
            let fallback_file = fallback_dir.join(format!("strata-{safe_id}.json"));
            fs::write(&fallback_file, &pretty)
                .map_err(|e| format!("JSON yapılandırma dosyası yazılamadı: {e}"))?;
            return Ok((fallback_file, pretty, engine_log_file));
        }
    }

    Ok((out_file, pretty, engine_log_file))
}

fn resolve_existing_json(raw: &str, install_roots: &[PathBuf]) -> PathBuf {
    let p = expand_tilde(raw);
    if p.is_file() {
        return p;
    }
    for root in install_roots {
        let cand = root.join(raw);
        if cand.is_file() {
            return cand;
        }
    }
    p
}

fn find_matching_template_json(
    family: &str,
    install_roots: &[PathBuf],
) -> (Option<PathBuf>, Option<PathBuf>) {
    let fam_lower = family.to_ascii_lowercase();
    let mut any_dir: Option<PathBuf> = None;

    for root in install_roots {
        for sub in [
            root.clone(),
            root.join("terminal"),
            root.join("launch"),
            root.join("sycl/serve"),
            root.join("engine/sycl/serve"),
        ] {
            let Ok(entries) = fs::read_dir(&sub) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if fname.starts_with("strata-")
                    && !fname.starts_with("strata-conductor-")
                    && fname.ends_with(".json")
                    && !fname.ends_with(".shared-settings.json")
                {
                    if any_dir.is_none() {
                        any_dir = p.parent().map(|d| d.to_path_buf());
                    }
                    if !fam_lower.is_empty() && fname.to_ascii_lowercase().contains(&fam_lower) {
                        let parent = p.parent().map(|d| d.to_path_buf());
                        return (Some(p), parent);
                    }
                }
            }
        }
    }
    (None, any_dir)
}


fn find_exe_in_strata_roots(roots: &[PathBuf], names: &[&str]) -> Option<PathBuf> {
    let subdirs = [
        "",
        "build",
        "build-sycl",
        "build-sycl-aot",
        "engine/src/inkling2/build",
        "engine/src/inkling2/build-sycl",
        "engine/src/inkling2/sycl/build",
        "engine/sycl/build",
        "sycl/build",
        "terminal/engine",
        "sycl/serve",
        "engine/sycl/serve",
    ];
    for name in names {
        for root in roots {
            for sub in subdirs {
                let cand = if sub.is_empty() {
                    root.join(name)
                } else {
                    root.join(sub).join(name)
                };
                if is_valid_strata_engine_exe(&cand) {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn detect_engine_exe_for_json(
    engine: EngineKind,
    family: &str,
    is_gguf_model: bool,
    prefer_sycl: bool,
    server_program: &str,
    settings: &GlobalSettings,
    install_roots: &[PathBuf],
) -> String {
    let fam = family.to_ascii_lowercase();

    let mut bin_dirs = Vec::new();
    if let Some(sp_parent) = Path::new(server_program).parent() {
        if !sp_parent.as_os_str().is_empty() {
            bin_dirs.push(sp_parent.to_path_buf());
        }
    }
    if let Some(home) = dirs::home_dir() {
        bin_dirs.push(home.join(".local/bin"));
        bin_dirs.push(home.join("bin"));
    }
    for d in settings
        .extra_bin_dirs
        .split([',', ':', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        bin_dirs.push(expand_tilde(d));
    }

    // 0. Eğer profil motoru doğrudan `Strata` (`Niko1221/Strata`) ise önce Strata'nın kendi yerel şekil motorlarını ara!
    // (`strata-inkling` SYCL üzerinde hem .strata hem .gguf Inkling 2 Mini modellerini poly::count_picks hatası olmadan çalıştırır!)
    if engine == EngineKind::Strata {
        let native_names: &[&str] = if fam == "inkling" {
            if prefer_sycl {
                &["strata-inkling-sycl", "strata-inkling"]
            } else {
                &["strata-inkling", "strata-inkling-sycl"]
            }
        } else if fam == "hy4" {
            if prefer_sycl {
                &["strata-hy4-sycl", "strata-hy4"]
            } else {
                &["strata-hy4", "strata-hy4-sycl"]
            }
        } else if !is_gguf_model {
            if prefer_sycl {
                &["strata-sycl", "strata-sycl.sh"]
            } else {
                &["strata-sycl"]
            }
        } else {
            &[]
        };

        for name in native_names {
            for dir in &bin_dirs {
                let full = dir.join(name);
                if is_valid_strata_engine_exe(&full) {
                    return full.display().to_string();
                }
            }
        }
        if !native_names.is_empty() {
            if let Some(found) = find_exe_in_strata_roots(install_roots, native_names) {
                return found.display().to_string();
            }
        }
    }

    let is_poly_only_arch = matches!(
        fam.as_str(),
        "qwen36"
            | "tiel"
            | "gemma4"
            | "lfm25"
            | "flint"
            | "clover"
            | "minicpmv"
            | "kolibri"
            | "groot"
            | "inkling"
            | "glm"
            | "deepseek"
    );

    let prefer_poly_engine = is_gguf_model || is_poly_only_arch || engine == EngineKind::PolyStrata;

    let candidates: &[&str] = match (prefer_poly_engine, prefer_sycl) {
        (true, true) => &["strata-poly-sycl", "strata-poly"],
        (true, false) => &["strata-poly", "strata-poly-sycl"],
        (false, true) => &["strata-sycl", "strata-poly-sycl", "strata-poly"],
        (false, false) => &["strata-poly", "strata-sycl", "strata-poly-sycl"],
    };

    for name in candidates {
        for dir in &bin_dirs {
            let full = dir.join(name);
            if is_valid_strata_engine_exe(&full) {
                return full.display().to_string();
            }
        }
    }

    // 2. Keşfedilen kurulum dizinleri içinde ara
    let rel_candidates: &[&str] = if prefer_poly_engine {
        &[
            "strata-poly-sycl",
            "strata-poly",
            "bin/strata-poly-sycl",
            "bin/strata-poly",
            "terminal/engine-poly/strata-poly",
            "engine-poly/strata-poly",
            "build-poly/strata-poly",
            "build-sycl-aot/strata-poly",
            "build/strata-poly",
        ]
    } else {
        &[
            "sycl/serve/strata-sycl.sh",
            "engine/sycl/serve/strata-sycl.sh",
            "terminal/engine/strata",
            "build-sycl-aot/strata",
            "build/strata",
            "terminal/engine-poly/strata-poly",
            "engine-poly/strata-poly",
            "build/strata-poly",
        ]
    };

    for root in install_roots {
        for rel in rel_candidates {
            let full = root.join(rel);
            if is_valid_strata_engine_exe(&full) {
                return full.display().to_string();
            }
        }
        if prefer_poly_engine {
            if let Ok(entries) = fs::read_dir(root) {
                for entry in entries.flatten() {
                    let sub = entry.path();
                    if sub.is_dir() {
                        for bin_name in ["strata-poly-sycl", "strata-poly"] {
                            let full = sub.join(bin_name);
                            if is_valid_strata_engine_exe(&full) {
                                return full.display().to_string();
                            }
                            let full_bin = sub.join("bin").join(bin_name);
                            if is_valid_strata_engine_exe(&full_bin) {
                                return full_bin.display().to_string();
                            }
                        }
                    }
                }
            }
        }
    }

    candidates[0].to_string()
}

fn is_valid_strata_tokenizer_dir(dir: &Path) -> bool {
    dir.join("vocab.json").is_file()
}

/// Seçilen model için geçerli bir Strata tokenizer klasörü (`vocab.json`, `merges.txt`, `token_type.json`)
/// arar; eğer kullanıcı ham bir Hugging Face `.gguf` dosyası seçtiyse ve henüz `packs/<model>/tokenizer`
/// üretilmemişse, sunucu başlatılırken (`materialize_files == true`) `tools/strata_tokenizer.py` ile
/// GGUF içinden otomatik olarak çıkarır!
fn resolve_or_extract_strata_tokenizer(
    family: &str,
    local_gguf_raw: &str,
    server_program: &str,
    install_roots: &[PathBuf],
    settings: &GlobalSettings,
    materialize_files: bool,
    notes: &mut Vec<String>,
) -> Option<PathBuf> {
    let gguf_expanded = if local_gguf_raw.trim().is_empty() {
        None
    } else {
        Some(expand_tilde(local_gguf_raw))
    };

    let model_stem_opt = gguf_expanded
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .map(ToString::to_string);

    let safe_stem: Option<String> = model_stem_opt.as_ref().map(|stem| {
        stem.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    });

    // 1. Daha önce bu GGUF için ürettiğimiz önbellek tokenizer klasörü varsa hemen kullan
    if let Some(ref s_stem) = safe_stem {
        let cached_pack = AppConfig::generated_configs_dir().join("packs").join(s_stem);
        let cached_tok = cached_pack.join("tokenizer");
        if is_valid_strata_tokenizer_dir(&cached_tok) {
            return Some(cached_tok);
        }
        if is_valid_strata_tokenizer_dir(&cached_pack) {
            return Some(cached_pack);
        }
    }

    // 2. GGUF dosyasının yanında zaten Strata biçimli vocab.json varsa kullan
    if let Some(ref gp) = gguf_expanded {
        if let Some(parent) = gp.parent() {
            if is_valid_strata_tokenizer_dir(parent) {
                return Some(parent.to_path_buf());
            }
            if is_valid_strata_tokenizer_dir(&parent.join("tokenizer")) {
                return Some(parent.join("tokenizer"));
            }
        }
    }

    // 3. Kurulum ve veri dizinlerindeki `packs/*/tokenizer` ve `tokenizers/*` klasörlerini tara
    let mut search_roots = install_roots.to_vec();
    if let Some(home) = dirs::home_dir() {
        for extra in [
            "PolyStrata-data",
            "Strata-data",
            ".local/share/polystrata",
            ".local/share/strata",
            "PolyStrata",
            "Strata",
        ] {
            let p = home.join(extra);
            if p.is_dir() && !search_roots.contains(&p) {
                search_roots.push(p);
            }
        }
    }

    let stem_lower = model_stem_opt
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let fam_lower = family.trim().to_ascii_lowercase();
    let mut family_match: Option<PathBuf> = None;

    for root in &search_roots {
        // 3a. packs/<pack_name>/tokenizer
        for packs_dir in [root.join("packs"), root.join("terminal/packs")] {
            let Ok(entries) = fs::read_dir(&packs_dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let pack_p = entry.path();
                let tok_p = if is_valid_strata_tokenizer_dir(&pack_p.join("tokenizer")) {
                    pack_p.join("tokenizer")
                } else if is_valid_strata_tokenizer_dir(&pack_p) {
                    pack_p.clone()
                } else {
                    continue;
                };
                let pname = pack_p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !stem_lower.is_empty() && (stem_lower.contains(&pname) || pname.contains(&stem_lower)) {
                    return Some(tok_p);
                }
                if family_match.is_none() && !fam_lower.is_empty() && pname.contains(&fam_lower) {
                    family_match = Some(tok_p);
                }
            }
        }

        // 3b. tokenizers/<family>
        for tok_base in [
            root.join("tokenizers"),
            root.join("terminal/tokenizers"),
            root.join("data/tokenizers"),
            root.join("terminal/data/tokenizers"),
        ] {
            let Ok(entries) = fs::read_dir(&tok_base) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                let cand = if is_valid_strata_tokenizer_dir(&p) {
                    p.clone()
                } else if is_valid_strata_tokenizer_dir(&p.join("tokenizer")) {
                    p.join("tokenizer")
                } else {
                    continue;
                };
                let tname = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !stem_lower.is_empty() && stem_lower.contains(&tname) {
                    return Some(cand);
                }
                if family_match.is_none() && !fam_lower.is_empty() && tname.contains(&fam_lower) {
                    family_match = Some(cand);
                }
            }
        }
    }

    // 4. Seçilen dosya `.gguf` ise GGUF içinden doğrudan `strata_tokenizer.py` ile çıkar
    if let (Some(gp), Some(s_stem)) = (&gguf_expanded, &safe_stem) {
        let is_gguf = gp
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false);

        if is_gguf {
            let out_pack_dir = AppConfig::generated_configs_dir().join("packs").join(s_stem);
            let expected_tok_dir = out_pack_dir.join("tokenizer");

            if !materialize_files {
                if let Some(existing_fam) = family_match {
                    return Some(existing_fam);
                }
                return Some(expected_tok_dir);
            }

            if extract_strata_tokenizer_via_host(
                server_program,
                gp,
                &out_pack_dir,
                &search_roots,
                settings,
            ) {
                if is_valid_strata_tokenizer_dir(&expected_tok_dir) {
                    notes.push(format!(
                        "GGUF içinden Strata tokenizer çıkarıldı: {}",
                        expected_tok_dir.display()
                    ));
                    return Some(expected_tok_dir);
                }
                if is_valid_strata_tokenizer_dir(&out_pack_dir) {
                    notes.push(format!(
                        "GGUF içinden Strata tokenizer çıkarıldı: {}",
                        out_pack_dir.display()
                    ));
                    return Some(out_pack_dir);
                }
            }
        }
    }

    family_match
}

/// Ana makinedeki (Flatpak içindeyse `flatpak-spawn --host` üzerinden) `tools/strata_tokenizer.py`
/// aracını bularak seçilen `.gguf` dosyasından `vocab.json`, `merges.txt` ve `chat_template.jinja` üretir.
fn extract_strata_tokenizer_via_host(
    server_program: &str,
    gguf_path: &Path,
    out_pack_dir: &Path,
    search_roots: &[PathBuf],
    settings: &GlobalSettings,
) -> bool {
    const EXTRACT_SH: &str = r#"
SRV="$1"
GGUF="$2"
OUT_DIR="$3"
shift 3

if command -v "$SRV" >/dev/null 2>&1; then
  SRV_PATH=$(command -v "$SRV")
else
  SRV_PATH="$SRV"
fi
REAL_SRV=$(readlink -f "$SRV_PATH" 2>/dev/null || printf '%s' "$SRV_PATH")

WRAP_PY=""
WRAP_SRV_PY=""
if [ -f "$REAL_SRV" ]; then
  WRAP_PY=$(grep -Eo '/[^ "'"'"';=]+/bin/python[0-9.]*' "$REAL_SRV" 2>/dev/null | head -n 1)
  WRAP_SRV_PY=$(grep -Eo '/[^ "'"'"';=]+/server(_intel)?\.py' "$REAL_SRV" 2>/dev/null | head -n 1)
fi

TOK_SCRIPT=""
check_root() {
  [ -n "$1" ] && [ -d "$1" ] || return 1
  for rel in     "tools/strata_tokenizer.py"     "terminal/tools/strata_tokenizer.py"     "../tools/strata_tokenizer.py"     "../terminal/tools/strata_tokenizer.py"     "../../tools/strata_tokenizer.py"     "../../terminal/tools/strata_tokenizer.py"     "../../../tools/strata_tokenizer.py"     "../../../terminal/tools/strata_tokenizer.py"
  do
    if [ -f "$1/$rel" ]; then
      TOK_SCRIPT=$(readlink -f "$1/$rel" 2>/dev/null || printf '%s' "$1/$rel")
      return 0
    fi
  done
  return 1
}

check_root "$(dirname "$REAL_SRV")" || true
if [ -z "$TOK_SCRIPT" ] && [ -n "$WRAP_SRV_PY" ]; then
  check_root "$(dirname "$WRAP_SRV_PY")" || true
fi
if [ -z "$TOK_SCRIPT" ] && [ -n "$WRAP_PY" ]; then
  check_root "$(dirname "$WRAP_PY")/../.." || true
fi
for extra_root in "$@"   "$HOME/.local/share/polystrata"   "$HOME/.local/share/strata"   "$HOME/PolyStrata"   "$HOME/Strata"   "/opt/polystrata"   "/opt/strata"   "/usr/share/polystrata"   "/usr/share/strata"   "/usr/local/share/polystrata"   "/usr/local/share/strata"
do
  [ -n "$TOK_SCRIPT" ] && break
  check_root "$extra_root" || true
done

[ -n "$TOK_SCRIPT" ] || exit 2

TOK_DIR=$(dirname "$TOK_SCRIPT")
PY_BIN=""
for cand_py in   "$WRAP_PY"   "$TOK_DIR/../.venv/bin/python"   "$TOK_DIR/../../.venv/bin/python"   "$TOK_DIR/../../terminal/.venv/bin/python"   "$HOME/.local/share/polystrata/terminal/.venv/bin/python"   "$HOME/.local/share/polystrata/.venv/bin/python"   "$HOME/.local/share/strata/terminal/.venv/bin/python"   "$HOME/.local/share/strata/.venv/bin/python"   "$(command -v python3 2>/dev/null)"
do
  if [ -n "$cand_py" ] && [ -x "$cand_py" ]; then
    PY_BIN="$cand_py"
    break
  fi
done

[ -n "$PY_BIN" ] || exit 3
mkdir -p "$OUT_DIR"
exec "$PY_BIN" "$TOK_SCRIPT" --gguf "$GGUF" --out "$OUT_DIR"
"#;

    let _ = fs::create_dir_all(out_pack_dir);
    let mut env_pairs = Vec::new();
    if let Some(aug_path) = augmented_path_env(settings) {
        env_pairs.push(("PATH".to_string(), aug_path));
    }

    let mut cmd = host_aware_command("sh", settings.flatpak_host_spawn, &env_pairs, None);
    cmd.arg("-c")
        .arg(EXTRACT_SH)
        .arg("sh")
        .arg(server_program)
        .arg(gguf_path.display().to_string())
        .arg(out_pack_dir.display().to_string());
    for r in search_roots {
        cmd.arg(r.display().to_string());
    }

    cmd.output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn upsert_engine_flag(args: &mut Vec<String>, flag: &str, value: Option<String>) {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            args.remove(i);
            if i < args.len() && !args[i].starts_with("--") {
                args.remove(i);
            }
        } else {
            i += 1;
        }
    }
    if let Some(v) = value {
        args.push(flag.to_string());
        args.push(v);
    }
}

fn set_boolean_flag(args: &mut Vec<String>, flag: &str, enabled: bool) {
    args.retain(|a| a != flag);
    if enabled {
        args.push(flag.to_string());
    }
}

struct ManagedProcess {
    pid: u32,
    stop_flag: Arc<AtomicBool>,
    child: Arc<Mutex<Child>>,
}

#[derive(Clone)]
pub struct ProcessManager {
    processes: Arc<Mutex<HashMap<String, ManagedProcess>>>,
    tx: Sender<RuntimeEvent>,
}

impl ProcessManager {
    pub fn new(tx: Sender<RuntimeEvent>) -> Self {
        Self {
            processes: Arc::new(Mutex::new(HashMap::new())),
            tx,
        }
    }

    pub fn is_running(&self, profile_id: &str) -> bool {
        self.processes
            .lock()
            .map(|m| m.contains_key(profile_id))
            .unwrap_or(false)
    }

    pub fn start_profile(
        &self,
        profile: &ServerProfile,
        settings: &GlobalSettings,
        gpus: &[GpuDevice],
    ) -> Result<(), String> {
        if self.is_running(&profile.id) {
            return Err(format!("'{}' zaten çalışıyor.", profile.name));
        }

        let plan = build_launch_plan(profile, settings, gpus, true)?;

        let mut spawn_envs = plan.envs.clone();
        if let Some(aug_path) = augmented_path_env(settings) {
            spawn_envs.push(("PATH".to_string(), aug_path));
        }

        let mut cmd = host_aware_command(
            &plan.program,
            plan.use_flatpak_host,
            &spawn_envs,
            plan.working_dir.as_deref(),
        );
        cmd.args(&plan.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "`{}` başlatılamadı ({e}). 'Sunucu ve İkili' sekmesinden ikili dosyayı kontrol edin.",
                plan.program
            )
        })?;

        let pid = child.id();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let stop_flag = Arc::new(AtomicBool::new(false));
        let child_arc = Arc::new(Mutex::new(child));

        if let Ok(mut map) = self.processes.lock() {
            map.insert(
                profile.id.clone(),
                ManagedProcess {
                    pid,
                    stop_flag: stop_flag.clone(),
                    child: child_arc.clone(),
                },
            );
        }

        let _ = self.tx.send_blocking(RuntimeEvent::LogLine {
            profile_id: profile.id.clone(),
            line: format!(
                "▶ Başlatıldı (PID {pid}): {}\n",
                plan.format_shell_preview(true)
            ),
        });
        if let Some((cfg_p, _)) = &plan.json_config_preview {
            let _ = self.tx.send_blocking(RuntimeEvent::LogLine {
                profile_id: profile.id.clone(),
                line: format!("ℹ JSON çalışma yapılandırması: {}\n", cfg_p.display()),
            });
        }
        for note in &plan.notes {
            let _ = self.tx.send_blocking(RuntimeEvent::LogLine {
                profile_id: profile.id.clone(),
                line: format!("⚠ {note}\n"),
            });
        }
        let _ = self.tx.send_blocking(RuntimeEvent::StatusChanged {
            profile_id: profile.id.clone(),
            status: ServerStatus::Starting,
            pid: Some(pid),
        });

        if let Some(out) = stdout {
            let tx_out = self.tx.clone();
            let id_out = profile.id.clone();
            thread::spawn(move || {
                let reader = BufReader::new(out);
                for line in reader.lines().map_while(Result::ok) {
                    let _ = tx_out.send_blocking(RuntimeEvent::LogLine {
                        profile_id: id_out.clone(),
                        line: format!("{line}\n"),
                    });
                }
            });
        }

        if let Some(err) = stderr {
            let tx_err = self.tx.clone();
            let id_err = profile.id.clone();
            thread::spawn(move || {
                let reader = BufReader::new(err);
                for line in reader.lines().map_while(Result::ok) {
                    let _ = tx_err.send_blocking(RuntimeEvent::LogLine {
                        profile_id: id_err.clone(),
                        line: format!("{line}\n"),
                    });
                }
            });
        }

        if let Some(elog_path) = plan.engine_log_path.clone() {
            let tx_elog = self.tx.clone();
            let id_elog = profile.id.clone();
            let stop_elog = stop_flag.clone();
            thread::spawn(move || {
                let mut offset: u64 = 0;
                let mut carry = String::new();
                loop {
                    if let Ok(mut f) = fs::File::open(&elog_path) {
                        if let Ok(meta) = f.metadata() {
                            if meta.len() < offset {
                                offset = 0;
                                carry.clear();
                            }
                            if meta.len() > offset && f.seek(SeekFrom::Start(offset)).is_ok() {
                                let mut buf = Vec::new();
                                if let Ok(n) = f.read_to_end(&mut buf) {
                                    if n > 0 {
                                        offset += n as u64;
                                        carry.push_str(&String::from_utf8_lossy(&buf));
                                        while let Some(nl_pos) = carry.find('\n') {
                                            let line = carry[..nl_pos]
                                                .trim_end_matches('\r')
                                                .to_string();
                                            carry.drain(..=nl_pos);
                                            if !line.trim().is_empty() {
                                                let _ = tx_elog.send_blocking(
                                                    RuntimeEvent::LogLine {
                                                        profile_id: id_elog.clone(),
                                                        line: format!("[motor] {line}\n"),
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if stop_elog.load(Ordering::Relaxed) {
                        if !carry.trim().is_empty() {
                            let _ = tx_elog.send_blocking(RuntimeEvent::LogLine {
                                profile_id: id_elog,
                                line: format!("[motor] {}\n", carry.trim()),
                            });
                        }
                        break;
                    }
                    thread::sleep(Duration::from_millis(350));
                }
            });
        }

        let tx_mon = self.tx.clone();
        let procs_mon = self.processes.clone();
        let id_mon = profile.id.clone();
        let host_mon = connect_host_for(&profile.host);
        let port_mon = profile.port;
        let key_mon = profile.api_key.clone();
        let stop_mon = stop_flag.clone();

        thread::spawn(move || {
            let agent = ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_millis(800))
                .timeout_read(Duration::from_millis(1500))
                .build();

            let mut last_ready = false;
            let mut tick: u32 = 0;

            loop {
                let exited = child_arc
                    .lock()
                    .ok()
                    .and_then(|mut c| c.try_wait().ok().flatten());

                if let Some(status) = exited {
                    if let Ok(mut map) = procs_mon.lock() {
                        map.remove(&id_mon);
                    }
                    let was_stopped = stop_mon.swap(true, Ordering::Relaxed);
                    let final_state = if was_stopped || status.success() {
                        ServerStatus::Stopped
                    } else {
                        ServerStatus::Error(format!("Çıkış kodu: {status}"))
                    };
                    let _ = tx_mon.send_blocking(RuntimeEvent::LogLine {
                        profile_id: id_mon.clone(),
                        line: format!("■ Süreç sonlandı ({status}).\n"),
                    });
                    let _ = tx_mon.send_blocking(RuntimeEvent::StatusChanged {
                        profile_id: id_mon.clone(),
                        status: final_state,
                        pid: None,
                    });
                    let _ = tx_mon.send_blocking(RuntimeEvent::ModelsUpdated {
                        profile_id: id_mon,
                        models: Vec::new(),
                    });
                    break;
                }

                if tick % 5 == 0 && !stop_mon.load(Ordering::Relaxed) {
                    let health_url = format!("http://{host_mon}:{port_mon}/health");
                    let is_ok = match agent.get(&health_url).call() {
                        Ok(resp) => resp.status() == 200,
                        Err(_) => false,
                    };

                    if is_ok && !last_ready {
                        last_ready = true;
                        let _ = tx_mon.send_blocking(RuntimeEvent::StatusChanged {
                            profile_id: id_mon.clone(),
                            status: ServerStatus::Running,
                            pid: Some(pid),
                        });
                    } else if !is_ok && last_ready {
                        last_ready = false;
                        let _ = tx_mon.send_blocking(RuntimeEvent::StatusChanged {
                            profile_id: id_mon.clone(),
                            status: ServerStatus::Starting,
                            pid: Some(pid),
                        });
                    }

                    if is_ok && tick % 15 == 0 {
                        if let Some(models) =
                            fetch_server_models(&agent, &host_mon, port_mon, &key_mon)
                        {
                            let _ = tx_mon.send_blocking(RuntimeEvent::ModelsUpdated {
                                profile_id: id_mon.clone(),
                                models,
                            });
                        }
                    }
                }

                tick = tick.wrapping_add(1);
                thread::sleep(Duration::from_millis(400));
            }
        });

        Ok(())
    }

    pub fn stop_profile(&self, profile_id: &str, force: bool) {
        let entry = self.processes.lock().ok().and_then(|m| {
            m.get(profile_id)
                .map(|p| (p.pid, p.stop_flag.clone(), p.child.clone()))
        });

        let Some((pid, stop_flag, child_arc)) = entry else {
            return;
        };

        stop_flag.store(true, Ordering::Relaxed);
        let pgid = -(pid as i32);

        if force {
            unsafe {
                libc::kill(pgid, libc::SIGKILL);
            }
            return;
        }

        let tx = self.tx.clone();
        let id = profile_id.to_string();
        thread::spawn(move || {
            let _ = tx.send_blocking(RuntimeEvent::LogLine {
                profile_id: id.clone(),
                line: format!("⏹ SIGTERM gönderiliyor (PGID {pid})…\n"),
            });
            unsafe {
                libc::kill(pgid, libc::SIGTERM);
            }

            for _ in 0..30 {
                let done = child_arc
                    .lock()
                    .ok()
                    .and_then(|mut c| c.try_wait().ok().flatten())
                    .is_some();
                if done {
                    return;
                }
                thread::sleep(Duration::from_millis(200));
            }

            let _ = tx.send_blocking(RuntimeEvent::LogLine {
                profile_id: id,
                line: format!("⚠ Süreç zaman aşımına uğradı, SIGKILL uygulanıyor (PGID {pid}).\n"),
            });
            unsafe {
                libc::kill(pgid, libc::SIGKILL);
            }
        });
    }

    pub fn stop_all(&self) {
        let ids: Vec<String> = self
            .processes
            .lock()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        for id in ids {
            self.stop_profile(&id, false);
        }
    }
}

pub fn connect_host_for(bind_host: &str) -> String {
    let h = bind_host.trim();
    if h.is_empty() || h == "0.0.0.0" || h == "::" {
        "127.0.0.1".to_string()
    } else {
        h.to_string()
    }
}

fn fetch_server_models(
    agent: &ureq::Agent,
    host: &str,
    port: u16,
    api_key: &str,
) -> Option<Vec<String>> {
    let url = format!("http://{host}:{port}/v1/models");
    let mut req = agent.get(&url);
    if !api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", api_key.trim()));
    }
    let resp = req.call().ok()?;
    let val: Value = serde_json::from_reader(resp.into_reader()).ok()?;
    let arr = val.get("data")?.as_array()?;

    let mut out = Vec::new();
    for item in arr {
        if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
            let status_suffix = item
                .get("status")
                .and_then(|s| {
                    s.as_str().map(|st| format!(" ({st})")).or_else(|| {
                        s.get("value")
                            .and_then(|v| v.as_str())
                            .map(|st| format!(" ({st})"))
                    })
                })
                .unwrap_or_default();
            out.push(format!("{id}{status_suffix}"));
        }
    }
    Some(out)
}

pub fn request_remote_model_switch(
    engine: EngineKind,
    bind_host: &str,
    port: u16,
    api_key: &str,
    model_name: &str,
) -> Result<String, String> {
    let host = connect_host_for(bind_host);
    let clean_model = model_name.split(" (").next().unwrap_or(model_name).trim();
    if clean_model.is_empty() {
        return Err("Yüklenecek model adı boş.".to_string());
    }

    let path = match engine {
        EngineKind::LlamaServer => "/models/load",
        EngineKind::PolyStrata | EngineKind::Strata => "/v1/load",
    };

    let url = format!("http://{host}:{port}{path}");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(120))
        .build();

    let mut req = agent.post(&url).set("Content-Type", "application/json");
    if !api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", api_key.trim()));
    }

    let payload = serde_json::json!({ "model": clean_model });
    req.send_string(&payload.to_string())
        .map_err(|e| format!("Model yükleme isteği başarısız ({path}): {e}"))?;

    Ok(format!("'{clean_model}' modeli belleğe yüklendi."))
}

pub fn request_remote_unload(
    engine: EngineKind,
    bind_host: &str,
    port: u16,
    api_key: &str,
    model_name: Option<&str>,
) -> Result<String, String> {
    let host = connect_host_for(bind_host);
    let path = match engine {
        EngineKind::LlamaServer => "/models/unload",
        EngineKind::PolyStrata | EngineKind::Strata => "/v1/unload",
    };

    let url = format!("http://{host}:{port}{path}");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout_read(Duration::from_secs(30))
        .build();

    let mut req = agent.post(&url).set("Content-Type", "application/json");
    if !api_key.trim().is_empty() {
        req = req.set("Authorization", &format!("Bearer {}", api_key.trim()));
    }

    let body = match model_name {
        Some(m) if !m.trim().is_empty() => {
            let clean = m.split(" (").next().unwrap_or(m).trim();
            serde_json::json!({ "model": clean })
        }
        _ => serde_json::json!({}),
    };

    req.send_string(&body.to_string())
        .map_err(|e| format!("VRAM boşaltma isteği başarısız ({path}): {e}"))?;

    Ok("Model VRAM'den boşaltıldı.".to_string())
}
