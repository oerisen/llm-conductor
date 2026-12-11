use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineKind {
    LlamaServer,
    Strata,
    PolyStrata,
}

impl Default for EngineKind {
    fn default() -> Self {
        Self::LlamaServer
    }
}

impl EngineKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::LlamaServer => "llama-server (CUDA / Vulkan / SYCL / ROCm)",
            Self::Strata => "Strata (strata / strata-server / SYCL)",
            Self::PolyStrata => "PolyStrata (polystrata / strata-poly / SYCL)",
        }
    }

    pub fn short_badge(self) -> &'static str {
        match self {
            Self::LlamaServer => "llama",
            Self::Strata => "strata",
            Self::PolyStrata => "polystrata",
        }
    }

    pub fn default_port(self) -> u16 {
        match self {
            Self::LlamaServer => 9931,
            Self::Strata => 8080,
            Self::PolyStrata => 8081,
        }
    }

    pub fn from_index(idx: u32) -> Self {
        match idx {
            1 => Self::Strata,
            2 => Self::PolyStrata,
            _ => Self::LlamaServer,
        }
    }

    pub fn to_index(self) -> u32 {
        match self {
            Self::LlamaServer => 0,
            Self::Strata => 1,
            Self::PolyStrata => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelSourceMode {
    HuggingFace,
    LocalPath,
    MultiModelRouter,
}

impl Default for ModelSourceMode {
    fn default() -> Self {
        Self::HuggingFace
    }
}

impl ModelSourceMode {
    pub fn from_index(idx: u32) -> Self {
        match idx {
            1 => Self::LocalPath,
            2 => Self::MultiModelRouter,
            _ => Self::HuggingFace,
        }
    }

    pub fn to_index(self) -> u32 {
        match self {
            Self::HuggingFace => 0,
            Self::LocalPath => 1,
            Self::MultiModelRouter => 2,
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_schema_version() -> u32 {
    3
}

fn default_neg_one() -> i32 {
    -1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterModelEntry {
    pub alias: String,
    pub source: String,
    pub draft_source: String,
    pub ctx_size: u32,
    pub gpu_layers: String,
    pub device_override: String,
}

impl Default for RouterModelEntry {
    fn default() -> Self {
        Self {
            alias: "qwen36-coder".to_string(),
            source: "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL".to_string(),
            draft_source: String::new(),
            ctx_size: 32768,
            gpu_layers: "all".to_string(),
            device_override: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaGitParams {
    pub gpu_layers: String,
    pub split_mode: String,
    pub tensor_split: String,
    pub device_override: String,
    pub fit_memory: bool,
    pub fit_ctx_enabled: bool,
    pub fit_ctx_min: u32,
    #[serde(default = "default_neg_one")]
    pub fit_target_mib: i32,
    pub flash_attn: String,
    pub kv_unified: bool,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub reasoning_format: String,
    pub reasoning_budget: i32,
    pub jinja: bool,
    pub metrics: bool,
    pub no_webui: bool,
    pub no_mmproj: bool,
    pub no_mmproj_offload: bool,
    pub no_op_offload: bool,
    pub mcp_config_path: String,
    pub builtin_tools: String,

    // Güncel llama.cpp Git Spekülatif Çözümleme ve Taslak (Draft) Model Seçenekleri
    pub spec_type: String,
    pub draft_model_path: String,
    pub draft_hf_repo: String,
    pub draft_device: String,
    pub draft_gpu_layers: String,
    pub draft_ctx_size: u32,
    pub draft_n_max: u32,
    pub draft_n_min: u32,
    pub draft_p_min: f64,
    pub draft_p_split: f64,
    pub draft_sampling: String,
    #[serde(default = "default_true")]
    pub draft_backend_sampling: bool,
    pub draft_cache_type_k: String,
    pub draft_cache_type_v: String,
    pub draft_n_cpu_moe: u32,
    pub spec_replace: String,
}

impl Default for LlamaGitParams {
    fn default() -> Self {
        Self {
            gpu_layers: "auto".to_string(),
            split_mode: "layer".to_string(),
            tensor_split: String::new(),
            device_override: String::new(),
            fit_memory: true,
            fit_ctx_enabled: false,
            fit_ctx_min: 4096,
            fit_target_mib: -1,
            flash_attn: "auto".to_string(),
            kv_unified: true,
            cache_type_k: "auto".to_string(),
            cache_type_v: "auto".to_string(),
            reasoning_format: "auto".to_string(),
            reasoning_budget: -1,
            jinja: true,
            metrics: true,
            no_webui: false,
            no_mmproj: false,
            no_mmproj_offload: false,
            no_op_offload: false,
            mcp_config_path: String::new(),
            builtin_tools: String::new(),

            spec_type: "auto".to_string(),
            draft_model_path: String::new(),
            draft_hf_repo: String::new(),
            draft_device: String::new(),
            draft_gpu_layers: "auto".to_string(),
            draft_ctx_size: 0,
            draft_n_max: 0,
            draft_n_min: 0,
            draft_p_min: 0.0,
            draft_p_split: 0.0,
            draft_sampling: "greedy".to_string(),
            draft_backend_sampling: true,
            draft_cache_type_k: "auto".to_string(),
            draft_cache_type_v: "auto".to_string(),
            draft_n_cpu_moe: 0,
            spec_replace: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StrataGitParams {
    pub launch_style: String,
    pub family: String,
    pub model_tag: String,
    pub config_json_path: String,
    /// JSON üretilirken kullanılacak motor ikilisi (boşsa ~/.local/bin/strata-sycl veya strata otomatik seçilir)
    pub engine_exe_override: String,
    /// İsteğe bağlı --tokenizer klasörü
    pub tokenizer_path: String,
    pub custom_label: String,
    pub gpu_roles: String,
    pub kv_format: String,
    pub drafting: String,
    pub mtp: bool,
    pub vision: String,
    pub tune: String,
    pub access: String,
    pub ram_keep_gib: u32,
    pub shared_expert_arena: String,
    pub restart_existing: bool,
}

impl Default for StrataGitParams {
    fn default() -> Self {
        Self {
            launch_style: "auto".to_string(),
            family: "qwen4".to_string(),
            model_tag: "UD-Q4_K_XL".to_string(),
            config_json_path: String::new(),
            engine_exe_override: String::new(),
            tokenizer_path: String::new(),
            custom_label: String::new(),
            gpu_roles: String::new(),
            kv_format: "int8".to_string(),
            drafting: "auto".to_string(),
            mtp: true,
            vision: "on".to_string(),
            tune: "skip".to_string(),
            access: "local".to_string(),
            ram_keep_gib: 0,
            shared_expert_arena: String::new(),
            restart_existing: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PolyStrataGitParams {
    pub launch_mode: String,
    pub family: String,
    pub model_tag: String,
    pub config_json_path: String,
    /// JSON üretilirken kullanılacak motor ikilisi (boşsa ~/.local/bin/strata-poly-sycl veya strata-poly otomatik seçilir)
    pub engine_exe_override: String,
    /// İsteğe bağlı --tokenizer klasörü
    pub tokenizer_path: String,
    pub backend: String,
    pub switch_on_request: bool,
    pub vram_reserve_mib: u32,
    pub ram_experts_mib: i32,
    pub lock_experts: bool,
    pub ram_keep_gib: u32,
    pub kv_format: String,
    pub kv_streaming: String,
    #[serde(default = "default_true")]
    pub kv_whole: bool,
    pub kv_grow: bool,
    pub vram_elastic: bool,
    pub warm_start: bool,
    pub lazy_load: bool,
    pub min_free_vram_mib: u32,
    pub api_monitor: bool,
    pub pinned_session_file: String,
    pub layer_split: String,
    pub loopcd_hidden: f64,
    pub loop_passes: u32,
    pub loop_adapter_path: String,
    pub basinkv: bool,
    pub no_graphs: bool,
    pub no_draft: bool,
    pub prompt_batch: u32,
    #[serde(default = "default_neg_one")]
    pub expert_swaps: i32,
    pub cpu_share: String,
    #[serde(default = "default_neg_one")]
    pub stage_ahead: i32,
}

impl Default for PolyStrataGitParams {
    fn default() -> Self {
        Self {
            launch_mode: "auto".to_string(),
            family: "qwen36".to_string(),
            model_tag: "UD-Q4_K_XL".to_string(),
            config_json_path: String::new(),
            engine_exe_override: String::new(),
            tokenizer_path: String::new(),
            backend: "auto".to_string(),
            switch_on_request: true,
            vram_reserve_mib: 2048,
            ram_experts_mib: 0,
            lock_experts: false,
            ram_keep_gib: 0,
            kv_format: "auto".to_string(),
            kv_streaming: "auto".to_string(),
            kv_whole: true,
            kv_grow: false,
            vram_elastic: false,
            warm_start: false,
            lazy_load: false,
            min_free_vram_mib: 0,
            api_monitor: true,
            pinned_session_file: String::new(),
            layer_split: String::new(),
            loopcd_hidden: 0.0,
            loop_passes: 0,
            loop_adapter_path: String::new(),
            basinkv: false,
            no_graphs: false,
            no_draft: false,
            prompt_batch: 0,
            expert_swaps: -1,
            cpu_share: String::new(),
            stage_ahead: -1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerProfile {
    pub id: String,
    pub name: String,
    pub engine: EngineKind,
    pub batch_selected: bool,
    pub host: String,
    pub port: u16,
    pub api_key: String,
    pub binary_override: String,
    pub working_dir_override: String,

    pub source_mode: ModelSourceMode,
    pub hf_repo: String,
    pub local_model_path: String,
    pub models_dir: String,
    pub models_max: u32,
    pub models_memory_margin_mib: u32,
    pub sleep_idle_seconds: i32,
    pub router_models: Vec<RouterModelEntry>,

    pub selected_gpus: Vec<usize>,
    pub isolate_gpu_env: bool,
    pub sycl_env_auto: bool,
    pub ctx_size: u32,
    pub parallel_slots: i32,

    pub llama: LlamaGitParams,
    pub strata: StrataGitParams,
    pub polystrata: PolyStrataGitParams,

    pub extra_args: String,
    pub extra_env: String,
}

impl Default for ServerProfile {
    fn default() -> Self {
        Self {
            id: "llama-router-main".to_string(),
            name: "Llama Sunucu (Çoklu / HF)".to_string(),
            engine: EngineKind::LlamaServer,
            batch_selected: true,
            host: "127.0.0.1".to_string(),
            port: 9931,
            api_key: String::new(),
            binary_override: String::new(),
            working_dir_override: String::new(),
            source_mode: ModelSourceMode::LocalPath,
            hf_repo: "ggml-org/Qwen3.8-27B-GGUF:Q4_K_M".to_string(),
            local_model_path: String::new(),
            models_dir: String::new(),
            models_max: 2,
            models_memory_margin_mib: 1024,
            sleep_idle_seconds: 600,
            router_models: Vec::new(),
            selected_gpus: vec![0],
            isolate_gpu_env: false,
            sycl_env_auto: true,
            ctx_size: 32768,
            parallel_slots: -1,
            llama: LlamaGitParams::default(),
            strata: StrataGitParams::default(),
            polystrata: PolyStrataGitParams::default(),
            extra_args: String::new(),
            extra_env: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalSettings {
    pub hf_token: String,
    pub hf_endpoint: String,
    pub hf_home: String,
    pub llama_cache: String,
    pub offline_mode: bool,
    pub llama_server_bin: String,
    pub strata_bin: String,
    pub strata_dir: String,
    pub polystrata_bin: String,
    pub polystrata_dir: String,
    pub extra_bin_dirs: String,
    pub extra_model_dirs: String,
    pub flatpak_host_spawn: bool,
    pub ui_language: String,
    pub first_run_shown: bool,
}

impl Default for GlobalSettings {
    fn default() -> Self {
        let default_poly_dir = dirs::home_dir()
            .map(|h| h.join("PolyStrata").display().to_string())
            .unwrap_or_else(|| "~/PolyStrata".to_string());
        let default_bin_dirs = dirs::home_dir()
            .map(|h| {
                format!(
                    "{}, {}",
                    h.join(".local/bin").display(),
                    h.join("bin").display()
                )
            })
            .unwrap_or_else(|| "~/.local/bin, ~/bin".to_string());
        Self {
            hf_token: String::new(),
            hf_endpoint: "https://huggingface.co".to_string(),
            hf_home: String::new(),
            llama_cache: String::new(),
            offline_mode: false,
            llama_server_bin: "llama-server".to_string(),
            strata_bin: "strata-server".to_string(),
            strata_dir: String::new(),
            polystrata_bin: "polystrata-server".to_string(),
            polystrata_dir: default_poly_dir,
            extra_bin_dirs: default_bin_dirs,
            extra_model_dirs: String::new(),
            flatpak_host_spawn: true,
            ui_language: "auto".to_string(),
            first_run_shown: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub settings: GlobalSettings,
    pub profiles: Vec<ServerProfile>,
}

impl Default for AppConfig {
    fn default() -> Self {
        let llama_profile = ServerProfile::default();

        let strata_profile = ServerProfile {
            id: "strata-main".to_string(),
            name: "Strata Sunucusu".to_string(),
            engine: EngineKind::Strata,
            batch_selected: false,
            host: "127.0.0.1".to_string(),
            port: 8080,
            source_mode: ModelSourceMode::LocalPath,
            hf_repo: "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL".to_string(),
            selected_gpus: vec![0],
            ctx_size: 32768,
            parallel_slots: 1,
            ..ServerProfile::default()
        };

        let polystrata_profile = ServerProfile {
            id: "polystrata-main".to_string(),
            name: "PolyStrata MoE Sunucusu".to_string(),
            engine: EngineKind::PolyStrata,
            batch_selected: true,
            host: "127.0.0.1".to_string(),
            port: 8081,
            source_mode: ModelSourceMode::LocalPath,
            hf_repo: "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL".to_string(),
            selected_gpus: vec![0],
            ctx_size: 32768,
            parallel_slots: 1,
            ..ServerProfile::default()
        };

        Self {
            schema_version: 3,
            settings: GlobalSettings::default(),
            profiles: vec![llama_profile, strata_profile, polystrata_profile],
        }
    }
}

impl AppConfig {
    /// Flatpak içinde çalışırken de ana makinedeki `server_intel.py` / `server.py` sürecinin
    /// ürettiğimiz JSON ve INI dosyalarına aynı yoldan erişebilmesi için `~/.config/llm-conductor` tercih edilir.
    pub fn config_dir() -> PathBuf {
        if let Some(home) = dirs::home_dir() {
            let host_cfg = home.join(".config/llm-conductor");
            if fs::create_dir_all(&host_cfg).is_ok() {
                return host_cfg;
            }
        }
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("llm-conductor")
    }

    pub fn config_file() -> PathBuf {
        Self::config_dir().join("config.json")
    }

    pub fn presets_dir() -> PathBuf {
        Self::config_dir().join("presets")
    }

    pub fn generated_configs_dir() -> PathBuf {
        Self::config_dir().join("generated-configs")
    }

    pub fn load() -> Self {
        let path = Self::config_file();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(mut parsed) = serde_json::from_str::<Self>(&raw) {
                if parsed.profiles.is_empty() {
                    parsed.profiles.push(ServerProfile::default());
                }
                return parsed;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<(), String> {
        let dir = Self::config_dir();
        fs::create_dir_all(&dir).map_err(|e| format!("Yapılandırma dizini oluşturulamadı: {e}"))?;
        let data = serde_json::to_string_pretty(self)
            .map_err(|e| format!("JSON serileştirme hatası: {e}"))?;
        fs::write(Self::config_file(), data)
            .map_err(|e| format!("Yapılandırma dosyası yazılamadı: {e}"))
    }
}

pub fn expand_tilde(path_str: &str) -> PathBuf {
    let trimmed = path_str.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    } else if trimmed == "~" {
        if let Some(home) = dirs::home_dir() {
            return home;
        }
    }
    PathBuf::from(trimmed)
}

pub fn write_llama_router_preset_ini(profile: &ServerProfile) -> Result<PathBuf, String> {
    let dir = AppConfig::presets_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Preset dizini oluşturulamadı: {e}"))?;
    let safe_id: String = profile
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let ini_path = dir.join(format!("{safe_id}.ini"));

    let mut out = String::new();
    out.push_str("[*]\n");
    if profile.ctx_size > 0 {
        out.push_str(&format!("c = {}\n", profile.ctx_size));
    }
    if !profile.llama.flash_attn.trim().is_empty() {
        out.push_str(&format!("flash-attn = {}\n", profile.llama.flash_attn.trim()));
    }
    if !profile.llama.cache_type_k.trim().is_empty() && profile.llama.cache_type_k != "auto" {
        out.push_str(&format!(
            "cache-type-k = {}\n",
            profile.llama.cache_type_k.trim()
        ));
    }
    if !profile.llama.cache_type_v.trim().is_empty() && profile.llama.cache_type_v != "auto" {
        out.push_str(&format!(
            "cache-type-v = {}\n",
            profile.llama.cache_type_v.trim()
        ));
    }
    out.push('\n');

    for entry in &profile.router_models {
        let alias = entry.alias.trim();
        let src = entry.source.trim();
        if alias.is_empty() || src.is_empty() {
            continue;
        }
        let clean_alias = alias.replace(['[', ']', '\n', '\r'], "_");
        out.push_str(&format!("[{clean_alias}]\n"));

        let expanded = expand_tilde(src);
        let looks_local = src.starts_with('/')
            || src.starts_with("./")
            || src.starts_with("~/")
            || Path::new(&expanded).exists()
            || src.to_ascii_lowercase().ends_with(".gguf");

        if looks_local {
            out.push_str(&format!("model = {}\n", expanded.display()));
        } else {
            out.push_str(&format!("hf-repo = {src}\n"));
        }

        let d_src = entry.draft_source.trim();
        if !d_src.is_empty() {
            let d_exp = expand_tilde(d_src);
            let d_local = d_src.starts_with('/')
                || d_src.starts_with("./")
                || d_src.starts_with("~/")
                || Path::new(&d_exp).exists()
                || d_src.to_ascii_lowercase().ends_with(".gguf");
            if d_local {
                out.push_str(&format!("model-draft = {}\n", d_exp.display()));
            } else {
                out.push_str(&format!("hf-repo-draft = {d_src}\n"));
            }
        }
        if entry.ctx_size > 0 {
            out.push_str(&format!("c = {}\n", entry.ctx_size));
        }
        if !entry.gpu_layers.trim().is_empty() {
            out.push_str(&format!("n-gpu-layers = {}\n", entry.gpu_layers.trim()));
        }
        if !entry.device_override.trim().is_empty() {
            out.push_str(&format!("device = {}\n", entry.device_override.trim()));
        }
        out.push('\n');
    }

    fs::write(&ini_path, out).map_err(|e| format!("INI preset dosyası yazılamadı: {e}"))?;
    Ok(ini_path)
}
