use crate::config::{expand_tilde, GlobalSettings};
use crate::flatpak::host_aware_command;
use serde::Deserialize;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct HfModelHit {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: String,
}

#[derive(Debug, Deserialize)]
struct RawHfModel {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    pipeline_tag: Option<String>,
}

pub fn search_hf_gguf_models(
    query: &str,
    settings: &GlobalSettings,
) -> Result<Vec<HfModelHit>, String> {
    if settings.offline_mode {
        return Err(
            "Çevrimdışı kip (Offline Mode) açık olduğu için Hugging Face Hub araması devre dışı."
                .to_string(),
        );
    }

    let base = settings.hf_endpoint.trim().trim_end_matches('/');
    let endpoint = if base.is_empty() {
        "https://huggingface.co"
    } else {
        base
    };

    let url = format!("{endpoint}/api/models");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(6))
        .timeout_read(Duration::from_secs(10))
        .build();

    let mut req = agent
        .get(&url)
        .query("filter", "gguf")
        .query("sort", "downloads")
        .query("direction", "-1")
        .query("limit", "20");

    let q = query.trim();
    if !q.is_empty() {
        req = req.query("search", q);
    }

    let token = settings.hf_token.trim();
    if !token.is_empty() {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }

    let resp = req
        .call()
        .map_err(|e| format!("Hugging Face Hub bağlantı hatası: {e}"))?;

    let raw_list: Vec<RawHfModel> = serde_json::from_reader(resp.into_reader())
        .map_err(|e| format!("Hugging Face yanıtı ayrıştırılamadı: {e}"))?;

    let hits = raw_list
        .into_iter()
        .map(|m| HfModelHit {
            repo_id: m.id,
            downloads: m.downloads,
            likes: m.likes,
            pipeline_tag: m
                .pipeline_tag
                .unwrap_or_else(|| "text-generation".to_string()),
        })
        .collect();

    Ok(hits)
}

pub fn build_hf_env(settings: &GlobalSettings) -> Vec<(String, String)> {
    let mut envs = Vec::new();

    if !settings.hf_token.trim().is_empty() {
        let tok = settings.hf_token.trim().to_string();
        envs.push(("HF_TOKEN".to_string(), tok.clone()));
        envs.push(("HUGGING_FACE_HUB_TOKEN".to_string(), tok));
    }

    let ep = settings.hf_endpoint.trim();
    if !ep.is_empty() && ep != "https://huggingface.co" {
        envs.push(("HF_ENDPOINT".to_string(), ep.to_string()));
    }

    if !settings.hf_home.trim().is_empty() {
        let p = expand_tilde(&settings.hf_home).display().to_string();
        envs.push(("HF_HOME".to_string(), p));
    }

    if !settings.llama_cache.trim().is_empty() {
        let p = expand_tilde(&settings.llama_cache).display().to_string();
        envs.push(("LLAMA_CACHE".to_string(), p));
    }

    if settings.offline_mode {
        envs.push(("HF_HUB_OFFLINE".to_string(), "1".to_string()));
    }

    envs
}

pub fn download_hf_repo_to_local(
    repo_spec: &str,
    target_root: Option<&str>,
    settings: &GlobalSettings,
) -> Result<PathBuf, String> {
    if settings.offline_mode {
        return Err("Çevrimdışı kip açıkken model indirilemez.".to_string());
    }

    let trimmed = repo_spec.trim();
    if trimmed.is_empty() {
        return Err("İndirilecek Hugging Face depo adı boş.".to_string());
    }

    let (repo_id, quant_filter) = match trimmed.split_once(':') {
        Some((r, q)) if !q.trim().is_empty() => (r.trim(), Some(q.trim())),
        _ => (trimmed, None),
    };

    let base_dir = match target_root.map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => expand_tilde(custom),
        None => dirs::home_dir()
            .map(|h| h.join(".cache/llm-conductor-models"))
            .unwrap_or_else(|| PathBuf::from("/tmp/llm-conductor-models")),
    };
    let dest_dir = base_dir.join(repo_id.replace('/', "__"));
    std::fs::create_dir_all(&dest_dir)
        .map_err(|e| format!("Hedef indirme dizini oluşturulamadı: {e}"))?;

    let cli_candidates: &[(&str, &[&str])] = &[
        ("hf", &["download"]),
        ("huggingface-cli", &["download"]),
        ("uvx", &["hf", "download"]),
    ];

    let mut chosen: Option<(&str, &[&str])> = None;
    for (bin, prefix_args) in cli_candidates {
        let mut probe = host_aware_command("which", settings.flatpak_host_spawn, &[], None);
        if probe
            .arg(bin)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            chosen = Some((*bin, *prefix_args));
            break;
        }
    }

    let (bin, prefix_args) = chosen.ok_or_else(|| {
        "Sistemde `hf`, `huggingface-cli` veya `uvx` bulunamadı (`pip install -U huggingface_hub` ile kurabilirsiniz). `llama-server` ise doğrudan `-hf` ile kendisi indirir.".to_string()
    })?;

    let hf_envs = build_hf_env(settings);
    let mut cmd = host_aware_command(bin, settings.flatpak_host_spawn, &hf_envs, None);
    cmd.args(prefix_args);
    cmd.arg(repo_id);
    cmd.arg("--local-dir").arg(&dest_dir);

    if let Some(q) = quant_filter {
        cmd.arg("--include").arg(format!("*{q}*.gguf"));
        cmd.arg("--include").arg("*mmproj*.gguf");
    }

    let out = cmd
        .output()
        .map_err(|e| format!("`{bin}` çalıştırılamadı: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("HF indirme hatası: {}", stderr.trim()));
    }

    Ok(dest_dir)
}
