use crate::config::{expand_tilde, EngineKind, GlobalSettings};
use crate::flatpak::is_running_in_flatpak;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct DiscoveredBinary {
    pub engine: EngineKind,
    pub name: String,
    pub full_path: PathBuf,
    pub label: String,
    pub priority: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOrigin {
    HuggingFaceHub,
    LlamaCppCache,
    PolyStrataConfig,
    LocalFolder,
}

impl CacheOrigin {
    pub fn badge(self) -> &'static str {
        match self {
            Self::HuggingFaceHub => "HF Hub Önbelleği",
            Self::LlamaCppCache => "llama.cpp Önbelleği",
            Self::PolyStrataConfig => "Strata / PolyStrata JSON",
            Self::LocalFolder => "Yerel Model Dizini",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CachedModel {
    pub display_title: String,
    pub local_path: PathBuf,
    pub hf_spec: Option<String>,
    pub suggested_alias: String,
    pub quant_tag: Option<String>,
    pub inferred_poly_family: Option<&'static str>,
    pub inferred_strata_family: Option<&'static str>,
    pub total_bytes: u64,
    pub shard_count: u32,
    pub has_mmproj: bool,
    pub is_safetensors_only: bool,
    pub origin: CacheOrigin,
}

impl CachedModel {
    pub fn formatted_size(&self) -> String {
        let gib = self.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        if gib >= 1.0 {
            format!("{gib:.2} GiB")
        } else if self.total_bytes >= 1024 * 1024 {
            let mib = self.total_bytes as f64 / (1024.0 * 1024.0);
            format!("{mib:.1} MiB")
        } else {
            let kib = (self.total_bytes as f64 / 1024.0).max(0.1);
            format!("{kib:.1} KiB")
        }
    }

    pub fn subtitle(&self) -> String {
        let mut parts = vec![self.origin.badge().to_string(), self.formatted_size()];
        if let Some(ref spec) = self.hf_spec {
            parts.push(spec.clone());
        }
        if self.shard_count > 1 {
            parts.push(format!("{} parça", self.shard_count));
        }
        if self.has_mmproj {
            parts.push("+ mmproj (görsel)".to_string());
        }
        if self.is_safetensors_only {
            parts.push("Safetensors (GGUF değil)".to_string());
        }
        parts.push(shorten_home(&self.local_path));
        parts.join(" · ")
    }
}

pub fn shorten_home(p: &Path) -> String {
    if let Some(home) = dirs::home_dir() {
        if let Ok(rel) = p.strip_prefix(&home) {
            return format!("~/{}", rel.display());
        }
    }
    p.display().to_string()
}

/// Model dosya veya depo adından niceleme etiketini (`IQ3_S`, `UD-Q4_K_XL` vb.) ve
/// Strata / PolyStrata model ailesini (`inkling`, `qwen4`, `qwen36`, `gemma4` vb.) otomatik çıkarır.
pub fn infer_family_and_quant(text: &str) -> (Option<&'static str>, Option<&'static str>, Option<String>) {
    let fname = Path::new(text)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(text);

    // Eğer `org/repo:QUANT` biçimindeyse `:` sonrasını önce kontrol et
    let explicit_colon_quant = text
        .rsplit_once(':')
        .map(|(_, q)| q.trim())
        .filter(|q| !q.is_empty() && !q.contains('/'))
        .map(ToString::to_string);

    let quant = explicit_colon_quant.or_else(|| extract_quant_tag(fname));

    let lower = text.to_ascii_lowercase();
    let (poly_fam, strata_fam) = if lower.contains("inkling") {
        (Some("inkling"), Some("inkling"))
    } else if lower.contains("qwen4") || lower.contains("qwen-4") {
        (Some("qwen4"), Some("qwen4"))
    } else if lower.contains("qwen3.6") || lower.contains("qwen36") || lower.contains("qwen-3.6") {
        (Some("qwen36"), Some("qwen36"))
    } else if lower.contains("qwen3.8") || lower.contains("qwen38") || lower.contains("flash-next") {
        if lower.contains("coder") {
            (Some("qwen"), Some("coder"))
        } else if lower.contains("swift") {
            (Some("qwen"), Some("swift"))
        } else {
            (Some("qwen"), Some("qwen"))
        }
    } else if lower.contains("tiel") {
        (Some("tiel"), Some("qwen36"))
    } else if lower.contains("gemma-4") || lower.contains("gemma4") || lower.contains("gemma_4") {
        (Some("gemma4"), None)
    } else if lower.contains("lfm2.5") || lower.contains("lfm25") || lower.contains("lfm-2.5") {
        (Some("lfm25"), None)
    } else if lower.contains("flint") {
        (Some("flint"), None)
    } else if lower.contains("clover") {
        (Some("clover"), None)
    } else if lower.contains("ornith") {
        (Some("ornith"), Some("ornith"))
    } else if lower.contains("minicpm") {
        (Some("minicpmv"), None)
    } else if lower.contains("kolibri") {
        (Some("kolibri"), None)
    } else if lower.contains("groot") {
        (Some("groot"), None)
    } else if lower.contains("glm-5") || lower.contains("glm5") {
        (Some("glm"), None)
    } else if lower.contains("deepseek-v4") || lower.contains("deepseek_v4") {
        (Some("deepseek"), None)
    } else if lower.contains("hy4") || lower.contains("hy-4") {
        (Some("hy4"), Some("hy4"))
    } else {
        (None, None)
    };

    (poly_fam, strata_fam, quant)
}

/// `~/.local/bin`, `~/bin`, kullanıcı tanımlı dizinler ve `$PATH` üzerindeki tüm çalıştırılabilir dosyaları keşfeder.
pub fn discover_binaries(settings: &GlobalSettings) -> Vec<DiscoveredBinary> {
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_dirs = BTreeSet::new();

    let mut push_dir = |p: PathBuf| {
        if p.is_dir() {
            let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if seen_dirs.insert(canon) {
                search_dirs.push(p);
            }
        }
    };

    // 1. Öncelik: ~/.local/bin ve ~/bin
    if let Some(home) = dirs::home_dir() {
        push_dir(home.join(".local/bin"));
        push_dir(home.join("bin"));
    }

    for raw in settings
        .extra_bin_dirs
        .split([',', ':', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        push_dir(expand_tilde(raw));
    }

    if !settings.polystrata_dir.trim().is_empty() {
        let pdir = expand_tilde(&settings.polystrata_dir);
        push_dir(pdir.clone());
        push_dir(pdir.join("terminal"));
        push_dir(pdir.join("terminal/engine"));
        push_dir(pdir.join("terminal/engine-poly"));
    }
    if !settings.strata_dir.trim().is_empty() {
        let sdir = expand_tilde(&settings.strata_dir);
        push_dir(sdir.clone());
        push_dir(sdir.join("terminal"));
    }

    push_dir(PathBuf::from("/var/run/host/usr/local/bin"));
    push_dir(PathBuf::from("/var/run/host/usr/bin"));

    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            push_dir(dir);
        }
    }

    let mut found = Vec::new();
    let mut seen_files = BTreeSet::new();

    for dir in search_dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !is_executable_or_host_symlink(&path) {
                continue;
            }
            let Some(fname) = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(ToString::to_string)
            else {
                continue;
            };

            let Some((engine, role_badge, priority)) = classify_binary_name(&fname) else {
                continue;
            };

            let host_exec_path = if let Ok(rel) = path.strip_prefix("/var/run/host") {
                PathBuf::from("/").join(rel)
            } else {
                path.clone()
            };

            let dedup_key = format!("{}::{}", engine.to_index(), host_exec_path.display());
            if !seen_files.insert(dedup_key) {
                continue;
            }

            let backend_badge = detect_backend_suffix(&fname);
            let short_path = shorten_home(&host_exec_path);
            let label = match backend_badge {
                Some(b) => format!("{fname} [{role_badge} · {b}] — {short_path}"),
                None => format!("{fname} [{role_badge}] — {short_path}"),
            };

            found.push(DiscoveredBinary {
                engine,
                name: fname,
                full_path: host_exec_path,
                label,
                priority,
            });
        }
    }

    found.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.full_path.cmp(&b.full_path))
    });

    found
}

/// `~/.local/bin` ve `~/bin` altındaki `polystrata*` / `strata*` betik veya sembolik bağlarından
/// gerçek kurulum ve veri kök dizinlerini (`server_intel.py`, `server.py`, `strata-*.json`, `tokenizers/`) keşfeder.
pub fn discover_strata_install_roots(settings: &GlobalSettings) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut seen = BTreeSet::new();

    let mut add_root = |p: PathBuf| {
        if p.is_dir() {
            let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if seen.insert(canon) {
                roots.push(p);
            }
        }
    };

    if !settings.polystrata_dir.trim().is_empty() {
        add_root(expand_tilde(&settings.polystrata_dir));
    }
    if !settings.strata_dir.trim().is_empty() {
        add_root(expand_tilde(&settings.strata_dir));
    }

    if let Some(home) = dirs::home_dir() {
        for cand in [
            ".local/share/polystrata",
            ".local/share/strata",
            ".local/share/strata/install",
            "PolyStrata",
            "PolyStrata-data",
            "Strata",
            "Strata-data",
            "Projects/PolyStrata",
            "Projects/Strata",
            "Projects/llm-engines/polystrata",
            "Projects/llm-engines/strata",
            "Projects/llm-engines",
        ] {
            let base = home.join(cand);
            add_root(base.clone());
            if let Ok(entries) = fs::read_dir(&base) {
                for entry in entries.flatten() {
                    let sub = entry.path();
                    if sub.is_dir() {
                        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                        if name.starts_with("build-") || name.starts_with("polystrata") || name.starts_with("strata") {
                            add_root(sub);
                        }
                    }
                }
            }
        }

        // ~/.config/polystrata/settings.json ve ~/.config/strata/settings.json içindeki data_dir / install_dir kayıtları
        for cfg_rel in [
            ".config/polystrata/settings.json",
            ".config/strata/settings.json",
        ] {
            if let Ok(raw) = fs::read_to_string(home.join(cfg_rel)) {
                if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                    if let Some(d) = val.get("data_dir").and_then(|v| v.as_str()) {
                        add_root(PathBuf::from(d));
                    }
                    if let Some(arr) = val.get("install_dirs").and_then(|v| v.as_array()) {
                        for item in arr.iter().filter_map(|x| x.as_str()) {
                            add_root(PathBuf::from(item));
                        }
                    }
                }
            }
        }

        // ~/.local/bin ve ~/bin içindeki sarmalayıcı betiklerden (örn. server_intel.py çağrısı) kök dizinleri çıkar
        for bin_sub in [".local/bin", "bin"] {
            let bdir = home.join(bin_sub);
            let Ok(entries) = fs::read_dir(&bdir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                let fname = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !fname.contains("strata") {
                    continue;
                }
                if let Ok(target) = fs::canonicalize(&p) {
                    let mut anc = target.parent();
                    for _ in 0..6 {
                        if let Some(dir) = anc {
                            if dir.join("terminal").is_dir()
                                || dir.join("serve").is_dir()
                                || dir.join("engine").is_dir()
                            {
                                add_root(dir.to_path_buf());
                            }
                            anc = dir.parent();
                        }
                    }
                }
                // Küçük metin betiğiyse içindeki `/...` yollarını incele
                if let Ok(meta) = fs::metadata(&p) {
                    if meta.is_file() && meta.len() <= 32768 {
                        if let Ok(script_txt) = fs::read_to_string(&p) {
                            for token in script_txt.split(|c: char| {
                                c.is_whitespace() || matches!(c, '"' | '\'' | '=' | ';')
                            }) {
                                if token.starts_with('/') && token.len() > 4 {
                                    let tp = Path::new(token);
                                    let mut anc = if tp.is_dir() { Some(tp) } else { tp.parent() };
                                    for _ in 0..6 {
                                        if let Some(dir) = anc {
                                            if dir.join("terminal").is_dir()
                                                || dir.join("serve").is_dir()
                                                || dir.join("sycl").is_dir()
                                                || dir.join("tokenizers").is_dir()
                                            {
                                                add_root(dir.to_path_buf());
                                            }
                                            anc = dir.parent();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    roots
}

fn classify_binary_name(fname: &str) -> Option<(EngineKind, &'static str, u8)> {
    let lower = fname.to_ascii_lowercase();

    if lower == "llama-server" || lower.starts_with("llama-server-") {
        return Some((EngineKind::LlamaServer, "Sunucu", 0));
    }
    if lower == "llama-cli" || lower.starts_with("llama-cli-") {
        return Some((EngineKind::LlamaServer, "CLI", 2));
    }
    if lower == "llama-bench" || lower.starts_with("llama-bench-") {
        return Some((EngineKind::LlamaServer, "Bench", 3));
    }
    if lower == "llama-simple" || lower.starts_with("llama-simple-") {
        return Some((EngineKind::LlamaServer, "Simple", 4));
    }

    if lower == "polystrata-server" || lower.starts_with("polystrata-server-") {
        return Some((EngineKind::PolyStrata, "Sunucu", 0));
    }
    if lower == "polystrata" || (lower.starts_with("polystrata-") && !lower.contains("-cli")) {
        return Some((EngineKind::PolyStrata, "Başlatıcı", 1));
    }
    if lower == "strata-poly" || lower.starts_with("strata-poly-") {
        return Some((EngineKind::PolyStrata, "Motor", 1));
    }
    if lower == "polystrata-cli" || lower.starts_with("polystrata-cli-") {
        return Some((EngineKind::PolyStrata, "CLI", 2));
    }

    if lower == "strata-server"
        || lower.starts_with("strata-server-")
        || lower.starts_with("strace-server")
    {
        return Some((EngineKind::Strata, "Sunucu", 0));
    }
    if lower == "strata-inkling" || lower.starts_with("strata-inkling-") {
        return Some((EngineKind::Strata, "Inkling Motoru", 1));
    }
    if lower == "strata-hy4" || lower.starts_with("strata-hy4-") {
        return Some((EngineKind::Strata, "Hy4 Motoru", 1));
    }
    if lower == "strata"
        || lower == "strata-sycl"
        || lower == "strata-vulkan"
        || lower == "strata-cuda"
        || lower == "strata-hip"
    {
        return Some((EngineKind::Strata, "Başlatıcı / Motor", 1));
    }
    if lower.starts_with("strata-")
        && !lower.starts_with("strata-poly")
        && !lower.starts_with("strata-vision")
    {
        return Some((EngineKind::Strata, "Motor", 2));
    }

    None
}

pub fn detect_backend_suffix(name_or_path: &str) -> Option<&'static str> {
    let lower = name_or_path.to_ascii_lowercase();
    if lower.contains("sycl") {
        Some("SYCL")
    } else if lower.contains("vulkan") {
        Some("Vulkan")
    } else if lower.contains("rocm") || lower.contains("hip") {
        Some("ROCm/HIP")
    } else if lower.contains("cuda") {
        Some("CUDA")
    } else {
        None
    }
}

fn is_executable_or_host_symlink(path: &Path) -> bool {
    if let Ok(meta) = fs::metadata(path) {
        return meta.is_file() && (meta.permissions().mode() & 0o111 != 0);
    }
    // Flatpak içinde sembolik bağ hedefi /opt/... gibi ana makine dizinindeyse yine kabul et
    if is_running_in_flatpak() {
        if let Ok(smeta) = fs::symlink_metadata(path) {
            return smeta.file_type().is_symlink();
        }
    }
    false
}

pub fn augmented_path_env(settings: &GlobalSettings) -> Option<String> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".local/bin"));
        dirs.push(home.join("bin"));
    }
    for raw in settings
        .extra_bin_dirs
        .split([',', ':', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        dirs.push(expand_tilde(raw));
    }
    if let Some(existing) = env::var_os("PATH") {
        dirs.extend(env::split_paths(&existing));
    }
    env::join_paths(dirs)
        .ok()
        .and_then(|os| os.into_string().ok())
}

pub fn discover_cached_models(
    settings: &GlobalSettings,
    profile_models_dir: Option<&str>,
) -> Vec<CachedModel> {
    let mut results = Vec::new();
    let mut seen_paths = BTreeSet::new();

    for hf_hub_dir in collect_hf_hub_dirs(settings) {
        scan_hf_hub_cache(&hf_hub_dir, &mut results, &mut seen_paths);
    }

    for llama_dir in collect_llama_cache_dirs(settings) {
        scan_flat_or_nested_gguf_dir(
            &llama_dir,
            CacheOrigin::LlamaCppCache,
            2,
            &mut results,
            &mut seen_paths,
        );
    }

    let install_roots = discover_strata_install_roots(settings);
    for root in &install_roots {
        scan_polystrata_configs(root, &mut results, &mut seen_paths);
        scan_flat_or_nested_gguf_dir(
            &root.join("models"),
            CacheOrigin::LocalFolder,
            3,
            &mut results,
            &mut seen_paths,
        );
        scan_flat_or_nested_gguf_dir(
            &root.join("terminal/models"),
            CacheOrigin::LocalFolder,
            3,
            &mut results,
            &mut seen_paths,
        );
    }

    let mut extra_folders: Vec<PathBuf> = Vec::new();
    if let Some(home) = dirs::home_dir() {
        extra_folders.push(home.join("Models"));
        extra_folders.push(home.join("models"));
        extra_folders.push(home.join("Strata-data"));
        extra_folders.push(home.join("PolyStrata-data"));
        extra_folders.push(home.join("Documents/Strata"));
    }
    if let Some(m_dir) = profile_models_dir.map(str::trim).filter(|s| !s.is_empty()) {
        extra_folders.push(expand_tilde(m_dir));
    }
    for raw in settings
        .extra_model_dirs
        .split([',', ':', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_folders.push(expand_tilde(raw));
    }

    for folder in extra_folders {
        scan_flat_or_nested_gguf_dir(
            &folder,
            CacheOrigin::LocalFolder,
            3,
            &mut results,
            &mut seen_paths,
        );
    }

    // JSON yapılandırmalarını ve GGUF modellerini önce, safetensors depolarını en sonda sırala
    results.sort_by(|a, b| {
        a.is_safetensors_only.cmp(&b.is_safetensors_only).then_with(|| {
            a.display_title
                .to_ascii_lowercase()
                .cmp(&b.display_title.to_ascii_lowercase())
        })
    });

    results
}

fn collect_hf_hub_dirs(settings: &GlobalSettings) -> Vec<PathBuf> {
    let mut candidates = Vec::new();

    if !settings.hf_home.trim().is_empty() {
        let p = expand_tilde(&settings.hf_home);
        candidates.push(p.join("hub"));
        candidates.push(p);
    }
    if let Ok(hub_env) = env::var("HUGGINGFACE_HUB_CACHE") {
        if !hub_env.trim().is_empty() {
            candidates.push(expand_tilde(&hub_env));
        }
    }
    if let Ok(hf_home_env) = env::var("HF_HOME") {
        if !hf_home_env.trim().is_empty() {
            let p = expand_tilde(&hf_home_env);
            candidates.push(p.join("hub"));
            candidates.push(p);
        }
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".cache/huggingface/hub"));
        candidates.push(home.join(".var/app/io.github.oerisen.LlmConductor/cache/huggingface/hub"));
    }
    if let Some(cache) = dirs::cache_dir() {
        candidates.push(cache.join("huggingface/hub"));
    }

    dedup_existing_dirs(candidates)
}

fn collect_llama_cache_dirs(settings: &GlobalSettings) -> Vec<PathBuf> {
    let mut candidates = Vec::new();

    if !settings.llama_cache.trim().is_empty() {
        candidates.push(expand_tilde(&settings.llama_cache));
    }
    if let Ok(env_c) = env::var("LLAMA_CACHE") {
        if !env_c.trim().is_empty() {
            candidates.push(expand_tilde(&env_c));
        }
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".cache/llama.cpp"));
    }
    if let Some(cache) = dirs::cache_dir() {
        candidates.push(cache.join("llama.cpp"));
    }

    dedup_existing_dirs(candidates)
}

fn dedup_existing_dirs(candidates: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for dir in candidates {
        if dir.is_dir() {
            let canon = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
            if seen.insert(canon) {
                out.push(dir);
            }
        }
    }
    out
}

fn scan_hf_hub_cache(
    hub_dir: &Path,
    out: &mut Vec<CachedModel>,
    seen_paths: &mut BTreeSet<PathBuf>,
) {
    let Ok(entries) = fs::read_dir(hub_dir) else {
        return;
    };

    for entry in entries.flatten() {
        let repo_dir = entry.path();
        if !repo_dir.is_dir() {
            continue;
        }
        let Some(folder_name) = repo_dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(rest) = folder_name.strip_prefix("models--") else {
            continue;
        };
        let Some((org, repo)) = rest.split_once("--") else {
            continue;
        };
        let repo_id = format!("{org}/{repo}");
        let repo_owned = repo.to_string();

        let snapshots_dir = repo_dir.join("snapshots");
        if !snapshots_dir.is_dir() {
            continue;
        }

        let active_snap = fs::read_to_string(repo_dir.join("refs/main"))
            .ok()
            .map(|s| snapshots_dir.join(s.trim()))
            .filter(|p| p.is_dir())
            .or_else(|| newest_subdir(&snapshots_dir));

        let Some(snap_path) = active_snap else {
            continue;
        };

        let mut files = Vec::new();
        collect_files_recursive(&snap_path, 3, &mut files);

        let has_mmproj = files.iter().any(|f| {
            f.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.to_ascii_lowercase().contains("mmproj"))
                .unwrap_or(false)
        });

        let gguf_or_strata: Vec<PathBuf> = files
            .iter()
            .filter(|f| {
                let lower = f
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                (lower.ends_with(".gguf") || lower.ends_with(".strata"))
                    && !lower.contains("mmproj")
            })
            .cloned()
            .collect();

        if !gguf_or_strata.is_empty() {
            let grouped = group_sharded_files(&gguf_or_strata);
            for (primary_path, total_bytes, shard_count) in grouped {
                let dedup_target =
                    fs::canonicalize(&primary_path).unwrap_or_else(|_| primary_path.clone());
                if !seen_paths.insert(dedup_target) {
                    continue;
                }

                let (title, hf_spec, suggested_alias, quant_tag, poly_fam, strata_fam) = {
                    let fname = primary_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("model.gguf");

                    let parent_sub = primary_path
                        .parent()
                        .and_then(|p| p.strip_prefix(&snap_path).ok())
                        .and_then(|rel| rel.components().next())
                        .and_then(|c| c.as_os_str().to_str())
                        .filter(|s| !s.is_empty());

                    let q_tag = parent_sub
                        .map(ToString::to_string)
                        .or_else(|| extract_quant_tag(fname));

                    let combined_hint = format!("{repo_id}/{fname}");
                    let (pf, sf, _) = infer_family_and_quant(&combined_hint);

                    let spec = match &q_tag {
                        Some(q) => Some(format!("{repo_id}:{q}")),
                        None => Some(repo_id.clone()),
                    };

                    let disp = match &q_tag {
                        Some(q) => format!("{repo_id} ({q})"),
                        None => format!("{repo_id} — {fname}"),
                    };

                    let alias_base = repo_owned
                        .trim_end_matches("-GGUF")
                        .trim_end_matches("-gguf")
                        .to_ascii_lowercase();
                    let alias = match &q_tag {
                        Some(q) => format!("{alias_base}-{}", q.to_ascii_lowercase()),
                        None => alias_base,
                    };
                    (disp, spec, alias, q_tag, pf, sf)
                };

                out.push(CachedModel {
                    display_title: title,
                    local_path: primary_path,
                    hf_spec,
                    suggested_alias,
                    quant_tag,
                    inferred_poly_family: poly_fam,
                    inferred_strata_family: strata_fam,
                    total_bytes,
                    shard_count,
                    has_mmproj,
                    is_safetensors_only: false,
                    origin: CacheOrigin::HuggingFaceHub,
                });
            }
        } else {
            let safetensors: Vec<&PathBuf> = files
                .iter()
                .filter(|f| {
                    f.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.to_ascii_lowercase().ends_with(".safetensors"))
                        .unwrap_or(false)
                })
                .collect();

            if !safetensors.is_empty() && seen_paths.insert(snap_path.clone()) {
                let total_bytes: u64 = safetensors
                    .iter()
                    .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
                    .sum();
                let shard_count = safetensors.len() as u32;
                let display_title = format!("{repo_id} [Safetensors]");
                let suggested_alias = repo_owned.to_ascii_lowercase();
                let (pf, sf, _) = infer_family_and_quant(&repo_id);

                out.push(CachedModel {
                    display_title,
                    local_path: snap_path,
                    hf_spec: Some(repo_id),
                    suggested_alias,
                    quant_tag: None,
                    inferred_poly_family: pf,
                    inferred_strata_family: sf,
                    total_bytes,
                    shard_count,
                    has_mmproj: false,
                    is_safetensors_only: true,
                    origin: CacheOrigin::HuggingFaceHub,
                });
            }
        }
    }
}

fn scan_flat_or_nested_gguf_dir(
    root: &Path,
    origin: CacheOrigin,
    max_depth: usize,
    out: &mut Vec<CachedModel>,
    seen_paths: &mut BTreeSet<PathBuf>,
) {
    if !root.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_files_recursive(root, max_depth, &mut files);

    let ggufs: Vec<PathBuf> = files
        .iter()
        .filter(|f| {
            let lower = f
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            (lower.ends_with(".gguf") || lower.ends_with(".strata")) && !lower.contains("mmproj")
        })
        .cloned()
        .collect();

    for (primary_path, total_bytes, shard_count) in group_sharded_files(&ggufs) {
        let dedup_target = fs::canonicalize(&primary_path).unwrap_or_else(|_| primary_path.clone());
        if !seen_paths.insert(dedup_target) {
            continue;
        }

        let has_mmproj = primary_path
            .parent()
            .and_then(|p| fs::read_dir(p).ok())
            .map(|rd| {
                rd.flatten().any(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains("mmproj")
                })
            })
            .unwrap_or(false);

        let (display_title, suggested_alias, quant_tag, poly_fam, strata_fam) = {
            let fname = primary_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.gguf");
            let stem = fname
                .trim_end_matches(".gguf")
                .trim_end_matches(".GGUF")
                .trim_end_matches(".strata");
            let clean_stem = strip_shard_suffix(stem);
            let (pf, sf, qt) = infer_family_and_quant(fname);
            (
                clean_stem.to_string(),
                clean_stem.to_ascii_lowercase().replace('_', "-"),
                qt,
                pf,
                sf,
            )
        };

        out.push(CachedModel {
            display_title,
            local_path: primary_path,
            hf_spec: None,
            suggested_alias,
            quant_tag,
            inferred_poly_family: poly_fam,
            inferred_strata_family: strata_fam,
            total_bytes,
            shard_count,
            has_mmproj,
            is_safetensors_only: false,
            origin,
        });
    }
}

fn scan_polystrata_configs(
    poly_root: &Path,
    out: &mut Vec<CachedModel>,
    seen_paths: &mut BTreeSet<PathBuf>,
) {
    for sub in [
        poly_root.to_path_buf(),
        poly_root.join("terminal"),
        poly_root.join("launch"),
        poly_root.join("sycl/serve"),
        poly_root.join("engine/sycl/serve"),
    ] {
        let Ok(entries) = fs::read_dir(&sub) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let maybe_key = p.file_name().and_then(|n| n.to_str()).and_then(|fname| {
                if (fname.starts_with("strata-") || sub.ends_with("launch"))
                    && fname.ends_with(".json")
                    && !fname.starts_with('.')
                    && !fname.ends_with(".shared-settings.json")
                    && fname != "settings.json"
                    && fname != "app-settings.json"
                    && fname != "run-defaults.json"
                {
                    Some(
                        fname
                            .trim_start_matches("strata-")
                            .trim_end_matches(".json")
                            .to_string(),
                    )
                } else {
                    None
                }
            });

            let Some(model_key) = maybe_key else {
                continue;
            };

            let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if !seen_paths.insert(canon) {
                continue;
            }

            let size = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let (pf, sf, qt) = infer_family_and_quant(&model_key);
            let display_title = format!("Strata/PolyStrata JSON: {model_key}");

            out.push(CachedModel {
                display_title,
                local_path: p,
                hf_spec: None,
                suggested_alias: model_key.clone(),
                quant_tag: qt.or_else(|| Some(model_key)),
                inferred_poly_family: pf,
                inferred_strata_family: sf,
                total_bytes: size,
                shard_count: 1,
                has_mmproj: false,
                is_safetensors_only: false,
                origin: CacheOrigin::PolyStrataConfig,
            });
        }
    }
}

fn newest_subdir(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .max_by_key(|p| fs::metadata(p).and_then(|m| m.modified()).ok())
}

fn collect_files_recursive(dir: &Path, depth_left: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = fs::metadata(&p) else {
            continue;
        };
        if meta.is_file() {
            out.push(p);
        } else if meta.is_dir() && depth_left > 0 {
            let is_valid_sub = p
                .file_name()
                .and_then(|n| n.to_str())
                .map(|name| !name.starts_with('.') && name != "blobs")
                .unwrap_or(false);
            if is_valid_sub {
                collect_files_recursive(&p, depth_left - 1, out);
            }
        }
    }
}

fn group_sharded_files(files: &[PathBuf]) -> Vec<(PathBuf, u64, u32)> {
    struct ShardAccum {
        primary: Option<PathBuf>,
        fallback_first: PathBuf,
        total_bytes: u64,
        count: u32,
    }

    let mut groups: BTreeMap<String, ShardAccum> = BTreeMap::new();
    let mut singles: Vec<(PathBuf, u64, u32)> = Vec::new();

    for path in files {
        let size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let parsed = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(parse_shard_prefix);

        if let Some((prefix, part_num)) = parsed {
            let parent_key = path
                .parent()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            let key = format!("{parent_key}::{prefix}");
            let entry = groups.entry(key).or_insert_with(|| ShardAccum {
                primary: None,
                fallback_first: path.clone(),
                total_bytes: 0,
                count: 0,
            });
            entry.total_bytes = entry.total_bytes.saturating_add(size);
            entry.count += 1;
            if part_num == 1 {
                entry.primary = Some(path.clone());
            }
        } else {
            singles.push((path.clone(), size, 1));
        }
    }

    for (_, acc) in groups {
        let chosen = acc.primary.unwrap_or(acc.fallback_first);
        singles.push((chosen, acc.total_bytes, acc.count));
    }

    singles
}

fn parse_shard_prefix(fname: &str) -> Option<(String, u32)> {
    let stem = fname
        .strip_suffix(".gguf")
        .or_else(|| fname.strip_suffix(".GGUF"))?;
    if stem.len() < 15 {
        return None;
    }
    let tail = &stem[stem.len() - 15..];
    let bytes = tail.as_bytes();
    if bytes[0] == b'-' && &tail[6..10] == "-of-" {
        let part: u32 = tail[1..6].parse().ok()?;
        let _total: u32 = tail[10..15].parse().ok()?;
        let prefix = stem[..stem.len() - 15].to_string();
        return Some((prefix, part));
    }
    None
}

fn strip_shard_suffix(stem: &str) -> &str {
    if stem.len() >= 15 {
        let tail = &stem[stem.len() - 15..];
        if tail.starts_with('-')
            && &tail[6..10] == "-of-"
            && tail[1..6].chars().all(|c| c.is_ascii_digit())
            && tail[10..15].chars().all(|c| c.is_ascii_digit())
        {
            return &stem[..stem.len() - 15];
        }
    }
    stem
}

pub fn extract_quant_tag(fname: &str) -> Option<String> {
    let stem = strip_shard_suffix(
        fname
            .trim_end_matches(".gguf")
            .trim_end_matches(".GGUF")
            .trim_end_matches(".strata"),
    );

    let known_quants = [
        "UD-Q8_K_XL",
        "UD-Q6_K_XL",
        "UD-Q5_K_XL",
        "UD-Q4_K_XL",
        "UD-Q4_K_M",
        "UD-Q3_K_XL",
        "UD-Q3_K_M",
        "UD-Q2_K_XL",
        "UD-IQ4_XS",
        "UD-IQ3_XXS",
        "UD-IQ2_XS",
        "UD-IQ2_XXS",
        "UD-IQ1_M",
        "UD-IQ1_S",
        "Q8_0",
        "Q6_K_L",
        "Q6_K",
        "Q5_K_L",
        "Q5_K_M",
        "Q5_K_S",
        "Q5_0",
        "Q4_K_L",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_0",
        "Q3_K_XL",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K_L",
        "Q2_K",
        "Q2_0",
        "IQ4_NL",
        "IQ4_XS",
        "IQ3_M",
        "IQ3_S",
        "IQ3_XS",
        "IQ3_XXS",
        "IQ2_M",
        "IQ2_S",
        "IQ2_XS",
        "IQ2_XXS",
        "IQ1_M",
        "IQ1_S",
        "BF16",
        "F16",
        "FP16",
        "NVFP4",
    ];

    let upper = stem.to_ascii_uppercase();
    for q in known_quants {
        if upper.ends_with(q) {
            return Some(q.to_string());
        }
        let needle = format!("-{q}");
        if upper.contains(&needle) || upper.contains(&format!("_{q}")) {
            return Some(q.to_string());
        }
    }
    None
}
