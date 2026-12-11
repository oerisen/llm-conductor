use crate::config::expand_tilde;
use crate::flatpak::host_aware_command;
use std::collections::BTreeSet;
use std::fs;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Unknown,
}

impl GpuVendor {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA (CUDA)",
            Self::Amd => "AMD (ROCm / HIP)",
            Self::Intel => "Intel (Arc / SYCL / Vulkan)",
            Self::Unknown => "GPU (Vulkan / DRM)",
        }
    }

    pub fn llama_device_prefix(self) -> &'static str {
        match self {
            Self::Nvidia => "CUDA",
            Self::Amd => "ROCm",
            Self::Intel => "SYCL",
            Self::Unknown => "Vulkan",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuDevice {
    pub index: usize,
    pub vendor_index: usize,
    pub vendor: GpuVendor,
    pub name: String,
    pub vram_total_mib: Option<u64>,
    pub vram_free_mib: Option<u64>,
    pub llama_device_id: String,
    pub bus_hint: String,
}

impl GpuDevice {
    pub fn summary_subtitle(&self) -> String {
        let vram_part = match (self.vram_total_mib, self.vram_free_mib) {
            (Some(total), Some(free)) => format!("{free} / {total} MiB boş VRAM"),
            (Some(total), None) => format!("{total} MiB VRAM"),
            _ => "Paylaşımlı / sistem belleği".to_string(),
        };
        format!(
            "{} · {} · llama: {} · {}",
            self.vendor.badge(),
            vram_part,
            self.llama_device_id,
            self.bus_hint
        )
    }

    pub fn llama_id_for_binary(&self, binary_path: &str) -> String {
        let lower = binary_path.to_ascii_lowercase();
        if lower.contains("vulkan") {
            if self.llama_device_id.to_ascii_lowercase().starts_with("vulkan") {
                self.llama_device_id.clone()
            } else {
                format!("Vulkan{}", self.index)
            }
        } else if lower.contains("sycl") {
            if self.vendor == GpuVendor::Intel {
                format!("SYCL{}", self.vendor_index)
            } else if self.llama_device_id.to_ascii_uppercase().starts_with("SYCL") {
                self.llama_device_id.clone()
            } else {
                format!("SYCL{}", self.vendor_index)
            }
        } else if lower.contains("rocm") || lower.contains("hip") {
            format!("ROCm{}", self.vendor_index)
        } else if self.vendor == GpuVendor::Nvidia {
            format!("CUDA{}", self.vendor_index)
        } else {
            self.llama_device_id.clone()
        }
    }
}

pub fn discover_gpus(llama_bin: Option<&str>, flatpak_host_spawn: bool) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    let mut seen_pci = BTreeSet::new();

    // 1. NVIDIA kartlar için nvidia-smi
    let mut nv_cmd = host_aware_command("nvidia-smi", flatpak_host_spawn, &[], None);
    if let Ok(output) = nv_cmd
        .args([
            "--query-gpu=index,name,memory.total,memory.free,pci.bus_id",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 4 {
                    if let Ok(idx) = parts[0].parse::<usize>() {
                        let name = parts[1].to_string();
                        let total = parts[2].parse::<u64>().ok();
                        let free = parts[3].parse::<u64>().ok();
                        let raw_bus = parts
                            .get(4)
                            .copied()
                            .unwrap_or("nvidia")
                            .to_ascii_lowercase();
                        let norm_bus = normalize_pci_slot(&raw_bus);
                        seen_pci.insert(norm_bus.clone());

                        devices.push(GpuDevice {
                            index: idx,
                            vendor_index: idx,
                            vendor: GpuVendor::Nvidia,
                            name,
                            vram_total_mib: total,
                            vram_free_mib: free,
                            llama_device_id: format!("CUDA{idx}"),
                            bus_hint: norm_bus,
                        });
                    }
                }
            }
        }
    }

    // 2. Linux /sys/class/drm/card* (Hibrit AMD iGPU + Intel Arc dGPU sistemlerde doğru üretici sırası)
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        let mut drm_cards: Vec<_> = entries.flatten().collect();
        drm_cards.sort_by_key(|e| e.file_name());

        let mut vendor_counters = [0usize; 4];
        vendor_counters[0] = devices.len();

        for entry in drm_cards {
            let fname = entry.file_name().to_string_lossy().to_string();
            if !fname.starts_with("card") || fname.contains('-') {
                continue;
            }
            let dev_dir = entry.path().join("device");
            if !dev_dir.exists() {
                continue;
            }

            let uevent = fs::read_to_string(dev_dir.join("uevent")).unwrap_or_default();
            let pci_slot = extract_uevent_key(&uevent, "PCI_SLOT_NAME")
                .map(|s| normalize_pci_slot(&s))
                .unwrap_or_else(|| fname.clone());

            if seen_pci.contains(&pci_slot) {
                continue;
            }

            let vendor_hex = fs::read_to_string(dev_dir.join("vendor"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();

            let (vendor, counter_slot) = match vendor_hex.as_str() {
                "0x10de" => (GpuVendor::Nvidia, 0),
                "0x1002" => (GpuVendor::Amd, 1),
                "0x8086" => (GpuVendor::Intel, 2),
                _ => (GpuVendor::Unknown, 3),
            };

            let vendor_idx = vendor_counters[counter_slot];
            vendor_counters[counter_slot] += 1;

            let vram_total_mib = fs::read_to_string(dev_dir.join("mem_info_vram_total"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|bytes| bytes / (1024 * 1024))
                .or_else(|| {
                    fs::read_to_string(entry.path().join("lmem_total_bytes"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .map(|bytes| bytes / (1024 * 1024))
                });

            let vram_used_mib = fs::read_to_string(dev_dir.join("mem_info_vram_used"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|bytes| bytes / (1024 * 1024));

            let vram_free_mib = match (vram_total_mib, vram_used_mib) {
                (Some(t), Some(u)) if t >= u => Some(t - u),
                _ => None,
            };

            let driver =
                extract_uevent_key(&uevent, "DRIVER").unwrap_or_else(|| "drm".to_string());
            let product_name = fs::read_to_string(dev_dir.join("product_name"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    fs::read_to_string(dev_dir.join("label"))
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                })
                .unwrap_or_else(|| format!("{} ({driver}, {fname})", vendor.badge()));

            let global_index = devices.len();
            let llama_device_id = format!("{}{}", vendor.llama_device_prefix(), vendor_idx);

            seen_pci.insert(pci_slot.clone());
            devices.push(GpuDevice {
                index: global_index,
                vendor_index: vendor_idx,
                vendor,
                name: product_name,
                vram_total_mib,
                vram_free_mib,
                llama_device_id,
                bus_hint: format!("{fname} ({pci_slot})"),
            });
        }
    }

    // 3. Seçili llama-server ikilisinden `--list-devices` çıktısını üretici ailesine göre eşle
    // (Örn: AMD card0 + Intel card1 olan sistemde `SYCL0` çıktısı card0'ı değil Intel card1'i günceller!)
    if let Some(bin) = llama_bin {
        let backend_ids = probe_llama_list_devices(bin, flatpak_host_spawn);
        let had_drm_devices = !devices.is_empty();
        for (idx, (dev_id, dev_desc)) in backend_ids.into_iter().enumerate() {
            let upper = dev_id.to_ascii_uppercase();
            let target_opt = if upper.starts_with("SYCL") {
                let v_idx = dev_id[4..].parse::<usize>().unwrap_or(idx);
                devices
                    .iter_mut()
                    .find(|d| d.vendor == GpuVendor::Intel && d.vendor_index == v_idx)
            } else if upper.starts_with("CUDA") {
                let v_idx = dev_id[4..].parse::<usize>().unwrap_or(idx);
                devices
                    .iter_mut()
                    .find(|d| d.vendor == GpuVendor::Nvidia && d.vendor_index == v_idx)
            } else if upper.starts_with("ROCM") || upper.starts_with("HIP") {
                let digits: String = dev_id.chars().filter(|c| c.is_ascii_digit()).collect();
                let v_idx = digits.parse::<usize>().unwrap_or(idx);
                devices
                    .iter_mut()
                    .find(|d| d.vendor == GpuVendor::Amd && d.vendor_index == v_idx)
            } else {
                devices.get_mut(idx)
            };

            if let Some(dev) = target_opt {
                dev.llama_device_id = dev_id;
                if (dev.name.contains("(xe,")
                    || dev.name.contains("(i915,")
                    || dev.name.contains("(amdgpu,"))
                    && !dev_desc.is_empty()
                {
                    dev.name = dev_desc;
                }
            } else if !had_drm_devices {
                devices.push(GpuDevice {
                    index: idx,
                    vendor_index: idx,
                    vendor: GpuVendor::Unknown,
                    name: if dev_desc.is_empty() {
                        format!("Aygıt #{idx} ({dev_id})")
                    } else {
                        dev_desc
                    },
                    vram_total_mib: None,
                    vram_free_mib: None,
                    llama_device_id: dev_id,
                    bus_hint: "llama-backend".to_string(),
                });
            }
        }
    }

    if devices.is_empty() {
        devices.push(GpuDevice {
            index: 0,
            vendor_index: 0,
            vendor: GpuVendor::Unknown,
            name: "Varsayılan Sistem GPU / Birleşik Bellek (#0)".to_string(),
            vram_total_mib: None,
            vram_free_mib: None,
            llama_device_id: "Vulkan0".to_string(),
            bus_hint: "otomatik".to_string(),
        });
    }

    devices
}

pub fn probe_llama_list_devices(
    llama_bin: &str,
    flatpak_host_spawn: bool,
) -> Vec<(String, String)> {
    let bin_trimmed = llama_bin.trim();
    if bin_trimmed.is_empty() {
        return Vec::new();
    }

    let resolved = resolve_candidate_bin(bin_trimmed);
    let mut cmd = host_aware_command(&resolved, flatpak_host_spawn, &[], None);
    let Ok(output) = cmd.arg("--list-devices").output() else {
        return Vec::new();
    };
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let mut items = Vec::new();
    for line in combined.lines() {
        let trimmed = line.trim();
        if let Some((left, right)) = trimmed.split_once(':') {
            let token = left.trim();
            let valid_prefix = [
                "CUDA", "ROCm", "HIP", "Vulkan", "VULKAN", "SYCL", "Metal", "BLAS",
            ]
            .iter()
            .any(|p| token.starts_with(p));
            if valid_prefix && token.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                items.push((token.to_string(), right.trim().to_string()));
            }
        }
    }
    items
}

fn resolve_candidate_bin(raw: &str) -> String {
    let expanded = expand_tilde(raw);
    if expanded.components().count() > 1 {
        return expanded.display().to_string();
    }
    if let Some(home) = dirs::home_dir() {
        for sub in ["bin", ".local/bin"] {
            let cand = home.join(sub).join(raw);
            if cand.is_file() {
                return cand.display().to_string();
            }
        }
    }
    raw.to_string()
}

fn extract_uevent_key(uevent: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    for line in uevent.lines() {
        if let Some(val) = line.trim().strip_prefix(&prefix) {
            return Some(val.to_string());
        }
    }
    None
}

fn normalize_pci_slot(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.len() == 16 && lower.starts_with("00000000:") {
        format!("0000:{}", &lower[9..])
    } else {
        lower
    }
}
