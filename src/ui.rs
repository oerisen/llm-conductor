use crate::i18n::tr;
use crate::config::{
    expand_tilde, AppConfig, EngineKind, ModelSourceMode, RouterModelEntry, ServerProfile,
};
use crate::discovery::{
    discover_binaries, discover_cached_models, infer_family_and_quant, shorten_home, CacheOrigin,
    CachedModel, DiscoveredBinary,
};
use crate::flatpak::is_running_in_flatpak;
use crate::gpu::{discover_gpus, GpuDevice};
use crate::hf::{download_hf_repo_to_local, search_hf_gguf_models, HfModelHit};
use crate::runner::{
    build_launch_plan, connect_host_for, request_remote_model_switch, request_remote_unload,
    resolve_binary_path, ProcessManager, RuntimeEvent, ServerStatus,
};
use adw::prelude::*;
use async_channel::Sender;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::thread;

const MAX_LOG_LINES: usize = 1200;

const SHORTCUTS_UI_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<interface>
  <object class="GtkShortcutsWindow" id="shortcuts_window">
    <property name="modal">1</property>
    <child>
      <object class="GtkShortcutsSection">
        <property name="section-name">shortcuts</property>
        <property name="max-height">12</property>
        <child>
          <object class="GtkShortcutsGroup">
            <property name="title">Sunucu ve Profil Yönetimi</property>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Yeni Sunucu Profili Oluştur</property>
                <property name="accelerator">&lt;Primary&gt;n</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Seçili Sunucuyu Başlat / Durdur</property>
                <property name="accelerator">&lt;Primary&gt;r</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Çevrimiçi Hugging Face Hub GGUF Ara</property>
                <property name="accelerator">&lt;Primary&gt;f</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Yapılandırmayı Diske Kaydet</property>
                <property name="accelerator">&lt;Primary&gt;s</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Hugging Face, Önbellek ve Yol Ayarları</property>
                <property name="accelerator">&lt;Primary&gt;comma</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Klavye Kısayolları</property>
                <property name="accelerator">&lt;Primary&gt;question</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Uygulamadan Çık (Sunucuları Temiz Kapatır)</property>
                <property name="accelerator">&lt;Primary&gt;q</property>
              </object>
            </child>
          </object>
        </child>
        <child>
          <object class="GtkShortcutsGroup">
            <property name="title">Sekmeler</property>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Yapılandırma Sekmesi</property>
                <property name="accelerator">&lt;Primary&gt;1</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Model Kütüphanesi Sekmesi</property>
                <property name="accelerator">&lt;Primary&gt;2</property>
              </object>
            </child>
            <child>
              <object class="GtkShortcutsShortcut">
                <property name="title">Günlük ve İzleme Sekmesi</property>
                <property name="accelerator">&lt;Primary&gt;3</property>
              </object>
            </child>
          </object>
        </child>
      </object>
    </child>
  </object>
</interface>
"#;

#[derive(Clone)]
struct ChoiceCombo {
    row: adw::ComboRow,
    values: Vec<&'static str>,
}

impl ChoiceCombo {
    fn new(title: &str, subtitle: &str, items: &[(&'static str, &'static str)]) -> Self {
        let labels: Vec<&str> = items.iter().map(|(_, label)| *label).collect();
        let values: Vec<&'static str> = items.iter().map(|(val, _)| *val).collect();
        let list = gtk::StringList::new(&labels);
        let row = adw::ComboRow::builder()
            .use_markup(false)
            .title(title)
            .subtitle(subtitle)
            .model(&list)
            .build();
        Self { row, values }
    }

    fn current_value(&self) -> &'static str {
        let idx = self.row.selected() as usize;
        self.values.get(idx).copied().unwrap_or(self.values[0])
    }

    fn set_by_value(&self, val: &str) {
        let pos = self
            .values
            .iter()
            .position(|v| v.eq_ignore_ascii_case(val.trim()))
            .unwrap_or(0);
        self.row.set_selected(pos as u32);
    }
}

fn make_boxed_listbox() -> gtk::ListBox {
    let lb = gtk::ListBox::new();
    lb.set_selection_mode(gtk::SelectionMode::None);
    lb.add_css_class("boxed-list");
    lb
}

fn preferred_user_bin_dir() -> Option<PathBuf> {
    dirs::home_dir().map(|h| {
        let local_bin = h.join(".local/bin");
        if local_bin.is_dir() {
            local_bin
        } else {
            let home_bin = h.join("bin");
            if home_bin.is_dir() {
                home_bin
            } else {
                local_bin
            }
        }
    })
}

fn format_primary_model_summary(p: &ServerProfile) -> String {
    match p.source_mode {
        ModelSourceMode::HuggingFace => {
            let r = p.hf_repo.trim();
            if r.is_empty() {
                if p.engine == EngineKind::LlamaServer {
                    "Belirtilmedi — llama-server WebUI model seçici kullanılır".to_string()
                } else {
                    "Henüz HF deposu seçilmedi".to_string()
                }
            } else {
                format!("HF Deposu: {r}")
            }
        }
        ModelSourceMode::LocalPath => {
            let l = p.local_model_path.trim();
            if l.is_empty() {
                if p.engine == EngineKind::LlamaServer {
                    "Belirtilmedi — llama-server WebUI model seçici kullanılır".to_string()
                } else {
                    "Henüz yerel model seçilmedi — 'Model Kütüphanesi' sekmesinden seçin".to_string()
                }
            } else {
                let fname = Path::new(l)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(l);
                format!("{fname} ({})", shorten_home(Path::new(l)))
            }
        }
        ModelSourceMode::MultiModelRouter => {
            format!("Çoklu-LLM Router ({} şablon modeli)", p.router_models.len())
        }
    }
}

fn format_draft_summary(p: &ServerProfile) -> String {
    let st = p.llama.spec_type.trim();
    if st == "none" {
        return "Kapalı (--spec-type none)".to_string();
    }
    if !p.llama.draft_model_path.trim().is_empty() {
        let fname = Path::new(p.llama.draft_model_path.trim())
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(p.llama.draft_model_path.trim());
        let mode_lbl = if st.is_empty() || st == "auto" {
            "otomatik"
        } else {
            st
        };
        return format!("Aktif Taslak: {fname} (kip: {mode_lbl})");
    }
    if !p.llama.draft_hf_repo.trim().is_empty() {
        return format!("Aktif HF Taslak: {}", p.llama.draft_hf_repo.trim());
    }
    if st == "default" {
        return "Aktif: Varsayılan N-Gram (--spec-default)".to_string();
    }
    if !st.is_empty() && st != "auto" {
        return format!("Aktif Kip: {st}");
    }
    "İsteğe bağlı — küçük taslak GGUF modeli, EAGLE-3, MTP, DFlash2 veya N-Gram seçmek için açın"
        .to_string()
}

fn sync_profile_model_metadata(
    p: &mut ServerProfile,
    hint_text: &str,
    explicit_quant: Option<&str>,
    explicit_poly_fam: Option<&str>,
    explicit_strata_fam: Option<&str>,
) {
    let (inf_poly, inf_strata, inf_quant) = infer_family_and_quant(hint_text);

    let resolved_quant = explicit_quant
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or(inf_quant)
        .or_else(|| {
            let path = Path::new(hint_text.trim());
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "gguf" || ext == "strata" {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            } else {
                None
            }
        });

    if let Some(q) = resolved_quant {
        p.polystrata.model_tag = q.clone();
        p.strata.model_tag = q;
    }
    if let Some(pf) = explicit_poly_fam.or(inf_poly) {
        p.polystrata.family = pf.to_string();
    }
    if let Some(sf) = explicit_strata_fam.or(inf_strata) {
        p.strata.family = sf.to_string();
    }
}

fn attach_file_picker<W: IsA<gtk::Window> + Clone + 'static>(
    row: &adw::EntryRow,
    parent: &W,
    dialog_title: &str,
    default_dir_hint: Option<PathBuf>,
    filters_spec: &[(&str, &[&str])],
) {
    let btn = gtk::Button::builder()
        .icon_name("document-open-symbolic")
        .tooltip_text(dialog_title)
        .focus_on_click(false)
        .valign(gtk::Align::Center)
        .build();
    btn.add_css_class("flat");
    row.add_suffix(&btn);

    let row_c = row.clone();
    let parent_c = parent.clone();
    let title_s = dialog_title.to_string();
    let owned_filters: Vec<(String, Vec<String>)> = filters_spec
        .iter()
        .map(|(name, pats)| {
            (
                (*name).to_string(),
                pats.iter().map(|p| (*p).to_string()).collect(),
            )
        })
        .collect();

    btn.connect_clicked(move |_| {
        let dlg = gtk::FileDialog::builder()
            .title(&title_s)
            .modal(true)
            .build();

        let cur_text = row_c.text().to_string();
        let start_dir = if !cur_text.trim().is_empty() {
            let p = expand_tilde(&cur_text);
            if p.is_dir() {
                Some(p)
            } else {
                p.parent().map(|pp| pp.to_path_buf())
            }
        } else {
            default_dir_hint.clone()
        };

        if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
            let gfile = gtk::gio::File::for_path(dir);
            dlg.set_initial_folder(Some(&gfile));
        }

        if !owned_filters.is_empty() {
            let store = gtk::gio::ListStore::new::<gtk::FileFilter>();
            for (fname, globs) in &owned_filters {
                let f = gtk::FileFilter::new();
                f.set_name(Some(fname));
                for g in globs {
                    f.add_pattern(g);
                }
                store.append(&f);
            }
            dlg.set_filters(Some(&store));
        }

        let row_in = row_c.clone();
        dlg.open(Some(&parent_c), gtk::gio::Cancellable::NONE, move |res| {
            if let Ok(file) = res {
                if let Some(path) = file.path() {
                    row_in.set_text(&path.display().to_string());
                }
            }
        });
    });
}

fn attach_folder_picker<W: IsA<gtk::Window> + Clone + 'static>(
    row: &adw::EntryRow,
    parent: &W,
    dialog_title: &str,
    default_dir_hint: Option<PathBuf>,
) {
    let btn = gtk::Button::builder()
        .icon_name("folder-open-symbolic")
        .tooltip_text(dialog_title)
        .focus_on_click(false)
        .valign(gtk::Align::Center)
        .build();
    btn.add_css_class("flat");
    row.add_suffix(&btn);

    let row_c = row.clone();
    let parent_c = parent.clone();
    let title_s = dialog_title.to_string();

    btn.connect_clicked(move |_| {
        let dlg = gtk::FileDialog::builder()
            .title(&title_s)
            .modal(true)
            .build();

        let cur_text = row_c.text().to_string();
        let start_dir = if !cur_text.trim().is_empty() {
            let p = expand_tilde(&cur_text);
            if p.is_dir() {
                Some(p)
            } else {
                p.parent().map(|pp| pp.to_path_buf())
            }
        } else {
            default_dir_hint.clone()
        };

        if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
            let gfile = gtk::gio::File::for_path(dir);
            dlg.set_initial_folder(Some(&gfile));
        }

        let row_in = row_c.clone();
        dlg.select_folder(Some(&parent_c), gtk::gio::Cancellable::NONE, move |res| {
            if let Ok(file) = res {
                if let Some(path) = file.path() {
                    row_in.set_text(&path.display().to_string());
                }
            }
        });
    });
}

fn attach_clear_button(row: &adw::EntryRow, tooltip: &str) {
    let btn = gtk::Button::builder()
        .icon_name("edit-clear-symbolic")
        .tooltip_text(tooltip)
        .focus_on_click(false)
        .valign(gtk::Align::Center)
        .build();
    btn.add_css_class("flat");
    let row_c = row.clone();
    btn.connect_clicked(move |_| {
        row_c.set_text("");
    });
    row.add_suffix(&btn);
}

pub struct ProfileRuntime {
    pub status: ServerStatus,
    pub pid: Option<u32>,
    pub logs: VecDeque<String>,
    pub live_models: Vec<String>,
}

impl Default for ProfileRuntime {
    fn default() -> Self {
        Self {
            status: ServerStatus::Stopped,
            pid: None,
            logs: VecDeque::new(),
            live_models: Vec::new(),
        }
    }
}

pub struct AppState {
    pub config: AppConfig,
    pub selected_idx: usize,
    pub gpus: Vec<GpuDevice>,
    pub binaries: Vec<DiscoveredBinary>,
    pub cached_models: Vec<CachedModel>,
    pub runtimes: HashMap<String, ProfileRuntime>,
}

impl AppState {
    pub fn current_profile(&self) -> Option<&ServerProfile> {
        self.config.profiles.get(self.selected_idx)
    }

    pub fn current_profile_mut(&mut self) -> Option<&mut ServerProfile> {
        self.config.profiles.get_mut(self.selected_idx)
    }

    pub fn status_of(&self, id: &str) -> ServerStatus {
        self.runtimes
            .get(id)
            .map(|r| r.status.clone())
            .unwrap_or(ServerStatus::Stopped)
    }
}

pub fn build_ui(app: &adw::Application) {
    let (tx, rx) = async_channel::unbounded::<RuntimeEvent>();
    let runner = ProcessManager::new(tx.clone());

    let mut cfg = AppConfig::load();
    crate::i18n::init(&cfg.settings.ui_language);
    let initial_binaries = discover_binaries(&cfg.settings);
    let initial_cached_models = discover_cached_models(&cfg.settings, None);

    for prof in &mut cfg.profiles {
        if prof.binary_override.trim().is_empty() {
            if let Some(first_bin) = initial_binaries.iter().find(|b| b.engine == prof.engine) {
                prof.binary_override = first_bin.full_path.display().to_string();
            }
        }
        if prof.local_model_path.trim().is_empty() {
            if let Some(first_gguf) = initial_cached_models
                .iter()
                .find(|m| !m.is_safetensors_only && m.origin != CacheOrigin::PolyStrataConfig)
            {
                let p_str = first_gguf.local_path.display().to_string();
                let hint = format!("{} {}", first_gguf.display_title, p_str);
                prof.local_model_path = p_str;
                sync_profile_model_metadata(
                    prof,
                    &hint,
                    first_gguf.quant_tag.as_deref(),
                    first_gguf.inferred_poly_family,
                    first_gguf.inferred_strata_family,
                );
            }
        }
    }

    let first_llama_bin = cfg
        .profiles
        .iter()
        .find(|p| p.engine == EngineKind::LlamaServer)
        .map(|p| {
            resolve_binary_path(
                &p.binary_override,
                &cfg.settings.llama_server_bin,
                "llama-server",
                &cfg.settings,
            )
        })
        .unwrap_or_else(|| cfg.settings.llama_server_bin.clone());
    let initial_gpus = discover_gpus(Some(&first_llama_bin), cfg.settings.flatpak_host_spawn);

    let state = Rc::new(RefCell::new(AppState {
        config: cfg,
        selected_idx: 0,
        gpus: initial_gpus,
        binaries: initial_binaries,
        cached_models: initial_cached_models,
        runtimes: HashMap::new(),
    }));
    let updating_ui = Rc::new(Cell::new(false));
    let combo_bin_paths: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
    let current_json_preview: Rc<RefCell<Option<(PathBuf, String)>>> = Rc::new(RefCell::new(None));

    let bin_dir_hint = preferred_user_bin_dir();
    let home_dir_hint = dirs::home_dir();
    let hf_cache_hint = dirs::home_dir()
        .map(|h| h.join(".cache/huggingface/hub"))
        .filter(|d| d.is_dir())
        .or_else(|| dirs::cache_dir().map(|c| c.join("huggingface/hub")));

    let toast_overlay = adw::ToastOverlay::new();
    let split_view = adw::NavigationSplitView::new();
    split_view.set_min_sidebar_width(265.0);
    split_view.set_max_sidebar_width(330.0);
    toast_overlay.set_child(Some(&split_view));

    if let Some(display) = gtk::gdk::Display::default() {
        let theme = gtk::IconTheme::for_display(&display);
        for cand in [
            PathBuf::from("data/icons"),
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join("data/icons")))
                .unwrap_or_default(),
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().and_then(|d| d.parent()).map(|d| d.join("share/icons")))
                .unwrap_or_default(),
        ] {
            if cand.is_dir() {
                theme.add_search_path(&cand);
            }
        }
    }
    gtk::Window::set_default_icon_name("io.github.oerisen.LlmConductor");

    let window = adw::ApplicationWindow::builder()
        .application(app)
        .title("LLM Conductor")
        .default_width(1140)
        .default_height(780)
        .content(&toast_overlay)
        .build();
    window.set_size_request(360, 480);

    // ==================== KENAR ÇUBUĞU (SUNUCU PROFİLLERİ) ====================
    let sidebar_toolbar = adw::ToolbarView::new();
    let sidebar_header = adw::HeaderBar::new();
    sidebar_header.set_title_widget(Some(&adw::WindowTitle::new("LLM Conductor", "Sunucular")));

    let add_profile_btn = gtk::Button::builder()
        .icon_name("list-add-symbolic")
        .tooltip_text("Yeni Sunucu Profili (Ctrl+N)")
        .action_name("app.new-profile")
        .build();
    sidebar_header.pack_start(&add_profile_btn);

    let primary_menu = gtk::gio::Menu::new();
    primary_menu.append(
        Some("Çevrimiçi Hugging Face Hub Ara…"),
        Some("app.hf-search"),
    );
    primary_menu.append(Some("Genel HF ve Yol Ayarları…"), Some("app.preferences"));
    primary_menu.append(Some(tr("Yapılandırmayı Kaydet")), Some("app.save-config"));
    primary_menu.append(Some("Klavye Kısayolları"), Some("app.shortcuts"));
    primary_menu.append(Some(tr("Yardım ve Hızlı Başlangıç")), Some("app.help"));
    primary_menu.append(Some(tr("Eğitime Destek Ol…")), Some("app.donate"));
    primary_menu.append(Some(tr("LLM Conductor Hakkında")), Some("app.about"));

    let menu_btn = gtk::MenuButton::builder()
        .icon_name("open-menu-symbolic")
        .tooltip_text("Ana Menü")
        .menu_model(&primary_menu)
        .build();
    sidebar_header.pack_end(&menu_btn);
    sidebar_toolbar.add_top_bar(&sidebar_header);

    let profile_listbox = gtk::ListBox::new();
    profile_listbox.set_selection_mode(gtk::SelectionMode::Single);
    profile_listbox.add_css_class("navigation-sidebar");

    let sidebar_scroll = gtk::ScrolledWindow::builder()
        .hscrollbar_policy(gtk::PolicyType::Never)
        .vexpand(true)
        .child(&profile_listbox)
        .build();
    sidebar_toolbar.set_content(Some(&sidebar_scroll));

    let batch_bar = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    batch_bar.set_margin_top(6);
    batch_bar.set_margin_bottom(6);
    batch_bar.set_margin_start(8);
    batch_bar.set_margin_end(8);

    let start_batch_btn = gtk::Button::builder()
        .label("Seçilileri Başlat")
        .tooltip_text("'Toplu Başlatmaya Dahil Et' işaretli sunucuları birlikte başlatır")
        .hexpand(true)
        .build();
    start_batch_btn.add_css_class("flat");

    let stop_all_btn = gtk::Button::builder()
        .label("Tümünü Durdur")
        .tooltip_text("Çalışan tüm sunuculara SIGTERM gönderir")
        .hexpand(true)
        .build();
    stop_all_btn.add_css_class("flat");

    batch_bar.append(&start_batch_btn);
    batch_bar.append(&stop_all_btn);
    sidebar_toolbar.add_bottom_bar(&batch_bar);

    let sidebar_page = adw::NavigationPage::new(&sidebar_toolbar, "Sunucular");
    split_view.set_sidebar(Some(&sidebar_page));

    // ==================== ANA PANEL VE 3 YALIN SEKME (GNOME HIG) ====================
    let content_toolbar = adw::ToolbarView::new();
    let content_header = adw::HeaderBar::new();

    let view_stack = adw::ViewStack::new();
    let view_switcher = adw::ViewSwitcher::builder()
        .stack(&view_stack)
        .policy(adw::ViewSwitcherPolicy::Wide)
        .build();
    content_header.set_title_widget(Some(&view_switcher));

    let toggle_run_btn = gtk::Button::builder()
        .label("Başlat")
        .tooltip_text("Seçili sunucuyu başlat veya durdur (Ctrl+R)")
        .build();
    toggle_run_btn.add_css_class("suggested-action");
    content_header.pack_end(&toggle_run_btn);

    let open_webui_btn = gtk::Button::builder()
        .icon_name("web-browser-symbolic")
        .tooltip_text("Sunucu Web Arayüzünü Tarayıcıda Aç")
        .build();
    content_header.pack_end(&open_webui_btn);

    let duplicate_profile_btn = gtk::Button::builder()
        .icon_name("edit-copy-symbolic")
        .tooltip_text("Profili Yeni Portla Çoğalt")
        .build();
    duplicate_profile_btn.add_css_class("flat");
    content_header.pack_start(&duplicate_profile_btn);

    let delete_profile_btn = gtk::Button::builder()
        .icon_name("user-trash-symbolic")
        .tooltip_text("Bu Profili Sil")
        .build();
    delete_profile_btn.add_css_class("flat");
    content_header.pack_start(&delete_profile_btn);

    content_toolbar.add_top_bar(&content_header);

    let conflict_banner = adw::Banner::new("");
    conflict_banner.set_use_markup(false);
    conflict_banner.set_revealed(false);
    content_toolbar.add_top_bar(&conflict_banner);

    let security_banner = adw::Banner::new("");
    security_banner.set_use_markup(false);
    security_banner.set_revealed(false);
    content_toolbar.add_top_bar(&security_banner);

    let bottom_switcher = adw::ViewSwitcherBar::builder().stack(&view_stack).build();
    content_toolbar.add_bottom_bar(&bottom_switcher);

    let narrow_bp = adw::Breakpoint::new(adw::BreakpointCondition::new_length(
        adw::BreakpointConditionLengthType::MaxWidth,
        780.0,
        adw::LengthUnit::Sp,
    ));
    narrow_bp.add_setter(&split_view, "collapsed", Some(&true.to_value()));
    narrow_bp.add_setter(&bottom_switcher, "reveal", Some(&true.to_value()));
    narrow_bp.add_setter(&view_switcher, "visible", Some(&false.to_value()));
    window.add_breakpoint(narrow_bp);

    // =========================================================================
    // SEKME 1: YAPILANDIRMA (Kademeli Açıklama — Yalnızca Temel Satırlar Açık)
    // =========================================================================
    let tab_config = adw::PreferencesPage::new();

    // --- GRUP 1: SUNUCU VE İKİLİ (4 Temel Satır + 1 Daraltılmış Çekmece) ---
    let grp_identity = adw::PreferencesGroup::builder()
        .title("Sunucu ve İkili")
        .description("Motoru ve çalıştırılabilir ikiliyi seçin; ağ ve özel yol ayarları alt çekmecededir.")
        .build();

    let rescan_bins_btn = gtk::Button::builder()
        .icon_name("view-refresh-symbolic")
        .label("İkilileri Tara")
        .tooltip_text("~/.local/bin, ~/bin ve PATH içindeki ikilileri yeniden tarar")
        .build();
    rescan_bins_btn.add_css_class("flat");
    grp_identity.set_header_suffix(Some(&rescan_bins_btn));

    let name_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Profil Adı")
        .build();

    let engine_list = gtk::StringList::new(&[
        EngineKind::LlamaServer.label(),
        EngineKind::Strata.label(),
        EngineKind::PolyStrata.label(),
    ]);
    let engine_row = adw::ComboRow::builder()
        .use_markup(false)
        .title("Sunucu Motoru")
        .model(&engine_list)
        .build();

    let discovered_bin_combo = adw::ComboRow::builder()
        .use_markup(false)
        .title("Çalıştırılacak İkili")
        .subtitle("~/.local/bin, ~/bin ve PATH üzerinden otomatik keşfedilir")
        .build();

    let port_row = adw::SpinRow::with_range(1.0, 65535.0, 1.0);
    port_row.set_use_markup(false);
    port_row.set_title("Dinleme Portu");
    port_row.set_subtitle("http://127.0.0.1:9931/v1");

    let copy_url_inline_btn = gtk::Button::builder()
        .icon_name("edit-copy-symbolic")
        .tooltip_text("OpenAI /v1 adresini panoya kopyala")
        .focus_on_click(false)
        .valign(gtk::Align::Center)
        .build();
    copy_url_inline_btn.add_css_class("flat");
    port_row.add_suffix(&copy_url_inline_btn);

    let net_paths_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Ağ Adresi, API Anahtarı ve Özel Yollar")
        .subtitle("Host, kimlik doğrulama, özel ikili dosyası, çalışma dizini ve toplu başlatma")
        .build();

    let host_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Dinleme Adresi (Host — örn: 127.0.0.1 veya 0.0.0.0)")
        .build();

    let api_key_row = adw::PasswordEntryRow::builder()
        .use_markup(false)
        .title("API Anahtarı (İsteğe Bağlı)")
        .build();

    let bin_override_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Özel İkili Dosya Yolu")
        .build();
    attach_file_picker(
        &bin_override_row,
        &window,
        "Çalıştırılacak İkili Dosyayı Seçin",
        bin_dir_hint.clone(),
        &[],
    );

    let working_dir_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Çalışma / Proje Dizini (İsteğe Bağlı)")
        .build();
    attach_folder_picker(
        &working_dir_row,
        &window,
        "Sunucu Çalışma / Veri Dizinini Seçin",
        home_dir_hint.clone(),
    );

    let batch_switch = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Toplu Başlatmaya Dahil Et")
        .subtitle("Kenar çubuğundaki 'Seçilileri Başlat' düğmesiyle birlikte başlatılır")
        .build();

    net_paths_exp.add_row(&host_row);
    net_paths_exp.add_row(&api_key_row);
    net_paths_exp.add_row(&bin_override_row);
    net_paths_exp.add_row(&working_dir_row);
    net_paths_exp.add_row(&batch_switch);

    grp_identity.add(&name_row);
    grp_identity.add(&engine_row);
    grp_identity.add(&discovered_bin_combo);
    grp_identity.add(&port_row);
    grp_identity.add(&net_paths_exp);
    tab_config.add(&grp_identity);

    // --- GRUP 2: MODEL VE TASLAK (DRAFT) SEÇİMİ ---
    let grp_source = adw::PreferencesGroup::builder()
        .title("Model ve Taslak")
        .description("Ana modeli ve isteğe bağlı taslak (draft) modelini belirleyin veya Model Kütüphanesi sekmesinden tek tıkla seçin.")
        .build();

    let model_hdr_box = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    let open_library_btn = gtk::Button::builder()
        .icon_name("folder-open-symbolic")
        .label("Önbellekten Seç")
        .tooltip_text("Yerel Hugging Face ve llama.cpp önbellek kütüphanesini açar")
        .build();
    open_library_btn.add_css_class("flat");

    let search_hf_hdr_btn = gtk::Button::builder()
        .icon_name("system-search-symbolic")
        .label("HF Hub Ara")
        .tooltip_text("Çevrimiçi Hugging Face Hub üzerinde GGUF ara (Ctrl+F)")
        .action_name("app.hf-search")
        .build();
    search_hf_hdr_btn.add_css_class("flat");

    model_hdr_box.append(&open_library_btn);
    model_hdr_box.append(&search_hf_hdr_btn);
    grp_source.set_header_suffix(Some(&model_hdr_box));

    let source_mode_list = gtk::StringList::new(&[
        "Hugging Face Deposu (-hf org/repo:quant)",
        "Yerel Dosya / Önbellek Yolu (.gguf, .strata, .json)",
        "Çoklu-LLM Router Modu (--models-preset / --switch-on-request)",
    ]);
    let source_mode_row = adw::ComboRow::builder()
        .use_markup(false)
        .title("Model Kaynağı")
        .model(&source_mode_list)
        .build();

    let hf_repo_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Hugging Face Deposu (örn: ggml-org/Qwen3.8-27B-GGUF:Q4_K_M)")
        .build();

    let pull_hf_btn = gtk::Button::builder()
        .icon_name("folder-download-symbolic")
        .tooltip_text("Depoyu yerel önbelleğe indir ve Yerel Dosya kipine bağla")
        .focus_on_click(false)
        .valign(gtk::Align::Center)
        .build();
    pull_hf_btn.add_css_class("flat");
    hf_repo_row.add_suffix(&pull_hf_btn);
    attach_clear_button(&hf_repo_row, "HF deposunu temizle (boş bırakılırsa -hf gönderilmez)");

    let local_path_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Yerel Model Dosyası (.gguf, .strata, .json)")
        .build();
    attach_file_picker(
        &local_path_row,
        &window,
        "Yerel Model Dosyası Seçin (.gguf, .strata, .json)",
        hf_cache_hint.clone(),
        &[(
            "LLM Model ve Yapılandırma (*.gguf, *.strata, *.json)",
            &["*.gguf", "*.GGUF", "*.strata", "*.json"],
        )],
    );
    attach_clear_button(&local_path_row, "Yerel model yolunu temizle (boş bırakılırsa -m gönderilmez)");
    attach_folder_picker(
        &local_path_row,
        &window,
        "Model Shard veya Pack Klasörü Seçin",
        home_dir_hint.clone(),
    );

    let kv_types = &[
        ("auto", "Varsayılan (bayrak gönderilmez)"),
        ("f32", "f32 — 32-bit Kayan Nokta"),
        ("f16", "f16 — 16-bit Kayan Nokta"),
        ("bf16", "bf16 — Brain Float 16"),
        ("q8_0", "q8_0 — 8-bit Niceleme (Düşük Kayıp)"),
        ("q5_1", "q5_1 — 5-bit Niceleme (Yüksek Hassasiyet)"),
        ("q5_0", "q5_0 — 5-bit Niceleme"),
        ("q4_1", "q4_1 — 4-bit Niceleme (Yüksek Hassasiyet)"),
        ("q4_0", "q4_0 — 4-bit Niceleme (Yarı VRAM)"),
        ("iq4_nl", "iq4_nl — Doğrusal Olmayan 4-bit"),
    ];

    // llama-server Spekülatif Çözümleme ve Taslak (Draft) Çekmecesi (Daraltılmış + Özet Altbaşlıklı)
    let llama_draft_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Spekülatif Çözümleme ve Taslak Model (Draft / N-Gram)")
        .subtitle("İsteğe bağlı — küçük taslak GGUF modeli, EAGLE-3, MTP, DFlash2 veya N-Gram")
        .build();

    let clear_draft_btn = gtk::Button::builder()
        .icon_name("edit-clear-symbolic")
        .tooltip_text("Taslak model seçimini temizle")
        .focus_on_click(false)
        .valign(gtk::Align::Center)
        .build();
    clear_draft_btn.add_css_class("flat");
    llama_draft_exp.add_suffix(&clear_draft_btn);

    let llama_spec_type_combo = ChoiceCombo::new(
        "Spekülatif Kip (--spec-type)",
        "İsteğe bağlı — 'Belirtilmedi' seçiliyken --spec-type bayrağı gönderilmez",
        &[
            ("auto", "Belirtilmedi (bayrak gönderilmez)"),
            ("default", "default — Taslak Modelsiz Varsayılan N-Gram (--spec-default)"),
            ("none", "none — Spekülatif Çözümleme Kapalı"),
            ("draft-simple", "draft-simple — Harici Taslak Model (.gguf)"),
            ("draft-eagle3", "draft-eagle3 — EAGLE-3 Taslak Modeli"),
            ("draft-mtp", "draft-mtp — Yerleşik MTP (Çoklu Token Tahmini)"),
            ("draft-dflash", "draft-dflash — DFlash Blok Difüzyon Drafter"),
            ("draft-dflash2", "draft-dflash2 — DFlash2 Drafter"),
            ("draft-dspark", "draft-dspark — DSpark Drafter"),
            ("draft-lilicorr", "draft-lilicorr — LiliCorr Drafter"),
            ("ngram-mod", "ngram-mod — Taslak Modelsiz Hızlı N-Gram Mod"),
            ("ngram-cache", "ngram-cache — Taslak Modelsiz Dinamik N-Gram Önbelleği"),
            ("ngram-simple", "ngram-simple — Taslak Modelsiz Basit N-Gram"),
            ("ngram-map-k", "ngram-map-k — Taslak Modelsiz Anahtar Eşlemeli N-Gram"),
            ("ngram-map-k4v", "ngram-map-k4v — Taslak Modelsiz K4V Eşlemeli N-Gram"),
        ],
    );

    let llama_draft_model_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Yerel Taslak Model (--model-draft .gguf)")
        .build();
    attach_file_picker(
        &llama_draft_model_row,
        &window,
        "Taslak (Draft) GGUF Model Dosyası Seçin",
        hf_cache_hint.clone(),
        &[("GGUF Taslak Model (*.gguf)", &["*.gguf", "*.GGUF"])],
    );
    attach_clear_button(&llama_draft_model_row, "Yerel taslak yolunu temizle");

    let llama_draft_hf_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("HF Taslak Model Deposu (--hf-repo-draft org/repo:quant)")
        .build();
    attach_clear_button(&llama_draft_hf_row, "HF taslak deposunu temizle");

    let llama_draft_dev_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Taslak Aygıtı (--device-draft, örn: Vulkan0, SYCL0, CPU)")
        .build();

    let llama_draft_ngl_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Taslak GPU Katmanları (--gpu-layers-draft: auto, all, 0 veya sayı)")
        .build();

    let llama_draft_nmax_row = adw::SpinRow::with_range(0.0, 128.0, 1.0);
    llama_draft_nmax_row.set_use_markup(false);
    llama_draft_nmax_row.set_title("Azami Taslak Token (--spec-draft-n-max)");
    llama_draft_nmax_row.set_subtitle("0 = varsayılan · Adım başına üretilecek en fazla aday token (örn: 16)");

    let llama_draft_nmin_row = adw::SpinRow::with_range(0.0, 64.0, 1.0);
    llama_draft_nmin_row.set_use_markup(false);
    llama_draft_nmin_row.set_title("Asgari Taslak Token (--spec-draft-n-min)");
    llama_draft_nmin_row.set_subtitle("0 = varsayılan · Doğrulanacak en az aday token sayısı");

    let llama_draft_pmin_row = adw::SpinRow::with_range(0.0, 1.0, 0.05);
    llama_draft_pmin_row.set_use_markup(false);
    llama_draft_pmin_row.set_digits(2);
    llama_draft_pmin_row.set_title("Taslak Güven Eşiği (--spec-draft-p-min)");
    llama_draft_pmin_row.set_subtitle("0.00 = varsayılan (~0.75)");

    llama_draft_exp.add_row(&llama_spec_type_combo.row);
    llama_draft_exp.add_row(&llama_draft_model_row);
    llama_draft_exp.add_row(&llama_draft_hf_row);
    llama_draft_exp.add_row(&llama_draft_dev_row);
    llama_draft_exp.add_row(&llama_draft_ngl_row);
    llama_draft_exp.add_row(&llama_draft_nmax_row);
    llama_draft_exp.add_row(&llama_draft_nmin_row);
    llama_draft_exp.add_row(&llama_draft_pmin_row);

    let llama_draft_sampling_combo = ChoiceCombo::new(
        "Taslak Örnekleme Yöntemi (--spec-draft-sampling)",
        "Taslak aday token seçim stratejisi",
        &[
            ("greedy", "greedy — Açgözlü En Yüksek Olasılık (Varsayılan)"),
            ("probabilistic", "probabilistic — Olasılıksal Örnekleme"),
        ],
    );
    let llama_draft_backend_samp_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("GPU Arka Ucunda Taslak Örnekleme")
        .subtitle("Kapatıldığında --no-spec-draft-backend-sampling eklenir")
        .build();
    let llama_draft_psplit_row = adw::SpinRow::with_range(0.0, 1.0, 0.05);
    llama_draft_psplit_row.set_use_markup(false);
    llama_draft_psplit_row.set_digits(2);
    llama_draft_psplit_row.set_title("Spekülatif Dallanma Olasılığı (--spec-draft-p-split)");

    let llama_draft_ctx_row = adw::SpinRow::with_range(0.0, 262144.0, 1024.0);
    llama_draft_ctx_row.set_use_markup(false);
    llama_draft_ctx_row.set_title("Taslak Bağlam Boyutu (--ctx-size-draft, 0 = otomatik)");

    let llama_draft_cache_k_combo = ChoiceCombo::new(
        "Taslak KV Anahtar Türü (--cache-type-k-draft)",
        "Taslak model K önbellek veri tipi",
        kv_types,
    );
    let llama_draft_cache_v_combo = ChoiceCombo::new(
        "Taslak KV Değer Türü (--cache-type-v-draft)",
        "Taslak model V önbellek veri tipi",
        kv_types,
    );
    let llama_draft_ncmoe_row = adw::SpinRow::with_range(0.0, 128.0, 1.0);
    llama_draft_ncmoe_row.set_use_markup(false);
    llama_draft_ncmoe_row.set_title("CPU'da Tutulacak Taslak MoE Katmanı (--n-cpu-moe-draft)");

    let llama_spec_replace_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Kelime Dağarcığı Eşleme (--spec-replace HEDEF TASLAK)")
        .build();
    llama_draft_exp.add_row(&llama_draft_sampling_combo.row);
    llama_draft_exp.add_row(&llama_draft_backend_samp_row);
    llama_draft_exp.add_row(&llama_draft_psplit_row);
    llama_draft_exp.add_row(&llama_draft_ctx_row);
    llama_draft_exp.add_row(&llama_draft_cache_k_combo.row);
    llama_draft_exp.add_row(&llama_draft_cache_v_combo.row);
    llama_draft_exp.add_row(&llama_draft_ncmoe_row);
    llama_draft_exp.add_row(&llama_spec_replace_row);

    // Router Genel Ayarları (Yalnızca MultiModelRouter kipinde görünür)
    let router_cfg_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Çoklu-LLM Router Sınırları (--models-dir, --models-max)")
        .subtitle("Otomatik model keşif klasörü ve eşzamanlı yüklü model sınırı")
        .build();

    let models_dir_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Otomatik Keşif Klasörü (--models-dir)")
        .build();
    attach_folder_picker(
        &models_dir_row,
        &window,
        "Otomatik Model Keşif Klasörü Seçin",
        home_dir_hint.clone(),
    );

    let models_max_row = adw::SpinRow::with_range(1.0, 32.0, 1.0);
    models_max_row.set_use_markup(false);
    models_max_row.set_title("Bellekte Tutulacak Azami Model (--models-max)");

    let models_margin_row = adw::SpinRow::with_range(0.0, 32768.0, 256.0);
    models_margin_row.set_use_markup(false);
    models_margin_row.set_title("Router Bellek Marjı MiB (--models-memory-margin)");

    router_cfg_exp.add_row(&models_dir_row);
    router_cfg_exp.add_row(&models_max_row);
    router_cfg_exp.add_row(&models_margin_row);

    grp_source.add(&source_mode_row);
    grp_source.add(&hf_repo_row);
    grp_source.add(&local_path_row);
    grp_source.add(&llama_draft_exp);
    grp_source.add(&router_cfg_exp);
    tab_config.add(&grp_source);

    // Router Şablon Modelleri Listesi (Yalnızca MultiModelRouter seçiliyken açılır)
    let grp_preset_models = adw::PreferencesGroup::builder()
        .title("Router Şablon Modelleri (--models-preset INI)")
        .description("Model Kütüphanesi sekmesinden '+ Router' ile veya sağdaki düğmeyle ekleyin.")
        .build();

    let add_router_model_btn = gtk::Button::builder()
        .icon_name("list-add-symbolic")
        .label("Model Ekle")
        .build();
    add_router_model_btn.add_css_class("flat");
    grp_preset_models.set_header_suffix(Some(&add_router_model_btn));

    let router_models_list = make_boxed_listbox();
    grp_preset_models.add(&router_models_list);
    tab_config.add(&grp_preset_models);

    // --- GRUP 3: DONANIM GPU, BAĞLAM VE MOTOR ÇEKMECELERİ ---
    let grp_hw = adw::PreferencesGroup::builder()
        .title("Donanım GPU, Bağlam ve Motor Ayarları")
        .description("Kullanılacak GPU kartlarını ve bağlam penceresini seçin; motora özgü ayrıntılı ayarlar alt çekmecelerdedir.")
        .build();

    let refresh_gpu_btn = gtk::Button::builder()
        .icon_name("view-refresh-symbolic")
        .label("GPU Yenile")
        .tooltip_text("Ekran kartı listesini yeniden algılar")
        .build();
    refresh_gpu_btn.add_css_class("flat");
    grp_hw.set_header_suffix(Some(&refresh_gpu_btn));

    let gpu_rows_list = make_boxed_listbox();
    gpu_rows_list.set_margin_bottom(8);
    grp_hw.add(&gpu_rows_list);

    let ctx_row = adw::SpinRow::with_range(0.0, 1048576.0, 4096.0);
    ctx_row.set_use_markup(false);
    ctx_row.set_title(tr("Bağlam Uzunluğu (-c / --max-context)"));
    ctx_row.set_subtitle("Hızlı seçim: 16K · 32K · 64K · 128K (0 = model varsayılanı)");

    let ctx_presets_box = gtk::Box::new(gtk::Orientation::Horizontal, 2);
    ctx_presets_box.set_valign(gtk::Align::Center);
    for (lbl, tokens) in [
        ("16K", 16384.0),
        ("32K", 32768.0),
        ("64K", 65536.0),
        ("128K", 131072.0),
    ] {
        let b = gtk::Button::builder()
            .label(lbl)
            .focus_on_click(false)
            .valign(gtk::Align::Center)
            .build();
        b.add_css_class("flat");
        let ctx_c = ctx_row.clone();
        b.connect_clicked(move |_| {
            ctx_c.set_value(tokens);
        });
        ctx_presets_box.append(&b);
    }
    ctx_row.add_suffix(&ctx_presets_box);
    grp_hw.add(&ctx_row);

    // --- ÇEKMECE A1: llama-server Bellek, KV ve Çoklu-GPU ---

    tab_config.add(&grp_hw);

    // --- GRUP 4: MOTOR SEÇENEKLERİ (Kademeli Açıklama) ---
    let grp_engine_opts = adw::PreferencesGroup::builder()
        .title("Motor Seçenekleri")
        .description("Seçili sunucu motoruna özgü bellek, KV önbellek ve çalışma ayarları")
        .build();

    let llama_mem_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title(tr("llama-server Bellek, KV Niceleme ve Çoklu-GPU"))
        .subtitle("--fit, --fit-ctx, --fit-target, Flash Attention, KV tipleri ve offload seçenekleri")
        .build();

    let llama_fit_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title(tr("Otomatik Bellek Sığdırma (--fit on)"))
        .subtitle("VRAM kapasitesine göre katman ve bağlamı otomatik dengeler (--fit-ctx'ten bağımsızdır)")
        .build();
    let llama_fit_ctx_enable_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title(tr("En Düşük Fit Bağlamı Gönder (--fit-ctx)"))
        .subtitle("Kapalıyken --fit-ctx bayrağı hiç gönderilmez (--fit'ten bağımsız)")
        .build();
    let llama_fit_ctx_row = adw::SpinRow::with_range(512.0, 262144.0, 512.0);
    llama_fit_ctx_row.set_use_markup(false);
    llama_fit_ctx_row.set_title("En Düşük Fit Bağlam Değeri (--fit-ctx N)");
    llama_fit_ctx_row.set_subtitle("Yalnızca yukarıdaki --fit-ctx anahtarı açıkken gönderilir");

    let llama_fit_target_row = adw::SpinRow::with_range(-1.0, 16384.0, 128.0);
    llama_fit_target_row.set_use_markup(false);
    llama_fit_target_row.set_title("Hedef VRAM Boşluğu MiB (--fit-target)");
    llama_fit_target_row.set_subtitle("-1 = bayrak gönderilmez (varsayılan 1024 MiB), 0 = boşluk bırakma");

    let llama_no_mmproj_offload_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Görsel Projektörü CPU'da Tut (--no-mmproj-offload)")
        .build();
    let llama_no_op_offload_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Operatör Aktarımını Kapat (--no-op-offload)")
        .build();

    let llama_fa_combo = ChoiceCombo::new(
        "Flash Attention (-fa)",
        "Uzun bağlamda bellek ve prefill hızını optimize eder",
        &[
            ("auto", "auto — Otomatik (Önerilen)"),
            ("on", "on — Zorla Açık"),
            ("off", "off — Kapalı"),
        ],
    );
    let llama_kv_unified_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Birleşik KV Havuzu (--kv-unified)")
        .build();
    let llama_cache_k_combo =
        ChoiceCombo::new("KV Anahtar Türü (--cache-type-k)", "K önbellek tipi", kv_types);
    let llama_cache_v_combo =
        ChoiceCombo::new("KV Değer Türü (--cache-type-v)", "V önbellek tipi", kv_types);

    let llama_ngl_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("GPU Katman Sayısı (-ngl: auto, all veya sayı)")
        .build();
    let llama_split_combo = ChoiceCombo::new(
        "Çoklu-GPU Bölme Kipi (--split-mode)",
        "Birden fazla ekran kartı seçildiğinde ağırlık paylaşımı",
        &[
            ("layer", "layer — Katman bazında böl (Varsayılan)"),
            ("tensor", "tensor — Tensor paralel böl (Git)"),
            ("row", "row — Satır bazında böl"),
            ("none", "none — Yalnızca tek GPU"),
        ],
    );
    let llama_tsplit_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Tensor Bölme Oranları (--tensor-split, örn: 3,1)")
        .build();
    let llama_dev_override_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Özel Aygıt Kimliği (--device, örn: Vulkan0, SYCL0, CUDA0)")
        .build();
    let no_mmproj_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Görsel Projektörü Atla (--no-mmproj)")
        .build();

    llama_mem_exp.add_row(&llama_fit_row);
    llama_mem_exp.add_row(&llama_fit_ctx_enable_row);
    llama_mem_exp.add_row(&llama_fit_ctx_row);
    llama_mem_exp.add_row(&llama_fit_target_row);
    llama_mem_exp.add_row(&llama_fa_combo.row);
    llama_mem_exp.add_row(&llama_kv_unified_row);
    llama_mem_exp.add_row(&llama_cache_k_combo.row);
    llama_mem_exp.add_row(&llama_cache_v_combo.row);
    llama_mem_exp.add_row(&llama_ngl_row);
    llama_mem_exp.add_row(&llama_split_combo.row);
    llama_mem_exp.add_row(&llama_tsplit_row);
    llama_mem_exp.add_row(&llama_dev_override_row);
    llama_mem_exp.add_row(&no_mmproj_row);
    llama_mem_exp.add_row(&llama_no_mmproj_offload_row);
    llama_mem_exp.add_row(&llama_no_op_offload_row);
    grp_engine_opts.add(&llama_mem_exp);

    // --- ÇEKMECE A2: llama-server Akıl Yürütme, MCP ve Gelişmiş Taslak ---
    let llama_adv_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title(tr("llama-server Akıl Yürütme ve MCP"))
        .subtitle("Reasoning format/budget, Jinja, WebUI ve MCP sunucuları")
        .build();

    let llama_reason_combo = ChoiceCombo::new(
        "Akıl Yürütme Biçimi (--reasoning-format)",
        "Düşünme bloklarının reasoning_content alanına ayrıştırılması",
        &[
            ("auto", "auto — Varsayılan"),
            ("deepseek", "deepseek — reasoning_content ayrıştır"),
            ("none", "none — Ham metin bırak"),
        ],
    );
    let llama_reason_budget_row = adw::SpinRow::with_range(-1.0, 65536.0, 256.0);
    llama_reason_budget_row.set_use_markup(false);
    llama_reason_budget_row.set_title("Düşünme Token Bütçesi (--reasoning-budget)");
    llama_reason_budget_row.set_subtitle("-1 = sınırsız, 0 = kapalı");

    let llama_jinja_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Jinja Sohbet Şablonu (--jinja)")
        .build();
    let llama_metrics_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Prometheus Metrikleri (--metrics)")
        .build();
    let llama_noui_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Yerleşik Web Arayüzünü Kapat (--no-ui)")
        .build();
    let llama_mcp_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("MCP Sunucu JSON Dosyası (--mcp-servers-config)")
        .build();
    attach_file_picker(
        &llama_mcp_row,
        &window,
        "MCP Yapılandırma JSON Dosyası Seçin",
        home_dir_hint.clone(),
        &[("JSON (*.json)", &["*.json"])],
    );
    attach_clear_button(&llama_mcp_row, "MCP dosya yolunu temizle");
    llama_adv_exp.add_row(&llama_reason_combo.row);
    llama_adv_exp.add_row(&llama_reason_budget_row);
    llama_adv_exp.add_row(&llama_jinja_row);
    llama_adv_exp.add_row(&llama_metrics_row);
    llama_adv_exp.add_row(&llama_noui_row);
    llama_adv_exp.add_row(&llama_mcp_row);
    grp_engine_opts.add(&llama_adv_exp);

    // --- ÇEKMECE A3: llama-server Yerleşik Ajan Araçları (--tools) ---
    let llama_tools_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title(tr("llama-server Yerleşik Ajan Araçları (--tools)"))
        .subtitle("Kapalı (bayrak gönderilmez)")
        .build();

    let llama_tools_all_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("all — Tüm yerleşik araçları etkinleştir")
        .subtitle("Güvenilmeyen ortamlarda açmayın (--cors-origins localhost ile sınırlanır)")
        .build();

    let llama_tool_specs: &[(&'static str, &'static str)] = &[
        ("read_file", "Dosya içeriğini okuma"),
        ("file_glob_search", "Glob deseniyle dosya arama"),
        ("grep_search", "Dosya içeriğinde metin arama"),
        ("exec_shell_command", "Kabuk komutu çalıştırma"),
        ("write_file", "Dosya oluşturma / üzerine yazma"),
        ("edit_file", "Mevcut dosyada değişiklik yapma"),
        ("get_info", "Sistem / ortam bilgisi alma"),
    ];
    let llama_tool_switches: Vec<(&'static str, adw::SwitchRow)> = llama_tool_specs
        .iter()
        .map(|&(name, desc)| {
            let sw = adw::SwitchRow::builder()
                .use_markup(false)
                .title(name)
                .subtitle(desc)
                .build();
            (name, sw)
        })
        .collect();

    let llama_tools_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Etkin --tools Değeri (boş = bayrak gönderilmez)")
        .build();
    attach_clear_button(&llama_tools_row, "Tüm araç seçimlerini temizle (--tools gönderilmez)");

    llama_tools_exp.add_row(&llama_tools_all_row);
    for (_, sw) in &llama_tool_switches {
        llama_tools_exp.add_row(sw);
    }
    llama_tools_exp.add_row(&llama_tools_row);
    grp_engine_opts.add(&llama_tools_exp);

    // --- ÇEKMECE B1: Strata Çalıştırma Kipi, Model ve KV ---
    let strata_main_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Strata Çalıştırma Kipi, Model Ailesi ve KV")
        .subtitle("strata-server (--config JSON) veya strata launch parametreleri")
        .build();

    let strata_style_combo = ChoiceCombo::new(
        "Çalıştırma Şablonu",
        "strata-server* ikilileri --config JSON okur; strata ikilisi launch kipini kullanır",
        &[
            ("auto", "auto — Seçilen İkiliye Göre Otomatik"),
            ("server", "server — strata-server (--config JSON)"),
            ("launch", "launch — strata launch --no-tui --yes"),
            ("engine_direct", "engine_direct — Doğrudan Motor"),
            ("raw", "raw — Yalnızca Ek CLI Argümanları"),
        ],
    );
    let strata_family_combo = ChoiceCombo::new(
        "Model Ailesi (--family)",
        "Model seçildiğinde otomatik güncellenir",
        &[
            ("qwen4", "qwen4 — Qwen4-35B-A3B"),
            ("qwen", "qwen — Qwen3.8-Flash-Next"),
            ("qwen36", "qwen36 — Qwen3.6-35B-A3B / Ornith 1.5"),
            ("coder", "coder — Qwen3.8 Coder"),
            ("swift", "swift — UkisAI Swift 1.5"),
            ("unsloth", "unsloth — Unsloth Dynamic GGUF"),
            ("inkling", "inkling — Inkling 2 Mini"),
            ("hy4", "hy4 — Tencent Hy4-Flash"),
            ("ornith", "ornith — Ornith 1.5 MIT"),
        ],
    );
    let strata_model_tag_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Niceleme Boyutu / Model Etiketi (örn: IQ3_S, UD-Q4_K_XL)")
        .build();
    let strata_kv_combo = ChoiceCombo::new(
        "KV Önbellek Biçimi (--kv)",
        "Yalnızca açıkça seçtiğiniz biçim --kv ile iletilir",
        &[
            ("auto", "Varsayılan (bayrak gönderilmez)"),
            ("fp16", "fp16 — 16-bit Kayan Nokta"),
            ("bf16", "bf16 — Brain Float 16"),
            ("fp8", "fp8 — 8-bit Kayan Nokta"),
            ("int8", "int8 — 8-bit Tamsayı KV"),
            ("q8_0", "q8_0 — 8-bit Bloklu KV"),
            ("k8v4", "k8v4 — 8-bit K / 4-bit V"),
            ("q4_0", "q4_0 — 4-bit KV"),
            ("nvfp4", "nvfp4 — 4-bit NVFP4"),
        ],
    );
    let strata_draft_combo = ChoiceCombo::new(
        "Spekülatif Drafter (--drafting)",
        "strata launch kipinde ileri tahmin katmanı",
        &[
            ("auto", "auto — Modele Göre Otomatik"),
            ("mtp", "mtp — Yerleşik MTP"),
            ("dflash2", "dflash2 — DFlash2 Drafter"),
            ("off", "off — Kapalı"),
        ],
    );
    let strata_mtp_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("MTP Taslak Katmanı (--mtp)")
        .subtitle("MTP taslak katmanını açar veya kapatır")
        .build();
    let strata_vision_combo = ChoiceCombo::new(
        "Görsel Okuyucu (--vision)",
        "24 GB altı kartlarda CPU okuyucu uzmanlara VRAM açar",
        &[
            ("on", "on — Otomatik"),
            ("gpu", "gpu — GPU üzerinde"),
            ("cpu", "cpu — CPU üzerinde"),
            ("off", "off — Kapalı"),
        ],
    );
    let strata_tune_combo = ChoiceCombo::new(
        "Donanım Kalibrasyonu (--tune)",
        "PCIe ve işçi kalibrasyonu",
        &[
            ("skip", "skip — Atla (Hızlı Başlangıç)"),
            ("quick", "quick — Hızlı"),
            ("thorough", "thorough — Kapsamlı"),
        ],
    );
    let strata_access_combo = ChoiceCombo::new(
        "Ağ Erişim Kapsamı (--access)",
        "strata launch ağ erişimi",
        &[
            ("local", "local — Yalnızca Yerel (127.0.0.1)"),
            ("lan", "lan — Yerel Ağ (LAN)"),
            ("tailscale", "tailscale — Tailscale"),
            ("cloudflare", "cloudflare — Cloudflare Tünel"),
        ],
    );
    let strata_restart_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Çakışan Oturumu Yeniden Başlat (--restart)")
        .build();

    strata_main_exp.add_row(&strata_style_combo.row);
    strata_main_exp.add_row(&strata_family_combo.row);
    strata_main_exp.add_row(&strata_model_tag_row);
    strata_main_exp.add_row(&strata_kv_combo.row);
    strata_main_exp.add_row(&strata_draft_combo.row);
    strata_main_exp.add_row(&strata_mtp_row);
    strata_main_exp.add_row(&strata_vision_combo.row);
    strata_main_exp.add_row(&strata_tune_combo.row);
    strata_main_exp.add_row(&strata_access_combo.row);
    strata_main_exp.add_row(&strata_restart_row);
    grp_engine_opts.add(&strata_main_exp);

    // --- ÇEKMECE B2: Strata Bellek ve JSON Yolları ---
    let strata_adv_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Strata Bellek, Kart Rolleri ve JSON Yolları")
        .subtitle("Özel --config JSON, motor ikilisi (exe), tokenizer ve uzman arenası")
        .build();

    let strata_cfg_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Taban Sunucu JSON (--config, boşsa otomatik üretilir)")
        .build();
    attach_file_picker(
        &strata_cfg_row,
        &window,
        "Strata JSON Yapılandırması Seçin",
        home_dir_hint.clone(),
        &[("JSON (*.json)", &["*.json"])],
    );
    let strata_engine_exe_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("JSON Motor İkilisi (exe — boşsa otomatik seçilir)")
        .build();
    attach_file_picker(
        &strata_engine_exe_row,
        &window,
        "Strata JSON Motor İkilisini Seçin",
        bin_dir_hint.clone(),
        &[],
    );
    let strata_tokenizer_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Tokenizer Klasörü (--tokenizer, boşsa GGUF'tan çıkarılır)")
        .build();
    attach_folder_picker(
        &strata_tokenizer_row,
        &window,
        "Strata Tokenizer Klasörü Seçin",
        home_dir_hint.clone(),
    );
    let strata_roles_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Strata Kart Rolleri (--gpu-roles, örn: 1=main,0=helper)")
        .build();
    let strata_ram_keep_row = adw::SpinRow::with_range(0.0, 256.0, 1.0);
    strata_ram_keep_row.set_use_markup(false);
    strata_ram_keep_row.set_title("Sistem İçin Boş Bırakılacak RAM GiB (ram-keep-gib)");
    let strata_arena_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Ortak Uzman Arenası (shared-expert-arena)")
        .build();

    strata_adv_exp.add_row(&strata_cfg_row);
    strata_adv_exp.add_row(&strata_engine_exe_row);
    strata_adv_exp.add_row(&strata_tokenizer_row);
    strata_adv_exp.add_row(&strata_roles_row);
    strata_adv_exp.add_row(&strata_ram_keep_row);
    strata_adv_exp.add_row(&strata_arena_row);
    grp_engine_opts.add(&strata_adv_exp);

    // --- ÇEKMECE C1: PolyStrata Kip, Mimari, KV ve VRAM ---
    let poly_main_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("PolyStrata Kip, Mimari, KV ve VRAM Rezervi")
        .subtitle("Model ailesi, arka uç, KV niceleme (--kv q8_0), --kv-whole ve VRAM payı")
        .build();

    let poly_mode_combo = ChoiceCombo::new(
        "Başlatma Yöntemi",
        "Seçilen ikiliye göre otomatik uyarlanır",
        &[
            ("auto", "auto — Seçilen İkiliye Göre Otomatik"),
            ("polystrata_server", "polystrata-server (--config JSON)"),
            ("polystrata_bin", "polystrata / polystrata-cli"),
            ("strata_poly_engine", "strata-poly (Doğrudan Motor)"),
            ("server_py", "server.py / server_intel.py"),
            ("setup_sh", "./setup.sh"),
            ("raw", "raw — Yalnızca Ek CLI Argümanları"),
        ],
    );
    let poly_family_combo = ChoiceCombo::new(
        "Model Ailesi (--family)",
        "Model seçildiğinde otomatik güncellenir",
        &[
            ("qwen36", "qwen36 — Qwen3.6-35B-A3B"),
            ("qwen4", "qwen4 — Qwen4-35B-A3B"),
            ("qwen", "qwen — Qwen3.8-Flash-Next"),
            ("tiel", "tiel — Tiel Coder 35B-A3B"),
            ("gemma4", "gemma4 — Gemma 4 26B-A4B"),
            ("lfm25", "lfm25 — Liquid LFM2.5-24B-A2B"),
            ("flint", "flint — Recursive Flint 40B-A2.5B"),
            ("clover", "clover — Clover-35B-A3B"),
            ("ornith", "ornith — Ornith 1.5 35B-A3B"),
            ("minicpmv", "minicpmv — MiniCPM-V 4.7"),
            ("kolibri", "kolibri — Aleph Alpha Kolibri 1"),
            ("groot", "groot — Groot 19B-A3B"),
            ("inkling", "inkling — Inkling 2 Mini"),
            ("glm", "glm — GLM 5.3 Flash"),
            ("deepseek", "deepseek — DeepSeek V4 Flash"),
            ("hy4", "hy4 — Tencent Hy4-Flash"),
        ],
    );
    let poly_model_tag_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Niceleme Boyutu / Model Etiketi (örn: IQ3_S, UD-Q4_K_XL)")
        .build();
    let poly_backend_combo = ChoiceCombo::new(
        "GPU Arka Ucu (--backend)",
        "SYCL seçildiğinde Level Zero ortam değişkenleri hazırlanır",
        &[
            ("auto", "auto — Otomatik Tespit"),
            ("cuda", "cuda — NVIDIA CUDA"),
            ("hip", "hip — AMD ROCm / HIP"),
            ("sycl", "sycl — Intel oneAPI SYCL"),
        ],
    );
    let poly_kv_combo = ChoiceCombo::new(
        "KV Önbellek Biçimi (--kv)",
        "Yalnızca açıkça seçtiğiniz biçim --kv ile iletilir",
        &[
            ("auto", "Varsayılan (bayrak gönderilmez)"),
            ("fp16", "fp16 — 16-bit Kayan Nokta"),
            ("bf16", "bf16 — Brain Float 16"),
            ("fp8", "fp8 — 8-bit Kayan Nokta"),
            ("int8", "int8 — 8-bit Tamsayı KV"),
            ("q8_0", "q8_0 — 8-bit Bloklu KV"),
            ("k8v4", "k8v4 — 8-bit K / 4-bit V"),
            ("q4_0", "q4_0 — 4-bit KV"),
            ("nvfp4", "nvfp4 — 4-bit NVFP4"),
        ],
    );
    let poly_vram_res_row = adw::SpinRow::with_range(0.0, 24576.0, 256.0);
    poly_vram_res_row.set_use_markup(false);
    poly_vram_res_row.set_title("Boş Bırakılacak VRAM MiB (--vram-reserve-mib)");
    poly_vram_res_row.set_subtitle("Masaüstü ve SYCL kararlılığı için 2048 MiB önerilir");

    let poly_kv_whole_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Tüm Bağlam KV Belleğini Başta Ayır (--kv-whole)")
        .subtitle("Uzun istemlerde dinamik KV büyütme taşmasını önler")
        .build();
    let poly_switch_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("İstekle Dinamik Model Değiştir (--switch-on-request)")
        .build();
    let poly_lazy_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Tembel Yükleme (--lazy)")
        .build();
    let poly_monitor_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("API İstek İzleyicisi (--api-monitor)")
        .build();

    poly_main_exp.add_row(&poly_mode_combo.row);
    poly_main_exp.add_row(&poly_family_combo.row);
    poly_main_exp.add_row(&poly_model_tag_row);
    poly_main_exp.add_row(&poly_backend_combo.row);
    poly_main_exp.add_row(&poly_kv_combo.row);
    poly_main_exp.add_row(&poly_vram_res_row);
    poly_main_exp.add_row(&poly_kv_whole_row);
    poly_main_exp.add_row(&poly_switch_row);
    poly_main_exp.add_row(&poly_lazy_row);
    poly_main_exp.add_row(&poly_monitor_row);
    grp_engine_opts.add(&poly_main_exp);

    // --- ÇEKMECE C2: PolyStrata Uzman Belleği ve İleri Seçenekler ---
    let poly_sycl_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("PolyStrata Uzman Belleği ve Çalışma Bayrakları")
        .subtitle("Yalnızca açıkça seçtiğiniz bayraklar aktarılır (örtük değişiklik yapılmaz)")
        .build();

    let poly_expert_swaps_row = adw::SpinRow::with_range(-1.0, 256.0, 8.0);
    poly_expert_swaps_row.set_use_markup(false);
    poly_expert_swaps_row.set_title("VRAM Uzman Takası (--expert-swaps)");
    poly_expert_swaps_row.set_subtitle("-1 = bayrak eklenmez, 0 = sabit önbellek, pozitif = dinamik takas");

    let poly_cpu_share_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("CPU Uzman Payı (--cpu-share, boş = varsayılan)")
        .build();

    let poly_stage_ahead_row = adw::SpinRow::with_range(-1.0, 16384.0, 256.0);
    poly_stage_ahead_row.set_use_markup(false);
    poly_stage_ahead_row.set_title("Ön-Sahneleme Eşiği (--stage-ahead)");
    poly_stage_ahead_row.set_subtitle("-1 = bayrak eklenmez (motor varsayılanı 1024), 0 = kapalı");

    let poly_no_draft_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Yerleşik GGUF / DSpark Taslağını Kapat (--no-draft)")
        .subtitle("SYCL üzerinde GGUF + DSpark prefill bitimindeki exit code 2/3 çökmesini engeller")
        .build();
    let poly_no_graphs_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("SYCL Komut Grafiği Kaydını Kapat (--no-graphs)")
        .subtitle("Uzun istem okunduktan sonraki ilk üretim adımında Level Zero DEVICE_LOST hatasını önler")
        .build();
    let poly_prompt_batch_row = adw::SpinRow::with_range(0.0, 4096.0, 128.0);
    poly_prompt_batch_row.set_use_markup(false);
    poly_prompt_batch_row.set_title("İstem Okuma Yığın Boyutu (--prompt-batch)");
    poly_prompt_batch_row.set_subtitle("0 = varsayılan · Örn: 512 veya 256 (9K+ istemlerde tepe VRAM kullanımını düşürür)");

    let poly_ram_exp_row = adw::SpinRow::with_range(-1.0, 131072.0, 512.0);
    poly_ram_exp_row.set_use_markup(false);
    poly_ram_exp_row.set_title("RAM Uzman Önbelleği MiB (--ram-experts-mib)");
    poly_ram_exp_row.set_subtitle("0 = otomatik, -1 = tüm uzmanlar");

    let poly_lock_exp_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Uzmanları RAM'de Sabitle (--lock-experts)")
        .build();
    let poly_min_vram_row = adw::SpinRow::with_range(0.0, 65536.0, 512.0);
    poly_min_vram_row.set_use_markup(false);
    poly_min_vram_row.set_title("Yükleme İçin Asgari Boş VRAM MiB (--min-free-vram-mib)");

    let poly_layer_split_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Katman Bölme (--layer-split, örn: auto veya 20)")
        .build();
    let poly_kv_stream_combo = ChoiceCombo::new(
        "KV Akışı (--kv-streaming)",
        "Yalnızca Açık/Kapalı seçildiğinde bayrak eklenir",
        &[
            ("auto", "Varsayılan (bayrak eklenmez)"),
            ("on", "on — Açık"),
            ("off", "off — Kapalı"),
        ],
    );
    let poly_kv_grow_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Kademeli KV Büyümesi (--kv-grow)")
        .subtitle("Açıldığında --kv-whole devre dışı kalır")
        .build();
    let poly_elastic_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Elastik VRAM Segmentleri (--vram-elastic)")
        .build();
    let poly_warm_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Ajan Sistem Komutu Ön-Isıtma (--warm-start)")
        .subtitle("Kapalı önerilir; açıldığında önbellekteki uzun ajan istemini her açılışta okur")
        .build();

    poly_sycl_exp.add_row(&poly_expert_swaps_row);
    poly_sycl_exp.add_row(&poly_cpu_share_row);
    poly_sycl_exp.add_row(&poly_stage_ahead_row);
    poly_sycl_exp.add_row(&poly_no_draft_row);
    poly_sycl_exp.add_row(&poly_no_graphs_row);
    poly_sycl_exp.add_row(&poly_prompt_batch_row);
    poly_sycl_exp.add_row(&poly_ram_exp_row);
    poly_sycl_exp.add_row(&poly_lock_exp_row);
    poly_sycl_exp.add_row(&poly_min_vram_row);
    poly_sycl_exp.add_row(&poly_layer_split_row);
    poly_sycl_exp.add_row(&poly_kv_stream_combo.row);
    poly_sycl_exp.add_row(&poly_kv_grow_row);
    poly_sycl_exp.add_row(&poly_elastic_row);
    poly_sycl_exp.add_row(&poly_warm_row);
    grp_engine_opts.add(&poly_sycl_exp);

    // --- ÇEKMECE C3: PolyStrata LoopCD, BasinKV ve JSON Yolları ---
    let poly_loop_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("PolyStrata LoopCD, BasinKV ve JSON Yolları")
        .subtitle("--loopcd-hidden, --loop-passes, --basinkv, özel --config JSON ve tokenizer")
        .build();

    let poly_loopcd_row = adw::SpinRow::with_range(0.0, 1.0, 0.05);
    poly_loopcd_row.set_use_markup(false);
    poly_loopcd_row.set_digits(2);
    poly_loopcd_row.set_title("LoopCD-Hidden Ekstrapolasyon (--loopcd-hidden)");
    poly_loopcd_row.set_subtitle("0.00 = kapalı · Örn: 0.20 (Inkling 2 / Looped Qwen4)");

    let poly_loop_passes_row = adw::SpinRow::with_range(0.0, 16.0, 1.0);
    poly_loop_passes_row.set_use_markup(false);
    poly_loop_passes_row.set_title("Looped Geçiş Sayısı (--loop-passes)");

    let poly_loop_adapter_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Looped Yan Adaptör Dosyası (--loop-adapter)")
        .build();
    attach_file_picker(
        &poly_loop_adapter_row,
        &window,
        "Looped Qwen4 Adaptör Dosyası Seçin",
        home_dir_hint.clone(),
        &[],
    );
    let poly_basinkv_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("BasinKV Seyrek KV Bellek Aktarımı (--basinkv)")
        .build();
    let poly_pinned_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Sabitlenmiş Oturum Dosyası (--pinned-session)")
        .build();
    attach_file_picker(
        &poly_pinned_row,
        &window,
        "Sabitlenmiş Oturum Dosyası Seçin",
        home_dir_hint.clone(),
        &[],
    );
    let poly_cfg_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Taban Sunucu JSON (--config, boşsa otomatik üretilir)")
        .build();
    attach_file_picker(
        &poly_cfg_row,
        &window,
        "PolyStrata JSON Yapılandırması Seçin",
        home_dir_hint.clone(),
        &[("JSON (*.json)", &["*.json"])],
    );
    let poly_engine_exe_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("JSON Motor İkilisi (exe — boşsa strata-poly* otomatik seçilir)")
        .build();
    attach_file_picker(
        &poly_engine_exe_row,
        &window,
        "PolyStrata JSON Motor İkilisini Seçin",
        bin_dir_hint.clone(),
        &[],
    );
    let poly_tokenizer_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Tokenizer Klasörü (--tokenizer, boşsa GGUF'tan çıkarılır)")
        .build();
    attach_folder_picker(
        &poly_tokenizer_row,
        &window,
        "PolyStrata Tokenizer Klasörü Seçin",
        home_dir_hint.clone(),
    );

    poly_loop_exp.add_row(&poly_loopcd_row);
    poly_loop_exp.add_row(&poly_loop_passes_row);
    poly_loop_exp.add_row(&poly_loop_adapter_row);
    poly_loop_exp.add_row(&poly_basinkv_row);
    poly_loop_exp.add_row(&poly_pinned_row);
    poly_loop_exp.add_row(&poly_cfg_row);
    poly_loop_exp.add_row(&poly_engine_exe_row);
    poly_loop_exp.add_row(&poly_tokenizer_row);
    grp_engine_opts.add(&poly_loop_exp);

    // --- ORTAK ÇEKMECE: Paralellik, Boşta Uyutma ve Özel CLI / Ortam ---
    let common_runtime_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Paralellik, Boşta Uyutma ve Özel CLI / Ortam Değişkenleri")
        .subtitle("Slot sayısı, boşta VRAM boşaltma süresi, SYCL ortamı ve ek bayraklar")
        .build();

    let parallel_row = adw::SpinRow::with_range(-1.0, 64.0, 1.0);
    parallel_row.set_use_markup(false);
    parallel_row.set_title("Paralel İstek Slotu (-np / JSON parallel)");
    parallel_row.set_subtitle("-1 = otomatik");

    let idle_sleep_row = adw::SpinRow::with_range(-1.0, 86400.0, 60.0);
    idle_sleep_row.set_use_markup(false);
    idle_sleep_row.set_title("Boşta Modeli Boşalt Saniye (--sleep-idle-seconds / --idle-unload)");

    let sycl_env_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("SYCL / Intel Level Zero Ortamını Otomatik Ayarla")
        .subtitle("ZES_ENABLE_SYSMAN=1, UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 ve ONEAPI_DEVICE_SELECTOR=level_zero:gpu")
        .build();

    let isolate_env_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Görünür GPU Ortam Yalıtımı (CUDA / ROCm / Vulkan)")
        .subtitle("GGML_VK_VISIBLE_DEVICES veya CUDA/HIP_VISIBLE_DEVICES sınırlar")
        .build();

    let extra_args_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Ek CLI Argümanları (örn: --fit-max-tokens --replicas 1)")
        .build();
    attach_clear_button(&extra_args_row, "Ek argümanları temizle");
    let extra_env_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Ek Ortam Değişkenleri (örn: SYCL_CACHE_PERSISTENT=1)")
        .build();
    attach_clear_button(&extra_env_row, "Ek ortam değişkenlerini temizle");

    common_runtime_exp.add_row(&parallel_row);
    common_runtime_exp.add_row(&idle_sleep_row);
    common_runtime_exp.add_row(&sycl_env_row);
    common_runtime_exp.add_row(&isolate_env_row);
    common_runtime_exp.add_row(&extra_args_row);
    common_runtime_exp.add_row(&extra_env_row);
    grp_engine_opts.add(&common_runtime_exp);

    tab_config.add(&grp_engine_opts);

    // --- GRUP 5: CANLI KOMUT ÖNİZLEME (Doğrudan Sekme 1'de Şeffaflık) ---
    let grp_preview = adw::PreferencesGroup::builder()
        .title("Üretilen Komut")
        .description("Başlat düğmesine bastığınızda çalıştırılacak tam komut (anlık güncellenir)")
        .build();
    let cfg_copy_cmd_btn = gtk::Button::builder()
        .icon_name("edit-copy-symbolic")
        .label("Kopyala")
        .tooltip_text("Üretilen komutu panoya kopyala")
        .build();
    cfg_copy_cmd_btn.add_css_class("flat");
    grp_preview.set_header_suffix(Some(&cfg_copy_cmd_btn));

    let config_cmd_preview_row = adw::ActionRow::builder()
        .use_markup(false)
        .title("")
        .title_selectable(true)
        .build();
    config_cmd_preview_row.add_css_class("monospace");
    grp_preview.add(&config_cmd_preview_row);
    tab_config.add(&grp_preview);

    let page1 = view_stack.add_titled(&tab_config, Some("config"), tr("Yapılandırma"));
    page1.set_icon_name(Some("emblem-system-symbolic"));

    // =========================================================================
    // SEKME 2: MODEL KÜTÜPHANESİ (Yerel HF / llama.cpp / Strata Önbelleği)
    // =========================================================================
    let tab_library = adw::PreferencesPage::new();

    let grp_active_selection = adw::PreferencesGroup::builder()
        .title("Seçili Profilin Aktif Modelleri")
        .description("Aşağıdaki yerel kütüphaneden tek tıkla Ana Model, Taslak veya Router modeli atayabilirsiniz.")
        .build();

    let active_primary_row = adw::ActionRow::builder()
        .use_markup(false)
        .title("Ana Model")
        .subtitle("Henüz seçilmedi")
        .build();

    let active_draft_row = adw::ActionRow::builder()
        .use_markup(false)
        .title("Taslak Model (llama-server Spekülatif Çözümleme)")
        .subtitle("İsteğe bağlı")
        .build();

    let clear_draft_lib_btn = gtk::Button::builder()
        .label("Temizle")
        .focus_on_click(false)
        .valign(gtk::Align::Center)
        .build();
    clear_draft_lib_btn.add_css_class("flat");
    active_draft_row.add_suffix(&clear_draft_lib_btn);

    grp_active_selection.add(&active_primary_row);
    grp_active_selection.add(&active_draft_row);
    tab_library.add(&grp_active_selection);

    let grp_local_cache = adw::PreferencesGroup::builder()
        .title("Yerel Önbellekteki Modeller")
        .description("~/.cache/huggingface/hub, ~/.cache/llama.cpp ve eklediğiniz model klasörleri.")
        .build();

    let cache_hdr_box = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    let lib_hf_search_btn = gtk::Button::builder()
        .icon_name("system-search-symbolic")
        .label("HF Hub Ara…")
        .action_name("app.hf-search")
        .build();
    lib_hf_search_btn.add_css_class("flat");

    let add_model_folder_btn = gtk::Button::builder()
        .icon_name("folder-open-symbolic")
        .label("Klasör Ekle…")
        .tooltip_text("Başka bir yerel model klasörünü tarama listesine ekler")
        .build();
    add_model_folder_btn.add_css_class("flat");

    let refresh_cache_btn = gtk::Button::builder()
        .icon_name("view-refresh-symbolic")
        .label("Yenile")
        .tooltip_text("Yerel önbellek dizinlerini yeniden tarar")
        .build();
    refresh_cache_btn.add_css_class("flat");

    cache_hdr_box.append(&lib_hf_search_btn);
    cache_hdr_box.append(&add_model_folder_btn);
    cache_hdr_box.append(&refresh_cache_btn);
    grp_local_cache.set_header_suffix(Some(&cache_hdr_box));

    let cache_filter_entry = gtk::SearchEntry::builder()
        .placeholder_text("Yerel modellerde ara (örn: inkling, qwen, gemma, 0.6b, iq3_s, q4_k_m)…")
        .margin_bottom(8)
        .build();
    grp_local_cache.add(&cache_filter_entry);

    let cached_models_list = make_boxed_listbox();
    grp_local_cache.add(&cached_models_list);
    tab_library.add(&grp_local_cache);

    let page2 = view_stack.add_titled(&tab_library, Some("library"), tr("Model Kütüphanesi"));
    page2.set_icon_name(Some("folder-download-symbolic"));

    // =========================================================================
    // SEKME 3: GÜNLÜK VE İZLEME (Komut/JSON Önizleme, Canlı /v1/models, Çıktı)
    // =========================================================================
    let log_outer = gtk::Box::new(gtk::Orientation::Vertical, 10);
    log_outer.set_margin_top(12);
    log_outer.set_margin_bottom(12);
    log_outer.set_margin_start(16);
    log_outer.set_margin_end(16);

    let log_header_bar = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    let status_pill = gtk::Label::builder()
        .label("Durum: Durdu")
        .xalign(0.0)
        .hexpand(true)
        .ellipsize(gtk::pango::EllipsizeMode::End)
        .build();
    status_pill.add_css_class("heading");

    let preview_json_btn = gtk::Button::builder()
        .icon_name("text-x-generic-symbolic")
        .label("JSON Önizle")
        .tooltip_text("Strata / PolyStrata --config JSON içeriğini görüntüler")
        .visible(false)
        .build();
    preview_json_btn.add_css_class("flat");

    let copy_cmd_btn = gtk::Button::builder()
        .icon_name("utilities-terminal-symbolic")
        .label("Komutu Kopyala")
        .tooltip_text("Üretilen başlangıç komutunu panoya kopyalar")
        .build();
    copy_cmd_btn.add_css_class("flat");

    let unload_vram_btn = gtk::Button::builder()
        .label("VRAM Boşalt")
        .tooltip_text("Çalışan sunucudan modeli VRAM'den boşaltmasını ister")
        .build();
    unload_vram_btn.add_css_class("flat");

    let clear_log_btn = gtk::Button::builder()
        .icon_name("edit-clear-all-symbolic")
        .label("Temizle")
        .build();
    clear_log_btn.add_css_class("flat");

    let force_kill_btn = gtk::Button::builder()
        .label("Zorla Sonlandır")
        .tooltip_text("Süreç grubuna SIGKILL gönderir")
        .sensitive(false)
        .build();
    force_kill_btn.add_css_class("destructive-action");

    log_header_bar.append(&status_pill);
    log_header_bar.append(&preview_json_btn);
    log_header_bar.append(&copy_cmd_btn);
    log_header_bar.append(&unload_vram_btn);
    log_header_bar.append(&clear_log_btn);
    log_header_bar.append(&force_kill_btn);
    log_outer.append(&log_header_bar);

    // Daraltılabilir Başlangıç Komutu ve Canlı /v1/models Kutusu
    let inspector_list = make_boxed_listbox();

    let cmd_exp_row = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Üretilen Başlangıç Komutu")
        .subtitle("Çalıştırılacak tam kabuk komutunu görmek için genişletin")
        .build();

    let cmd_detail_row = adw::ActionRow::builder()
        .use_markup(false)
        .title("")
        .title_selectable(true)
        .build();
    cmd_detail_row.add_css_class("monospace");
    cmd_exp_row.add_row(&cmd_detail_row);
    inspector_list.append(&cmd_exp_row);

    let live_models_exp = adw::ExpanderRow::builder()
        .use_markup(false)
        .title("Çalışan Sunucudaki Canlı Modeller (/v1/models)")
        .subtitle("Sunucu çalışırken keşfedilen modeller burada listelenir")
        .visible(false)
        .build();
    inspector_list.append(&live_models_exp);

    log_outer.append(&inspector_list);

    let log_buffer = gtk::TextBuffer::new(None);
    let log_end_mark = log_buffer.create_mark(Some("end"), &log_buffer.end_iter(), false);
    let log_view = gtk::TextView::with_buffer(&log_buffer);
    log_view.set_editable(false);
    log_view.set_monospace(true);
    log_view.set_wrap_mode(gtk::WrapMode::WordChar);
    log_view.set_top_margin(10);
    log_view.set_bottom_margin(10);
    log_view.set_left_margin(12);
    log_view.set_right_margin(12);

    let log_scroll = gtk::ScrolledWindow::builder()
        .vexpand(true)
        .hexpand(true)
        .child(&log_view)
        .build();
    log_scroll.add_css_class("card");
    log_outer.append(&log_scroll);

    let page3 = view_stack.add_titled(&log_outer, Some("logs"), tr("Günlük ve İzleme"));
    page3.set_icon_name(Some("utilities-terminal-symbolic"));

    content_toolbar.set_content(Some(&view_stack));
    let content_page = adw::NavigationPage::new(&content_toolbar, tr("Yapılandırma"));
    split_view.set_content(Some(&content_page));

    // ==================== ÖZET VE ÖNİZLEME GÜNCELLEYİCİ ====================
    let live_model_child_rows: Rc<RefCell<Vec<adw::ActionRow>>> =
        Rc::new(RefCell::new(Vec::new()));

    let refresh_banners_and_preview: Rc<dyn Fn()> = {
        let state = state.clone();
        let cmd_exp_row = cmd_exp_row.clone();
        let cmd_detail_row = cmd_detail_row.clone();
        let config_cmd_preview_row = config_cmd_preview_row.clone();
        let preview_json_btn = preview_json_btn.clone();
        let current_json_preview = current_json_preview.clone();
        let conflict_banner = conflict_banner.clone();
        let security_banner = security_banner.clone();
        let toggle_run_btn = toggle_run_btn.clone();
        let force_kill_btn = force_kill_btn.clone();
        let status_pill = status_pill.clone();
        let port_row = port_row.clone();
        let llama_draft_exp = llama_draft_exp.clone();
        let active_primary_row = active_primary_row.clone();
        let active_draft_row = active_draft_row.clone();

        Rc::new(move || {
            let (profile_opt, settings, gpus, all_ports, runtime_status, runtime_pid) = {
                let st = state.borrow();
                let prof = st.current_profile().cloned();
                let ports: Vec<(String, String, u16)> = st
                    .config
                    .profiles
                    .iter()
                    .map(|p| (p.id.clone(), p.name.clone(), p.port))
                    .collect();
                let (r_stat, r_pid) = prof
                    .as_ref()
                    .and_then(|p| st.runtimes.get(&p.id))
                    .map(|r| (r.status.clone(), r.pid))
                    .unwrap_or((ServerStatus::Stopped, None));
                (
                    prof,
                    st.config.settings.clone(),
                    st.gpus.clone(),
                    ports,
                    r_stat,
                    r_pid,
                )
            };

            let Some(prof) = profile_opt else {
                return;
            };

            let api_endpoint = format!("http://{}:{}/v1", connect_host_for(&prof.host), prof.port);
            port_row.set_subtitle(&format!("OpenAI Uyumlu Uç Nokta: {api_endpoint}"));

            let primary_sum = format_primary_model_summary(&prof);
            let draft_sum = format_draft_summary(&prof);
            llama_draft_exp.set_subtitle(&draft_sum);
            active_primary_row.set_subtitle(&primary_sum);
            active_draft_row.set_subtitle(&draft_sum);
            active_draft_row.set_visible(prof.engine == EngineKind::LlamaServer);

            match build_launch_plan(&prof, &settings, &gpus, false) {
                Ok(plan) => {
                    let preview_str = plan.format_shell_preview(true);
                    cmd_detail_row.set_title(&preview_str);
                    config_cmd_preview_row.set_title(&preview_str);
                    let short_sub = Path::new(&plan.program)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&plan.program);
                    cmd_exp_row.set_subtitle(&format!("{short_sub} · {api_endpoint}"));
                    let has_json = plan.json_config_preview.is_some();
                    *current_json_preview.borrow_mut() = plan.json_config_preview;
                    preview_json_btn.set_visible(has_json);
                }
                Err(err) => {
                    let msg = format!("Yapılandırma eksik: {err}");
                    cmd_detail_row.set_title(&msg);
                    config_cmd_preview_row.set_title(&msg);
                    cmd_exp_row.set_subtitle(&msg);
                    *current_json_preview.borrow_mut() = None;
                    preview_json_btn.set_visible(false);
                }
            }

            let colliding: Vec<String> = all_ports
                .into_iter()
                .filter(|(id, _, port)| id != &prof.id && *port == prof.port)
                .map(|(_, name, _)| name)
                .collect();
            if colliding.is_empty() {
                conflict_banner.set_revealed(false);
            } else {
                conflict_banner.set_title(&format!(
                    "Port çakışması: {} portu '{}' tarafından da kullanılıyor.",
                    prof.port,
                    colliding.join(", ")
                ));
                conflict_banner.set_revealed(true);
            }

            let is_exposed = prof.host.trim() == "0.0.0.0"
                || prof.host.trim() == "::"
                || (prof.engine == EngineKind::Strata && prof.strata.access != "local");
            let no_key = prof.api_key.trim().is_empty();
            let tools_on = prof.engine == EngineKind::LlamaServer
                && !prof.llama.builtin_tools.trim().is_empty()
                && prof.llama.builtin_tools.trim() != "none";

            if is_exposed && no_key {
                security_banner.set_title(
                    "Güvenlik uyarısı: Sunucu ağa açık (0.0.0.0 / LAN) ancak API anahtarı boş.",
                );
                security_banner.set_revealed(true);
            } else if tools_on {
                security_banner.set_title(
                    "Güvenlik uyarısı: llama-server --tools etkin; model yerel dosya ve kabuk çalıştırabilir.",
                );
                security_banner.set_revealed(true);
            } else {
                security_banner.set_revealed(false);
            }

            if runtime_status.is_active() {
                toggle_run_btn.set_label("Durdur");
                toggle_run_btn.remove_css_class("suggested-action");
                toggle_run_btn.add_css_class("destructive-action");
                force_kill_btn.set_sensitive(true);
            } else {
                toggle_run_btn.set_label("Başlat");
                toggle_run_btn.remove_css_class("destructive-action");
                toggle_run_btn.add_css_class("suggested-action");
                force_kill_btn.set_sensitive(false);
            }

            let pid_txt = runtime_pid
                .map(|p| format!(" (PID {p})"))
                .unwrap_or_default();
            let detail = match &runtime_status {
                ServerStatus::Error(e) => format!("Durum: Hata — {e}"),
                other => format!("Durum: {}{} · {api_endpoint}", other.label(), pid_txt),
            };
            status_pill.set_text(&detail);
        })
    };

    // Keşfedilen ikilileri ComboRow'a doldur
    let populate_binary_combo: Rc<dyn Fn()> = {
        let state = state.clone();
        let discovered_bin_combo = discovered_bin_combo.clone();
        let combo_bin_paths = combo_bin_paths.clone();
        let updating_ui = updating_ui.clone();

        Rc::new(move || {
            let prev = updating_ui.get();
            updating_ui.set(true);

            let (cur_override, bins) = {
                let st = state.borrow();
                let eng = st
                    .current_profile()
                    .map(|p| p.engine)
                    .unwrap_or(EngineKind::LlamaServer);
                let ov = st
                    .current_profile()
                    .map(|p| p.binary_override.clone())
                    .unwrap_or_default();
                let matching: Vec<DiscoveredBinary> = st
                    .binaries
                    .iter()
                    .filter(|b| b.engine == eng)
                    .cloned()
                    .collect();
                (ov, matching)
            };

            let mut labels = vec!["Özel Yol (Alt çekmeceden seçin)".to_string()];
            let mut paths = vec![String::new()];
            let mut active_idx = 0u32;

            let expanded_cur = if cur_override.trim().is_empty() {
                PathBuf::new()
            } else {
                expand_tilde(&cur_override)
            };

            for (i, b) in bins.iter().enumerate() {
                labels.push(b.label.clone());
                let p_str = b.full_path.display().to_string();
                if !cur_override.trim().is_empty()
                    && (b.full_path == expanded_cur || b.name == cur_override.trim())
                {
                    active_idx = (i + 1) as u32;
                }
                paths.push(p_str);
            }

            let str_refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
            let model = gtk::StringList::new(&str_refs);
            discovered_bin_combo.set_model(Some(&model));
            discovered_bin_combo.set_selected(active_idx);

            if bins.is_empty() {
                discovered_bin_combo.set_subtitle(
                    "Uygun ikili bulunamadı; alt çekmeceden dosya seçiciyle gösterin",
                );
            } else {
                discovered_bin_combo.set_subtitle(&format!(
                    "{} uyumlu ikili bulundu (~/.local/bin, ~/bin ve PATH)",
                    bins.len()
                ));
            }

            *combo_bin_paths.borrow_mut() = paths;
            updating_ui.set(prev);
        })
    };

    // Kenar çubuğu listesini yeniden çiz
    let rebuild_sidebar: Rc<dyn Fn()> = {
        let state = state.clone();
        let profile_listbox = profile_listbox.clone();
        let updating_ui = updating_ui.clone();
        let runner = runner.clone();
        let toast_overlay = toast_overlay.clone();

        Rc::new(move || {
            let prev_guard = updating_ui.get();
            updating_ui.set(true);

            while let Some(child) = profile_listbox.first_child() {
                profile_listbox.remove(&child);
            }

            let (profiles_snapshot, selected_idx) = {
                let st = state.borrow();
                let list: Vec<(String, String, EngineKind, u16, ServerStatus)> = st
                    .config
                    .profiles
                    .iter()
                    .map(|p| {
                        (
                            p.id.clone(),
                            p.name.clone(),
                            p.engine,
                            p.port,
                            st.status_of(&p.id),
                        )
                    })
                    .collect();
                (list, st.selected_idx)
            };

            for (idx, (id, name, engine, port, status)) in profiles_snapshot.into_iter().enumerate()
            {
                let hbox = gtk::Box::new(gtk::Orientation::Horizontal, 10);
                hbox.set_margin_top(8);
                hbox.set_margin_bottom(8);
                hbox.set_margin_start(10);
                hbox.set_margin_end(8);

                let dot = gtk::Label::new(Some(match status {
                    ServerStatus::Running => "●",
                    ServerStatus::Starting => "◐",
                    ServerStatus::Error(_) => "✖",
                    ServerStatus::Stopped => "○",
                }));
                dot.add_css_class(status.css_class());

                let vbox = gtk::Box::new(gtk::Orientation::Vertical, 2);
                vbox.set_hexpand(true);

                let title_lbl = gtk::Label::builder()
                    .label(&name)
                    .xalign(0.0)
                    .ellipsize(gtk::pango::EllipsizeMode::End)
                    .build();
                title_lbl.add_css_class("heading");

                let sub_lbl = gtk::Label::builder()
                    .label(&format!(
                        "{} · :{} · {}",
                        engine.short_badge(),
                        port,
                        status.label()
                    ))
                    .xalign(0.0)
                    .ellipsize(gtk::pango::EllipsizeMode::End)
                    .build();
                sub_lbl.add_css_class("caption");
                sub_lbl.add_css_class("dim-label");

                vbox.append(&title_lbl);
                vbox.append(&sub_lbl);

                let quick_btn = gtk::Button::builder()
                    .icon_name(if status.is_active() {
                        "media-playback-stop-symbolic"
                    } else {
                        "media-playback-start-symbolic"
                    })
                    .tooltip_text(if status.is_active() {
                        "Sunucuyu Durdur"
                    } else {
                        "Sunucuyu Başlat"
                    })
                    .focus_on_click(false)
                    .valign(gtk::Align::Center)
                    .build();
                quick_btn.add_css_class("flat");

                let state_btn = state.clone();
                let runner_btn = runner.clone();
                let toast_btn = toast_overlay.clone();
                let prof_id = id.clone();
                quick_btn.connect_clicked(move |_| {
                    if runner_btn.is_running(&prof_id) {
                        runner_btn.stop_profile(&prof_id, false);
                    } else {
                        let (prof_opt, settings, gpus) = {
                            let st = state_btn.borrow();
                            (
                                st.config.profiles.iter().find(|p| p.id == prof_id).cloned(),
                                st.config.settings.clone(),
                                st.gpus.clone(),
                            )
                        };
                        if let Some(p) = prof_opt {
                            if let Err(e) = runner_btn.start_profile(&p, &settings, &gpus) {
                                {
                                    let mut guard = state_btn.borrow_mut();
                                    let rt = guard.runtimes.entry(p.id.clone()).or_default();
                                    rt.logs.push_back(format!("✖ Başlatma hatası: {e}\n"));
                                }
                                toast_btn.add_toast(adw::Toast::new(&e));
                            }
                        }
                    }
                });

                hbox.append(&dot);
                hbox.append(&vbox);
                hbox.append(&quick_btn);

                let row = gtk::ListBoxRow::new();
                row.set_child(Some(&hbox));
                profile_listbox.append(&row);

                if idx == selected_idx {
                    profile_listbox.select_row(Some(&row));
                }
            }

            updating_ui.set(prev_guard);
        })
    };

    // Canlı /v1/models listesini Sekme 3 içindeki çekmecede güncelle
    let rebuild_live_models_box: Rc<dyn Fn()> = {
        let state = state.clone();
        let live_models_exp = live_models_exp.clone();
        let live_model_child_rows = live_model_child_rows.clone();
        let toast_overlay = toast_overlay.clone();

        Rc::new(move || {
            for old_row in live_model_child_rows.borrow_mut().drain(..) {
                live_models_exp.remove(&old_row);
            }

            let (prof_opt, live_models) = {
                let st = state.borrow();
                let prof = st.current_profile().cloned();
                let models = prof
                    .as_ref()
                    .and_then(|p| st.runtimes.get(&p.id))
                    .map(|r| r.live_models.clone())
                    .unwrap_or_default();
                (prof, models)
            };

            let Some(prof) = prof_opt else {
                live_models_exp.set_visible(false);
                return;
            };

            if live_models.is_empty() {
                live_models_exp.set_visible(false);
                return;
            }

            live_models_exp.set_visible(true);
            live_models_exp.set_subtitle(&format!(
                "{} canlı model yanıt verdi — geçiş yapmak için açın",
                live_models.len()
            ));

            let mut added = Vec::new();
            for model_str in live_models {
                let row = adw::ActionRow::builder()
                    .use_markup(false)
                    .title(&model_str)
                    .build();

                let switch_btn = gtk::Button::builder()
                    .label("Yükle / Geç")
                    .focus_on_click(false)
                    .valign(gtk::Align::Center)
                    .build();
                switch_btn.add_css_class("flat");

                let engine = prof.engine;
                let host = prof.host.clone();
                let port = prof.port;
                let api_key = prof.api_key.clone();
                let m_name = model_str.clone();
                let toast_c = toast_overlay.clone();

                switch_btn.connect_clicked(move |_| {
                    let host_c = host.clone();
                    let key_c = api_key.clone();
                    let m_c = m_name.clone();
                    let (d_tx, d_rx) = async_channel::bounded::<Result<String, String>>(1);
                    thread::spawn(move || {
                        let res = request_remote_model_switch(engine, &host_c, port, &key_c, &m_c);
                        let _ = d_tx.send_blocking(res);
                    });
                    let toast_inner = toast_c.clone();
                    gtk::glib::spawn_future_local(async move {
                        if let Ok(res) = d_rx.recv().await {
                            match res {
                                Ok(msg) => toast_inner.add_toast(adw::Toast::new(&msg)),
                                Err(err) => toast_inner.add_toast(adw::Toast::new(&err)),
                            }
                        }
                    });
                });

                row.add_suffix(&switch_btn);
                live_models_exp.add_row(&row);
                added.push(row);
            }
            *live_model_child_rows.borrow_mut() = added;
        })
    };

    // Router preset modellerini yeniden çiz
    let rebuild_router_models_ui: Rc<RefCell<Option<Rc<dyn Fn()>>>> = Rc::new(RefCell::new(None));
    {
        let state = state.clone();
        let router_models_list = router_models_list.clone();
        let refresh_banners_and_preview = refresh_banners_and_preview.clone();
        let rebuild_self = rebuild_router_models_ui.clone();
        let win_rm = window.clone();
        let hf_hint_rm = hf_cache_hint.clone();

        let closure: Rc<dyn Fn()> = Rc::new(move || {
            while let Some(child) = router_models_list.first_child() {
                router_models_list.remove(&child);
            }

            let entries: Vec<RouterModelEntry> = {
                let st = state.borrow();
                st.current_profile()
                    .map(|p| p.router_models.clone())
                    .unwrap_or_default()
            };

            if entries.is_empty() {
                let hint = adw::ActionRow::builder()
                    .use_markup(false)
                    .title("Şablon listesi boş")
                    .subtitle("Model Kütüphanesi sekmesinden '+ Router' ile veya 'Model Ekle' ile ekleyin.")
                    .build();
                router_models_list.append(&hint);
                return;
            }

            for (idx, item) in entries.into_iter().enumerate() {
                let exp = adw::ExpanderRow::builder()
                    .use_markup(false)
                    .title(&format!("{} — {}", item.alias, item.source))
                    .subtitle(&format!(
                        "Bağlam: {} · GPU Katmanı: {}",
                        item.ctx_size, item.gpu_layers
                    ))
                    .build();

                let del_btn = gtk::Button::builder()
                    .icon_name("user-trash-symbolic")
                    .tooltip_text("Bu modeli şablondan kaldır")
                    .focus_on_click(false)
                    .valign(gtk::Align::Center)
                    .build();
                del_btn.add_css_class("flat");

                let alias_entry = adw::EntryRow::builder()
                    .use_markup(false)
                    .title("Model Takma Adı (API 'model' alanı)")
                    .build();
                alias_entry.set_text(&item.alias);

                let src_entry = adw::EntryRow::builder()
                    .use_markup(false)
                    .title("Ana Model (HF org/repo:quant veya Yerel .gguf)")
                    .build();
                src_entry.set_text(&item.source);
                attach_file_picker(
                    &src_entry,
                    &win_rm,
                    "Router İçin Yerel GGUF Dosyası Seçin",
                    hf_hint_rm.clone(),
                    &[("GGUF Model (*.gguf)", &["*.gguf", "*.GGUF"])],
                );

                let draft_entry = adw::EntryRow::builder()
                    .use_markup(false)
                    .title("Taslak Model (model-draft .gguf veya hf-repo-draft — isteğe bağlı)")
                    .build();
                draft_entry.set_text(&item.draft_source);
                attach_file_picker(
                    &draft_entry,
                    &win_rm,
                    "Router İçin Yerel Taslak (Draft) GGUF Seçin",
                    hf_hint_rm.clone(),
                    &[("GGUF Taslak Model (*.gguf)", &["*.gguf", "*.GGUF"])],
                );

                let ctx_spin = adw::SpinRow::with_range(0.0, 524288.0, 4096.0);
                ctx_spin.set_use_markup(false);
                ctx_spin.set_title("Model Bağlam Boyutu (c)");
                ctx_spin.set_value(item.ctx_size as f64);

                let ngl_entry = adw::EntryRow::builder()
                    .use_markup(false)
                    .title("GPU Katmanları (n-gpu-layers: all, auto veya sayı)")
                    .build();
                ngl_entry.set_text(&item.gpu_layers);

                let dev_entry = adw::EntryRow::builder()
                    .use_markup(false)
                    .title("Bu Modele Özel GPU (device, örn: Vulkan0 / SYCL0)")
                    .build();
                dev_entry.set_text(&item.device_override);

                let exp_for_alias = exp.clone();
                let state_a = state.clone();
                let preview_a = refresh_banners_and_preview.clone();
                alias_entry.connect_changed(move |r| {
                    let val = r.text().to_string();
                    let mut src_txt = String::new();
                    if let Some(p) = state_a.borrow_mut().current_profile_mut() {
                        if let Some(m) = p.router_models.get_mut(idx) {
                            m.alias = val.clone();
                            src_txt = m.source.clone();
                        }
                    }
                    exp_for_alias.set_title(&format!("{val} — {src_txt}"));
                    preview_a();
                });

                let exp_for_src = exp.clone();
                let state_s = state.clone();
                let preview_s = refresh_banners_and_preview.clone();
                src_entry.connect_changed(move |r| {
                    let val = r.text().to_string();
                    let mut alias_txt = String::new();
                    if let Some(p) = state_s.borrow_mut().current_profile_mut() {
                        if let Some(m) = p.router_models.get_mut(idx) {
                            m.source = val.clone();
                            alias_txt = m.alias.clone();
                        }
                    }
                    exp_for_src.set_title(&format!("{alias_txt} — {val}"));
                    preview_s();
                });

                let state_dr = state.clone();
                let preview_dr = refresh_banners_and_preview.clone();
                draft_entry.connect_changed(move |r| {
                    let val = r.text().to_string();
                    if let Some(p) = state_dr.borrow_mut().current_profile_mut() {
                        if let Some(m) = p.router_models.get_mut(idx) {
                            m.draft_source = val;
                        }
                    }
                    preview_dr();
                });

                let exp_for_ctx = exp.clone();
                let state_c = state.clone();
                let preview_c = refresh_banners_and_preview.clone();
                ctx_spin.connect_notify_local(Some("value"), move |r, _| {
                    let v = r.value().max(0.0) as u32;
                    let mut ngl_txt = String::new();
                    if let Some(p) = state_c.borrow_mut().current_profile_mut() {
                        if let Some(m) = p.router_models.get_mut(idx) {
                            m.ctx_size = v;
                            ngl_txt = m.gpu_layers.clone();
                        }
                    }
                    exp_for_ctx.set_subtitle(&format!("Bağlam: {v} · GPU Katmanı: {ngl_txt}"));
                    preview_c();
                });

                let exp_for_ngl = exp.clone();
                let state_n = state.clone();
                let preview_n = refresh_banners_and_preview.clone();
                ngl_entry.connect_changed(move |r| {
                    let val = r.text().to_string();
                    let mut c_val = 0;
                    if let Some(p) = state_n.borrow_mut().current_profile_mut() {
                        if let Some(m) = p.router_models.get_mut(idx) {
                            m.gpu_layers = val.clone();
                            c_val = m.ctx_size;
                        }
                    }
                    exp_for_ngl.set_subtitle(&format!("Bağlam: {c_val} · GPU Katmanı: {val}"));
                    preview_n();
                });

                let state_d = state.clone();
                let preview_d = refresh_banners_and_preview.clone();
                dev_entry.connect_changed(move |r| {
                    let val = r.text().to_string();
                    if let Some(p) = state_d.borrow_mut().current_profile_mut() {
                        if let Some(m) = p.router_models.get_mut(idx) {
                            m.device_override = val;
                        }
                    }
                    preview_d();
                });

                let state_del = state.clone();
                let rebuild_del = rebuild_self.clone();
                let preview_del = refresh_banners_and_preview.clone();
                del_btn.connect_clicked(move |_| {
                    if let Some(p) = state_del.borrow_mut().current_profile_mut() {
                        if idx < p.router_models.len() {
                            p.router_models.remove(idx);
                        }
                    }
                    let rb_inner = rebuild_del.clone();
                    let pv_inner = preview_del.clone();
                    gtk::glib::idle_add_local_once(move || {
                        if let Some(cb) = rb_inner.borrow().as_ref().cloned() {
                            cb();
                        }
                        pv_inner();
                    });
                });

                exp.add_suffix(&del_btn);
                exp.add_row(&alias_entry);
                exp.add_row(&src_entry);
                exp.add_row(&draft_entry);
                exp.add_row(&ctx_spin);
                exp.add_row(&ngl_entry);
                exp.add_row(&dev_entry);
                router_models_list.append(&exp);
            }
        });

        *rebuild_router_models_ui.borrow_mut() = Some(closure);
    }

    // GPU seçim satırlarını yeniden çiz
    let rebuild_gpu_rows: Rc<dyn Fn()> = {
        let state = state.clone();
        let gpu_rows_list = gpu_rows_list.clone();
        let updating_ui = updating_ui.clone();
        let refresh_banners_and_preview = refresh_banners_and_preview.clone();

        Rc::new(move || {
            while let Some(child) = gpu_rows_list.first_child() {
                gpu_rows_list.remove(&child);
            }

            let (gpus, selected_gpus, cur_bin) = {
                let st = state.borrow();
                let sel = st
                    .current_profile()
                    .map(|p| p.selected_gpus.clone())
                    .unwrap_or_default();
                let bin = st
                    .current_profile()
                    .map(|p| p.binary_override.clone())
                    .unwrap_or_default();
                (st.gpus.clone(), sel, bin)
            };

            for dev in gpus {
                let is_on = selected_gpus.contains(&dev.index);
                let mapped_id = dev.llama_id_for_binary(&cur_bin);
                let sw = adw::SwitchRow::builder()
                    .use_markup(false)
                    .title(&format!("GPU #{} — {} ({})", dev.index, dev.name, mapped_id))
                    .subtitle(&dev.summary_subtitle())
                    .active(is_on)
                    .build();

                let state_g = state.clone();
                let updating_g = updating_ui.clone();
                let preview_g = refresh_banners_and_preview.clone();
                let gpu_idx = dev.index;

                sw.connect_active_notify(move |r| {
                    if updating_g.get() {
                        return;
                    }
                    if let Some(prof) = state_g.borrow_mut().current_profile_mut() {
                        if r.is_active() {
                            if !prof.selected_gpus.contains(&gpu_idx) {
                                prof.selected_gpus.push(gpu_idx);
                                prof.selected_gpus.sort_unstable();
                            }
                        } else {
                            prof.selected_gpus.retain(|&x| x != gpu_idx);
                        }
                    }
                    preview_g();
                });

                gpu_rows_list.append(&sw);
            }
        })
    };

    // Aktif motora ve kaynak kipine göre yalnızca ilgili çekmeceleri göster
    let sync_visibility: Rc<dyn Fn(EngineKind, ModelSourceMode)> = {
        let hf_repo_row = hf_repo_row.clone();
        let local_path_row = local_path_row.clone();
        let llama_draft_exp = llama_draft_exp.clone();
        let router_cfg_exp = router_cfg_exp.clone();
        let grp_preset_models = grp_preset_models.clone();

        let llama_mem_exp = llama_mem_exp.clone();
        let llama_adv_exp = llama_adv_exp.clone();
        let llama_tools_exp = llama_tools_exp.clone();
        let strata_main_exp = strata_main_exp.clone();
        let strata_adv_exp = strata_adv_exp.clone();
        let poly_main_exp = poly_main_exp.clone();
        let poly_sycl_exp = poly_sycl_exp.clone();
        let poly_loop_exp = poly_loop_exp.clone();

        Rc::new(move |engine, mode| {
            let is_llama = engine == EngineKind::LlamaServer;
            let is_strata = engine == EngineKind::Strata;
            let is_poly = engine == EngineKind::PolyStrata;
            let is_router = mode == ModelSourceMode::MultiModelRouter;

            hf_repo_row.set_visible(mode == ModelSourceMode::HuggingFace);
            local_path_row.set_visible(
                mode == ModelSourceMode::LocalPath
                    || (!is_llama && mode == ModelSourceMode::HuggingFace),
            );

            llama_draft_exp.set_visible(is_llama);
            router_cfg_exp.set_visible(is_llama && is_router);
            grp_preset_models.set_visible(is_llama && is_router);

            llama_mem_exp.set_visible(is_llama);
            llama_adv_exp.set_visible(is_llama);
            llama_tools_exp.set_visible(is_llama);

            strata_main_exp.set_visible(is_strata);
            strata_adv_exp.set_visible(is_strata);

            poly_main_exp.set_visible(is_poly);
            poly_sycl_exp.set_visible(is_poly);
            poly_loop_exp.set_visible(is_poly);
        })
    };

    let load_selected_profile_into_form: Rc<RefCell<Option<Rc<dyn Fn()>>>> =
        Rc::new(RefCell::new(None));

    // Model Kütüphanesi (Sekme 2) listesini çiz
    let rebuild_cached_models_ui: Rc<dyn Fn()> = {
        let state = state.clone();
        let cached_models_list = cached_models_list.clone();
        let cache_filter_entry = cache_filter_entry.clone();
        let grp_local_cache = grp_local_cache.clone();
        let load_form_ref = load_selected_profile_into_form.clone();
        let toast_overlay = toast_overlay.clone();

        Rc::new(move || {
            while let Some(child) = cached_models_list.first_child() {
                cached_models_list.remove(&child);
            }

            let filter_q = cache_filter_entry.text().to_ascii_lowercase();
            let (models, total_count, cur_engine) = {
                let st = state.borrow();
                let all_len = st.cached_models.len();
                let eng = st
                    .current_profile()
                    .map(|p| p.engine)
                    .unwrap_or(EngineKind::LlamaServer);
                let filtered: Vec<CachedModel> = st
                    .cached_models
                    .iter()
                    .filter(|m| {
                        if filter_q.trim().is_empty() {
                            true
                        } else {
                            m.display_title.to_ascii_lowercase().contains(&filter_q)
                                || m.local_path
                                    .to_string_lossy()
                                    .to_ascii_lowercase()
                                    .contains(&filter_q)
                        }
                    })
                    .take(60)
                    .cloned()
                    .collect();
                (filtered, all_len, eng)
            };

            let raw_desc = format!(
                "Yerel diskte toplam {total_count} model veya yapılandırma bulundu."
            );
            let escaped_desc = gtk::glib::markup_escape_text(&raw_desc);
            grp_local_cache.set_description(Some(escaped_desc.as_str()));

            if models.is_empty() {
                let empty = adw::ActionRow::builder()
                    .use_markup(false)
                    .title(if total_count == 0 {
                        "Yerel önbellekte henüz GGUF veya Strata modeli bulunamadı"
                    } else {
                        "Arama filtresiyle eşleşen model yok"
                    })
                    .subtitle("Farklı bir dizinde modelleriniz varsa 'Klasör Ekle…' düğmesini kullanın.")
                    .build();
                cached_models_list.append(&empty);
                return;
            }

            for item in models {
                let row = adw::ActionRow::builder()
                    .use_markup(false)
                    .title(&item.display_title)
                    .subtitle(&item.subtitle())
                    .build();

                if !item.is_safetensors_only {
                    let use_local_btn = gtk::Button::builder()
                        .label(if item.origin == CacheOrigin::PolyStrataConfig {
                            "JSON Seç"
                        } else {
                            "Ana Model"
                        })
                        .tooltip_text("Bu yerel dosyayı ana sunucu modeli olarak atar ve Niceleme/Aile bilgilerini eşitler")
                        .focus_on_click(false)
                        .valign(gtk::Align::Center)
                        .build();
                    use_local_btn.add_css_class("flat");

                    let st_loc = state.clone();
                    let lf_loc = load_form_ref.clone();
                    let ts_loc = toast_overlay.clone();
                    let path_str = item.local_path.display().to_string();
                    let origin = item.origin;
                    let title_c = item.display_title.clone();
                    let q_tag = item.quant_tag.clone();
                    let pf_opt = item.inferred_poly_family;
                    let sf_opt = item.inferred_strata_family;

                    use_local_btn.connect_clicked(move |_| {
                        if let Some(p) = st_loc.borrow_mut().current_profile_mut() {
                            if origin == CacheOrigin::PolyStrataConfig {
                                if p.engine == EngineKind::PolyStrata {
                                    p.polystrata.config_json_path = path_str.clone();
                                } else if p.engine == EngineKind::Strata {
                                    p.strata.config_json_path = path_str.clone();
                                }
                                p.local_model_path = path_str.clone();
                                p.source_mode = ModelSourceMode::LocalPath;
                            } else {
                                p.local_model_path = path_str.clone();
                                p.source_mode = ModelSourceMode::LocalPath;
                                p.polystrata.config_json_path.clear();
                                p.strata.config_json_path.clear();
                            }
                            let combined_hint = format!("{title_c} {path_str}");
                            sync_profile_model_metadata(
                                p,
                                &combined_hint,
                                q_tag.as_deref(),
                                pf_opt,
                                sf_opt,
                            );
                        }

                        let lf_deferred = lf_loc.clone();
                        let ts_deferred = ts_loc.clone();
                        let title_toast = title_c.clone();
                        gtk::glib::idle_add_local_once(move || {
                            if let Some(cb) = lf_deferred.borrow().as_ref().cloned() {
                                cb();
                            }
                            ts_deferred.add_toast(adw::Toast::new(&format!(
                                "Ana model seçildi: {title_toast}"
                            )));
                        });
                    });
                    row.add_suffix(&use_local_btn);
                }

                if !item.is_safetensors_only
                    && item.origin != CacheOrigin::PolyStrataConfig
                    && cur_engine == EngineKind::LlamaServer
                {
                    let use_draft_btn = gtk::Button::builder()
                        .label("Taslak")
                        .tooltip_text("Bu GGUF modelini llama-server için taslak model (--model-draft) olarak seçer")
                        .focus_on_click(false)
                        .valign(gtk::Align::Center)
                        .build();
                    use_draft_btn.add_css_class("flat");

                    let st_dr = state.clone();
                    let lf_dr = load_form_ref.clone();
                    let ts_dr = toast_overlay.clone();
                    let draft_p_str = item.local_path.display().to_string();
                    let draft_title = item.display_title.clone();

                    use_draft_btn.connect_clicked(move |_| {
                        if let Some(p) = st_dr.borrow_mut().current_profile_mut() {
                            p.llama.draft_model_path = draft_p_str.clone();
                            p.llama.draft_hf_repo.clear();
                            if p.llama.spec_type == "none" {
                                p.llama.spec_type = "auto".to_string();
                            }
                        }
                        let lf_deferred = lf_dr.clone();
                        let ts_deferred = ts_dr.clone();
                        let title_toast = draft_title.clone();
                        gtk::glib::idle_add_local_once(move || {
                            if let Some(cb) = lf_deferred.borrow().as_ref().cloned() {
                                cb();
                            }
                            ts_deferred.add_toast(adw::Toast::new(&format!(
                                "Taslak model seçildi: {title_toast}"
                            )));
                        });
                    });
                    row.add_suffix(&use_draft_btn);

                    let add_rt_btn = gtk::Button::builder()
                        .label("+ Router")
                        .tooltip_text("Bu modeli çoklu-LLM Router (--models-preset) şablonuna ekler")
                        .focus_on_click(false)
                        .valign(gtk::Align::Center)
                        .build();
                    add_rt_btn.add_css_class("flat");

                    let st_rt = state.clone();
                    let lf_rt = load_form_ref.clone();
                    let ts_rt = toast_overlay.clone();
                    let p_str = item.local_path.display().to_string();
                    let alias_s = item.suggested_alias.clone();

                    add_rt_btn.connect_clicked(move |_| {
                        if let Some(p) = st_rt.borrow_mut().current_profile_mut() {
                            p.router_models.push(RouterModelEntry {
                                alias: alias_s.clone(),
                                source: p_str.clone(),
                                draft_source: String::new(),
                                ctx_size: p.ctx_size.max(8192),
                                gpu_layers: "all".to_string(),
                                device_override: String::new(),
                            });
                            p.source_mode = ModelSourceMode::MultiModelRouter;
                        }
                        let lf_deferred = lf_rt.clone();
                        let ts_deferred = ts_rt.clone();
                        let alias_toast = alias_s.clone();
                        gtk::glib::idle_add_local_once(move || {
                            if let Some(cb) = lf_deferred.borrow().as_ref().cloned() {
                                cb();
                            }
                            ts_deferred.add_toast(adw::Toast::new(&format!(
                                "'{alias_toast}' Router şablonuna eklendi."
                            )));
                        });
                    });
                    row.add_suffix(&add_rt_btn);
                }

                cached_models_list.append(&row);
            }
        })
    };

    // Seçili profili form alanlarına yükle
    {
        let state = state.clone();
        let updating_ui = updating_ui.clone();
        let content_page = content_page.clone();
        let window_t = window.clone();
        let populate_binary_combo = populate_binary_combo.clone();

        let name_row = name_row.clone();
        let engine_row = engine_row.clone();
        let bin_override_row = bin_override_row.clone();
        let working_dir_row = working_dir_row.clone();
        let batch_switch = batch_switch.clone();
        let host_row = host_row.clone();
        let port_row = port_row.clone();
        let api_key_row = api_key_row.clone();

        let llama_fit_row = llama_fit_row.clone();
        let llama_fit_ctx_enable_row = llama_fit_ctx_enable_row.clone();
        let llama_fit_ctx_row = llama_fit_ctx_row.clone();
        let llama_fit_target_row = llama_fit_target_row.clone();
        let llama_no_mmproj_offload_row = llama_no_mmproj_offload_row.clone();
        let llama_no_op_offload_row = llama_no_op_offload_row.clone();
        let llama_fa_combo = llama_fa_combo.clone();
        let llama_kv_unified_row = llama_kv_unified_row.clone();
        let llama_cache_k_combo = llama_cache_k_combo.clone();
        let llama_cache_v_combo = llama_cache_v_combo.clone();
        let llama_reason_combo = llama_reason_combo.clone();
        let llama_reason_budget_row = llama_reason_budget_row.clone();
        let llama_jinja_row = llama_jinja_row.clone();
        let llama_metrics_row = llama_metrics_row.clone();
        let llama_noui_row = llama_noui_row.clone();
        let llama_mcp_row = llama_mcp_row.clone();
        let llama_tools_exp = llama_tools_exp.clone();
        let llama_tools_all_row = llama_tools_all_row.clone();
        let llama_tool_switches_load = llama_tool_switches.clone();
        let llama_tools_row = llama_tools_row.clone();

        let llama_spec_type_combo = llama_spec_type_combo.clone();
        let llama_draft_model_row = llama_draft_model_row.clone();
        let llama_draft_hf_row = llama_draft_hf_row.clone();
        let llama_draft_dev_row = llama_draft_dev_row.clone();
        let llama_draft_ngl_row = llama_draft_ngl_row.clone();
        let llama_draft_nmax_row = llama_draft_nmax_row.clone();
        let llama_draft_nmin_row = llama_draft_nmin_row.clone();
        let llama_draft_pmin_row = llama_draft_pmin_row.clone();
        let llama_draft_sampling_combo = llama_draft_sampling_combo.clone();
        let llama_draft_backend_samp_row = llama_draft_backend_samp_row.clone();
        let llama_draft_psplit_row = llama_draft_psplit_row.clone();
        let llama_draft_ctx_row = llama_draft_ctx_row.clone();
        let llama_draft_cache_k_combo = llama_draft_cache_k_combo.clone();
        let llama_draft_cache_v_combo = llama_draft_cache_v_combo.clone();
        let llama_draft_ncmoe_row = llama_draft_ncmoe_row.clone();
        let llama_spec_replace_row = llama_spec_replace_row.clone();

        let strata_style_combo = strata_style_combo.clone();
        let strata_cfg_row = strata_cfg_row.clone();
        let strata_family_combo = strata_family_combo.clone();
        let strata_model_tag_row = strata_model_tag_row.clone();
        let strata_kv_combo = strata_kv_combo.clone();
        let strata_draft_combo = strata_draft_combo.clone();
        let strata_mtp_row = strata_mtp_row.clone();
        let strata_vision_combo = strata_vision_combo.clone();
        let strata_tune_combo = strata_tune_combo.clone();
        let strata_access_combo = strata_access_combo.clone();
        let strata_restart_row = strata_restart_row.clone();
        let strata_engine_exe_row = strata_engine_exe_row.clone();
        let strata_tokenizer_row = strata_tokenizer_row.clone();

        let poly_mode_combo = poly_mode_combo.clone();
        let poly_family_combo = poly_family_combo.clone();
        let poly_model_tag_row = poly_model_tag_row.clone();
        let poly_cfg_row = poly_cfg_row.clone();
        let poly_backend_combo = poly_backend_combo.clone();
        let poly_switch_row = poly_switch_row.clone();
        let poly_warm_row = poly_warm_row.clone();
        let poly_lazy_row = poly_lazy_row.clone();
        let poly_kv_combo = poly_kv_combo.clone();
        let poly_monitor_row = poly_monitor_row.clone();
        let poly_pinned_row = poly_pinned_row.clone();
        let poly_loopcd_row = poly_loopcd_row.clone();
        let poly_loop_passes_row = poly_loop_passes_row.clone();
        let poly_loop_adapter_row = poly_loop_adapter_row.clone();
        let poly_basinkv_row = poly_basinkv_row.clone();
        let poly_expert_swaps_row = poly_expert_swaps_row.clone();
        let poly_cpu_share_row = poly_cpu_share_row.clone();
        let poly_stage_ahead_row = poly_stage_ahead_row.clone();
        let poly_no_draft_row = poly_no_draft_row.clone();
        let poly_no_graphs_row = poly_no_graphs_row.clone();
        let poly_prompt_batch_row = poly_prompt_batch_row.clone();
        let poly_engine_exe_row = poly_engine_exe_row.clone();
        let poly_tokenizer_row = poly_tokenizer_row.clone();

        let extra_args_row = extra_args_row.clone();
        let extra_env_row = extra_env_row.clone();

        let source_mode_row = source_mode_row.clone();
        let hf_repo_row = hf_repo_row.clone();
        let local_path_row = local_path_row.clone();
        let no_mmproj_row = no_mmproj_row.clone();
        let models_dir_row = models_dir_row.clone();
        let models_max_row = models_max_row.clone();
        let models_margin_row = models_margin_row.clone();
        let idle_sleep_row = idle_sleep_row.clone();

        let sycl_env_row = sycl_env_row.clone();
        let isolate_env_row = isolate_env_row.clone();
        let ctx_row = ctx_row.clone();
        let parallel_row = parallel_row.clone();
        let llama_ngl_row = llama_ngl_row.clone();
        let llama_split_combo = llama_split_combo.clone();
        let llama_tsplit_row = llama_tsplit_row.clone();
        let llama_dev_override_row = llama_dev_override_row.clone();
        let strata_roles_row = strata_roles_row.clone();
        let strata_ram_keep_row = strata_ram_keep_row.clone();
        let strata_arena_row = strata_arena_row.clone();
        let poly_vram_res_row = poly_vram_res_row.clone();
        let poly_ram_exp_row = poly_ram_exp_row.clone();
        let poly_min_vram_row = poly_min_vram_row.clone();
        let poly_layer_split_row = poly_layer_split_row.clone();
        let poly_lock_exp_row = poly_lock_exp_row.clone();
        let poly_kv_stream_combo = poly_kv_stream_combo.clone();
        let poly_kv_whole_row = poly_kv_whole_row.clone();
        let poly_kv_grow_row = poly_kv_grow_row.clone();
        let poly_elastic_row = poly_elastic_row.clone();

        let log_buffer = log_buffer.clone();
        let log_view = log_view.clone();
        let log_end_mark = log_end_mark.clone();

        let rebuild_gpu_rows = rebuild_gpu_rows.clone();
        let rebuild_router_models_ui = rebuild_router_models_ui.clone();
        let rebuild_live_models_box = rebuild_live_models_box.clone();
        let rebuild_cached_models_ui = rebuild_cached_models_ui.clone();
        let sync_visibility = sync_visibility.clone();
        let refresh_banners_and_preview = refresh_banners_and_preview.clone();

        let closure: Rc<dyn Fn()> = Rc::new(move || {
            let (prof_opt, log_text) = {
                let st = state.borrow();
                let p = st.current_profile().cloned();
                let logs = p
                    .as_ref()
                    .and_then(|pr| st.runtimes.get(&pr.id))
                    .map(|r| r.logs.iter().cloned().collect::<String>())
                    .unwrap_or_default();
                (p, logs)
            };

            let Some(p) = prof_opt else {
                return;
            };

            updating_ui.set(true);
            content_page.set_title(&p.name);
            window_t.set_title(Some(&format!("{} — LLM Conductor", p.name)));

            name_row.set_text(&p.name);
            engine_row.set_selected(p.engine.to_index());
            bin_override_row.set_text(&p.binary_override);
            working_dir_row.set_text(&p.working_dir_override);
            batch_switch.set_active(p.batch_selected);
            host_row.set_text(&p.host);
            port_row.set_value(p.port as f64);
            api_key_row.set_text(&p.api_key);

            llama_fit_row.set_active(p.llama.fit_memory);
            llama_fit_ctx_enable_row.set_active(p.llama.fit_ctx_enabled);
            llama_fit_ctx_row.set_value(p.llama.fit_ctx_min.max(512) as f64);
            llama_fit_ctx_row.set_sensitive(p.llama.fit_ctx_enabled);
            llama_fit_target_row.set_value(p.llama.fit_target_mib as f64);
            llama_no_mmproj_offload_row.set_active(p.llama.no_mmproj_offload);
            llama_no_op_offload_row.set_active(p.llama.no_op_offload);
            llama_fa_combo.set_by_value(&p.llama.flash_attn);
            llama_kv_unified_row.set_active(p.llama.kv_unified);
            llama_cache_k_combo.set_by_value(&p.llama.cache_type_k);
            llama_cache_v_combo.set_by_value(&p.llama.cache_type_v);
            llama_reason_combo.set_by_value(&p.llama.reasoning_format);
            llama_reason_budget_row.set_value(p.llama.reasoning_budget as f64);
            llama_jinja_row.set_active(p.llama.jinja);
            llama_metrics_row.set_active(p.llama.metrics);
            llama_noui_row.set_active(p.llama.no_webui);
            llama_mcp_row.set_text(&p.llama.mcp_config_path);
            llama_tools_row.set_text(&p.llama.builtin_tools);
            let tools_trim = p.llama.builtin_tools.trim();
            let is_all_tools = tools_trim.eq_ignore_ascii_case("all");
            llama_tools_all_row.set_active(is_all_tools);
            let active_list: Vec<&str> = tools_trim
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            for (name, sw) in &llama_tool_switches_load {
                sw.set_active(!is_all_tools && active_list.iter().any(|t| t.eq_ignore_ascii_case(name)));
                sw.set_sensitive(!is_all_tools);
            }
            if tools_trim.is_empty() {
                llama_tools_exp.set_subtitle("Kapalı (bayrak gönderilmez)");
            } else {
                llama_tools_exp.set_subtitle(&format!("Etkin: --tools {tools_trim}"));
            }

            llama_spec_type_combo.set_by_value(&p.llama.spec_type);
            llama_draft_model_row.set_text(&p.llama.draft_model_path);
            llama_draft_hf_row.set_text(&p.llama.draft_hf_repo);
            llama_draft_dev_row.set_text(&p.llama.draft_device);
            llama_draft_ngl_row.set_text(&p.llama.draft_gpu_layers);
            llama_draft_nmax_row.set_value(p.llama.draft_n_max as f64);
            llama_draft_nmin_row.set_value(p.llama.draft_n_min as f64);
            llama_draft_pmin_row.set_value(p.llama.draft_p_min);
            llama_draft_sampling_combo.set_by_value(&p.llama.draft_sampling);
            llama_draft_backend_samp_row.set_active(p.llama.draft_backend_sampling);
            llama_draft_psplit_row.set_value(p.llama.draft_p_split);
            llama_draft_ctx_row.set_value(p.llama.draft_ctx_size as f64);
            llama_draft_cache_k_combo.set_by_value(&p.llama.draft_cache_type_k);
            llama_draft_cache_v_combo.set_by_value(&p.llama.draft_cache_type_v);
            llama_draft_ncmoe_row.set_value(p.llama.draft_n_cpu_moe as f64);
            llama_spec_replace_row.set_text(&p.llama.spec_replace);

            strata_style_combo.set_by_value(&p.strata.launch_style);
            strata_cfg_row.set_text(&p.strata.config_json_path);
            strata_family_combo.set_by_value(&p.strata.family);
            strata_model_tag_row.set_text(&p.strata.model_tag);
            strata_kv_combo.set_by_value(&p.strata.kv_format);
            strata_draft_combo.set_by_value(&p.strata.drafting);
            strata_mtp_row.set_active(p.strata.mtp);
            strata_vision_combo.set_by_value(&p.strata.vision);
            strata_tune_combo.set_by_value(&p.strata.tune);
            strata_access_combo.set_by_value(&p.strata.access);
            strata_restart_row.set_active(p.strata.restart_existing);
            strata_engine_exe_row.set_text(&p.strata.engine_exe_override);
            strata_tokenizer_row.set_text(&p.strata.tokenizer_path);

            poly_mode_combo.set_by_value(&p.polystrata.launch_mode);
            poly_family_combo.set_by_value(&p.polystrata.family);
            poly_model_tag_row.set_text(&p.polystrata.model_tag);
            poly_cfg_row.set_text(&p.polystrata.config_json_path);
            poly_backend_combo.set_by_value(&p.polystrata.backend);
            poly_switch_row.set_active(p.polystrata.switch_on_request);
            poly_warm_row.set_active(p.polystrata.warm_start);
            poly_lazy_row.set_active(p.polystrata.lazy_load);
            poly_kv_combo.set_by_value(&p.polystrata.kv_format);
            poly_monitor_row.set_active(p.polystrata.api_monitor);
            poly_pinned_row.set_text(&p.polystrata.pinned_session_file);
            poly_loopcd_row.set_value(p.polystrata.loopcd_hidden);
            poly_loop_passes_row.set_value(p.polystrata.loop_passes as f64);
            poly_loop_adapter_row.set_text(&p.polystrata.loop_adapter_path);
            poly_basinkv_row.set_active(p.polystrata.basinkv);
            poly_expert_swaps_row.set_value(p.polystrata.expert_swaps as f64);
            poly_cpu_share_row.set_text(&p.polystrata.cpu_share);
            poly_stage_ahead_row.set_value(p.polystrata.stage_ahead as f64);
            poly_no_draft_row.set_active(p.polystrata.no_draft);
            poly_no_graphs_row.set_active(p.polystrata.no_graphs);
            poly_prompt_batch_row.set_value(p.polystrata.prompt_batch as f64);
            poly_engine_exe_row.set_text(&p.polystrata.engine_exe_override);
            poly_tokenizer_row.set_text(&p.polystrata.tokenizer_path);

            extra_args_row.set_text(&p.extra_args);
            extra_env_row.set_text(&p.extra_env);

            source_mode_row.set_selected(p.source_mode.to_index());
            hf_repo_row.set_text(&p.hf_repo);
            local_path_row.set_text(&p.local_model_path);
            no_mmproj_row.set_active(p.llama.no_mmproj);
            models_dir_row.set_text(&p.models_dir);
            models_max_row.set_value(p.models_max as f64);
            models_margin_row.set_value(p.models_memory_margin_mib as f64);
            idle_sleep_row.set_value(p.sleep_idle_seconds as f64);

            sycl_env_row.set_active(p.sycl_env_auto);
            isolate_env_row.set_active(p.isolate_gpu_env);
            ctx_row.set_value(p.ctx_size as f64);
            parallel_row.set_value(p.parallel_slots as f64);
            llama_ngl_row.set_text(&p.llama.gpu_layers);
            llama_split_combo.set_by_value(&p.llama.split_mode);
            llama_tsplit_row.set_text(&p.llama.tensor_split);
            llama_dev_override_row.set_text(&p.llama.device_override);
            strata_roles_row.set_text(&p.strata.gpu_roles);
            strata_ram_keep_row.set_value(p.strata.ram_keep_gib as f64);
            strata_arena_row.set_text(&p.strata.shared_expert_arena);
            poly_vram_res_row.set_value(p.polystrata.vram_reserve_mib as f64);
            poly_ram_exp_row.set_value(p.polystrata.ram_experts_mib as f64);
            poly_min_vram_row.set_value(p.polystrata.min_free_vram_mib as f64);
            poly_layer_split_row.set_text(&p.polystrata.layer_split);
            poly_lock_exp_row.set_active(p.polystrata.lock_experts);
            poly_kv_stream_combo.set_by_value(&p.polystrata.kv_streaming);
            poly_kv_whole_row.set_active(p.polystrata.kv_whole);
            poly_kv_grow_row.set_active(p.polystrata.kv_grow);
            poly_elastic_row.set_active(p.polystrata.vram_elastic);

            log_buffer.set_text(&log_text);
            let end_iter = log_buffer.end_iter();
            log_buffer.move_mark(&log_end_mark, &end_iter);
            log_view.scroll_mark_onscreen(&log_end_mark);

            updating_ui.set(false);

            populate_binary_combo();
            rebuild_gpu_rows();
            if let Some(cb) = rebuild_router_models_ui.borrow().as_ref().cloned() {
                cb();
            }
            rebuild_cached_models_ui();
            rebuild_live_models_box();
            sync_visibility(p.engine, p.source_mode);
            refresh_banners_and_preview();
        });

        *load_selected_profile_into_form.borrow_mut() = Some(closure);
    }

    let call_load_form: Rc<dyn Fn()> = {
        let lf = load_selected_profile_into_form.clone();
        Rc::new(move || {
            if let Some(cb) = lf.borrow().as_ref().cloned() {
                cb();
            }
        })
    };

    // ==================== AKILLI TANILAMA ÇUBUĞU (TEK TIKLA DÜZELTME) ====================
    // ==================== FORM DEĞİŞİKLİK BAĞLANTILARI ====================
    macro_rules! bind_entry {
        ($widget:expr, $field_setter:expr) => {{
            let st = state.clone();
            let upd = updating_ui.clone();
            let prev = refresh_banners_and_preview.clone();
            $widget.connect_changed(move |r| {
                if upd.get() {
                    return;
                }
                let val = r.text().to_string();
                if let Some(p) = st.borrow_mut().current_profile_mut() {
                    ($field_setter)(p, val);
                }
                prev();
            });
        }};
    }

    macro_rules! bind_switch {
        ($widget:expr, $field_setter:expr) => {{
            let st = state.clone();
            let upd = updating_ui.clone();
            let prev = refresh_banners_and_preview.clone();
            $widget.connect_active_notify(move |r| {
                if upd.get() {
                    return;
                }
                let val = r.is_active();
                if let Some(p) = st.borrow_mut().current_profile_mut() {
                    ($field_setter)(p, val);
                }
                prev();
            });
        }};
    }

    macro_rules! bind_spin {
        ($widget:expr, $field_setter:expr) => {{
            let st = state.clone();
            let upd = updating_ui.clone();
            let prev = refresh_banners_and_preview.clone();
            $widget.connect_notify_local(Some("value"), move |r, _| {
                if upd.get() {
                    return;
                }
                let val = r.value();
                if let Some(p) = st.borrow_mut().current_profile_mut() {
                    ($field_setter)(p, val);
                }
                prev();
            });
        }};
    }

    macro_rules! bind_combo {
        ($choice:expr, $field_setter:expr) => {{
            let st = state.clone();
            let upd = updating_ui.clone();
            let prev = refresh_banners_and_preview.clone();
            let c_clone = $choice.clone();
            $choice.row.connect_selected_notify(move |_| {
                if upd.get() {
                    return;
                }
                let val = c_clone.current_value().to_string();
                if let Some(p) = st.borrow_mut().current_profile_mut() {
                    ($field_setter)(p, val);
                }
                prev();
            });
        }};
    }

    // Sekme 1 -> Sekme 2 'Önbellekten Seç' geçiş düğmesi
    {
        let vs = view_stack.clone();
        open_library_btn.connect_clicked(move |_| {
            vs.set_visible_child_name("library");
        });
    }

    // Profil Adı
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let rebuild_sb = rebuild_sidebar.clone();
        let content_pg = content_page.clone();
        name_row.connect_changed(move |r| {
            if upd.get() {
                return;
            }
            let val = r.text().to_string();
            content_pg.set_title(&val);
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.name = val;
            }
            rebuild_sb();
        });
    }

    // Motor değişimi
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let port_r = port_row.clone();
        let bin_r = bin_override_row.clone();
        let pop_bins = populate_binary_combo.clone();
        let sync_vis = sync_visibility.clone();
        let rebuild_sb = rebuild_sidebar.clone();
        let rebuild_cache = rebuild_cached_models_ui.clone();
        let prev = refresh_banners_and_preview.clone();

        engine_row.connect_selected_notify(move |r| {
            if upd.get() {
                return;
            }
            let new_engine = EngineKind::from_index(r.selected());
            let mut mode = ModelSourceMode::LocalPath;
            let mut new_port = None;
            let mut auto_bin = None;

            {
                let mut guard = st.borrow_mut();
                let candidate_bin = guard
                    .binaries
                    .iter()
                    .find(|b| b.engine == new_engine)
                    .map(|b| b.full_path.display().to_string());

                if let Some(p) = guard.current_profile_mut() {
                    let old_default = p.engine.default_port();
                    p.engine = new_engine;
                    mode = p.source_mode;
                    if p.port == old_default {
                        p.port = new_engine.default_port();
                        new_port = Some(p.port);
                    }
                    if let Some(cb) = candidate_bin {
                        p.binary_override = cb.clone();
                        auto_bin = Some(cb);
                    }
                }
            }

            upd.set(true);
            if let Some(pt) = new_port {
                port_r.set_value(pt as f64);
            }
            if let Some(b_str) = auto_bin {
                bin_r.set_text(&b_str);
            }
            upd.set(false);

            pop_bins();
            sync_vis(new_engine, mode);
            rebuild_sb();
            rebuild_cache();
            prev();
        });
    }

    // Keşfedilen ikili ComboRow seçimi
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let paths_ref = combo_bin_paths.clone();
        let bin_r = bin_override_row.clone();
        let rebuild_gpus = rebuild_gpu_rows.clone();
        let prev = refresh_banners_and_preview.clone();

        discovered_bin_combo.connect_selected_notify(move |combo| {
            if upd.get() {
                return;
            }
            let idx = combo.selected() as usize;
            let chosen_opt = paths_ref.borrow().get(idx).cloned();
            if let Some(chosen) = chosen_opt {
                if !chosen.is_empty() {
                    upd.set(true);
                    bin_r.set_text(&chosen);
                    upd.set(false);
                    if let Some(p) = st.borrow_mut().current_profile_mut() {
                        p.binary_override = chosen;
                    }
                    rebuild_gpus();
                    prev();
                }
            }
        });
    }

    // Özel ikili dosya yolu değişimi
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let pop_bins = populate_binary_combo.clone();
        let rebuild_gpus = rebuild_gpu_rows.clone();
        let prev = refresh_banners_and_preview.clone();

        bin_override_row.connect_changed(move |r| {
            if upd.get() {
                return;
            }
            let val = r.text().to_string();
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.binary_override = val;
            }
            pop_bins();
            rebuild_gpus();
            prev();
        });
    }

    // İkilileri yeniden tara
    {
        let st = state.clone();
        let pop_bins = populate_binary_combo.clone();
        let toast_b = toast_overlay.clone();
        rescan_bins_btn.connect_clicked(move |_| {
            let settings = st.borrow().config.settings.clone();
            let bins = discover_binaries(&settings);
            let count = bins.len();
            st.borrow_mut().binaries = bins;
            pop_bins();
            toast_b.add_toast(adw::Toast::new(&format!(
                "{count} uyumlu ikili bulundu."
            )));
        });
    }

    // Kaynak kipi değişimi
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let sync_vis = sync_visibility.clone();
        let prev = refresh_banners_and_preview.clone();
        source_mode_row.connect_selected_notify(move |r| {
            if upd.get() {
                return;
            }
            let new_mode = ModelSourceMode::from_index(r.selected());
            let mut eng = EngineKind::LlamaServer;
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.source_mode = new_mode;
                eng = p.engine;
            }
            sync_vis(eng, new_mode);
            prev();
        });
    }

    // Port değişimi
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let rebuild_sb = rebuild_sidebar.clone();
        let prev = refresh_banners_and_preview.clone();
        port_row.connect_notify_local(Some("value"), move |r, _| {
            if upd.get() {
                return;
            }
            let val = r.value().clamp(1.0, 65535.0) as u16;
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.port = val;
            }
            rebuild_sb();
            prev();
        });
    }

    // Yerel model ve HF depo değişikliklerinde Niceleme / Aile eşitleme
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let prev = refresh_banners_and_preview.clone();
        let s_tag = strata_model_tag_row.clone();
        let s_fam = strata_family_combo.clone();
        let p_tag = poly_model_tag_row.clone();
        let p_fam = poly_family_combo.clone();

        local_path_row.connect_changed(move |r| {
            if upd.get() {
                return;
            }
            let val = r.text().to_string();
            let mut synced = None;
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.local_model_path = val.clone();
                if !val.trim().is_empty() {
                    sync_profile_model_metadata(p, &val, None, None, None);
                    synced = Some((
                        p.strata.model_tag.clone(),
                        p.strata.family.clone(),
                        p.polystrata.model_tag.clone(),
                        p.polystrata.family.clone(),
                    ));
                }
            }
            if let Some((st_m, st_f, pl_m, pl_f)) = synced {
                upd.set(true);
                s_tag.set_text(&st_m);
                s_fam.set_by_value(&st_f);
                p_tag.set_text(&pl_m);
                p_fam.set_by_value(&pl_f);
                upd.set(false);
            }
            prev();
        });
    }

    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let prev = refresh_banners_and_preview.clone();
        let s_tag = strata_model_tag_row.clone();
        let s_fam = strata_family_combo.clone();
        let p_tag = poly_model_tag_row.clone();
        let p_fam = poly_family_combo.clone();

        hf_repo_row.connect_changed(move |r| {
            if upd.get() {
                return;
            }
            let val = r.text().to_string();
            let mut synced = None;
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.hf_repo = val.clone();
                if !val.trim().is_empty() {
                    sync_profile_model_metadata(p, &val, None, None, None);
                    synced = Some((
                        p.strata.model_tag.clone(),
                        p.strata.family.clone(),
                        p.polystrata.model_tag.clone(),
                        p.polystrata.family.clone(),
                    ));
                }
            }
            if let Some((st_m, st_f, pl_m, pl_f)) = synced {
                upd.set(true);
                s_tag.set_text(&st_m);
                s_fam.set_by_value(&st_f);
                p_tag.set_text(&pl_m);
                p_fam.set_by_value(&pl_f);
                upd.set(false);
            }
            prev();
        });
    }

    bind_entry!(working_dir_row, |p: &mut ServerProfile, v| {
        p.working_dir_override = v
    });
    bind_switch!(batch_switch, |p: &mut ServerProfile, v| p.batch_selected = v);
    bind_entry!(host_row, |p: &mut ServerProfile, v| p.host = v);
    bind_entry!(api_key_row, |p: &mut ServerProfile, v| p.api_key = v);

    bind_switch!(llama_fit_row, |p: &mut ServerProfile, v| p.llama.fit_memory = v);
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let prev = refresh_banners_and_preview.clone();
        let spin_c = llama_fit_ctx_row.clone();
        llama_fit_ctx_enable_row.connect_active_notify(move |r| {
            let active = r.is_active();
            spin_c.set_sensitive(active);
            if upd.get() {
                return;
            }
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.llama.fit_ctx_enabled = active;
                if active && p.llama.fit_ctx_min < 512 {
                    p.llama.fit_ctx_min = spin_c.value().max(512.0) as u32;
                }
            }
            prev();
        });
    }
    bind_spin!(llama_fit_ctx_row, |p: &mut ServerProfile, v: f64| {
        p.llama.fit_ctx_min = v as u32
    });
    bind_spin!(llama_fit_target_row, |p: &mut ServerProfile, v: f64| {
        p.llama.fit_target_mib = v as i32
    });
    bind_switch!(llama_no_mmproj_offload_row, |p: &mut ServerProfile, v| {
        p.llama.no_mmproj_offload = v
    });
    bind_switch!(llama_no_op_offload_row, |p: &mut ServerProfile, v| {
        p.llama.no_op_offload = v
    });
    bind_combo!(llama_fa_combo, |p: &mut ServerProfile, v| {
        p.llama.flash_attn = v
    });
    bind_switch!(llama_kv_unified_row, |p: &mut ServerProfile, v| {
        p.llama.kv_unified = v
    });
    bind_combo!(llama_cache_k_combo, |p: &mut ServerProfile, v| {
        p.llama.cache_type_k = v
    });
    bind_combo!(llama_cache_v_combo, |p: &mut ServerProfile, v| {
        p.llama.cache_type_v = v
    });
    bind_combo!(llama_reason_combo, |p: &mut ServerProfile, v| {
        p.llama.reasoning_format = v
    });
    bind_spin!(llama_reason_budget_row, |p: &mut ServerProfile, v: f64| {
        p.llama.reasoning_budget = v as i32
    });
    bind_switch!(llama_jinja_row, |p: &mut ServerProfile, v| p.llama.jinja = v);
    bind_switch!(llama_metrics_row, |p: &mut ServerProfile, v| {
        p.llama.metrics = v
    });
    bind_switch!(llama_noui_row, |p: &mut ServerProfile, v| p.llama.no_webui = v);
    bind_entry!(llama_mcp_row, |p: &mut ServerProfile, v| {
        p.llama.mcp_config_path = v
    });
    {
        let sync_tools_from_switches: Rc<dyn Fn()> = {
            let st = state.clone();
            let upd = updating_ui.clone();
            let prev = refresh_banners_and_preview.clone();
            let all_sw = llama_tools_all_row.clone();
            let sws = llama_tool_switches.clone();
            let entry = llama_tools_row.clone();
            let exp = llama_tools_exp.clone();
            Rc::new(move || {
                if upd.get() {
                    return;
                }
                let is_all = all_sw.is_active();
                let new_val = if is_all {
                    for (_, sw) in &sws {
                        sw.set_sensitive(false);
                    }
                    "all".to_string()
                } else {
                    let mut chosen = Vec::new();
                    for (name, sw) in &sws {
                        sw.set_sensitive(true);
                        if sw.is_active() {
                            chosen.push(*name);
                        }
                    }
                    chosen.join(",")
                };
                upd.set(true);
                entry.set_text(&new_val);
                upd.set(false);
                if new_val.is_empty() {
                    exp.set_subtitle("Kapalı (bayrak gönderilmez)");
                } else {
                    exp.set_subtitle(&format!("Etkin: --tools {new_val}"));
                }
                if let Some(p) = st.borrow_mut().current_profile_mut() {
                    p.llama.builtin_tools = new_val;
                }
                prev();
            })
        };

        let f_all = sync_tools_from_switches.clone();
        llama_tools_all_row.connect_active_notify(move |_| f_all());
        for (_, sw) in &llama_tool_switches {
            let f_sw = sync_tools_from_switches.clone();
            sw.connect_active_notify(move |_| f_sw());
        }

        let st = state.clone();
        let upd = updating_ui.clone();
        let prev = refresh_banners_and_preview.clone();
        let all_sw = llama_tools_all_row.clone();
        let sws = llama_tool_switches.clone();
        let exp = llama_tools_exp.clone();
        llama_tools_row.connect_changed(move |r| {
            if upd.get() {
                return;
            }
            let raw = r.text().to_string();
            let trimmed = raw.trim().to_string();
            let is_all = trimmed.eq_ignore_ascii_case("all");
            let active_list: Vec<&str> = trimmed
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            upd.set(true);
            all_sw.set_active(is_all);
            for (name, sw) in &sws {
                sw.set_active(!is_all && active_list.iter().any(|t| t.eq_ignore_ascii_case(name)));
                sw.set_sensitive(!is_all);
            }
            upd.set(false);
            if trimmed.is_empty() {
                exp.set_subtitle("Kapalı (bayrak gönderilmez)");
            } else {
                exp.set_subtitle(&format!("Etkin: --tools {trimmed}"));
            }
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.llama.builtin_tools = trimmed;
            }
            prev();
        });
    }

    bind_combo!(llama_spec_type_combo, |p: &mut ServerProfile, v| {
        p.llama.spec_type = v
    });
    bind_entry!(llama_draft_model_row, |p: &mut ServerProfile, v| {
        p.llama.draft_model_path = v
    });
    bind_entry!(llama_draft_hf_row, |p: &mut ServerProfile, v| {
        p.llama.draft_hf_repo = v
    });
    bind_entry!(llama_draft_dev_row, |p: &mut ServerProfile, v| {
        p.llama.draft_device = v
    });
    bind_entry!(llama_draft_ngl_row, |p: &mut ServerProfile, v| {
        p.llama.draft_gpu_layers = v
    });
    bind_spin!(llama_draft_nmax_row, |p: &mut ServerProfile, v: f64| {
        p.llama.draft_n_max = v as u32
    });
    bind_spin!(llama_draft_nmin_row, |p: &mut ServerProfile, v: f64| {
        p.llama.draft_n_min = v as u32
    });
    bind_spin!(llama_draft_pmin_row, |p: &mut ServerProfile, v: f64| {
        p.llama.draft_p_min = (v * 100.0).round() / 100.0
    });
    bind_combo!(llama_draft_sampling_combo, |p: &mut ServerProfile, v| {
        p.llama.draft_sampling = v
    });
    bind_switch!(llama_draft_backend_samp_row, |p: &mut ServerProfile, v| {
        p.llama.draft_backend_sampling = v
    });
    bind_spin!(llama_draft_psplit_row, |p: &mut ServerProfile, v: f64| {
        p.llama.draft_p_split = (v * 100.0).round() / 100.0
    });
    bind_spin!(llama_draft_ctx_row, |p: &mut ServerProfile, v: f64| {
        p.llama.draft_ctx_size = v as u32
    });
    bind_combo!(llama_draft_cache_k_combo, |p: &mut ServerProfile, v| {
        p.llama.draft_cache_type_k = v
    });
    bind_combo!(llama_draft_cache_v_combo, |p: &mut ServerProfile, v| {
        p.llama.draft_cache_type_v = v
    });
    bind_spin!(llama_draft_ncmoe_row, |p: &mut ServerProfile, v: f64| {
        p.llama.draft_n_cpu_moe = v as u32
    });
    bind_entry!(llama_spec_replace_row, |p: &mut ServerProfile, v| {
        p.llama.spec_replace = v
    });

    // Taslak temizleme düğmeleri (Sekme 1 ve Sekme 2)
    let clear_draft_action: Rc<dyn Fn()> = {
        let st = state.clone();
        let upd = updating_ui.clone();
        let dm_row = llama_draft_model_row.clone();
        let dhf_row = llama_draft_hf_row.clone();
        let st_combo = llama_spec_type_combo.clone();
        let prev = refresh_banners_and_preview.clone();
        let toast_cd = toast_overlay.clone();

        Rc::new(move || {
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                p.llama.draft_model_path.clear();
                p.llama.draft_hf_repo.clear();
                p.llama.spec_type = "auto".to_string();
            }
            upd.set(true);
            dm_row.set_text("");
            dhf_row.set_text("");
            st_combo.set_by_value("auto");
            upd.set(false);
            prev();
            toast_cd.add_toast(adw::Toast::new("Taslak model seçimi temizlendi."));
        })
    };
    {
        let cd = clear_draft_action.clone();
        clear_draft_btn.connect_clicked(move |_| cd());
    }
    {
        let cd = clear_draft_action.clone();
        clear_draft_lib_btn.connect_clicked(move |_| cd());
    }

    bind_combo!(strata_style_combo, |p: &mut ServerProfile, v| {
        p.strata.launch_style = v
    });
    bind_entry!(strata_cfg_row, |p: &mut ServerProfile, v| {
        p.strata.config_json_path = v
    });
    bind_combo!(strata_family_combo, |p: &mut ServerProfile, v| {
        p.strata.family = v
    });
    bind_entry!(strata_model_tag_row, |p: &mut ServerProfile, v| {
        p.strata.model_tag = v
    });
    bind_combo!(strata_kv_combo, |p: &mut ServerProfile, v| {
        p.strata.kv_format = v
    });
    bind_combo!(strata_draft_combo, |p: &mut ServerProfile, v| {
        p.strata.drafting = v
    });
    bind_switch!(strata_mtp_row, |p: &mut ServerProfile, v| p.strata.mtp = v);
    bind_combo!(strata_vision_combo, |p: &mut ServerProfile, v| {
        p.strata.vision = v
    });
    bind_combo!(strata_tune_combo, |p: &mut ServerProfile, v| {
        p.strata.tune = v
    });
    bind_combo!(strata_access_combo, |p: &mut ServerProfile, v| {
        p.strata.access = v
    });
    bind_switch!(strata_restart_row, |p: &mut ServerProfile, v| {
        p.strata.restart_existing = v
    });
    bind_entry!(strata_engine_exe_row, |p: &mut ServerProfile, v| {
        p.strata.engine_exe_override = v
    });
    bind_entry!(strata_tokenizer_row, |p: &mut ServerProfile, v| {
        p.strata.tokenizer_path = v
    });

    bind_combo!(poly_mode_combo, |p: &mut ServerProfile, v| {
        p.polystrata.launch_mode = v
    });
    bind_combo!(poly_family_combo, |p: &mut ServerProfile, v| {
        p.polystrata.family = v
    });
    bind_entry!(poly_model_tag_row, |p: &mut ServerProfile, v| {
        p.polystrata.model_tag = v
    });
    bind_entry!(poly_cfg_row, |p: &mut ServerProfile, v| {
        p.polystrata.config_json_path = v
    });
    bind_combo!(poly_backend_combo, |p: &mut ServerProfile, v| {
        p.polystrata.backend = v
    });
    bind_switch!(poly_switch_row, |p: &mut ServerProfile, v| {
        p.polystrata.switch_on_request = v
    });
    bind_switch!(poly_warm_row, |p: &mut ServerProfile, v| {
        p.polystrata.warm_start = v
    });
    bind_switch!(poly_lazy_row, |p: &mut ServerProfile, v| {
        p.polystrata.lazy_load = v
    });
    bind_switch!(poly_monitor_row, |p: &mut ServerProfile, v| {
        p.polystrata.api_monitor = v
    });
    bind_combo!(poly_kv_combo, |p: &mut ServerProfile, v| {
        p.polystrata.kv_format = v
    });
    bind_entry!(poly_pinned_row, |p: &mut ServerProfile, v| {
        p.polystrata.pinned_session_file = v
    });
    bind_spin!(poly_loopcd_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.loopcd_hidden = (v * 100.0).round() / 100.0
    });
    bind_spin!(poly_loop_passes_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.loop_passes = v as u32
    });
    bind_entry!(poly_loop_adapter_row, |p: &mut ServerProfile, v| {
        p.polystrata.loop_adapter_path = v
    });
    bind_switch!(poly_basinkv_row, |p: &mut ServerProfile, v| {
        p.polystrata.basinkv = v
    });
    bind_spin!(poly_expert_swaps_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.expert_swaps = v as i32
    });
    bind_entry!(poly_cpu_share_row, |p: &mut ServerProfile, v| {
        p.polystrata.cpu_share = v
    });
    bind_spin!(poly_stage_ahead_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.stage_ahead = v as i32
    });
    bind_switch!(poly_no_draft_row, |p: &mut ServerProfile, v| {
        p.polystrata.no_draft = v
    });
    bind_switch!(poly_no_graphs_row, |p: &mut ServerProfile, v| {
        p.polystrata.no_graphs = v
    });
    bind_spin!(poly_prompt_batch_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.prompt_batch = v as u32
    });
    bind_entry!(poly_engine_exe_row, |p: &mut ServerProfile, v| {
        p.polystrata.engine_exe_override = v
    });
    bind_entry!(poly_tokenizer_row, |p: &mut ServerProfile, v| {
        p.polystrata.tokenizer_path = v
    });

    bind_entry!(extra_args_row, |p: &mut ServerProfile, v| p.extra_args = v);
    bind_entry!(extra_env_row, |p: &mut ServerProfile, v| p.extra_env = v);

    bind_switch!(no_mmproj_row, |p: &mut ServerProfile, v| {
        p.llama.no_mmproj = v
    });
    bind_entry!(models_dir_row, |p: &mut ServerProfile, v| p.models_dir = v);
    bind_spin!(models_max_row, |p: &mut ServerProfile, v: f64| {
        p.models_max = v as u32
    });
    bind_spin!(models_margin_row, |p: &mut ServerProfile, v: f64| {
        p.models_memory_margin_mib = v as u32
    });
    bind_spin!(idle_sleep_row, |p: &mut ServerProfile, v: f64| {
        p.sleep_idle_seconds = v as i32
    });

    bind_switch!(sycl_env_row, |p: &mut ServerProfile, v| p.sycl_env_auto = v);
    bind_switch!(isolate_env_row, |p: &mut ServerProfile, v| {
        p.isolate_gpu_env = v
    });
    bind_spin!(ctx_row, |p: &mut ServerProfile, v: f64| p.ctx_size = v as u32);
    bind_spin!(parallel_row, |p: &mut ServerProfile, v: f64| {
        p.parallel_slots = v as i32
    });
    bind_entry!(llama_ngl_row, |p: &mut ServerProfile, v| {
        p.llama.gpu_layers = v
    });
    bind_combo!(llama_split_combo, |p: &mut ServerProfile, v| {
        p.llama.split_mode = v
    });
    bind_entry!(llama_tsplit_row, |p: &mut ServerProfile, v| {
        p.llama.tensor_split = v
    });
    bind_entry!(llama_dev_override_row, |p: &mut ServerProfile, v| {
        p.llama.device_override = v
    });
    bind_entry!(strata_roles_row, |p: &mut ServerProfile, v| {
        p.strata.gpu_roles = v
    });
    bind_spin!(strata_ram_keep_row, |p: &mut ServerProfile, v: f64| {
        p.strata.ram_keep_gib = v as u32
    });
    bind_entry!(strata_arena_row, |p: &mut ServerProfile, v| {
        p.strata.shared_expert_arena = v
    });
    bind_spin!(poly_vram_res_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.vram_reserve_mib = v as u32
    });
    bind_spin!(poly_ram_exp_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.ram_experts_mib = v as i32
    });
    bind_spin!(poly_min_vram_row, |p: &mut ServerProfile, v: f64| {
        p.polystrata.min_free_vram_mib = v as u32
    });
    bind_entry!(poly_layer_split_row, |p: &mut ServerProfile, v| {
        p.polystrata.layer_split = v
    });
    bind_switch!(poly_lock_exp_row, |p: &mut ServerProfile, v| {
        p.polystrata.lock_experts = v
    });
    bind_combo!(poly_kv_stream_combo, |p: &mut ServerProfile, v| {
        p.polystrata.kv_streaming = v
    });
    bind_switch!(poly_kv_whole_row, |p: &mut ServerProfile, v| {
        p.polystrata.kv_whole = v
    });
    bind_switch!(poly_kv_grow_row, |p: &mut ServerProfile, v| {
        p.polystrata.kv_grow = v
    });
    bind_switch!(poly_elastic_row, |p: &mut ServerProfile, v| {
        p.polystrata.vram_elastic = v
    });

    // ==================== ÖNBELLEK VE ARAÇ ÇUBUĞU DÜĞMELERİ ====================
    {
        let rebuild_cache = rebuild_cached_models_ui.clone();
        cache_filter_entry.connect_search_changed(move |_| {
            rebuild_cache();
        });
    }

    {
        let st = state.clone();
        let rebuild_cache = rebuild_cached_models_ui.clone();
        let toast_c = toast_overlay.clone();
        refresh_cache_btn.connect_clicked(move |_| {
            let (settings, m_dir) = {
                let guard = st.borrow();
                (
                    guard.config.settings.clone(),
                    guard.current_profile().map(|p| p.models_dir.clone()),
                )
            };
            let models = discover_cached_models(&settings, m_dir.as_deref());
            let count = models.len();
            st.borrow_mut().cached_models = models;
            rebuild_cache();
            toast_c.add_toast(adw::Toast::new(&format!(
                "Yerel kütüphane yenilendi: {count} model bulundu."
            )));
        });
    }

    {
        let st = state.clone();
        let win_mf = window.clone();
        let rebuild_cache = rebuild_cached_models_ui.clone();
        let toast_mf = toast_overlay.clone();
        let home_mf = home_dir_hint.clone();

        add_model_folder_btn.connect_clicked(move |_| {
            let dlg = gtk::FileDialog::builder()
                .title("Taranacak Yerel Model Klasörü Seçin")
                .modal(true)
                .build();
            if let Some(dir) = home_mf.clone().filter(|d| d.is_dir()) {
                let gf = gtk::gio::File::for_path(dir);
                dlg.set_initial_folder(Some(&gf));
            }

            let st_in = st.clone();
            let rc_in = rebuild_cache.clone();
            let ts_in = toast_mf.clone();
            dlg.select_folder(Some(&win_mf), gtk::gio::Cancellable::NONE, move |res| {
                if let Ok(file) = res {
                    if let Some(path) = file.path() {
                        let p_str = path.display().to_string();
                        let (settings, m_dir) = {
                            let mut guard = st_in.borrow_mut();
                            if guard.config.settings.extra_model_dirs.trim().is_empty() {
                                guard.config.settings.extra_model_dirs = p_str.clone();
                            } else if !guard.config.settings.extra_model_dirs.contains(&p_str) {
                                guard.config.settings.extra_model_dirs.push('\n');
                                guard.config.settings.extra_model_dirs.push_str(&p_str);
                            }
                            let _ = guard.config.save();
                            (
                                guard.config.settings.clone(),
                                guard.current_profile().map(|p| p.models_dir.clone()),
                            )
                        };
                        let found = discover_cached_models(&settings, m_dir.as_deref());
                        let count = found.len();
                        st_in.borrow_mut().cached_models = found;
                        rc_in();
                        ts_in.add_toast(adw::Toast::new(&format!(
                            "'{}' eklendi ({count} toplam model).",
                            shorten_home(&path)
                        )));
                    }
                }
            });
        });
    }

    // Kenar çubuğu seçim değişikliği
    {
        let st = state.clone();
        let upd = updating_ui.clone();
        let load_form = call_load_form.clone();
        profile_listbox.connect_row_selected(move |_, row_opt| {
            if upd.get() {
                return;
            }
            if let Some(row) = row_opt {
                let idx = row.index();
                if idx >= 0 {
                    let mut guard = st.borrow_mut();
                    let u_idx = idx as usize;
                    if u_idx < guard.config.profiles.len() {
                        guard.selected_idx = u_idx;
                    }
                    drop(guard);
                    load_form();
                }
            }
        });
    }

    // Router şablonuna yeni model ekle
    {
        let st = state.clone();
        let rebuild_rm = rebuild_router_models_ui.clone();
        let prev = refresh_banners_and_preview.clone();
        add_router_model_btn.connect_clicked(move |_| {
            let default_src = {
                let guard = st.borrow();
                guard
                    .cached_models
                    .iter()
                    .find(|m| !m.is_safetensors_only && m.origin != CacheOrigin::PolyStrataConfig)
                    .map(|m| m.local_path.display().to_string())
                    .unwrap_or_else(|| "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M".to_string())
            };
            if let Some(p) = st.borrow_mut().current_profile_mut() {
                let n = p.router_models.len() + 1;
                p.router_models.push(RouterModelEntry {
                    alias: format!("model-{n}"),
                    source: default_src,
                    draft_source: String::new(),
                    ctx_size: 32768,
                    gpu_layers: "all".to_string(),
                    device_override: String::new(),
                });
            }
            if let Some(cb) = rebuild_rm.borrow().as_ref().cloned() {
                cb();
            }
            prev();
        });
    }

    // HF modelini yerel önbelleğe indir
    {
        let st = state.clone();
        let tx_dl = tx.clone();
        let toast_dl = toast_overlay.clone();
        pull_hf_btn.connect_clicked(move |_| {
            let (prof_id, repo_spec, settings) = {
                let guard = st.borrow();
                let Some(p) = guard.current_profile() else {
                    return;
                };
                (
                    p.id.clone(),
                    p.hf_repo.clone(),
                    guard.config.settings.clone(),
                )
            };
            if repo_spec.trim().is_empty() {
                toast_dl.add_toast(adw::Toast::new("Önce bir Hugging Face depo kimliği girin."));
                return;
            }
            toast_dl.add_toast(adw::Toast::new(&format!(
                "'{}' arka planda indiriliyor…",
                repo_spec.trim()
            )));
            let tx_bg = tx_dl.clone();
            thread::spawn(move || {
                let res = download_hf_repo_to_local(&repo_spec, None, &settings);
                let _ = tx_bg.send_blocking(RuntimeEvent::HfDownloadFinished {
                    profile_id: prof_id,
                    result: res,
                });
            });
        });
    }

    // Çalışan sunucuda VRAM boşalt
    {
        let st = state.clone();
        let toast_u = toast_overlay.clone();
        unload_vram_btn.connect_clicked(move |_| {
            let prof_opt = st.borrow().current_profile().cloned();
            let Some(p) = prof_opt else {
                return;
            };
            let (u_tx, u_rx) = async_channel::bounded::<Result<String, String>>(1);
            thread::spawn(move || {
                let res = request_remote_unload(p.engine, &p.host, p.port, &p.api_key, None);
                let _ = u_tx.send_blocking(res);
            });
            let toast_inner = toast_u.clone();
            gtk::glib::spawn_future_local(async move {
                if let Ok(res) = u_rx.recv().await {
                    match res {
                        Ok(msg) => toast_inner.add_toast(adw::Toast::new(&msg)),
                        Err(err) => toast_inner.add_toast(adw::Toast::new(&err)),
                    }
                }
            });
        });
    }

    // GPU listesini yenile
    {
        let st = state.clone();
        let rebuild_gpus = rebuild_gpu_rows.clone();
        let prev = refresh_banners_and_preview.clone();
        let toast_g = toast_overlay.clone();
        refresh_gpu_btn.connect_clicked(move |_| {
            let (probe_bin, fp_host) = {
                let guard = st.borrow();
                let ov = guard
                    .current_profile()
                    .filter(|p| p.engine == EngineKind::LlamaServer)
                    .map(|p| p.binary_override.as_str())
                    .unwrap_or("");
                (
                    resolve_binary_path(
                        ov,
                        &guard.config.settings.llama_server_bin,
                        "llama-server",
                        &guard.config.settings,
                    ),
                    guard.config.settings.flatpak_host_spawn,
                )
            };
            let discovered = discover_gpus(Some(&probe_bin), fp_host);
            let count = discovered.len();
            st.borrow_mut().gpus = discovered;
            rebuild_gpus();
            prev();
            toast_g.add_toast(adw::Toast::new(&format!("{count} GPU aygıtı tespit edildi.")));
        });
    }

    // JSON önizleme penceresi
    {
        let json_ref = current_json_preview.clone();
        let win_j = window.clone();
        let toast_j = toast_overlay.clone();
        preview_json_btn.connect_clicked(move |_| {
            if let Some((cfg_path, json_body)) = json_ref.borrow().clone() {
                present_json_preview_window(&win_j, &cfg_path, &json_body, toast_j.clone());
            }
        });
    }

    // Komutu panoya kopyala
    {
        let cmd_row = cmd_detail_row.clone();
        let toast_c = toast_overlay.clone();
        copy_cmd_btn.connect_clicked(move |_| {
            if let Some(display) = gtk::gdk::Display::default() {
                display.clipboard().set_text(&cmd_row.title());
                toast_c.add_toast(adw::Toast::new("Başlangıç komutu panoya kopyalandı."));
            }
        });
    }
    {
        let st = state.clone();
        let toast_c = toast_overlay.clone();
        cfg_copy_cmd_btn.connect_clicked(move |_| {
            let guard = st.borrow();
            if let Some(p) = guard.current_profile() {
                if let Ok(plan) = build_launch_plan(p, &guard.config.settings, &guard.gpus, false) {
                    let txt = plan.format_shell_preview(false);
                    if let Some(disp) = gtk::gdk::Display::default() {
                        disp.clipboard().set_text(&txt);
                        toast_c.add_toast(adw::Toast::new("Komut panoya kopyalandı."));
                    }
                }
            }
        });
    }

    // OpenAI /v1 URL kopyala
    {
        let st = state.clone();
        let toast_c = toast_overlay.clone();
        copy_url_inline_btn.connect_clicked(move |_| {
            let url_opt = st
                .borrow()
                .current_profile()
                .map(|p| format!("http://{}:{}/v1", connect_host_for(&p.host), p.port));
            if let (Some(url), Some(display)) = (url_opt, gtk::gdk::Display::default()) {
                display.clipboard().set_text(&url);
                toast_c.add_toast(adw::Toast::new(&format!("Kopyalandı: {url}")));
            }
        });
    }

    // Web arayüzünü tarayıcıda aç
    {
        let st = state.clone();
        let toast_w = toast_overlay.clone();
        open_webui_btn.connect_clicked(move |_| {
            let url_opt = st
                .borrow()
                .current_profile()
                .map(|p| format!("http://{}:{}", connect_host_for(&p.host), p.port));
            if let Some(url) = url_opt {
                if let Err(e) = gtk::gio::AppInfo::launch_default_for_uri(
                    &url,
                    gtk::gio::AppLaunchContext::NONE,
                ) {
                    toast_w.add_toast(adw::Toast::new(&format!("Tarayıcı açılamadı: {e}")));
                }
            }
        });
    }

    // Günlükleri temizle
    {
        let st = state.clone();
        let buf = log_buffer.clone();
        clear_log_btn.connect_clicked(move |_| {
            let id_opt = st.borrow().current_profile().map(|p| p.id.clone());
            if let Some(id) = id_opt {
                if let Some(rt) = st.borrow_mut().runtimes.get_mut(&id) {
                    rt.logs.clear();
                }
            }
            buf.set_text("");
        });
    }

    // Zorla sonlandır
    {
        let st = state.clone();
        let win_k = window.clone();
        let runner_k = runner.clone();
        force_kill_btn.connect_clicked(move |_| {
            let prof_opt = st
                .borrow()
                .current_profile()
                .map(|p| (p.id.clone(), p.name.clone()));
            let Some((id, name)) = prof_opt else {
                return;
            };
            let dlg = adw::AlertDialog::new(
                Some(&format!("'{}' zorla sonlandırılsın mı?", name)),
                Some("SIGKILL süreç grubunu anında kapatır. Önce normal 'Durdur' düğmesini denemeniz önerilir."),
            );
            dlg.add_response("cancel", "İptal");
            dlg.add_response("kill", "Zorla Sonlandır");
            dlg.set_response_appearance("kill", adw::ResponseAppearance::Destructive);
            dlg.set_default_response(Some("cancel"));
            dlg.set_close_response("cancel");

            let runner_inner = runner_k.clone();
            dlg.connect_response(None, move |_, resp| {
                if resp == "kill" {
                    runner_inner.stop_profile(&id, true);
                }
            });
            dlg.present(Some(&win_k));
        });
    }

    // Profili çoğalt
    {
        let st = state.clone();
        let rebuild_sb = rebuild_sidebar.clone();
        let load_form = call_load_form.clone();
        let toast_d = toast_overlay.clone();
        duplicate_profile_btn.connect_clicked(move |_| {
            let mut guard = st.borrow_mut();
            let Some(mut cloned) = guard.current_profile().cloned() else {
                return;
            };
            let next_n = guard.config.profiles.len() + 1;
            cloned.id = format!("{}-copy-{}", cloned.id, next_n);
            cloned.name = format!("{} (Kopya)", cloned.name);
            cloned.port = cloned.port.saturating_add(1);
            guard.config.profiles.push(cloned);
            guard.selected_idx = guard.config.profiles.len() - 1;
            let _ = guard.config.save();
            drop(guard);

            rebuild_sb();
            load_form();
            toast_d.add_toast(adw::Toast::new("Profil yeni portla çoğaltıldı."));
        });
    }

    // Profili sil
    {
        let st = state.clone();
        let win_d = window.clone();
        let runner_d = runner.clone();
        let rebuild_sb = rebuild_sidebar.clone();
        let load_form = call_load_form.clone();
        let toast_d = toast_overlay.clone();

        delete_profile_btn.connect_clicked(move |_| {
            let (count, id_name) = {
                let guard = st.borrow();
                (
                    guard.config.profiles.len(),
                    guard
                        .current_profile()
                        .map(|p| (p.id.clone(), p.name.clone())),
                )
            };
            if count <= 1 {
                toast_d.add_toast(adw::Toast::new("En az bir sunucu profili kalmalıdır."));
                return;
            }
            let Some((id, name)) = id_name else {
                return;
            };

            let dlg = adw::AlertDialog::new(
                Some(&format!("'{}' profili silinsin mi?", name)),
                Some("Yalnızca profil kaydı silinir; yerel model dosyalarınıza dokunulmaz."),
            );
            dlg.add_response("cancel", "İptal");
            dlg.add_response("delete", "Profili Sil");
            dlg.set_response_appearance("delete", adw::ResponseAppearance::Destructive);
            dlg.set_default_response(Some("cancel"));
            dlg.set_close_response("cancel");

            let st_in = st.clone();
            let run_in = runner_d.clone();
            let sb_in = rebuild_sb.clone();
            let lf_in = load_form.clone();
            dlg.connect_response(None, move |_, resp| {
                if resp == "delete" {
                    if run_in.is_running(&id) {
                        run_in.stop_profile(&id, false);
                    }
                    let mut guard = st_in.borrow_mut();
                    guard.config.profiles.retain(|p| p.id != id);
                    if guard.selected_idx >= guard.config.profiles.len() {
                        guard.selected_idx = guard.config.profiles.len().saturating_sub(1);
                    }
                    let _ = guard.config.save();
                    drop(guard);

                    sb_in();
                    lf_in();
                }
            });
            dlg.present(Some(&win_d));
        });
    }

    // Seçili sunucuyu Başlat / Durdur
    let toggle_current_server: Rc<dyn Fn()> = {
        let st = state.clone();
        let runner_t = runner.clone();
        let toast_t = toast_overlay.clone();
        let view_stack_t = view_stack.clone();
        let log_buf_t = log_buffer.clone();
        let log_vw_t = log_view.clone();
        let log_mk_t = log_end_mark.clone();

        Rc::new(move || {
            let (prof_opt, settings, gpus) = {
                let guard = st.borrow();
                let _ = guard.config.save();
                (
                    guard.current_profile().cloned(),
                    guard.config.settings.clone(),
                    guard.gpus.clone(),
                )
            };
            let Some(prof) = prof_opt else {
                return;
            };
            if runner_t.is_running(&prof.id) {
                runner_t.stop_profile(&prof.id, false);
            } else {
                match runner_t.start_profile(&prof, &settings, &gpus) {
                    Ok(()) => {
                        view_stack_t.set_visible_child_name("logs");
                    }
                    Err(e) => {
                        let msg = format!("✖ Başlatma hatası: {e}\n");
                        {
                            let mut guard = st.borrow_mut();
                            let rt = guard.runtimes.entry(prof.id.clone()).or_default();
                            rt.logs.push_back(msg.clone());
                        }
                        let mut end = log_buf_t.end_iter();
                        log_buf_t.insert(&mut end, &msg);
                        let end = log_buf_t.end_iter();
                        log_buf_t.move_mark(&log_mk_t, &end);
                        log_vw_t.scroll_mark_onscreen(&log_mk_t);
                        toast_t.add_toast(adw::Toast::new(&e));
                    }
                }
            }
        })
    };

    {
        let toggle_fn = toggle_current_server.clone();
        toggle_run_btn.connect_clicked(move |_| toggle_fn());
    }

    // Toplu başlatma ve durdurma
    {
        let st = state.clone();
        let runner_b = runner.clone();
        let toast_b = toast_overlay.clone();
        start_batch_btn.connect_clicked(move |_| {
            let (batch_profiles, settings, gpus) = {
                let guard = st.borrow();
                let _ = guard.config.save();
                let list: Vec<ServerProfile> = guard
                    .config
                    .profiles
                    .iter()
                    .filter(|p| p.batch_selected)
                    .cloned()
                    .collect();
                (list, guard.config.settings.clone(), guard.gpus.clone())
            };
            if batch_profiles.is_empty() {
                toast_b.add_toast(adw::Toast::new(
                    "Toplu başlatma için işaretlenmiş profil yok.",
                ));
                return;
            }
            let mut started = 0usize;
            for p in batch_profiles {
                if !runner_b.is_running(&p.id) {
                    if let Err(e) = runner_b.start_profile(&p, &settings, &gpus) {
                        toast_b.add_toast(adw::Toast::new(&format!("{}: {e}", p.name)));
                    } else {
                        started += 1;
                    }
                }
            }
            if started > 0 {
                toast_b.add_toast(adw::Toast::new(&format!(
                    "{started} sunucu eşzamanlı başlatıldı."
                )));
            }
        });
    }

    {
        let runner_all = runner.clone();
        let toast_all = toast_overlay.clone();
        stop_all_btn.connect_clicked(move |_| {
            runner_all.stop_all();
            toast_all.add_toast(adw::Toast::new("Çalışan tüm sunuculara SIGTERM gönderildi."));
        });
    }

    // ==================== UYGULAMA EYLEMLERİ VE KISAYOLLAR ====================
    {
        let act = gtk::gio::SimpleAction::new("new-profile", None);
        let st = state.clone();
        let rebuild_sb = rebuild_sidebar.clone();
        let load_form = call_load_form.clone();
        act.connect_activate(move |_, _| {
            let mut guard = st.borrow_mut();
            let idx = guard.config.profiles.len() + 1;
            let used_ports: Vec<u16> = guard.config.profiles.iter().map(|p| p.port).collect();
            let mut port = 9931u16;
            while used_ports.contains(&port) {
                port = port.saturating_add(1);
            }
            let auto_bin = guard
                .binaries
                .iter()
                .find(|b| b.engine == EngineKind::LlamaServer)
                .map(|b| b.full_path.display().to_string())
                .unwrap_or_default();
            let first_cached = guard
                .cached_models
                .iter()
                .find(|m| !m.is_safetensors_only && m.origin != CacheOrigin::PolyStrataConfig)
                .cloned();

            let mut new_p = ServerProfile {
                id: format!("server-profile-{idx}"),
                name: format!("Yeni LLM Sunucusu #{idx}"),
                port,
                binary_override: auto_bin,
                local_model_path: first_cached
                    .as_ref()
                    .map(|m| m.local_path.display().to_string())
                    .unwrap_or_default(),
                source_mode: ModelSourceMode::LocalPath,
                router_models: Vec::new(),
                ..ServerProfile::default()
            };
            if let Some(cm) = first_cached {
                let hint = format!("{} {}", cm.display_title, cm.local_path.display());
                sync_profile_model_metadata(
                    &mut new_p,
                    &hint,
                    cm.quant_tag.as_deref(),
                    cm.inferred_poly_family,
                    cm.inferred_strata_family,
                );
            }
            guard.config.profiles.push(new_p);
            guard.selected_idx = guard.config.profiles.len() - 1;
            let _ = guard.config.save();
            drop(guard);

            rebuild_sb();
            load_form();
        });
        app.add_action(&act);
        app.set_accels_for_action("app.new-profile", &["<Primary>n"]);
    }

    {
        let act = gtk::gio::SimpleAction::new("toggle-run", None);
        let toggle_fn = toggle_current_server.clone();
        act.connect_activate(move |_, _| toggle_fn());
        app.add_action(&act);
        app.set_accels_for_action("app.toggle-run", &["<Primary>r"]);
    }

    {
        let act = gtk::gio::SimpleAction::new("save-config", None);
        let st = state.clone();
        let toast_s = toast_overlay.clone();
        act.connect_activate(move |_, _| {
            let res = st.borrow().config.save();
            match res {
                Ok(()) => toast_s.add_toast(adw::Toast::new(tr("Yapılandırma kaydedildi."))),
                Err(e) => toast_s.add_toast(adw::Toast::new(&e)),
            }
        });
        app.add_action(&act);
        app.set_accels_for_action("app.save-config", &["<Primary>s"]);
    }

    {
        let act = gtk::gio::SimpleAction::new("preferences", None);
        let st = state.clone();
        let win_p = window.clone();
        let load_form = call_load_form.clone();
        let toast_p = toast_overlay.clone();
        act.connect_activate(move |_, _| {
            present_preferences_window(&win_p, st.clone(), load_form.clone(), toast_p.clone());
        });
        app.add_action(&act);
        app.set_accels_for_action("app.preferences", &["<Primary>comma"]);
    }

    let hf_results_sink: Rc<RefCell<Option<Rc<dyn Fn(Result<Vec<HfModelHit>, String>)>>>> =
        Rc::new(RefCell::new(None));
    {
        let act = gtk::gio::SimpleAction::new("hf-search", None);
        let st = state.clone();
        let win_h = window.clone();
        let tx_h = tx.clone();
        let sink_h = hf_results_sink.clone();
        let load_form = call_load_form.clone();
        let toast_h = toast_overlay.clone();
        act.connect_activate(move |_, _| {
            present_hf_search_window(
                &win_h,
                st.clone(),
                tx_h.clone(),
                sink_h.clone(),
                load_form.clone(),
                toast_h.clone(),
            );
        });
        app.add_action(&act);
        app.set_accels_for_action("app.hf-search", &["<Primary>f"]);
    }

    {
        let act = gtk::gio::SimpleAction::new("shortcuts", None);
        let win_s = window.clone();
        act.connect_activate(move |_, _| {
            let builder = gtk::Builder::from_string(SHORTCUTS_UI_XML);
            if let Some(sw) = builder.object::<gtk::ShortcutsWindow>("shortcuts_window") {
                sw.set_transient_for(Some(&win_s));
                sw.present();
            }
        });
        app.add_action(&act);
        app.set_accels_for_action("app.shortcuts", &["<Primary>question"]);
    }

    for (action_name, page_name, accel) in [
        ("tab-config", "config", "<Primary>1"),
        ("tab-library", "library", "<Primary>2"),
        ("tab-logs", "logs", "<Primary>3"),
    ] {
        let act = gtk::gio::SimpleAction::new(action_name, None);
        let vs = view_stack.clone();
        act.connect_activate(move |_, _| {
            vs.set_visible_child_name(page_name);
        });
        app.add_action(&act);
        app.set_accels_for_action(&format!("app.{action_name}"), &[accel]);
    }

    {
        let act = gtk::gio::SimpleAction::new("about", None);
        let win_a = window.clone();
        act.connect_activate(move |_, _| {
            let about = adw::AboutDialog::builder()
                .application_name("LLM Conductor")
                .application_icon("io.github.oerisen.LlmConductor")
                .developer_name("İbrahim Özgür ERİŞEN (Kod: Gemini)")
                .copyright("© 2026 İbrahim Özgür ERİŞEN")
                .website("https://github.com/oerisen/llm-conductor")
                .issue_url("https://github.com/oerisen/llm-conductor/issues")
                .version(env!("CARGO_PKG_VERSION"))
                .comments(tr("llama-server, Strata ve PolyStrata için şeffaf, GNOME HIG uyumlu çoklu-LLM masaüstü başlatıcısı. Bağışlarınızı açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya yapabilirsiniz."))
                .license_type(gtk::License::Apache20)
                .build();
            about.set_developers(&[
                "İbrahim Özgür ERİŞEN (Proje Sahibi ve Bakım) https://github.com/oerisen",
                "Gemini — Google (Kod Yazarı)",
            ]);
            about.add_link("ÇYDD — Website (EN)", "https://www.cydd.org.tr/pages/about-us-2/");
            about.add_link(
                tr("Bağış: ÇYDD (Açıklama: LLM Conductor)"),
                "https://fonzip.com/cydd/genel-bagis",
            );
            about.add_link("Darüşşafaka — Website (EN)", "https://www.darussafaka.org/en");
            about.add_link(
                tr("Bağış: Darüşşafaka (Açıklama: LLM Conductor)"),
                "https://www.darussafaka.org/en/donation/donation",
            );
            about.present(Some(&win_a));
        });
        app.add_action(&act);
    }

    {
        let act = gtk::gio::SimpleAction::new("quit", None);
        let win_q = window.clone();
        act.connect_activate(move |_, _| {
            win_q.close();
        });
        app.add_action(&act);
        app.set_accels_for_action("app.quit", &["<Primary>q"]);
    }

    {
        let act = gtk::gio::SimpleAction::new("help", None);
        let win_h = window.clone();
        act.connect_activate(move |_, _| {
            show_help_dialog(&win_h);
        });
        app.add_action(&act);
        app.set_accels_for_action("app.help", &["F1"]);
    }

    {
        let act = gtk::gio::SimpleAction::new("donate", None);
        let win_d = window.clone();
        act.connect_activate(move |_, _| {
            show_donate_dialog(&win_d);
        });
        app.add_action(&act);
    }

    {
        let st = state.clone();
        let runner_close = runner.clone();
        window.connect_close_request(move |_| {
            let _ = st.borrow().config.save();
            runner_close.stop_all();
            gtk::glib::Propagation::Proceed
        });
    }

    // ==================== ARKA PLAN OLAY DÖNGÜSÜ ====================
    {
        let st = state.clone();
        let rebuild_sb = rebuild_sidebar.clone();
        let rebuild_live = rebuild_live_models_box.clone();
        let prev = refresh_banners_and_preview.clone();
        let load_form = call_load_form.clone();
        let log_buf = log_buffer.clone();
        let log_vw = log_view.clone();
        let log_mk = log_end_mark.clone();
        let toast_ev = toast_overlay.clone();
        let hf_sink = hf_results_sink.clone();

        gtk::glib::spawn_future_local(async move {
            while let Ok(ev) = rx.recv().await {
                match ev {
                    RuntimeEvent::StatusChanged {
                        profile_id,
                        status,
                        pid,
                    } => {
                        {
                            let mut guard = st.borrow_mut();
                            let rt = guard.runtimes.entry(profile_id).or_default();
                            rt.status = status;
                            rt.pid = pid;
                        }
                        rebuild_sb();
                        prev();
                    }
                    RuntimeEvent::LogLine { profile_id, line } => {
                        let (is_current, rebuild_full) = {
                            let mut guard = st.borrow_mut();
                            let is_cur = guard
                                .current_profile()
                                .map(|p| p.id == profile_id)
                                .unwrap_or(false);
                            let rt = guard.runtimes.entry(profile_id).or_default();
                            rt.logs.push_back(line.clone());
                            let mut trimmed = false;
                            while rt.logs.len() > MAX_LOG_LINES {
                                rt.logs.pop_front();
                                trimmed = true;
                            }
                            let full = if trimmed {
                                Some(rt.logs.iter().cloned().collect::<String>())
                            } else {
                                None
                            };
                            (is_cur, full)
                        };

                        if is_current {
                            if let Some(all_txt) = rebuild_full {
                                log_buf.set_text(&all_txt);
                            } else {
                                let mut end = log_buf.end_iter();
                                log_buf.insert(&mut end, &line);
                            }
                            let end = log_buf.end_iter();
                            log_buf.move_mark(&log_mk, &end);
                            log_vw.scroll_mark_onscreen(&log_mk);
                        }
                    }
                    RuntimeEvent::ModelsUpdated { profile_id, models } => {
                        let is_current = {
                            let mut guard = st.borrow_mut();
                            let cur_id = guard.current_profile().map(|p| p.id.clone());
                            let rt = guard.runtimes.entry(profile_id.clone()).or_default();
                            rt.live_models = models;
                            cur_id.as_deref() == Some(profile_id.as_str())
                        };
                        if is_current {
                            rebuild_live();
                        }
                    }
                    RuntimeEvent::HfSearchFinished(res) => {
                        if let Some(cb) = hf_sink.borrow().as_ref().cloned() {
                            cb(res);
                        }
                    }
                    RuntimeEvent::HfDownloadFinished { profile_id, result } => match result {
                        Ok(dest_path) => {
                            let path_str = dest_path.display().to_string();
                            let mut is_current = false;
                            {
                                let mut guard = st.borrow_mut();
                                let cur_id = guard.current_profile().map(|p| p.id.clone());
                                if let Some(p) =
                                    guard.config.profiles.iter_mut().find(|p| p.id == profile_id)
                                {
                                    p.local_model_path = path_str.clone();
                                    p.source_mode = ModelSourceMode::LocalPath;
                                    p.polystrata.config_json_path.clear();
                                    p.strata.config_json_path.clear();
                                    sync_profile_model_metadata(
                                        p, &path_str, None, None, None,
                                    );
                                }
                                let settings_c = guard.config.settings.clone();
                                guard.cached_models = discover_cached_models(&settings_c, None);
                                let _ = guard.config.save();
                                if cur_id.as_deref() == Some(profile_id.as_str()) {
                                    is_current = true;
                                }
                            }
                            if is_current {
                                load_form();
                            }
                            toast_ev.add_toast(adw::Toast::new(&format!(
                                "Model indirildi: {path_str}"
                            )));
                        }
                        Err(err) => {
                            toast_ev.add_toast(adw::Toast::new(&err));
                        }
                    },
                }
            }
        });
    }

    rebuild_sidebar();
    call_load_form();
    window.present();

    let should_show_first_run = {
        let mut st = state.borrow_mut();
        if !st.config.settings.first_run_shown {
            st.config.settings.first_run_shown = true;
            let _ = st.config.save();
            true
        } else {
            false
        }
    };
    if should_show_first_run {
        let win_f = window.clone();
        gtk::glib::idle_add_local_once(move || {
            show_help_dialog(&win_f);
        });
    }
}

fn present_json_preview_window(
    parent: &adw::ApplicationWindow,
    cfg_path: &Path,
    json_body: &str,
    toast_overlay: adw::ToastOverlay,
) {
    let toolbar = adw::ToolbarView::new();
    let header = adw::HeaderBar::new();
    let short_path = shorten_home(cfg_path);
    header.set_title_widget(Some(&adw::WindowTitle::new(
        "Sunucu JSON Yapılandırması (--config)",
        &short_path,
    )));

    let copy_btn = gtk::Button::builder()
        .icon_name("edit-copy-symbolic")
        .label("JSON Kopyala")
        .build();
    copy_btn.add_css_class("flat");
    header.pack_end(&copy_btn);
    toolbar.add_top_bar(&header);

    let outer = gtk::Box::new(gtk::Orientation::Vertical, 8);
    outer.set_margin_top(12);
    outer.set_margin_bottom(12);
    outer.set_margin_start(14);
    outer.set_margin_end(14);

    let path_lbl = gtk::Label::builder()
        .label(&format!("Dosya yolu: {}", cfg_path.display()))
        .selectable(true)
        .wrap(true)
        .xalign(0.0)
        .build();
    path_lbl.add_css_class("dim-label");
    outer.append(&path_lbl);

    let buf = gtk::TextBuffer::new(None);
    buf.set_text(json_body);
    let tv = gtk::TextView::with_buffer(&buf);
    tv.set_editable(false);
    tv.set_monospace(true);
    tv.set_wrap_mode(gtk::WrapMode::WordChar);
    tv.set_top_margin(10);
    tv.set_bottom_margin(10);
    tv.set_left_margin(12);
    tv.set_right_margin(12);

    let scroll = gtk::ScrolledWindow::builder()
        .vexpand(true)
        .hexpand(true)
        .child(&tv)
        .build();
    scroll.add_css_class("card");
    outer.append(&scroll);
    toolbar.set_content(Some(&outer));

    let json_owned = json_body.to_string();
    copy_btn.connect_clicked(move |_| {
        if let Some(display) = gtk::gdk::Display::default() {
            display.clipboard().set_text(&json_owned);
            toast_overlay.add_toast(adw::Toast::new("JSON yapılandırması panoya kopyalandı."));
        }
    });

    let win = adw::Window::builder()
        .transient_for(parent)
        .modal(true)
        .title("Sunucu JSON Yapılandırması")
        .default_width(680)
        .default_height(520)
        .content(&toolbar)
        .build();
    win.present();
}

fn present_preferences_window(
    parent: &adw::ApplicationWindow,
    state: Rc<RefCell<AppState>>,
    reload_all_ui: Rc<dyn Fn()>,
    toast_overlay: adw::ToastOverlay,
) {
    let settings_snap = state.borrow().config.settings.clone();
    let home_hint = dirs::home_dir();
    let bin_hint = preferred_user_bin_dir();
    let cache_hint = dirs::cache_dir();

    let toolbar = adw::ToolbarView::new();
    let header = adw::HeaderBar::new();
    header.set_title_widget(Some(&adw::WindowTitle::new(
        "Genel Ayarlar",
        "Hugging Face Önbelleği ve İkili Yolları",
    )));

    let save_btn = gtk::Button::builder().label("Kaydet").build();
    save_btn.add_css_class("suggested-action");
    header.pack_end(&save_btn);
    toolbar.add_top_bar(&header);

    let page = adw::PreferencesPage::new();

    let grp_hf = adw::PreferencesGroup::builder()
        .title("Hugging Face Kimlik ve Önbellek Dizinleri")
        .description("Yerel önbellek tarayıcısı ve tüm sunucular burada tanımlanan dizinleri paylaşır.")
        .build();

    let token_row = adw::PasswordEntryRow::builder()
        .use_markup(false)
        .title("Hugging Face Erişim Jetonu (HF_TOKEN)")
        .build();
    token_row.set_text(&settings_snap.hf_token);

    let endpoint_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("HF Uç Noktası (HF_ENDPOINT)")
        .build();
    endpoint_row.set_text(&settings_snap.hf_endpoint);

    let hf_home_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("HF Önbellek Dizini (HF_HOME, boşsa ~/.cache/huggingface)")
        .build();
    hf_home_row.set_text(&settings_snap.hf_home);

    let llama_cache_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("llama.cpp Önbellek Dizini (LLAMA_CACHE, boşsa ~/.cache/llama.cpp)")
        .build();
    llama_cache_row.set_text(&settings_snap.llama_cache);

    let extra_models_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Ek Yerel Model Klasörleri (Virgül veya iki nokta ile ayırın)")
        .build();
    extra_models_row.set_text(&settings_snap.extra_model_dirs);

    let offline_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Çevrimdışı Çalışma Kipi (HF_HUB_OFFLINE=1)")
        .subtitle("Ağ bağlantısı kurmadan yalnızca yerel önbellekteki ağırlıkları kullanır")
        .active(settings_snap.offline_mode)
        .build();

    grp_hf.add(&token_row);
    grp_hf.add(&endpoint_row);
    grp_hf.add(&hf_home_row);
    grp_hf.add(&llama_cache_row);
    grp_hf.add(&extra_models_row);
    grp_hf.add(&offline_row);
    page.add(&grp_hf);

    let grp_bins = adw::PreferencesGroup::builder()
        .title("Varsayılan İkili ve Kurulum Yolları")
        .description("~/.local/bin ve ~/bin otomatik taranır; ek ikili veya kurulum dizinlerini buradan belirleyebilirsiniz.")
        .build();

    let extra_bins_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Taranacak İkili Klasörleri (~/.local/bin, ~/bin vb.)")
        .build();
    extra_bins_row.set_text(&settings_snap.extra_bin_dirs);

    let llama_bin_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Varsayılan llama-server İkilisi")
        .build();
    llama_bin_row.set_text(&settings_snap.llama_server_bin);

    let strata_bin_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Varsayılan Strata İkilisi (strata-server / strata-server-sycl)")
        .build();
    strata_bin_row.set_text(&settings_snap.strata_bin);

    let strata_dir_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Strata Proje / Veri Dizini (İsteğe Bağlı)")
        .build();
    strata_dir_row.set_text(&settings_snap.strata_dir);

    let poly_bin_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("Varsayılan PolyStrata İkilisi (polystrata-server / polystrata-server-sycl)")
        .build();
    poly_bin_row.set_text(&settings_snap.polystrata_bin);

    let poly_dir_row = adw::EntryRow::builder()
        .use_markup(false)
        .title("PolyStrata Kurulum Dizini (örn: ~/PolyStrata)")
        .build();
    poly_dir_row.set_text(&settings_snap.polystrata_dir);

    let flatpak_host_row = adw::SwitchRow::builder()
        .use_markup(false)
        .title("Flatpak İçinde Ana Sistem İkililerini Çalıştır (flatpak-spawn --host)")
        .subtitle(if is_running_in_flatpak() {
            "Aktif: Uygulama şu an Flatpak kum havuzunda çalışıyor"
        } else {
            "Uygulama doğrudan ana sistemde çalışıyor; Flatpak olarak kurulduğunda devreye girer"
        })
        .active(settings_snap.flatpak_host_spawn)
        .build();

    grp_bins.add(&extra_bins_row);
    grp_bins.add(&llama_bin_row);
    grp_bins.add(&strata_bin_row);
    grp_bins.add(&strata_dir_row);
    grp_bins.add(&poly_bin_row);
    grp_bins.add(&poly_dir_row);
    let ui_lang_combo = ChoiceCombo::new(
        tr("Arayüz Dili (Dil / Language)"),
        tr("Değişiklik uygulama yeniden başlatıldığında geçerli olur"),
        &[
            ("auto", "Otomatik / Auto (Sistem)"),
            ("tr", "Türkçe (Türkiye / Kuzey Kıbrıs)"),
            ("az", "Azərbaycan dili"),
            ("ba", "Башҡортса"),
            ("en", "English"),
            ("ru", "Русский"),
            ("es", "Español"),
        ],
    );
    ui_lang_combo.set_by_value(&settings_snap.ui_language);

    grp_bins.add(&flatpak_host_row);
    grp_bins.add(&ui_lang_combo.row);
    page.add(&grp_bins);

    toolbar.set_content(Some(&page));

    let win = adw::Window::builder()
        .transient_for(parent)
        .modal(true)
        .title(tr("Genel Ayarlar"))
        .default_width(680)
        .default_height(640)
        .content(&toolbar)
        .build();

    attach_folder_picker(
        &hf_home_row,
        &win,
        "HF_HOME Önbellek Klasörü Seçin",
        cache_hint.clone(),
    );
    attach_folder_picker(
        &llama_cache_row,
        &win,
        "LLAMA_CACHE Klasörü Seçin",
        cache_hint,
    );
    attach_folder_picker(
        &extra_models_row,
        &win,
        "Yerel Model Klasörü Seçin",
        home_hint.clone(),
    );
    attach_folder_picker(
        &extra_bins_row,
        &win,
        "İkili (Binary) Klasörü Seçin",
        bin_hint.clone(),
    );
    attach_file_picker(
        &llama_bin_row,
        &win,
        "Varsayılan llama-server İkilisini Seçin",
        bin_hint.clone(),
        &[],
    );
    attach_file_picker(
        &strata_bin_row,
        &win,
        "Varsayılan Strata İkilisini Seçin",
        bin_hint.clone(),
        &[],
    );
    attach_folder_picker(
        &strata_dir_row,
        &win,
        "Strata Kurulum Klasörü Seçin",
        home_hint.clone(),
    );
    attach_file_picker(
        &poly_bin_row,
        &win,
        "Varsayılan PolyStrata İkilisini Seçin",
        bin_hint,
        &[],
    );
    attach_folder_picker(
        &poly_dir_row,
        &win,
        "PolyStrata Kurulum Klasörü Seçin",
        home_hint,
    );

    let win_c = win.clone();
    save_btn.connect_clicked(move |_| {
        let save_res = {
            let mut guard = state.borrow_mut();
            guard.config.settings.hf_token = token_row.text().to_string();
            guard.config.settings.hf_endpoint = endpoint_row.text().trim().to_string();
            guard.config.settings.hf_home = hf_home_row.text().trim().to_string();
            guard.config.settings.llama_cache = llama_cache_row.text().trim().to_string();
            guard.config.settings.extra_model_dirs = extra_models_row.text().trim().to_string();
            guard.config.settings.offline_mode = offline_row.is_active();
            guard.config.settings.extra_bin_dirs = extra_bins_row.text().trim().to_string();
            guard.config.settings.llama_server_bin = llama_bin_row.text().trim().to_string();
            guard.config.settings.strata_bin = strata_bin_row.text().trim().to_string();
            guard.config.settings.strata_dir = strata_dir_row.text().trim().to_string();
            guard.config.settings.polystrata_bin = poly_bin_row.text().trim().to_string();
            guard.config.settings.polystrata_dir = poly_dir_row.text().trim().to_string();
            guard.config.settings.flatpak_host_spawn = flatpak_host_row.is_active();
            let new_lang = ui_lang_combo.current_value().to_string();
            guard.config.settings.ui_language = new_lang.clone();
            crate::i18n::init(&new_lang);

            let s_clone = guard.config.settings.clone();
            guard.binaries = discover_binaries(&s_clone);
            guard.cached_models = discover_cached_models(&s_clone, None);
            guard.config.save()
        };
        reload_all_ui();
        match save_res {
            Ok(()) => {
                toast_overlay.add_toast(adw::Toast::new(
                    tr("Genel ayarlar kaydedildi, ikililer ve önbellek yenilendi."),
                ));
                win_c.close();
            }
            Err(e) => toast_overlay.add_toast(adw::Toast::new(&e)),
        }
    });

    win.present();
}

fn present_hf_search_window(
    parent: &adw::ApplicationWindow,
    state: Rc<RefCell<AppState>>,
    tx: Sender<RuntimeEvent>,
    sink: Rc<RefCell<Option<Rc<dyn Fn(Result<Vec<HfModelHit>, String>)>>>>,
    reload_form: Rc<dyn Fn()>,
    toast_overlay: adw::ToastOverlay,
) {
    let toolbar = adw::ToolbarView::new();
    let header = adw::HeaderBar::new();
    header.set_title_widget(Some(&adw::WindowTitle::new(
        "Çevrimiçi Hugging Face Hub Arama",
        "GGUF Modelleri",
    )));
    toolbar.add_top_bar(&header);

    let outer = gtk::Box::new(gtk::Orientation::Vertical, 10);
    outer.set_margin_top(12);
    outer.set_margin_bottom(12);
    outer.set_margin_start(14);
    outer.set_margin_end(14);

    let search_bar_box = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let search_entry = gtk::SearchEntry::builder()
        .placeholder_text("Model ara (örn: Qwen3.6 GGUF, Inkling, Qwen4, Gemma-4, DeepSeek)…")
        .hexpand(true)
        .build();

    let quant_entry = gtk::Entry::builder()
        .placeholder_text("Niceleme (örn: Q4_K_M)")
        .text("Q4_K_M")
        .width_chars(14)
        .build();

    let search_btn = gtk::Button::builder().label("Ara").build();
    search_btn.add_css_class("suggested-action");

    search_bar_box.append(&search_entry);
    search_bar_box.append(&quant_entry);
    search_bar_box.append(&search_btn);
    outer.append(&search_bar_box);

    let status_lbl = gtk::Label::builder()
        .label("Aramak istediğiniz model adını yazıp 'Ara' düğmesine basın.")
        .xalign(0.0)
        .build();
    status_lbl.add_css_class("dim-label");
    outer.append(&status_lbl);

    let results_list = make_boxed_listbox();

    let scroll = gtk::ScrolledWindow::builder()
        .vexpand(true)
        .hscrollbar_policy(gtk::PolicyType::Never)
        .child(&results_list)
        .build();
    outer.append(&scroll);
    toolbar.set_content(Some(&outer));

    let win = adw::Window::builder()
        .transient_for(parent)
        .modal(true)
        .title("Hugging Face Hub Arama")
        .default_width(720)
        .default_height(540)
        .content(&toolbar)
        .build();

    {
        let results_list_c = results_list.clone();
        let status_lbl_c = status_lbl.clone();
        let quant_entry_c = quant_entry.clone();
        let st_c = state.clone();
        let reload_c = reload_form.clone();
        let toast_c = toast_overlay.clone();
        let win_c = win.clone();

        *sink.borrow_mut() = Some(Rc::new(move |res| {
            while let Some(child) = results_list_c.first_child() {
                results_list_c.remove(&child);
            }

            match res {
                Err(err) => {
                    status_lbl_c.set_text(&err);
                }
                Ok(hits) => {
                    let is_llama_active = st_c
                        .borrow()
                        .current_profile()
                        .map(|p| p.engine == EngineKind::LlamaServer)
                        .unwrap_or(false);
                    status_lbl_c.set_text(&format!("{} GGUF deposu bulundu.", hits.len()));
                    for hit in hits {
                        let row = adw::ActionRow::builder()
                            .use_markup(false)
                            .title(&hit.repo_id)
                            .subtitle(&format!(
                                "{} · ⬇ {} indirme · ♥ {}",
                                hit.pipeline_tag, hit.downloads, hit.likes
                            ))
                            .build();

                        let use_single_btn = gtk::Button::builder()
                            .label("Ana Model")
                            .focus_on_click(false)
                            .valign(gtk::Align::Center)
                            .build();
                        use_single_btn.add_css_class("flat");

                        let add_router_btn = gtk::Button::builder()
                            .label("+ Router")
                            .focus_on_click(false)
                            .valign(gtk::Align::Center)
                            .build();
                        add_router_btn.add_css_class("flat");

                        let repo_a = hit.repo_id.clone();
                        let q_a = quant_entry_c.clone();
                        let st_a = st_c.clone();
                        let rl_a = reload_c.clone();
                        let ts_a = toast_c.clone();
                        let wn_a = win_c.clone();
                        use_single_btn.connect_clicked(move |_| {
                            let q = q_a.text();
                            let q_trim = q.trim();
                            let spec = if q_trim.is_empty() {
                                repo_a.clone()
                            } else {
                                format!("{repo_a}:{q_trim}")
                            };
                            let explicit_q = if q_trim.is_empty() {
                                None
                            } else {
                                Some(q_trim)
                            };
                            if let Some(p) = st_a.borrow_mut().current_profile_mut() {
                                p.hf_repo = spec.clone();
                                p.source_mode = ModelSourceMode::HuggingFace;
                                sync_profile_model_metadata(p, &spec, explicit_q, None, None);
                            }
                            let rl_inner = rl_a.clone();
                            let ts_inner = ts_a.clone();
                            let wn_inner = wn_a.clone();
                            gtk::glib::idle_add_local_once(move || {
                                rl_inner();
                                ts_inner.add_toast(adw::Toast::new(&format!(
                                    "HF modeli seçildi: {spec}"
                                )));
                                wn_inner.close();
                            });
                        });

                        let repo_b = hit.repo_id.clone();
                        let q_b = quant_entry_c.clone();
                        let st_b = st_c.clone();
                        let rl_b = reload_c.clone();
                        let ts_b = toast_c.clone();
                        add_router_btn.connect_clicked(move |_| {
                            let q = q_b.text();
                            let spec = if q.trim().is_empty() {
                                repo_b.clone()
                            } else {
                                format!("{}:{}", repo_b, q.trim())
                            };
                            let short_alias = repo_b
                                .split('/')
                                .next_back()
                                .unwrap_or(&repo_b)
                                .trim_end_matches("-GGUF")
                                .trim_end_matches("-gguf")
                                .to_ascii_lowercase();
                            if let Some(p) = st_b.borrow_mut().current_profile_mut() {
                                p.router_models.push(RouterModelEntry {
                                    alias: short_alias,
                                    source: spec.clone(),
                                    draft_source: String::new(),
                                    ctx_size: p.ctx_size.max(8192),
                                    gpu_layers: "all".to_string(),
                                    device_override: String::new(),
                                });
                                p.source_mode = ModelSourceMode::MultiModelRouter;
                            }
                            let rl_inner = rl_b.clone();
                            let ts_inner = ts_b.clone();
                            gtk::glib::idle_add_local_once(move || {
                                rl_inner();
                                ts_inner.add_toast(adw::Toast::new(&format!(
                                    "Router şablonuna eklendi: {spec}"
                                )));
                            });
                        });

                        row.add_suffix(&use_single_btn);
                        if is_llama_active {
                            let use_draft_hf_btn = gtk::Button::builder()
                                .label("Taslak")
                                .tooltip_text("Bu HF deposunu llama-server taslak modeli (--hf-repo-draft) olarak seçer")
                                .focus_on_click(false)
                                .valign(gtk::Align::Center)
                                .build();
                            use_draft_hf_btn.add_css_class("flat");

                            let repo_d = hit.repo_id.clone();
                            let q_d = quant_entry_c.clone();
                            let st_d = st_c.clone();
                            let rl_d = reload_c.clone();
                            let ts_d = toast_c.clone();
                            let wn_d = win_c.clone();
                            use_draft_hf_btn.connect_clicked(move |_| {
                                let q = q_d.text();
                                let spec = if q.trim().is_empty() {
                                    repo_d.clone()
                                } else {
                                    format!("{}:{}", repo_d, q.trim())
                                };
                                if let Some(p) = st_d.borrow_mut().current_profile_mut() {
                                    p.llama.draft_hf_repo = spec.clone();
                                    p.llama.draft_model_path.clear();
                                    if p.llama.spec_type == "none" {
                                        p.llama.spec_type = "auto".to_string();
                                    }
                                }
                                let rl_inner = rl_d.clone();
                                let ts_inner = ts_d.clone();
                                let wn_inner = wn_d.clone();
                                gtk::glib::idle_add_local_once(move || {
                                    rl_inner();
                                    ts_inner.add_toast(adw::Toast::new(&format!(
                                        "HF taslak modeli seçildi: {spec}"
                                    )));
                                    wn_inner.close();
                                });
                            });
                            row.add_suffix(&use_draft_hf_btn);
                        }
                        row.add_suffix(&add_router_btn);
                        results_list_c.append(&row);
                    }
                }
            }
        }));
    }

    let trigger_search: Rc<dyn Fn()> = {
        let search_entry_s = search_entry.clone();
        let status_lbl_s = status_lbl.clone();
        let st_s = state.clone();
        let tx_s = tx.clone();
        Rc::new(move || {
            let query = search_entry_s.text().to_string();
            let settings = st_s.borrow().config.settings.clone();
            status_lbl_s.set_text("Hugging Face Hub sorgulanıyor…");
            let tx_bg = tx_s.clone();
            thread::spawn(move || {
                let res = search_hf_gguf_models(&query, &settings);
                let _ = tx_bg.send_blocking(RuntimeEvent::HfSearchFinished(res));
            });
        })
    };

    {
        let trig = trigger_search.clone();
        search_btn.connect_clicked(move |_| trig());
    }
    {
        let trig = trigger_search.clone();
        search_entry.connect_activate(move |_| trig());
    }

    let sink_cleanup = sink.clone();
    win.connect_close_request(move |_| {
        *sink_cleanup.borrow_mut() = None;
        gtk::glib::Propagation::Proceed
    });

    win.present();
}


fn build_support_education_group(parent: &adw::ApplicationWindow) -> adw::PreferencesGroup {
    let group = adw::PreferencesGroup::builder()
        .title(tr("Eğitime Destek Ol…"))
        .description(tr("LLM Conductor tamamen ücretsiz ve açık kaynaklıdır (Apache-2.0). Dilerseniz bağış açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya destek olabilirsiniz."))
        .build();

    for (title, subtitle, home_url, donate_url) in [
        (
            "Çağdaş Yaşamı Destekleme Derneği (ÇYDD)",
            tr("Online Genel Bağış — Açıklama: LLM Conductor"),
            "https://www.cydd.org.tr/pages/about-us-2/",
            "https://fonzip.com/cydd/genel-bagis",
        ),
        (
            "Darüşşafaka Cemiyeti",
            tr("Online Bağış — Açıklama: LLM Conductor"),
            "https://www.darussafaka.org/en",
            "https://www.darussafaka.org/en/donation/donation",
        ),
    ] {
        let row = adw::ActionRow::builder()
            .use_markup(false)
            .title(title)
            .subtitle(subtitle)
            .activatable(true)
            .build();
        let web_btn = gtk::Button::builder()
            .label(tr("Web Sitesi"))
            .valign(gtk::Align::Center)
            .css_classes(["flat"])
            .tooltip_text(home_url)
            .build();
        let p_home = parent.clone();
        let u_home = home_url.to_string();
        web_btn.connect_clicked(move |_| {
            gtk::UriLauncher::new(&u_home).launch(Some(&p_home), gtk::gio::Cancellable::NONE, |_| {});
        });
        let donate_btn = gtk::Button::builder()
            .label(tr("Bağış Yap"))
            .valign(gtk::Align::Center)
            .css_classes(["suggested-action"])
            .tooltip_text(donate_url)
            .build();
        let p1 = parent.clone();
        let u1 = donate_url.to_string();
        donate_btn.connect_clicked(move |_| {
            gtk::UriLauncher::new(&u1).launch(Some(&p1), gtk::gio::Cancellable::NONE, |_| {});
        });
        let p2 = parent.clone();
        let u2 = donate_url.to_string();
        row.connect_activated(move |_| {
            gtk::UriLauncher::new(&u2).launch(Some(&p2), gtk::gio::Cancellable::NONE, |_| {});
        });
        row.add_suffix(&web_btn);
        row.add_suffix(&donate_btn);
        group.add(&row);
    }
    group
}

fn show_help_dialog(parent: &adw::ApplicationWindow) {
    let toolbar = adw::ToolbarView::new();
    let header = adw::HeaderBar::new();
    toolbar.add_top_bar(&header);

    let page = adw::PreferencesPage::new();

    let grp_quick = adw::PreferencesGroup::builder()
        .title(tr("Yardım ve Hızlı Başlangıç"))
        .description("llama-server, Strata ve PolyStrata için şeffaf, sıfır örtük düzeltmeli masaüstü yöneticisi")
        .build();

    for (title, sub) in [
        ("1. Motor ve Model Seçimi", "Sol panelden bir profil seçin veya '+' ile yeni profil ekleyin; yerel GGUF/Strata paketi veya Hugging Face deposu seçin (llama-server'da boş bırakarak yerleşik model seçiciyi kullanabilirsiniz)."),
        ("2. Bağlam ve Bellek Kontrolü", "Bağlam uzunluğu (-c) her kipte açıkça gönderilir; --fit-ctx anahtarı --fit ayarından bağımsızdır. Sayfa altındaki 'Üretilen Komut' önizlemesi sunucuya gidecek tam komutu anlık gösterir."),
        ("3. Yerleşik Ajan Araçları ve Kısayollar", "Motor Seçenekleri altında --tools araçlarını tek tek seçebilirsiniz. Ctrl+1 / Ctrl+2 / Ctrl+3 ile sekmeler arasında geçiş yapabilir, F1 ile bu pencereyi dilediğiniz zaman yeniden açabilirsiniz."),
    ] {
        let row = adw::ActionRow::builder()
            .use_markup(false)
            .title(title)
            .subtitle(sub)
            .build();
        grp_quick.add(&row);
    }
    page.add(&build_support_education_group(parent));
    page.add(&grp_quick);

    toolbar.set_content(Some(&page));

    let win = adw::Window::builder()
        .transient_for(parent)
        .modal(true)
        .title(tr("Yardım ve Hızlı Başlangıç"))
        .default_width(620)
        .default_height(520)
        .content(&toolbar)
        .build();
    win.present();
}

fn show_donate_dialog(parent: &adw::ApplicationWindow) {
    let toolbar = adw::ToolbarView::new();
    let header = adw::HeaderBar::new();
    toolbar.add_top_bar(&header);

    let page = adw::PreferencesPage::new();
    page.add(&build_support_education_group(parent));
    toolbar.set_content(Some(&page));

    let win = adw::Window::builder()
        .transient_for(parent)
        .modal(true)
        .title(tr("Eğitime Destek Ol…"))
        .default_width(540)
        .default_height(320)
        .content(&toolbar)
        .build();
    win.present();
}
