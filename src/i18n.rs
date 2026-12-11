use std::sync::RwLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Tr,
    Az,
    Ba,
    En,
    Ru,
    Es,
}

static ACTIVE_LANG: RwLock<Lang> = RwLock::new(Lang::Tr);

pub fn detect_system_lang() -> Lang {
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(var) {
            let lower = val.trim().to_ascii_lowercase();
            if lower.is_empty() || lower == "c" || lower == "posix" {
                continue;
            }
            if lower.starts_with("tr") {
                return Lang::Tr;
            }
            if lower.starts_with("az") {
                return Lang::Az;
            }
            if lower.starts_with("ba") {
                return Lang::Ba;
            }
            if lower.starts_with("ru") {
                return Lang::Ru;
            }
            if lower.starts_with("es") {
                return Lang::Es;
            }
            if lower.starts_with("en") {
                return Lang::En;
            }
        }
    }
    Lang::Tr
}

pub fn parse_lang(pref: &str) -> Lang {
    match pref.trim().to_ascii_lowercase().as_str() {
        "tr" | "tr_tr" | "tr_cy" => Lang::Tr,
        "az" | "az_az" => Lang::Az,
        "ba" | "ba_ru" => Lang::Ba,
        "en" | "en_us" | "en_gb" => Lang::En,
        "ru" | "ru_ru" => Lang::Ru,
        "es" | "es_es" => Lang::Es,
        _ => detect_system_lang(),
    }
}

pub fn init(pref: &str) {
    let lang = parse_lang(pref);
    if let Ok(mut guard) = ACTIVE_LANG.write() {
        *guard = lang;
    }
}

pub fn current() -> Lang {
    ACTIVE_LANG.read().map(|g| *g).unwrap_or(Lang::Tr)
}

/// Returns the localized string for the active UI language.
/// Supported: Turkish (TR & Northern Cyprus), Azerbaijani (AZ), English (EN), Russian (RU), Spanish (ES).
pub fn tr(key: &'static str) -> &'static str {
    match current() {
        Lang::Tr => key,
        Lang::Az => match key {
            "Yapılandırma" => "Konfiqurasiya",
            "Model Kütüphanesi" => "Model Kitabxanası",
            "Günlük ve İzleme" => "Jurnal və İzləmə",
            "Yapılandırmayı Kaydet" => "Konfiqurasiyanı Yadda Saxla",
            "Genel Ayarlar" => "Ümumi Ayarlar",
            "Klavye Kısayolları" => "Klaviatura Qısayolları",
            "LLM Conductor Hakkında" => "LLM Conductor Haqqında",
            "Yardım ve Hızlı Başlangıç" => "Kömək və Sürətli Başlanğıc",
            "Eğitime Destek Ol…" => "Təhsilə Dəstək Ol…",
            "Web Sitesi" => "Veb-sayt",
            "Bağış Yap" => "İanə et",
            "Online Genel Bağış — Açıklama: LLM Conductor" => "Onlayn ümumi ianə — Qeyd: LLM Conductor",
            "Online Bağış — Açıklama: LLM Conductor" => "Onlayn ianə — Qeyd: LLM Conductor",
            "LLM Conductor tamamen ücretsiz ve açık kaynaklıdır (Apache-2.0). Dilerseniz bağış açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya destek olabilirsiniz." => "LLM Conductor tamamilə pulsuz və açıq mənbəlidir (Apache-2.0). İstəsəniz, ianə qeydi bölməsinə 'LLM Conductor' yazaraq ÇYDD və ya Darüşşafaka-ya dəstək ola bilərsiniz.",
            "Çıkış" => "Çıxış",
            "Profil ve Sunucu" => "Profil və Server",
            "Model Kaynağı" => "Model Mənbəyi",
            "Donanım ve Bağlam" => "Avadanlıq və Kontekst",
            "Motor Seçenekleri" => "Mühərrik Seçimləri",
            "Üretilen Komut" => "Yaradılan Əmr",
            "Ekstra Argümanlar ve Ortam" => "Əlavə Arqumentlər və Mühit",
            "llama-server Bellek, KV Niceleme ve Çoklu-GPU" => "llama-server Yaddaş, KV Kvantlama və Çoxlu-GPU",
            "llama-server Akıl Yürütme ve MCP" => "llama-server Mühakimə və MCP",
            "llama-server Yerleşik Ajan Araçları (--tools)" => "llama-server Daxili Agent Alətləri (--tools)",
            "Bağlam Uzunluğu (-c / --max-context)" => "Kontekst Uzunluğu (-c / --max-context)",
            "Otomatik Bellek Sığdırma (--fit on)" => "Avtomatik Yaddaş Uyğunlaşdırması (--fit on)",
            "En Düşük Fit Bağlamı Gönder (--fit-ctx)" => "Minimum Fit Kontekstini Göndər (--fit-ctx)",
            "Arayüz Dili (Dil / Language)" => "İnterfeys Dili (Dil / Language)",
            "Değişiklik uygulama yeniden başlatıldığında geçerli olur" => "Dəyişiklik proqram yenidən başladıldıqda tətbiq olunur",
            "Genel ayarlar kaydedildi, ikililer ve önbellek yenilendi." => "Ümumi ayarlar yadda saxlandı, ikililər və keş yeniləndi.",
            "Yapılandırma kaydedildi." => "Konfiqurasiya yadda saxlandı.",
            "Kopyala" => "Kopyala",
            "Bağış: ÇYDD (Açıklama: LLM Conductor)" => "İanə: ÇYDD (Qeyd: LLM Conductor)",
            "Bağış: Darüşşafaka (Açıklama: LLM Conductor)" => "İanə: Darüşşafaka (Qeyd: LLM Conductor)",
            "llama-server, Strata ve PolyStrata için şeffaf, GNOME HIG uyumlu çoklu-LLM masaüstü başlatıcısı. Bağışlarınızı açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya yapabilirsiniz." =>
                "llama-server, Strata və PolyStrata üçün şəffaf, GNOME HIG uyğun çoxlu-LLM masaüstü başladıcısı. İanələrinizi qeyd hissəsinə 'LLM Conductor' yazaraq ÇYDD və ya Darüşşafakaya edə bilərsiniz.",
            _ => key,
        },
        Lang::Ba => match key {
            "Yapılandırma" => "Көйләү",
            "Model Kütüphanesi" => "Модель китапханаһы",
            "Günlük ve İzleme" => "Журнал һәм күҙәтеү",
            "Yapılandırmayı Kaydet" => "Көйләүҙе һаҡларға",
            "Genel Ayarlar" => "Дөйөм көйләүҙәр",
            "Klavye Kısayolları" => "Клавиатура тиҙ төймәләре",
            "Yardım ve Hızlı Başlangıç" => "Ярҙам һәм тиҙ башлау",
            "Eğitime Destek Ol…" => "Мәғарифҡа ярҙам итеү…",
            "Web Sitesi" => "Веб-сайт",
            "Bağış Yap" => "Иғәнә итеү",
            "Online Genel Bağış — Açıklama: LLM Conductor" => "Онлайн дөйөм иғәнә — Иҫкәрмә: LLM Conductor",
            "Online Bağış — Açıklama: LLM Conductor" => "Онлайн иғәнә — Иҫкәрмә: LLM Conductor",
            "LLM Conductor tamamen ücretsiz ve açık kaynaklıdır (Apache-2.0). Dilerseniz bağış açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya destek olabilirsiniz." => "LLM Conductor тулыһынса бушлай һәм асыҡ кодлы (Apache-2.0). Теләһәгеҙ, иғәнә иҫкәрмәһенә 'LLM Conductor' тип яҙып, ÇYDD йәки Darüşşafaka ойошмаларына ярҙам итә алаһығыҙ.",
            "LLM Conductor Hakkında" => "LLM Conductor тураһында",
            "Çıkış" => "Сығыу",
            "Profil ve Sunucu" => "Профиль һәм сервер",
            "Model Kaynağı" => "Модель сығанағы",
            "Donanım ve Bağlam" => "Ҡоролма һәм контекст",
            "Motor Seçenekleri" => "Двигатель көйләүҙәре",
            "Üretilen Komut" => "Яһалған команда",
            "Ekstra Argümanlar ve Ortam" => "Өҫтәмә аргументтар һәм мөхит",
            "llama-server Bellek, KV Niceleme ve Çoklu-GPU" => "llama-server хәтер, KV квантлау һәм Multi-GPU",
            "llama-server Akıl Yürütme ve MCP" => "llama-server фекерләү һәм MCP",
            "llama-server Yerleşik Ajan Araçları (--tools)" => "llama-server эске агент ҡоралдары (--tools)",
            "Bağlam Uzunluğu (-c / --max-context)" => "Контекст оҙонлоғо (-c / --max-context)",
            "Otomatik Bellek Sığdırma (--fit on)" => "Автоматик хәтер яраҡлаштырыу (--fit on)",
            "En Düşük Fit Bağlamı Gönder (--fit-ctx)" => "Иң бәләкәй fit контексын ебәреү (--fit-ctx)",
            "Arayüz Dili (Dil / Language)" => "Интерфейс теле",
            "Değişiklik uygulama yeniden başlatıldığında geçerli olur" => "Үҙгәрештәр программаны яңынан башлағас ғәмәлгә инә",
            "Genel ayarlar kaydedildi, ikililer ve önbellek yenilendi." => "Дөйөм көйләүҙәр һаҡланды, программалар һәм кэш яңыртылды.",
            "Yapılandırma kaydedildi." => "Көйләү һаҡланды.",
            "Kopyala" => "Күсереү",
            "Bağış: ÇYDD (Açıklama: LLM Conductor)" => "Ярҙам: ÇYDD (Иҫкәрмә: LLM Conductor)",
            "Bağış: Darüşşafaka (Açıklama: LLM Conductor)" => "Ярҙам: Darüşşafaka (Иҫкәрмә: LLM Conductor)",
            "llama-server, Strata ve PolyStrata için şeffaf, GNOME HIG uyumlu çoklu-LLM masaüstü başlatıcısı. Bağışlarınızı açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya yapabilirsiniz." =>
                "llama-server, Strata һәм PolyStrata өсөн асыҡ, GNOME HIG ярашлы күп-LLM өҫтәл идарасыһы. Ирекле ярҙамығыҙҙы иҫкәрмәлә 'LLM Conductor' тип яҙып ÇYDD йәки Darüşşafaka ойошмаһына ебәрә алаһығыҙ.",
            _ => key,
        },
        Lang::En => match key {
            "Yapılandırma" => "Configuration",
            "Model Kütüphanesi" => "Model Library",
            "Günlük ve İzleme" => "Logs & Monitor",
            "Yapılandırmayı Kaydet" => "Save Configuration",
            "Genel Ayarlar" => "Preferences",
            "Klavye Kısayolları" => "Keyboard Shortcuts",
            "LLM Conductor Hakkında" => "About LLM Conductor",
            "Yardım ve Hızlı Başlangıç" => "Help & Quick Start",
            "Eğitime Destek Ol…" => "Support Education…",
            "Web Sitesi" => "Website",
            "Bağış Yap" => "Donate",
            "Online Genel Bağış — Açıklama: LLM Conductor" => "Online General Donation — Note: LLM Conductor",
            "Online Bağış — Açıklama: LLM Conductor" => "Online Donation — Note: LLM Conductor",
            "LLM Conductor tamamen ücretsiz ve açık kaynaklıdır (Apache-2.0). Dilerseniz bağış açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya destek olabilirsiniz." => "LLM Conductor is completely free and open-source (Apache-2.0). If you wish, you can support ÇYDD or Darüşşafaka by writing 'LLM Conductor' in the donation note.",
            "Çıkış" => "Quit",
            "Profil ve Sunucu" => "Profile & Server",
            "Model Kaynağı" => "Model Source",
            "Donanım ve Bağlam" => "Hardware & Context",
            "Motor Seçenekleri" => "Engine Options",
            "Üretilen Komut" => "Generated Command",
            "Ekstra Argümanlar ve Ortam" => "Extra Arguments & Environment",
            "llama-server Bellek, KV Niceleme ve Çoklu-GPU" => "llama-server Memory, KV Quantization & Multi-GPU",
            "llama-server Akıl Yürütme ve MCP" => "llama-server Reasoning & MCP",
            "llama-server Yerleşik Ajan Araçları (--tools)" => "llama-server Built-in Agent Tools (--tools)",
            "Bağlam Uzunluğu (-c / --max-context)" => "Context Size (-c / --max-context)",
            "Otomatik Bellek Sığdırma (--fit on)" => "Automatic Memory Fit (--fit on)",
            "En Düşük Fit Bağlamı Gönder (--fit-ctx)" => "Send Minimum Fit Context (--fit-ctx)",
            "Arayüz Dili (Dil / Language)" => "Interface Language",
            "Değişiklik uygulama yeniden başlatıldığında geçerli olur" => "Changes take effect after restarting the application",
            "Genel ayarlar kaydedildi, ikililer ve önbellek yenilendi." => "Preferences saved; binaries and cache refreshed.",
            "Yapılandırma kaydedildi." => "Configuration saved.",
            "Kopyala" => "Copy",
            "Bağış: ÇYDD (Açıklama: LLM Conductor)" => "Donate: ÇYDD (Note: LLM Conductor)",
            "Bağış: Darüşşafaka (Açıklama: LLM Conductor)" => "Donate: Darüşşafaka (Note: LLM Conductor)",
            "llama-server, Strata ve PolyStrata için şeffaf, GNOME HIG uyumlu çoklu-LLM masaüstü başlatıcısı. Bağışlarınızı açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya yapabilirsiniz." =>
                "Transparent, GNOME HIG compliant multi-LLM desktop launcher for llama-server, Strata, and PolyStrata. Voluntary donations may be directed to ÇYDD or Darüşşafaka with 'LLM Conductor' in the note.",
            _ => key,
        },
        Lang::Ru => match key {
            "Yapılandırma" => "Конфигурация",
            "Model Kütüphanesi" => "Библиотека моделей",
            "Günlük ve İzleme" => "Журнал и мониторинг",
            "Yapılandırmayı Kaydet" => "Сохранить конфигурацию",
            "Genel Ayarlar" => "Общие настройки",
            "Klavye Kısayolları" => "Сочетания клавиш",
            "LLM Conductor Hakkında" => "О программе LLM Conductor",
            "Yardım ve Hızlı Başlangıç" => "Справка и быстрый старт",
            "Eğitime Destek Ol…" => "Поддержать образование…",
            "Web Sitesi" => "Сайт",
            "Bağış Yap" => "Пожертвовать",
            "Online Genel Bağış — Açıklama: LLM Conductor" => "Онлайн-пожертвование — Комментарий: LLM Conductor",
            "Online Bağış — Açıklama: LLM Conductor" => "Онлайн-пожертвование — Комментарий: LLM Conductor",
            "LLM Conductor tamamen ücretsiz ve açık kaynaklıdır (Apache-2.0). Dilerseniz bağış açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya destek olabilirsiniz." => "LLM Conductor полностью бесплатен и имеет открытый исходный код (Apache-2.0). При желании вы можете поддержать ÇYDD или Darüşşafaka, указав 'LLM Conductor' в комментарии к пожертвованию.",
            "Çıkış" => "Выход",
            "Profil ve Sunucu" => "Профиль и сервер",
            "Model Kaynağı" => "Источник модели",
            "Donanım ve Bağlam" => "Оборудование и контекст",
            "Motor Seçenekleri" => "Параметры движка",
            "Üretilen Komut" => "Сгенерированная команда",
            "Ekstra Argümanlar ve Ortam" => "Дополнительные аргументы и среда",
            "llama-server Bellek, KV Niceleme ve Çoklu-GPU" => "llama-server: память, квантование KV и Multi-GPU",
            "llama-server Akıl Yürütme ve MCP" => "llama-server: рассуждения и MCP",
            "llama-server Yerleşik Ajan Araçları (--tools)" => "llama-server: встроенные инструменты агента (--tools)",
            "Bağlam Uzunluğu (-c / --max-context)" => "Размер контекста (-c / --max-context)",
            "Otomatik Bellek Sığdırma (--fit on)" => "Автоподбор памяти (--fit on)",
            "En Düşük Fit Bağlamı Gönder (--fit-ctx)" => "Передавать минимальный контекст fit (--fit-ctx)",
            "Arayüz Dili (Dil / Language)" => "Язык интерфейса",
            "Değişiklik uygulama yeniden başlatıldığında geçerli olur" => "Изменения вступят в силу после перезапуска приложения",
            "Genel ayarlar kaydedildi, ikililer ve önbellek yenilendi." => "Настройки сохранены; бинарники и кэш обновлены.",
            "Yapılandırma kaydedildi." => "Конфигурация сохранена.",
            "Kopyala" => "Копировать",
            "Bağış: ÇYDD (Açıklama: LLM Conductor)" => "Пожертвовать: ÇYDD (укажите: LLM Conductor)",
            "Bağış: Darüşşafaka (Açıklama: LLM Conductor)" => "Пожертвовать: Darüşşafaka (укажите: LLM Conductor)",
            "llama-server, Strata ve PolyStrata için şeffaf, GNOME HIG uyumlu çoklu-LLM masaüstü başlatıcısı. Bağışlarınızı açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya yapabilirsiniz." =>
                "Прозрачный GNOME HIG запуск для llama-server, Strata и PolyStrata. Добровольные пожертвования можно направить в ÇYDD или Darüşşafaka с пометкой «LLM Conductor».",
            _ => key,
        },
        Lang::Es => match key {
            "Yapılandırma" => "Configuración",
            "Model Kütüphanesi" => "Biblioteca de modelos",
            "Günlük ve İzleme" => "Registros y monitor",
            "Yapılandırmayı Kaydet" => "Guardar configuración",
            "Genel Ayarlar" => "Preferencias",
            "Klavye Kısayolları" => "Atajos de teclado",
            "LLM Conductor Hakkında" => "Acerca de LLM Conductor",
            "Yardım ve Hızlı Başlangıç" => "Ayuda e inicio rápido",
            "Eğitime Destek Ol…" => "Apoyar la educación…",
            "Web Sitesi" => "Sitio web",
            "Bağış Yap" => "Donar",
            "Online Genel Bağış — Açıklama: LLM Conductor" => "Donación general en línea — Nota: LLM Conductor",
            "Online Bağış — Açıklama: LLM Conductor" => "Donación en línea — Nota: LLM Conductor",
            "LLM Conductor tamamen ücretsiz ve açık kaynaklıdır (Apache-2.0). Dilerseniz bağış açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya destek olabilirsiniz." => "LLM Conductor es completamente gratuito y de código abierto (Apache-2.0). Si lo deseas, puedes apoyar a ÇYDD o Darüşşafaka escribiendo 'LLM Conductor' en la nota de donación.",
            "Çıkış" => "Salir",
            "Profil ve Sunucu" => "Perfil y servidor",
            "Model Kaynağı" => "Origen del modelo",
            "Donanım ve Bağlam" => "Hardware y contexto",
            "Motor Seçenekleri" => "Opciones del motor",
            "Üretilen Komut" => "Comando generado",
            "Ekstra Argümanlar ve Ortam" => "Argumentos adicionales y entorno",
            "llama-server Bellek, KV Niceleme ve Çoklu-GPU" => "llama-server: memoria, cuantización KV y Multi-GPU",
            "llama-server Akıl Yürütme ve MCP" => "llama-server: razonamiento y MCP",
            "llama-server Yerleşik Ajan Araçları (--tools)" => "llama-server: herramientas de agente integradas (--tools)",
            "Bağlam Uzunluğu (-c / --max-context)" => "Tamaño de contexto (-c / --max-context)",
            "Otomatik Bellek Sığdırma (--fit on)" => "Ajuste automático de memoria (--fit on)",
            "En Düşük Fit Bağlamı Gönder (--fit-ctx)" => "Enviar contexto mínimo fit (--fit-ctx)",
            "Arayüz Dili (Dil / Language)" => "Idioma de la interfaz",
            "Değişiklik uygulama yeniden başlatıldığında geçerli olur" => "Los cambios se aplicarán al reiniciar la aplicación",
            "Genel ayarlar kaydedildi, ikililer ve önbellek yenilendi." => "Preferencias guardadas; binarios y caché actualizados.",
            "Yapılandırma kaydedildi." => "Configuración guardada.",
            "Kopyala" => "Copiar",
            "Bağış: ÇYDD (Açıklama: LLM Conductor)" => "Donar: ÇYDD (Nota: LLM Conductor)",
            "Bağış: Darüşşafaka (Açıklama: LLM Conductor)" => "Donar: Darüşşafaka (Nota: LLM Conductor)",
            "llama-server, Strata ve PolyStrata için şeffaf, GNOME HIG uyumlu çoklu-LLM masaüstü başlatıcısı. Bağışlarınızı açıklama kısmına 'LLM Conductor' yazarak ÇYDD veya Darüşşafaka'ya yapabilirsiniz." =>
                "Lanzador de escritorio multi-LLM compatible con GNOME HIG para llama-server, Strata y PolyStrata. Las donaciones voluntarias pueden dirigirse a ÇYDD o Darüşşafaka indicando 'LLM Conductor'.",
            _ => key,
        },
    }
}
