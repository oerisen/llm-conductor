<p align="center">
  <img src="data/icons/hicolor/128x128/apps/io.github.oerisen.LlmConductor.png" alt="LLM Conductor" width="112" height="112" />
</p>

<h1 align="center">LLM Conductor</h1>

<p align="center">
  <strong>Transparent, GNOME HIG compliant multi-LLM desktop launcher for llama-server, Strata, and PolyStrata</strong><br/>
  Rust · GTK4 · Libadwaita · Flatpak · Apache-2.0
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <a href="docs/README.tr.md">Türkçe (TR/KKTC)</a> · <a href="docs/README.az.md">Azərbaycan</a> · <a href="docs/README.ba.md">Башҡортса</a> · <a href="docs/README.ru.md">Русский</a> · <a href="docs/README.es.md">Español</a>
</p>

## Features
- **Multi-Engine Management:** Configure and launch `llama-server` (`llama.cpp` Vulkan / SYCL / CUDA / ROCm), `Strata`, and `PolyStrata` (`strata-poly-sycl`) from a single GNOME desktop interface.
- **Zero Implicit Fixes:** Strict 1-to-1 transparency between UI controls and generated CLI arguments / JSON configs, with a live command preview and one-click copy.
- **Independent Context & Memory Controls:** Explicit `-c` context size in all modes (including Router mode), independent `--fit-ctx` toggle decoupled from `--fit`, `--fit-target`, `--no-mmproj-offload`, `--no-op-offload`, and extended KV cache formats (`f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `iq4_nl`, `fp8`, `k8v4`, `nvfp4`).
- **Built-in Agent Tools Picker (`--tools`):** Select `all` or individual `llama-server` tools (`read_file`, `file_glob_search`, `grep_search`, `exec_shell_command`, `write_file`, `edit_file`, `get_info`) via dedicated switches.
- **Multilingual & Responsive GNOME HIG UI:** Supports Turkish (TR & Northern Cyprus), Azerbaijani, Bashkir, English, Russian, and Spanish; adaptive `adw::Breakpoint` (`<= 780sp`) and `flatpak-spawn --host` bridge.

## Installation

### Local Install (`~/.local`)
```bash
./install.sh
```

### Flatpak (`--user`)
```bash
./flatpak/build-flatpak.sh
flatpak run io.github.oerisen.LlmConductor
```

## Support & Voluntary Donations

**LLM Conductor** is completely free and open-source software (**Apache-2.0**); the project owner does not accept personal donations.

If you find this software useful and wish to support equal opportunity in education, you may voluntarily donate to either of the following organizations:

- **Çağdaş Yaşamı Destekleme Derneği (ÇYDD):** [Online Donation](https://fonzip.com/cydd/genel-bagis) · [Website (EN)](https://www.cydd.org.tr/pages/about-us-2/)
- **Darüşşafaka Society (Darüşşafaka Cemiyeti):** [Online Donation](https://www.darussafaka.org/en/donation/donation)

> When donating, please mention **`LLM Conductor`** in the donation note/description.

## Ownership & Authorship
- **Project Owner, Concept, Architectural Direction & Maintenance:** [İbrahim Özgür ERİŞEN](https://github.com/oerisen)
- **Code Author:** Gemini (Google) — authored under the architectural direction and supervision of the project owner.

## Contributing & License
See [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution and localization guidelines. Licensed under **Apache License 2.0** — see [`LICENSE`](LICENSE) and the multilingual [`NOTICE`](NOTICE) file.
