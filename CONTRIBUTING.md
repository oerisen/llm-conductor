# Contributing to LLM Conductor

Thank you for considering contributing to **LLM Conductor**! This repository is licensed under **Apache License 2.0**.

## 1. License & `NOTICE` Preservation
- All contributions submitted to this repository are licensed under **Apache-2.0**.
- The root [`NOTICE`](NOTICE) file contains ownership, authorship, and voluntary educational donation notices (ÇYDD & Darüşşafaka) in multiple languages and must be preserved intact.

## 2. Priority Localization Languages
Upstream UI strings and documentation prioritize the following languages:
1. **Turkish** (Turkey, Northern Cyprus), **Azerbaijani** (`az`), and **Bashkir** (`ba`)
2. **English** (`en`)
3. **Russian** (`ru`)
4. **Spanish** (`es`)

## 3. Engineering & GNOME HIG Standards
- **Zero Implicit Fixes:** Maintain strict 1-to-1 transparency between UI controls and generated CLI arguments / JSON configs.
- **GNOME HIG & Libadwaita:** Use standard `adw::*` widgets, `use_markup(false)` on user-facing labels, and keep the responsive `max-width: 780sp` breakpoint intact.
- **Clean PRs:** Never commit personal home paths, API keys, or local logs.

## 4. Build & Check
```bash
cargo fmt --check
cargo clippy --all-targets
cargo build --release
```
