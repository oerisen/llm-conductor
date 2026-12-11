#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "==> [1/3] Release derlemesi alınıyor..."
cargo build --release

echo "==> [2/3] İkili, masaüstü kısayolu ve uygulama ikonları ~/.local altına kuruluyor..."
install -Dm755 target/release/llm-conductor "$HOME/.local/bin/llm-conductor"
install -Dm644 data/io.github.oerisen.LlmConductor.desktop "$HOME/.local/share/applications/io.github.oerisen.LlmConductor.desktop"
install -Dm644 data/io.github.oerisen.LlmConductor.metainfo.xml "$HOME/.local/share/metainfo/io.github.oerisen.LlmConductor.metainfo.xml"
install -Dm644 data/icons/hicolor/scalable/apps/io.github.oerisen.LlmConductor.svg "$HOME/.local/share/icons/hicolor/scalable/apps/io.github.oerisen.LlmConductor.svg"
install -Dm644 data/icons/hicolor/symbolic/apps/io.github.oerisen.LlmConductor-symbolic.svg "$HOME/.local/share/icons/hicolor/symbolic/apps/io.github.oerisen.LlmConductor-symbolic.svg"
install -Dm644 data/icons/hicolor/128x128/apps/io.github.oerisen.LlmConductor.png "$HOME/.local/share/icons/hicolor/128x128/apps/io.github.oerisen.LlmConductor.png"
install -Dm644 data/icons/hicolor/256x256/apps/io.github.oerisen.LlmConductor.png "$HOME/.local/share/icons/hicolor/256x256/apps/io.github.oerisen.LlmConductor.png"
install -Dm644 data/icons/hicolor/512x512/apps/io.github.oerisen.LlmConductor.png "$HOME/.local/share/icons/hicolor/512x512/apps/io.github.oerisen.LlmConductor.png"

echo "==> [3/3] GNOME ikon ve masaüstü önbelleği yenileniyor..."
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$HOME/.local/share/applications" || true

echo "Kurulum tamamlandı: $HOME/.local/bin/llm-conductor"
