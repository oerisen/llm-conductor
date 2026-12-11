#!/usr/bin/env bash
set -euo pipefail

# Proje kök dizinine geç
cd "$(dirname "$0")/.."

echo "==> [1/3] Cargo bağımlılıkları çevrimdışı Flatpak derlemesi için flatpak/vendor dizinine alınıyor..."
mkdir -p flatpak/vendor
cargo vendor flatpak/vendor > /dev/null

echo "==> [2/3] GNOME Platform / SDK ve Rust eklentisi kontrol ediliyor..."
if ! flatpak info org.gnome.Sdk//47 >/dev/null 2>&1; then
    echo "Bilgi: org.gnome.Platform//47, org.gnome.Sdk//47 ve org.freedesktop.Sdk.Extension.rust-stable//24.08 Flathub üzerinden kurulmalıdır:"
    echo "  flatpak install -y flathub org.gnome.Platform//47 org.gnome.Sdk//47 org.freedesktop.Sdk.Extension.rust-stable//24.08"
fi

echo "==> [3/3] Flatpak paketi derleniyor ve kullanıcı profiline (--user) kuruluyor..."
flatpak-builder --user --install --force-clean flatpak/build-dir flatpak/io.github.oerisen.LlmConductor.yml

echo ""
echo "Kurulum tamamlandı! Çalıştırmak için:"
echo "  flatpak run io.github.oerisen.LlmConductor"
