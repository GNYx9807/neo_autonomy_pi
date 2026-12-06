#!/usr/bin/env bash
set -euo pipefail

# Raspberry Pi OS Lite 64-bit (Bookworm, Python 3.11) kurulum betiği
SCRCPY_VERSION="3.1"
SCRCPY_URL="https://github.com/Genymobile/scrcpy/releases/download/v${SCRCPY_VERSION}/scrcpy-server-v${SCRCPY_VERSION}"
# TODO(field): Pi üzerinde indirilen scrcpy-server-v3.1 SHA256 değerini doğrula ve sabitle
SCRCPY_SHA256="TODO_VERIFY_ON_PI"

echo "[1/5] Sistem paketleri kuruluyor..."
sudo apt-get update
sudo apt-get install -y \
  python3.11 python3.11-venv python3-pip \
  adb ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
  network-manager avahi-daemon curl

echo "[2/5] scrcpy-server v${SCRCPY_VERSION} indiriliyor..."
mkdir -p assets models logs media
curl -L --fail -o assets/scrcpy-server "${SCRCPY_URL}"
if [[ "${SCRCPY_SHA256}" != "TODO_VERIFY_ON_PI" ]]; then
  echo "${SCRCPY_SHA256}  assets/scrcpy-server" | sha256sum -c -
fi

echo "[3/5] Python 3.11 sanal ortamı kuruluyor..."
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip wheel

echo "[4/5] Python bağımlılıkları (aarch64 wheel doğrulaması)..."
.venv/bin/pip install \
  numpy opencv-python-headless pyyaml fastapi uvicorn websockets python-multipart \
  av evdev ncnn onnxruntime pytest

echo "[5/5] CPU governor 'performance' kontrolü ve termal durum:"
if [[ -f /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
  echo "performance" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null || true
fi
vcgencmd measure_temp || true
vcgencmd get_throttled || true
echo "Kurulum tamamlandı. Eğer ncnn aarch64 wheel bulunamazsa:"
echo "  git clone https://github.com/Tencent/ncnn.git && cd ncnn && pip install ."
