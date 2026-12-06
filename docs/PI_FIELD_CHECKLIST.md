# Raspberry Pi 4B Saha Doğrulama Kontrol Listesi (`PI_FIELD_CHECKLIST.md`)

Bu listedeki tüm `TODO(field)` maddeleri macOS ortamında ölçülemediği için Pi 4B + Android 17 + DJI Neo donanımı üzerinde sırayla doğrulanmalıdır.

## 1. Kurulum ve Pinlenen Sürümler
- [ ] `bash scripts/install_pi.sh` çalıştırın; `ncnn`, `onnxruntime`, `av`, `evdev` paketlerinin `aarch64` wheel olarak kurulduğunu doğrulayın.
- [ ] `TODO(field)` `assets/scrcpy-server` (v3.1) dosyasının `sha256sum` çıktısını `scripts/install_pi.sh` içindeki `SCRCPY_SHA256` alanına sabitleyin.
- [ ] `sudo bash scripts/hotspot.sh` ile hotspot'u açın ve ikinci cihazdan `http://neo-pi.local:8000` adresine internet olmadan erişildiğini doğrulayın.

## 2. Benchmark ve Termal Test (Masaüstü, Pervanesiz)
- [ ] `tools/export_ncnn.py` ile geliştirme makinesinde üretilen `yolov8n_ncnn_model` ve `yolov8n.onnx` dosyalarını Pi'deki `models/` klasörüne kopyalayın.
- [ ] `python tools/benchmark_detector.py --engine ncnn --imgsz 320 --roi` ve `--imgsz 416` ile FPS / gecikme / ROI izleyici (Template vs KCF vs MOSSE) kıyası yapın.
- [ ] `python tools/benchmark_detector.py --engine ncnn --imgsz 320 --duration-sec 600` ile 10 dakikalık termal test çalıştırın; `vcgencmd get_throttled` çıktısının `0x0` kaldığını doğrulayın.
- [ ] `TODO(field)` `config/default.yaml` içindeki `scrcpy.max_size` (640 vs 720), `scrcpy.bitrate` ve `control.latency_comp_max_sec` değerlerini `tools/latency_probe.py` ölçümüne göre güncelleyin.

## 3. scrcpy Tek Oturum & Dokunma Kalibrasyonu (Pervanesiz)
- [ ] Android 17 telefonu USB ile Pi'ye bağlayın (`adb devices` -> `device`).
- [ ] `python -m neo.app` başlatın, DJI Fly ekranında sağ ve sol sanal joystick merkezlerini kalibrasyon sihirbazıyla işaretleyin.
- [ ] `scrcpy-server v3.1` soket el sıkışmasının (`send_device_meta=true`, `send_codec_meta=true`, `send_frame_meta=true`) ve iki parmak (`pointer 0` ve `pointer 1`) dokunma enjeksiyonunun Android 17 üzerinde çalıştığını doğrulayın.

## 4. Gamepad Eşlemesi ve E-Stop Testleri (Pervanesiz)
- [ ] `python tools/gamepad_probe.py` çalıştırıp DualSense Bluetooth tuş kodlarını (`gamepad_estop_button`, `gamepad_bookmark_button`, `gamepad_next_target_button`) doğrulayın ve `config/default.yaml` içinde güncelleyin (`TODO(field)`).
- [ ] Tüm E-stop kaynaklarını tek tek test edin (her birinde joystick bırakma + `estop_latched=True` doğrulanmalı):
  - [ ] Web arayüzü **ACİL DURDUR** butonu
  - [ ] Tarayıcıda `Escape` tuşu
  - [ ] DualSense E-stop tuşu
  - [ ] (Varsa) GPIO fiziksel E-stop butonu
  - [ ] `sudo systemctl stop neo.service` (`SIGTERM`)
- [ ] Bağlantı kopma senaryolarını test edin (pervanesiz):
  - [ ] WebSocket tarayıcı sekmesini kapatma -> anında `HOVER`
  - [ ] USB kablosunu çekme -> 0.50 sn içinde kare donması watchdog -> `HOVER`
  - [ ] DualSense Bluetooth kapatma -> anında `HOVER`

## 5. Kademeli Kapalı Alan Uçuş Testi
- [ ] **Aşama 1:** Güvenli mod açık (`max_speed=50%`), **Dengeli** profil, **Follow** modu ile kısa mesafe test; kara kutu HTML raporunu (`/report`) inceleyin.
- [ ] **Aşama 2:** **Circle** modu (saat yönü ve tersi, düşük hız `%20`) ile yörünge merkezleme kararlılığını doğrulayın.
- [ ] **Aşama 3:** `TODO(field)` **Sinematek** ve **Dinamik** profillerinin kazanç/slew/jerk değerlerini uçuş raporundaki `err_x` RMS ve `cmd_jerk` verilerine göre ince ayarlayın.
