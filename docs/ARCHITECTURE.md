# Mimari Tasarım (`neo_autonomy_pi`)

## 1. Süreç ve Veri Akışı
Sistem "en yeni kare kazanır" (latest-frame-wins) ilkesiyle 4 mantıksal bileşene ayrılmıştır:
1. **capture (`neo/capture/`):** `ScrcpySession` tek bir `scrcpy-server v3.1` oturumu başlatır (`video=true, control=true, audio=false`). `ScrcpyStreamSource` H.264 akışını PyAV ile çözer, her kareye `t_arrival` ve `t_decoded` damgası vurur ve `64x36` gri farkı `< 0.05` ise bayat kare olarak işaretler. Çoklu süreç modunda `SharedFrameBuffer` (POSIX `SharedMemory` + `/tmp` `mmap` yedeği) kullanılır.
2. **vision (`neo/vision/`):** `NcnnDetector` (birincil) veya `OnnxDetector` (yedek) ~8-12 Hz hızında nesne tespiti yapar; `TargetTracker` ByteTrack-benzeri IoU+Kalman ID takibi, 2D Kalman, EMA (`0.25` konum / `0.12` alan), 1.2 sn coasting, HSV histogram Re-ID ve kareler arası hafif ROI izleme (`TemplateROITracker`/`KCF`/`MOSSE`) ile >=30 Hz akıcı hedef konumu üretir.
3. **control (`neo/control/`):** Sabit 60 Hz döngü (`os.sched_setaffinity` ile Linux'ta izole çekirdeğe sabitlenir). `PDController` kare genişliğine oranlı parametrelerle normalize `[-1, 1]` `AxisCommand` üretir; `ControlStateMachine` `IDLE -> READY -> FOLLOW/CIRCLE -> COAST -> YAW_SEARCH -> HOVER` geçişlerini ve `SafetyGuard` watchdog'larını (kare donması 0.50 sn, çıkarım bayat 0.65 sn, UI heartbeat 0.30 sn) yönetir.
4. **service (`neo/web/`, `neo/input/`, `neo/blackbox/`):** FastAPI + WebSocket sunucusu (sıfır CDN), `EvdevGamepad` (DualSense Bluetooth `evdev`), opsiyonel `GpioEstopButton`, asenkron `BlackBoxRecorder` ve satır içi SVG grafikli statik HTML uçuş raporu.

## 2. Birim ve İşaret Sözleşmesi (`AxisCommand`)
- `roll` `[-1, +1]`: `+` sağa, `-` sola (`right_x = rcx + roll * r_rad`)
- `pitch` `[-1, +1]`: `+` ileri, `-` geri (`right_y = rcy - pitch * r_rad`)
- `yaw` `[-1, +1]`: `+` sağa dönüş, `-` sola dönüş (`left_x = lcx + yaw * l_rad`)
- `throttle` `[-1, +1]`: `+` yukarı, `-` aşağı (`left_y = lcy - throttle * l_rad`). Hedef kadrajın altındaysa (`target_cy > ref_cy`) `throttle < 0` üretilir.

## 3. Güvenlik ve E-Stop
- Tüm E-stop kaynakları (Web butonu, `Escape` tuşu, Gamepad E-stop tuşu, opsiyonel GPIO butonu, `SIGINT`/`SIGTERM`, watchdog) aynı `release_all(emergency=True)` yolunu çağırır.
- Acil durdurma kilidi (`estop_latched`) açılana kadar otonom dokunuş komutları aktüatör katmanında reddedilir.
- `systemd` servisinde (`scripts/neo.service`) `Restart=no` ayarlıdır; çökme sonrası drone'un kendiliğinden otonom uçuşa devam etmesi engellenir.
