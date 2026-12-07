(() => {
  const overlay = document.getElementById("disconnectOverlay");
  const connMsg = document.getElementById("connMsg");
  const pinInput = document.getElementById("pinInput");
  const connectBtn = document.getElementById("connectBtn");
  const roleBadge = document.getElementById("roleBadge");
  const stateBadge = document.getElementById("stateBadge");
  const alertBar = document.getElementById("alertBar");
  const perfText = document.getElementById("perfText");
  const canvas = document.getElementById("hudCanvas");
  const ctx = canvas.getContext("2d");

  let ws = null;
  let lastState = null;
  let orbitDir = 1;
  let keys = { toggle_tracking: "Space", emergency_stop: "Escape", blackbox_bookmark: "G" };

  function sendCmd(cmd, args = {}) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ cmd, args }));
    }
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const pin = encodeURIComponent(pinInput.value || "");
    ws = new WebSocket(`${proto}//${location.host}/ws?pin=${pin}`);

    const img = document.getElementById("previewImg");
    if (img && !img.dataset.retryBound) {
      img.dataset.retryBound = "1";
      img.onerror = () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          setTimeout(() => {
            if (ws && ws.readyState === WebSocket.OPEN) {
              img.src = `/api/stream.mjpeg?t=${Date.now()}`;
            }
          }, 1000);
        }
      };
    }
    ws.onopen = () => {
      overlay.classList.remove("visible");
      if (img) img.src = `/api/stream.mjpeg?t=${Date.now()}`;
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "auth_error") {
        connMsg.textContent = msg.message || "PIN hatalı.";
        overlay.classList.add("visible");
        return;
      }
      if (msg.type === "welcome") {
        roleBadge.textContent = msg.role === "controller" ? "Kontrolcü" : "İzleyici (Salt Okunur)";
        return;
      }
      if (msg.type === "state") {
        lastState = msg.data;
        renderState(lastState);
      }
    };
    ws.onclose = () => {
      connMsg.textContent = "Sunucu Bağlantısı Kesildi. Yeniden bağlanın.";
      overlay.classList.add("visible");
    };
  }

  function renderState(s) {
    if (!s) return;
    if (s.keys) keys = s.keys;
    stateBadge.textContent = `${s.state || "IDLE"} (${s.flight_mode || "FOLLOW"})`;
    const al = s.alert || { severity: "ok", title: "Sistem Sağlıklı", instruction: "" };
    alertBar.className = `status-pill status-${al.severity}`;
    alertBar.textContent = al.instruction ? `${al.title}: ${al.instruction}` : al.title;
    perfText.textContent = `FPS: ${(s.fps || 0).toFixed(1)} | Gecikme: ${(s.latency_ms || 0).toFixed(1)} ms`;

    document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === s.flight_mode));
    document.querySelectorAll(".prof-btn").forEach(b => b.classList.toggle("active", b.dataset.prof === s.flight_profile));

    if (s.orbit) {
      orbitDir = s.orbit.direction >= 0 ? 1 : -1;
      document.getElementById("orbitCwBtn").classList.toggle("active", orbitDir === 1);
      document.getElementById("orbitCcwBtn").classList.toggle("active", orbitDir === -1);
      const orbPct = Math.round((s.orbit.speed_pct || 0.25) * 100);
      const orbSlider = document.getElementById("orbitSlider");
      if (document.activeElement !== orbSlider) {
        orbSlider.value = String(orbPct);
        document.getElementById("orbitVal").textContent = `${orbPct}%`;
      }
    }
    if (typeof s.follow_distance === "number") {
      const dSlider = document.getElementById("distSlider");
      if (document.activeElement !== dSlider) {
        dSlider.value = String(s.follow_distance);
        document.getElementById("distVal").textContent = `${s.follow_distance}%`;
      }
    }
    if (typeof s.max_speed === "number") {
      const sSlider = document.getElementById("speedSlider");
      if (document.activeElement !== sSlider) {
        sSlider.value = String(s.max_speed);
        document.getElementById("speedVal").textContent = `${s.max_speed}%`;
      }
    }

    drawHud(s);
  }

  function drawHud(s) {
    const fw = s.frame_w || 640;
    const fh = s.frame_h || 360;
    if (canvas.width !== fw || canvas.height !== fh) {
      canvas.width = fw;
      canvas.height = fh;
    }
    ctx.clearRect(0, 0, fw, fh);

    // Detections + green lock frame
    for (const d of (s.detections || [])) {
      const [x1, y1, x2, y2] = d.bbox;
      const locked = d.track_id === s.locked_target_id;
      ctx.strokeStyle = locked ? "#22c55e" : "#38bdf8";
      ctx.lineWidth = locked ? 3 : 1.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.font = "12px sans-serif";
      ctx.fillText(`#${d.track_id} ${d.label} ${(d.conf * 100).toFixed(0)}%`, x1, Math.max(12, y1 - 4));
    }

    // Virtual joysticks & Demo stick positions
    const joy = s.joystick || {};
    const cmd = s.axes || { roll: 0, pitch: 0, yaw: 0, throttle: 0 };
    if (joy.left_center) {
      const [lx, ly] = joy.left_center;
      const lr = joy.left_radius || 100;
      ctx.strokeStyle = "rgba(56,189,248,0.6)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(lx, ly, lr, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(lx + cmd.yaw * lr, ly - cmd.throttle * lr, 6, 0, Math.PI * 2); ctx.fill();
    }
    if (joy.right_center) {
      const [rx, ry] = joy.right_center;
      const rr = joy.right_radius || 100;
      ctx.strokeStyle = "rgba(34,197,94,0.6)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(rx, ry, rr, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#22c55e";
      ctx.beginPath(); ctx.arc(rx + cmd.roll * rr, ry - cmd.pitch * rr, 6, 0, Math.PI * 2); ctx.fill();
    }
  }

  canvas.addEventListener("click", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const fx = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const fy = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    sendCmd("canvas_click", { fx, fy, fw: canvas.width, fh: canvas.height });
  });

  connectBtn.addEventListener("click", connect);
  document.getElementById("estopBtn").addEventListener("click", () => sendCmd("emergency_stop"));
  document.getElementById("trackBtn").addEventListener("click", () => sendCmd("toggle_tracking"));
  document.getElementById("bookmarkBtn").addEventListener("click", () => sendCmd("blackbox_bookmark"));

  document.querySelectorAll(".mode-btn").forEach(b => b.addEventListener("click", () => sendCmd("set_flight_mode", { mode: b.dataset.mode })));
  document.querySelectorAll(".prof-btn").forEach(b => b.addEventListener("click", () => sendCmd("set_flight_profile", { profile: b.dataset.prof })));

  document.getElementById("distSlider").addEventListener("input", (e) => {
    document.getElementById("distVal").textContent = `${e.target.value}%`;
    sendCmd("set_follow_distance", { offset: Number(e.target.value) });
  });
  document.getElementById("speedSlider").addEventListener("input", (e) => {
    document.getElementById("speedVal").textContent = `${e.target.value}%`;
    sendCmd("set_max_speed", { pct: Number(e.target.value) });
  });
  document.getElementById("orbitSlider").addEventListener("input", (e) => {
    document.getElementById("orbitVal").textContent = `${e.target.value}%`;
    sendCmd("set_orbit_params", { direction: orbitDir, speed_pct: Number(e.target.value) / 100.0 });
  });
  document.getElementById("orbitCwBtn").addEventListener("click", () => {
    orbitDir = 1;
    sendCmd("set_orbit_params", { direction: 1, speed_pct: Number(document.getElementById("orbitSlider").value) / 100.0 });
  });
  document.getElementById("orbitCcwBtn").addEventListener("click", () => {
    orbitDir = -1;
    sendCmd("set_orbit_params", { direction: -1, speed_pct: Number(document.getElementById("orbitSlider").value) / 100.0 });
  });

  document.getElementById("calLeftBtn").addEventListener("click", () => sendCmd("calibrate_side", { side: "LEFT" }));
  document.getElementById("calRightBtn").addEventListener("click", () => sendCmd("calibrate_side", { side: "RIGHT" }));
  document.getElementById("radSlider").addEventListener("input", (e) => {
    document.getElementById("radVal").textContent = `${e.target.value} px`;
    sendCmd("set_joystick_radius", { radius_px: Number(e.target.value) });
  });

  document.getElementById("demoStartBtn").addEventListener("click", () => {
    const f = document.getElementById("mediaSelect").value;
    if (f) sendCmd("demo_start", { file_path: f });
  });
  document.getElementById("demoStopBtn").addEventListener("click", () => sendCmd("demo_stop"));

  window.addEventListener("keydown", (ev) => {
    if (ev.code === keys.emergency_stop || ev.key === "Escape") {
      sendCmd("emergency_stop");
    } else if (ev.code === keys.toggle_tracking || ev.key === " ") {
      ev.preventDefault();
      sendCmd("toggle_tracking");
    } else if (ev.key.toUpperCase() === (keys.blackbox_bookmark || "G").toUpperCase()) {
      sendCmd("blackbox_bookmark");
    }
  });

  fetch("/api/media").then(r => r.json()).then(d => {
    const sel = document.getElementById("mediaSelect");
    for (const f of (d.files || [])) {
      const opt = document.createElement("option");
      opt.value = f; opt.textContent = f.split("/").pop();
      sel.appendChild(opt);
    }
  }).catch(() => {});
})();
