"""Static HTML flight report generator with server-side inline SVG charts (zero CDN)."""

from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Sequence


def _svg_polyline_chart(
    values: Sequence[float],
    title: str,
    unit: str,
    color: str = "#38bdf8",
    width: int = 720,
    height: int = 160,
) -> str:
    """Render a compact self-contained inline SVG time-series plot."""
    pad_l, pad_r, pad_t, pad_b = 48, 16, 26, 22
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not values:
        return (
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'style="background:#0f172a;border-radius:8px;border:1px solid #1e293b">'
            f'<text x="16" y="24" fill="#94a3b8" font-size="13">{html.escape(title)} (Veri yok)</text></svg>'
        )

    # Downsample to <= 240 points for crisp, lightweight SVG
    step = max(1, len(values) // 240)
    pts_val = [float(v) for v in values[::step]]
    v_min = min(pts_val)
    v_max = max(pts_val)
    if abs(v_max - v_min) < 1e-6:
        v_min -= 1.0
        v_max += 1.0

    n = max(1, len(pts_val) - 1)
    coords: List[str] = []
    for i, val in enumerate(pts_val):
        x = pad_l + (i / n) * plot_w
        y = pad_t + (1.0 - (val - v_min) / (v_max - v_min)) * plot_h
        coords.append(f"{x:.1f},{y:.1f}")

    poly = " ".join(coords)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'style="background:#0f172a;border-radius:8px;border:1px solid #1e293b">'
        f'<text x="{pad_l}" y="17" fill="#e2e8f0" font-size="12" font-weight="600">{html.escape(title)}</text>'
        f'<text x="6" y="{pad_t + 10}" fill="#94a3b8" font-size="10">{v_max:.2f}{html.escape(unit)}</text>'
        f'<text x="6" y="{pad_t + plot_h}" fill="#94a3b8" font-size="10">{v_min:.2f}{html.escape(unit)}</text>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1"/>'
        f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{poly}"/>'
        f'</svg>'
    )


def render_flight_report_html(
    *,
    session_name: str,
    started_at: str,
    duration_sec: float,
    sample_count: int,
    profile: str,
    err_x_samples: Sequence[float],
    e2e_latency_ms: Sequence[float],
    jerk_samples: Sequence[float],
    target_loss_count: int,
    saturation_frames: int,
    thermal_history: Sequence[str],
    throttle_events: Sequence[str],
    incidents: Sequence[Dict[str, Any]],
    dropped_samples: int,
) -> str:
    """Generate a self-contained static HTML flight report in Turkish."""
    rms_err_x = math.sqrt(sum(v * v for v in err_x_samples) / len(err_x_samples)) if err_x_samples else 0.0
    avg_lat = sum(e2e_latency_ms) / len(e2e_latency_ms) if e2e_latency_ms else 0.0
    p95_lat = sorted(e2e_latency_ms)[min(len(e2e_latency_ms) - 1, int(0.95 * (len(e2e_latency_ms) - 1)))] if e2e_latency_ms else 0.0
    avg_jerk = sum(jerk_samples) / len(jerk_samples) if jerk_samples else 0.0
    max_jerk = max(jerk_samples) if jerk_samples else 0.0
    sat_pct = (100.0 * saturation_frames / max(1, sample_count)) if sample_count > 0 else 0.0
    bookmarks = [inc for inc in incidents if inc.get("event_type") == "MANUAL_BOOKMARK"]

    svg_err = _svg_polyline_chart(err_x_samples, "Yatay Merkezleme Hatası (err_x)", "", "#38bdf8")
    svg_lat = _svg_polyline_chart(e2e_latency_ms, "Uçtan Uca İşlem Gecikmesi", " ms", "#34d399")

    inc_rows = ""
    for inc in incidents:
        inc_rows += (
            f"<tr><td>{html.escape(str(inc.get('event_type', '')))}</td>"
            f"<td>{html.escape(str(inc.get('reason', '')))}</td>"
            f"<td>{int(inc.get('pre_frames', 0))} kare</td></tr>"
        )
    if not inc_rows:
        inc_rows = '<tr><td colspan="3" style="color:#94a3b8">Kayıtlı olay veya yer imi yok.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Uçuş Raporu — {html.escape(session_name)}</title>
<style>
  body{{margin:0;padding:24px;font-family:system-ui,-apple-system,sans-serif;background:#020617;color:#e2e8f0}}
  .wrap{{max-width:960px;margin:0 auto}}
  h1{{margin:0 0 6px;font-size:22px}}
  .sub{{color:#94a3b8;font-size:13px;margin-bottom:20px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:20px}}
  .card{{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:12px}}
  .k{{font-size:12px;color:#94a3b8}}
  .v{{font-size:20px;font-weight:700;margin-top:4px}}
  .charts{{display:grid;gap:14px;margin-bottom:20px}}
  table{{width:100%;border-collapse:collapse;background:#0f172a;border-radius:8px;overflow:hidden}}
  th,td{{text-align:left;padding:10px 12px;border-bottom:1px solid #1e293b;font-size:13px}}
  th{{background:#1e293b;color:#cbd5e1}}
</style>
</head>
<body>
<div class="wrap">
  <h1>Uçuş Raporu: {html.escape(session_name)}</h1>
  <div class="sub">Başlangıç: {html.escape(started_at)} | Süre: {duration_sec:.1f} sn ({sample_count} örnek) | Karakter: {html.escape(profile)}</div>
  <div class="grid">
    <div class="card"><div class="k">Merkezleme Hatası (RMS)</div><div class="v">{rms_err_x:.4f}</div></div>
    <div class="card"><div class="k">Uçtan Uca Gecikme (Ort / P95)</div><div class="v">{avg_lat:.1f} / {p95_lat:.1f} ms</div></div>
    <div class="card"><div class="k">Komut Sarsıntısı (Jerk Ort/Maks)</div><div class="v">{avg_jerk:.3f} / {max_jerk:.3f}</div></div>
    <div class="card"><div class="k">Hedef Kaybı Sayısı</div><div class="v">{target_loss_count}</div></div>
    <div class="card"><div class="k">Doygunluk Yüzdesi</div><div class="v">%{sat_pct:.1f}</div></div>
    <div class="card"><div class="k">Yer İmleri / Düşen Örnek</div><div class="v">{len(bookmarks)} / {dropped_samples}</div></div>
  </div>
  <div class="card" style="margin-bottom:20px">
    <div class="k">Termal &amp; Throttle Durumu</div>
    <div style="margin-top:6px;font-size:13px">
      Sıcaklık geçmişi: {html.escape(', '.join(thermal_history) if thermal_history else 'NOMINAL')} |
      Throttle olayları: {html.escape(', '.join(throttle_events) if throttle_events else 'Yok')}
    </div>
  </div>
  <div class="charts">{svg_err}{svg_lat}</div>
  <h2 style="font-size:16px;margin:0 0 10px">Olaylar ve Yer İmleri ({len(incidents)})</h2>
  <table><thead><tr><th>Tür</th><th>Açıklama</th><th>Tampon</th></tr></thead><tbody>{inc_rows}</tbody></table>
</div>
</body>
</html>
"""
