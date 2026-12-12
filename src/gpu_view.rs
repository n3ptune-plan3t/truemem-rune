//! GPU panel: per-GPU history charts, VRAM, and sensor gauges (nvtop-style, but graphical).

use crate::app::{AppState, hx};
use crate::gpu::{GpuInfo, HISTORY_LEN};
use crate::truemem::fmt_bytes;
use rune::{Align, El, col, el, row, text};

const BAR_W: f32 = 3.0;
const CHART_H: f32 = 46.0;

fn util_color(v: f64) -> &'static str {
    if v >= 80.0 {
        "#f87171"
    } else if v >= 50.0 {
        "#fbbf24"
    } else {
        "#34d399"
    }
}

fn mem_color(v: f64) -> &'static str {
    if v >= 85.0 {
        "#f472b6"
    } else if v >= 60.0 {
        "#a78bfa"
    } else {
        "#60a5fa"
    }
}

fn temp_color(t: f64) -> &'static str {
    if t >= 80.0 {
        "#f87171"
    } else if t >= 65.0 {
        "#fbbf24"
    } else {
        "#34d399"
    }
}

/// Rolling history as thin vertical bars, each coloured by its own value.
fn chart(hist: &[f32], color: fn(f64) -> &'static str) -> El {
    let mut r = row()
        .px(3.0)
        .py(2.0)
        .gap(1.0)
        .h(CHART_H)
        .radius(4.0)
        .fill(hx("#10131a"))
        .align_y(Align::End);
    let pad = HISTORY_LEN.saturating_sub(hist.len());
    for _ in 0..pad {
        r = r.child(el().w(BAR_W).h(1.0).fill(hx("#1b2030")));
    }
    for &v in hist {
        let h = ((v / 100.0) * (CHART_H - 4.0)).clamp(1.0, CHART_H - 4.0);
        r = r.child(el().w(BAR_W).h(h).radius(1.0).fill(hx(color(v as f64))));
    }
    r
}

fn gauge(frac: f64, w: f32, color: &str) -> El {
    let fill = (frac.clamp(0.0, 1.0) as f32 * w).max(if frac > 0.0 { 2.0 } else { 0.0 });
    el().w(w).h(6.0).radius(3.0).fill(hx("#2a3042")).child(el().w(fill).h(6.0).radius(3.0).fill(hx(color)))
}

fn stat(label: &str, value: String, gauge_el: Option<El>) -> El {
    let mut r = row().gap(8.0).align_y(Align::Center);
    r = r.child(row().w(52.0).child(text(label.to_string()).color(hx("#9ca3af"))));
    r = r.child(row().w(150.0).child(text(value).color(hx("#e5e7eb"))));
    if let Some(g) = gauge_el {
        r = r.child(g);
    }
    r
}

fn card(g: &GpuInfo, idx: usize, apps_gpu_mem: u64) -> El {
    let chart_w = HISTORY_LEN as f32 * (BAR_W + 1.0) + 6.0;

    let header = row()
        .gap(10.0)
        .align_y(Align::Center)
        .child(text(format!("GPU {idx}  {}", g.name)).color(hx("#f3f4f6")))
        .child(text(format!("{}  {}", if g.driver.is_empty() { "?" } else { &g.driver }, g.id)).color(hx("#6b7280")));

    let (util_title, util_col) = match g.util {
        Some(u) => (format!("GPU  {u:.0}%"), util_color(u)),
        None => ("GPU  n/a (no utilisation counter)".to_string(), "#9ca3af"),
    };
    let util_block = col()
        .gap(3.0)
        .w(chart_w)
        .child(text(util_title).color(hx(util_col)))
        .child(chart(&g.util_hist, util_color));

    let mem_block = if g.mem_total > 0 {
        col()
            .gap(3.0)
            .w(chart_w)
            .child(
                text(format!("VRAM  {} / {}  ({:.0}%)", fmt_bytes(g.mem_used), fmt_bytes(g.mem_total), g.mem_pct()))
                    .color(hx(mem_color(g.mem_pct()))),
            )
            .child(chart(&g.mem_hist, mem_color))
    } else {
        col()
            .gap(3.0)
            .w(chart_w)
            .child(text("Memory  shared with RAM").color(hx("#9ca3af")))
            .child(text(format!("apps use {} of it", fmt_bytes(apps_gpu_mem))).color(hx("#e5e7eb")))
    };

    let mut sensors = col().gap(4.0);
    if let Some(t) = g.temp {
        sensors = sensors.child(stat("Temp", format!("{t:.0} °C"), Some(gauge(t / 100.0, 90.0, temp_color(t)))));
    }
    if let Some(p) = g.power {
        let (v, gg) = match g.power_cap {
            Some(c) if c > 0.0 => (format!("{p:.0} / {c:.0} W"), Some(gauge(p / c, 90.0, util_color(p / c * 100.0)))),
            _ => (format!("{p:.0} W"), None),
        };
        sensors = sensors.child(stat("Power", v, gg));
    }
    if let Some(r) = g.fan_rpm {
        sensors = sensors.child(stat("Fan", format!("{r} rpm"), g.fan_pct.map(|p| gauge(p / 100.0, 90.0, "#60a5fa"))));
    } else if let Some(p) = g.fan_pct {
        sensors = sensors.child(stat("Fan", format!("{p:.0}%"), Some(gauge(p / 100.0, 90.0, "#60a5fa"))));
    }
    if g.gclk.is_some() || g.mclk.is_some() {
        let v = match (g.gclk, g.mclk) {
            (Some(a), Some(b)) => format!("{a} / {b} MHz"),
            (Some(a), None) => format!("{a} MHz"),
            (None, Some(b)) => format!("mem {b} MHz"),
            _ => String::new(),
        };
        sensors = sensors.child(stat("Clock", v, None));
    }
    if let (Some(e), Some(d)) = (g.enc, g.dec) {
        sensors = sensors.child(stat("Enc/Dec", format!("{e:.0}% / {d:.0}%"), None));
    }

    col()
        .key(format!("gpu-{}", g.id))
        .w_full()
        .padding(10.0)
        .gap(6.0)
        .radius(8.0)
        .fill(hx("#181c26"))
        .child(header)
        .child(row().gap(16.0).child(util_block).child(mem_block).child(sensors))
}

pub fn gpu_panel(s: &AppState) -> El {
    let mut p = col().key("gpu-panel").w_full().gap(8.0);
    for (i, g) in s.gpus.iter().enumerate() {
        p = p.child(card(g, i, s.totals.gpu));
    }
    p
}
