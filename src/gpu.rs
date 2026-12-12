//! nvtop-style GPU telemetry: sysfs (AMD/Intel/nouveau), DRM fdinfo (per-app engine
//! time, collected in `truemem.rs`) and `nvidia-smi` (NVIDIA proprietary, polled on
//! its own thread so the UI never blocks).

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::truemem::{ProcSample, fmt_bytes};

pub const HISTORY_LEN: usize = 60;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Vendor {
    Amd,
    Nvidia,
    Intel,
    #[default]
    Other,
}

impl Vendor {
    pub fn from_id(id: &str) -> Self {
        match id.trim().to_ascii_lowercase().as_str() {
            "0x1002" => Self::Amd,
            "0x10de" => Self::Nvidia,
            "0x8086" => Self::Intel,
            _ => Self::Other,
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Self::Amd => "AMD ",
            Self::Nvidia => "NVIDIA ",
            Self::Intel => "Intel ",
            Self::Other => "",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GpuInfo {
    pub id: String,
    pub card: String,
    pub name: String,
    pub driver: String,
    pub vendor: Vendor,
    pub util: Option<f64>,
    pub mem_used: u64,
    pub mem_total: u64,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub power_cap: Option<f64>,
    pub fan_rpm: Option<u64>,
    pub fan_pct: Option<f64>,
    pub gclk: Option<u64>,
    pub mclk: Option<u64>,
    pub enc: Option<f64>,
    pub dec: Option<f64>,
    pub util_hist: Vec<f32>,
    pub mem_hist: Vec<f32>,
}

impl GpuInfo {
    pub fn mem_pct(&self) -> f64 {
        if self.mem_total == 0 {
            0.0
        } else {
            (self.mem_used as f64 / self.mem_total as f64 * 100.0).clamp(0.0, 100.0)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NvGpu {
    pub name: String,
    pub util: Option<f64>,
    pub mem_used: u64,
    pub mem_total: u64,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub power_cap: Option<f64>,
    pub fan_pct: Option<f64>,
    pub gclk: Option<u64>,
    pub mclk: Option<u64>,
    pub enc: Option<f64>,
    pub dec: Option<f64>,
}

#[derive(Debug, Default)]
pub struct NvSnap {
    pub gpus: HashMap<String, NvGpu>,
    /// pid -> (sm %, framebuffer bytes)
    pub procs: HashMap<u32, (f64, u64)>,
}

fn rd(p: &Path) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn rd_f64(p: &Path) -> Option<f64> {
    rd(p)?.parse().ok()
}

fn rd_u64(p: &Path) -> Option<u64> {
    rd(p)?.parse().ok()
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn num(s: &str) -> Option<f64> {
    s.trim().parse().ok()
}

/// `00000000:01:00.0` (nvidia-smi) and `0000:01:00.0` (sysfs) -> same key.
fn norm_pdev(s: &str) -> String {
    let l = s.trim().to_ascii_lowercase();
    if l.len() > 12 { l[l.len() - 12..].to_string() } else { l }
}

pub fn parse_nvidia_csv(text: &str) -> HashMap<String, NvGpu> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 13 {
            continue;
        }
        let mib = |s: &str| num(s).map(|v| (v * 1048576.0) as u64).unwrap_or(0);
        out.insert(
            norm_pdev(f[0]),
            NvGpu {
                name: f[1].to_string(),
                util: num(f[2]),
                mem_used: mib(f[3]),
                mem_total: mib(f[4]),
                temp: num(f[5]),
                power: num(f[6]),
                power_cap: num(f[7]),
                fan_pct: num(f[8]),
                gclk: num(f[9]).map(|v| v as u64),
                mclk: num(f[10]).map(|v| v as u64),
                enc: num(f[11]),
                dec: num(f[12]),
            },
        );
    }
    out
}

/// `nvidia-smi pmon -c 1 -s um`: columns are looked up by header name.
pub fn parse_pmon(text: &str) -> HashMap<u32, (f64, u64)> {
    let mut cols: Vec<&str> = Vec::new();
    let mut out: HashMap<u32, (f64, u64)> = HashMap::new();
    for line in text.lines() {
        if line.starts_with("# gpu") {
            cols = line.split_whitespace().skip(1).collect();
            continue;
        }
        if line.starts_with('#') || cols.is_empty() {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let at = |name: &str| cols.iter().position(|c| *c == name).and_then(|i| t.get(i).copied());
        let Some(pid) = at("pid").and_then(|v| v.parse::<u32>().ok()) else {
            continue;
        };
        let sm = at("sm").and_then(num).unwrap_or(0.0);
        let fb = at("fb").and_then(num).map(|v| (v * 1048576.0) as u64).unwrap_or(0);
        let e = out.entry(pid).or_insert((0.0, 0));
        e.0 = e.0.max(sm);
        e.1 += fb;
    }
    out
}

pub fn poll_nvidia(snap: &Mutex<NvSnap>) -> bool {
    let Some(csv) = run(
        "nvidia-smi",
        &[
            "--query-gpu=pci.bus_id,name,utilization.gpu,memory.used,memory.total,temperature.gpu,\
power.draw,power.limit,fan.speed,clocks.gr,clocks.mem,utilization.encoder,utilization.decoder",
            "--format=csv,noheader,nounits",
        ],
    ) else {
        return false;
    };
    let gpus = parse_nvidia_csv(&csv);
    if gpus.is_empty() {
        return false;
    }
    let procs = run("nvidia-smi", &["pmon", "-c", "1", "-s", "um"])
        .map(|t| parse_pmon(&t))
        .unwrap_or_default();
    if let Ok(mut g) = snap.lock() {
        g.gpus = gpus;
        g.procs = procs;
    }
    true
}

/// Looks `vendor`/`device` (hex, with or without `0x`) up in a pci.ids file body.
pub fn pci_name(ids: &str, vendor: &str, device: &str) -> Option<String> {
    let v = vendor.trim().trim_start_matches("0x").to_ascii_lowercase();
    let d = device.trim().trim_start_matches("0x").to_ascii_lowercase();
    let mut in_vendor = false;
    for line in ids.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        if !line.starts_with('\t') {
            in_vendor = line.get(..4).is_some_and(|x| x.eq_ignore_ascii_case(&v));
        } else if in_vendor && !line.starts_with("\t\t") {
            let rest = &line[1..];
            if rest.get(..4).is_some_and(|x| x.eq_ignore_ascii_case(&d)) {
                return Some(rest[4..].trim().to_string());
            }
        }
    }
    None
}

fn pretty_name(vendor: Vendor, raw: &str) -> String {
    let inner = match (raw.rfind('['), raw.rfind(']')) {
        (Some(a), Some(b)) if a < b => &raw[a + 1..b],
        _ => raw,
    };
    if inner.starts_with(vendor.prefix().trim()) {
        inner.to_string()
    } else {
        format!("{}{}", vendor.prefix(), inner)
    }
}

/// Current entry of an amdgpu `pp_dpm_*` file (`1: 1500Mhz *`).
fn pp_dpm_current(p: &Path) -> Option<u64> {
    rd(p)?
        .lines()
        .find(|l| l.trim_end().ends_with('*'))
        .and_then(|l| l.split(':').nth(1))
        .and_then(|r| r.trim().trim_end_matches('*').trim().to_ascii_lowercase().strip_suffix("mhz").map(str::to_string))
        .and_then(|n| n.trim().parse().ok())
}

#[derive(Debug)]
pub struct GpuCollector {
    root: PathBuf,
    nv: Arc<Mutex<NvSnap>>,
    nv_started: bool,
    hist: HashMap<String, (VecDeque<f32>, VecDeque<f32>)>,
    pci_ids: Option<Option<String>>,
}

impl GpuCollector {
    pub fn new() -> Self {
        Self::with_root("/sys/class/drm")
    }

    pub fn with_root(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            nv: Arc::new(Mutex::new(NvSnap::default())),
            nv_started: false,
            hist: HashMap::new(),
            pci_ids: None,
        }
    }

    fn cards(&self) -> Vec<(String, PathBuf)> {
        let mut v: Vec<(u32, String, PathBuf)> = fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                let idx = n.strip_prefix("card")?.parse::<u32>().ok()?;
                Some((idx, n, e.path()))
            })
            .collect();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|(_, n, p)| (n, p)).collect()
    }

    pub fn has_nvidia(&self) -> bool {
        self.cards()
            .iter()
            .any(|(_, p)| rd(&p.join("device/vendor")).is_some_and(|v| Vendor::from_id(&v) == Vendor::Nvidia))
    }

    /// One synchronous nvidia-smi poll (used by `--once`).
    pub fn poll_nvidia_now(&self) {
        poll_nvidia(&self.nv);
    }

    fn start_nvidia(&mut self) {
        if self.nv_started {
            return;
        }
        self.nv_started = true;
        let snap = self.nv.clone();
        std::thread::spawn(move || {
            let mut fails = 0;
            loop {
                if poll_nvidia(&snap) {
                    fails = 0;
                } else {
                    fails += 1;
                    if fails >= 3 {
                        break;
                    }
                }
                std::thread::sleep(Duration::from_millis(1500));
            }
        });
    }

    /// Overlay per-app NVIDIA numbers (nvidia exposes no DRM fdinfo).
    pub fn apply_nv_procs(&self, procs: &mut [ProcSample]) {
        let Ok(s) = self.nv.lock() else { return };
        for p in procs.iter_mut() {
            if let Some(&(sm, fb)) = s.procs.get(&p.pid) {
                p.gpu_pct = p.gpu_pct.max(sm);
                p.gpu = p.gpu.max(fb);
            }
        }
    }

    fn lookup_name(&mut self, vendor: &str, device: &str) -> Option<String> {
        if self.pci_ids.is_none() {
            let body = ["/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids", "/usr/share/pci.ids"]
                .iter()
                .find_map(|p| fs::read_to_string(p).ok());
            self.pci_ids = Some(body);
        }
        pci_name(self.pci_ids.as_ref()?.as_deref()?, vendor, device)
    }

    /// `pdev_busy`: summed per-app DRM engine busy % per PCI address (fallback utilisation).
    pub fn sample(&mut self, pdev_busy: &HashMap<String, f64>) -> Vec<GpuInfo> {
        let mut out: Vec<GpuInfo> = Vec::new();
        for (card, dir) in self.cards() {
            let dev = dir.join("device");
            let uevent = rd(&dev.join("uevent")).unwrap_or_default();
            let ue = |k: &str| {
                uevent
                    .lines()
                    .find_map(|l| l.strip_prefix(&format!("{k}=")))
                    .map(str::to_string)
            };
            let id = ue("PCI_SLOT_NAME")
                .or_else(|| {
                    fs::read_link(&dev)
                        .ok()
                        .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
                })
                .unwrap_or_else(|| card.clone());
            if out.iter().any(|g| g.id == id) {
                continue;
            }
            let vid = rd(&dev.join("vendor")).unwrap_or_default();
            let did = rd(&dev.join("device")).unwrap_or_default();
            let vendor = Vendor::from_id(&vid);
            let driver = fs::read_link(dev.join("driver"))
                .ok()
                .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
                .or_else(|| ue("DRIVER"))
                .unwrap_or_default();
            let name = rd(&dev.join("product_name"))
                .or_else(|| self.lookup_name(&vid, &did).map(|n| pretty_name(vendor, &n)))
                .unwrap_or_else(|| format!("{}GPU [{}]", vendor.prefix(), did));

            let mut g = GpuInfo { id: id.clone(), card, name, driver, vendor, ..Default::default() };

            // amdgpu
            g.util = rd_f64(&dev.join("gpu_busy_percent"));
            g.mem_used = rd_u64(&dev.join("mem_info_vram_used")).unwrap_or(0);
            g.mem_total = rd_u64(&dev.join("mem_info_vram_total")).unwrap_or(0);
            g.gclk = pp_dpm_current(&dev.join("pp_dpm_sclk"));
            g.mclk = pp_dpm_current(&dev.join("pp_dpm_mclk"));
            // i915
            g.gclk = g.gclk.or_else(|| rd_u64(&dir.join("gt_cur_freq_mhz")));

            // hwmon (amdgpu, i915, xe, nouveau)
            let hw = fs::read_dir(dev.join("hwmon")).ok().and_then(|d| {
                let mut v: Vec<PathBuf> = d.flatten().map(|e| e.path()).collect();
                v.sort();
                v.into_iter().next()
            });
            if let Some(h) = hw {
                g.temp = rd_f64(&h.join("temp1_input")).map(|v| v / 1000.0);
                g.power = rd_f64(&h.join("power1_average"))
                    .or_else(|| rd_f64(&h.join("power1_input")))
                    .map(|v| v / 1e6);
                g.power_cap = rd_f64(&h.join("power1_cap")).map(|v| v / 1e6);
                g.fan_rpm = rd_u64(&h.join("fan1_input"));
                g.fan_pct = rd_f64(&h.join("pwm1")).map(|v| v / rd_f64(&h.join("pwm1_max")).unwrap_or(255.0) * 100.0);
                if let Some(hz) = rd_f64(&h.join("freq1_input")) {
                    g.gclk = Some((hz / 1e6) as u64);
                }
                if let Some(hz) = rd_f64(&h.join("freq2_input")) {
                    g.mclk = Some((hz / 1e6) as u64);
                }
            }

            if vendor == Vendor::Nvidia {
                self.start_nvidia();
                if let Some(n) = self.nv.lock().ok().and_then(|s| s.gpus.get(&norm_pdev(&id)).cloned()) {
                    g.name = format!("NVIDIA {}", n.name.trim_start_matches("NVIDIA "));
                    g.util = n.util;
                    g.mem_used = n.mem_used;
                    g.mem_total = n.mem_total;
                    g.temp = n.temp.or(g.temp);
                    g.power = n.power.or(g.power);
                    g.power_cap = n.power_cap.or(g.power_cap);
                    g.fan_pct = n.fan_pct.or(g.fan_pct);
                    g.gclk = n.gclk.or(g.gclk);
                    g.mclk = n.mclk.or(g.mclk);
                    g.enc = n.enc;
                    g.dec = n.dec;
                }
            }

            if g.util.is_none() {
                g.util = pdev_busy.get(&id).map(|v| v.clamp(0.0, 100.0));
            }

            let h = self.hist.entry(id).or_default();
            h.0.push_back(g.util.unwrap_or(0.0) as f32);
            h.1.push_back(g.mem_pct() as f32);
            while h.0.len() > HISTORY_LEN {
                h.0.pop_front();
            }
            while h.1.len() > HISTORY_LEN {
                h.1.pop_front();
            }
            g.util_hist = h.0.iter().copied().collect();
            g.mem_hist = h.1.iter().copied().collect();
            out.push(g);
        }
        out
    }
}

fn meter(pct: f64, width: usize) -> String {
    let n = ((pct.clamp(0.0, 100.0) / 100.0) * width as f64).round() as usize;
    format!("{}{}", "█".repeat(n), "░".repeat(width - n))
}

/// Plain-text rendering for `--once`.
pub fn text_lines(gpus: &[GpuInfo], apps_gpu_mem: u64) -> Vec<String> {
    let mut v = Vec::new();
    for (i, g) in gpus.iter().enumerate() {
        v.push(format!("GPU {i}  {}  ({}, {})", g.name, if g.driver.is_empty() { "?" } else { &g.driver }, g.id));
        let util = match g.util {
            Some(u) => format!("util [{}] {u:>3.0}%", meter(u, 20)),
            None => "util n/a".to_string(),
        };
        let mem = if g.mem_total > 0 {
            format!("mem [{}] {} / {}", meter(g.mem_pct(), 20), fmt_bytes(g.mem_used), fmt_bytes(g.mem_total))
        } else {
            format!("mem shared with RAM ({} used by apps)", fmt_bytes(apps_gpu_mem))
        };
        v.push(format!("  {util}   {mem}"));
        let mut s = Vec::new();
        if let Some(t) = g.temp {
            s.push(format!("{t:.0}°C"));
        }
        match (g.power, g.power_cap) {
            (Some(p), Some(c)) => s.push(format!("{p:.0}/{c:.0} W")),
            (Some(p), None) => s.push(format!("{p:.0} W")),
            _ => {}
        }
        if let Some(r) = g.fan_rpm {
            s.push(format!("fan {r} rpm"));
        } else if let Some(p) = g.fan_pct {
            s.push(format!("fan {p:.0}%"));
        }
        if let Some(c) = g.gclk {
            s.push(format!("core {c} MHz"));
        }
        if let Some(c) = g.mclk {
            s.push(format!("mem {c} MHz"));
        }
        if let (Some(e), Some(d)) = (g.enc, g.dec) {
            s.push(format!("enc {e:.0}% dec {d:.0}%"));
        }
        if !s.is_empty() {
            v.push(format!("  {}", s.join("   ")));
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_csv_and_pmon() {
        let csv = "00000000:01:00.0, NVIDIA GeForce RTX 3070, 37, 1024, 8192, 55, 88.5, 220.0, 41, 1650, 7001, 0, 3\n";
        let m = parse_nvidia_csv(csv);
        let g = m.get("0000:01:00.0").unwrap();
        assert_eq!(g.util, Some(37.0));
        assert_eq!(g.mem_total, 8192 * 1048576);
        assert_eq!(g.dec, Some(3.0));
        let pm = "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa     fb   ccpm    command\n\
# Idx           #    C/G      %      %      %      %      %      %     MB     MB    name\n\
    0       1234     G     12      5      0      0      -      -    300      0    Xorg\n";
        let p = parse_pmon(pm);
        assert_eq!(p.get(&1234), Some(&(12.0, 300 * 1048576)));
    }

    #[test]
    fn pci_ids_lookup() {
        let ids = "1002  Advanced Micro Devices, Inc. [AMD/ATI]\n\t73ff  Navi 23 [Radeon RX 6600/6600 XT/6600M]\n\t\t1002 0e3a  sub\n10de  NVIDIA Corporation\n\t2484  GA104 [GeForce RTX 3070]\n";
        let n = pci_name(ids, "0x1002", "0x73FF").unwrap();
        assert_eq!(pretty_name(Vendor::Amd, &n), "AMD Radeon RX 6600/6600 XT/6600M");
        assert_eq!(pretty_name(Vendor::Nvidia, &pci_name(ids, "0x10de", "0x2484").unwrap()), "NVIDIA GeForce RTX 3070");
        assert!(pci_name(ids, "0x1002", "0x0000").is_none());
    }

    #[test]
    fn fake_amd_sysfs() {
        let root = std::env::temp_dir().join(format!("tm-gpu-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dev = root.join("card0/device");
        fs::create_dir_all(dev.join("hwmon/hwmon3")).unwrap();
        let w = |p: PathBuf, s: &str| fs::write(p, s).unwrap();
        w(dev.join("uevent"), "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n");
        w(dev.join("vendor"), "0x1002\n");
        w(dev.join("device"), "0x73ff\n");
        w(dev.join("gpu_busy_percent"), "42\n");
        w(dev.join("mem_info_vram_used"), "2147483648\n");
        w(dev.join("mem_info_vram_total"), "8589934592\n");
        w(dev.join("pp_dpm_sclk"), "0: 500Mhz\n1: 1500Mhz *\n2: 2400Mhz\n");
        w(dev.join("hwmon/hwmon3/temp1_input"), "61000\n");
        w(dev.join("hwmon/hwmon3/power1_average"), "85000000\n");
        w(dev.join("hwmon/hwmon3/power1_cap"), "130000000\n");
        w(dev.join("hwmon/hwmon3/fan1_input"), "1200\n");
        let mut c = GpuCollector::with_root(&root);
        let g = c.sample(&HashMap::new()).remove(0);
        assert_eq!(g.id, "0000:03:00.0");
        assert_eq!(g.driver, "amdgpu");
        assert_eq!(g.util, Some(42.0));
        assert_eq!(g.mem_pct(), 25.0);
        assert_eq!(g.temp, Some(61.0));
        assert_eq!(g.power, Some(85.0));
        assert_eq!(g.gclk, Some(1500));
        assert_eq!(g.util_hist, vec![42.0]);
        let _ = fs::remove_dir_all(&root);
    }
}
