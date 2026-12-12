use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

pub const LEGEND: &[&str] = &[
    "RAM = this app's fair share of memory   Frees = memory you get back when you close it",
    "GPU = graphics memory   CPU = % of the whole computer   %RAM = share of total RAM",
];

#[derive(Clone, Debug)]
pub struct CliArgs {
    pub vs: Option<(String, String)>,
    pub interval: f64,
    pub processes: bool,
    pub details: bool,
    pub no_gpu: bool,
    pub once: bool,
    pub top: usize,
    pub search: String,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            vs: None,
            interval: 1.0,
            processes: false,
            details: false,
            no_gpu: false,
            once: false,
            top: 20,
            search: String::new(),
        }
    }
}

pub fn parse_args(argv: &[String]) -> (CliArgs, Vec<String>) {
    let mut args = CliArgs::default();
    let mut rune_args = Vec::new();
    let mut i = 0;

    while i < argv.len() {
        match argv[i].as_str() {
            "--vs" if i + 2 < argv.len() => {
                args.vs = Some((argv[i + 1].clone(), argv[i + 2].clone()));
                i += 3;
            }
            "-i" | "--interval" if i + 1 < argv.len() => {
                if let Ok(v) = argv[i + 1].parse::<f64>() {
                    args.interval = v.max(0.1);
                }
                i += 2;
            }
            "-p" | "--processes" => {
                args.processes = true;
                i += 1;
            }
            "-d" | "--details" => {
                args.details = true;
                i += 1;
            }
            "--no-gpu" => {
                args.no_gpu = true;
                i += 1;
            }
            "--once" => {
                args.once = true;
                i += 1;
            }
            "-s" | "--search" if i + 1 < argv.len() => {
                args.search = argv[i + 1].clone();
                i += 2;
            }
            "--top" if i + 1 < argv.len() => {
                if let Ok(v) = argv[i + 1].parse::<usize>() {
                    args.top = v.max(1);
                }
                i += 2;
            }
            other => {
                rune_args.push(other.to_string());
                i += 1;
            }
        }
    }

    (args, rune_args)
}

#[derive(Clone, Debug)]
pub struct ProcSample {
    pub pid: u32,
    pub comm: String,
    pub name: String,
    pub ticks: u64,
    pub lim: u64,
    pub rss: u64,
    pub pss: u64,
    pub uss: u64,
    pub swap: u64,
    pub gpu: u64,
    pub cpu: f64,
    pub dma: HashMap<String, u64>,
    /// GPU engine busy time (ns, busiest engine per DRM client) keyed by PCI address.
    pub eng: HashMap<String, u64>,
    pub gpu_pct: f64,
}

#[derive(Clone, Debug)]
pub struct Row {
    pub key: String,
    pub name: String,
    pub n: u64,
    pub rss: u64,
    pub pss: u64,
    pub uss: u64,
    pub swap: u64,
    pub gpu: u64,
    pub dmab: u64,
    pub cpu: f64,
    pub pct: f64,
    pub lim: u64,
    pub gpu_pct: f64,
    /// Lowercase search haystack: name, process names and pids.
    pub hay: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortCol {
    Pss,
    Uss,
    Gpu,
    Cpu,
    Name,
    Rss,
    Swap,
    Dmab,
    GpuPct,
}

impl SortCol {
    pub fn from_key(c: char) -> Option<Self> {
        match c.to_ascii_lowercase() {
            'm' => Some(Self::Pss),
            'f' => Some(Self::Uss),
            'g' => Some(Self::Gpu),
            'c' => Some(Self::Cpu),
            'n' => Some(Self::Name),
            'r' => Some(Self::Rss),
            's' => Some(Self::Swap),
            'x' => Some(Self::Dmab),
            'e' => Some(Self::GpuPct),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Pss => "RAM (m)",
            Self::Uss => "Frees (f)",
            Self::Gpu => "GPU (g)",
            Self::Cpu => "CPU (c)",
            Self::Name => "Name (n)",
            Self::Rss => "RSS (r)",
            Self::Swap => "Swap (s)",
            Self::Dmab => "DMABUF (x)",
            Self::GpuPct => "GPU% (e)",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Totals {
    pub pss: u64,
    pub rss: u64,
    pub gpu: u64,
    pub dma: u64,
    pub lim: u64,
}

#[derive(Debug)]
pub struct CollectorState {
    pub last_instant: Option<Instant>,
    pub prev_ticks: HashMap<u32, u64>,
    pub prev_eng: HashMap<(u32, String), u64>,
    /// Summed per-app GPU busy % per PCI address from the last collect.
    pub pdev_busy: HashMap<String, f64>,
    pub page_size: u64,
    pub clk_tck: f64,
    pub ncpu: f64,
    pub me: u32,
}

impl CollectorState {
    pub fn new() -> Self {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
        let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        let ncpu = std::thread::available_parallelism()
            .map(|n| n.get() as f64)
            .unwrap_or(1.0)
            .max(1.0);

        Self {
            last_instant: None,
            prev_ticks: HashMap::new(),
            prev_eng: HashMap::new(),
            pdev_busy: HashMap::new(),
            page_size,
            clk_tck,
            ncpu,
            me: std::process::id(),
        }
    }

    pub fn collect(&mut self, want_gpu: bool) -> Vec<ProcSample> {
        let now = Instant::now();
        let dt = self
            .last_instant
            .map(|t| now.saturating_duration_since(t).as_secs_f64())
            .unwrap_or(0.0);

        let mut samples = Vec::new();
        let mut next_ticks = HashMap::new();
        let mut next_eng: HashMap<(u32, String), u64> = HashMap::new();
        let mut busy: HashMap<String, f64> = HashMap::new();

        if let Ok(entries) = fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let s = fname.to_string_lossy();
                let Ok(pid) = s.parse::<u32>() else {
                    continue;
                };
                if pid == self.me {
                    continue;
                }
                if let Some(mut p) = self.scan_pid(pid, want_gpu) {
                    next_ticks.insert(p.pid, p.ticks);
                    if dt > 0.0 {
                        if let Some(&prev) = self.prev_ticks.get(&p.pid) {
                            let delta_ticks = p.ticks.saturating_sub(prev) as f64;
                            p.cpu = (delta_ticks / self.clk_tck / dt) * 100.0 / self.ncpu;
                        }
                    }
                    for (pd, &ns) in &p.eng {
                        let k = (p.pid, pd.clone());
                        if dt > 0.0 {
                            if let Some(&prev) = self.prev_eng.get(&k) {
                                let pct = (ns.saturating_sub(prev) as f64 / (dt * 1e9) * 100.0).min(100.0);
                                p.gpu_pct += pct;
                                *busy.entry(pd.clone()).or_insert(0.0) += pct;
                            }
                        }
                        next_eng.insert(k, ns);
                    }
                    samples.push(p);
                }
            }
        }

        self.last_instant = Some(now);
        self.prev_ticks = next_ticks;
        self.prev_eng = next_eng;
        self.pdev_busy = busy;
        samples
    }

    fn scan_pid(&self, pid: u32, want_gpu: bool) -> Option<ProcSample> {
        let base = format!("/proc/{pid}");
        let stat = read_lossy(&format!("{base}/stat"))?;
        let lparen = stat.find('(')?;
        let rparen = stat.rfind(')')?;
        if rparen <= lparen + 1 {
            return None;
        }
        let comm = stat[lparen + 1..rparen].to_string();
        let rest: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
        if rest.len() < 13 {
            return None;
        }
        let utime: u64 = rest[11].parse().ok()?;
        let stime: u64 = rest[12].parse().ok()?;
        let ticks = utime.saturating_add(stime);

        let mut sample = ProcSample {
            pid,
            comm: comm.clone(),
            name: String::new(),
            ticks,
            lim: 0,
            rss: 0,
            pss: 0,
            uss: 0,
            swap: 0,
            gpu: 0,
            cpu: 0.0,
            dma: HashMap::new(),
            eng: HashMap::new(),
            gpu_pct: 0.0,
        };

        if let Some(sm) = read_lossy(&format!("{base}/smaps_rollup")) {
            let kb = parse_kb(&sm);
            sample.rss = *kb.get("Rss").unwrap_or(&0);
            sample.pss = *kb.get("Pss").unwrap_or(&0);
            let priv_clean = *kb.get("Private_Clean").unwrap_or(&0);
            let priv_dirty = *kb.get("Private_Dirty").unwrap_or(&0);
            sample.uss = priv_clean.saturating_add(priv_dirty);
            sample.swap = *kb.get("SwapPss").or_else(|| kb.get("Swap")).unwrap_or(&0);
        } else {
            let statm = read_lossy(&format!("{base}/statm"))?;
            let rss_pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
            let rss = rss_pages.saturating_mul(self.page_size);
            if rss == 0 {
                return None;
            }
            sample.rss = rss;
            sample.lim = 1;
        }

        sample.name = resolve_app_name(pid, &comm);
        if want_gpu {
            let (gpu, dma, eng) = scan_gpu(pid);
            sample.gpu = gpu;
            sample.dma = dma;
            sample.eng = eng;
        }
        Some(sample)
    }
}

fn read_lossy(path: &str) -> Option<String> {
    fs::read(path)
        .ok()
        .map(|b| String::from_utf8_lossy(&b).into_owned())
}

fn parse_kb(text: &str) -> HashMap<String, u64> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let v = v.trim();
        if let Some(num_part) = v.strip_suffix("kB") {
            if let Ok(kb_val) = num_part.trim().parse::<u64>() {
                out.insert(k.trim().to_string(), kb_val.saturating_mul(1024));
            }
        }
    }
    out
}

fn kv_lines(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    map
}

fn to_bytes(val: &str) -> u64 {
    let s = val.trim();
    let num_end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let Ok(n) = s[..num_end].trim().parse::<u64>() else {
        return 0;
    };
    let unit = s[num_end..].trim().to_ascii_lowercase();
    let mul = match unit.as_str() {
        "" | "b" => 1,
        "kb" | "kib" => 1024,
        "mb" | "mib" => 1024 * 1024,
        "gb" | "gib" => 1024 * 1024 * 1024,
        _ => 1,
    };
    n.saturating_mul(mul)
}

fn is_interpreter(name: &str) -> bool {
    const INTERPS: &[&str] = &[
        "python", "perl", "ruby", "node", "nodejs", "java", "bash", "sh", "dash", "zsh",
        "electron", "wine", "wine64",
    ];
    let lower = name.to_ascii_lowercase();
    INTERPS.iter().any(|base| {
        if let Some(rest) = lower.strip_prefix(base) {
            rest.chars().all(|c| c.is_ascii_digit() || c == '.')
        } else {
            false
        }
    })
}

fn basename_clean(path: &str) -> String {
    let cleaned = path.strip_suffix(" (deleted)").unwrap_or(path);
    Path::new(cleaned)
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_else(|| cleaned.to_string())
}

fn resolve_app_name(pid: u32, comm: &str) -> String {
    let name = fs::read_link(format!("/proc/{pid}/exe"))
        .ok()
        .map(|p| basename_clean(&p.to_string_lossy()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| comm.to_string());

    if is_interpreter(&name) {
        if let Some(cmd) = read_lossy(&format!("/proc/{pid}/cmdline")) {
            for arg in cmd.split('\0').skip(1) {
                if !arg.is_empty() && !arg.starts_with('-') {
                    let candidate = basename_clean(arg);
                    if !candidate.is_empty() {
                        return candidate;
                    }
                }
            }
        }
    }

    if name.is_empty() {
        comm.to_string()
    } else {
        name
    }
}

fn scan_gpu(pid: u32) -> (u64, HashMap<String, u64>, HashMap<String, u64>) {
    let mut eng_map: HashMap<String, u64> = HashMap::new();
    let mut gpu_total: u64 = 0;
    let mut seen_clients = HashSet::new();
    let mut dma_map: HashMap<String, u64> = HashMap::new();

    let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) else {
        return (0, dma_map, eng_map);
    };

    for entry in fds.flatten() {
        let fd_name = entry.file_name().to_string_lossy().into_owned();
        let Ok(target) = fs::read_link(format!("/proc/{pid}/fd/{fd_name}")) else {
            continue;
        };
        let tgt_str = target.to_string_lossy();
        if tgt_str.starts_with("/dev/dri/") {
            let Some(info) = read_lossy(&format!("/proc/{pid}/fdinfo/{fd_name}")) else {
                continue;
            };
            let kv = kv_lines(&info);
            let Some(cid) = kv.get("drm-client-id") else {
                continue;
            };
            let key = (
                kv.get("drm-driver").cloned().unwrap_or_default(),
                kv.get("drm-pdev").cloned().unwrap_or_default(),
                cid.clone(),
            );
            if !seen_clients.insert(key) {
                continue;
            }
            let tot_sum: u64 = kv
                .iter()
                .filter(|(k, _)| k.starts_with("drm-total-") && !k.contains("cpu"))
                .map(|(_, v)| to_bytes(v))
                .sum();
            let mem_sum: u64 = kv
                .iter()
                .filter(|(k, _)| k.starts_with("drm-memory-") && !k.contains("cpu"))
                .map(|(_, v)| to_bytes(v))
                .sum();
            gpu_total = gpu_total.saturating_add(if tot_sum > 0 { tot_sum } else { mem_sum });
            let busiest = kv
                .iter()
                .filter(|(k, _)| k.starts_with("drm-engine-") && !k.starts_with("drm-engine-capacity-"))
                .map(|(_, v)| to_bytes(v))
                .max()
                .unwrap_or(0);
            if busiest > 0 {
                let pdev = kv.get("drm-pdev").cloned().unwrap_or_default();
                *eng_map.entry(pdev).or_insert(0) += busiest;
            }
        } else if tgt_str.contains("dmabuf") {
            if let Some(info) = read_lossy(&format!("/proc/{pid}/fdinfo/{fd_name}")) {
                let kv = kv_lines(&info);
                if let (Some(ino), Some(sz)) = (
                    kv.get("ino"),
                    kv.get("size").and_then(|s| s.trim().parse::<u64>().ok()),
                ) {
                    dma_map.insert(ino.clone(), sz);
                }
            }
        }
    }

    (gpu_total, dma_map, eng_map)
}

pub fn meminfo() -> (u64, u64) {
    let m = parse_kb(&read_lossy("/proc/meminfo").unwrap_or_default());
    let total = *m.get("MemTotal").unwrap_or(&1).max(&1);
    let avail = *m.get("MemAvailable").unwrap_or(&0);
    (total, avail)
}

pub fn build_rows(procs: &[ProcSample], by_app: bool, sort: SortCol) -> (Vec<Row>, Totals) {
    let (mem_total, _) = meminfo();

    struct Acc {
        key: String,
        base_name: String,
        n: u64,
        rss: u64,
        pss: u64,
        uss: u64,
        swap: u64,
        gpu: u64,
        cpu: f64,
        lim: u64,
        gpu_pct: f64,
        hay: String,
        dma: HashMap<String, u64>,
    }

    let mut groups: HashMap<String, Acc> = HashMap::new();
    let mut all_dma: HashMap<String, u64> = HashMap::new();

    for p in procs {
        let key = if by_app {
            p.name.clone()
        } else {
            format!("{} ({})", p.name, p.pid)
        };
        let key_lower = key.to_lowercase();
        let acc = groups.entry(key.clone()).or_insert_with(|| Acc {
            key: key.clone(),
            base_name: key,
            n: 0,
            rss: 0,
            pss: 0,
            uss: 0,
            swap: 0,
            gpu: 0,
            cpu: 0.0,
            lim: 0,
            gpu_pct: 0.0,
            hay: key_lower,
            dma: HashMap::new(),
        });
        acc.n += 1;
        acc.rss = acc.rss.saturating_add(p.rss);
        acc.pss = acc.pss.saturating_add(p.pss);
        acc.uss = acc.uss.saturating_add(p.uss);
        acc.swap = acc.swap.saturating_add(p.swap);
        acc.gpu = acc.gpu.saturating_add(p.gpu);
        acc.cpu += p.cpu;
        acc.lim = acc.lim.saturating_add(p.lim);
        acc.gpu_pct += p.gpu_pct;
        let comm = p.comm.to_lowercase();
        if !acc.hay.contains(&comm) {
            acc.hay.push(' ');
            acc.hay.push_str(&comm);
        }
        if acc.n <= 64 {
            acc.hay.push(' ');
            acc.hay.push_str(&p.pid.to_string());
        }
        for (k, v) in &p.dma {
            acc.dma.insert(k.clone(), *v);
            all_dma.insert(k.clone(), *v);
        }
    }

    let mut rows: Vec<Row> = groups
        .into_values()
        .map(|acc| {
            let dmab: u64 = acc.dma.values().copied().sum();
            let pct = (acc.pss as f64 / mem_total as f64) * 100.0;
            let name = if acc.lim > 0 {
                format!("{} *", acc.base_name)
            } else {
                acc.base_name
            };
            Row {
                key: acc.key,
                name,
                n: acc.n,
                rss: acc.rss,
                pss: acc.pss,
                uss: acc.uss,
                swap: acc.swap,
                gpu: acc.gpu,
                dmab,
                cpu: acc.cpu,
                pct,
                lim: acc.lim,
                gpu_pct: acc.gpu_pct,
                hay: acc.hay,
            }
        })
        .collect();

    match sort {
        SortCol::Name => rows.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase())),
        SortCol::Pss => rows.sort_by(|a, b| b.pss.cmp(&a.pss)),
        SortCol::Uss => rows.sort_by(|a, b| b.uss.cmp(&a.uss)),
        SortCol::Gpu => rows.sort_by(|a, b| b.gpu.cmp(&a.gpu)),
        SortCol::Cpu => rows.sort_by(|a, b| b.cpu.total_cmp(&a.cpu)),
        SortCol::Rss => rows.sort_by(|a, b| b.rss.cmp(&a.rss)),
        SortCol::Swap => rows.sort_by(|a, b| b.swap.cmp(&a.swap)),
        SortCol::Dmab => rows.sort_by(|a, b| b.dmab.cmp(&a.dmab)),
        SortCol::GpuPct => rows.sort_by(|a, b| b.gpu_pct.total_cmp(&a.gpu_pct)),
    }

    let totals = Totals {
        pss: procs.iter().map(|p| p.pss).sum(),
        rss: procs.iter().map(|p| p.rss).sum(),
        gpu: procs.iter().map(|p| p.gpu).sum(),
        dma: all_dma.values().copied().sum(),
        lim: procs.iter().map(|p| p.lim).sum(),
    };

    (rows, totals)
}

pub fn fmt_bytes(b: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    const MIB: f64 = (1u64 << 20) as f64;
    if b >= (1u64 << 30) {
        format!("{:.2} GB", b as f64 / GIB)
    } else if b >= (1u64 << 20) {
        format!("{:.0} MB", b as f64 / MIB)
    } else if b > 0 {
        format!("{:.0} KB", b as f64 / 1024.0)
    } else {
        "-".to_string()
    }
}

pub fn bar_str(pct: f64, width: usize) -> String {
    let clamped = if pct >= 0.3 {
        let scaled = ((pct / 25.0) * width as f64).round() as usize;
        scaled.clamp(1, width)
    } else {
        0
    };
    let mut s = String::with_capacity(width * 3);
    for _ in 0..clamped {
        s.push('█');
    }
    for _ in clamped..width {
        s.push('░');
    }
    s
}

pub fn summary_lines(tot: &Totals) -> Vec<String> {
    let (mt, ma) = meminfo();
    let used = mt.saturating_sub(ma);
    let pct_used = (used as f64 / mt as f64) * 100.0;
    let mut lines = vec![
        format!(
            "Computer memory: {} used of {} ({:.0}%)   {} still available",
            fmt_bytes(used),
            fmt_bytes(mt),
            pct_used,
            fmt_bytes(ma)
        ),
        format!(
            "All apps really use {}  (htop/btop would add up to {} - too high, it counts shared parts many times)",
            fmt_bytes(tot.pss),
            fmt_bytes(tot.rss)
        ),
    ];
    if tot.gpu > 0 {
        lines.push(format!(
            "Graphics memory in use: {}  (on built-in graphics this is part of your RAM, not extra)",
            fmt_bytes(tot.gpu)
        ));
    }
    lines
}

/// Every whitespace-separated term must appear in the app name, a process name or a pid.
pub fn row_matches(r: &Row, query: &str) -> bool {
    query
        .split_whitespace()
        .all(|t| r.hay.contains(&t.to_lowercase()))
}

pub fn filter_rows(rows: Vec<Row>, query: &str) -> Vec<Row> {
    if query.trim().is_empty() {
        return rows;
    }
    rows.into_iter().filter(|r| row_matches(r, query)).collect()
}

pub fn find_app<'a>(rows: &'a [Row], query: &str) -> Option<&'a Row> {
    let q = query.to_lowercase();
    for mode in 0..3 {
        let matched = rows.iter().filter(|r| {
            let k = r.key.to_lowercase();
            match mode {
                0 => k == q,
                1 => k.starts_with(&q),
                _ => k.contains(&q),
            }
        });
        if let Some(best) = matched.max_by_key(|r| r.pss) {
            return Some(best);
        }
    }
    None
}

fn metric_val(r: &Row, metric: &str) -> f64 {
    match metric {
        "pss" => r.pss as f64,
        "uss" => r.uss as f64,
        "gpu" => r.gpu as f64,
        "cpu" => r.cpu,
        "n" => r.n as f64,
        "rss" => r.rss as f64,
        _ => 0.0,
    }
}

fn fmt_metric(metric: &str, val: f64) -> String {
    match metric {
        "n" => format!("{}", val as u64),
        "cpu" => format!("{val:.1}%"),
        _ => fmt_bytes(val.max(0.0) as u64),
    }
}

fn fmt_diff(metric: &str, x: f64, y: f64) -> String {
    let d = x - y;
    match metric {
        "cpu" => {
            if d.abs() < 0.05 {
                "same".to_string()
            } else {
                format!("{d:+.1}%")
            }
        }
        "n" => {
            let di = d as i64;
            if di == 0 {
                "same".to_string()
            } else {
                format!("{di:+}")
            }
        }
        _ => {
            if d.abs() < 0.5 {
                "same".to_string()
            } else if d > 0.0 {
                format!("+{}", fmt_bytes(d as u64))
            } else {
                format!("-{}", fmt_bytes(d.abs() as u64))
            }
        }
    }
}

pub fn compare_lines(ra: &Row, rb: &Row) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!("{}  vs  {}", ra.key, rb.key));
    lines.push(String::new());

    let mut verdicts = Vec::new();
    for (k, said) in [("pss", "uses {r} RAM"), ("uss", "frees {r} memory when closed")] {
        let (x, y) = (metric_val(ra, k), metric_val(rb, k));
        let (hi, lo, h, l) = if x >= y {
            (ra, rb, x, y)
        } else {
            (rb, ra, y, x)
        };
        if h <= 0.0 {
            continue;
        }
        if l > 0.0 && (h / l) < 1.1 {
            if k == "pss" {
                verdicts.push(format!("{} and {} use about the same RAM.", ra.key, rb.key));
            }
            continue;
        }
        let ratio = if l > 0.0 {
            format!("{:.1}x as much", h / l)
        } else {
            "much more".to_string()
        };
        verdicts.push(format!(
            "{} {} than {} (+{}).",
            hi.key,
            said.replace("{r}", &ratio),
            lo.key,
            fmt_bytes((h - l).max(0.0) as u64)
        ));
    }
    if verdicts.is_empty() {
        lines.push("Not enough data to compare (try running with sudo).".to_string());
    } else {
        lines.extend(verdicts);
    }

    lines.push(String::new());
    let short_a: String = ra.key.chars().take(14).collect();
    let short_b: String = rb.key.chars().take(14).collect();
    lines.push(format!(
        "{:<18}{:>15}{:>15}{:>14}",
        "", short_a, short_b, "Difference"
    ));

    const CMP: &[(&str, &str)] = &[
        ("RAM (fair share)", "pss"),
        ("Frees on close", "uss"),
        ("Graphics memory", "gpu"),
        ("CPU", "cpu"),
        ("Processes", "n"),
        ("htop would show", "rss"),
    ];
    for (label, k) in CMP {
        let (x, y) = (metric_val(ra, k), metric_val(rb, k));
        lines.push(format!(
            "{:<18}{:>15}{:>15}{:>14}",
            label,
            fmt_metric(k, x),
            fmt_metric(k, y),
            fmt_diff(k, x, y)
        ));
    }
    lines.push("(Difference: + means the first app is higher)".to_string());
    lines.push(String::new());

    let mx = ra.pss.max(rb.pss).max(1) as f64;
    for (r, label) in [(ra, short_a), (rb, short_b)] {
        let filled = ((r.pss as f64 / mx) * 30.0).round() as usize;
        let mut bar = String::new();
        for _ in 0..filled {
            bar.push('█');
        }
        for _ in filled..30 {
            bar.push('░');
        }
        lines.push(format!("{:<15}{} {}", label, bar, fmt_bytes(r.pss)));
    }
    lines.push(String::new());
    lines.push("'htop would show' is what htop/btop report; compare RAM and Frees instead.".to_string());
    if ra.lim > 0 || rb.lim > 0 {
        lines.push("Limited info for one app: run with sudo for exact numbers.".to_string());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(pid: u32, comm: &str, name: &str) -> ProcSample {
        ProcSample {
            pid,
            comm: comm.into(),
            name: name.into(),
            ticks: 0,
            lim: 0,
            rss: 1,
            pss: 1,
            uss: 1,
            swap: 0,
            gpu: 0,
            cpu: 0.0,
            dma: HashMap::new(),
            eng: HashMap::new(),
            gpu_pct: 0.0,
        }
    }

    #[test]
    fn search_matches_name_comm_and_pid() {
        let procs = vec![
            sample(100, "firefox", "firefox"),
            sample(101, "Web Content", "firefox"),
            sample(200, "konsole", "konsole"),
        ];
        let (rows, _) = build_rows(&procs, true, SortCol::Pss);
        assert_eq!(filter_rows(rows.clone(), "FIRE").len(), 1);
        assert_eq!(filter_rows(rows.clone(), "web content").len(), 1);
        assert_eq!(filter_rows(rows.clone(), "200").len(), 1);
        assert_eq!(filter_rows(rows.clone(), "fire kon").len(), 0);
        assert_eq!(filter_rows(rows, "  ").len(), 2);
    }
}
