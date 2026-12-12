use crate::gpu::{GpuCollector, GpuInfo};
use crate::gpu_view::gpu_panel;
use crate::truemem::*;
use rune::{App, AppSpec, Color, Cx, El, Key, KeyEvent, Tx, WheelEvent, WheelHandler, col, el, row, text};

/// `#rrggbb` (sRGB) to rune's linear `Color`.
pub fn hx(s: &str) -> Color {
    let h = s.trim_start_matches('#');
    let ch = |i: usize| {
        let v = u8::from_str_radix(&h[i..i + 2], 16).unwrap_or(0) as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    Color { r: ch(0), g: ch(2), b: ch(4), a: 1.0 }
}
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct AppState {
    pub cli: CliArgs,
    pub collector: std::sync::Arc<std::sync::Mutex<CollectorState>>,
    pub procs: Vec<ProcSample>,
    /// Unfiltered rows (compare looks marks up here); `rows` is what the search leaves visible.
    pub all_rows: Vec<Row>,
    pub rows: Vec<Row>,
    pub query: String,
    pub searching: bool,
    pub gpus: Vec<GpuInfo>,
    pub gpu_collector: std::sync::Arc<std::sync::Mutex<GpuCollector>>,
    pub show_gpu: bool,
    pub totals: Totals,
    pub last_refresh: Instant,
    pub by_app: bool,
    pub sort: SortCol,
    pub sort_asc: bool,
    pub detail: bool,
    pub paused: bool,
    pub cursor: usize,
    pub scroll_offset: usize,
    pub page_size: usize,
    pub selected_key: Option<String>,
    pub marks: Vec<String>,
    pub comparing: bool,
    pub status_msg: String,
    pub quit_requested: bool,
}

impl AppState {
    pub fn new(cli: CliArgs) -> Self {
        let mut collector = CollectorState::new();
        let procs = collector.collect(!cli.no_gpu);
        let by_app = !cli.processes;
        let sort = SortCol::Pss;
        let sort_asc = default_asc(sort);
        let (all_rows, totals) = sorted_rows(&procs, by_app, sort, sort_asc);
        let query = cli.search.clone();
        let rows = filter_rows(all_rows.clone(), &query);
        let selected_key = rows.first().map(|r| r.key.clone());
        let detail = cli.details;
        let mut gpu_collector = GpuCollector::new();
        let gpus = if cli.no_gpu { Vec::new() } else { gpu_collector.sample(&collector.pdev_busy) };

        Self {
            cli,
            collector: std::sync::Arc::new(std::sync::Mutex::new(collector)),
            procs,
            all_rows,
            rows,
            query,
            searching: false,
            gpus,
            gpu_collector: std::sync::Arc::new(std::sync::Mutex::new(gpu_collector)),
            show_gpu: true,
            totals,
            last_refresh: Instant::now(),
            by_app,
            sort,
            sort_asc,
            detail,
            paused: false,
            cursor: 0,
            scroll_offset: 0,
            page_size: 20,
            selected_key,
            marks: Vec::new(),
            comparing: false,
            status_msg: String::new(),
            quit_requested: false,
        }
    }

    /// Re-sample processes. Returns false while paused so nothing redraws.
    pub fn tick(&mut self) -> bool {
        if self.paused {
            return false;
        }
        let mut busy = std::collections::HashMap::new();
        if let Ok(mut c) = self.collector.lock() {
            self.procs = c.collect(!self.cli.no_gpu);
            busy = c.pdev_busy.clone();
        }
        if !self.cli.no_gpu {
            if let Ok(mut g) = self.gpu_collector.lock() {
                g.apply_nv_procs(&mut self.procs);
                self.gpus = g.sample(&busy);
            }
        }
        self.last_refresh = Instant::now();
        self.rebuild();
        true
    }

    pub fn rebuild(&mut self) {
        let (rows, totals) = sorted_rows(&self.procs, self.by_app, self.sort, self.sort_asc);
        self.all_rows = rows;
        self.rows = filter_rows(self.all_rows.clone(), &self.query);
        self.totals = totals;
        let panels = if self.show_gpu { self.gpus.len().min(2) } else { 0 };
        self.page_size = 20usize.saturating_sub(5 * panels).max(6);
        self.sync_cursor_and_scroll();
    }

    pub fn sync_cursor_and_scroll(&mut self) {
        if self.rows.is_empty() {
            self.cursor = 0;
            self.scroll_offset = 0;
            self.selected_key = None;
            return;
        }
        if let Some(ref cur_key) = self.selected_key {
            if let Some(pos) = self.rows.iter().position(|r| &r.key == cur_key) {
                self.cursor = pos;
            }
        }
        self.cursor = self.cursor.min(self.rows.len() - 1);
        self.selected_key = Some(self.rows[self.cursor].key.clone());

        let vis = self.page_size.max(1);
        if self.cursor < self.scroll_offset {
            self.scroll_offset = self.cursor;
        } else if self.cursor >= self.scroll_offset + vis {
            self.scroll_offset = self.cursor + 1 - vis;
        }
        let max_off = self.rows.len().saturating_sub(vis);
        self.scroll_offset = self.scroll_offset.min(max_off);
    }

    /// Click on a column header: same column flips direction, a new one starts at its natural order.
    pub fn set_sort(&mut self, col: SortCol) {
        if self.sort == col {
            self.sort_asc = !self.sort_asc;
        } else {
            self.sort = col;
            self.sort_asc = default_asc(col);
        }
        self.cursor = 0;
        self.scroll_offset = 0;
        self.rebuild();
        self.selected_key = self.rows.first().map(|r| r.key.clone());
    }

    pub fn move_cursor(&mut self, delta: isize) {
        if self.rows.is_empty() {
            return;
        }
        let next = (self.cursor as isize + delta)
            .clamp(0, (self.rows.len() - 1) as isize) as usize;
        self.cursor = next;
        self.selected_key = Some(self.rows[self.cursor].key.clone());
        self.sync_cursor_and_scroll();
    }

    pub fn scroll_by(&mut self, delta_rows: isize) {
        if self.rows.is_empty() {
            return;
        }
        let vis = self.page_size.max(1);
        let max_off = self.rows.len().saturating_sub(vis) as isize;
        let next_off = (self.scroll_offset as isize + delta_rows).clamp(0, max_off) as usize;
        self.scroll_offset = next_off;
    }

    pub fn toggle_mark(&mut self, key: String) {
        if let Some(pos) = self.marks.iter().position(|m| m == &key) {
            self.marks.remove(pos);
            self.status_msg.clear();
        } else {
            self.marks.push(key);
            if self.marks.len() > 2 {
                self.marks.remove(0);
            }
            if self.marks.len() == 2 {
                self.comparing = true;
                self.status_msg.clear();
            } else {
                self.status_msg = "Marked 1 - move to another app and press Space".to_string();
            }
        }
    }

    pub fn start_search(&mut self) {
        self.comparing = false;
        self.searching = true;
    }

    /// Query text changed: jump back to the top of the (re)filtered list.
    fn query_changed(&mut self) {
        self.cursor = 0;
        self.scroll_offset = 0;
        self.selected_key = None;
        self.rebuild();
        self.selected_key = self.rows.first().map(|r| r.key.clone());
    }

    pub fn clear_search(&mut self) {
        self.searching = false;
        if !self.query.is_empty() {
            self.query.clear();
            self.query_changed();
        }
    }

    pub fn search_backspace(&mut self) {
        if self.query.pop().is_some() {
            self.query_changed();
        }
    }

    /// Typed text while the search box is active (also handles paste / IME chunks).
    pub fn search_text(&mut self, t: &str) {
        let before = self.query.len();
        self.query.extend(t.chars().filter(|c| !c.is_control()));
        if self.query.len() != before {
            self.query_changed();
        }
    }

    pub fn handle_key_char(&mut self, ch: char) {
        self.status_msg.clear();
        if self.searching {
            match ch {
                '\r' | '\n' => self.searching = false,
                '\x1b' => self.clear_search(),
                '\x08' | '\x7f' => self.search_backspace(),
                c => self.search_text(&c.to_string()),
            }
            return;
        }
        let lower = ch.to_ascii_lowercase();

        if self.comparing {
            match lower {
                'v' | 'q' | '\x1b' | '\r' | '\n' => self.comparing = false,
                'p' => self.paused = !self.paused,
                _ => {}
            }
            return;
        }

        match lower {
            'q' => self.quit_requested = true,
            'a' => {
                self.by_app = !self.by_app;
                self.marks.clear();
                self.cursor = 0;
                self.scroll_offset = 0;
                self.rebuild();
            }
            '/' => self.start_search(),
            'u' => {
                self.show_gpu = !self.show_gpu;
                self.rebuild();
            }
            'd' => self.detail = !self.detail,
            'p' => self.paused = !self.paused,
            'v' => {
                if self.marks.len() == 2 {
                    self.comparing = true;
                } else {
                    self.status_msg = "Press Space on two apps first, then the comparison opens".to_string();
                }
            }
            ' ' => {
                if let Some(row) = self.rows.get(self.cursor).cloned() {
                    self.selected_key = Some(row.key.clone());
                    self.toggle_mark(row.key);
                }
            }
            'j' => self.move_cursor(1),
            'k' => self.move_cursor(-1),
            _ => {
                if let Some(col) = SortCol::from_key(lower) {
                    self.set_sort(col);
                }
            }
        }
    }
}

/// Names read best A-Z; every number column starts biggest-first.
fn default_asc(col: SortCol) -> bool {
    matches!(col, SortCol::Name)
}

fn sorted_rows(procs: &[ProcSample], by_app: bool, sort: SortCol, asc: bool) -> (Vec<Row>, Totals) {
    let (mut rows, totals) = build_rows(procs, by_app, sort);
    if asc != default_asc(sort) {
        rows.reverse();
    }
    (rows, totals)
}

pub fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    let mut root = col()
        .key("root")
        .w_full()
        .h_full()
        .padding(16.0)
        .gap(8.0)
        .fill(hx("#111318"))
        .on_key(|st: &mut AppState, key_ev: &KeyEvent, _tx: &mut Tx| {
            match &key_ev.key {
                Key::Down => st.move_cursor(1),
                Key::Up => st.move_cursor(-1),
                Key::PageDown => {
                    let step = st.page_size.max(1) as isize;
                    st.move_cursor(step);
                }
                Key::PageUp => {
                    let step = st.page_size.max(1) as isize;
                    st.move_cursor(-step);
                }
                Key::Home => {
                    st.cursor = 0;
                    st.selected_key = st.rows.first().map(|r| r.key.clone());
                    st.sync_cursor_and_scroll();
                }
                Key::End => {
                    if !st.rows.is_empty() {
                        st.cursor = st.rows.len() - 1;
                        st.selected_key = Some(st.rows[st.cursor].key.clone());
                        st.sync_cursor_and_scroll();
                    }
                }
                Key::Escape => {
                    if st.searching || !st.query.is_empty() {
                        st.clear_search();
                    } else if st.comparing {
                        st.comparing = false;
                    }
                }
                Key::Backspace => st.search_backspace(),
                Key::Command('f') => st.start_search(),
                Key::Enter => {
                    if st.searching {
                        st.searching = false;
                    } else if st.comparing {
                        st.comparing = false;
                    } else if st.marks.len() == 2 {
                        st.comparing = true;
                    }
                }
                Key::Text(t) => {
                    if st.searching {
                        st.search_text(t);
                    } else if let Some(c) = t.chars().next() {
                        st.handle_key_char(c);
                    }
                }
                _ => return false,
            }
            true
        })
        .on_wheel_handler(WheelHandler::new(|st: &mut AppState, ev: WheelEvent, _tx: &mut Tx| {
            let lines = (-ev.dy / 24.0).round() as isize;
            if lines != 0 {
                st.scroll_by(lines);
            }
            true
        }));

    // Top control strip
    let mut controls = row().key("controls").gap(6.0);
    controls = controls.child(
        el().key("btn-mode")
            .px(10.0).py(5.0)
            .radius(6.0)
            .fill(hx("#222632"))
            .child(
                text(if s.by_app {
                    "Mode: Apps [a]"
                } else {
                    "Mode: Procs [a]"
                })
                .color(hx("#f3f4f6")),
            )
            .on_press(|st: &mut AppState| st.handle_key_char('a')),
    );

    controls = controls
        .child(
            el().key("btn-detail")
                .px(10.0).py(5.0)
                .radius(6.0)
                .fill(hx("#222632"))
                .child(
                    text(if s.detail {
                        "Hide Extra [d]"
                    } else {
                        "Details [d]"
                    })
                    .color(hx("#f3f4f6")),
                )
                .on_press(|st: &mut AppState| st.handle_key_char('d')),
        )
        .child(
            el().key("btn-pause")
                .px(10.0).py(5.0)
                .radius(6.0)
                .fill(if s.paused {
                    hx("#7c4a12")
                } else {
                    hx("#222632")
                })
                .child(
                    text(if s.paused {
                        "Resume [p]"
                    } else {
                        "Pause [p]"
                    })
                    .color(hx("#f3f4f6")),
                )
                .on_press(|st: &mut AppState| st.handle_key_char('p')),
        );

    let search_label = if s.searching {
        format!("/ {}▏", s.query)
    } else if s.query.is_empty() {
        "Search [/]".to_string()
    } else {
        format!("Search: {} [Esc clears]", s.query)
    };
    controls = controls.child(
        el().key("btn-search")
            .w(260.0)
            .px(10.0).py(5.0)
            .radius(6.0)
            .fill(if s.searching { hx("#1d3557") } else { hx("#222632") })
            .child(text(search_label).color(hx("#f3f4f6")).truncate())
            .on_press(|st: &mut AppState| st.start_search()),
    );
    if !s.query.is_empty() {
        controls = controls.child(
            row().px(6.0).align_y(rune::Align::Center).child(
                text(format!("{} of {} match", s.rows.len(), s.all_rows.len())).color(hx("#9ca3af")),
            ),
        );
    }
    controls = controls.child(
        el().key("btn-gpu")
            .px(10.0).py(5.0)
            .radius(6.0)
            .fill(hx("#222632"))
            .child(text(if s.show_gpu { "Hide GPU [u]" } else { "GPU [u]" }).color(hx("#f3f4f6")))
            .on_press(|st: &mut AppState| st.handle_key_char('u')),
    );
    root = root.child(controls);

    // Summary block
    for (idx, line) in summary_lines(&s.totals).into_iter().enumerate() {
        root = root.child(
            text(line)
                .key(format!("sum-{idx}"))
                .color(if idx == 1 {
                    hx("#e5e7eb")
                } else {
                    hx("#9ca3af")
                }),
        );
    }

    // Comparison overlay / screen
    if s.comparing && s.marks.len() == 2 {
        let ra = s.all_rows.iter().find(|r| r.key == s.marks[0]);
        let rb = s.all_rows.iter().find(|r| r.key == s.marks[1]);
        let cmp_lines = match (ra, rb) {
            (Some(a), Some(b)) => compare_lines(a, b),
            _ => vec![
                "One of the two apps was closed, or you switched apps/processes view.".to_string(),
                "Press v or Esc to go back and mark again.".to_string(),
            ],
        };

        let mut cmp_box = col()
            .key("compare-view")
            .w_full()
            .padding(12.0)
            .gap(4.0)
            .radius(8.0)
            .fill(hx("#181c26"))
            .child(
                el().key("btn-back")
                    .px(10.0).py(5.0)
                    .radius(6.0)
                    .fill(hx("#374151"))
                    .child(text("<- Back to list [v/Esc]").color(hx("#ffffff")))
                    .on_press(|st: &mut AppState| {
                        st.comparing = false;
                    }),
            );

        for (i, line) in cmp_lines.into_iter().enumerate() {
            cmp_box = cmp_box.child(
                text(line)
                    .key(format!("cmp-{i}"))
                    .color(hx("#e5e7eb")),
            );
        }
        return root.child(cmp_box);
    }

    if s.show_gpu && !s.gpus.is_empty() {
        root = root.child(gpu_panel(s));
    }

    // Table: fixed-width cells so every column lines up; headers sort on click.
    struct Col {
        title: &'static str,
        width: f32,
        right: bool,
        sort: Option<SortCol>,
        detail_only: bool,
    }
    let cols = [
        Col { title: if s.by_app { "App" } else { "Process" }, width: 230.0, right: false, sort: Some(SortCol::Name), detail_only: false },
        Col { title: "Procs", width: 64.0, right: true, sort: None, detail_only: false },
        Col { title: "RAM", width: 92.0, right: true, sort: Some(SortCol::Pss), detail_only: false },
        Col { title: "Frees", width: 92.0, right: true, sort: Some(SortCol::Uss), detail_only: false },
        Col { title: "%RAM", width: 70.0, right: true, sort: Some(SortCol::Pss), detail_only: false },
        Col { title: "GPU", width: 92.0, right: true, sort: Some(SortCol::Gpu), detail_only: false },
        Col { title: "GPU%", width: 70.0, right: true, sort: Some(SortCol::GpuPct), detail_only: false },
        Col { title: "CPU", width: 70.0, right: true, sort: Some(SortCol::Cpu), detail_only: false },
        Col { title: "RSS", width: 92.0, right: true, sort: Some(SortCol::Rss), detail_only: true },
        Col { title: "Swap", width: 92.0, right: true, sort: Some(SortCol::Swap), detail_only: true },
        Col { title: "DMABUF", width: 92.0, right: true, sort: Some(SortCol::Dmab), detail_only: true },
    ];
    let cell = |width: f32, right: bool| {
        let c = row().w(width).px(6.0).align_y(rune::Align::Center);
        if right { c.justify_end() } else { c }
    };

    let mut header = row().key("table-header").w_full().px(8.0).py(6.0).fill(hx("#1f2433"));
    for (i, c) in cols.iter().enumerate() {
        if c.detail_only && !s.detail {
            continue;
        }
        let active = c.sort.is_some_and(|sc| sc == s.sort) && c.title != "%RAM";
        let arrow = if active { if s.sort_asc { " ▲" } else { " ▼" } } else { "" };
        let label = text(format!("{}{arrow}", c.title))
            .color(if active { hx("#93c5fd") } else { hx("#f9fafb") });
        let mut h = cell(c.width, c.right).key(format!("th-{i}")).radius(4.0).child(label);
        if let Some(sc) = c.sort {
            h = h.on_press(move |st: &mut AppState| st.set_sort(sc));
        }
        header = header.child(h);
    }
    header = header.child(row().w(110.0).px(6.0).child(text("Bar").color(hx("#f9fafb"))));
    root = root.child(header);
    if s.rows.is_empty() && !s.query.is_empty() {
        root = root.child(text(format!("No app or process matches \"{}\"", s.query)).key("no-match").color(hx("#9ca3af")));
    }

    // Visible scrolled slice
    let start = s.scroll_offset.min(s.rows.len());
    let end = start.saturating_add(s.page_size.max(1)).min(s.rows.len());

    for (rel_idx, r) in s.rows[start..end].iter().enumerate() {
        let abs_idx = start + rel_idx;
        let is_cursor = abs_idx == s.cursor;
        let mark_idx = s.marks.iter().position(|m| m == &r.key).map(|i| i + 1);
        let name = match mark_idx {
            Some(n) => format!("[{n}] {}", r.name),
            None => r.name.clone(),
        };

        let bar_color = if r.pct >= 10.0 {
            hx("#ef4444")
        } else if r.pct >= 3.0 {
            hx("#eab308")
        } else {
            hx("#22c55e")
        };
        let row_bg = if is_cursor {
            hx("#283044")
        } else if mark_idx.is_some() {
            hx("#1e332a")
        } else {
            hx("#141821")
        };
        let fg = hx("#e5e7eb");

        let values: [String; 11] = [
            name,
            r.n.to_string(),
            fmt_bytes(r.pss),
            fmt_bytes(r.uss),
            format!("{:.1}%", r.pct),
            fmt_bytes(r.gpu),
            if r.gpu_pct >= 0.05 { format!("{:.0}%", r.gpu_pct) } else { "-".to_string() },
            format!("{:.1}%", r.cpu),
            fmt_bytes(r.rss),
            fmt_bytes(r.swap),
            fmt_bytes(r.dmab),
        ];

        let mut line = row().w_full().px(8.0).py(4.0).radius(4.0).fill(row_bg)
            .key(format!("row-{abs_idx}-{}", r.key));
        for (i, c) in cols.iter().enumerate() {
            if c.detail_only && !s.detail {
                continue;
            }
            let mut t = text(values[i].clone()).color(fg);
            if i == 0 {
                t = t.truncate();
            }
            line = line.child(cell(c.width, c.right).child(t));
        }
        let fill_w = (r.pct as f32 / 100.0 * 100.0).clamp(2.0, 100.0);
        line = line.child(
            row().w(110.0).px(6.0).align_y(rune::Align::Center).child(
                el().w(100.0).h(8.0).radius(4.0).fill(hx("#2a3042")).child(
                    el().w(fill_w).h(8.0).radius(4.0).fill(bar_color),
                ),
            ),
        );

        let row_key = r.key.clone();
        root = root.child(line.on_press(move |st: &mut AppState| {
            st.cursor = abs_idx;
            st.selected_key = Some(row_key.clone());
            st.sync_cursor_and_scroll();
            st.toggle_mark(row_key.clone());
        }));
    }

    // Legend
    for (i, leg) in LEGEND.iter().enumerate() {
        root = root.child(
            text(*leg)
                .key(format!("legend-{i}"))
                .color(hx("#6b7280")),
        );
    }

    // Footer status bar
    let scroll_info = if s.rows.is_empty() {
        "0/0".to_string()
    } else {
        format!(
            "row {}/{} (offset {})",
            s.cursor + 1,
            s.rows.len(),
            s.scroll_offset
        )
    };

    let mut foot = if !s.status_msg.is_empty() {
        s.status_msg.clone()
    } else {
        format!(
            "/ search  Space: mark 2 to compare  click header or m/f/g/e/c/n to sort  a apps/procs  d details  u GPU  p pause  q quit  [{scroll_info}]"
        )
    };
    if s.paused {
        foot = format!("[PAUSED] {foot}");
    }
    if s.totals.lim > 0 {
        foot.push_str("   * = run with sudo");
    }

    root = root.child(text(foot).key("footer").color(hx("#9ca3af")));
    root
}

pub fn print_once(cli: &CliArgs) {
    let mut c = CollectorState::new();
    let _ = c.collect(!cli.no_gpu);
    std::thread::sleep(Duration::from_millis(500));
    let procs = c.collect(!cli.no_gpu);
    let mut procs = procs;
    let mut gpus = Vec::new();
    if !cli.no_gpu {
        let mut g = GpuCollector::new();
        if g.has_nvidia() {
            g.poll_nvidia_now();
        }
        g.apply_nv_procs(&mut procs);
        gpus = g.sample(&c.pdev_busy);
    }
    let (rows, tot) = build_rows(&procs, !cli.processes, SortCol::Pss);
    let rows = filter_rows(rows, &cli.search);

    for line in summary_lines(&tot) {
        println!("{line}");
    }
    for line in crate::gpu::text_lines(&gpus, tot.gpu) {
        println!("{line}");
    }
    println!();
    println!(
        "{:<28}{:>7}{:>10}{:>10}{:>7}{:>10}{:>7}{:>7}  Bar",
        if !cli.processes { "App" } else { "Process" },
        "Procs",
        "RAM",
        "Frees",
        "%RAM",
        "GPU",
        "GPU%",
        "CPU"
    );
    for r in rows.iter().take(cli.top) {
        println!(
            "{:<28}{:>7}{:>10}{:>10}{:>7}{:>10}{:>7}{:>7}  {}",
            r.name.chars().take(28).collect::<String>(),
            r.n,
            fmt_bytes(r.pss),
            fmt_bytes(r.uss),
            format!("{:.1}%", r.pct),
            fmt_bytes(r.gpu),
            format!("{:.0}%", r.gpu_pct),
            format!("{:.1}%", r.cpu),
            bar_str(r.pct, 10)
        );
    }
    println!();
    for leg in LEGEND {
        println!("{leg}");
    }
    if tot.lim > 0 {
        println!("* = limited info for some processes; run with sudo for exact numbers");
    }
}

pub fn print_vs(cli: &CliArgs, a_q: &str, b_q: &str) {
    let mut c = CollectorState::new();
    let _ = c.collect(!cli.no_gpu);
    std::thread::sleep(Duration::from_millis(500));
    let procs = c.collect(!cli.no_gpu);
    let (rows, _) = build_rows(&procs, true, SortCol::Pss);

    let ra = find_app(&rows, a_q);
    let rb = find_app(&rows, b_q);
    match (ra, rb) {
        (Some(a), Some(b)) if a.key != b.key => {
            for line in compare_lines(a, b) {
                println!("{line}");
            }
        }
        _ => {
            eprintln!(
                "Could not match two distinct open apps for '{}' and '{}'.",
                a_q, b_q
            );
            let sample_names: Vec<&str> = rows.iter().take(15).map(|r| r.key.as_str()).collect();
            eprintln!("Open apps: {}", sample_names.join(", "));
            std::process::exit(1);
        }
    }
}

fn placeholder_state() -> AppState {
    AppState::new(CliArgs::default())
}

pub fn build_app(cli: CliArgs, rune_args: Vec<String>) -> App<AppState> {
    let period = Duration::from_secs_f64(cli.interval);
    let initial = AppState::new(cli);
    let app = App::new(AppSpec::new("truemem", (1100.0, 700.0), placeholder_state, view))
        .args(rune_args)
        .init(move || initial);
    let handle = app.handle();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(period);
            handle.update_if(|s, _| s.tick());
        }
    });
    app
}
