#!/usr/bin/env python3
"""truemem - see how much RAM, GPU memory and CPU each app REALLY uses.

Works on any Linux (no systemd needed), only reads /proc, standard library only.

COMPARE TWO APPS (easiest):   sudo ./truemem --vs kwi konsole
  (names can be partial and any case; both apps must be open)

Live screen keys:
  Up/Down  move      Space  mark an app (mark TWO and the comparison opens)
  v        open the comparison again      Esc/v  back to the list
  m RAM  f Frees  g GPU  c CPU  n Name  = sort by that column
  a  apps <-> single processes     d  show/hide technical columns
  p  pause                         q  quit
Run with sudo to include every user's processes.
"""
import argparse, curses, locale, os, re, sys, time

PAGE = os.sysconf("SC_PAGE_SIZE")
CLK = os.sysconf("SC_CLK_TCK")
NCPU = os.cpu_count() or 1
ME = os.getpid()
INTERP = re.compile(r"^(python|perl|ruby|node|nodejs|java|bash|sh|dash|zsh|electron|wine(64)?)[\d.]*$")
UNITS = {"b": 1, "kb": 1024, "kib": 1024, "mib": 1 << 20, "gib": 1 << 30}
UTF = (locale.getpreferredencoding() or "").lower().startswith("utf")
FULL, EMPTY = ("█", "░") if UTF else ("#", ".")
BARW = 10

# ---------------------------------------------------------------- reading /proc
def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return None

def parse_kb(text):
    out = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        v = v.strip()
        if v.endswith("kB"):
            out[k] = int(v.split()[0]) * 1024
    return out

def kv_lines(text):
    d = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        d[k.strip()] = v.strip()
    return d

def to_bytes(v):
    m = re.match(r"(\d+)\s*([A-Za-z]*)", v)
    return int(m.group(1)) * UNITS.get(m.group(2).lower() or "b", 1) if m else 0

def app_name(pid, comm):
    try:
        exe = os.readlink(f"/proc/{pid}/exe")
        name = os.path.basename(exe.replace(" (deleted)", ""))
    except OSError:
        name = comm
    if INTERP.match(name):
        for a in (read(f"/proc/{pid}/cmdline") or "").split("\0")[1:]:
            if a and not a.startswith("-"):
                return os.path.basename(a)
    return name or comm

def scan_gpu(pid):
    """-> (gpu_bytes, {dmabuf_inode: size}); each GPU client counted once."""
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return 0, {}
    gpu, seen, dma = 0, set(), {}
    for fd in fds:
        try:
            tgt = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if tgt.startswith("/dev/dri/"):
            info = read(f"/proc/{pid}/fdinfo/{fd}")
            if not info:
                continue
            kv = kv_lines(info)
            cid = kv.get("drm-client-id")
            key = (kv.get("drm-driver"), kv.get("drm-pdev"), cid)
            if cid is None or key in seen:
                continue
            seen.add(key)
            tot = [to_bytes(v) for k, v in kv.items() if k.startswith("drm-total-") and "cpu" not in k]
            mem = [to_bytes(v) for k, v in kv.items() if k.startswith("drm-memory-") and "cpu" not in k]
            gpu += sum(tot) if tot else sum(mem)
        elif "dmabuf" in tgt:
            info = read(f"/proc/{pid}/fdinfo/{fd}")
            if info:
                kv = kv_lines(info)
                try:
                    dma[kv["ino"]] = int(kv["size"])
                except (KeyError, ValueError):
                    pass
    return gpu, dma

def scan(pid, want_gpu):
    b = f"/proc/{pid}/"
    st = read(b + "stat")
    if not st:
        return None
    rp = st.rfind(")")
    comm = st[st.find("(") + 1:rp]
    f = st[rp + 2:].split()
    if len(f) < 13:
        return None
    d = dict(pid=pid, comm=comm, ticks=int(f[11]) + int(f[12]), lim=0,
             rss=0, pss=0, uss=0, swap=0, gpu=0, dma={})
    sm = read(b + "smaps_rollup")
    if sm:
        v = parse_kb(sm)
        d["rss"], d["pss"] = v.get("Rss", 0), v.get("Pss", 0)
        d["uss"] = v.get("Private_Clean", 0) + v.get("Private_Dirty", 0)
        d["swap"] = v.get("SwapPss", v.get("Swap", 0))
    else:
        sr = read(b + "statm")
        if not sr:
            return None
        rss = int(sr.split()[1]) * PAGE
        if rss == 0:                      # kernel thread
            return None
        d["rss"], d["lim"] = rss, 1       # not root: PSS/USS unreadable
    d["name"] = app_name(pid, comm)
    if want_gpu:
        d["gpu"], d["dma"] = scan_gpu(pid)
    return d

def collect(prev, want_gpu):
    t = time.monotonic()
    out, ticks = [], {}
    for e in os.listdir("/proc"):
        if e.isdigit() and int(e) != ME:          # don't count ourselves
            d = scan(int(e), want_gpu)
            if d:
                out.append(d)
                ticks[d["pid"]] = d["ticks"]
    dt = t - prev[0] if prev else 0
    for d in out:
        o = prev[1].get(d["pid"]) if prev else None
        # CPU as % of the WHOLE computer (not of one core)
        d["cpu"] = (d["ticks"] - o) / CLK / dt * 100 / NCPU if o is not None and dt > 0 else 0.0
    return out, (t, ticks)

# ---------------------------------------------------------------- organising
def meminfo():
    m = parse_kb(read("/proc/meminfo") or "")
    return m.get("MemTotal", 1), m.get("MemAvailable", 0)

def build(procs, by_app, sort):
    mt, _ = meminfo()
    g = {}
    for p in procs:
        key = p["name"] if by_app else f"{p['name']} ({p['pid']})"
        r = g.setdefault(key, dict(name=key, key=key, n=0, rss=0, pss=0, uss=0, swap=0,
                                   gpu=0, cpu=0.0, lim=0, dma={}))
        r["n"] += 1
        for k in ("rss", "pss", "uss", "swap", "gpu", "cpu", "lim"):
            r[k] += p[k]
        r["dma"].update(p["dma"])
    rows = list(g.values())
    for r in rows:
        r["dmab"] = sum(r["dma"].values())
        r["pct"] = r["pss"] / mt * 100
        if r["lim"]:
            r["name"] += " *"
    rows.sort(key=(lambda r: r["name"].lower()) if sort == "name" else (lambda r: -r[sort]))
    allma = {}
    for p in procs:
        allma.update(p["dma"])
    tot = dict(pss=sum(p["pss"] for p in procs), rss=sum(p["rss"] for p in procs),
               gpu=sum(p["gpu"] for p in procs), dma=sum(allma.values()),
               lim=sum(p["lim"] for p in procs))
    return rows, tot

# ---------------------------------------------------------------- formatting
def fmt(b):
    if b >= 1 << 30:
        return f"{b / (1 << 30):.2f} GB"
    if b >= 1 << 20:
        return f"{b / (1 << 20):.0f} MB"
    return f"{b / 1024:.0f} KB" if b else "-"

SORTS = {"m": "pss", "f": "uss", "g": "gpu", "c": "cpu", "n": "name",
         "r": "rss", "s": "swap", "x": "dmab"}
SIMPLE = [("Procs", "n", 7), ("RAM", "pss", 10), ("Frees", "uss", 10),
          ("%RAM", "pct", 7), ("GPU", "gpu", 10), ("CPU", "cpu", 7)]
EXTRA = [("RSS", "rss", 10), ("Swap", "swap", 10), ("DMABUF", "dmab", 10)]

def cell(k, v):
    if k == "n":
        return str(v)
    if k in ("cpu", "pct"):
        return f"{v:.1f}%"
    return fmt(v)

def bar(pct):
    n = min(BARW, max(1 if pct >= 0.3 else 0, round(pct / 25 * BARW)))   # full bar = 25% of RAM
    return FULL * n + EMPTY * (BARW - n)

def row_text(r, cols, namew):
    return r["name"][:namew].ljust(namew) + "".join(cell(k, r[k]).rjust(w) for _, k, w in cols)

def summary(tot):
    mt, ma = meminfo()
    used = mt - ma
    lines = [f"Computer memory: {fmt(used)} used of {fmt(mt)} ({used / mt * 100:.0f}%)   "
             f"{fmt(ma)} still available",
             f"All apps really use {fmt(tot['pss'])}  (htop/btop would add up to "
             f"{fmt(tot['rss'])} - too high, it counts shared parts many times)"]
    if tot["gpu"]:
        lines.append(f"Graphics memory in use: {fmt(tot['gpu'])}  "
                     "(on built-in graphics this is part of your RAM, not extra)")
    return lines

LEGEND = ["RAM = this app's fair share of memory   Frees = memory you get back when you close it",
          "GPU = graphics memory   CPU = % of the whole computer   %RAM = share of total RAM"]

# ---------------------------------------------------------------- compare two apps
CMP = [("RAM (fair share)", "pss"), ("Frees on close", "uss"), ("Graphics memory", "gpu"),
       ("CPU", "cpu"), ("Processes", "n"), ("htop would show", "rss")]

def find_app(rows, q):
    """Match an app by name: exact, then starts-with, then contains (biggest wins)."""
    q = q.lower()
    for test in (lambda k: k == q, lambda k: k.startswith(q), lambda k: q in k):
        m = [r for r in rows if test(r["key"].lower())]
        if m:
            return max(m, key=lambda r: r["pss"])
    return None

def diff_text(k, x, y):
    d = x - y
    if k == "cpu":
        return "same" if abs(d) < 0.05 else f"{d:+.1f}%"
    if k == "n":
        return "same" if d == 0 else f"{d:+d}"
    if d == 0:
        return "same"
    return ("+" if d > 0 else "-") + fmt(abs(d))

def verdicts(ra, rb):
    out = []
    for k, said in (("pss", "uses {r} RAM"), ("uss", "frees {r} memory when closed")):
        x, y = ra[k], rb[k]
        hi, lo = (ra, rb) if x >= y else (rb, ra)
        h, l = hi[k], lo[k]
        if h == 0:
            continue
        if l and h / l < 1.1:
            if k == "pss":
                out.append(f"{ra['key']} and {rb['key']} use about the same RAM.")
            continue
        ratio = f"{h / l:.1f}x as much" if l else "much more"
        out.append(f"{hi['key']} {said.format(r=ratio)} than {lo['key']} (+{fmt(h - l)}).")
    return out or ["Not enough data to compare (try running with sudo)."]

def compare_lines(ra, rb):
    A, B = ra["key"][:14], rb["key"][:14]
    L = [f"{ra['key']}  vs  {rb['key']}", ""]
    L += verdicts(ra, rb)
    L.append("")
    L.append("".ljust(18) + A.rjust(15) + B.rjust(15) + "Difference".rjust(14))
    for label, k in CMP:
        x, y = ra[k], rb[k]
        L.append(label.ljust(18) + cell(k, x).rjust(15) + cell(k, y).rjust(15)
                 + diff_text(k, x, y).rjust(14))
    L.append("(Difference: + means the first app is higher)")
    L.append("")
    mx = max(ra["pss"], rb["pss"], 1)
    for r, n in ((ra, A), (rb, B)):
        k = round(r["pss"] / mx * 30)
        L.append(n.ljust(15) + FULL * k + EMPTY * (30 - k) + " " + fmt(r["pss"]))
    L.append("")
    L.append("'htop would show' is what htop/btop report; compare RAM and Frees instead.")
    if ra["lim"] or rb["lim"]:
        L.append("Limited info for one app: run with sudo for exact numbers.")
    return L

# ---------------------------------------------------------------- screens
def color_for(pct):
    if not curses.has_colors():
        return 0
    return curses.color_pair(3 if pct >= 10 else 2 if pct >= 3 else 1)

def run_tui(s, a):
    locale.setlocale(locale.LC_ALL, "")
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
    s.timeout(200)
    by_app, sort, off, detail, paused = not a.processes, "pss", 0, False, False
    cur, cur_key, marks, msg, comparing = 0, None, [], "", False
    prev, procs, last, dirty = None, [], 0, True
    rows, tot = [], dict(pss=0, rss=0, gpu=0, dma=0, lim=0)
    view = 1
    while True:
        if not paused and time.monotonic() - last >= a.interval:
            procs, prev = collect(prev, not a.no_gpu)
            last, dirty = time.monotonic(), True
        if dirty:
            rows, tot = build(procs, by_app, sort)
            keys = [r["key"] for r in rows]
            cur = keys.index(cur_key) if cur_key in keys else max(0, min(cur, len(rows) - 1))
            cur_key = keys[cur] if keys else None
            dirty = False
        h, w = s.getmaxyx()
        s.erase()
        if comparing:
            by_key = {r["key"]: r for r in rows}
            ra, rb = by_key.get(marks[0]), by_key.get(marks[1])
            if ra and rb:
                lines = compare_lines(ra, rb)
            else:
                lines = ["One of the two apps was closed, or you switched apps/processes view.",
                         "Press v or Esc to go back and mark again."]
            for i, t in enumerate(lines[:h - 2]):
                s.addnstr(i, 0, t, w - 1, curses.A_BOLD if i == 0 else 0)
            s.addnstr(h - 1, 0, "v / Esc back to list   p pause   (numbers update live)",
                      w - 1, curses.A_BOLD)
        else:
            cols = SIMPLE + (EXTRA if detail else [])
            namew = max(12, w - sum(c[2] for c in cols) - BARW - 4)
            lines = summary(tot)
            for i, t in enumerate(lines):
                s.addnstr(i, 0, t, w - 1, curses.A_BOLD if i == 1 else 0)
            top = len(lines)
            hdr = "  " + ("App" if by_app else "Process").ljust(namew) + "".join(
                n.rjust(wd) for n, _, wd in cols) + " " + "Bar".ljust(BARW)
            s.addnstr(top, 0, hdr.ljust(w - 1), w - 1, curses.A_REVERSE)
            view = max(1, h - top - 3)
            if cur < off:
                off = cur
            if cur >= off + view:
                off = cur - view + 1
            off = max(0, off)
            for i, r in enumerate(rows[off:off + view]):
                y = top + 1 + i
                tag = str(marks.index(r["key"]) + 1) + " " if r["key"] in marks else "  "
                txt = tag + row_text(r, cols, namew)
                s.addnstr(y, 0, txt, w - 1, curses.A_STANDOUT if off + i == cur else 0)
                if len(txt) + 1 < w - 1:
                    s.addnstr(y, len(txt) + 1, bar(r["pct"]), w - len(txt) - 2, color_for(r["pct"]))
            for i, t in enumerate(LEGEND):
                s.addnstr(h - 3 + i, 0, t, w - 1, curses.A_DIM)
            foot = msg or "Space: mark 2 apps to compare  m/f/g/c/n sort  a apps/procs  d details  p pause  q quit"
            if paused:
                foot = "[PAUSED] " + foot
            if tot["lim"] and not msg:
                foot += "   * = run with sudo"
            s.addnstr(h - 1, 0, foot, w - 1, curses.A_BOLD)
        s.refresh()
        ch = s.getch()
        if ch == -1:
            continue
        dirty, msg = True, ""
        c = chr(ch) if 0 <= ch < 256 else ""
        if comparing:
            if c in ("v", "q") or ch in (27, 10, 13):
                comparing = False
            elif c == "p":
                paused = not paused
            continue
        if c == "q":
            return
        elif c == "a":
            by_app = not by_app
            marks = []
        elif c == "d":
            detail = not detail
        elif c == "p":
            paused = not paused
        elif c == "v":
            if len(marks) == 2:
                comparing = True
            else:
                msg = "Press Space on two apps first, then the comparison opens"
        elif c == " " and rows:
            k = rows[cur]["key"]
            if k in marks:
                marks.remove(k)
            else:
                marks.append(k)
                if len(marks) > 2:
                    marks.pop(0)
            if len(marks) == 2:
                comparing = True
            else:
                msg = "Marked 1 - move to another app and press Space"
        elif c in SORTS:
            sort = SORTS[c]
        elif ch == curses.KEY_DOWN and rows:
            cur = min(len(rows) - 1, cur + 1)
        elif ch == curses.KEY_UP and rows:
            cur = max(0, cur - 1)
        elif ch == curses.KEY_NPAGE and rows:
            cur = min(len(rows) - 1, cur + view)
        elif ch == curses.KEY_PPAGE and rows:
            cur = max(0, cur - view)
        elif ch == curses.KEY_HOME:
            cur = 0
        cur_key = rows[cur]["key"] if rows else None

def sample(a):
    procs, prev = collect(None, not a.no_gpu)
    time.sleep(0.5)
    procs, prev = collect(prev, not a.no_gpu)
    return procs

def run_once(a):
    procs = sample(a)
    rows, tot = build(procs, not a.processes, "pss")
    cols = SIMPLE + (EXTRA if a.details else [])
    print("\n".join(summary(tot)), end="\n\n")
    namew = 28
    print(("App" if not a.processes else "Process").ljust(namew) +
          "".join(n.rjust(w) for n, _, w in cols) + "  Bar")
    for r in rows[:a.top]:
        print(row_text(r, cols, namew) + "  " + bar(r["pct"]))
    print("\n" + "\n".join(LEGEND))
    if tot["lim"]:
        print("* = limited info for some processes; run with sudo for exact numbers")

def run_vs(a):
    rows, _ = build(sample(a), True, "pss")
    found = [find_app(rows, q) for q in a.vs]
    missing = [q for q, r in zip(a.vs, found) if r is None]
    if missing or found[0] is found[1]:
        print("Could not find: " + ", ".join(missing) if missing
              else "Both names match the same app; use two different names.")
        print("Open apps: " + ", ".join(r["key"] for r in rows[:15]))
        sys.exit(1)
    print("\n".join(compare_lines(found[0], found[1])))

def main():
    ap = argparse.ArgumentParser(description="See how much RAM/GPU/CPU each app really uses")
    ap.add_argument("--vs", nargs=2, metavar=("APP1", "APP2"),
                    help="compare two open apps, e.g. --vs kwi konsole")
    ap.add_argument("-i", "--interval", type=float, default=2.0, help="refresh seconds (default 2)")
    ap.add_argument("-p", "--processes", action="store_true", help="one row per process, not per app")
    ap.add_argument("-d", "--details", action="store_true", help="with --once: show technical columns")
    ap.add_argument("--no-gpu", action="store_true", help="skip GPU scan (lighter)")
    ap.add_argument("--once", action="store_true", help="print one table and exit")
    ap.add_argument("--top", type=int, default=20, help="rows to print with --once")
    a = ap.parse_args()
    if a.vs:
        run_vs(a)
    elif a.once:
        run_once(a)
    else:
        curses.wrapper(run_tui, a)

if __name__ == "__main__":
    main()
