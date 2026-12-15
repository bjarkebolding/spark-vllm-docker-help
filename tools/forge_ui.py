"""Terminal UI for qwen4-nvfp4-from-bf16.py."""
import os, re, sys, time

PHASES = ["LINK", "SCAN", "FORGE", "SEAL"]
LAYERS = 40
MATRICES = 256 * 3

BANNER = r"""
 ███╗   ██╗██╗   ██╗███████╗██████╗ ██╗  ██╗    ███████╗ ██████╗ ██████╗  ██████╗ ███████╗
 ████╗  ██║██║   ██║██╔════╝██╔══██╗██║  ██║    ██╔════╝██╔═══██╗██╔══██╗██╔════╝ ██╔════╝
 ██╔██╗ ██║██║   ██║█████╗  ██████╔╝███████║    █████╗  ██║   ██║██████╔╝██║  ███╗█████╗
 ██║╚██╗██║╚██╗ ██╔╝██╔══╝  ██╔═══╝ ╚════██║    ██╔══╝  ██║   ██║██╔══██╗██║   ██║██╔══╝
 ██║ ╚████║ ╚████╔╝ ██║     ██║          ██║    ██║     ╚██████╔╝██║  ██║╚██████╔╝███████╗
 ╚═╝  ╚═══╝  ╚═══╝  ╚═╝     ╚═╝          ╚═╝    ╚═╝      ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝"""
MEDIUM = """\
█▄ █ █ █ █▀▀ █▀█ █ █   █▀▀ █▀█ █▀█ █▀▀ █▀▀
█ ▀█ ▀▄▀ █▀  █▀▀ ▀▀█   █▀  █▄█ █▀▄ █▄█ ██▄"""
SMALL = "▓▒░ NVFP4 // FORGE ░▒▓"
ABOUT = "Turns BF16 fine-tunes and abliterations of Qwen4-35B-A3B into fast NVFP4 models for DGX Spark"
ABOUT_SHORT = "BF16 Qwen4-35B-A3B fine-tunes ──▶ fast NVFP4 for DGX Spark"
SPARK = "▁▂▃▄▅▆▇█"
NEON = ["#ff2bd6", "#d23cff", "#a14dff", "#6f5cff", "#3d7bff", "#00e5ff"]


def layer_of(prefix):
    m = re.search(r"layers\.(\d+)\.", prefix + ".")
    return int(m.group(1)) if m else None


def host(text):
    text = str(text)
    for pair in filter(None, os.environ.get("FORGE_PATHS", "").split(";")):
        inner, _, outer = pair.partition("=")
        text = re.sub(re.escape(inner) + r"(?=/|\b|$)", outer, text)
    return text


LOG_PATH = None
_log = None


def open_log(path):
    global LOG_PATH, _log
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _log = open(path, "a", buffering=1)
        LOG_PATH = path
        latest = os.path.join(os.path.dirname(path), "latest.log")
        if os.path.islink(latest) or not os.path.exists(latest):
            if os.path.islink(latest):
                os.remove(latest)
            os.symlink(os.path.basename(path), latest)
    except OSError as e:
        print(f"warning: cannot write log {path}: {e}", file=sys.stderr)


def record(msg):
    if _log:
        for line in str(msg).splitlines() or [""]:
            _log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {host(line)}\n")


def _console():
    try:
        from rich.console import Console
        return Console(stderr=True) if sys.stderr.isatty() else None
    except ImportError:
        return None


def link(msg):
    msg = host(msg)
    record(f"LINK {msg}")
    c = _console()
    if c:
        c.print(f"[bold #ff2bd6]LINK[/] [#5a5a80]▸[/] [#c8c8ff]{msg}[/]")
    else:
        print(f"LINK > {msg}", file=sys.stderr, flush=True)


def fail(msg, hint=""):
    msg, hint = host(msg), host(hint)
    record(f"ERROR {msg}" + (f" | hint: {hint}" if hint else ""))
    if LOG_PATH:
        hint = (hint + "\n" if hint else "") + f"log: {host(LOG_PATH)}"
    c = _console()
    if c:
        from rich.panel import Panel
        from rich.text import Text
        t = Text()
        t.append("✖ ", style="bold #ff3355")
        t.append(msg, style="bold #ffd0d8")
        if hint:
            t.append("\n→ ", style="bold #00e5ff")
            t.append(hint, style="#c8c8ff")
        c.print(Panel(t, title="[bold #ff3355]FLATLINE", border_style="#ff3355"))
    else:
        print(f"error: {msg}" + (f"\n  hint: {hint}" if hint else ""), file=sys.stderr, flush=True)


class State:
    def __init__(self, source, out):
        self.source, self.out = host(source), host(out)
        self.phase = 0
        self.t0 = time.time()
        self.log = []
        self.scan = (0, 1)
        self.worst = 0.0
        self.shard = (0, 1, "")
        self.tensor = (0, 1)
        self.experts_done = 0
        self.experts_total = LAYERS * MATRICES
        self.layer_req = [0] * LAYERS
        self.layer_seen = [0] * LAYERS
        self.stats = {}
        self.bytes = 0
        self.current = ""
        self.failed = False
        self.active = None
        self.rates = []
        self._sample = (time.time(), 0)


class Plain:

    def __init__(self, source, out):
        self.s = State(source, out)
        self._last = 0

    def __enter__(self):
        print(f"{SMALL}\n{ABOUT}")
        print(f"source {self.s.source}\nout    {self.s.out}")
        return self

    def __exit__(self, *exc):
        return False

    def phase(self, i):
        self.s.phase = i
        record(f"PHASE {PHASES[i]}")
        print(f"== {PHASES[i]}")

    def log(self, msg, style=""):
        record(msg)
        print(f"[{time.time() - self.s.t0:7.1f}s] {host(msg)}", flush=True)

    def scan(self, i, n, err, layer=None):
        self.s.worst = max(self.s.worst, err)

    def shard(self, n, total, name, keys):
        if n > 1:
            record(f"STATS {self.s.stats} written {human(self.s.bytes)}")
        self.s.shard, self.s.tensor = (n, total, name), (0, keys)

    def tensor(self, name, nbytes):
        self.s.bytes += nbytes

    def expert(self, prefix, requant):
        s = self.s
        s.experts_done += 1
        if time.time() - self._last > 5:
            self._last = time.time()
            print(f"  experts {s.experts_done}/{s.experts_total}  {s.stats}", flush=True)

    def stat(self, key):
        self.s.stats[key] = self.s.stats.get(key, 0) + 1

    def done(self, out, recipe, recipe_rel):
        out, recipe = host(out), recipe and host(recipe)
        record(f"STATS {self.s.stats} written {human(self.s.bytes)}")
        record(f"DONE {out} recipe {recipe}")
        print(f"model:  {out}")
        if recipe:
            print(f"recipe: {recipe}\nrun:    ./run-recipe.sh {recipe_rel} --solo")
            print(f"lean:   ./run-recipe.sh {recipe_rel[:-5]}-lean.yaml --solo")
        else:
            print("recipe: not written (--no-recipe or output outside the HF cache)")
        if LOG_PATH:
            print(f"log:    {host(LOG_PATH)}")


try:
    from rich.align import Align
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text
    from rich import box
    HAVE_RICH = True
except ImportError:
    HAVE_RICH = False


def gradient(text, colors=NEON):
    t = Text()
    lines = text.split("\n")
    w = max(len(l) for l in lines) or 1
    for li, line in enumerate(lines):
        for i, ch in enumerate(line):
            t.append(ch, style=f"bold {colors[min(len(colors) - 1, i * len(colors) // w)]}")
        if li < len(lines) - 1:
            t.append("\n")
    return t


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}"
        n /= 1024


def clock(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


class Fancy(Plain):

    def __init__(self, source, out):
        super().__init__(source, out)
        self.console = Console()
        self.engine = "CUDA" if _cuda() else "CPU"
        self.live = Live(get_renderable=self.frame, console=self.console, refresh_per_second=8,
                         transient=True, screen=True, redirect_stdout=False, redirect_stderr=False)

    def __enter__(self):
        self.live.__enter__()
        return self

    def logo(self, w, h):
        sub = Text(f"BF16 ──▶ NVFP4 · RadixArk layout · Qwen4-35B-A3B · jacked into {self.engine}",
                   style="#7a7aa0", no_wrap=True, overflow="ellipsis")
        about = Text(ABOUT if w >= len(ABOUT) + 2 else ABOUT_SHORT, style="bold #ffe066",
                     no_wrap=True, overflow="ellipsis")
        if w >= 92 and h >= 39:
            return [gradient(BANNER.strip("\n")), about, sub]
        if w >= 48 and h >= 24:
            return [gradient(MEDIUM), about]
        return []

    def frame(self):
        w, h = self.console.size
        top = self.logo(w, h)
        used = sum(len(t.plain.splitlines()) for t in top)
        return Group(*[Align.center(t) for t in top], self.render(h - used))

    def __exit__(self, *exc):
        if exc[0] is not None:
            self.s.failed = True
        self.live.__exit__(*exc)
        for t in self.logo(self.console.size.width, 99):
            self.console.print(Align.center(t))
        self.console.print(self.render(max(self.console.size.height, 30)))
        if self.s.phase == 3 and not self.s.failed and getattr(self, "_done", None):
            out, recipe, rel = self._done
            t = Text()
            t.append("model  ", style="#5a5a80")
            t.append(out + "\n", style="#c8c8ff")
            if recipe:
                t.append("recipe ", style="#5a5a80")
                t.append(recipe + "\n", style="bold #ffe066")
                t.append("run    ", style="#5a5a80")
                t.append(f"./run-recipe.sh {rel} --solo\n", style="bold #ff2bd6")
                t.append("lean   ", style="#5a5a80")
                t.append(f"./run-recipe.sh {rel[:-5]}-lean.yaml --solo", style="bold #ff2bd6")
                t.append("\n       (from the spark-vllm-docker folder)", style="#5a5a80")
            else:
                t.append("recipe ", style="#5a5a80")
                t.append("not written (--no-recipe or output outside the HF cache)", style="#ffe066")
            if LOG_PATH:
                t.append("\nlog    ", style="#5a5a80")
                t.append(host(LOG_PATH), style="#c8c8ff")
            self.console.print(Panel(t, title="[bold #00ff9c]JACKED OUT", border_style="#00ff9c"))
        return False

    def done(self, out, recipe, recipe_rel):
        record(f"STATS {self.s.stats} written {human(self.s.bytes)}")
        record(f"DONE {host(out)} recipe {recipe and host(recipe)}")
        self._done = (host(out), recipe and host(recipe), recipe_rel)
        self.log("forge complete", "bold #00ff9c")

    def phase(self, i):
        self.s.phase = i
        self.log(f"phase {PHASES[i]} engaged", "bold #00ff9c")

    def log(self, msg, style="#c8c8ff"):
        record(msg)
        self.s.log.append((time.time() - self.s.t0, host(msg), style))
        del self.s.log[:-30]

    def scan(self, i, n, err, layer=None):
        self.s.scan = (i, n)
        self.s.worst = max(self.s.worst, err)
        self.s.active = layer if i < n else None

    def expert(self, prefix, requant):
        s = self.s
        s.experts_done += 1
        l = layer_of(prefix)
        if l is not None and l < LAYERS:
            s.layer_seen[l] += 1
            s.layer_req[l] += requant
            s.active = l if s.layer_seen[l] < MATRICES else None
        s.current = f"{prefix.replace('model.language_model.', '')}"

    def tensor(self, name, nbytes):
        self.s.bytes += nbytes
        n, total = self.s.tensor
        self.s.tensor = (n + 1, total)


    def render(self, h=None):
        w, size_h = self.console.size
        h = h or size_h
        if w < 56 or h < 12:
            return self.tiny(h)
        if w < 72 or h < 20:
            return self.minimal(h)
        full = h >= 30
        top = Table.grid(expand=True)
        top.add_column(ratio=3)
        top.add_column(ratio=2)
        top.add_row(self.phases(), Align.right(Text(f"⏱ {clock(time.time() - self.s.t0)}", style="bold #00e5ff")))
        body = Table.grid(expand=True, padding=(0, 1))
        body.add_column(ratio=3)
        body.add_column(ratio=2)
        body.add_row(self.progress(full), self.grid(full))
        rows = max(2, min(12, h - (22 if full else 15)))
        parts = [top] + ([Text("")] if full else []) + [body, self.stats_row(full), self.ticker(rows)]
        return Panel(Group(*parts), title=self.title(),
                     subtitle=Text(self.s.out, style="#5a5a80", overflow="ellipsis", no_wrap=True),
                     border_style="#d23cff", box=box.HEAVY)

    def minimal(self, h):
        s = self.s
        parts = [self.phases()] + self.bars()
        parts.append(self.line("now ", s.current or "—", "#ffe066"))
        parts.append(self.stats_line())
        for ts, msg, style in s.log[-max(0, h - 11):]:
            parts.append(self.line(clock(ts) + " ", msg, style))
        return Panel(Group(*parts), title=self.title(), border_style="#d23cff", box=box.HEAVY)

    def tiny(self, h):
        s = self.s
        el = time.time() - s.t0
        rate = s.experts_done / max(el, 1e-6)
        eta = (s.experts_total - s.experts_done) / rate if rate and s.phase == 2 else 0
        pct = s.experts_done / s.experts_total * 100
        parts = [self.phases(),
                 self.line("experts ", f"{pct:5.1f}% {s.experts_done}/{s.experts_total}"
                           + (f" ETA {clock(eta)}" if eta else ""), "#3d7bff"),
                 self.line("shard   ", f"{s.shard[0]}/{s.shard[1]}", "#ff2bd6"),
                 self.stats_line()]
        for ts, msg, style in s.log[-max(0, h - 5):]:
            parts.append(self.line(clock(ts) + " ", msg, style))
        return Group(*parts[:max(1, h - 1)])

    def title(self):
        t = Text(SMALL + " ", style="bold #ff2bd6")
        return t

    @staticmethod
    def line(label, msg, style):
        t = Text(no_wrap=True, overflow="ellipsis")
        t.append(label, style="#5a5a80")
        t.append(msg, style=style)
        return t

    def phases(self):
        t = Text(no_wrap=True, overflow="ellipsis")
        for i, name in enumerate(PHASES):
            if i == self.s.phase and self.s.failed:
                t.append(f" ✖ {name} ", style="bold white on #ff3355")
            elif i < self.s.phase:
                t.append(f" ✔ {name} ", style="bold #00ff9c")
            elif i == self.s.phase:
                blink = "▶" if int(time.time() * 3) % 2 else "▷"
                t.append(f" {blink} {name} ", style="bold black on #ff2bd6")
            else:
                t.append(f" · {name} ", style="#4a4a70")
            if i < len(PHASES) - 1:
                t.append("─", style="#4a4a70")
        return t

    def bar(self, label, done, total, color, extra=""):
        row = Table.grid(expand=True)
        row.add_column(width=9, no_wrap=True)
        row.add_column(ratio=1)
        row.add_column(width=20, justify="right", no_wrap=True)
        pct = done / total if total else 0
        row.add_row(Text(label, style=f"bold {color}"),
                    ProgressBar(total=max(total, 1), completed=done, complete_style=color,
                                finished_style="#00ff9c", style="#2a2a44"),
                    Text(f"{pct * 100:5.1f}% {extra}", style=color, overflow="ellipsis"))
        return row

    def bars(self):
        s = self.s
        el = time.time() - s.t0
        n, total, name = s.shard
        rate = s.experts_done / max(el, 1e-6)
        eta = (s.experts_total - s.experts_done) / rate if rate and s.phase == 2 else 0
        return [self.bar("ICE SCAN", *s.scan, "#00e5ff", f"err {s.worst:.3f}"),
                self.bar("SHARDS", max(n - 1, 0) + (s.tensor[0] / max(s.tensor[1], 1)), total,
                         "#ff2bd6", f"{n}/{total}"),
                self.bar("TENSORS", *s.tensor, "#a14dff", f"{s.tensor[0]}/{s.tensor[1]}"),
                self.bar("EXPERTS", s.experts_done, s.experts_total, "#3d7bff",
                         f"ETA {clock(eta)}" if eta else "")]

    def progress(self, full):
        s = self.s
        now = time.time()
        t_last, d_last = s._sample
        if now - t_last >= 0.5:
            s.rates.append((s.experts_done - d_last) / (now - t_last))
            del s.rates[:-24]
            s._sample = (now, s.experts_done)
        rows = self.bars()
        name = (s.shard[2] or "—").replace(".safetensors", "")
        if full:
            rows.append(self.line("◢ shard ", name, "#c8c8ff"))
        rows.append(self.line("◢ now   ", s.current or "—", "#ffe066"))
        if full:
            top = max(s.rates or [0]) or 1
            spark = "".join(SPARK[min(7, int(r / top * 7.99))] for r in s.rates) or "—"
            rows.append(self.line("◢ flux  ", f"{spark} {s.rates[-1] if s.rates else 0:.0f}/s", "#00e5ff"))
        return Panel(Group(*rows), title="[bold #00e5ff]UPLINK", border_style="#3d7bff", box=box.ROUNDED)

    def grid(self, full):
        s = self.s
        cells = {"kept": ("○", "#00e5ff"), "req": ("●", "#ff2bd6"), "mix": ("◐", "#ffe066"),
                 "now": ("◉", "bold #ffffff on #8a1a8a"), "todo": ("·", "#4a4a7a")}
        count = dict.fromkeys(cells, 0)
        rows = []
        if full:
            head = Text("    ", style="#7a7aa0", no_wrap=True)
            for c in range(10):
                head.append(f"{c} ", style="#7a7aa0")
            rows.append(head)
        for r in range(LAYERS // 10):
            t = Text(f" {r}x ", style="#7a7aa0", no_wrap=True)
            for l in range(r * 10, r * 10 + 10):
                seen, req = s.layer_seen[l], s.layer_req[l]
                st = ("now" if l == s.active else "todo" if not seen else
                      "kept" if req == 0 else "req" if req >= seen else "mix")
                count[st] += 1
                g, style = cells[st]
                t.append(g, style=style)
                t.append(" ")
            rows.append(t)
        if s.active is not None:
            frac = s.layer_seen[s.active] / MATRICES
            bar = Text(f" L{s.active:02d} ", style="bold #ffe066", no_wrap=True)
            n = 12 if full else 8
            bar.append("━" * round(frac * n), style="#ff2bd6")
            bar.append("━" * (n - round(frac * n)), style="#2c2a5a")
            bar.append(f" {frac:4.0%}", style="#ffe066")
            rows.append(bar)
        summary = Text(no_wrap=True, overflow="ellipsis")
        for key, label in (("req", "rebuilt"), ("mix", "mixed"), ("kept", "kept"), ("todo", "left")):
            if count[key] or key in ("req", "kept"):
                g, style = cells[key]
                summary.append(f" {g} ", style=style)
                summary.append(f"{label} {count[key]}", style="#c8c8e8")
        rows.append(summary)
        return Panel(Group(*rows), title="[bold #ff2bd6]LAYERS", border_style="#ff2bd6", box=box.ROUNDED)

    COLS = [("REQUANT", "experts requantized", "#ff2bd6"), ("KEPT", "experts kept", "#00e5ff"),
            ("BF16 Δ", "bf16 changed", "#ffe066"), ("BF16 =", "bf16 same", "#7a7aa0"),
            ("N-GRAM Δ", "n-gram shards changed", "#a14dff")]

    def stats_row(self, full):
        if not full:
            return self.stats_line()
        tab = Table(box=box.SIMPLE_HEAD, expand=True, header_style="bold #7a7aa0", show_edge=False)
        for h, _, c in self.COLS:
            tab.add_column(h, justify="center", style=f"bold {c}", no_wrap=True)
        tab.add_column("WRITTEN", justify="center", style="bold #00ff9c", no_wrap=True)
        tab.add_row(*[str(self.s.stats.get(k, 0)) for _, k, _ in self.COLS], human(self.s.bytes))
        return tab

    def stats_line(self):
        t = Text(no_wrap=True, overflow="ellipsis")
        for h, k, c in self.COLS:
            t.append(f" {h} ", style="#7a7aa0")
            t.append(str(self.s.stats.get(k, 0)), style=f"bold {c}")
        t.append(" WRITTEN ", style="#7a7aa0")
        t.append(human(self.s.bytes), style="bold #00ff9c")
        return t

    def ticker(self, rows):
        lines = [self.line(f" {clock(ts)} ▸ ", msg, style) for ts, msg, style in self.s.log[-rows:]]
        return Panel(Group(*lines) if lines else Text(""), title="[bold #a14dff]NETRUNNER LOG",
                     border_style="#6f5cff", box=box.ROUNDED, height=rows + 2)


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def make(source, out, plain=False):
    if HAVE_RICH and not plain and sys.stdout.isatty():
        return Fancy(source, out)
    return Plain(source, out)
