"""HELIX desktop workspace."""

import os, sys, math, threading, logging
from concurrent.futures import ThreadPoolExecutor, CancelledError
from pathlib import Path
from collections import Counter
import tkinter as tk
from tkinter import ttk, filedialog as fd, messagebox as mb
from learning import train, leakage, predict, KINDS, metrics
from scenario import Scenario, NOTICE, config, ledger, stamp, read_seed, check, digest
from workspace import Workspace, comparison, group_rates, export
import numpy as np
import json

HOME = Path(os.getenv("HELIX_HOME", Path.home() / ".helix"))
FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
PAGES = [
    "Overview",
    "Data studio",
    "Timeline",
    "Model lab",
    "Leakage lab",
    "Error explorer",
    "Run history",
    "Reports",
]
GUIDE = [
    "Explore the split before training. Why were some visits excluded?",
    "Compare a missing channel with a reading that arrived late. Can both leave the same gap?",
    "Select a reading. Can an observation recorded before hour 6 still be unavailable?",
    "Compare validation workload and missed events. Choose a model before revealing the final set.",
    "Identify the forbidden column. Would that value exist at the forecast time?",
    "Inspect an error and compare it with a nearby case. Does a changed score imply a cause?",
    "Open an earlier run. Check its seed, settings and freeze status after restarting.",
    "Export an experiment. Recalculate precision from the CSV and compare the report.",
]


def pct(v):
    return "—" if v is None else f"{v:.1%}"


def num(v):
    return "—" if v is None else f"{v:.3f}"


def hh(t):
    return f"{t//60:02}:{t%60:02}"


class Helix:
    def __init__(self, root, path=HOME / "helix.db"):
        self.root = root
        root.title("HELIX   /   Forecasting studio")
        root.geometry(
            f"{min(1280,root.winfo_screenwidth()-24)}x{min(840,root.winfo_screenheight()-60)}"
        )
        root.minsize(980, 680)
        self.db = Workspace(path)
        self.pool = ThreadPoolExecutor(1)
        self.busy = False
        self.cancel = threading.Event()
        self.page = 0
        self.note = ""
        self.filter = "All"
        self.guide = True
        self.load(int(self.db.pref("seed", "42")))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = lambda t, e, b: self.error(e)
        for i in range(len(PAGES)):
            root.bind(f"<Alt-Key-{i+1}>", lambda e, i=i: self.go(i))
        self.build()

    def error(self, e):
        logging.warning("Operation failed (%s)", type(e).__name__)
        mb.showerror("HELIX · Operation stopped", str(e)[:220], parent=self.root)

    def load(self, seed):
        check(not self.busy, "Wait for the current experiment or cancel it first.")
        sc = Scenario(seed)
        run, lock = self.db.read(sc)
        self.sc = sc
        self.run = run
        self.lock = lock
        self.db.set("seed", seed)
        self.visit = int(sc.parts["Train"][0])
        self.demo = None
        self.kind = lock["kind"] if lock else "Logistic"
        self.cut = lock["cut"] if lock else 0.5
        self.filter = "All"
        self.subset = "Train"
        self.focus = None

    def close(self):
        self.cancel.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.db.db.close()
        self.root.destroy()

    def box(self, p, side="top", fill="x", expand=False, card=False, **kw):
        a = tk.Frame(p, bg=self.card if card else p["bg"])
        a.pack(side=side, fill=fill, expand=expand, **kw)
        return a

    def label(self, p, s, size=10, color=None, bold=False, side="top", wrap=0, **kw):
        a = tk.Label(
            p,
            text=s,
            bg=p["bg"],
            fg=color or self.fg,
            anchor="w",
            justify="left",
            font=(FONT, size, "bold" if bold else "normal"),
            wraplength=wrap,
            bd=0,
        )
        a.pack(side=side, anchor="w", **kw)
        return a

    def button(self, p, s, cmd, primary=False, side="left", **kw):
        b = tk.Button(
            p,
            text=s,
            command=cmd,
            font=(FONT, 10, "bold"),
            cursor="hand2",
            relief="flat",
            padx=11,
            pady=8,
            bg=self.accent if primary else self.edge,
            fg=self.bg if primary else self.fg,
            activebackground=self.teal,
            activeforeground=self.bg,
            highlightthickness=1,
            highlightcolor=self.accent,
            highlightbackground=p["bg"],
            bd=0,
        )
        b.pack(side=side, **kw)
        return b

    def select(self, p, values, selected, callback, width=15):
        a = ttk.Combobox(p, values=values, width=width, state="readonly")
        a.set(selected)
        a.pack(side="left", padx=(0, 10))
        a.bind("<<ComboboxSelected>>", lambda e: callback(a.get()))
        return a

    def table(self, p, cols, rows, callback=None, height=4):
        box = self.box(p, fill="both", expand=True)
        t = ttk.Treeview(
            box,
            columns=list(range(len(cols))),
            show="headings",
            selectmode="browse",
            height=height,
        )
        sb = ttk.Scrollbar(box, command=t.yview)
        sb.pack(side="right", fill="y")
        t.configure(yscrollcommand=sb.set)
        t.pack(fill="both", expand=True)
        for j, (name, w) in enumerate(cols):
            t.heading(j, text=name, anchor="w")
            t.column(j, width=w, minwidth=36)
        for key, values in rows:
            t.insert("", "end", iid=str(key), values=values)
        if callback:

            def pick(e):
                if t.selection():
                    callback(t.selection()[0])

            t.bind("<Return>", pick)
            t.bind("<Double-Button-1>", pick)
        return t

    def strip(self, items):
        grid = self.box(self.body, pady=(0, 14))
        for i, (title, value, tint) in enumerate(items):
            grid.columnconfigure(i, weight=1, uniform="cards")
            f = tk.Frame(grid, bg=self.card)
            f.grid(
                row=0, column=i, sticky="nsew", padx=(0, 9 if i < len(items) - 1 else 0)
            )
            self.label(f, title, 9, self.dim, True, padx=14, pady=(11, 3))
            self.label(f, value, 19, tint, True, padx=14, pady=(0, 10))

    def build(self):
        for w in self.root.winfo_children():
            w.destroy()
        self.light = self.db.pref("theme", "dark") == "light"
        (
            self.bg,
            self.card,
            self.edge,
            self.fg,
            self.dim,
            self.accent,
            self.teal,
            self.coral,
        ) = (
            (
                "#f1f3f9",
                "#ffffff",
                "#e2e7f2",
                "#182140",
                "#505c78",
                "#6242bd",
                "#007960",
                "#ab471c",
            )
            if self.light
            else (
                "#0e1020",
                "#181b30",
                "#272c48",
                "#f3f3ff",
                "#acb3d1",
                "#baa6ff",
                "#69e3cd",
                "#ffac81",
            )
        )
        r = self.root
        r.configure(bg=self.bg)
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(
            "Treeview",
            background=self.card,
            foreground=self.fg,
            fieldbackground=self.card,
            borderwidth=0,
            rowheight=30,
            font=(FONT, 10),
        )
        st.configure(
            "Treeview.Heading",
            background=self.edge,
            foreground=self.dim,
            font=(FONT, 9, "bold"),
            relief="flat",
            padding=6,
        )
        st.map(
            "Treeview",
            background=[("selected", self.accent)],
            foreground=[("selected", self.bg)],
        )
        st.configure("TCombobox", padding=6)
        side = self.box(r, "left", "y", card=True)
        side.config(width=188)
        side.pack_propagate(False)
        logo = tk.Canvas(side, height=84, bg=self.card, highlightthickness=0)
        logo.pack(fill="x")
        for n in range(11):
            y = 19 + 4.4 * n
            dx = 13 * math.cos(n * 0.58)
            logo.create_line(34 - dx, y, 34 + dx, y, fill=self.dim)
            for x, c in [(34 - dx, self.teal), (34 + dx, self.accent)]:
                logo.create_oval(x - 2, y - 2, x + 2, y + 2, fill=c, outline="")
        logo.create_text(
            64, 41, text="H E L I X", anchor="w", font=(FONT, 15, "bold"), fill=self.fg
        )
        self.nav = []
        for i, name in enumerate(PAGES):
            if i in (0, 3, 6):
                self.label(
                    side,
                    ["WORKSPACE", "EXPERIMENTS", "RECORDS"][i // 3],
                    8,
                    self.dim,
                    True,
                    padx=18,
                    pady=(9, 5),
                )
            b = self.button(
                side,
                f"{i+1}    {name}",
                lambda i=i: self.go(i),
                side="top",
                fill="x",
                padx=9,
                pady=1,
            )
            b.config(anchor="w", pady=10)
            self.nav.append(b)
        self.button(
            side,
            "Dark theme" if self.light else "Light theme",
            self.theme,
            side="bottom",
            pady=14,
        )
        main = self.box(r, fill="both", expand=True, padx=23, pady=16)
        top = self.box(main)
        self.title = self.label(top, "", 20, bold=True, side="left")
        self.button(top, "Guide", self.tour, side="right")
        self.tag = self.label(top, "", 10, self.accent, True, side="right", padx=12)
        foot = self.box(main, side="bottom", pady=(10, 0))
        self.label(foot, NOTICE, 9, self.teal, True, side="right")
        self.message = self.label(foot, "", 9, self.dim, side="left")
        self.body = self.box(main, fill="both", expand=True, pady=(12, 0))
        self.draw()

    def say(self, msg):
        self.note = msg
        self.message.config(text=msg[:65])

    def tour(self):
        self.guide = not self.guide
        self.draw()

    def theme(self):
        self.db.set("theme", "dark" if self.light else "light")
        self.build()

    def go(self, n):
        self.page = n
        self.note = ""
        self.draw()

    def draw(self):
        for w in self.body.winfo_children():
            w.destroy()
        for i, b in enumerate(self.nav):
            b.config(
                bg=self.edge if i == self.page else self.card,
                fg=self.accent if i == self.page else self.dim,
            )
        self.title.config(text=PAGES[self.page])
        state = (
            "Final revealed"
            if self.lock and self.lock["report"]
            else "Frozen" if self.lock else "Validation" if self.run else "Ready"
        )
        self.tag.config(text=f"Seed {self.sc.seed}    /    {state}")
        self.say("Training…  Open Model lab to cancel." if self.busy else self.note)
        if self.guide:
            box = self.box(self.body, pady=(0, 13), card=True)
            self.button(
                box,
                "Next  →" if self.page < 7 else "Finish",
                lambda: self.go(self.page + 1) if self.page < 7 else self.tour(),
                side="right",
                padx=6,
            )
            self.label(box, GUIDE[self.page], 10, self.dim, wrap=605, padx=13, pady=9)
        [
            self.overview,
            self.data,
            self.timeline,
            self.lab,
            self.leak,
            self.errors,
            self.history,
            self.reports,
        ][self.page]()

    def overview(self):
        sc = self.sc
        counts = Counter(sc.status)
        tr = sc.parts["Train"]
        self.strip(
            [
                ("ENCOUNTERS", f"{len(sc.rows):,}", self.fg),
                ("ELIGIBLE", f"{sum(map(len,sc.parts.values())):,}", self.teal),
                ("TRAIN EVENT RATE", pct(sc.y[tr].mean()), self.accent),
                (
                    "EXCLUDED",
                    len(sc.rows) - sum(map(len, sc.parts.values())),
                    self.coral,
                ),
            ]
        )
        panel = self.box(self.body, card=True, pady=(0, 12))
        line = self.box(panel, padx=16, pady=(12, 3))
        self.label(line, "Forecast window", 13, bold=True, side="left")
        self.label(line, "0 h   →   6 h   →   18 h", 10, self.dim, side="right")
        can = tk.Canvas(
            panel, height=154, width=180, bg=self.card, highlightthickness=0
        )
        can.pack(fill="x", padx=16)

        def paint(e):
            w = e.width
            can.delete("all")
            cut = w / 3
            can.create_rectangle(cut, 9, w, 121, fill=self.edge, outline="")
            for j in range(19):
                left = w * j / 18
                can.create_line(
                    left, 30, left, 121, fill=self.edge if j < 6 else self.card
                )
            for k, col in enumerate([self.accent, self.teal]):
                pts = []
                for j in range(25):
                    x = w * j / 72
                    y = (
                        71
                        + 20 * math.sin(j * 0.36 + k * 2.5)
                        + 8 * math.cos(j * 0.99 + k)
                        + k * 12
                    )
                    pts.extend([x, y])
                can.create_line(*pts, fill=col, width=2, smooth=True)
            can.create_line(cut, 8, cut, 124, fill=self.coral, width=2, dash=(4, 3))
            for x, y, t, col in [
                (9, 20, "AVAILABLE INPUTS", self.teal),
                (cut + 16, 21, "FUTURE OUTCOME", self.coral),
                (cut + 16, 68, "Did the fictional event occur?", self.fg),
                (
                    cut + 16,
                    91,
                    "Future readings are excluded from the model.",
                    self.dim,
                ),
                (0, 138, "Admission", self.dim),
                (cut - 30, 138, "6 h cutoff", self.coral),
                (w - 84, 138, "18 h end", self.dim),
            ]:
                can.create_text(
                    x,
                    y,
                    anchor="w",
                    text=t,
                    fill=col,
                    font=(FONT, 9, "bold" if y == 21 or y == 20 else "normal"),
                )

        can.bind("<Configure>", paint)
        self.label(
            panel,
            "Illustration only   ·   Inspect actual synthetic traces in Timeline.",
            9,
            self.dim,
            padx=16,
            pady=(0, 10),
        )
        row = self.box(self.body, pady=(0, 8))
        self.label(
            row, "Chronological split  ·  kept / original", 12, bold=True, side="left"
        )
        self.button(row, "Open model lab  →", lambda: self.go(3), True, side="right")
        for name, color in zip(sc.parts, [self.accent, self.teal, self.coral]):
            line = self.box(self.body, pady=4)
            self.label(
                line,
                f"{name}   {counts[name]:,} / {sc.raw_counts[name]:,}",
                10,
                color,
                True,
                side="left",
            ).configure(width=20)
            bar = self.box(line, side="left", expand=True)
            bar.config(height=9, bg=self.edge)
            tk.Frame(bar, bg=color).place(
                relwidth=counts[name] / sc.raw_counts[name], relheight=1
            )
        self.label(
            self.body,
            "    ·    ".join(
                f"{k} {v}" for k, v in counts.items() if k not in sc.parts
            ),
            9,
            self.dim,
            pady=9,
        )

    def data(self):
        sc = self.sc
        top = self.box(self.body)
        self.label(top, "Seed   ", 10, self.dim, side="left")
        field = tk.Entry(top, width=9, font=(FONT, 11))
        field.insert(0, str(sc.seed))
        field.pack(side="left", ipady=5)

        def create(seed):
            self.load(seed)
            self.draw()
            self.say(
                "Scenario reopened." if self.run else "Scenario generated locally."
            )

        def upload():
            p = fd.askopenfilename(filetypes=[("HELIX seed", "*.json")])
            if p:
                create(read_seed(p))

        def save():
            p = fd.asksaveasfilename(
                defaultextension=".json", initialfile=f"helix-{sc.seed}.json"
            )
            if p:
                with open(p, "x", encoding="utf8") as f:
                    json.dump(config(sc.seed), f)
                self.say("Seed file created.")

        self.button(top, "Generate", lambda: create(int(field.get())), True, padx=6)
        self.button(top, "Open seed", upload)
        self.button(top, "Save seed", save)
        self.label(
            self.body,
            "2,400 visits   ·   4 abstract channels   ·   90 minutes between admissions   ·   UTC   ·   No patient uploads",
            9,
            self.dim,
            pady=12,
        )
        ids = sc.parts["Train"]
        self.strip(
            [
                (
                    f"{k} MISSING",
                    pct(sc.x.iloc[ids][k + " missing"].mean()),
                    self.accent,
                )
                for k in "ABCD"
            ]
        )
        row = self.box(self.body, pady=(0, 8))

        def change(x):
            self.subset = x
            self.draw()

        self.select(row, list(sc.parts) + ["Excluded"], self.subset, change)
        self.label(
            row,
            "Training missingness above   /   Double-click a row to trace inputs",
            9,
            self.dim,
            side="left",
        )
        ids = sc.parts.get(
            self.subset, [i for i, k in enumerate(sc.status) if k not in sc.parts]
        )

        def values(i):
            v = sc.rows[i]
            return (
                v["id"],
                stamp(v["start"]),
                v["ward"],
                sc.status[i],
                int(sc.x.iloc[i, ::5].sum()),
                (
                    "Hidden"
                    if self.subset == "Final"
                    and not (self.lock and self.lock["report"])
                    else "—" if sc.y[i] < 0 else int(sc.y[i])
                ),
            )

        self.table(
            self.body,
            [
                ("Visit", 65),
                ("Admission UTC", 155),
                ("Ward", 75),
                ("Group", 125),
                ("Used", 50),
                ("Event", 60),
            ],
            [(i, values(i)) for i in ids],
            self.trace,
        )

    def trace(self, i):
        self.visit = int(i)
        self.go(2)

    def timeline(self):
        sc = self.sc
        i = self.visit
        r = sc.rows[i]
        entries = ledger(r["obs"])
        row = self.box(self.body, pady=(0, 6))
        self.button(row, "‹", lambda: self.trace((i - 1) % len(sc.rows)))
        self.button(row, "›", lambda: self.trace((i + 1) % len(sc.rows)))
        self.label(
            row,
            f'   {r["id"]}   /   {r["ward"]}   /   {sc.status[i]}',
            11,
            self.fg,
            True,
            side="left",
        )
        self.label(
            row,
            "Cutoff  " + stamp(r["start"] + 360) + " UTC",
            9,
            self.dim,
            side="right",
        )
        c = tk.Canvas(
            self.body, height=180, width=100, bg=self.card, highlightthickness=0
        )
        c.pack(fill="x")
        hint = self.label(
            self.body,
            "Choose a point or table row. Clock values are elapsed hours and minutes.",
            9,
            self.dim,
            pady=9,
        )

        def describe(j):
            k, t, a, v, why = entries[j]
            hint.config(
                text=f"{k}   ·   Observed {hh(t)}   /   Available {hh(a)}   /   {why}   ·   "
                + (
                    "Used in channel statistics"
                    if why == "Included"
                    else "Unavailable at prediction time"
                )
            )
            tview.selection_set(str(j))
            tview.see(str(j))

        def paint(e):
            c.delete("all")
            w = e.width

            def xpos(t):
                return 38 + (w - 65) * t / 1080

            c.create_rectangle(xpos(360), 0, w, 180, fill=self.edge, outline="")
            for j, ch in enumerate("ABCD"):
                y = 35 + 31 * j
                c.create_text(18, y, text=ch, fill=self.dim)
                c.create_line(37, y, w - 22, y, fill=self.dim, dash=(1, 6))
            for h in (0, 3, 6, 9, 12, 15, 18):
                c.create_text(xpos(60 * h), 163, text=f"{h}h", fill=self.dim)
            c.create_line(xpos(360), 0, xpos(360), 150, fill=self.coral, width=2)
            c.create_text(
                xpos(670),
                13,
                text="Outcome window   ·   (6 h, 18 h]",
                fill=self.coral,
                font=(FONT, 9),
            )
            for j, (k, t, a, v, why) in enumerate(entries):
                y = 35 + 31 * "ABCD".index(k)
                x = xpos(t)
                col = self.teal if why == "Included" else self.coral
                c.create_line(x, y, xpos(a), y, fill=col, width=2)
                c.create_line(xpos(a), y - 4, xpos(a), y + 4, fill=col)
                dot = c.create_oval(
                    x - 5, y - 5, x + 5, y + 5, fill=col, outline=self.bg
                )
                c.tag_bind(dot, "<Button-1>", lambda e, j=j: describe(j))
            if (
                (sc.status[i] != "Final" or self.lock and self.lock["report"])
                and r["event"] is not None
                and r["event"] <= r["follow"]
            ):
                x = xpos(r["event"])
                c.create_line(x, 26, x, 145, dash=(3, 3), fill=self.accent, width=2)
                c.create_text(x, 145, text="Event", fill=self.accent)

        c.bind("<Configure>", paint)
        tview = self.table(
            self.body,
            [
                ("Channel", 73),
                ("Observed", 90),
                ("Available", 90),
                ("Value", 80),
                ("Decision", 130),
            ],
            [
                (j, (k, hh(t), hh(a), v, why))
                for j, (k, t, a, v, why) in enumerate(entries)
            ],
        )
        tview.bind("<<TreeviewSelect>>", lambda e: describe_selected())

        def describe_selected():
            if tview.selection():
                k, t, a, v, why = entries[int(tview.selection()[0])]
                hint.config(
                    text=f"{k}   ·   Observed {hh(t)}   /   Available {hh(a)}   /   {why}   ·   "
                    + (
                        "Used in channel statistics"
                        if why == "Included"
                        else "Unavailable at prediction time"
                    )
                )

        if not entries:
            hint.config(
                text="No observations. Counts are zero and numeric summaries are missing."
            )

    def start(self):
        if self.busy or self.run:
            return
        self.busy = True
        self.cancel.clear()
        self.draw()
        future = self.pool.submit(train, self.sc, self.cancel)

        def poll():
            if not future.done():
                self.root.after(60, poll)
                return
            self.busy = False
            try:
                if self.cancel.is_set():
                    raise CancelledError()
                self.db.save(self.sc, future.result())
                self.run, self.lock = self.db.read(self.sc)
                self.say("Four candidates saved. Choose on validation data.")
            except CancelledError:
                self.say("Cancelled. No partial results were saved.")
            except Exception as e:
                self.error(e)
            self.draw()

        poll()

    def lab(self):
        sc = self.sc
        if not self.run:
            panel = self.box(self.body, card=True)
            self.label(
                panel,
                "Four candidates  /  One temporal split",
                14,
                bold=True,
                padx=18,
                pady=16,
            )
            for k, t in zip(
                KINDS,
                [
                    "Reference prediction from the majority training class",
                    "Scaled logistic regression with balanced classes",
                    "Decision tree with maximum depth 4",
                    "Random forest with 48 trees and depth 6",
                ],
            ):
                self.label(panel, k + "    ·    " + t, 10, self.dim, padx=18, pady=9)
            self.label(
                panel,
                "Three expanding training folds   ·   Final outcomes stay locked",
                10,
                self.teal,
                padx=18,
                pady=12,
            )
            self.button(
                panel,
                "Cancel training" if self.busy else "Train models",
                self.cancel.set if self.busy else self.start,
                True,
                padx=18,
                pady=16,
            )
            return
        row = self.box(self.body, pady=(0, 9))

        def choose(k):
            self.kind = k
            self.draw()

        def freeze():
            self.cut = t.get() / 100
            if mb.askyesno(
                "Freeze experiment",
                f"Lock {self.kind} at {self.cut:.0%} for seed {sc.seed}? You cannot change this choice after freezing.",
            ):
                self.db.freeze(sc, self.kind, self.cut)
                self.run, self.lock = self.db.read(sc)
                self.draw()

        def reveal():
            self.db.reveal(sc)
            self.run, self.lock = self.db.read(sc)
            self.draw()

        if not self.lock:
            self.select(row, KINDS, self.kind, choose, 12)
            self.label(row, "Cutoff %", 9, self.dim, side="left")
            t = tk.Scale(
                row,
                from_=1,
                to=99,
                orient="horizontal",
                length=160,
                bg=self.bg,
                fg=self.fg,
                troughcolor=self.edge,
                activebackground=self.accent,
                highlightthickness=0,
            )
            t.set(round(100 * self.cut))
            t.pack(side="left", padx=6)

            def change(e=None):
                self.cut = t.get() / 100
                self.draw()

            t.bind("<ButtonRelease-1>", change)
            t.bind("<KeyRelease-Left>", change)
            t.bind("<KeyRelease-Right>", change)
            t.bind("<KeyRelease-Home>", change)
            t.bind("<KeyRelease-End>", change)
            self.button(row, "Freeze selection", freeze, True, side="right")
        else:
            self.label(
                row,
                f"Locked   /   {self.kind} at {self.cut:.0%}",
                12,
                self.accent,
                True,
                side="left",
            )
            if not self.lock["report"]:
                self.button(row, "Reveal final results", reveal, True, side="right")
        part, ids, scores, m = comparison(sc, self.run, self.kind, self.cut, self.lock)
        self.strip(
            [
                ("FLAGS / 100", f'{100*m["workload"]:.1f}', self.accent),
                ("MISSED", m["fn"], self.coral),
                ("FALSE ALARMS", m["fp"], self.coral),
                ("TRUE FLAGS", m["tp"], self.teal),
            ]
        )
        self.label(
            self.body,
            f'{part}   /   {self.kind}   ·   {m["n"]} encounters   ·   {m["positive"]} events   ·   {m["tn"]} true negatives',
            10,
            self.fg,
            True,
            pady=(0, 6),
        )
        self.label(
            self.body,
            f'Precision {pct(m["precision"])}     Recall {pct(m["recall"])}     F1 {num(m["f1"])}     ROC-AUC {num(m["auc"])}',
            10,
            self.dim,
            pady=(0, 12),
        )
        self.label(
            self.body,
            "Validation only   ·   CV F1 at 50%   /   Validation metrics at selected cutoff   /   — undefined",
            9,
            self.dim,
            pady=6,
        )
        rows = []
        for name, data in self.run["models"].items():
            res = metrics(sc.y[sc.parts["Validation"]], data["scores"], self.cut)
            cv = [f["f1"] for f in data["folds"] if f["f1"] is not None]
            rows.append(
                (
                    name,
                    (
                        name,
                        num(np.mean(cv) if cv else None),
                        pct(res["precision"]),
                        pct(res["recall"]),
                        num(res["f1"]),
                        num(res["auc"]),
                        pct(res["workload"]),
                    ),
                )
            )
        table = self.table(
            self.body,
            [
                ("Method", 86),
                ("CV F1", 63),
                ("Precision", 79),
                ("Recall", 63),
                ("F1", 58),
                ("AUC", 55),
                ("Flagged", 73),
            ],
            rows,
            None if self.lock else choose,
        )
        table.selection_set(self.kind)
        self.label(
            self.body,
            "Model outputs are uncalibrated. Explore individual cases in Error explorer.",
            9,
            self.dim,
            pady=8,
        )

    def leak(self):
        panel = self.box(self.body, card=True, pady=(0, 12))
        self.label(
            panel, "Can a model see the future?", 15, bold=True, padx=16, pady=15
        )
        self.label(
            panel,
            "The invalid copy adds the eventual outcome to the predictors. At hour 6, that column cannot exist. Both models use the same training and validation visits.",
            10,
            self.dim,
            wrap=650,
            padx=16,
        )

        def compare():
            self.demo = leakage(self.sc)
            self.draw()

        self.button(panel, "Run isolated comparison", compare, True, padx=16, pady=14)
        if not self.demo:
            return
        for title, m, col in zip(
            ["Available readings only", "INVALID   /   Future event included"],
            self.demo,
            [self.teal, self.coral],
        ):
            p = self.box(self.body, card=True, pady=4)
            self.label(p, title, 11, col, True, padx=15, pady=(10, 2))
            self.label(
                p,
                f'ROC-AUC {num(m["auc"])}    ·    F1 {num(m["f1"])}    ·    {m["n"]} visits',
                10,
                self.fg,
                padx=15,
                pady=5,
            )
            bar = self.box(p, padx=15, pady=(0, 12))
            bar.config(height=9, bg=self.edge)
            tk.Frame(bar, bg=col).place(relwidth=m["auc"] or 0, relheight=1)
        j = next((i for i in self.sc.parts["Validation"] if self.sc.y[i] == 1), None)
        if j is not None:
            v = self.sc.rows[j]
            self.button(
                self.body,
                f'Trace {v["id"]}   ·   Cutoff 06:00   /   Event {hh(v["event"])} elapsed',
                lambda: self.trace(j),
                pady=7,
            )
        self.say("Disposable example. No registry entry or export.")

    def errors(self):
        if not self.run:
            return self.button(self.body, "Open model lab", lambda: self.go(3), True)
        sc = self.sc
        part, ids, scores, m = comparison(sc, self.run, self.kind, self.cut, self.lock)
        row = self.box(self.body, pady=(0, 8))

        def update(v):
            self.filter = v
            self.draw()

        self.select(
            row, ["All", "Missed", "False alarm", "Correct"], self.filter, update
        )
        self.label(
            row,
            f"{part}   /   {self.kind}   ·   Select a case for comparison",
            10,
            self.dim,
            side="left",
        )
        foot = self.box(self.body, side="bottom", card=True, pady=(8, 0))
        desc = self.label(
            foot, "No matching cases.", 9, self.fg, padx=12, pady=8, wrap=680
        )
        groups = group_rates(sc, ids, scores, self.cut)
        self.label(
            foot,
            "Ward comparison   /   False alarm rate  ·  Miss rate    (— denominator below 20)",
            9,
            self.dim,
            padx=12,
            pady=4,
        )
        self.label(
            foot,
            "     ".join(
                f'{k} ({v["n"]})  {pct(v["false_alarm_rate"])} / {pct(v["miss_rate"])}'
                for k, v in groups.items()
            ),
            9,
            self.teal,
            wrap=680,
            padx=12,
            pady=(0, 9),
        )
        rows = []
        for i, s in zip(ids, scores):
            state = (
                "Correct"
                if int(s >= self.cut) == sc.y[i]
                else ("Missed" if sc.y[i] else "False alarm")
            )
            if self.filter in ("All", state):
                rows.append(
                    (
                        i,
                        (
                            sc.rows[i]["id"],
                            sc.rows[i]["ward"],
                            int(sc.y[i]),
                            pct(s),
                            state,
                        ),
                    )
                )
        table = self.table(
            self.body,
            [
                ("Visit", 90),
                ("Ward", 100),
                ("Event", 75),
                ("Score", 90),
                ("Outcome", 135),
            ],
            rows,
            self.trace,
        )

        def detail(e):
            if not table.selection():
                return
            i = int(table.selection()[0])
            j = np.where(ids == i)[0][0]
            matrix = sc.x.to_numpy()
            x = matrix[i]
            a = matrix[ids]
            trainx = matrix[sc.parts["Train"]]
            med = np.nanmedian(trainx, axis=0)
            scale = np.nanstd(trainx, axis=0)
            scale[scale == 0] = 1
            distance = (
                (
                    (np.where(np.isnan(a), med, a) - np.where(np.isnan(x), med, x))
                    / scale
                )
                ** 2
            ).sum(1)
            distance[j] = np.inf
            near = int(distance.argmin())
            model = self.run["models"][self.kind]["model"]
            options = [
                n
                for n, k in enumerate(sc.x.columns)
                if k.endswith(" mean") and np.isfinite(x[n])
            ]
            effect = "No observed mean to vary."
            if options:
                alts = np.tile(x, (len(options), 1))
                for h, k in enumerate(options):
                    alts[h, k] = med[k]
                changes = predict(model, alts) - scores[j]
                idx = int(abs(changes).argmax())
                effect = f"{sc.x.columns[options[idx]]} reset to training median changes the score by {changes[idx]*100:+.1f} points. Sensitivity only, not causation."
            desc.config(
                text=f'Nearest other visit {sc.rows[ids[near]]["id"]}   ·   score {pct(scores[near])}   ·   event {sc.y[ids[near]]}\n{effect}\nDouble-click the selected visit to inspect its readings.'
            )

        table.bind("<<TreeviewSelect>>", detail)
        if rows:
            table.selection_set(str(rows[0][0]))

    def history(self):
        self.label(
            self.body,
            "Double-click to reopen. Each seed keeps one immutable experiment.",
            10,
            self.dim,
            pady=10,
        )
        hist = self.db.history()

        def reopen(key):
            self.load(int(key))
            self.go(3)

        if not hist:
            return self.button(
                self.body, "Train the first run", lambda: self.go(3), True
            )
        self.table(
            self.body,
            [
                ("Run", 45),
                ("Seed", 66),
                ("Created UTC", 154),
                ("Model", 80),
                ("Cut", 55),
                ("Stage", 84),
                ("SHA-256", 96),
            ],
            [
                (
                    s,
                    (
                        i,
                        s,
                        t,
                        k or "—",
                        pct(c),
                        "Final" if done else "Frozen" if k else "Validation",
                        h[:10],
                    ),
                )
                for i, s, t, k, c, done, h in hist
            ],
            reopen,
        )

    def reports(self):
        def output():
            d = fd.askdirectory()
            if d:
                folder = export(d, self.sc, self.run, self.kind, self.cut, self.lock)
                self.say("Saved " + folder.name)

        def backup():
            path = fd.asksaveasfilename(
                defaultextension=".db", initialfile="helix-copy.db"
            )
            if path:
                self.db.backup(path)
                self.say("Snapshot verified.")

        def restore():
            check(not self.busy, "Wait for training to finish.")
            p = fd.askopenfilename(filetypes=[("Trusted HELIX snapshot", "*.db")])
            if p and mb.askyesno(
                "Restore",
                "Replace this workspace from your trusted snapshot? A safety copy is created first.",
            ):
                path = self.db.restore(p)
                self.load(int(self.db.pref("seed", "42")))
                self.note = "Saved " + path.name
                self.build()

        for name, desc, cmd in [
            (
                "Export report",
                "Markdown, CSV and JSON for the selected model and current evaluation group.",
                output,
            ),
            (
                "Back up",
                "Create a verified SQLite snapshot. Use a new file name.",
                backup,
            ),
            (
                "Restore",
                "Open a trusted HELIX snapshot. Existing evaluation locks are protected.",
                restore,
            ),
        ]:
            p = self.box(self.body, card=True, pady=(0, 12))
            self.button(p, name, cmd, True, side="right", padx=15, pady=20)
            self.label(p, desc, 10, self.dim, wrap=475, side="left", padx=15)
        self.label(
            self.body, "Workspace   ·   " + str(self.db.path), 9, self.dim, wrap=680
        )
        self.label(
            self.body,
            "Alt + 1–8 switches screens. Guide toggles the suggested exercise.",
            9,
            self.dim,
            pady=10,
        )


if __name__ == "__main__":
    root = tk.Tk()
    Helix(root)
    root.mainloop()
