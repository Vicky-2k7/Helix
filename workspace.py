import json, sqlite3, csv, os
from datetime import datetime
from pathlib import Path
from contextlib import closing
import numpy as np
from learning import KINDS, metrics, verify, evaluate, predict
from scenario import Scenario, NOTICE, config, digest, check


class Workspace:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=5)
        self.db.executescript("""
        create table if not exists runs(id integer primary key,seed int unique,payload text,checksum text,created default current_timestamp);
        create table if not exists locks(seed integer primary key,choice text,cut real,signature text,report text);
        create table if not exists prefs(k text primary key,v text);
        """)

    def pref(self, k, default):
        r = self.db.execute("select v from prefs where k=?", (k,)).fetchone()
        return r[0] if r else default

    def set(self, k, v):
        with self.db:
            self.db.execute("insert or replace into prefs values(?,?)", (k, str(v)))

    def history(self):
        return self.db.execute(
            "select id,runs.seed,created,choice,cut,report is not null,checksum from runs left join locks using(seed) order by id desc"
        ).fetchall()

    def read(self, sc):
        r = self.db.execute(
            "select payload,checksum from runs where seed=?", (sc.seed,)
        ).fetchone()
        if not r:
            return None, None
        run = json.loads(r[0])
        verify(sc, run)
        check(digest(run) == r[1], "Model checksum mismatch.")
        rec = self.db.execute(
            "select choice,cut,signature,report from locks where seed=?", (sc.seed,)
        ).fetchone()
        if not rec:
            return run, None
        kind, cut, sig, report = rec
        check(sig == digest([run, kind, cut]), "Freeze signature mismatch.")
        return run, dict(
            kind=kind,
            cut=cut,
            signature=sig,
            report=json.loads(report) if report else None,
        )

    def save(self, sc, run):
        verify(sc, run)
        with self.db:
            self.db.execute(
                "insert into runs(seed,payload,checksum) values(?,?,?)",
                (sc.seed, json.dumps(run, allow_nan=False), digest(run)),
            )

    def freeze(self, sc, kind, cut):
        run, lock = self.read(sc)
        check(
            run and not lock and kind in KINDS and 0.01 <= cut <= 0.99,
            "Choose an unfrozen model and a valid threshold.",
        )
        with self.db:
            self.db.execute(
                "insert into locks values(?,?,?,?,NULL)",
                (sc.seed, kind, cut, digest([run, kind, cut])),
            )

    def reveal(self, sc):
        with self.db:
            self.db.execute("begin immediate")
            run, lock = self.read(sc)
            check(
                lock and not lock["report"],
                "Freeze once before final evaluation. Results cannot be recalculated.",
            )
            report = evaluate(sc, run, lock["kind"], lock["cut"])
            self.db.execute(
                "update locks set report=? where seed=?", (json.dumps(report), sc.seed)
            )

    def backup(self, p):
        p = Path(p)
        check(p.suffix.lower() == ".db", "Use a new .db file.")
        p.touch(mode=0o600, exist_ok=False)
        with closing(sqlite3.connect(p)) as dst:
            self.db.backup(dst)
            check(
                dst.execute("pragma integrity_check").fetchall() == [("ok",)],
                "Snapshot check failed.",
            )

    def restore(self, p):
        p = Path(p).resolve()
        check(p != self.path.resolve(), "Select a trusted backup file.")
        with closing(sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)) as src:
            check(
                src.execute("pragma integrity_check").fetchall() == [("ok",)],
                "Bad snapshot.",
            )
            for tab in ["runs", "locks", "prefs"]:
                check(
                    src.execute(f"pragma table_info({tab})").fetchall()
                    == self.db.execute(f"pragma table_info({tab})").fetchall(),
                    "Incompatible snapshot.",
                )
            # Never undo a final-data lock by loading an older snapshot.
            for seed, k, c, sig, report in self.db.execute("select * from locks"):
                row = src.execute(
                    "select choice,cut,signature,report from locks where seed=?",
                    (seed,),
                ).fetchone()
                check(
                    row and row[:3] == (k, c, sig) and (not report or row[3] == report),
                    "Restore blocked because it would undo a freeze or final result.",
                )
            for seed, body, checksum in src.execute(
                "select seed,payload,checksum from runs"
            ):
                sc = Scenario(seed)
                run = json.loads(body)
                verify(sc, run)
                check(digest(run) == checksum, "Damaged model.")
                lock = src.execute(
                    "select choice,cut,signature,report from locks where seed=?",
                    (seed,),
                ).fetchone()
                if lock:
                    k, c, sig, report = lock
                    check(k in KINDS and sig == digest([run, k, c]), "Damaged freeze.")
                    if report:
                        check(
                            json.loads(report) == evaluate(sc, run, k, c),
                            "Damaged result.",
                        )
            check(
                not src.execute(
                    "select seed from locks except select seed from runs"
                ).fetchall(),
                "Orphan lock.",
            )
            seed_row = src.execute("select v from prefs where k='seed'").fetchone()
            if seed_row:
                config(int(seed_row[0]))
            safety = self.path.with_name(
                "before-restore-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".db"
            )
            self.backup(safety)
            src.backup(self.db)
            return safety


def comparison(sc, run, kind, cut, lock):
    check(kind in KINDS and run["key"] == sc.key, "Invalid model selection.")
    if lock:
        check(
            kind == lock["kind"] and cut == lock["cut"],
            "Frozen choices cannot be changed.",
        )
    final = lock and lock["report"]
    part = "Final" if final else "Validation"
    scores = np.asarray(final["scores"] if final else run["models"][kind]["scores"])
    ids = sc.parts[part]
    return part, ids, scores, metrics(sc.y[ids], scores, cut)


def group_rates(sc, ids, scores, cut):
    wards = np.array([sc.rows[i]["ward"] for i in ids])
    out = {}
    for w in np.unique(wards):
        mask = wards == w
        m = metrics(sc.y[ids[mask]], scores[mask], cut)
        n = m["tn"] + m["fp"]
        p = m["fn"] + m["tp"]
        out[str(w)] = {
            "n": m["n"],
            "false_alarm_rate": m["fp"] / n if n >= 20 else None,
            "miss_rate": m["fn"] / p if p >= 20 else None,
        }
    return out


def export(folder, sc, run, kind, cut, lock):
    check(run is not None, "Train first.")
    part, ids, scores, m = comparison(sc, run, kind, cut, lock)
    out = Path(folder) / datetime.now().strftime("HELIX-%Y%m%d-%H%M%S-%f")
    out.mkdir()
    header = dict(
        notice=NOTICE,
        seed=sc.seed,
        scenario=sc.key,
        model=kind,
        threshold=cut,
        partition=part,
        metrics=m,
        wards=group_rates(sc, ids, scores, cut),
        frozen=bool(lock),
        run=digest(run),
        versions=run["versions"],
        features=run["features"],
    )
    (out / "analysis.json").write_text(
        json.dumps(header, indent=2, ensure_ascii=False), encoding="utf8"
    )
    with (out / "scores.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["notice", "visit", "ward", "outcome", "score", "flag"])
        for i, s in zip(ids, scores):
            w.writerow(
                [
                    NOTICE,
                    sc.rows[i]["id"],
                    sc.rows[i]["ward"],
                    int(sc.y[i]),
                    s,
                    int(s >= cut),
                ]
            )
    (out / "report.md").write_text(
        f"""# HELIX experiment

{NOTICE}

Seed {sc.seed} · {part} · {kind} · cutoff {cut:.0%}

{m['n']} encounters, {m['positive']} positive outcomes. Scores are uncalibrated.

| Metric | Value |
|---|---|
"""
        + "".join(
            f"| {k} | {v if v is not None else 'Undefined'} |\n" for k, v in m.items()
        )
        + "\nOnly observations available by hour 6 entered the model. Artificial outcomes cover hours (6, 18]. This experiment cannot establish clinical usefulness.\n",
        encoding="utf8",
    )
    return out
