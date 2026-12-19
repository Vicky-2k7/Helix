import csv, json, sqlite3
import pytest
from learning import *
from scenario import *
from workspace import Workspace, export, group_rates


@pytest.fixture(scope="module")
def s():
    return Scenario(42)


@pytest.fixture(scope="module")
def run(s):
    return train(s)


def test_repeat(s):
    assert Scenario(42).key == s.key == Scenario(42, list(reversed(s.rows))).key
    assert len(s.rows) == 2400 and len(set(s.people)) < 2400


def test_duplicate(s):
    with pytest.raises(ValueError):
        Scenario(42, s.rows + [s.rows[0]])


def test_seed(tmp_path):
    file = tmp_path / "s.json"
    for item in [
        None,
        [],
        {"seed": 23},
        dict(config(42), records=[]),
        dict(config(42), seed=True),
    ]:
        file.write_text(json.dumps(item))
        with pytest.raises(ValueError):
            read_seed(file)
    file.write_text(json.dumps(config(42)))
    assert read_seed(file) == 42


def test_cutoff_tie():
    a = [
        ("A", 359, 361, 20),
        ("A", 360, 360, 2),
        ("A", 360, 360, 4),
        ("A", 370, 372, 100),
    ]
    d = extract(a)
    assert (
        d["A count"] == 2
        and d["A mean"] == 3
        and d["A change"] == 2
        and d["A last"] == 4
    )
    assert ledger(a) == ledger(a[::-1])
    assert [r[-1] for r in ledger(a)] == [
        "Arrived late",
        "Included",
        "Included",
        "After cutoff",
    ]


def test_empty():
    assert extract([])["A missing"] == 1
    assert math.isnan(extract([("A", 0, 0, 1)])["A change"])


@pytest.mark.parametrize(
    "t,follow,expected",
    [
        (360, 1080, None),
        (361, 1080, 1),
        (1080, 1080, 1),
        (1081, 1080, 0),
        (None, 1079, None),
        (None, 1080, 0),
    ],
)
def test_boundary(t, follow, expected):
    assert outcome(dict(event=t, follow=follow))[0] == expected


def test_partition(s):
    a, b, c = s.parts.values()
    assert len(a) + len(b) + len(c) == 2032
    for x, y in [(a, b), (b, c), (a, c), *s.folds()]:
        assert not set(s.people[x]) & set(s.people[y])
        assert max(s.times[x]) + 1080 < min(s.times[y])
    assert "Boundary purge" in s.status and "Repeat purge" in s.status


def test_no_future(s, run):
    rows = [
        dict(r, obs=[(c, t, a, 9999 if a > 360 else v) for c, t, a, v in r["obs"]])
        for r in s.rows
    ]
    other = Scenario(42, rows)
    other.y[other.parts["Final"]] = 1 - other.y[other.parts["Final"]]
    assert other.x.equals(s.x)
    assert train(other)["models"] == run["models"]


def test_oneclass():
    m = metrics([0, 0], [0.1, 0.2], 0.5)
    assert m["auc"] is None and m["precision"] is None and m["recall"] is None
    with pytest.raises(ValueError):
        train_model("Tree", np.zeros((4, 2)), np.zeros(4))


def test_invalid_not_saved(s, run):
    before = digest(run)
    honest, bad = leakage(s)
    assert bad["auc"] == 1 and honest["auc"] < 1 and before == digest(run)
    assert all(k.split()[0] in CHANNELS for k in run["features"])
    with pytest.raises(ValueError):
        evaluate(s, run, "invalid", 0.5)


def test_counts():
    m = metrics([0, 0, 1, 1, 1], [0, 0.6, 0.25, 0.5, 0.9], 0.5)
    assert [m[x] for x in ["tn", "fp", "fn", "tp"]] == [1, 1, 1, 2]
    assert m["f1"] == pytest.approx(2 / 3)


def test_groups(s):
    a = s.parts["Train"][:12]
    assert all(
        v["miss_rate"] is None and v["false_alarm_rate"] is None
        for v in group_rates(s, a, np.zeros(len(a)), 0.5).values()
    )


def test_cancel(s):
    import threading

    token = threading.Event()
    token.set()
    with pytest.raises(CancelledError):
        train(s, token)


def test_lock(s, run, tmp_path):
    p = tmp_path / "w.db"
    w = Workspace(p)
    w.save(s, run)
    with pytest.raises(sqlite3.IntegrityError):
        w.save(s, run)
    with pytest.raises(ValueError):
        w.reveal(s)
    w.freeze(s, "Forest", 0.64)
    w.db.close()
    w = Workspace(p)
    with pytest.raises(ValueError):
        w.freeze(s, "Tree", 0.7)
    w.reveal(s)
    with pytest.raises(ValueError):
        w.reveal(s)
    a, lock = w.read(s)
    assert lock["kind"] == "Forest"
    path = export(tmp_path, s, a, "Forest", 0.64, lock)
    with (path / "scores.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    m = json.loads((path / "analysis.json").read_text(encoding="utf8"))["metrics"]
    assert sum(int(row["flag"]) * int(row["outcome"]) for row in rows) == m["tp"]
    assert len(rows) == m["n"] == len(s.parts["Final"])
    assert all(NOTICE in p.read_text(encoding="utf8") for p in path.iterdir())
    w.db.close()


def test_restore(s, run, tmp_path):
    w = Workspace(tmp_path / "x.db")
    w.save(s, run)
    old = tmp_path / "old.db"
    w.backup(old)
    with pytest.raises(FileExistsError):
        w.backup(old)
    w.freeze(s, "Tree", 0.5)
    w.reveal(s)
    with pytest.raises(ValueError):
        w.restore(old)
    good = tmp_path / "good.db"
    w.backup(good)
    w.set("theme", "light")
    assert w.restore(good).exists()
    assert w.pref("theme", "dark") == "dark"
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"broken")
    with pytest.raises(sqlite3.DatabaseError):
        w.restore(bad)
    assert w.read(s)[1]["report"]
    with pytest.raises(OSError):
        export(bad, s, run, "Tree", 0.5, None)
    w.db.close()


def test_frozen_export_guard(s, run, tmp_path):
    db = Workspace(tmp_path / "lock.db")
    db.save(s, run)
    db.freeze(s, "Tree", 0.4)
    db.reveal(s)
    _, lock = db.read(s)
    with pytest.raises(ValueError):
        export(tmp_path, s, run, "Forest", 0.4, lock)
    with pytest.raises(ValueError):
        export(tmp_path, s, run, "Tree", 0.5, lock)
    db.db.close()


def test_failed_training_preserves_run(s, run, tmp_path):
    db = Workspace(tmp_path / "original.db")
    db.save(s, run)
    broken = Scenario(92)
    broken.y[:] = 0
    with pytest.raises(ValueError):
        train(broken)
    assert db.read(s)[0] == run
    db.db.close()
