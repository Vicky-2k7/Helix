"""Deterministic, fictional observations. Times are minutes from admission."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json, random, math
from pathlib import Path
import pandas as pd
import numpy as np

NOTICE = "Synthetic data · Education only"
FORMAT = "HELIX-1"
SIZE = 2400
CHANNELS = "ABCD"
CUTOFF = 360
END = 1080
ORIGIN = datetime(2025, 1, 1, tzinfo=timezone.utc)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def config(seed):
    check(
        type(seed) is int and 0 <= seed <= 999999,
        "Use an integer seed from 0 to 999999.",
    )
    return dict(format=FORMAT, seed=seed, notice=NOTICE)


def read_seed(path):
    path = Path(path)
    check(path.stat().st_size <= 512, "Use a HELIX scenario, not a record file.")

    def unique(pairs):
        check(len(dict(pairs)) == len(pairs), "Duplicate configuration field.")
        return dict(pairs)

    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    check(
        type(obj) is dict and obj == config(obj.get("seed")),
        "Only HELIX-1 seed files are accepted.",
    )
    return obj["seed"]


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def stamp(minute):
    return (ORIGIN + timedelta(minutes=int(minute))).strftime("%d %b %Y %H:%M")


def generate(seed):
    config(seed)
    rng = random.Random(seed)
    people = []
    visits = []
    for i in range(SIZE):
        if i > 20 and rng.random() < 0.19:
            person = rng.choice(people)
        else:
            person = f"P{rng.getrandbits(60):015X}"
            people.append(person)
        z = rng.gauss(0, 1)
        slope = rng.gauss(0, 0.65)
        early = rng.random() < 0.04
        occurred = rng.random() < 1 / (1 + math.exp(1.5 - 1.1 * z - 0.85 * slope))
        event = (
            rng.randint(10, CUTOFF)
            if early
            else (rng.randint(CUTOFF + 1, END) if occurred else None)
        )
        follow = END if rng.random() > 0.055 else rng.randint(420, 1079)
        obs = []
        for ch, weight in zip(CHANNELS, [1, -0.7, 0.45, 0.05]):
            if rng.random() < 0.11:
                continue
            for j in range(rng.randint(1, 6)):
                t = rng.randint(0, 510)
                if t > follow:
                    continue
                lag = rng.choice([0, 5, 15, 30, 90, 150])
                value = weight * (z + slope * t / 360) + rng.gauss(0, 0.8)
                obs.append((ch, t, t + lag, round(value, 3)))
        visits.append(
            dict(
                id=f"E{i+1:04}",
                person=person,
                ward=rng.choice(["Juniper", "Indigo", "Coral", "Lumen"]),
                start=i * 90,
                obs=obs,
                event=event,
                follow=follow,
            )
        )
    return visits


def ledger(obs):
    entries = []
    for c, t, a, v in sorted(obs, key=lambda r: (r[1], r[2], r[0], r[3])):
        check(
            c in CHANNELS and 0 <= t <= a and math.isfinite(v), "Invalid observation."
        )
        why = (
            "After cutoff"
            if t > CUTOFF
            else ("Arrived late" if a > CUTOFF else "Included")
        )
        entries.append((c, t, a, v, why))
    return entries


def extract(obs):
    groups = {ch: [] for ch in CHANNELS}
    for c, t, a, v, why in ledger(obs):
        if why == "Included":
            groups[c].append(v)
    result = {}
    for ch, vs in groups.items():
        result.update(
            {
                ch + " count": len(vs),
                ch + " missing": int(not vs),
                ch + " last": vs[-1] if vs else np.nan,
                ch + " mean": sum(vs) / len(vs) if vs else np.nan,
                ch + " change": vs[-1] - vs[0] if len(vs) > 1 else np.nan,
            }
        )
    return result


def outcome(r):
    if r["event"] is not None and r["event"] <= CUTOFF:
        return None, "Early event"
    if r["follow"] < END:
        return None, "Short follow-up"
    return int(r["event"] is not None and CUTOFF < r["event"] <= END), ""


class Scenario:
    def __init__(self, seed, records=None):
        self.seed = seed
        self.rows = sorted(
            generate(seed) if records is None else records,
            key=lambda r: (r["start"], r["id"]),
        )
        check(
            len({r["id"] for r in self.rows}) == len(self.rows),
            "Duplicate encounter IDs.",
        )
        self.key = digest([config(seed), self.rows])
        self.x = pd.DataFrame([extract(r["obs"]) for r in self.rows])
        self.times = np.array([r["start"] for r in self.rows])
        self.people = np.array([r["person"] for r in self.rows])
        self.y = np.array(
            [outcome(r)[0] if outcome(r)[0] != None else -1 for r in self.rows]
        )
        self.status = []
        self.parts = {p: [] for p in ("Train", "Validation", "Final")}
        bounds = [self.times[int(len(self.rows) * f)] for f in (0.6, 0.8)]
        self.raw_counts = dict(
            zip(
                self.parts,
                np.bincount(
                    np.searchsorted(bounds, self.times, side="right"), minlength=3
                ),
            )
        )
        seen = set()
        current = set()
        part = 0
        for i, r in enumerate(self.rows):
            while part < 2 and self.times[i] >= bounds[part]:
                seen.update(current)
                current.clear()
                part += 1
            why = outcome(r)[1]
            if not why and part < 2 and self.times[i] + END >= bounds[part]:
                why = "Boundary purge"
            if not why and r["person"] in seen:
                why = "Repeat purge"
            if not why:
                why = list(self.parts)[part]
                self.parts[why].append(i)
                current.add(r["person"])
            self.status.append(why)
        self.parts = {p: np.array(v, dtype=int) for p, v in self.parts.items()}
        arrays = list(self.parts.values())
        for j, a in enumerate(arrays):
            for b in arrays[j + 1 :]:
                check(not set(self.people[a]) & set(self.people[b]), "Person overlap.")
                if len(a) and len(b):
                    check(
                        self.times[a].max() + END < self.times[b].min(),
                        "Boundary overlap.",
                    )

    def folds(self):
        ids = self.parts["Train"]
        blocks = np.array_split(np.unique(self.times[ids]), 4)
        for block in blocks[1:]:
            if not len(block):
                continue
            a = ids[self.times[ids] + END < block[0]]
            b = ids[
                np.isin(self.times[ids], block)
                & ~np.isin(self.people[ids], self.people[a])
            ]
            if len(a) and len(b):
                yield a, b
