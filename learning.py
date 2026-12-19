"""Development fitting and immutable numeric model snapshots."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import CancelledError
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from scenario import check, digest

KINDS = ["Majority", "Logistic", "Tree", "Forest"]


def metrics(y, scores, cut):
    y = np.asarray(y)
    s = np.asarray(scores)
    check(
        len(y) == len(s) > 0 and set(y) <= {0, 1},
        "Missing outcomes or empty evaluation group.",
    )
    tn, fp, fn, tp = map(int, confusion_matrix(y, s >= cut, labels=[0, 1]).ravel())
    return dict(
        n=len(y),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        positive=int(y.sum()),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        auc=float(roc_auc_score(y, s)) if len(set(y)) == 2 else None,
        workload=(tp + fp) / len(y),
    )


def train_model(kind, x, y):
    if kind == "Majority":
        return None, dict(kind=kind, score=float(np.mean(y) > 0.5))
    check(len(set(y)) == 2, "Both classes are needed for supervised fitting.")
    estimator = {
        "Logistic": LogisticRegression(
            max_iter=800, class_weight="balanced", random_state=42
        ),
        "Tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=42
        ),
        "Forest": RandomForestClassifier(
            n_estimators=48,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
        ),
    }[kind]
    m = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        estimator,
    ).fit(x, y)
    saved = dict(
        kind=kind,
        fill=m[0].statistics_.tolist(),
        mean=m[1].mean_.tolist(),
        scale=m[1].scale_.tolist(),
    )
    if kind == "Logistic":
        saved.update(
            coef=estimator.coef_[0].tolist(), bias=float(estimator.intercept_[0])
        )
    else:
        saved["trees"] = []
        for tree in estimator.estimators_ if kind == "Forest" else [estimator]:
            t = tree.tree_
            p = t.value[:, 0, 1] / t.value[:, 0, :].sum(axis=1)
            saved["trees"].append(
                [
                    a.tolist()
                    for a in [
                        t.children_left,
                        t.children_right,
                        t.feature,
                        t.threshold,
                        p,
                    ]
                ]
            )
    return m, saved


def predict(model, x):
    if model["kind"] == "Majority":
        return np.full(len(x), model["score"])
    z = (np.where(np.isnan(x), model["fill"], x) - model["mean"]) / model["scale"]
    if "coef" in model:
        return 1 / (1 + np.exp(-np.clip(z @ model["coef"] + model["bias"], -600, 600)))
    scores = np.zeros(len(x))
    z = z.astype("float32")
    for left, right, feature, cut, prob in model["trees"]:
        for i, row in enumerate(z):
            node = 0
            for _ in range(12):
                if left[node] < 0:
                    break
                node = (
                    left[node]
                    if float(row[feature[node]]) <= cut[node]
                    else right[node]
                )
            else:
                raise ValueError("Invalid tree")
            scores[i] += prob[node]
    return scores / len(model["trees"])


def train(sc, cancel=None):
    a, b = sc.parts["Train"], sc.parts["Validation"]
    check(len(a) and len(b), "Empty development group.")
    x = sc.x.to_numpy()
    y = sc.y

    def guard():
        if cancel and cancel.is_set():
            raise CancelledError()

    data = {}
    for kind in KINDS:
        folds = []
        for u, v in sc.folds():
            guard()
            if len(set(y[u])) < 2:
                continue
            _, m = train_model(kind, x[u], y[u])
            folds.append(metrics(y[v], predict(m, x[v]), 0.5))
        guard()
        native, m = train_model(kind, x[a], y[a])
        scores = predict(m, x[b])
        if native is not None:
            check(
                np.allclose(scores, native.predict_proba(x[b])[:, 1]),
                "Saved model mismatch.",
            )
        data[kind] = dict(model=m, folds=folds, scores=scores.tolist())
    guard()
    return dict(
        key=sc.key,
        seed=sc.seed,
        features=list(sc.x.columns),
        versions=[np.__version__, pd.__version__, sklearn.__version__],
        models=data,
    )


def verify(sc, run):
    check(
        sc.key == run["key"]
        and run["features"] == list(sc.x.columns)
        and list(run["models"]) == KINDS,
        "Scenario or features differ from the saved run.",
    )
    for name, item in run["models"].items():
        check(
            item["model"]["kind"] == name
            and len(item["scores"]) == len(sc.parts["Validation"]),
            "Invalid model snapshot.",
        )


def evaluate(sc, run, kind, cut):
    verify(sc, run)
    check(kind in KINDS and 0.01 <= cut <= 0.99, "Invalid frozen settings.")
    ids = sc.parts["Final"]
    scores = predict(run["models"][kind]["model"], sc.x.to_numpy()[ids])
    return dict(
        kind=kind,
        cut=cut,
        signature=digest([run, kind, cut]),
        scores=scores.tolist(),
        metrics=metrics(sc.y[ids], scores, cut),
    )


def leakage(sc):
    a, b = sc.parts["Train"], sc.parts["Validation"]
    ids = np.r_[a, b]
    x = sc.x.to_numpy()[ids].copy()
    y = sc.y[ids].copy()

    def demo(matrix):
        m, _ = train_model("Logistic", matrix[: len(a)], y[: len(a)])
        return metrics(y[len(a) :], m.predict_proba(matrix[len(a) :])[:, 1], 0.5)

    return demo(x), demo(np.column_stack((x, y)))
