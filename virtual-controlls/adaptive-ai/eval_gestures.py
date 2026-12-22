"""Honest evaluation of the gesture classifier.

The bundled samples are 100 consecutive webcam frames per gesture, so neighbouring frames are near-duplicates and a
random split leaks. This script reports (a) the leaky random split for contrast, (b) blocked cross-validation where
each fold is a contiguous time slice of every class, and (c) robustness when the hand moves or changes size.

    python eval_gestures.py
"""
import json
import os
import sys
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gesture_core import load_samples, raw_features  # noqa: E402

warnings.simplefilter("ignore")
K = 5


def model():  # same settings as the shipped model
    return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42))


def blocked_folds(y, t, k=K):
    """Fold i = the i-th contiguous time slice of every class."""
    fold = np.zeros(len(y), int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        idx = idx[np.argsort(t[idx])]
        for i, chunk in enumerate(np.array_split(idx, k)):
            fold[chunk] = i
    return fold


def perturb(lm, dx=0.0, dy=0.0, scale=1.0):
    c = lm[:, :, :2].mean(axis=1, keepdims=True)
    out = lm.copy()
    out[:, :, :2] = (lm[:, :, :2] - c) * scale + c + np.array([dx, dy])
    return out


def evaluate(lm, y, t, feats, make=None):
    make = make or model
    fold = blocked_folds(y, t)
    classes = sorted(set(y))
    pred = np.empty(len(y), object)
    robust = {name: [] for name in ("shift +0.15", "shrink x0.7", "grow x1.3")}
    for i in range(K):
        tr, te = fold != i, fold == i
        m = make().fit(feats(lm[tr]), y[tr])
        pred[te] = m.predict(feats(lm[te]))
        for name, kw in (("shift +0.15", dict(dx=0.15, dy=0.15)), ("shrink x0.7", dict(scale=0.7)), ("grow x1.3", dict(scale=1.3))):
            robust[name].append(float((m.predict(feats(perturb(lm[te], **kw))) == y[te]).mean()))
    recall = {c: float((pred[y == c] == c).mean()) for c in classes}
    return {
        "blocked_cv_accuracy": float((pred == y).mean()),
        "blocked_cv_macro_f1": float(f1_score(y, pred, average="macro")),
        "per_class_recall": recall,
        "robustness_accuracy": {k: float(np.mean(v)) for k, v in robust.items()},
        "confusion": {"labels": classes, "matrix": confusion_matrix(y, pred, labels=classes).tolist()},
    }


def main():
    lm, y, t = load_samples()
    counts = {c: int((y == c).sum()) for c in sorted(set(y))}
    out = {"samples": len(y), "per_class": counts, "majority_baseline": max(counts.values()) / len(y)}
    # (a) leaky random split, for contrast only
    from sklearn.model_selection import cross_val_predict
    p = cross_val_predict(model(), raw_features(lm), y, cv=StratifiedKFold(K, shuffle=True, random_state=0))
    out["leaky_random_cv_accuracy"] = float((p == y).mean())
    out["raw_features"] = evaluate(lm, y, t, raw_features)
    from train import build  # the exact pipeline that ships as models/gesture_model_v2.joblib
    out["normalized_features"] = evaluate(lm, y, t, lambda x: x, make=build)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "gesture_eval.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("raw_features", "normalized_features")}))
    for name in ("raw_features", "normalized_features"):
        r = out[name]
        print(f"\n{name}: blocked-CV acc {r['blocked_cv_accuracy']:.3f}  macro-F1 {r['blocked_cv_macro_f1']:.3f}")
        print("  recall:", {k: round(v, 2) for k, v in r["per_class_recall"].items()})
        print("  robustness:", {k: round(v, 3) for k, v in r["robustness_accuracy"].items()})


if __name__ == "__main__":
    main()
