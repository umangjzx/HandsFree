"""Pure, import-safe gesture logic (no camera, no key presses): features, data loading, decision rules.

predict_live.py opens the webcam at import time, which made nothing in it testable. Everything that can be
checked without hardware lives here.
"""
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "DATA")
GESTURES = ("up", "down", "left", "right", "stop", "undo", "redo", "none")


def load_samples(data_dir=DATA_DIR):
    """Return (X, y, t): landmarks (n, 21, 3), labels, timestamps; class folders sorted, files in recording order."""
    X, y, t = [], [], []
    for cls in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, cls)
        if not os.path.isdir(folder):
            continue
        for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
            lm = np.asarray(d["landmarks"], dtype=float)
            if lm.shape == (21, 3):
                X.append(lm)
                # The folder name is the label. 78 of the 80 files in DATA/undo carry "label": "none" inside the JSON,
                # but their landmarks are nothing like the real "none" class (they sit next to "redo"), so the JSON
                # field is a recording error.
                y.append(cls)
                t.append(float(d.get("timestamp", 0)))
    return np.array(X), np.array(y), np.array(t)


def raw_features(lm):
    """What the shipped model uses: the 63 raw landmark coordinates (depends on where the hand is in the frame)."""
    return np.asarray(lm, dtype=float).reshape(len(lm), -1)


def normalized_features(lm):
    """Translation- and scale-invariant: wrist at the origin, divided by wrist-to-middle-knuckle distance."""
    lm = np.asarray(lm, dtype=float)
    centred = lm - lm[:, :1, :]
    scale = np.linalg.norm(centred[:, 9, :2], axis=1)  # landmark 9 = middle-finger knuckle
    centred = centred / np.maximum(scale, 1e-6)[:, None, None]
    return centred.reshape(len(lm), -1)


class GestureDecider:
    """Turns a stream of (label, confidence) predictions into at most one action per intended gesture.

    The old loop pressed a key on every frame whose confidence was >= 0.3 (about 15 presses a second while a hand
    was held up, and 'stop' pressed 'q'). Here an action fires only when the same label wins `needed` frames in a
    row with confidence >= `min_conf`, then that label is locked out for `cooldown` seconds. 'none' never acts.
    """

    def __init__(self, needed=4, min_conf=0.6, cooldown=0.8, clock=time.monotonic):
        self.needed, self.min_conf, self.cooldown, self.clock = needed, min_conf, cooldown, clock
        self.run_label, self.run_len, self.last_fired = None, 0, {}

    def update(self, label, confidence):
        """Return the label to act on now, or None."""
        if confidence < self.min_conf:
            self.run_label, self.run_len = None, 0
            return None
        if label == self.run_label:
            self.run_len += 1
        else:
            self.run_label, self.run_len = label, 1
        if label == "none" or self.run_len < self.needed:
            return None
        now = self.clock()
        if now - self.last_fired.get(label, -1e9) < self.cooldown:
            return None
        self.last_fired[label] = now
        return label


DEFAULT_KEYS = {"up": "up", "down": "down", "left": "left", "right": "right", "undo": "ctrl+z", "redo": "ctrl+y", "stop": "q"}


def resolve_key(gesture, mappings, normalise):
    """Key combination for a gesture: the user's mapping if it is valid, else the default, else None.

    `mappings` is key_mappings.json (written by the web UI). It used to be saved but never read, so remapping
    did nothing. `normalise` is webguard.normalise_key_combo, so a hand-edited file cannot inject odd keys.
    """
    custom = normalise((mappings or {}).get(gesture)) if isinstance((mappings or {}).get(gesture), str) else None
    return custom or DEFAULT_KEYS.get(gesture)
