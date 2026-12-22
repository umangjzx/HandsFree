"""Train the gesture classifier on DATA/ (folder name = label) and save models/gesture_model_v2.joblib.

The original training script was never included (predict_live.py's retrain hook only said "call your
train_gesture_model.py"). v2 uses translation/scale-normalised landmarks, so it no longer depends on where the hand
sits in the frame (see EVALUATION.md). Run `python eval_gestures.py` for the held-out numbers.
"""
import os
import sys

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gesture_core import HERE, load_samples, normalized_features  # noqa: E402

OUT = os.path.join(HERE, "models", "gesture_model_v2.joblib")


def build():
    # Input is raw landmarks shaped (n, 21, 3); the pipeline normalises them itself.
    return make_pipeline(FunctionTransformer(normalized_features), StandardScaler(),
                         RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, class_weight="balanced"))


def main():
    lm, y, _ = load_samples()
    pipe = build().fit(lm, y)
    joblib.dump(pipe, OUT)
    print(f"trained on {len(y)} samples, classes {list(pipe.classes_)} -> {OUT}")


if __name__ == "__main__":
    main()
