# Gesture classifier: honest evaluation

Reproduce: `python eval_gestures.py` (from this folder). Raw numbers: `results/gesture_eval.json`.

## Data
654 single-frame samples (21 landmarks x 3) in `DATA/<class>/*.json`: down 107, left 85, none 8, redo 97, right 76, stop 139, undo 80, up 62.
Each class is essentially **one continuous recording** (consecutive, near-identical frames), and there is one person, one camera, one session.

**Label problem found:** 78 of the 80 files in `DATA/undo/` have `"label": "none"` inside the JSON. Their landmarks are far from the real `none`
class (closest to `redo`), so the JSON field is a recording error. The folder name is used as the label (the shipped model was trained that way).
`none` has only 8 samples, so its recall (0.88) is 7 of 8 and not a reliable figure.

## Method
* Majority-class baseline: 0.213.
* Random 5-fold CV: 0.991. **Not trustworthy**: neighbouring frames land in both train and test.
* Blocked 5-fold CV: each class is cut into 5 contiguous time slices, one slice per fold. This is the number to believe.
* Robustness: shift all landmarks by +0.15 (hand held elsewhere in the frame), scale 0.7x / 1.3x (hand farther / closer).

## Results (blocked CV)
| features | accuracy | macro-F1 | shift +0.15 | shrink 0.7 | grow 1.3 |
|---|---|---|---|---|---|
| raw landmarks (original model's inputs) | 0.911 | 0.915 | **0.402** | 0.840 | 0.913 |
| normalised (v2, `train.py`) | 0.919 | 0.906 | **0.919** | 0.892 | 0.902 |

Weak classes with v2: `up` recall 0.56 (it is confused with other open-hand poses), `down` 0.87. With raw features `right` is 0.71 and `left` 0.81.

## What this means
* The original model's 99.8% on its own data says nothing; held-out it is about 91%, and it **collapses to 40% if the hand is held a little off
  where it was recorded**. A different seat, camera angle or person will do this.
* v2 (wrist-centred, scale-normalised) removes the position dependence at no accuracy cost (0.919 vs 0.911). It does **not** fix generalisation to
  new people or cameras: that cannot be measured with one recording session. More people, lighting and backgrounds are the real next step.
* Acting on every frame at confidence >= 0.3 (the original behaviour, ~15 key presses/second) was replaced by `GestureDecider`:
  4 consecutive frames agreeing, confidence >= 0.6, 0.8 s cooldown per gesture, `none` never acts. This is unit-tested but the thresholds were
  chosen by reasoning, not tuned on live use.

## Not measured
Live webcam latency, voice recognition (the Vosk model and `commands.json` are not in the repo), the LLM desktop agent (needs a local Ollama model).
