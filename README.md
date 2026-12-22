# HandsFree

Desktop control by hand gestures (MediaPipe hand landmarks plus a scikit-learn classifier), optional voice commands, and an optional local-LLM desktop agent (Ollama), started from a FastAPI control panel. Formerly named Paraso.

## What works and what is unverified

- **Verified:** the web app routes and request guard, input validation, the gesture decision logic, the agent safety checks, and model training/evaluation. `python -m pytest tests -q` gives 70 passed (no webcam or microphone needed).
- **Not verified:** live webcam prediction, voice commands, the Ollama-driven agent (`Agentic-AI/agent_cmds.py`), `virtual-controlls/air-controller.py` and `virtual-controlls/edu-hcare.py`. These need hardware or services that were not tested.
- **Voice features are incomplete in this repository:** see [Known limitations](#known-limitations).

## Measured results

Gesture classifier, 654 samples, 8 classes (`down`, `left`, `none`, `redo`, `right`, `stop`, `undo`, `up`). Source: [`EVALUATION.md`](virtual-controlls/adaptive-ai/EVALUATION.md) and `virtual-controlls/adaptive-ai/results/gesture_eval.json`; reproduce with `eval_gestures.py`.

| Features | Blocked-CV accuracy | Macro-F1 | Hand shifted +0.15 |
|---|---|---|---|
| Raw landmarks (original model's inputs) | 0.911 | 0.915 | 0.402 |
| Normalised, wrist-centred and scaled (v2, `train.py`) | 0.919 | 0.906 | 0.919 |

- Majority-class baseline: 0.213.
- Random 5-fold CV gives 0.991, but neighbouring frames land in both train and test, so it is not a trustworthy figure. The blocked-CV numbers above cut each class into contiguous time slices.
- Weakest class with v2: `up`, recall 0.56. `none` has only 8 samples.
- All data comes from one person in one session. These numbers do not show how it performs for other people, cameras or lighting.

## Architecture

```mermaid
flowchart LR
    browser["Browser UI<br/>templates/index.html + js/script.js"]
    subgraph web["FastAPI app on 127.0.0.1:5000"]
        app["app.py<br/>routes and process manager"]
        guard["webguard.py<br/>Host/Origin check,<br/>input validation"]
    end
    subgraph gest["virtual-controlls/adaptive-ai"]
        collect["collect_gestures.py"]
        train["train.py"]
        predict["predict_live.py"]
        core["gesture_core.py<br/>GestureDecider, load_samples,<br/>resolve_key"]
    end
    subgraph ctl["virtual-controlls"]
        air["air-controller.py"]
        mouse["edu-hcare.py<br/>mouse controller"]
    end
    subgraph agent["Agentic-AI"]
        cmds["agent_cmds.py<br/>voice agent"]
        safety["safety.py<br/>Unsafe checks"]
    end
    data[("DATA/ gesture samples")]
    models[("models/ gesture_model_v2.joblib,<br/>gesture_model.pkl, scaler.pkl")]
    cfg[("custom_gestures.json,<br/>key_mappings.json")]
    ollama["Ollama chat API<br/>localhost 11434"]
    os_in["Keyboard and mouse input<br/>pyautogui, autopy"]
    browser -->|"HTTP JSON"| app
    app --- guard
    app -->|"subprocess.Popen"| collect
    app -->|"subprocess.Popen"| predict
    app -->|"subprocess.Popen"| air
    app -->|"subprocess.Popen"| mouse
    app -->|"subprocess.Popen"| cmds
    app <-->|"read and write"| cfg
    collect --> data
    data --> train
    train --> models
    models --> predict
    core -.-> train
    core -.-> predict
    cfg --> predict
    predict --> os_in
    air --> os_in
    mouse --> os_in
    cmds --> safety
    cmds -->|"requests.post"| ollama
    cmds -->|"validated tool actions"| os_in
```

- **Web app and guard:** `app.py` (routes such as `/start_prediction`, `/start_training`, `/start_air_controller`, `/open_agent`, `/update_mapping`) and `webguard.py` (loopback Host check, cross-site Origin check, gesture-name and key-combo validation). UI is in `templates/`.
- **Gesture pipeline:** `virtual-controlls/adaptive-ai/` (`collect_gestures.py` writes `DATA/`, `train.py` writes `models/gesture_model_v2.joblib`, `predict_live.py` runs the webcam loop and presses keys, `gesture_core.py` holds `GestureDecider`).
- **Controllers:** `virtual-controlls/air-controller.py` and `virtual-controlls/edu-hcare.py`, started as separate processes by `app.py`.
- **Voice agent:** `Agentic-AI/agent_cmds.py` (speech recognition, "hey jarvis" wake phrase, tool calls) with input validation in `Agentic-AI/safety.py`; the model is served by Ollama (`Agentic-AI/Modelfile`).
- **State files:** `virtual-controlls/adaptive-ai/custom_gestures.json` and `key_mappings.json`, read and written by the web app.

## Quick start

Requires Python and a webcam for gestures. The pinned `scikit-learn==1.6.1` matches the bundled models. `autopy` (used only by `air-controller.py`) needs a build toolchain and may not install on newer Python versions.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on other systems: source .venv/bin/activate
pip install -r requirements.txt
python app.py                    # control panel at http://127.0.0.1:5000
```

Train, evaluate and test:

```bash
python virtual-controlls/adaptive-ai/train.py                  # builds models/gesture_model_v2.joblib
cd virtual-controlls/adaptive-ai && python eval_gestures.py    # prints held-out numbers, writes results/gesture_eval.json
python -m pytest tests -q
```

`predict_live.py` uses `models/gesture_model_v2.joblib` when it exists and otherwise falls back to the original `gesture_model.pkl` plus scaler. A gesture triggers a key press only after 4 consecutive frames agree with confidence of at least 0.6, followed by a 0.8 s cooldown per gesture; `none` never triggers anything (`GestureDecider` in `gesture_core.py`).

The desktop agent additionally needs `pip install -r Agentic-AI/requirements.txt` and a local Ollama model (`Agentic-AI/Modelfile` is based on `gemma3:1b`; its default URL is `http://localhost:11434/api/chat`, overridable with `OLLAMA_URL`). `Agentic-AI/agent_cmds.py` listens for the wake phrase "hey jarvis". This path is not verified.

## Configuration

**Key mappings:** `virtual-controlls/adaptive-ai/key_mappings.json` maps a gesture name to a key combination. It ships empty (`{}`), which means the defaults apply: `up`, `down`, `left`, `right`, `ctrl+z` (undo), `ctrl+y` (redo), `q` (stop). The web UI writes this file, and `predict_live.py` reads it.

```json
{ "left": "a", "right": "d", "undo": "ctrl+z" }
```

Allowed combinations: up to two modifiers (`ctrl`, `shift`, `alt`) plus one key, where the key is a letter, digit, `f1` to `f12`, or one of `up down left right space enter tab esc backspace delete home end pageup pagedown`. `alt+f4`, `ctrl+alt+delete` and `ctrl+shift+esc` are refused (`webguard.py`). Invalid entries in a hand-edited file fall back to the default.

**`HANDSFREE_DEBUG=1`** turns on uvicorn auto-reload. It is off by default.

## Security model

- The server binds to `127.0.0.1:5000` only.
- `webguard.py` rejects requests whose `Host` is not loopback (DNS rebinding) and cross-site requests (`Sec-Fetch-Site` / `Origin`).
- API docs (`/docs`, `/redoc`, `/openapi.json`) are disabled.
- `/stop_process` only stops processes this server started.
- Gesture names, key combos and voice-command variants are validated before use.
- Agent (`Agentic-AI/safety.py`): `run_cmd` rejects shell metacharacters, runs only allow-listed commands and does not pass the string through a shell; application names and open targets are validated (no paths, scripts, executables or URI schemes); `run_cmd`, `open_path` and `open_any_app` always ask for confirmation, even with auto-run on.


## Project layout

```
app.py                      FastAPI app, process manager (uvicorn, 127.0.0.1:5000)
webguard.py                 Host/Origin checks, key-combo and name validation
requirements.txt
install_mediapipe.py        MediaPipe install helper
templates/                  control panel (index.html, css/, js/)
tests/test_paraso.py        pytest suite (70 tests)
Agentic-AI/                 Ollama desktop agent: agent_cmds.py, safety.py, Modelfile, requirements.txt
virtual-controlls/
  air-controller.py         air controller (hardware, not verified)
  edu-hcare.py              mouse controller (hardware, not verified)
  adaptive-ai/
    DATA/<gesture>/         training samples (JSON landmarks)
    models/                 gesture_model_v2.joblib, gesture_model.pkl, scaler.pkl, label_encoder.pkl
    collect_gestures.py     record samples for a gesture
    train.py                train v2 model
    eval_gestures.py        blocked-CV evaluation
    predict_live.py         webcam loop, presses keys
    gesture_core.py         GestureDecider, sample loading, key resolution
    train_gesture_model.py  original training script
    EVALUATION.md, results/gesture_eval.json
```

## Known limitations

- **Missing voice files.** `app.py` launches `Agentic-AI/final-model.py` and `Agentic-AI/simple_voice_typing.py` and expects `Agentic-AI/vosk-model-small-en-us-0.15/` and `Agentic-AI/commands.json`. None of these are in the repository, so the voice-command and voice-typing buttons do not work until you supply them.
- **Training data is from one person and one session**, recorded as consecutive near-identical frames.
- **Mislabelled files:** 78 of the 80 files in `DATA/undo/` have `"label": "none"` in the JSON. The folder name is used as the label, as it was for the shipped model.
- **`train_gesture_model.py` overwrites the shipped `gesture_model.pkl`, `scaler.pkl` and `label_encoder.pkl`** (run it from the project root only if you mean to); prefer `train.py`. The `gesture_model.pkl` directly in `virtual-controlls/adaptive-ai/` is separate from the one in `models/`.
- The `GestureDecider` thresholds were chosen by reasoning, not tuned on live use.
- Hardware-only scripts (`air-controller.py`, `edu-hcare.py`) and the Ollama agent are unverified.

## Origin and credits

HandsFree began as a team project, Codekrafters, for the Hackademia 2025 hackathon hosted by National College Jayanagar; team captain @vigneshbs33. The original repository is [vigneshbs33/29-Codekrafters](https://github.com/vigneshbs33/29-Codekrafters). This repository is maintained by @umangjzx, who evaluated the gesture model, hardened the app, ported Flask to FastAPI and added the tests.

## License

No license file is included in this repository. The original project was developed for the Hackathon above.
