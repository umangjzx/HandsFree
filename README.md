# 🚀 HandsFree - Professional Gesture & Voice Control System

> HandsFree was previously named *Paraso*.

A cutting-edge desktop automation system that combines gesture recognition, voice commands, and AI-powered automation to create an intuitive and powerful computer control experience.

## 🌟 Features

### 🤖 **Agentic AI Integration**
- **Voice-Activated AI Assistant**: `Agentic-AI/agent_cmds.py` is configured to listen for the wake phrase "hey jarvis" (needs a microphone, the Python packages listed below and an Ollama model; not verified end to end)
- **Desktop Automation**: Take screenshots, open applications, control system settings
- **Natural Language Processing**: Understand and execute complex commands
- **Persistent Console Interface**: Interactive AI agent with real-time feedback

### 🖐️ **Advanced Gesture Recognition**
- **8 Gesture Types**: Up, Down, Left, Right, Stop, Undo, Redo, None
- **Machine Learning Model**: Trained on 654 gesture samples (the `DATA/` folder in this repository)
- **Real-time Processing**: Instant gesture recognition and response
- **Customizable Mappings**: Configurable key bindings for each gesture

### 🎮 **Virtual Controls**
- **Air Controller**: Gesture-based gaming controls
- **Adaptive AI**: Self-improving gesture recognition system
- **Data Collection**: Built-in gesture training and data collection tools
- **Model Training**: Automated machine learning pipeline

### 🎨 **Modern Web Interface**
- **Responsive Design**: Works on desktop and mobile devices
- **Real-time Feedback**: Live gesture detection and status updates
- **Process Management**: Start/stop individual components
- **Professional UI**: Clean, modern interface with dark theme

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

## 🛠️ Installation

### Prerequisites
- Python 3.11 or higher
- Windows 10/11 (primary support)
- Webcam for gesture recognition
- Microphone for voice commands

### Setup Instructions

1. **Clone the Repository**
   ```bash
   git clone https://github.com/vigneshbs33/29-Codekrafters.git
   cd 29-Codekrafters
   ```

2. **Install Dependencies**
   ```bash
   # Install MediaPipe and core dependencies
   python install_mediapipe.py
   
   # Activate virtual environment
   mediapipe_env\Scripts\activate
   
   # Install additional requirements
   pip install -r requirements.txt
   pip install -r Agentic-AI/requirements.txt
   ```

3. **Install Agentic AI Dependencies**
   ```bash
   cd Agentic-AI
   pip install SpeechRecognition PyAudio pycaw mss
   cd ..
   ```

## 🚀 Usage

### Starting the Application

1. **Activate Virtual Environment**
   ```bash
   mediapipe_env\Scripts\activate
   ```

2. **Run the FastAPI Application**
   ```bash
   python app.py
   ```

3. **Access the Web Interface**
   - Open your browser and go to `http://localhost:5000`
   - The interface will show all available controls

### Using the System

#### **Gesture Controls**
- **Start Gesture Recognition**: Click "Start Gesture Recognition"
- **Available Gestures**:
  - 👆 **Up**: Navigate up or increase values
  - 👇 **Down**: Navigate down or decrease values
  - 👈 **Left**: Navigate left or previous
  - 👉 **Right**: Navigate right or next
  - ✋ **Stop**: Stop current action
  - ↩️ **Undo**: Undo last action
  - 🔄 **Redo**: Redo last action
  - 🚫 **None**: No action

#### **Voice AI Assistant**

> **Voice features need files that are not in this repository.** `app.py` launches `Agentic-AI/final-model.py` (voice commands) and `Agentic-AI/simple_voice_typing.py` (voice typing), and expects a Vosk model folder at `Agentic-AI/vosk-model-small-en-us-0.15/` and a `Agentic-AI/commands.json` file. None of these are included, so the voice-command and voice-typing buttons will not work until you add them. Only `Agentic-AI/agent_cmds.py` (the console agent) is included.

- **Activate**: Click "Call Agent (Opens Console)"
- **Wake Word**: Say "hey jarvis" to activate
- **Commands**: 
  - "take a screenshot"
  - "open chrome"
  - "increase volume"
  - "what time is it"
  - And many more...

#### **Air Controller**
- **Start**: Click "Start Air Controller"
- **Gaming Controls**: Use gestures for gaming input
- **Customizable**: Configure gesture-to-key mappings

## 📁 Project Structure

```
HandsFree/
├── app.py                          # Main FastAPI application (uvicorn, loopback only)
├── requirements.txt                # Python dependencies
├── install_mediapipe.py           # MediaPipe installation script
├── templates/                     # Web interface templates
│   ├── index.html                # Main interface
│   ├── css/                      # Stylesheets
│   └── js/                       # JavaScript files
├── Agentic-AI/                   # AI voice assistant
│   ├── agent_cmds.py            # Main AI agent script
│   ├── requirements.txt         # AI dependencies
│   └── README.md               # AI documentation
├── virtual-controlls/           # Gesture recognition system
│   ├── adaptive-ai/            # Machine learning components
│   │   ├── DATA/              # Training data
│   │   ├── models/            # Trained ML models
│   │   └── collect_gestures.py # Data collection tool
│   └── air-controller.py      # Gaming controller
```

## 🔧 Configuration

### Gesture Mappings
Edit `virtual-controlls/adaptive-ai/key_mappings.json` to customize gesture-to-key mappings:

```json
{
  "up": "w",
  "down": "s", 
  "left": "a",
  "right": "d",
  "stop": "space",
  "undo": "ctrl+z",
  "redo": "ctrl+y"
}
```

### Voice Commands
The AI agent supports natural language commands for:
- **System Control**: Volume, brightness, power management
- **Application Launch**: Open programs, websites, files
- **Screenshots**: Capture screen, specific windows, or regions
- **Information**: Time, date, system status
- **Custom Actions**: User-defined automation tasks

## 🤝 Contributing

This project is part of **Hackademia 2025 - Codekrafters** hackathon. 

### Team Information
- **Team Name**: Codekrafters
- **Team Captain**: @vigneshbs33
- **Repository**: 29-Codekrafters

### Development Guidelines
- Follow hackathon rules and guidelines
- Maintain code quality and documentation
- Test features thoroughly before committing
- Respect the 60% AI-generated code limit

## 📝 License

This project is developed for the Hackademia 2025 hackathon hosted by National College Jayanagar.

## 🎯 Future Enhancements

- [ ] Multi-language voice support
- [ ] Advanced gesture combinations
- [ ] Cloud-based AI processing
- [ ] Mobile app companion
- [ ] Integration with smart home devices
- [ ] Custom gesture training interface
- [ ] Performance optimization
- [ ] Cross-platform support

## 🐛 Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Ensure virtual environment is activated
2. **Camera Access**: Grant camera permissions to the application
3. **Microphone Issues**: Check microphone permissions and settings
4. **Gesture Recognition**: Ensure good lighting and clear hand movements

### Support
For issues and questions, please refer to the hackathon organizers or create an issue in the repository.

---

**Built by Team Codekrafters for Hackademia 2025**

## ✅ Verification and hardening notes

What was checked, and what was not. Details: [`virtual-controlls/adaptive-ai/EVALUATION.md`](virtual-controlls/adaptive-ai/EVALUATION.md).

* **Gesture accuracy** (time-blocked cross-validation, not the leaky random split): about 91.9 % with the v2 model, 21 percentage points above
  the 21 % majority baseline. The original model scored 40 % when the hand was shifted slightly in frame; v2 keeps 92 %. One person / one session of data, so
  new users may do worse. Per-class: `up` is the weakest (56 % recall).
* **Dataset issue:** most of `DATA/undo/` carries `"label": "none"` in its JSON; the folder name is treated as the truth.
* **Model files:** `virtual-controlls/adaptive-ai/models/gesture_model_v2.joblib` is built by `python virtual-controlls/adaptive-ai/train.py`.
  `predict_live.py` uses it when present and falls back to the original `gesture_model.pkl` + scaler. The old `train_gesture_model.py` must be run
  from the project root and **overwrites** the shipped `gesture_model.pkl`/`scaler.pkl`/`label_encoder.pkl`; prefer `train.py`.
  (The root-level `virtual-controlls/adaptive-ai/gesture_model.pkl` is an unused 4-class game-controller model and not what the UI uses.)
* **Fewer accidental key presses:** an action fires only after 4 consecutive confident frames, with a cooldown. Key remapping in the UI is now read by
  the predictor (it was saved but ignored before) and validated (`ctrl+z`, `f5`, ...; `alt+f4`, `win+*` etc. are refused).
* **Web app (FastAPI, ported from Flask; same routes and JSON):** `/stop_process` only stops processes this server started (it accepted any PID before); API docs are disabled; it only answers loopback `Host` headers and non-cross-site requests (blocks DNS-rebinding and drive-by requests from other websites);
  gesture names/keys/voice variants are validated; auto-reload is off unless `HANDSFREE_DEBUG=1`.
* **Desktop agent:** `run_cmd` no longer passes model output to a shell (was a first-word whitelist, so `echo hi & del ...` ran); `start`/`explorer`
  were removed from the whitelist; app names and open-targets are validated (no paths, scripts, executables or URI schemes); `run_cmd`, `open_path`
  and `open_any_app` always ask for confirmation, even with auto-run on.
* **Tests:** `pip install -r requirements.txt && python -m pytest tests -q` (68 tests, no webcam or microphone needed).
* **Not verified:** live webcam prediction, voice commands (needs the Vosk model + `commands.json`), the Ollama-driven agent, `air-controller.py`
  and `edu-hcare.py` (need hardware). `scikit-learn` is pinned to 1.6.1 because the bundled models were saved with it.
