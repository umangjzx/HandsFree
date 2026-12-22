"""HandsFree web control panel (FastAPI). Run: python app.py  ->  http://127.0.0.1:5000  (API docs are disabled on purpose)."""
import json
import logging
import os
import subprocess
import sys
import time
from typing import Any

import psutil
from fastapi import Body, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

import webguard

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# No /docs, /redoc or /openapi.json: this app starts processes on the user's machine, so don't advertise it.
app = FastAPI(title="HandsFree", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def guard_local_only(request: Request, call_next):
    """Block DNS-rebinding (non-loopback Host) and cross-site requests; see webguard.py."""
    if not webguard.host_ok(request.headers.get("host", "")) or not webguard.origin_ok(request.headers):
        return JSONResponse({"status": "error", "message": "Forbidden"}, status_code=403)
    return await call_next(request)


# Global variables for voice processes
voice_command_process = None
voice_transcription_process = None
# PIDs this server started. /stop_process used to terminate ANY pid the caller sent; now only these.
STARTED_PIDS: set[int] = set()

# Get the workspace root directory and script paths
WORKSPACE_ROOT = os.path.abspath(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.join(WORKSPACE_ROOT, "virtual-controlls", "adaptive-ai")
COLLECT_SCRIPT = os.path.join(SCRIPTS_DIR, "collect_gestures.py")
PREDICT_SCRIPT = os.path.join(SCRIPTS_DIR, "predict_live.py")
GESTURES_FILE = os.path.join(SCRIPTS_DIR, "custom_gestures.json")
MAPPINGS_FILE = os.path.join(SCRIPTS_DIR, "key_mappings.json")
MOUSE_CONTROLLER_SCRIPT = os.path.join(WORKSPACE_ROOT, "virtual-controlls", "edu-hcare.py")
AIR_CONTROLLER_SCRIPT = os.path.join(WORKSPACE_ROOT, "virtual-controlls", "air-controller.py")
AGENT_SCRIPT = os.path.join(WORKSPACE_ROOT, "Agentic-AI", "agent_cmds.py")
INDEX_HTML = os.path.join(WORKSPACE_ROOT, "templates", "index.html")

# Voice recognition scripts
VOICE_DIR = os.path.join(WORKSPACE_ROOT, "Agentic-AI")
VOICE_MODEL_PATH = os.path.join(VOICE_DIR, "vosk-model-small-en-us-0.15")
VOICE_COMMANDS_FILE = os.path.join(VOICE_DIR, "commands.json")

# Default commands and their descriptions
DEFAULT_COMMANDS = {
    "stop": {"function": "Stop current operation", "trained": False, "default": True},
    "left": {"function": "Navigate left (default: LEFT arrow key)", "trained": False, "default": True, "key": "LEFT"},
    "right": {"function": "Navigate right (default: RIGHT arrow key)", "trained": False, "default": True, "key": "RIGHT"},
    "up": {"function": "Navigate up (default: UP arrow key)", "trained": False, "default": True, "key": "UP"},
    "down": {"function": "Navigate down (default: DOWN arrow key)", "trained": False, "default": True, "key": "DOWN"},
    "none": {"function": "No action", "trained": False, "default": True},
    "undo": {"function": "Undo last action (default: CTRL+Z)", "trained": False, "default": True, "key": "CTRL+Z"},
    "redo": {"function": "Redo last action (default: CTRL+Y)", "trained": False, "default": True, "key": "CTRL+Y"},
}

# The browser UI expects the Flask response style: HTTP 200 + {"status": "error"} for runtime errors, 400 for bad input.
Body_ = Body(...)


def ok(**kw):
    return {"status": "success", **kw}


def err(message, code=200):
    return JSONResponse({"status": "error", "message": message}, status_code=code)


def _read_json(path):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def _write_json(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)


def _spawn(argv, **kw):
    proc = subprocess.Popen(argv, **kw)
    STARTED_PIDS.add(proc.pid)
    return proc


def _no_window():
    return {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}


def _terminate_tree(proc):
    for child in psutil.Process(proc.pid).children(recursive=True):
        child.terminate()
    proc.terminate()


@app.get('/')
def index():
    return FileResponse(INDEX_HTML, media_type='text/html')


@app.get('/get_voice_commands')
def get_voice_commands():
    try:
        if os.path.exists(VOICE_COMMANDS_FILE):
            return ok(commands=_read_json(VOICE_COMMANDS_FILE))
        return err("Commands file not found")
    except Exception as e:
        return err(str(e))


@app.get('/get_gestures')
def get_gestures():
    try:
        gestures = {k: dict(v) for k, v in DEFAULT_COMMANDS.items()}
        gestures.update(_read_json(GESTURES_FILE))
        for gesture_name, mapping in _read_json(MAPPINGS_FILE).items():
            if gesture_name in gestures:
                gestures[gesture_name]['key'] = mapping
        return ok(gestures=gestures)
    except Exception as e:
        return err(str(e))


@app.post('/update_mapping')
def update_mapping(data: dict[str, Any] = Body_):
    try:
        gesture_name = data.get('gesture')
        new_key = data.get('key')
        if not gesture_name or not new_key:
            return err("Gesture name and key mapping are required")
        if not webguard.valid_gesture_name(gesture_name):
            return err("Invalid gesture name", 400)
        new_key = webguard.normalise_key_combo(new_key)
        if new_key is None:
            return err("Key must be like 'a', 'f5' or 'ctrl+z' (up to two modifiers; "
                       "system shortcuts such as alt+f4 are not allowed)", 400)
        mappings = _read_json(MAPPINGS_FILE)
        mappings[gesture_name] = new_key
        _write_json(MAPPINGS_FILE, mappings)
        return ok(message=f"Updated key mapping for {gesture_name} to {new_key}")
    except Exception as e:
        return err(str(e))


@app.post('/start_training')
def start_training(gesture_data: dict[str, Any] = Body_):
    try:
        gesture_name = gesture_data.get('name', '').strip()
        gesture_function = gesture_data.get('function', '').strip()
        if not gesture_name or not gesture_function:
            return err("Gesture name and function are required")
        if not webguard.valid_gesture_name(gesture_name) or len(gesture_function) > 200:
            return err("Gesture name must be lowercase letters, digits or _ (max 32, starting with a letter)", 400)

        gestures = _read_json(GESTURES_FILE)
        gestures[gesture_name] = {"function": gesture_function, "trained": False, "default": False}
        _write_json(GESTURES_FILE, gestures)

        _spawn([sys.executable, COLLECT_SCRIPT, "--gesture", gesture_name],
               stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=SCRIPTS_DIR)
        logger.info(f"Started training process for gesture: {gesture_name}")
        return ok(message=f"Training process started for gesture: {gesture_name}")
    except Exception as e:
        logger.error(f"Error starting training: {e}")
        return err(str(e))


@app.get('/start_prediction')
def start_prediction():
    try:
        process = _spawn([sys.executable, PREDICT_SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=SCRIPTS_DIR)
        logger.info(f"Started prediction process with PID: {process.pid}")
        return ok(message="Prediction process started", pid=process.pid)
    except Exception as e:
        logger.error(f"Error starting prediction: {e}")
        return err(str(e))


@app.api_route('/start_mouse_controller', methods=['GET', 'POST'])
def start_mouse_controller():
    try:
        if not os.path.exists(MOUSE_CONTROLLER_SCRIPT):
            logger.error(f"Mouse controller script not found at: {MOUSE_CONTROLLER_SCRIPT}")
            return err(f'Mouse controller script not found at: {MOUSE_CONTROLLER_SCRIPT}')
        process = _spawn([sys.executable, MOUSE_CONTROLLER_SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, cwd=os.path.dirname(MOUSE_CONTROLLER_SCRIPT), **_no_window())
        logger.info(f"Started mouse controller process with PID: {process.pid}")
        return ok(message='Mouse controller started', pid=process.pid)
    except Exception as e:
        logger.error(f"Error starting mouse controller: {e}")
        return err(f'Error starting mouse controller: {e}')


@app.api_route('/start_air_controller', methods=['GET', 'POST'])
def start_air_controller():
    try:
        if not os.path.exists(AIR_CONTROLLER_SCRIPT):
            logger.warning(f"Air controller script not found at: {AIR_CONTROLLER_SCRIPT}, falling back to mouse controller")
            os.makedirs(os.path.dirname(AIR_CONTROLLER_SCRIPT), exist_ok=True)
            with open(MOUSE_CONTROLLER_SCRIPT, 'r', encoding='utf-8') as src, open(AIR_CONTROLLER_SCRIPT, 'w', encoding='utf-8') as dst:
                dst.write(src.read())
        process = _spawn([sys.executable, AIR_CONTROLLER_SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, cwd=os.path.dirname(AIR_CONTROLLER_SCRIPT), **_no_window())
        logger.info(f"Started air controller process with PID: {process.pid}")
        return ok(message='Air controller started for gaming', pid=process.pid)
    except Exception as e:
        logger.error(f"Error starting air controller: {e}")
        return err(f'Error starting air controller: {e}')


@app.api_route('/open_agent', methods=['GET', 'POST'])
def open_agent():
    try:
        if not os.path.exists(AGENT_SCRIPT):
            logger.error(f"Agent script not found at: {AGENT_SCRIPT}")
            return err(f'Agent script not found at: {AGENT_SCRIPT}')
        python_cmd = sys.executable
        if os.name == 'nt':  # show a console so the user can talk to the agent
            cmd = f'start "Agent Console" cmd /k ""cd /d "{os.path.dirname(AGENT_SCRIPT)}" && "{python_cmd}" agent_cmds.py""'
            process = _spawn(cmd, shell=True)
        else:
            process = _spawn([python_cmd, AGENT_SCRIPT], cwd=os.path.dirname(AGENT_SCRIPT))
        logger.info(f"Started agent process with PID: {process.pid}")
        return ok(message='Agent script opened in new console window', pid=process.pid)
    except Exception as e:
        logger.error(f"Error opening agent script: {e}")
        return err(f'Error opening agent script: {e}')


@app.get('/start_voice_command')
def start_voice_command():
    global voice_command_process
    try:
        if not os.path.exists(VOICE_MODEL_PATH):
            return err(f"Voice model not found at: {VOICE_MODEL_PATH}")
        if voice_command_process and voice_command_process.poll() is None:
            _terminate_tree(voice_command_process)
        voice_command_process = _spawn([sys.executable, os.path.join(VOICE_DIR, "final-model.py")],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=VOICE_DIR)
        logger.info(f"Started voice command process with PID: {voice_command_process.pid}")
        return ok(message="Voice command process started", pid=voice_command_process.pid)
    except Exception as e:
        logger.error(f"Error starting voice command: {e}")
        return err(str(e))


@app.get('/start_voice_transcription')
def start_voice_transcription():
    global voice_transcription_process
    try:
        if voice_transcription_process and voice_transcription_process.poll() is None:
            try:
                _terminate_tree(voice_transcription_process)
                time.sleep(1)
            except Exception as e:
                logger.error(f"Error stopping existing voice transcription process: {e}")
        voice_transcription_process = _spawn([sys.executable, os.path.join(VOICE_DIR, "simple_voice_typing.py")],
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=VOICE_DIR,
                                             **_no_window())
        logger.info(f"Started voice typing process with PID: {voice_transcription_process.pid}")
        return ok(message="Voice typing process started. Click in a text area and start speaking.",
                  pid=voice_transcription_process.pid)
    except Exception as e:
        logger.error(f"Error starting voice typing: {e}")
        return err(str(e))


@app.post('/stop_process')
def stop_process(data: dict[str, Any] = Body_):
    global voice_command_process, voice_transcription_process
    try:
        pid = data.get('pid')
        process_type = data.get('type', 'unknown')
        if not pid:
            return err("Process ID is required")
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return err("Invalid process ID", 400)
        # Only processes this server started. Previously any PID was accepted, so a request could kill any process.
        if pid not in STARTED_PIDS:
            return err(f"Process {pid} was not started by HandsFree", 403)

        logger.info(f"Attempting to stop {process_type} process with PID: {pid}")
        try:
            process = psutil.Process(pid)
            try:
                for child in process.children(recursive=True):
                    try:
                        child.terminate()
                    except Exception:
                        try:
                            child.kill()
                        except Exception as kill_e:
                            logger.error(f"Failed to kill child process {child.pid}: {kill_e}")
                process.terminate()
                process.wait(timeout=3)
            except psutil.TimeoutExpired:
                logger.warning(f"Process {pid} did not terminate gracefully, killing")
                process.kill()
                process.wait(timeout=3)
            STARTED_PIDS.discard(pid)
            if process_type == 'voice_command' and voice_command_process and voice_command_process.pid == pid:
                voice_command_process = None
            elif process_type == 'voice_transcription' and voice_transcription_process and voice_transcription_process.pid == pid:
                voice_transcription_process = None
            return ok(message=f"Process {pid} stopped successfully")
        except psutil.NoSuchProcess:
            STARTED_PIDS.discard(pid)
            return ok(message=f"Process {pid} does not exist or was already terminated")
        except psutil.AccessDenied as e:
            logger.error(f"Access denied when stopping process {pid}: {e}")
            return err(f"Access denied when stopping process {pid}.")
        except Exception as e:
            logger.error(f"Error stopping process {pid}: {e}")
            return err(f"Error stopping process {pid}: {e}")
    except Exception as e:
        logger.error(f"Error processing stop request: {e}")
        return err(f"Error processing stop request: {e}")


@app.get('/stop_all_voice_processes')
def stop_all_voice_processes():
    global voice_command_process, voice_transcription_process
    try:
        stopped = 0
        for name in ("voice_command_process", "voice_transcription_process"):
            proc = globals()[name]
            if proc and proc.poll() is None:
                try:
                    _terminate_tree(proc)
                    STARTED_PIDS.discard(proc.pid)
                    globals()[name] = None
                    stopped += 1
                except Exception as e:
                    logger.error(f"Error stopping {name}: {e}")
        return ok(message=f"Stopped {stopped} voice processes")
    except Exception as e:
        logger.error(f"Error stopping voice processes: {e}")
        return err(str(e))


@app.post('/update_voice_command')
def update_voice_command(data: dict[str, Any] = Body_):
    try:
        command_key = data.get('command')
        variants = data.get('variants')
        if not command_key or not variants or not isinstance(variants, list):
            return err("Command key and variants list are required")
        if not webguard.valid_gesture_name(command_key) or not webguard.valid_voice_variants(variants):
            return err("Invalid command or variants", 400)
        commands = _read_json(VOICE_COMMANDS_FILE)
        commands[command_key] = variants
        _write_json(VOICE_COMMANDS_FILE, commands)
        return ok(message=f"Updated voice command '{command_key}'")
    except Exception as e:
        return err(str(e))


if __name__ == '__main__':
    import uvicorn

    logger.info("Starting HandsFree - Professional Gesture Control Interface")
    logger.info("Access the application at http://127.0.0.1:5000")
    # Bound to loopback only. HANDSFREE_DEBUG=1 adds auto-reload.
    uvicorn.run("app:app" if os.environ.get('HANDSFREE_DEBUG') == '1' else app, host='127.0.0.1', port=5000,
                reload=os.environ.get('HANDSFREE_DEBUG') == '1')
