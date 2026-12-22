import json
import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTIVE = os.path.join(ROOT, "virtual-controlls", "adaptive-ai")
for p in (ROOT, ADAPTIVE, os.path.join(ROOT, "Agentic-AI")):
    sys.path.insert(0, p)

import app as paraso  # noqa: E402
import safety  # noqa: E402
import webguard  # noqa: E402
from gesture_core import GestureDecider, normalized_features, resolve_key  # noqa: E402


# ------------------------------------------------------------------ webguard
@pytest.mark.parametrize("host,ok", [("127.0.0.1:5000", True), ("localhost:5000", True), ("localhost", True), ("[::1]:5000", True),
                                     ("evil.example", False), ("evil.example:5000", False), ("127.0.0.1.evil.example", False), ("", False)])
def test_host_check(host, ok):
    assert webguard.host_ok(host) is ok


@pytest.mark.parametrize("headers,ok", [({}, True), ({"Origin": "http://127.0.0.1:5000"}, True), ({"Origin": "http://localhost:5000"}, True),
                                        ({"Origin": "https://evil.example"}, False), ({"Origin": "null"}, False),
                                        ({"Sec-Fetch-Site": "cross-site"}, False), ({"Sec-Fetch-Site": "same-origin"}, True)])
def test_origin_check(headers, ok):
    assert webguard.origin_ok(headers) is ok


@pytest.mark.parametrize("text,expected", [("Ctrl+Z", "ctrl+z"), ("a", "a"), ("f5", "f5"), ("shift+ctrl+left", "shift+ctrl+left"),
                                           ("alt+f4", None), ("ctrl+alt+delete", None), ("win+r", None), ("ctrl+alt+shift+a", None),
                                           ("ctrl+ctrl+a", None), ("a;b", None), ("", None), ("ctrl+", None), (5, None), ("x" * 50, None)])
def test_key_combos(text, expected):
    assert webguard.normalise_key_combo(text) == expected


def test_gesture_names_and_variants():
    assert webguard.valid_gesture_name("thumbs_up") and not any(webguard.valid_gesture_name(n) for n in ("../x", "Up", "1a", "", "a" * 33, "a b", None))
    assert webguard.valid_voice_variants(["open file"]) and not webguard.valid_voice_variants([]) and not webguard.valid_voice_variants(["x" * 61])


# ------------------------------------------------------------------ Flask app
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(paraso, "MAPPINGS_FILE", str(tmp_path / "maps.json"))
    monkeypatch.setattr(paraso, "GESTURES_FILE", str(tmp_path / "gestures.json"))
    monkeypatch.setattr(paraso, "VOICE_COMMANDS_FILE", str(tmp_path / "voice.json"))
    started = []
    monkeypatch.setattr(paraso.subprocess, "Popen", lambda *a, **k: started.append(a) or type("P", (), {"pid": 1})())
    paraso.STARTED_PIDS.clear()
    c = TestClient(paraso.app, base_url="http://127.0.0.1:5000")
    c.started = started
    return c


def test_pages_work_for_local_requests(client):
    assert client.get("/").status_code == 200
    assert client.get("/get_gestures").json()["status"] == "success"


def test_dns_rebinding_and_cross_site_are_blocked(client):
    assert client.get("/get_gestures", headers={"host": "evil.example"}).status_code == 403
    assert client.get("/start_air_controller", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.post("/update_mapping", json={"gesture": "up", "key": "a"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.started == []


def test_mapping_validation(client):
    ok = client.post("/update_mapping", json={"gesture": "up", "key": "Ctrl+Z"})
    assert ok.status_code == 200 and json.load(open(paraso.MAPPINGS_FILE))["up"] == "ctrl+z"
    for bad in ({"gesture": "up", "key": "alt+f4"}, {"gesture": "../x", "key": "a"}, {"gesture": "up", "key": "win+r"}):
        assert client.post("/update_mapping", json=bad).status_code == 400


def test_training_name_cannot_escape_the_data_folder(client):
    for bad in ("../../evil", "a b", "UP", "x" * 40):
        assert client.post("/start_training", json={"name": bad, "function": "f"}).status_code == 400
    assert client.started == []
    assert client.post("/start_training", json={"name": "thumbs_up", "function": "volume"}).status_code == 200
    argv = client.started[0][0]
    assert isinstance(argv, list) and argv[-2:] == ["--gesture", "thumbs_up"]


def test_voice_command_validation(client):
    assert client.post("/update_voice_command", json={"command": "open", "variants": ["open it"]}).status_code == 200
    assert client.post("/update_voice_command", json={"command": "Bad Name", "variants": ["x"]}).status_code == 400
    assert client.post("/update_voice_command", json={"command": "open", "variants": "x"}).json()["status"] == "error"  # original error style: HTTP 200 + status


def test_stop_process_only_stops_processes_paraso_started(client):
    # Used to terminate ANY pid the caller sent.
    r = client.post("/stop_process", json={"pid": os.getpid(), "type": "x"})
    assert r.status_code == 403 and psutil_alive(os.getpid())
    assert client.post("/stop_process", json={"pid": "abc"}).status_code == 400
    assert client.post("/stop_process", json={}).json()["status"] == "error"


def psutil_alive(pid):
    import psutil

    return psutil.pid_exists(pid)


def test_started_pid_is_tracked_and_docs_are_off(client):
    assert client.get("/start_prediction").json()["pid"] in paraso.STARTED_PIDS
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


# ------------------------------------------------------------------ agent input validation
@pytest.mark.parametrize("cmd", ["echo hi & del /q C:\\x", "echo hi | more", "dir > out.txt", "echo %USERPROFILE%", "whoami; whoami",
                                 "start calc", "explorer C:\\", "powershell -c 1", "echo `x`", "echo a\nrm x", "", "x" * 201])
def test_run_cmd_rejects_injection_and_non_whitelisted(cmd):
    with pytest.raises(safety.Unsafe):
        safety.safe_command_argv(cmd)


def test_run_cmd_allows_plain_commands_as_argv():
    argv = safety.safe_command_argv("ipconfig /all")
    assert argv[-2:] == ["ipconfig", "/all"] and isinstance(argv, list)


@pytest.mark.parametrize("name", ["calc", "Google Chrome", "notepad.exe", "vlc-3"])
def test_app_names_accepted(name):
    assert safety.safe_app_name(name) == name


@pytest.mark.parametrize("name", ["powershell", "CMD.exe", "..\\evil", "C:\\Windows\\x", "a", "calc & del", "x" * 61, "", None, "python"])
def test_app_names_rejected(name):
    with pytest.raises(safety.Unsafe):
        safety.safe_app_name(name)


def test_open_targets(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("x")
    assert safety.safe_open_target("https://example.com/a?b=1") == ("url", "https://example.com/a?b=1")
    assert safety.safe_open_target(str(f))[0] == "path"
    exe = tmp_path / "run.exe"
    exe.write_text("x")
    for bad in ("file:///C:/Windows/system32/calc.exe", "ms-camera:", "javascript:alert(1)", str(exe), str(tmp_path / "missing.txt"), "", "ftp://x/y"):
        with pytest.raises(safety.Unsafe):
            safety.safe_open_target(bad)


# ------------------------------------------------------------------ gesture logic
def hand(seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (21, 3))


def test_normalised_features_ignore_position_and_size():
    h = hand()[None]
    moved = h.copy()
    moved = moved * 1.8; moved[:, :, :2] += np.array([0.3, -0.2])  # hand twice as close (all axes scale) and moved
    assert np.allclose(normalized_features(h), normalized_features(moved), atol=1e-6)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_decider_needs_consecutive_confident_frames():
    clk = Clock()
    d = GestureDecider(needed=3, min_conf=0.6, cooldown=1.0, clock=clk)
    assert [d.update("up", 0.9) for _ in range(3)] == [None, None, "up"]
    assert d.update("up", 0.9) is None  # cooldown: held hand does not repeat keys
    clk.t = 1.5
    assert d.update("up", 0.9) == "up"


def test_decider_resets_on_change_or_low_confidence_and_ignores_none():
    clk = Clock()
    d = GestureDecider(needed=3, min_conf=0.6, cooldown=0.5, clock=clk)
    d.update("up", 0.9)
    d.update("up", 0.9)
    assert d.update("down", 0.9) is None  # changed label restarts the run
    d.update("down", 0.9)
    assert d.update("down", 0.3) is None  # low confidence restarts it too
    assert [d.update("none", 0.99) for _ in range(6)] == [None] * 6  # "none" never acts


def test_key_mapping_resolution():
    norm = webguard.normalise_key_combo
    assert resolve_key("undo", {}, norm) == "ctrl+z"
    assert resolve_key("up", {"up": "Shift+A"}, norm) == "shift+a"
    assert resolve_key("up", {"up": "alt+f4"}, norm) == "up"  # invalid hand-edited mapping falls back to the default
    assert resolve_key("none", {}, norm) is None


def test_v2_model_loads_and_is_shift_invariant():
    import joblib

    path = os.path.join(ADAPTIVE, "models", "gesture_model_v2.joblib")
    if not os.path.exists(path):
        pytest.skip("run `python virtual-controlls/adaptive-ai/train.py` first")
    pipe = joblib.load(path)
    assert set(map(str, pipe.classes_)) == {"up", "down", "left", "right", "stop", "undo", "redo", "none"}
    from gesture_core import load_samples

    lm, y, _ = load_samples()
    shifted = lm.copy()
    shifted[:, :, :2] += 0.15
    agree = (pipe.predict(lm) == pipe.predict(shifted)).mean()
    assert agree == 1.0
