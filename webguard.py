"""Request and input checks for the local HandsFree web app (pure functions, unit-tested).

HandsFree listens on 127.0.0.1 but it starts processes, rewrites key bindings and can open an agent that drives the
desktop. A web page you merely visit can send requests to http://127.0.0.1:5000 (cross-site requests) or trick the
browser into resolving its own hostname to 127.0.0.1 (DNS rebinding), so the server must check who is asking.
"""
import re
from urllib.parse import urlparse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
GESTURE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
MODIFIERS = {"ctrl", "shift", "alt"}
KEYS = (
    {chr(c) for c in range(ord("a"), ord("z") + 1)} | {str(d) for d in range(10)} | {f"f{i}" for i in range(1, 13)}
    | {"up", "down", "left", "right", "space", "enter", "tab", "esc", "backspace", "delete", "home", "end", "pageup", "pagedown"}
)
BLOCKED_COMBOS = {frozenset({"alt", "f4"}), frozenset({"ctrl", "alt", "delete"}), frozenset({"ctrl", "shift", "esc"})}


def host_ok(host_header):
    """Reject DNS-rebinding: the Host header must be a loopback name."""
    host = (host_header or "").lower()
    name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
    return name in LOCAL_HOSTS


def origin_ok(headers):
    """Reject requests initiated by other sites. Same-origin and non-browser clients (curl, tests) pass."""
    if (headers.get("Sec-Fetch-Site") or "").lower() == "cross-site":
        return False
    origin = headers.get("Origin")
    if origin and origin != "null":
        return host_ok(urlparse(origin).netloc)
    if origin == "null":
        return False
    return True


def valid_gesture_name(name):
    return isinstance(name, str) and bool(GESTURE_NAME_RE.match(name))


def normalise_key_combo(text):
    """'Ctrl+Z' -> 'ctrl+z'. Returns None unless it is up to two modifiers plus one allowed key and not a blocked combo."""
    if not isinstance(text, str) or len(text) > 40:
        return None
    parts = [p.strip().lower() for p in text.split("+")]
    if not parts or any(not p for p in parts):
        return None
    *mods, key = parts
    if key not in KEYS or len(mods) > 2 or len(set(mods)) != len(mods) or any(m not in MODIFIERS for m in mods):
        return None
    if frozenset(mods + [key]) in BLOCKED_COMBOS:
        return None
    return "+".join(mods + [key])


def valid_voice_variants(variants):
    return (isinstance(variants, list) and 1 <= len(variants) <= 20
            and all(isinstance(v, str) and 1 <= len(v.strip()) <= 60 for v in variants))
