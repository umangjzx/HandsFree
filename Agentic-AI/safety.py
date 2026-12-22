"""Input validation for the agent's system-touching tools. Pure functions, no side effects, unit-tested.

The model's output (and mis-heard speech) decides what these tools receive, so nothing here trusts it.
"""
import os
import re
import shlex

# Only the *first word* of a command used to be checked, then the whole string went to a shell, so
# "echo hi & del ..." passed. Now: no shell metacharacters at all, and the command runs as an argument list.
SHELL_META = set('&|;<>^%`$\r\n')
RUN_CMD_ALLOWED = {"whoami", "ipconfig", "dir", "tasklist", "echo"}  # "start"/"explorer" removed: they launch anything

APP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._\-]{2,59}$")
BLOCKED_APPS = {
    "cmd", "powershell", "pwsh", "wscript", "cscript", "mshta", "regedit", "reg", "rundll32", "certutil",
    "bitsadmin", "wmic", "msiexec", "schtasks", "sc", "net", "net1", "netsh", "taskkill", "bash", "wsl", "python", "pythonw",
}
RISKY_EXTENSIONS = {
    ".exe", ".bat", ".cmd", ".com", ".scr", ".msi", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh",
    ".lnk", ".hta", ".jar", ".reg", ".dll", ".cpl", ".pif", ".py", ".pyw",
}


class Unsafe(ValueError):
    pass


def safe_command_argv(cmd, allowed=RUN_CMD_ALLOWED):
    """Validate a run_cmd request and return the argv to execute (never through a shell string)."""
    if not isinstance(cmd, str) or not cmd.strip():
        raise Unsafe("empty command")
    if len(cmd) > 200:
        raise Unsafe("command too long")
    if any(ch in SHELL_META for ch in cmd):
        raise Unsafe("shell metacharacters are not allowed")
    argv = shlex.split(cmd, posix=False)
    if not argv or argv[0].lower() not in allowed:
        raise Unsafe(f"command '{argv[0] if argv else ''}' is not allowed")
    return ["cmd", "/c", *argv] if os.name == "nt" else argv


def safe_app_name(name):
    """Validate an app name to launch. No paths, no metacharacters, no shells or system tools."""
    if not isinstance(name, str) or not APP_NAME_RE.match(name.strip()):
        raise Unsafe("app name must be 3-60 letters, digits, spaces, dots, dashes or underscores")
    name = name.strip()
    if name.lower().removesuffix(".exe") in BLOCKED_APPS:
        raise Unsafe(f"'{name}' is blocked")
    return name


def safe_open_target(target):
    """Validate open_path: http(s) URLs, or an existing non-executable file/folder. Returns ('url'|'path', value)."""
    if not isinstance(target, str) or not target.strip():
        raise Unsafe("empty target")
    target = target.strip()
    if re.match(r"^https?://[^\s]+$", target, re.I):
        return "url", target
    if re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:(?![\\/])", target):  # file:, ms-*:, javascript: ... any other URI scheme
        raise Unsafe("only http(s) URLs and local files are allowed")
    path = os.path.abspath(os.path.expanduser(target))
    if os.path.splitext(path)[1].lower() in RISKY_EXTENSIONS:
        raise Unsafe("executable and script files are not opened")
    if not os.path.exists(path):
        raise Unsafe("path does not exist")
    return "path", path
