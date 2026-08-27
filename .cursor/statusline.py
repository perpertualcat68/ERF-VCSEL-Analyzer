#!/usr/bin/env python3
"""Cursor CLI status line for ERF-VCSEL-Analyzer.

Reads a StatusLinePayload JSON object from stdin and prints one or two
ANSI-colored rows. Always exits 0 with non-empty stdout so a parse error
does not freeze the previous status line.

Enable with ~/.cursor/cli-config.json:

    {
      "statusLine": {
        "type": "command",
        "command": "~/.cursor/statusline.sh",
        "padding": 2
      }
    }
"""

import json
import os
import subprocess
import sys

RESET = "\033[0m"
DIM = "\033[90m"
CYAN = "\033[36m"
MAGENTA = "\033[35m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RED = "\033[31m"
BLUE = "\033[34m"
BOLD = "\033[1m"


def _paint(code, text):
    if text is None or text == "":
        return ""
    return "%s%s%s" % (code, text, RESET)


def _nested(data, *keys):
    cur = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _as_int(value, default=0):
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _progress_bar(pct, width=12):
    pct = max(0, min(100, _as_int(pct, 0)))
    filled = int(round(pct * width / 100.0))
    filled = max(0, min(width, filled))
    bar = "\u2588" * filled + "\u2591" * (width - filled)
    if pct >= 85:
        color = RED
    elif pct >= 60:
        color = YELLOW
    else:
        color = GREEN
    return _paint(color, bar), pct


def _git_info(cwd):
    if not cwd or not os.path.isdir(cwd):
        return "", False
    try:
        branch = subprocess.check_output(
            ["git", "-C", cwd, "symbolic-ref", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=0.4,
        ).decode("utf-8", "replace").strip()
    except (OSError, subprocess.SubprocessError):
        try:
            branch = subprocess.check_output(
                ["git", "-C", cwd, "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                timeout=0.4,
            ).decode("utf-8", "replace").strip()
        except (OSError, subprocess.SubprocessError):
            return "", False
    if not branch or branch == "HEAD":
        return "", False
    dirty = False
    try:
        status = subprocess.check_output(
            ["git", "-C", cwd, "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            timeout=0.4,
        )
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        dirty = False
    return branch, dirty


def _python_tag(cwd):
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        return os.path.basename(venv.rstrip(os.sep))
    if cwd and os.path.isdir(os.path.join(cwd, ".venv")):
        return ".venv"
    return ""


def render(payload):
    if not isinstance(payload, dict):
        payload = {}

    model = _nested(payload, "model", "display_name") or "Cursor"
    param = _nested(payload, "model", "param_summary") or ""
    max_mode = _nested(payload, "model", "max_mode") is True
    cwd = (
        _nested(payload, "workspace", "current_dir")
        or payload.get("cwd")
        or os.getcwd()
    )
    used = _nested(payload, "context_window", "used_percentage")
    remaining = _nested(payload, "context_window", "remaining_percentage")
    vim_mode = _nested(payload, "vim", "mode") or ""
    worktree = _nested(payload, "worktree", "name") or ""
    session = payload.get("session_name") or ""
    autorun = payload.get("autorun") is True
    width = _as_int(payload.get("render_width_chars"), 0)

    folder = os.path.basename(os.path.normpath(cwd)) or cwd
    branch, dirty = _git_info(cwd)
    venv_name = _python_tag(cwd)
    bar, pct = _progress_bar(used if used is not None else 0)

    parts = [_paint(BOLD + CYAN, model)]
    if param:
        parts.append(_paint(DIM, param))
    if max_mode:
        parts.append(_paint(MAGENTA, "MAX"))
    parts.append(_paint(YELLOW, folder))
    if worktree:
        parts.append(_paint(BLUE, worktree))
    if branch:
        marker = "*" if dirty else ""
        color = YELLOW if dirty else GREEN
        parts.append(_paint(color, "%s%s" % (branch, marker)))
    if venv_name:
        parts.append(_paint(DIM, venv_name))
    if vim_mode:
        parts.append(_paint(BLUE, vim_mode))
    if session:
        parts.append(_paint(DIM, session))
    if autorun:
        parts.append(_paint(DIM, "auto"))

    line1 = "  ".join(p for p in parts if p)

    ctx_bits = ["%sctx%s" % (DIM, RESET), bar, _paint(BOLD, "%s%%" % pct)]
    if remaining is not None and remaining != "":
        ctx_bits.append(_paint(DIM, "%s%% left" % _as_int(remaining, 0)))
    line2 = " ".join(ctx_bits)

    if width > 0:
        line1 = _clip_ansi(line1, width)
        line2 = _clip_ansi(line2, width)
    return line1 + "\n" + line2


def _visible_len(text):
    n = 0
    i = 0
    while i < len(text):
        if text[i] == "\033":
            end = text.find("m", i)
            if end == -1:
                break
            i = end + 1
            continue
        n += 1
        i += 1
    return n


def _clip_ansi(text, width):
    if width <= 0 or _visible_len(text) <= width:
        return text
    out = []
    n = 0
    i = 0
    limit = max(1, width - 1)
    while i < len(text) and n < limit:
        if text[i] == "\033":
            end = text.find("m", i)
            if end == -1:
                break
            out.append(text[i:end + 1])
            i = end + 1
            continue
        out.append(text[i])
        n += 1
        i += 1
    out.append(RESET)
    out.append("\u2026")
    return "".join(out)


def main():
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except ValueError:
        payload = {}
    try:
        sys.stdout.write(render(payload) + "\n")
    except Exception:
        sys.stdout.write("ERF-VCSEL-Analyzer  ctx --\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
