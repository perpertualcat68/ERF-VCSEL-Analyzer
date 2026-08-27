"""Regression tests for the Cursor CLI status line script."""

import json
import os
import stat
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATUSLINE_PY = os.path.join(ROOT, ".cursor", "statusline.py")
STATUSLINE_SH = os.path.join(ROOT, ".cursor", "statusline.sh")

sys.path.insert(0, os.path.join(ROOT, ".cursor"))
import statusline as statusline_mod  # noqa: E402


def _run(payload, use_shell=False):
    data = json.dumps(payload).encode("utf-8")
    cmd = [sys.executable, STATUSLINE_PY]
    if use_shell:
        cmd = [STATUSLINE_SH]
    proc = subprocess.run(
        cmd,
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=ROOT,
    )
    return proc


def _strip_ansi(text):
    out = []
    i = 0
    while i < len(text):
        if text[i] == "\033":
            end = text.find("m", i)
            if end == -1:
                break
            i = end + 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def test_script_is_executable():
    mode = os.stat(STATUSLINE_SH).st_mode
    assert mode & stat.S_IXUSR


def test_full_payload_shows_model_dir_and_context():
    payload = {
        "model": {
            "id": "claude-4-opus",
            "display_name": "Claude 4 Opus",
            "param_summary": "(Thinking)",
            "max_mode": True,
        },
        "workspace": {"current_dir": ROOT},
        "cwd": ROOT,
        "context_window": {
            "used_percentage": 34.5,
            "remaining_percentage": 65.5,
        },
        "vim": {"mode": "NORMAL"},
        "worktree": {"name": "my-feature"},
        "session_name": "fit-debug",
        "autorun": True,
    }
    proc = _run(payload)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    plain = _strip_ansi(proc.stdout.decode("utf-8"))
    lines = [ln for ln in plain.splitlines() if ln]
    assert len(lines) == 2
    assert "Claude 4 Opus" in lines[0]
    assert "(Thinking)" in lines[0]
    assert "MAX" in lines[0]
    assert "ERF-VCSEL-Analyzer" in lines[0] or os.path.basename(ROOT) in lines[0]
    assert "NORMAL" in lines[0]
    assert "my-feature" in lines[0]
    assert "fit-debug" in lines[0]
    assert "auto" in lines[0]
    assert "ctx" in lines[1]
    assert "34%" in lines[1]
    assert "65% left" in lines[1]


def test_missing_and_null_fields_still_render():
    payload = {
        "model": {"display_name": "Opus"},
        "context_window": {
            "used_percentage": None,
            "remaining_percentage": None,
            "current_usage": None,
        },
    }
    proc = _run(payload)
    assert proc.returncode == 0
    plain = _strip_ansi(proc.stdout.decode("utf-8"))
    assert "Opus" in plain
    assert "0%" in plain
    assert "left" not in plain


def test_high_context_uses_two_lines_and_exits_zero():
    proc = _run({
        "model": {"display_name": "Composer"},
        "context_window": {"used_percentage": 92},
        "workspace": {"current_dir": "/tmp"},
    })
    assert proc.returncode == 0
    text = proc.stdout.decode("utf-8")
    assert "\033[31m" in text
    assert "92%" in _strip_ansi(text)


def test_invalid_json_does_not_fail():
    proc = subprocess.run(
        [sys.executable, STATUSLINE_PY],
        input=b"{not json",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip()


def test_git_branch_from_temp_repo(tmp_path):
    subprocess.check_call(["git", "init", "-q"], cwd=str(tmp_path))
    subprocess.check_call(
        ["git", "checkout", "-q", "-b", "statusline-demo"], cwd=str(tmp_path)
    )
    (tmp_path / "marker.txt").write_text("x\n")
    rendered = statusline_mod.render({
        "model": {"display_name": "Opus"},
        "workspace": {"current_dir": str(tmp_path)},
        "context_window": {"used_percentage": 10},
    })
    plain = _strip_ansi(rendered)
    assert "statusline-demo" in plain
    assert "*" in plain


def test_width_clip_shortens_visible_text():
    long_name = "N" * 80
    rendered = statusline_mod.render({
        "model": {"display_name": long_name},
        "workspace": {"current_dir": "/tmp"},
        "context_window": {"used_percentage": 1},
        "render_width_chars": 20,
    })
    line1 = rendered.splitlines()[0]
    assert statusline_mod._visible_len(line1) <= 20


def test_shell_wrapper_invokes_python():
    if not os.access(STATUSLINE_SH, os.X_OK):
        pytest.skip("statusline.sh is not executable")
    proc = _run({"model": {"display_name": "Opus"}}, use_shell=True)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert "Opus" in _strip_ansi(proc.stdout.decode("utf-8"))
