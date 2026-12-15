"""`python main.py dashboard` must never wait for input (Streamlit asks for an e-mail on its first run)."""
import argparse
from pathlib import Path

from src.commands import dashboard


def _run(monkeypatch, tmp_path, with_credentials):
    if with_credentials:
        (tmp_path / ".streamlit").mkdir()
        (tmp_path / ".streamlit" / "credentials.toml").write_text("[general]\nemail = \"\"\n")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    seen = {}

    def fake_call(command, env=None):
        seen["command"] = command
        return 0

    monkeypatch.setattr(dashboard.subprocess, "call", fake_call)
    args = argparse.Namespace(port=None, headless=False, config="config.yaml")
    try:
        dashboard.run(args, {})
    except SystemExit:
        pass
    return seen["command"]


def test_first_run_is_headless(monkeypatch, tmp_path):
    assert "--server.headless" in _run(monkeypatch, tmp_path, with_credentials=False)


def test_later_runs_open_the_browser(monkeypatch, tmp_path):
    assert "--server.headless" not in _run(monkeypatch, tmp_path, with_credentials=True)
