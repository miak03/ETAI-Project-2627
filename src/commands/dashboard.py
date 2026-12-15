"""
dashboard: start the Streamlit dashboard (app/dashboard.py).

    python main.py dashboard                 # opens http://localhost:8501
    python main.py dashboard --port 8600
"""
import os
import subprocess
import sys
from pathlib import Path

DASHBOARD = Path(__file__).resolve().parents[2] / "app" / "dashboard.py"


def add_arguments(parser) -> None:
    parser.add_argument("--port", type=int, help="port for streamlit (default: streamlit's own, 8501)")
    parser.add_argument("--headless", action="store_true", help="do not open a browser tab")


def run(args, config: dict) -> None:
    command = [sys.executable, "-m", "streamlit", "run", str(DASHBOARD)]
    if args.port:
        command += ["--server.port", str(args.port)]
    first_run = not (Path.home() / ".streamlit" / "credentials.toml").exists()
    if args.headless or first_run:
        # On a computer where Streamlit never ran, it waits for an e-mail address; headless skips that question
        command += ["--server.headless", "true"]
    if first_run and not args.headless:
        print(f"Streamlit has not run on this computer yet, so no browser tab is opened: open http://localhost:{args.port or 8501}")
    env = {**os.environ, "ETAI_CONFIG": args.config}
    raise SystemExit(subprocess.call(command, env=env))
