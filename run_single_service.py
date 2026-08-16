"""
Single-process launcher for one-click PaaS demos (Render, Railway free
tier, Fly.io, etc.) where running two separate services with a shared
volume is inconvenient or unsupported.

This starts Streamlit as a background subprocess bound to an internal
port, then runs Flask in the foreground bound to $PORT (the port the
platform actually exposes publicly). Flask proxies /dashboard requests
to the internal Streamlit process so the whole app is reachable through
a single public URL.

For a "real" production deployment with two independently scalable
services, use docker-compose.yml instead (see README → Docker Deployment).

Usage:
    python run_single_service.py
"""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import time

STREAMLIT_INTERNAL_PORT = os.environ.get("STREAMLIT_INTERNAL_PORT", "8501")
PUBLIC_PORT = os.environ.get("PORT", os.environ.get("FLASK_PORT", "5000"))

streamlit_process: subprocess.Popen | None = None


def start_streamlit() -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app/app.py",
        "--server.port",
        STREAMLIT_INTERNAL_PORT,
        "--server.address",
        "0.0.0.0",
        "--server.headless",
        "true",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
        "--browser.gatherUsageStats",
        "false",
    ]
    proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    return proc


def stop_streamlit() -> None:
    if streamlit_process and streamlit_process.poll() is None:
        streamlit_process.terminate()
        try:
            streamlit_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            streamlit_process.kill()


def main() -> None:
    global streamlit_process

    print(f"[launcher] Starting Streamlit on internal port {STREAMLIT_INTERNAL_PORT}...")
    streamlit_process = start_streamlit()
    atexit.register(stop_streamlit)

    # Give Streamlit a moment to bind before Flask starts accepting traffic.
    time.sleep(3)

    # Tell Flask where the internal Streamlit instance lives so the
    # "Dashboard" link in the UI and /api/dashboard/<session_id> resolve
    # correctly behind a single public host.
    os.environ.setdefault(
        "STREAMLIT_URL", f"http://localhost:{STREAMLIT_INTERNAL_PORT}"
    )
    os.environ["FLASK_PORT"] = str(PUBLIC_PORT)
    os.environ["FLASK_HOST"] = "0.0.0.0"

    print(f"[launcher] Starting Flask on public port {PUBLIC_PORT}...")

    # Use a production WSGI server rather than Flask's dev server.
    from waitress import serve

    from backend.app import create_app

    app = create_app()
    serve(app, host="0.0.0.0", port=int(PUBLIC_PORT))


if __name__ == "__main__":
    main()
