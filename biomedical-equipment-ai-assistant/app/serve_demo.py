import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

API_PORT = "8765"
API_URL = f"http://127.0.0.1:{API_PORT}"
PROJECT_DIR = Path(__file__).resolve().parents[1]


def wait_for_api(api):
    deadline = time.monotonic() + 150
    while api.poll() is None and time.monotonic() < deadline:
        try:
            if requests.get(f"{API_URL}/health", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise RuntimeError("The demo API stopped or did not finish indexing the sample manuals.")


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def terminate(_signal, _frame):
    raise SystemExit(0)


def start_demo_api(environment):
    api_environment = dict(environment, DEMO_MODE="1")
    api_environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    api_environment.setdefault("OMP_NUM_THREADS", "1")
    api_environment.setdefault("CHROMA_DB_DIR", "/tmp/biomedical-demo-chroma")
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", API_PORT],
        cwd=PROJECT_DIR,
        env=api_environment,
    )
    try:
        wait_for_api(api)
    except BaseException:
        stop(api)
        raise
    return api


def main():
    signal.signal(signal.SIGTERM, terminate)
    environment = dict(os.environ, DEMO_MODE="1")
    api = start_demo_api(environment)
    ui = None
    try:
        for name in ("DEMO_ADMIN_TOKEN", "GOOGLE_API_KEY", "GEMINI_API_KEY", "LANGSMITH_API_KEY"):
            environment.pop(name, None)
        ui = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "frontend/ui.py",
                "--server.address", "0.0.0.0", "--server.port", os.getenv("PORT", "8080"),
                "--server.headless", "true", "--browser.gatherUsageStats", "false",
                "--server.maxUploadSize", "5",
            ],
            cwd=PROJECT_DIR,
            env=dict(environment, API_URL=API_URL),
        )
        while ui.poll() is None and api.poll() is None:
            time.sleep(0.25)
        raise SystemExit(ui.poll() or api.poll() or 1)
    finally:
        stop(ui)
        stop(api)


if __name__ == "__main__":
    main()
