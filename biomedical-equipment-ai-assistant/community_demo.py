import atexit
import os
import runpy

import requests
import streamlit as st

from app.serve_demo import API_URL, PROJECT_DIR, start_demo_api, stop


@st.cache_resource
def start_api():
    environment = os.environ.copy()
    try:
        for name in ("GOOGLE_API_KEY", "DEMO_ADMIN_TOKEN"):
            if value := st.secrets.get(name):
                environment[name] = value
    except FileNotFoundError:
        pass
    if not (environment.get("GOOGLE_API_KEY") or environment.get("GEMINI_API_KEY")):
        raise RuntimeError("Set GOOGLE_API_KEY in the hosting platform's app secrets.")

    process = start_demo_api(environment)
    atexit.register(stop, process)
    return process


@st.cache_resource
def verified_api(version):
    # Streamlit may hot-reload the UI while retaining the previous API process.
    process = start_api()
    for attempt in range(2):
        if process.poll() is None:
            response = requests.get(f"{API_URL}/health", timeout=5)
            if response.ok and response.json().get("version") == version:
                return process
        if attempt == 0:
            stop(process)
            start_api.clear()
            process = start_api()
    raise RuntimeError("The demo API version does not match this release.")


try:
    with st.spinner("Starting the sample manual library…"):
        api = verified_api("1.0.0")
except (RuntimeError, requests.RequestException) as exc:
    st.error(str(exc))
    st.stop()

if api.poll() is not None:
    verified_api.clear()
    start_api.clear()
    st.error("The demo API stopped. Reload this page to restart it.")
    st.stop()

os.environ.update(DEMO_MODE="1", API_URL=API_URL)
runpy.run_path(str(PROJECT_DIR / "frontend" / "ui.py"), run_name="__main__")
