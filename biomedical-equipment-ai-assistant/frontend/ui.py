import json
import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DEMO_MODE = os.getenv("DEMO_MODE") == "1"
NDJSON = "application/x-ndjson"


def check_response(response):
    if response.ok:
        return response.json()
    detail = response.reason
    try:
        detail = response.json().get("detail", detail)
    except ValueError:
        pass
    raise requests.HTTPError(detail, response=response)


def show_sources(sources):
    if sources:
        with st.expander("Retrieved manual passages"):
            for source in sources:
                page = source["page_label"] or "unknown"
                pdf_page = f" (PDF page {source['pdf_page']})" if source["pdf_page"] else ""
                st.text(f"[{source['reference']}] {source['manual']} · Page {page}{pdf_page}")
                st.text(source["excerpt"])


def stream_answer(question, session_id, manual, status, answer):
    status.caption("Searching manuals…")
    with requests.post(
        f"{API_URL}/ask-stream",
        json={"question": question, "session_id": session_id, "manual": manual},
        headers={"Accept": NDJSON},
        stream=True,
        timeout=(5, 120),
    ) as response:
        if not response.ok:
            check_response(response)
        if response.headers.get("Content-Type", "").partition(";")[0] != NDJSON:
            raise requests.RequestException("The API returned an unexpected response format.")

        draft = ""
        for line in response.iter_lines(chunk_size=None):
            if not line:
                continue
            event = json.loads(line)
            if event["type"] == "delta":
                if not draft:
                    status.caption("Draft answer · checking citation references")
                draft += event["text"]
                answer.markdown(draft)
            elif event["type"] == "final":
                return event["response"]
            elif event["type"] == "error":
                raise requests.RequestException(event["message"])

    raise requests.RequestException("The answer stream ended early.")


def upload_headers():
    if not DEMO_MODE:
        return {}
    with st.expander("Administrator access"):
        if token := st.session_state.get("admin_token"):
            if st.button("Lock uploads"):
                del st.session_state.admin_token
                return None
            return {"Authorization": f"Bearer {token}"}

        with st.form("admin_access", clear_on_submit=True):
            token = st.text_input("Admin token", type="password")
            submitted = st.form_submit_button("Unlock uploads")
        if submitted and token:
            headers = {"Authorization": f"Bearer {token}"}
            try:
                check_response(requests.get(f"{API_URL}/admin/access", headers=headers, timeout=10))
            except requests.RequestException as exc:
                st.error(f"Could not unlock uploads. {exc}")
            else:
                st.session_state.admin_token = token
                return headers
    return None


st.set_page_config(page_title="Biomedical Equipment AI Assistant")
st.title("Biomedical Equipment AI Assistant")
st.caption("Ask a question about an equipment manual and check the source passages.")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = {}

with st.sidebar:
    st.header("Equipment manuals")
    if DEMO_MODE:
        st.caption("Sample manuals are fictional and already indexed.")
    headers = upload_headers()
    if headers is not None:
        if DEMO_MODE:
            st.caption("Only upload sample PDFs you want visible to all demo visitors.")
        with st.form("upload"):
            files = st.file_uploader("PDFs with searchable text", type="pdf", accept_multiple_files=True)
            submitted = st.form_submit_button("Index manuals")

        if submitted:
            if not files:
                st.info("Choose at least one PDF.")
            else:
                try:
                    with st.spinner("Indexing manuals…"):
                        result = check_response(requests.post(
                            f"{API_URL}/upload-manuals",
                            files=[("files", (file.name, file.getvalue(), "application/pdf")) for file in files],
                            headers=headers,
                            timeout=(5, 300),
                        ))
                    st.success(result["message"])
                except requests.RequestException as exc:
                    st.error(f"Upload failed. {exc}")

    try:
        manuals = check_response(requests.get(f"{API_URL}/manuals", timeout=10))
    except requests.RequestException as exc:
        st.error(f"Could not load manuals. {exc}")
        manuals = []

    manual = st.selectbox(
        "Search manual", [None, *manuals], index=1 if len(manuals) == 1 else 0,
        format_func=lambda value: value or "All manuals",
    )
    if st.button("Clear chat"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = {}

messages = st.session_state.messages.setdefault(manual, [])
if DEMO_MODE and manuals and not messages:
    st.markdown(
        'Try **How often should I inspect the inlet filter?** and then '
        '**Where should I record it?** Select a sample manual before asking.'
    )
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

if question := st.chat_input("Ask about an equipment manual", disabled=not manuals):
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.empty()
        answer = st.empty()
        try:
            result = stream_answer(question, st.session_state.session_id, manual, status, answer)
            answer.markdown(result["answer"])
            show_sources(result["sources"])
            messages.append({
                "role": "assistant", "content": result["answer"], "sources": result["sources"],
            })
        except (requests.RequestException, json.JSONDecodeError) as exc:
            answer.empty()
            st.error(f"Could not answer the question. {exc}")
        finally:
            status.empty()
