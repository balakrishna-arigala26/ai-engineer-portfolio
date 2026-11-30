import json
import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DEMO_MODE = os.getenv("DEMO_MODE") == "1"
NDJSON = "application/x-ndjson"
DEMO_MANUAL_LABELS = {
    "atlas-training-manual.pdf": "Atlas Training Unit",
    "orion-training-manual.pdf": "Orion Training Console",
}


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


def remove_session_pdf(headers):
    response = requests.delete(f"{API_URL}/session-manual", headers=headers, timeout=10)
    if not response.ok:
        check_response(response)


def remove_visitor_pdf(headers):
    try:
        remove_session_pdf(headers)
    except requests.RequestException as exc:
        st.session_state.session_upload_error = f"Could not remove your PDF. {exc}"


def session_uploads(headers):
    try:
        manual = check_response(requests.get(f"{API_URL}/session-manual", headers=headers, timeout=10))
    except requests.RequestException as exc:
        st.error(f"Could not load your PDF. {exc}")
        return None

    with st.expander("Try your own PDF (optional)"):
        if error := st.session_state.pop("session_upload_error", None):
            st.error(error)
        st.caption(
            "Use a shareable sample PDF, up to 2 MB and 10 pages. It stays in this chat session "
            "for up to 30 minutes. Gemini receives the excerpts needed to answer your questions."
        )
        with st.form("session_pdf_upload", clear_on_submit=True):
            sample = st.file_uploader("Sample PDF with searchable text", type="pdf", max_upload_size=2)
            submitted = st.form_submit_button("Index for this session")
        try:
            if submitted and not sample:
                st.info("Choose one sample PDF.")
            if submitted and sample:
                with st.spinner("Indexing your PDF…"):
                    manual = check_response(requests.post(
                        f"{API_URL}/session-manual",
                        files={"file": (sample.name, sample.getvalue(), "application/pdf")},
                        headers=headers,
                        timeout=(5, 30),
                    ))
                st.session_state.manual_selection = manual["id"]
                st.success("Your PDF is ready.")
            if manual:
                st.button("Remove my PDF", on_click=remove_visitor_pdf, args=(headers,))
        except requests.RequestException as exc:
            st.error(f"Could not update your PDF. {exc}")
    return manual


st.set_page_config(page_title="Biomedical Equipment AI Assistant")
st.title("Biomedical Equipment AI Assistant")
st.caption("Ask a question about an equipment manual and check the source passages.")
if DEMO_MODE:
    st.subheader("Start with a preloaded manual")
    st.caption("Atlas and Orion are fictional sample manuals ready to search.")
    manual_picker = st.container()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = {}

with st.sidebar:
    st.header("Demo tools" if DEMO_MODE else "Equipment manuals")
    session_headers = {"X-Demo-Session": st.session_state.session_id}
    private_manual = None
    if DEMO_MODE:
        private_manual = session_uploads(session_headers)
        previous = st.session_state.get("private_manual_id")
        current = private_manual["id"] if private_manual else None
        if previous and previous != current:
            st.session_state.messages.pop(previous, None)
        st.session_state.private_manual_id = current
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

    choices = ["", *manuals]
    labels = {"": "All manuals"}
    default_manual = manuals[0] if len(manuals) == 1 else ""
    if DEMO_MODE:
        labels.update(DEMO_MANUAL_LABELS)
        default_manual = next((name for name in DEMO_MANUAL_LABELS if name in manuals), default_manual)
        if default_manual:
            choices = [default_manual, *(name for name in manuals if name != default_manual), ""]
    if private_manual:
        choices.append(private_manual["id"])
        labels[private_manual["id"]] = f"Your PDF · {private_manual['name']}"
    if "manual_selection" in st.session_state and st.session_state.manual_selection not in choices:
        st.session_state.manual_selection = default_manual
    picker = manual_picker if DEMO_MODE else st.sidebar
    manual = picker.selectbox(
        "Search manual", choices, index=choices.index(default_manual), key="manual_selection",
        format_func=lambda value: labels.get(value, value),
    ) or None
    if st.button("Clear chat"):
        try:
            if private_manual:
                remove_session_pdf(session_headers)
        except requests.RequestException as exc:
            st.error(f"Could not clear chat. {exc}")
        else:
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = {}
            st.rerun()

messages = st.session_state.messages.setdefault(manual, [])
if DEMO_MODE and manuals and not messages and (not private_manual or manual != private_manual["id"]):
    st.markdown(
        "**Example questions**\n\n"
        "1. How often should I inspect the inlet filter?\n"
        "2. Where should I record it?\n\n"
        "Ask both in the same chat, then open **Retrieved manual passages** to check the cited page."
    )
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

if question := st.chat_input("Ask about an equipment manual", disabled=not (manuals or private_manual)):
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
