import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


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


st.set_page_config(page_title="Biomedical Equipment AI Assistant")
st.title("Biomedical Equipment AI Assistant")
st.caption("Ask a question about an equipment manual and check the source passages.")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = {}

with st.sidebar:
    st.header("Equipment manuals")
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
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

if question := st.chat_input("Ask about an equipment manual", disabled=not manuals):
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching manuals…"):
                result = check_response(requests.post(
                    f"{API_URL}/ask",
                    json={"question": question, "session_id": st.session_state.session_id, "manual": manual},
                    timeout=(5, 120),
                ))
            st.markdown(result["answer"])
            show_sources(result["sources"])
            messages.append({
                "role": "assistant", "content": result["answer"], "sources": result["sources"],
            })
        except requests.RequestException as exc:
            st.error(f"Could not answer the question. {exc}")
