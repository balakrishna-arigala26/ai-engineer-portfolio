import asyncio
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import requests
import uvicorn
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from app.engine import NO_ANSWER, BiomedicalAIEngine
from app.main import app, get_ai_engine

UI_PATH = Path(__file__).resolve().parents[1] / "frontend" / "ui.py"
FIRST_QUESTION = "What is the Atlas inspection interval?"
FOLLOW_UP = "What is it?"
REWRITTEN = "Atlas inspection interval"
MISSING_QUESTION = "What is the warranty period?"
STREAM_QUESTION = "Please confirm the Atlas inspection interval."
INVALID_CITATION = "How often should I replace the filter?"
INTERRUPTED_QUESTION = "When was the manual published?"
NDJSON = "application/x-ndjson"


def demo_manual(text):
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Cover page")
        pdf.new_page().insert_text((72, 72), text)
        pdf.set_page_labels([
            {"startpage": 0, "style": "r"},
            {"startpage": 1, "style": "D", "prefix": "M-", "firstpagenum": 10},
        ])
        return pdf.tobytes()


class AppFlowTest(unittest.TestCase):
    def test_streamlit_upload_scope_followup_and_citations(self):
        self.enterContext(patch.dict(os.environ, {
            "LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false",
        }))
        observed = []
        allow_completion = threading.Event()

        def respond(prompt):
            messages = prompt.to_messages()
            instructions = messages[0].content
            question = messages[-1].content
            observed.append((question, instructions))
            if instructions.startswith("Rewrite"):
                earlier, _, latest = question.partition("\n\nLatest question:\n")
                self.assertIn(FIRST_QUESTION, earlier)
                return REWRITTEN if latest == FOLLOW_UP else latest
            if question == MISSING_QUESTION:
                return NO_ANSWER
            if question == INVALID_CITATION:
                return "Replace it monthly. [99]"
            for passage in instructions.split("\n\n"):
                if "Atlas inspection interval: 30 days." in passage:
                    reference = passage.split("]", 1)[0] + "]"
                    return f"The interval is 30 days. {reference}"
            return NO_ANSWER

        async def stream_response(prompt):
            answer = respond(prompt)
            question = prompt.to_messages()[-1].content
            if not prompt.to_messages()[0].content.startswith("Rewrite"):
                if question == STREAM_QUESTION:
                    yield "The interval "
                    if not await asyncio.to_thread(allow_completion.wait, 8):
                        raise RuntimeError("First chunk did not reach the client")
                    yield answer.removeprefix("The interval ")
                    return
                if question == INTERRUPTED_QUESTION:
                    yield "Unfinished draft"
                    raise RuntimeError("Simulated provider interruption")
            yield answer

        with tempfile.TemporaryDirectory() as db_dir:
            engine = BiomedicalAIEngine(
                embeddings=DeterministicFakeEmbedding(size=16),
                llm=RunnableLambda(respond, afunc=stream_response),
                db_dir=db_dir,
            )
            app.dependency_overrides[get_ai_engine] = lambda: engine
            self.addCleanup(app.dependency_overrides.clear)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
                server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
                thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
                thread.start()
                try:
                    deadline = time.monotonic() + 10
                    while not server.started and thread.is_alive() and time.monotonic() < deadline:
                        time.sleep(0.05)
                    self.assertTrue(server.started, "FastAPI did not start")
                    url = f"http://127.0.0.1:{port}"
                    self.assertEqual(requests.get(f"{url}/health", timeout=5).status_code, 200)
                    with patch.dict(os.environ, {"API_URL": url}):
                        self.verify_ui_flow(url, observed, engine)
                        self.verify_progressive_rendering(allow_completion)
                    allow_completion.clear()
                    self.verify_stream_contract(url, allow_completion)
                finally:
                    server.should_exit = True
                    thread.join(timeout=10)

    def verify_ui_flow(self, url, observed, engine):
        ui = AppTest.from_file(str(UI_PATH), default_timeout=30).run()
        self.assertFalse(ui.exception)
        self.assertTrue(ui.chat_input[0].proto.disabled)

        uploads = [
            ("atlas.pdf", demo_manual("Atlas inspection interval: 30 days."), "application/pdf"),
            ("orion.pdf", demo_manual("Orion inspection interval: 90 days."), "application/pdf"),
        ]
        ui.file_uploader[0].set_value(uploads)
        ui.button[0].click().run()
        self.assertFalse(ui.exception)
        self.assertIn("Successfully processed 2 manuals", [element.value for element in ui.success])
        self.assertEqual(requests.get(f"{url}/manuals", timeout=5).json(), ["atlas.pdf", "orion.pdf"])

        ui.selectbox[0].set_value("atlas.pdf").run()
        ui.chat_input[0].set_value(FIRST_QUESTION).run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.error)
        self.assertTrue(any("The interval is 30 days." in entry.value for entry in ui.markdown))
        self.assertTrue(any("atlas.pdf · Page M-10 (PDF page 2)" in entry.value for entry in ui.text))
        self.assertFalse(any("orion.pdf" in entry.value for entry in ui.text))
        self.assertFalse(any("Orion inspection" in instructions for _, instructions in observed))

        queries = []
        get_retriever = engine._get_retriever

        def record_query(manual):
            retriever = get_retriever(manual)

            async def retrieve(query):
                queries.append(query)
                return await retriever.ainvoke(query)

            return RunnableLambda(retrieve)

        with patch.object(engine, "_get_retriever", side_effect=record_query):
            ui.chat_input[0].set_value(FOLLOW_UP).run()
        self.assertEqual(queries, [REWRITTEN])
        self.assertEqual(sum("The interval is 30 days." in entry.value for entry in ui.markdown), 2)
        self.assertEqual(sum("atlas.pdf · Page M-10 (PDF page 2)" in entry.value for entry in ui.text), 2)

        ui.chat_input[0].set_value(MISSING_QUESTION).run()
        self.assertFalse(ui.exception)
        self.assertIn(NO_ANSWER, [entry.value for entry in ui.markdown])

        ui.chat_input[0].set_value(INVALID_CITATION).run()
        self.assertFalse(ui.exception)
        self.assertEqual(sum(entry.value == NO_ANSWER for entry in ui.markdown), 2)
        self.assertFalse(any("[99]" in entry.value for entry in ui.markdown))
        key = (ui.session_state.session_id, "atlas.pdf")
        self.assertEqual(engine.history[key][-1].content, NO_ANSWER)

        history = list(engine.history[key])
        with self.assertLogs("app.main", level="ERROR"):
            ui.chat_input[0].set_value(INTERRUPTED_QUESTION).run()
        self.assertFalse(ui.exception)
        self.assertIn("The answer stream failed.", ui.error[0].value)
        self.assertFalse(any("Unfinished draft" in entry.value for entry in ui.markdown))
        self.assertEqual(engine.history[key], history)

        upload = uploads[0]
        response = requests.post(f"{url}/upload-manuals", files=[("files", upload)], timeout=10)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(engine.vector_store.get()["ids"]), 4)

        response = requests.post(
            f"{url}/ask-stream",
            json={"question": FIRST_QUESTION, "session_id": "stream", "manual": "atlas.pdf"},
            timeout=10,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("The interval is 30 days.", response.text)
        self.assertIn("atlas.pdf, page M-10", response.text)

    def verify_progressive_rendering(self, allow_completion):
        ui = AppTest.from_file(str(UI_PATH), default_timeout=30).run()
        ui.selectbox[0].set_value("atlas.pdf").run()
        render = DeltaGenerator.markdown

        def render_and_release(container, body, *args, **kwargs):
            result = render(container, body, *args, **kwargs)
            if body == "The interval ":
                allow_completion.set()
            return result

        with patch.object(DeltaGenerator, "markdown", render_and_release):
            ui.chat_input[0].set_value(STREAM_QUESTION).run()
        self.assertTrue(allow_completion.is_set(), "Streamlit did not render the first chunk")
        self.assertFalse(ui.error)
        self.assertTrue(any("The interval is 30 days." in entry.value for entry in ui.markdown))

    def verify_stream_contract(self, url, allow_completion):
        request = {"question": STREAM_QUESTION, "session_id": "progressive", "manual": "atlas.pdf"}
        with requests.post(
            f"{url}/ask-stream", json=request, headers={"Accept": NDJSON}, stream=True, timeout=10,
        ) as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["Content-Type"], NDJSON)
            events = response.iter_lines(chunk_size=None)
            try:
                self.assertEqual(json.loads(next(events)), {"type": "delta", "text": "The interval "})
            finally:
                allow_completion.set()
            remaining = [json.loads(line) for line in events if line]

        self.assertEqual([event["type"] for event in remaining], ["delta", "final"])
        final = remaining[-1]["response"]
        self.assertIn("The interval is 30 days.", final["answer"])
        cited = next(source for source in final["sources"] if "30 days" in source["excerpt"])
        self.assertIn(f"[{cited['reference']}]", final["answer"])
        self.assertEqual((cited["manual"], cited["page_label"], cited["pdf_page"]), ("atlas.pdf", "M-10", 2))

        response = requests.post(
            f"{url}/ask", json={**request, "session_id": "buffered"}, timeout=10,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {**final, "session_id": "buffered"})
