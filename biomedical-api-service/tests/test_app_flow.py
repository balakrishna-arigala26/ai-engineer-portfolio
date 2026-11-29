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
from streamlit.testing.v1 import AppTest

from app.engine import NO_ANSWER, BiomedicalAIEngine
from app.main import app, get_ai_engine

UI_PATH = Path(__file__).resolve().parents[1] / "frontend" / "ui.py"
FIRST_QUESTION = "What is the Atlas inspection interval?"
FOLLOW_UP = "What is it?"
REWRITTEN = "Atlas inspection interval"
MISSING_QUESTION = "What is the warranty period?"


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

        def respond(prompt):
            messages = prompt.to_messages()
            instructions = messages[0].content
            question = messages[-1].content
            observed.append((question, instructions))
            if instructions.startswith("Rewrite"):
                self.assertTrue(any(msg.content == FIRST_QUESTION for msg in messages))
                return REWRITTEN if question == FOLLOW_UP else question
            if question == MISSING_QUESTION:
                return NO_ANSWER
            for passage in instructions.split("\n\n"):
                if "Atlas inspection interval: 30 days." in passage:
                    reference = passage.split("]", 1)[0] + "]"
                    return f"The interval is 30 days. {reference}"
            return NO_ANSWER

        with tempfile.TemporaryDirectory() as db_dir:
            engine = BiomedicalAIEngine(
                embeddings=DeterministicFakeEmbedding(size=16),
                llm=RunnableLambda(respond),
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

        ui.chat_input[0].set_value(MISSING_QUESTION).run()
        self.assertFalse(ui.exception)
        self.assertIn(NO_ANSWER, [entry.value for entry in ui.markdown])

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
