import os
import tempfile
import unittest
from collections import deque
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from app import demo
from app.engine import NO_ANSWER, BiomedicalAIEngine
from app.main import app

ATLAS = "atlas-training-manual.pdf"
ORION = "orion-training-manual.pdf"
FIRST = "How often should I inspect the inlet filter?"
FOLLOW_UP = "Where should I record it?"
TOKEN = "test-admin-token"


def model_response(prompt):
    messages = prompt.to_messages()
    instructions = messages[0].content
    question = messages[-1].content
    if instructions.startswith("Rewrite"):
        return "Where do I record an inlet filter inspection?"
    if question == FOLLOW_UP and not any(message.content == FIRST for message in messages[1:-1]):
        return NO_ANSWER
    answer = "Atlas Maintenance Log" if question == FOLLOW_UP else "30 days"
    return f"{answer}. [1]"


class DemoTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "DEMO_MODE": "1",
            "DEMO_ADMIN_TOKEN": TOKEN,
            "LANGCHAIN_TRACING_V2": "false",
            "LANGSMITH_TRACING": "false",
        }))
        self.enterContext(patch.object(demo, "_requests", deque()))
        db = self.enterContext(tempfile.TemporaryDirectory())
        engine = BiomedicalAIEngine(
            embeddings=DeterministicFakeEmbedding(size=16),
            llm=RunnableLambda(model_response),
            db_dir=db,
        )
        self.enterContext(patch("app.main._build_engine", return_value=engine))
        self.client = self.enterContext(TestClient(app))

    def test_startup_seeds_manuals_and_isolates_chat_sessions(self):
        self.assertEqual(self.client.get("/manuals").json(), [ATLAS, ORION])

        def ask(question, session):
            response = self.client.post("/ask", json={
                "question": question, "session_id": session, "manual": ATLAS,
            })
            self.assertEqual(response.status_code, 200)
            return response.json()

        first = ask(FIRST, "visitor-one")
        self.assertEqual(first["answer"], "30 days. [1]")
        self.assertEqual(ask(FOLLOW_UP, "visitor-two")["answer"], NO_ANSWER)
        follow_up = ask(FOLLOW_UP, "visitor-one")
        self.assertEqual(follow_up["answer"], "Atlas Maintenance Log. [1]")
        self.assertEqual(len(follow_up["sources"]), 1)
        source = follow_up["sources"][0]
        self.assertEqual((source["manual"], source["page_label"], source["pdf_page"]), (ATLAS, "M-10", 1))
        self.assertIn("Atlas Maintenance Log", source["excerpt"])

    def test_uploads_require_an_admin_token(self):
        pdf = (demo.SAMPLE_MANUALS / ATLAS).read_bytes()
        files = {"files": ("admin-sample.pdf", pdf, "application/pdf")}
        headers = {"Authorization": f"Bearer {TOKEN}"}

        for wrong in ({}, {"Authorization": "Bearer incorrect"}):
            self.assertEqual(self.client.get("/admin/access", headers=wrong).status_code, 401)
            self.assertEqual(self.client.post("/upload-manuals", files=files, headers=wrong).status_code, 401)
        with patch.dict(os.environ, {"DEMO_ADMIN_TOKEN": ""}):
            self.assertEqual(self.client.post("/upload-manuals", files=files, headers=headers).status_code, 401)
        self.assertEqual(self.client.get("/admin/access", headers=headers).status_code, 200)
        self.assertEqual(self.client.post("/upload-manuals", files=files, headers=headers).status_code, 200)
        self.assertIn("admin-sample.pdf", self.client.get("/manuals").json())

    def test_demo_session_limits_include_streaming(self):
        with patch.object(demo, "MAX_SESSION_REQUESTS_PER_MINUTE", 1):
            payload = {"question": FIRST, "session_id": "visitor-one", "manual": ATLAS}
            self.assertEqual(self.client.post("/ask", json=payload).status_code, 200)
            self.assertEqual(self.client.post("/ask-stream", json=payload).status_code, 429)
            another_session = {**payload, "session_id": "visitor-two"}
            self.assertEqual(self.client.post("/ask-stream", json=another_session).status_code, 200)
