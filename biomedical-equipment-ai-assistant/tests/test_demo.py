import json
import os
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

import requests
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from app import demo
from app.engine import NO_ANSWER, BiomedicalAIEngine
from app.main import app

ATLAS = "atlas-training-manual.pdf"
ORION = "orion-training-manual.pdf"
FIRST = "How often should I inspect the inlet filter?"
FOLLOW_UP = "Where should I record it?"
STANDALONE_FOLLOW_UP = "Where should I record the inlet filter inspection?"
TOKEN = "test-admin-token"


def model_response(prompt):
    messages = prompt.to_messages()
    instructions = messages[0].content
    question = messages[-1].content
    if instructions.startswith("Rewrite"):
        earlier, _, latest = question.partition("\n\nLatest question:\n")
        if latest == FOLLOW_UP and FIRST in earlier:
            return STANDALONE_FOLLOW_UP
        return latest
    if question == FOLLOW_UP and len(messages) == 2:
        return NO_ANSWER
    if "Orion Service Checklist" in instructions:
        interval, log = "90 days", "Orion Service Checklist"
    else:
        interval, log = "30 days", "Atlas Maintenance Log"
    answer = log if question == STANDALONE_FOLLOW_UP else interval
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
        self.enterContext(patch.object(demo, "_uploads", deque()))
        db = self.enterContext(tempfile.TemporaryDirectory())
        self.engine = BiomedicalAIEngine(
            embeddings=DeterministicFakeEmbedding(size=16),
            llm=RunnableLambda(model_response),
            db_dir=db,
        )
        self.enterContext(patch("app.main._build_engine", return_value=self.engine))
        self.client = self.enterContext(TestClient(app))

    def test_startup_seeds_manuals_and_isolates_chat_sessions(self):
        self.assertEqual(self.client.get("/manuals").json(), [ATLAS, ORION])

        def ask(question, session, manual):
            response = self.client.post(
                "/ask-stream", headers={"Accept": "application/x-ndjson"},
                json={"question": question, "session_id": session, "manual": manual},
            )
            self.assertEqual(response.status_code, 200)
            final = json.loads(response.text.splitlines()[-1])
            self.assertEqual(final["type"], "final")
            return final["response"]

        for manual, interval, log, page in (
            (ATLAS, "30 days", "Atlas Maintenance Log", "M-10"),
            (ORION, "90 days", "Orion Service Checklist", "C-4"),
        ):
            with self.subTest(manual=manual):
                self.assertEqual(ask(FIRST, "visitor-one", manual)["answer"], f"{interval}. [1]")
                self.assertEqual(ask(FOLLOW_UP, "visitor-two", manual)["answer"], NO_ANSWER)
                follow_up = ask(FOLLOW_UP, "visitor-one", manual)
                self.assertEqual(follow_up["answer"], f"{log}. [1]")
                source, = follow_up["sources"]
                self.assertEqual((source["manual"], source["page_label"], source["pdf_page"]), (manual, page, 1))
                self.assertIn(log, source["excerpt"])

    def test_grouped_citations_must_all_resolve_before_the_answer_is_final(self):
        for citations, valid in (
            ("[1, 2]", True),
            ("[1][2]", True),
            ("[1, 2] [2D]", True),
            ("[1, 99]", False),
            ("[1] [2, 99]", False),
            ("[1] [2, x]", False),
            ("[1] [x, 2]", False),
            ("[1] [2,]", False),
            ("[1] [2,", False),
            ("[1] [[2]]", False),
            ("[1, 0]", False),
            ("[1, -2]", False),
        ):
            with self.subTest(citations=citations):
                draft = f"The manuals give different inspection intervals {citations}."
                with patch.object(self.engine, "llm", RunnableLambda(lambda _: draft)):
                    response = self.client.post(
                        "/ask-stream",
                        headers={"Accept": "application/x-ndjson"},
                        json={"question": "Compare the inspection intervals.", "session_id": str(uuid4())},
                    )
                self.assertEqual(response.status_code, 200)
                events = [json.loads(line) for line in response.iter_lines()]
                self.assertEqual(events[-1]["type"], "final")
                final = events[-1]["response"]
                self.assertEqual({source["reference"] for source in final["sources"]}, {1, 2})
                self.assertEqual(final["answer"], draft if valid else NO_ANSWER)

    def test_comparison_checks_intervals_before_streaming(self):
        captured = (
            'The inlet filter inspection interval for the Atlas Training Unit is every 30 days, and for '
            'the Orion Training Console, it is every 30 days [1, 2] (note: the Orion inlet filter must be'
            " inspected every 90 days [1]). Wait, let's look closer at the text: Atlas Training Unit: "
            'Inspect the inlet filter every 30 days [2]. Orion Training Console: Inspect the inlet filter'
            ' every 90 days [1]. The inlet filter inspection interval for the Atlas Training Unit is '
            'every 30 days, and for the Orion Training Console, it is every 90 days [1, 2].'
        )
        for draft, valid in (
            (captured, False),
            ("The inlet filter inspection interval is every 30 days for the Atlas Training Unit "
             "and every 90 days for the Orion Training Console [1, 2].", True),
            ("90 days for Atlas and 30 days for Orion [1, 2].", False),
            ("Atlas every 90 days and Orion every 30 days [1, 2].", False),
            ("Atlas every 30 days and Orion every 90 hours [1, 2].", False),
            ("Atlas every 30 days and Orion every 90 days [1, 2].", True),
            ("**Orion Training Console**: 90 days. **Atlas Training Unit**: 30 days [1, 2].", True),
        ):
            with self.subTest(draft=draft), patch.object(self.engine, "llm", RunnableLambda(lambda _: draft)):
                response = self.client.post(
                    "/ask-stream", headers={"Accept": "application/x-ndjson"},
                    json={"question": "Compare inlet filter inspection intervals.", "session_id": str(uuid4())},
                )
                self.assertEqual(response.status_code, 200)
                events = [json.loads(line) for line in response.iter_lines()]
                self.assertEqual(events[-1]["response"]["answer"], draft if valid else NO_ANSWER)
                self.assertEqual("".join(event["text"] for event in events[:-1]), draft if valid else "")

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

    def test_session_upload_is_queryable_only_by_its_owner_and_can_be_removed(self):
        first, second = str(uuid4()), str(uuid4())
        first_headers = {"X-Demo-Session": first}
        second_headers = {"X-Demo-Session": second}
        filename = "visitor-sample.pdf"
        pdf = (demo.SAMPLE_MANUALS / ATLAS).read_bytes()
        files = {"file": (filename, pdf, "application/pdf")}

        upload = self.client.post("/session-manual", files=files, headers=first_headers)
        self.assertEqual(upload.status_code, 200)
        private = upload.json()
        self.assertEqual(private["name"], filename)
        self.assertEqual(self.client.get("/session-manual", headers=first_headers).json(), private)
        self.assertIsNone(self.client.get("/session-manual", headers=second_headers).json())
        self.assertEqual(self.client.get("/manuals").json(), [ATLAS, ORION])

        ask = {"question": FIRST, "session_id": first, "manual": private["id"]}
        owner_answer = self.client.post("/ask", json=ask).json()
        self.assertEqual(owner_answer["answer"], "30 days. [1]")
        source, = owner_answer["sources"]
        self.assertEqual((source["manual"], source["page_label"], source["pdf_page"]), (filename, "M-10", 1))
        self.assertEqual(
            self.client.post("/ask", json={**ask, "question": FOLLOW_UP}).json()["answer"],
            "Atlas Maintenance Log. [1]",
        )

        other = self.client.post("/ask-stream", json={**ask, "session_id": second},
                                 headers={"Accept": "application/x-ndjson"})
        event, = [json.loads(line) for line in other.iter_lines()]
        self.assertEqual(event["response"], {"answer": NO_ANSWER, "session_id": second, "sources": []})
        self.assertEqual(self.client.post("/ask", json={**ask, "manual": filename}).json()["sources"], [])
        self.assertNotIn(filename, {s["manual"] for s in self.client.post(
            "/ask", json={**ask, "manual": None},
        ).json()["sources"]})

        self.assertEqual(self.client.delete("/session-manual", headers=second_headers).status_code, 204)
        self.assertEqual(self.client.get("/session-manual", headers=first_headers).json(), private)
        self.assertEqual(self.client.delete("/session-manual", headers=first_headers).status_code, 204)
        self.assertIsNone(self.client.get("/session-manual", headers=first_headers).json())
        self.assertEqual(self.client.post("/ask", json=ask).json()["sources"], [])

    def test_session_upload_rejects_missing_session_and_oversized_pdf(self):
        files = {"file": ("sample.pdf", (demo.SAMPLE_MANUALS / ATLAS).read_bytes(), "application/pdf")}
        self.assertEqual(self.client.post("/session-manual", files=files).status_code, 422)
        with patch("app.main.MAX_SAMPLE_BYTES", 8):
            response = self.client.post("/session-manual", files=files,
                                        headers={"X-Demo-Session": str(uuid4())})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.client.get("/manuals").json(), [ATLAS, ORION])

    def test_removing_visitor_pdf_refreshes_the_manual_selector(self):
        def relay(_session, method, url, **kwargs):
            result = self.client.request(
                method, urlsplit(url).path, headers=kwargs.get("headers"), files=kwargs.get("files"),
            )
            response = requests.Response()
            response.status_code = result.status_code
            response.reason = result.reason_phrase
            response.headers.update(result.headers)
            response._content = result.content
            return response

        self.enterContext(patch.object(requests.Session, "request", relay))
        ui = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend" / "ui.py")).run()
        self.assertEqual(ui.main.selectbox[0].value, ATLAS)
        self.assertTrue(any("Example questions" in entry.value for entry in ui.main.markdown))
        self.assertEqual(ui.sidebar.expander[0].label, "Try your own PDF (optional)")
        ui.file_uploader[0].set_value([("visitor.pdf", (demo.SAMPLE_MANUALS / ATLAS).read_bytes(),
                                       "application/pdf")])
        next(button for button in ui.button if button.label == "Index for this session").click().run()
        self.assertFalse(ui.exception)
        self.assertIn("Your PDF · visitor.pdf", ui.selectbox[0].options)
        self.assertTrue(ui.selectbox[0].value.startswith("session-pdf:"))

        next(button for button in ui.button if button.label == "Remove my PDF").click().run()
        self.assertFalse(ui.exception)
        self.assertFalse(any(button.label == "Remove my PDF" for button in ui.button))
        self.assertEqual(ui.selectbox[0].options, ["Atlas Training Unit", "Orion Training Console", "All manuals"])
        self.assertEqual(ui.selectbox[0].value, ATLAS)

    def test_demo_session_limits_include_streaming(self):
        with patch.object(demo, "MAX_SESSION_REQUESTS_PER_MINUTE", 1):
            payload = {"question": FIRST, "session_id": "visitor-one", "manual": ATLAS}
            self.assertEqual(self.client.post("/ask", json=payload).status_code, 200)
            self.assertEqual(self.client.post("/ask-stream", json=payload).status_code, 429)
            another_session = {**payload, "session_id": "visitor-two"}
            self.assertEqual(self.client.post("/ask-stream", json=another_session).status_code, 200)
