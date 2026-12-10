import json
import unittest
from pathlib import Path

from app.engine import NO_ANSWER
from app.models import ChatResponse, SourcePassage
from app.utils import process_pdf
from eval.evaluate_rag import EvaluationCase, score_response

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
MANUAL = "atlas-ft200-simulator-manual.pdf"
EVIDENCE = "The simulated indicator check is due every 12 practice sessions."


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.case = EvaluationCase(
            question="How often is the simulated indicator check due?",
            expected_answer="Every 12 practice sessions",
            answer_pattern=r"the simulated indicator check is due every 12 practice sessions",
            expected_evidence=[{"manual": MANUAL, "page": "A-12", "quote": EVIDENCE}],
        )
        self.source = SourcePassage(reference=1, manual=MANUAL, page_label="A-12", excerpt=EVIDENCE)

    def score(self, answer, *sources):
        response = ChatResponse(answer=answer, session_id="test", sources=list(sources))
        return score_response(self.case, response)

    def test_wrong_answer_can_cite_the_expected_evidence(self):
        scores = self.score("Every 18 practice sessions [1].", self.source)
        self.assertFalse(scores["answer_correct"])
        self.assertTrue(scores["citation_support"])
        self.assertFalse(scores["passed"])

    def test_correct_answer_needs_a_citation_that_contains_the_expected_quote(self):
        for sources, answer in (
            ([self.source], "Every 12 practice sessions"),
            ([self.source], "Every 12 practice sessions [1] [2]."),
            ([self.source.model_copy(update={"excerpt": "Record it in the Blue Ledger."})],
             "Every 12 practice sessions [1]."),
            ([self.source.model_copy(update={"manual": "atlas-ft210-simulator-manual.pdf"})],
             "Every 12 practice sessions [1]."),
        ):
            with self.subTest(sources=sources, answer=answer):
                scores = self.score(answer, *sources)
                self.assertTrue(scores["answer_correct"])
                self.assertFalse(scores["citation_support"])
                self.assertFalse(scores["passed"])

    def test_citations_accept_line_wrapping_and_require_all_labeled_evidence(self):
        followup = self.source.model_copy(update={
            "reference": 2, "page_label": "A-13", "excerpt": "The report export format is CSV.",
        })
        self.case = EvaluationCase(
            question="What are the interval and export format?",
            expected_answer="Every 12 practice sessions, CSV",
            expected_evidence=[
                {"manual": MANUAL, "page": "A-12", "quote": EVIDENCE},
                {"manual": MANUAL, "page": "A-13", "quote": followup.excerpt},
            ],
        )
        first = self.source.model_copy(update={"excerpt": EVIDENCE.replace("due every", "due\nevery")})
        self.assertFalse(self.score("Every 12 practice sessions, CSV [1].", first)["citation_support"])
        self.assertTrue(self.score("Every 12 practice sessions [1], CSV [2].", first, followup)["passed"])

    def test_answer_pattern_matches_the_whole_answer(self):
        answer = "The simulated indicator check is due **every 12 practice sessions** [1]."
        self.assertTrue(self.score(answer, self.source)["passed"])
        self.assertFalse(self.score(f"Incorrect: {answer}", self.source)["answer_correct"])

    def test_abstention_and_legacy_page_cases_use_separate_metrics(self):
        self.case = EvaluationCase(question="What is the warranty?", expect_abstention=True)
        scores = self.score(NO_ANSWER, self.source)
        self.assertTrue(scores["abstention_correct"])
        self.assertIsNone(scores["answer_correct"])
        self.assertIsNone(scores["citation_support"])
        self.assertFalse(self.score("12 months [1].", self.source)["abstention_correct"])

        self.case = EvaluationCase(question="How often?", manual=MANUAL, expected_page="A-12")
        scores = self.score("Every 12 practice sessions [1].", self.source)
        self.assertTrue(scores["citation_page_correct"])
        self.assertIsNone(scores["answer_correct"])
        self.assertIsNone(scores["citation_support"])

    def test_benchmark_labels_match_indexed_pdf_passages(self):
        rows = json.loads((EVAL_DIR / "benchmark_cases.json").read_text(encoding="utf-8"))
        manuals = {}
        for path in (EVAL_DIR / "benchmark_manuals").glob("*.pdf"):
            chunks = process_pdf(path.read_bytes(), path.name)
            self.assertGreater(len({chunk.metadata["pdf_page"] for chunk in chunks}), 1)
            manuals[path.name] = [
                SourcePassage(reference=1, manual=path.name, page_label=chunk.metadata["page"],
                              excerpt=chunk.page_content)
                for chunk in chunks
            ]

        self.assertEqual(len(rows), 24)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(sum(row.get("expect_abstention", False) for row in rows), 4)
        self.assertEqual(len(manuals), 3)
        for row in rows:
            with self.subTest(case=row["id"]):
                case = EvaluationCase.model_validate(row)
                self.assertLessEqual(case.manuals(), manuals.keys())
                for evidence in case.expected_evidence:
                    self.assertTrue(any(evidence.matches(source) for source in manuals[evidence.manual]))
