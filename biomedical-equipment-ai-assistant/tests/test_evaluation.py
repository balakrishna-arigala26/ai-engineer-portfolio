import json
import unittest
from pathlib import Path

from app.engine import NO_ANSWER
from app.models import ChatResponse, SourcePassage
from app.utils import process_pdf
from eval.evaluate_answer_scorer import HOLDOUT_SET, evaluate_answer_scorer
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
        self.assertTrue(self.score("Every 12 practice sessions, CSV [1, 2].", first, followup)["passed"])
        self.assertTrue(self.score("Every 12 practice sessions, CSV [ 2 , 1, 2 ].", first, followup)["passed"])
        invalid_group = self.score("Every 12 practice sessions, CSV [1, 2, 99].", first, followup)
        self.assertTrue(invalid_group["answer_correct"])
        self.assertFalse(invalid_group["citation_support"])
        malformed_group = self.score("Every 12 practice sessions, CSV [1, 2] [2, x].", first, followup)
        self.assertFalse(malformed_group["citation_support"])

    def test_answer_pattern_matches_the_whole_answer(self):
        answer = "The simulated indicator check is due **every 12 practice sessions** [1]."
        self.assertTrue(self.score(answer, self.source)["passed"])
        self.assertFalse(self.score(f"Incorrect: {answer}", self.source)["answer_correct"])

    def test_live_paraphrases_accept_correct_facts_and_reject_conflicting_facts(self):
        rows = json.loads((EVAL_DIR / "benchmark_cases.json").read_text(encoding="utf-8"))
        cases = {row["id"]: EvaluationCase.model_validate(row) for row in rows}
        for case_id, references, observed, alternate, wrong in (
            (
                "bench-03", (1,),
                "The simulated indicator check should be recorded in the Blue Ledger [1].",
                "Each indicator check is logged in the Blue Ledger.",
                ("The simulated indicator check should be recorded in the Copper Ledger.",),
            ),
            (
                "bench-04", (1,),
                "The Atlas FT-200 uses CSV to export its practice report [1].",
                "Atlas FT-200 uses the CSV format to export the reports.",
                ("The Atlas FT-200 uses JSON to export its practice report.",),
            ),
            (
                "bench-06", (2,),
                "The simulator displays a six-character classroom code when a practice session starts [2].",
                "The classroom code consists of 6 characters.",
                (
                    "The simulator displays a seven-character classroom code when a practice session starts.",
                    "The classroom code is not six characters.",
                ),
            ),
            (
                "bench-11", (1,),
                "The simulated indicator check should be recorded in the Copper Ledger [1].",
                "Each indicator check is logged in the Copper Ledger.",
                ("The simulated indicator check should be recorded in the Blue Ledger.",),
            ),
            (
                "bench-12", (1,),
                "The Atlas FT-210 uses JSON to export its practice report [1].",
                "The Atlas FT-210 uses the JSON format to export its practice report.",
                ("The Atlas FT-210 uses CSV to export its practice report.",),
            ),
            (
                "bench-15", (1,),
                "Besides the practice group, the exported report includes the exercise difficulty [1].",
                "The other report field is exercise difficulty.",
                (
                    "Besides the practice group, the exported report includes the scenario label.",
                    "The exported report excludes exercise difficulty.",
                ),
            ),
            (
                "bench-19", (1,),
                "Each simulated ready-check should be recorded in the Green Register [1].",
                "Log each simulated ready check in the Green Register.",
                (
                    "Each simulated ready-check should be recorded in the Copper Ledger.",
                    "Each simulated ready-check should not be recorded in the Green Register.",
                ),
            ),
            (
                "bench-20", (2,),
                "Instructor review begins after the scenario moves to the Archive tab [2].",
                "The scenario enters the Archive tab before instructor review starts.",
                (
                    "Instructor review begins after the scenario moves to the Review tab.",
                    "Instructor review begins before the scenario moves to the Archive tab.",
                ),
            ),
            (
                "bench-22", (2, 1),
                "The Orion QC-40 default training profile is Meadow [2], and the report export format is TSV [1].",
                "The Orion QC-40 uses Meadow as its default training profile and exports reports as TSV.",
                (
                    "The Orion QC-40 default training profile is Meadow and the report export format is CSV.",
                    "The Orion QC-40 default training profile is Harbor and the report export format is TSV.",
                    "The Orion QC-40 default training profile is TSV and the report export format is Meadow.",
                ),
            ),
        ):
            self.case = cases[case_id]
            sources = [
                SourcePassage(reference=reference, manual=evidence.manual,
                              page_label=evidence.page, excerpt=evidence.quote)
                for reference, evidence in zip(references, self.case.expected_evidence, strict=True)
            ]
            citations = " ".join(f"[{reference}]" for reference in references)
            for answer in (observed, f"{alternate} {citations}"):
                with self.subTest(case=case_id, answer=answer):
                    self.assertTrue(self.score(answer, *sources)["passed"])
            for answer in (*wrong, f"{alternate} Actually, the manual is wrong."):
                with self.subTest(case=case_id, answer=answer):
                    scores = self.score(f"{answer} {citations}", *sources)
                    self.assertFalse(scores["answer_correct"])
                    self.assertTrue(scores["citation_support"])
                    self.assertFalse(scores["passed"])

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
        self.assertFalse(self.score("Every 12 practice sessions [1, 99].", self.source)["citation_page_correct"])

    def test_answer_scorer_accepts_correct_and_rejects_wrong_development_answers(self):
        for case_id, correct_accepted, incorrect_accepted in evaluate_answer_scorer():
            with self.subTest(case=case_id):
                self.assertTrue(correct_accepted)
                self.assertFalse(incorrect_accepted)

    def test_answer_scorer_rejects_wrong_answers_in_the_holdout_set(self):
        for case_id, _, incorrect_accepted in evaluate_answer_scorer(EVAL_DIR / HOLDOUT_SET):
            with self.subTest(case=case_id):
                self.assertFalse(incorrect_accepted)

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
