"""Evaluate short answers, cited evidence, and abstentions against labeled questions."""

import argparse
import asyncio
import json
import re
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Self

from pydantic import BaseModel, Field, model_validator

from app.citations import CITATION, citation_references
from app.engine import NO_ANSWER, BiomedicalAIEngine
from app.models import ChatResponse, SourcePassage
from app.utils import process_pdf


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def normalize_answer(text: str) -> str:
    text = CITATION.sub("", text).replace("*", "").replace("`", "")
    return re.sub(r" +([,.!?;:])", r"\1", normalize(text)).rstrip(" .!?")


class Evidence(BaseModel):
    manual: str
    page: str
    quote: str

    def matches(self, source: SourcePassage) -> bool:
        return (source.manual == self.manual and source.page_label == self.page
                and normalize(self.quote) in normalize(source.excerpt))


class EvaluationCase(BaseModel):
    question: str
    manual: str | None = None
    session_id: str | None = None
    expected_answer: str | None = None
    answer_pattern: str | list[str] | None = None
    expected_evidence: list[Evidence] = Field(default_factory=list)
    expect_abstention: bool = False
    expected_manual: str | None = None
    expected_page: str | None = None

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if self.expected_answer is not None:
            if not normalize_answer(self.expected_answer) or not self.expected_evidence:
                raise ValueError("An expected answer needs answer text and at least one evidence excerpt.")
        elif self.expected_evidence or self.answer_pattern is not None:
            raise ValueError("Evidence and answer patterns require an expected answer.")
        if self.expect_abstention and self.expected_answer is not None:
            raise ValueError("Use either an expected answer or an expected abstention.")
        if any(not normalize(evidence.quote) for evidence in self.expected_evidence):
            raise ValueError("Evidence quotes cannot be empty.")
        for pattern in self.answer_patterns():
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"Invalid answer pattern: {error}") from error
        if not (self.expect_abstention or self.expected_answer is not None
                or (self.expected_page and (self.expected_manual or self.manual))):
            raise ValueError("Provide an expected answer and evidence, an abstention, or legacy page labels.")
        return self

    def answer_patterns(self) -> list[str]:
        if isinstance(self.answer_pattern, str):
            return [self.answer_pattern]
        return self.answer_pattern or []

    def matches_answer(self, text: str) -> bool:
        answer = normalize_answer(text)
        return self.expected_answer is not None and (
            answer == normalize_answer(self.expected_answer)
            or any(re.fullmatch(pattern, answer) is not None for pattern in self.answer_patterns())
        )

    def manuals(self) -> set[str]:
        return {name for name in (self.manual, self.expected_manual) if name} | {
            evidence.manual for evidence in self.expected_evidence
        }


def score_response(case: EvaluationCase, response: ChatResponse) -> dict[str, bool | None]:
    scores = dict.fromkeys(("answer_correct", "citation_support", "abstention_correct", "citation_page_correct"))
    if case.expect_abstention:
        scores["abstention_correct"] = response.answer.strip() == NO_ANSWER
    else:
        references = citation_references(response.answer)
        cited = {source.reference: source for source in response.sources if source.reference in (references or ())}
        if case.expected_answer is not None:
            scores["answer_correct"] = case.matches_answer(response.answer)
            matches = {
                (index, reference)
                for index, evidence in enumerate(case.expected_evidence)
                for reference, source in cited.items()
                if evidence.matches(source)
            }
            scores["citation_support"] = (
                {index for index, _ in matches} == set(range(len(case.expected_evidence)))
                and {reference for _, reference in matches} == references
            )
        else:
            manual = case.expected_manual or case.manual
            scores["citation_page_correct"] = (
                cited.keys() == references
                and all(source.manual == manual for source in cited.values())
                and any(source.page_label == case.expected_page for source in cited.values())
            )
    return {**scores, "passed": all(value for value in scores.values() if value is not None)}


async def run_evaluation(dataset: Path, output: Path, manuals_dir: Path | None = None) -> None:
    rows = json.loads(dataset.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Provide a nonempty JSON array of labeled questions.")
    cases = [EvaluationCase.model_validate(row) for row in rows]
    required_manuals = set().union(*(case.manuals() for case in cases))
    results = []

    if manuals_dir is not None:
        pdfs = sorted(manuals_dir.glob("*.pdf"))
        if not pdfs:
            raise ValueError(f"No PDFs found in {manuals_dir}.")
        if missing := required_manuals - {pdf.name for pdf in pdfs}:
            raise ValueError(f"Provide the evaluation PDFs: {', '.join(sorted(missing))}.")

    with (TemporaryDirectory(prefix="biomedical-eval-") if manuals_dir is not None else nullcontext()) as db_dir:
        engine = BiomedicalAIEngine(db_dir=db_dir)
        if manuals_dir is not None:
            for pdf in pdfs:
                engine.update_vector_store(process_pdf(pdf.read_bytes(), pdf.name))

        indexed_manuals = set(engine.list_manuals())
        if not indexed_manuals:
            raise ValueError("Index the evaluation manuals first or pass --manuals-dir.")
        if missing := required_manuals - indexed_manuals:
            raise ValueError(f"Index the evaluation PDFs: {', '.join(sorted(missing))}.")

        reserved_sessions = {case.session_id for case in cases if case.session_id is not None}
        for index, (row, case) in enumerate(zip(rows, cases), start=1):
            session_id = case.session_id
            if session_id is None:
                session_id = f"eval-{index}"
                while session_id in reserved_sessions:
                    session_id += "-"
            started = perf_counter()
            response = await engine.answer_question(case.question, session_id, case.manual)
            elapsed_ms = round((perf_counter() - started) * 1000)
            results.append({
                **row,
                **score_response(case, response),
                "elapsed_ms": elapsed_ms,
                "result": response.model_dump(),
            })

    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for metric, label in (
        ("answer_correct", "Answer correctness"),
        ("citation_support", "Citation support"),
        ("abstention_correct", "Abstention correctness"),
        ("citation_page_correct", "Legacy citation page match"),
    ):
        scored = [row[metric] for row in results if row[metric] is not None]
        if scored:
            print(f"{label}: {sum(scored)}/{len(scored)}")
    print(f"Overall: {sum(row['passed'] for row in results)}/{len(results)}. Report: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--manuals-dir", type=Path, help="Index PDFs in a temporary evaluation database.")
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    args = parser.parse_args()
    asyncio.run(run_evaluation(args.dataset, args.output, args.manuals_dir))
