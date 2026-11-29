"""Evaluate manual citations and abstentions against labeled questions."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from time import perf_counter

from app.engine import NO_ANSWER, BiomedicalAIEngine


async def run_evaluation(dataset: Path, output: Path) -> None:
    cases = json.loads(dataset.read_text())
    if not cases:
        raise ValueError("Provide at least one labeled question.")

    engine = BiomedicalAIEngine()
    indexed_manuals = engine.list_manuals()
    if not indexed_manuals:
        raise ValueError("Start the API and upload the evaluation manuals first.")

    results = []
    for index, case in enumerate(cases):
        manual = case.get("manual")
        expected_manual = case.get("expected_manual", manual)
        expected_page = case.get("expected_page")
        expect_abstention = case.get("expect_abstention", False)
        if not expect_abstention and (expected_manual is None or expected_page is None):
            raise ValueError(f"Case {index + 1} needs an expected manual and page.")
        for filename in (manual, expected_manual):
            if filename and filename not in indexed_manuals:
                raise ValueError(f"Upload {filename} before running case {index + 1}.")

        started = perf_counter()
        result = await engine.answer_question(
            case["question"], case.get("session_id", f"eval-{index}"), manual,
        )
        elapsed_ms = round((perf_counter() - started) * 1000)
        references = {int(number) for number in re.findall(r"\[(\d{1,4})\]", result.answer)}
        cited = [source for source in result.sources if source.reference in references]
        wrong_manual = any(source.manual != expected_manual for source in cited)
        passed = (
            result.answer == NO_ANSWER if expect_abstention else
            not wrong_manual and any(source.page_label == expected_page for source in cited)
        )
        results.append({
            **case,
            "passed": passed,
            "elapsed_ms": elapsed_ms,
            "result": result.model_dump(),
        })

    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    passed = sum(row["passed"] for row in results)
    print(f"{passed}/{len(results)} cases passed. Report: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    args = parser.parse_args()
    asyncio.run(run_evaluation(args.dataset, args.output))
