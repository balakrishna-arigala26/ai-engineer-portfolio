"""Measure answer-scoring errors on a separate set of labeled responses."""

import argparse
import json
from pathlib import Path

from eval.evaluate_rag import EvaluationCase

EVAL_DIR = Path(__file__).resolve().parent
DEVELOPMENT_SET = "answer_scorer_validation.json"
HOLDOUT_SET = "answer_scorer_holdout.json"


def evaluate_answer_scorer(responses: Path | None = None) -> list[tuple[str, bool, bool]]:
    """Return the case ID and whether each correct and incorrect answer was accepted."""
    cases = json.loads((EVAL_DIR / "benchmark_cases.json").read_text(encoding="utf-8"))
    by_id = {case["id"]: EvaluationCase.model_validate(case) for case in cases}
    validation = json.loads((responses or EVAL_DIR / DEVELOPMENT_SET).read_text(encoding="utf-8"))
    results = []
    seen = set()
    for item in validation:
        case_id = item["case_id"]
        case = by_id.get(case_id)
        if case is None or case.expected_answer is None or case_id in seen:
            raise ValueError(f"Validation requires one pair per answerable benchmark case: {case_id}")
        correct, incorrect = item["correct"], item["incorrect"]
        if not correct.strip() or not incorrect.strip() or correct == incorrect:
            raise ValueError(f"Provide distinct, nonempty answers for {case_id}.")
        seen.add(case_id)
        results.append((case_id, case.matches_answer(correct), case.matches_answer(incorrect)))
    if not results:
        raise ValueError("The answer scorer validation set is empty.")
    return results


def print_results(results: list[tuple[str, bool, bool]]) -> None:
    missed = [case_id for case_id, correct, _ in results if not correct]
    false_accepts = [case_id for case_id, _, incorrect in results if incorrect]
    total = len(results)
    print(f"Correct answers accepted: {total - len(missed)}/{total}")
    print(f"Wrong answers rejected: {total - len(false_accepts)}/{total}")
    if missed:
        print(f"False negatives: {', '.join(missed)}")
    if false_accepts:
        print(f"False positives: {', '.join(false_accepts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, help="Read an alternate validation set.")
    args = parser.parse_args()
    print_results(evaluate_answer_scorer(args.responses))
