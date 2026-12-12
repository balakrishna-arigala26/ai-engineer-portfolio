"""Measure answer-scoring errors on a separate set of labeled responses."""

import json
from pathlib import Path

from eval.evaluate_rag import EvaluationCase

EVAL_DIR = Path(__file__).resolve().parent


def evaluate_answer_scorer() -> list[tuple[str, bool, bool]]:
    """Return the case ID and whether each correct and incorrect answer was accepted."""
    cases = json.loads((EVAL_DIR / "benchmark_cases.json").read_text(encoding="utf-8"))
    by_id = {case["id"]: EvaluationCase.model_validate(case) for case in cases}
    validation = json.loads((EVAL_DIR / "answer_scorer_validation.json").read_text(encoding="utf-8"))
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


if __name__ == "__main__":
    results = evaluate_answer_scorer()
    missed = [case_id for case_id, correct, _ in results if not correct]
    false_accepts = [case_id for case_id, _, incorrect in results if incorrect]
    total = len(results)
    print(f"Correct answers accepted: {total - len(missed)}/{total}")
    print(f"Wrong answers rejected: {total - len(false_accepts)}/{total}")
    if missed:
        print(f"False negatives: {', '.join(missed)}")
    if false_accepts:
        print(f"False positives: {', '.join(false_accepts)}")
