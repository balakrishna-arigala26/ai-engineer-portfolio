"""Parse the numeric citation markers shared by chat and evaluation."""

import re

CITATION = re.compile(r"\[\s*(\d{1,4}(?:\s*,\s*\d{1,4})*)\s*\]")
BRACKETED_TEXT = re.compile(r"\[([^]]*)(?:\]|$)")
NUMERIC_ITEM = re.compile(r"(?:^|[,\[])\s*[+-]?\s*\d+(?!\w)")


def citation_references(answer: str) -> set[int] | None:
    """Return all cited IDs, or None if a numeric citation is malformed."""
    references = set()
    for bracket in BRACKETED_TEXT.finditer(answer):
        match = CITATION.fullmatch(bracket.group())
        if match:
            references.update(int(number) for number in match[1].split(","))
        elif NUMERIC_ITEM.search(bracket[1]):
            return None
    return references if 0 not in references else None
