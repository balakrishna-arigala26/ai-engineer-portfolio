"""Check explicit numerical intervals in comparisons of named manuals."""

import re
from collections import defaultdict

from app.models import SourcePassage

DURATION = re.compile(r"\b(\d+(?:\.\d+)?)\s*[- ]?\s*(hour|day|week|month|year)s?\b", re.I)


def intervals_supported(answer: str, sources: list[SourcePassage], references: set[int]) -> bool:
    """Check explicit comparisons where each manual gives one clear interval.

    Use only distinct leading names shared by a filename and its passage heading.
    Leave ambiguous headings and multi-schedule manuals to ordinary citation checks.
    """
    if not DURATION.search(answer) or len({s.manual for s in sources}) < 2:
        return True

    names = {}
    intervals = defaultdict(set)
    for source in sources:
        heading = re.match(r"\s*([^\W_]+)\b", source.excerpt.casefold())
        filename = re.match(r"[^\W_]+", source.manual.casefold())
        if not heading or not filename or heading[1] != filename[0]:
            continue
        name = heading[1]
        if names.setdefault(name, source.manual) != source.manual:
            return True
        if source.reference in references:
            intervals[name].update(DURATION.findall(source.excerpt.casefold()))

    if len(names) < 2:
        return True
    marker = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    for sentence in re.split(r"[!?;\n]|\.(?!\d)", answer.casefold()):
        # Prefer "30 days for Atlas" over the previous name in a comparison.
        for duration in DURATION.finditer(sentence):
            after = sentence[duration.end():]
            prefix = re.match(r"\s+for\s+(?:the\s+)?", after)
            mention = marker.match(after, prefix.end()) if prefix else None
            if not mention:
                previous = list(marker.finditer(sentence, 0, duration.start()))
                if not previous:
                    continue
                mention = previous[-1]
            evidence = intervals[mention[0]]
            if not evidence or (len(evidence) == 1 and duration.groups() not in evidence):
                return False
    return True
