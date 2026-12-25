"""Reproducible sentence indices and verbatim source ranges for verification."""
import re

BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9“"(])|[\r\n]+')
ABBREVIATION = re.compile(r"\b(?:[A-Z]|Fig|Dr|Mr|Ms|Prof|No|e\.g|i\.e|et al)\.$")


def ranges(text):
    """Return half-open character offsets. Sentence IDs are one-based in prompts."""
    spans = []
    start = 0
    for match in BOUNDARY.finditer(text):
        if "\n" not in match.group() and ABBREVIATION.search(text[start:match.start()]):
            continue
        if start < match.start():
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def sentences(text):
    return [text[a:b] for a, b in ranges(text)]


def quote(text, first, last):
    spans = ranges(text)
    if type(first) is not int or type(last) is not int or not 1 <= first <= last <= len(spans):
        raise ValueError("invalid sentence interval")
    return text[spans[first - 1][0]:spans[last - 1][1]]
