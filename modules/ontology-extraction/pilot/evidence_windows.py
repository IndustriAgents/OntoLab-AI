"""Post-hoc diagnostic. Expand compact extraction offsets without a model call."""
import argparse
import json
from pathlib import Path

import infer
import reliability
from verification_spans import ranges


def expand(text, location):
    """Expand the actual offsets, avoiding re-alignment to a repeated substring."""
    if location is None:
        return ""
    start, end = location["start"], location["end"]
    if not 0 <= start < end <= len(text):
        raise ValueError("invalid mention window")
    spans = [(a, b) for a, b in ranges(text) if b > start and a < end]
    if not spans:
        raise ValueError("no matching sentence")
    return text[spans[0][0]:spans[-1][1]]


def expand_outputs(items, baseline):
    header, _, _ = infer.read_output(baseline)
    expected = reliability.header(items, header["variant"], header["digest"], header["ollama"])
    records, _ = reliability.validate(items, baseline, expected)
    for item in items:
        rec = records[item["id"], 0]
        facts = [dict(f, e=expand(item["text"], loc))
                 for f, loc in zip(rec["facts"] or [], rec["locations"], strict=True)]
        yield {"id": item["id"], "status": "invalid" if rec["error"] else "unverified",
               "candidates": facts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    for row in expand_outputs(infer.load_items(args.input), args.baseline):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
