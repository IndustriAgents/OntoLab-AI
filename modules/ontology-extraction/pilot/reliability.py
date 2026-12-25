"""Experimental single-call extraction without generated quotes. See RELIABILITY.md."""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import compact
import infer
import score

VARIANTS = ("flat", "map", "example")


def occurrences(text, value):
    start = text.find(value)
    while start >= 0:
        yield start
        start = text.find(value, start + 1)


def locate(text, fact):
    """Shortest covering window, earliest on ties. A location is not evidence of entailment."""
    s, o = fact["s"], fact["o"]
    subjects = list(occurrences(text, s))
    objects = list(occurrences(text, o))
    if not subjects or not objects:
        return None
    # Merge sorted offsets. Advancing the later start could only widen the window.
    best = None
    i = j = 0
    while i < len(subjects) and j < len(objects):
        a, b = subjects[i], objects[j]
        start, end = min(a, b), max(a + len(s), b + len(o))
        candidate = (end - start, start, end, a, b)
        if best is None or candidate < best:
            best = candidate
        if a <= b:
            i += 1
        else:
            j += 1
    _, start, end, a, b = best
    return {"start": start, "end": end, "s_start": a, "o_start": b,
            "multiple": len(subjects) > 1 or len(objects) > 1}


def payload(item, variant):
    visible = {key: item[key] for key in ("text", "schema")}
    return {**infer.REQUEST, **compact.request(visible, variant),
            "options": {**infer.OPTIONS, "num_predict": infer.TOTAL_CAP}}


def header(items, variant, digest, version):
    original = infer.make_header(items, "single", digest)
    return {"type": "header", "version": 1, "model": infer.MODEL, "digest": digest,
            "ollama": version, "variant": variant, "input_sha256": original["input_sha256"],
            "requests_sha256": infer.sha([payload(i, variant) for i in items])}


def decode(item, variant, response, latency):
    raw = (response.get("message") or {}).get("content", "")
    facts, spans, error = None, [], None
    try:
        infer.check_complete(response, infer.TOTAL_CAP)
        parsed = compact.parse(raw, item, variant)
        spans = [locate(item["text"], f) for f in parsed]
        # An absent endpoint must still count in primary precision. Empty e fails grounding.
        facts = [{**f, "e": item["text"][w["start"]:w["end"]] if w else ""}
                 for f, w in zip(parsed, spans)]
    except (ValueError, RecursionError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {"type": "call", "id": item["id"], "call": 0, "cap": infer.TOTAL_CAP,
            "properties": list(item["schema"]), "raw": raw, "facts": facts, "error": error,
            "prompt_tokens": response.get("prompt_eval_count"), "output_tokens": response.get("eval_count"),
            "latency_s": round(latency, 3), "response": response, "locations": spans}


def validate(items, path, expected, resume=False):
    old, records, size = infer.read_output(path)
    calls = [infer.plan(item, "single")[0] for item in items]
    infer.verify_output(str(path), old, expected, records, calls)
    for item in items:
        record = records.get((item["id"], 0))
        if record is None:
            if resume:
                continue
            raise ValueError(f"missing call for {item['id']}")
        if record != decode(item, expected["variant"], record["response"], record["latency_s"]):
            raise ValueError(f"stored call disagrees with raw reply for {item['id']}")
    if not resume and path.stat().st_size != size:
        raise ValueError("partial trailing record")
    return records, size


def run(items, path, variant):
    digest = infer.model_digest()
    expected = header(items, variant, digest, infer.api("/api/version")["version"])
    records = {}
    if path.exists() and path.stat().st_size:
        records, size = validate(items, path, expected, resume=True)
        if size < path.stat().st_size:
            os.truncate(path, size)
    with path.open("a", encoding="utf-8", newline="\n") as out:
        if out.tell() == 0:
            infer.append(out, expected)
        for n, item in enumerate(items, 1):
            if (item["id"], 0) in records:
                continue
            if infer.model_digest() != digest:
                raise RuntimeError("model digest changed")
            body = payload(item, variant)
            start = time.perf_counter()
            response = infer.api("/api/chat", body)
            record = decode(item, variant, response, time.perf_counter() - start)
            infer.append(out, record)
            print(f"{n}/{len(items)}", "invalid" if record["error"] else "valid", flush=True)


def evaluate(items, path):
    old, _, _ = infer.read_output(path)
    if old.get("variant") not in VARIANTS:
        raise ValueError("not a reliability experiment")
    expected = header(items, old["variant"], old["digest"], old["ollama"])
    records, _ = validate(items, path, expected)
    rows = [score.score_item(i, "single", records) for i in items]
    labeled = [r for r in rows if r["labeled"]]
    result = {"header": expected, "gold_sha256": infer.sha([[i["id"], i.get("facts")] for i in items]),
              "all_calls": score.metrics(rows)["calls"], "scored": score.summarize(labeled),
              "per_item": rows, "saturated": [], "note": "after tests endpoint occurrence only"}
    if old["variant"] != "flat":
        for rec in records.values():
            counts = Counter(f["p"] for f in rec["facts"] or [])
            for p, count in counts.items():
                if count == compact.MAX_PAIRS:
                    result["saturated"].append([rec["id"], p])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "score"))
    parser.add_argument("input")
    parser.add_argument("output", type=Path, help="append-only call log")
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    items = infer.load_items(args.input)
    if args.action == "run":
        if not args.variant:
            parser.error("run requires --variant")
        run(items, args.output, args.variant)
    else:
        if args.variant:
            parser.error("score reads the variant from the call log")
        print(json.dumps(evaluate(items, args.output), indent=2))


if __name__ == "__main__":
    main()
