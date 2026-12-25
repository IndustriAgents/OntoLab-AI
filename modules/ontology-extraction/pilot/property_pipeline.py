"""Property-wise extraction and window-based verification. See PROPERTY_PIPELINE.md."""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import compact
import infer
import reliability
import score
import verify_relations
import window_prompt
from verification_spans import ranges

VERIFY_CAP = 128
LITERALS = {"integer", "decimal", "date", "string"}


def property_jobs(items):
    """Match the compact extractor's per-document generation budget and instructions."""
    jobs = []
    for item in items:
        schema = item["schema"]
        if len(schema) > infer.TOTAL_CAP:
            raise ValueError("not enough generation tokens for one per property")
        cap, remainder = divmod(infer.TOTAL_CAP, len(schema))
        for index, (p, spec) in enumerate(schema.items()):
            visible = {"text": item["text"], "schema": {p: spec}}
            body = reliability.payload(visible, "example")
            body["options"]["num_predict"] = cap + int(index < remainder)
            jobs.append(dict(id=item["id"], call=index, property=p, body=body))
    return jobs


def _mentions(text, value):
    if not value.strip() or value != value.strip():
        return []
    return [(m.start(), m.end()) for m in re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text)]


def evidence_window(text, s, o):
    """Find minimal sentence covers, with a preceding sentence for context.

    If several local mentions can support the fact, include them in one contiguous
    excerpt. Preserve widely separated mentions via a full-text fallback.
    """
    units = ranges(text)

    def hits(value):
        result = set()
        for start, end in _mentions(text, value):
            touched = [n for n, (a, b) in enumerate(units) if start < b and end > a]
            if touched:
                result.add((touched[0], touched[-1]))
        return result

    subjects, objects = hits(s), hits(o)
    if not subjects or not objects:
        return None
    # Keep only minimal local covers. A wider range containing a shorter
    # complete range is redundant. Distant mentions use the fallback below.
    covers = set()
    for a, b in subjects:
        for c, d in objects:
            lo, hi = min(a, c), max(b, d)
            if hi - lo <= 2:
                covers.add((lo, hi))
    minimal = sorted((i, j) for i, j in covers
                     if not any((a, b) != (i, j) and i <= a <= b <= j for a, b in covers))
    if minimal:
        first, last = max(0, minimal[0][0] - 1), max(j for _, j in minimal)
    else:
        first, last = 0, len(units) - 1
    start, end = units[first][0], units[last][1]
    return dict(first=first + 1, last=last + 1, start=start, end=end,
                alternatives=[[a + 1, b + 1] for a, b in minimal],
                fallback=not minimal, text=text[start:end])


def names(value, evidence, kind):
    """Offer only source-attested spelling variants. Do not guess missing entities."""
    choices = [value]
    if kind in LITERALS:
        return choices
    bare = re.sub(r"^(?:[Tt]he|[Aa]n?)\s+", "", value)
    head = re.sub(r"\s*\([^()]+\)$", "", bare).strip()
    options = [head or bare]
    alias = re.fullmatch(r".+?\s+\(([A-Z][A-Z0-9-]{1,14})\)", value)
    if alias:
        options.append(alias[1])
    for name in options:
        if name not in choices and verify_relations.contains(evidence, name):
            choices.append(name)
    return choices


def verification_jobs(items, pools):
    """A shared triple on the same document is verified just once."""
    jobs, windows = [], {}
    for item in items:
        key, text = item["id"], item["text"]
        windows[key] = {}
        triples = sorted({score.triple(f) for pool in pools.values() for f in pool[key]["facts"]})
        for triple in triples:
            s, p, o = triple
            spec = item["schema"][p]
            window = evidence_window(text, s, o)
            windows[key][triple] = window
            if window is None:
                continue
            excerpt = window["text"]
            subject = names(s, excerpt, "entity")
            obj = names(o, excerpt, spec["range"])
            candidate = dict(s=s, p=p, o=o)
            request = window_prompt.request(spec, candidate, excerpt, subject, obj)
            body = {**infer.REQUEST, **request, "options": {**infer.OPTIONS, "num_predict": VERIFY_CAP}}
            jobs.append(dict(id=key, call=len(windows[key]) - 1, candidate=candidate, window=window,
                             subjects=subject, objects=obj, kind=spec["range"], body=body))
    return jobs, windows


def parse_verdict(raw, job):
    reply = json.loads(raw, object_pairs_hook=infer.unique_keys)
    if not isinstance(reply, dict) or set(reply) != {"verdict", "subject", "object"}:
        raise ValueError("expected one verdict and two mention indices")
    if reply["verdict"] not in window_prompt.VERDICTS:
        raise ValueError("invalid verdict")
    for field in ("subject", "object"):
        index = reply[field]
        if type(index) is not int or not 0 <= index < len(job[field + "s"]):
            raise ValueError("invalid mention index")
    return reply


def decode(job, response, elapsed):
    raw = (response.get("message") or {}).get("content", "")
    cap = job["body"]["options"]["num_predict"]
    value = error = None
    try:
        infer.check_complete(response, cap)
        if not isinstance(raw, str):
            raise ValueError("response content must be a string")
        if "property" in job:
            value = compact.parse(raw, {"schema": {job["property"]: {}}}, "example")
        else:
            value = parse_verdict(raw, job)
    except (ValueError, RecursionError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return dict(type="call", id=job["id"], call=job["call"], value=value, error=error,
                latency_s=round(elapsed, 3), response=response)


def header(items, jobs, stage, digest, version, parents=None):
    return dict(type="header", stage=stage, model=infer.MODEL, digest=digest, ollama=version,
                input_sha256=infer.make_header(items, "single", digest)["input_sha256"],
                jobs_sha256=infer.sha(jobs), sources=parents or {})


def checked(path, expected, jobs, resume=False):
    old, records, size = infer.read_output(path)
    infer.verify_output(str(path), old, expected, records, jobs)
    if old != expected:
        raise ValueError("unexpected call header")
    for job in jobs:
        r = records.get((job["id"], job["call"]))
        if r is None:
            if resume:
                continue
            raise ValueError("missing call")
        if r != decode(job, r["response"], r["latency_s"]):
            raise ValueError("record differs from raw response")
    if not resume and path.stat().st_size != size:
        raise ValueError("incomplete trailing data")
    return records, size


def run(path, expected, jobs):
    records = {}
    if path.exists() and path.stat().st_size:
        records, size = checked(path, expected, jobs, resume=True)
        if size < path.stat().st_size:
            os.truncate(path, size)
    with path.open("a", encoding="utf-8", newline="\n") as out:
        if out.tell() == 0:
            infer.append(out, expected)
        for n, job in enumerate(jobs, 1):
            if (job["id"], job["call"]) in records:
                continue
            if infer.model_digest() != expected["digest"]:
                raise RuntimeError("model digest changed")
            start = time.perf_counter()
            response = infer.api("/api/chat", job["body"])
            r = decode(job, response, time.perf_counter() - start)
            infer.append(out, r)
            print(f"{n}/{len(jobs)}", "invalid" if r["error"] else "valid", flush=True)


def load_candidates(items, extraction, joint=None):
    """Validate prompt hashes and replay parsers without accessing a running model."""
    hdr, _, _ = infer.read_output(extraction)
    jobs = property_jobs(items)
    version, digest = hdr["ollama"], hdr["digest"]
    expected = header(items, jobs, "property-v1", digest, version)
    records, _ = checked(extraction, expected, jobs)
    pools = {"property": {i["id"]: dict(facts=[], records=[]) for i in items}}
    for job in jobs:
        r = records[job["id"], job["call"]]
        group = pools["property"][job["id"]]
        group["records"].append(r)
        group["facts"].extend(r["value"] or [])
    if joint is not None:
        previous = reliability.header(items, "example", digest, version)
        calls, _ = reliability.validate(items, joint, previous)
        pools["joint"] = {key: dict(facts=r["facts"] or [], records=[r]) for (key, _), r in calls.items()}
    stamps = {arm: infer.sha([r for group in groups.values() for r in group["records"]])
              for arm, groups in pools.items()}
    jobs, windows = verification_jobs(items, pools)
    expected = header(items, jobs, "window-v1", digest, version, stamps)
    return pools, windows, jobs, expected


def verdict(job, record):
    """Only explicit support is accepted. Keep errors and deferrals separate."""
    if record["error"]:
        return {"status": "invalid_call"}
    answer = record["value"]
    if answer["verdict"] != "support":
        return {"status": answer["verdict"]}
    candidate, excerpt = job["candidate"], job["window"]["text"]
    if not verify_relations.located(candidate, excerpt, job["kind"]):
        return {"status": "invalid_literal"}
    kept = dict(candidate, e=excerpt)
    revised = dict(kept, s=job["subjects"][answer["subject"]], o=job["objects"][answer["object"]])
    if not verify_relations.located(revised, excerpt, job["kind"]):
        raise ValueError("unattested name option")
    if kept["s"] != kept["o"] and (revised["s"], revised["o"]) == (kept["o"], kept["s"]):
        return {"status": "reverse"}
    return dict(status="edited" if revised != kept else "unchanged", support=kept, repair=revised)


def score_row(item, facts, calls):
    """Count every model call. Incomplete items can retain valid sibling predictions."""
    key = item["id"]
    aggregate = dict(facts=facts, call=0, error=None, prompt_tokens=0, output_tokens=0, latency_s=0)
    errors = []
    for n, r in enumerate(calls):
        aggregate["latency_s"] += r["latency_s"]
        aggregate["prompt_tokens"] += r["response"].get("prompt_eval_count") or 0
        aggregate["output_tokens"] += r["response"].get("eval_count") or 0
        if r["error"]:
            errors.append({"call": n, "error": r["error"]})
    row = score.score_item(item, "single", {(key, 0): aggregate})
    row.update(expected_calls=len(calls), invalid_calls=errors, complete=not errors)
    if errors and row["labeled"]:
        for stage in ("before", "after"):
            row[stage].update(exact=False, correct_empty=False)
    return row


def evaluate(items, extraction, verification, joint=None):
    pools, windows, jobs, expected = load_candidates(items, extraction, joint)
    records, _ = checked(verification, expected, jobs)
    verified = {}
    for job in jobs:
        r = records[job["id"], job["call"]]
        verified[job["id"], score.triple(job["candidate"])] = (verdict(job, r), r)
    result = {"header": expected, "gold_sha256": infer.sha([[i["id"], i.get("facts")] for i in items]),
              "unique_verifier_calls": len(jobs), "arms": {}, "audit": {}}
    for arm, groups in pools.items():
        modes = {k: {"rows": [], "outputs": {}} for k in ("raw", "support", "repair")}
        audit, reasons = {}, Counter()
        for item in items:
            key = item["id"]
            group = groups[key]
            facts = {k: [] for k in modes}
            extra, audit[key] = [], []
            for f in group["facts"]:
                triple = score.triple(f)
                win = windows[key][triple]
                facts["raw"].append(dict(f, e=win["text"] if win else ""))
            for triple in dict.fromkeys(score.triple(f) for f in group["facts"]):
                win = windows[key][triple]
                if win is None:
                    decision = {"status": "unlocated"}
                else:
                    decision, rec = verified[key, triple]
                    extra.append(rec)
                audit[key].append(dict(triple=triple, window=win, **decision))
                reasons[decision["status"]] += 1
                for mode in ("support", "repair"):
                    if mode in decision:
                        facts[mode].append(decision[mode])
            for mode, data in modes.items():
                calls = group["records"] + ([] if mode == "raw" else extra)
                data["outputs"][key] = facts[mode]
                data["rows"].append(score_row(item, facts[mode], calls))
        result["audit"][arm] = {"reasons": dict(reasons), "items": audit}
        for mode, data in modes.items():
            label = arm + "_" + mode
            result["arms"][label] = {**data, "all": score.metrics(data["rows"]),
                                    "scored": score.metrics([r for r in data["rows"] if r["labeled"]])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "verify", "score"))
    parser.add_argument("input")
    parser.add_argument("extraction", type=Path)
    parser.add_argument("verification", type=Path, nargs="?")
    parser.add_argument("--joint", type=Path, help="optional frozen compact example control log")
    args = parser.parse_args()
    items = infer.load_items(args.input)
    if args.action == "extract":
        if args.verification or args.joint:
            parser.error("extract takes only the input and extraction log")
        jobs = property_jobs(items)
        expected = header(items, jobs, "property-v1", infer.model_digest(), infer.api("/api/version")["version"])
        run(args.extraction, expected, jobs)
    elif not args.verification:
        parser.error("verify and score require the verification log")
    elif args.action == "verify":
        _, _, jobs, expected = load_candidates(items, args.extraction, args.joint)
        if infer.api("/api/version")["version"] != expected["ollama"]:
            raise ValueError("Ollama version changed")
        run(args.verification, expected, jobs)
    else:
        print(json.dumps(evaluate(items, args.extraction, args.verification, args.joint), indent=2))


if __name__ == "__main__":
    main()
