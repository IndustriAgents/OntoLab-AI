"""Verify an existing compact extraction using local Qwen. See VERIFICATION.md."""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import infer
import reliability
import score
import verify_prompt
from assignments import literal_ok
from verification_spans import quote, sentences

CAP = 1024
MAX_SENTENCES = 3
VERDICTS = {"support", "unsupported", "reverse", "uncertain"}


def contains(text, value):
    """Match complete token boundaries, including Unicode letters and digits."""
    return bool(value.strip() and value == value.strip()
                and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))


def related(original, proposed, evidence, kind):
    """Constrain edits to a mention boundary or explicit local parenthesis alias."""
    if proposed == original:
        return True
    if kind in {"integer", "decimal", "date", "string"}:
        return False
    if contains(original, proposed) or contains(proposed, original):
        return True
    return any(contains(evidence, f"{long} ({short})")
               for long, short in ((original, proposed), (proposed, original)))


def located(fact, evidence, kind):
    return (contains(evidence, fact["s"]) and contains(evidence, fact["o"])
            and literal_ok(fact["o"], kind.lower()))


def decision(item, original, reply):
    """Keep distinct support-only and repaired versions. Never change property or swap."""
    result = {"candidate": original, "reply": reply, "support": None, "repair": None}
    verdict = reply["verdict"]
    if verdict != "support":
        return dict(result, reason=verdict)
    first, last = reply["first"], reply["last"]
    try:
        evidence = quote(item["text"], first, last)
    except ValueError:
        return dict(result, reason="invalid_interval")
    if last - first + 1 > MAX_SENTENCES:
        return dict(result, reason="interval_too_wide")
    p = original["p"]
    kind = item["schema"][p]["range"]
    if located(original, evidence, kind):
        result["support"] = dict(original, e=evidence)
    revised = {"s": reply["s"], "p": p, "o": reply["o"], "e": evidence}
    if not located(revised, evidence, kind):
        reason = "unlocated_or_invalid_literal"
    elif ((revised["s"], revised["o"]) == (original["o"], original["s"])
          and original["s"] != original["o"]):
        reason = "swapped"
    elif not (related(original["s"], revised["s"], evidence, "entity")
              and related(original["o"], revised["o"], evidence, kind)):
        reason = "unrelated_edit"
    else:
        result["repair"] = revised
        return dict(result, reason="unchanged" if result["support"] == revised else "edited")
    # An untrusted edit must not replace a valid original. Log any fallback.
    result["repair"] = result["support"]
    return dict(result, reason="fallback_" + reason if result["support"] else reason)


def parse(raw, candidates):
    if not isinstance(raw, str):
        raise ValueError("expected string content")
    data = json.loads(raw, object_pairs_hook=infer.unique_keys)
    if not isinstance(data, dict) or set(data) != set(candidates):
        raise ValueError("candidate IDs differ")
    for value in data.values():
        if not isinstance(value, dict) or set(value) != {"verdict", "first", "last", "s", "o"}:
            raise ValueError("unexpected decision fields")
        if (type(value["verdict"]) is not str or value["verdict"] not in VERDICTS
                or any(type(value[k]) is not int for k in ("first", "last"))
                or any(not isinstance(value[k], str) or len(value[k]) > verify_prompt.MAX_NAME_CHARS
                       for k in ("s", "o"))):
            raise ValueError("invalid verdict, interval or mention type")
        if value["verdict"] != "support" and any(value[k] for k in ("first", "last", "s", "o")):
            raise ValueError("non-support verdict must have empty fields")
        if value["verdict"] == "support" and not all(value[k].strip() for k in ("s", "o")):
            raise ValueError("missing mention")
        for k in ("s", "o"):
            value[k].encode("utf-8")
    return data


def plan(items, base):
    jobs = []
    for item in items:
        rec = base[item["id"], 0]
        if rec["error"]:
            continue
        triples = list(dict.fromkeys(score.triple(f) for f in rec["facts"]))
        n = verify_prompt.MAX_CANDIDATES
        for start in range(0, len(triples), n):
            batch = {f"c{j}": dict(s=s, p=p, o=o)
                     for j, (s, p, o) in enumerate(triples[start:start + n], 1)}
            body = {**infer.REQUEST, **verify_prompt.request(sentences(item["text"]), item["schema"], batch),
                    "options": {**infer.OPTIONS, "num_predict": CAP}}
            jobs.append(dict(id=item["id"], call=start // n, candidates=batch, body=body))
    return jobs


def prepare(items, baseline):
    hdr, _, _ = infer.read_output(baseline)
    if hdr.get("variant") != "example":
        raise ValueError("expected the frozen compact example variant")
    expected = reliability.header(items, "example", hdr["digest"], hdr["ollama"])
    base, _ = reliability.validate(items, baseline, expected)
    jobs = plan(items, base)
    header = dict(type="header", stage="verify-v1", model=infer.MODEL,
                  digest=hdr["digest"], ollama=hdr["ollama"], input_sha256=hdr["input_sha256"],
                  baseline_sha256=infer.sha([base[i["id"], 0] for i in items]),
                  plan_sha256=infer.sha(jobs))
    return base, jobs, header


def decode(item, job, response, elapsed):
    raw = (response.get("message") or {}).get("content", "")
    error, decisions = None, []
    try:
        infer.check_complete(response, CAP)
        parsed = parse(raw, job["candidates"])
        decisions = [decision(item, f, parsed[cid]) for cid, f in job["candidates"].items()]
    except (ValueError, RecursionError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return dict(type="call", id=job["id"], call=job["call"], error=error, decisions=decisions,
                response=response, latency_s=round(elapsed, 3))


def validate(items, path, jobs, header, resume=False):
    old, records, size = infer.read_output(path)
    infer.verify_output(str(path), old, header, records, jobs)
    by_id = {i["id"]: i for i in items}
    for job in jobs:
        r = records.get((job["id"], job["call"]))
        if r is None:
            if resume:
                continue
            raise ValueError("missing verifier batch")
        if r != decode(by_id[job["id"]], job, r["response"], r["latency_s"]):
            raise ValueError("verifier record disagrees with raw reply")
    if not resume and size != path.stat().st_size:
        raise ValueError("partial trailing record")
    return records, size


def run(items, baseline, path):
    _, jobs, header = prepare(items, baseline)
    if infer.api("/api/version")["version"] != header["ollama"]:
        raise ValueError("Ollama version differs from candidate generation")
    records = {}
    if path.exists() and path.stat().st_size:
        records, size = validate(items, path, jobs, header, resume=True)
        if size < path.stat().st_size:
            os.truncate(path, size)
    by_id = {i["id"]: i for i in items}
    with path.open("a", encoding="utf-8", newline="\n") as out:
        if out.tell() == 0:
            infer.append(out, header)
        for n, job in enumerate(jobs, 1):
            if (job["id"], job["call"]) in records:
                continue
            if infer.model_digest() != header["digest"]:
                raise RuntimeError("model digest changed")
            start = time.perf_counter()
            response = infer.api("/api/chat", job["body"])
            r = decode(by_id[job["id"]], job, response, time.perf_counter() - start)
            infer.append(out, r)
            print(f"{n}/{len(jobs)}", "invalid" if r["error"] else "valid", flush=True)


def verified_row(item, original, batches, arm):
    """Count all calls. Bad batches lose their predictions but not valid sibling batches."""
    facts = [d[arm] for b in batches for d in b["decisions"] if d[arm] is not None]
    row = score.score_item(item, "single", {(item["id"], 0): dict(original, facts=facts)})
    row["expected_calls"] += len(batches)
    for batch in batches:
        row["prompt_tokens"] += batch["response"].get("prompt_eval_count") or 0
        row["output_tokens"] += batch["response"].get("eval_count") or 0
        row["latency_s"] = round(row["latency_s"] + batch["latency_s"], 3)
        if batch["error"]:
            row["invalid_calls"].append({"call": batch["call"] + 1, "error": batch["error"]})
            row["complete"] = False
            if row["labeled"]:
                for stage in ("before", "after"):
                    row[stage].update(exact=False, correct_empty=False)
    return row, facts


def evaluate(items, baseline, path):
    base, jobs, header = prepare(items, baseline)
    records, _ = validate(items, path, jobs, header)
    grouped = {i["id"]: [] for i in items}
    for job in jobs:
        grouped[job["id"]].append(records[job["id"], job["call"]])
    reasons = Counter(d["reason"] for b in records.values() for d in b["decisions"])
    results = {"header": header, "gold_sha256": infer.sha([[i["id"], i.get("facts")] for i in items]),
               "reasons": dict(reasons), "verifier_calls": len(jobs),
               "failed_batches": sum(bool(b["error"]) for b in records.values()),
               "unverified_candidates": sum(len(j["candidates"]) for j in jobs
                                            if records[j["id"], j["call"]]["error"])}
    for arm in ("baseline", "support", "repair"):
        rows, outputs = [], {}
        for item in items:
            key = item["id"]
            original = base[key, 0]
            if arm == "baseline":
                row = score.score_item(item, "single", base)
                facts = original["facts"] or []
            else:
                row, facts = verified_row(item, original, grouped[key], arm)
            rows.append(row)
            outputs[key] = facts
        results[arm] = {"all": score.metrics(rows), "scored": score.metrics([r for r in rows if r["labeled"]]),
                        "rows": rows, "outputs": outputs}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "score"))
    parser.add_argument("input")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("verifier", type=Path)
    args = parser.parse_args()
    items = infer.load_items(args.input)
    if args.action == "run":
        run(items, args.baseline, args.verifier)
    else:
        print(json.dumps(evaluate(items, args.baseline, args.verifier), indent=2))


if __name__ == "__main__":
    main()
