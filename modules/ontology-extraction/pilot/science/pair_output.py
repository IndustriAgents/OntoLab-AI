"""Decode accepted candidate IDs to checked, source-bound directed facts."""

import hashlib
import math
from exclusions import lines, check
from pair_candidates import SCHEMAS
from package import grounded


def properties(family):
    return {
        f"p{idx}": dict(
            zip(("domain", "definition", "range"), prop.split("|"), strict=True)
        )
        for idx, prop in enumerate(SCHEMAS[family], 1)
    }


def join(folder, split):
    """No references are used for proposing, judging or emitting facts."""
    paths = [
        folder / f"{split}{s}.jsonl"
        for s in ("", "-candidates", "-records", "-qwen", "-mistral")
    ]
    result = []
    for x, z, records, q, m in zip(*(lines(p) for p in paths), strict=True):
        check(
            x["split"] == split
            and z["family"] == x["family"]
            and all(row["id"] == x["id"] for row in [z, records, q, m]),
            "unmatched prediction",
        )
        check(
            hashlib.sha256(x["text"].encode()).hexdigest() == z["text_hash"],
            "text changed",
        )
        candidates = z["candidates"]
        ids = {c["cid"] for c in candidates}
        check(
            len(ids) == len(candidates)
            and ids == q["margins"].keys() == m["margins"].keys(),
            "missing or duplicated verdict",
        )
        rec = {tuple(c["triple"]): c["record_score"] for c in records["candidates"]}
        for c in candidates:
            c["qwen"] = q["margins"][c["cid"]]
            c["mistral"] = m["margins"][c["cid"]]
            c["record"] = rec.get(tuple(c["triple"]), 0)
            check(
                all(
                    math.isfinite(c[k])
                    for k in (
                        "qwen",
                        "mistral",
                        "forward",
                        "reverse",
                        "domain",
                        "range",
                        "record",
                    )
                ),
                "non-finite scores",
            )
        row = dict(
            id=x["id"],
            family=x["family"],
            split=split,
            text=x["text"],
            schema=properties(x["family"]),
            candidates=candidates,
            records=records["candidates"],
        )
        for group in (candidates, row["records"]):
            facts = grounded(row, [c["triple"] for c in group])
            check(
                all(
                    f["e"] == c["evidence"]["quote"]
                    and f["offsets"]
                    == {k: v for k, v in c["evidence"].items() if k != "quote"}
                    for f, c in zip(facts, group, strict=True)
                ),
                "incorrect evidence",
            )
        result.append(row)
    check(
        len(result)
        == len({x["id"] for x in result})
        == {"validation": 75, "fresh": 96}[split],
        "invalid quota",
    )
    return result


def conflict(a, b):
    """Remove redundant boundary variants of the same directed relation."""
    if a["triple"][1] != b["triple"][1]:
        return False
    for role in ("subject", "object"):
        i, j = a["evidence"][role]
        k, end = b["evidence"][role]
        if max(i, k) >= min(j, end):
            return False
    return True


def keep(candidates, values, threshold):
    check(
        len(candidates) == len(values) and 0 <= threshold <= 1, "bad score dimensions"
    )
    selected = []
    for i in sorted(
        range(len(values)), key=lambda i: (-values[i], candidates[i]["cid"])
    ):
        check(math.isfinite(values[i]) and 0 <= values[i] <= 1, "bad score")
        if values[i] >= threshold and not any(
            conflict(candidates[i], candidates[j]) for j in selected
        ):
            selected.append(i)
    return selected


def export(row, values, threshold):
    candidates = row["candidates"]
    chosen = keep(candidates, values, threshold)
    facts = grounded(row, [candidates[i]["triple"] for i in chosen])
    for fact, i in zip(facts, chosen, strict=True):
        fact.update(candidate_id=candidates[i]["cid"], confidence=values[i])
    return dict(
        id=row["id"],
        family=row["family"],
        schema=row["schema"],
        status="extracted" if facts else "abstained" if candidates else "no_candidates",
        facts=facts,
    )


def validate_output(row, item, values, threshold):
    check(
        set(item) == {"id", "family", "schema", "status", "facts"}
        and (item["id"], item["family"], item["schema"])
        == (row["id"], row["family"], row["schema"]),
        "wrong document or schema",
    )
    expected = export(row, values, threshold)
    check(item == expected, "invalid structure, decision, evidence or direction")
