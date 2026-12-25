"""Form a new evaluation panel before annotation or model scoring."""

from collections import defaultdict
from pathlib import Path
import json
import re
import sys
from choose import ngrams
from exclusions import lines, check, normalized, sha
from pair_schema import FRESH
from prepare import dump

OMIT = re.compile(
    r"\b(?:human subjects|anonym\w*|identifia\w*|employees?|student\w*|patient\w*|"
    r"facial|trauma|confidential|football players|volunteers?|privacy|identity|interview\w*|"
    r"questionnaire\w*|sensitive data|\w*infection\w*|individual records|personal data|"
    r"surveillance|clinic\w*|disease\w*|combat|attack\w*|weapon\w*|bomb\w*|military|"
    r"pathogen\w*|encryption|exploit\w*|crypt\w*|participants?|subjects?|"
    r"survey respondents?|medicine|therapy|tissue|culturing|patient\w*)\b",
    re.I,
)


def grams(text):
    s = normalized(text)
    return {s[i : i + 5] for i in range(len(s) - 4)}


def select(base, folder, staging, backup):
    old = [
        x
        for f in ("sources", "spare", "validation-reserved", "test-reserved")
        for x in lines(base / (f + ".jsonl"))
    ]
    screen = base / "screen"
    registry = json.loads((screen / "registry.json").read_text())
    check(registry["reference"] == sha(screen / "reference.txt"), "corrupt registry")
    meta = {
        x["doi"]: x
        for directory in (backup, staging)
        for f in (directory / "reserve-status").glob("*.json")
        for x in json.loads(f.read_text())
        if "doi" in x
    }
    eligible = defaultdict(list)
    for path, prefix in [(folder / "screen", ""), (screen, "reserve-")]:
        for row, raw, line in zip(
            lines(path / (prefix + "pool.jsonl")),
            (path / (prefix + "matches")).read_text().splitlines(),
            (path / (prefix + "pool.txt")).read_text().splitlines(),
            strict=True,
        ):
            check(normalized(row["text"]) == line, "screen mismatch")
            rec = meta.get(row["source"], {})
            hits, peak = raw.split()
            if (
                row["family"] not in FRESH
                or int(hits)
                or float(peak) >= 0.60
                or row["source"] in registry["ids"]
                or normalized(row["title"]) in registry["titles"]
                or rec.get("license") not in ("cc by", "cc0")
                or not rec.get("pmcid")
                or rec.get("isOpenAccess") != "Y"
                or rec.get("commentCorrectionList")
                or "research-article"
                not in rec.get("pubTypeList", {}).get("pubType", [])
                or re.search(
                    "retract|corrected|expression of concern",
                    str(rec.get("pubTypeList", "")),
                    re.I,
                )
                or OMIT.search(row["abstract"] + " " + row["title"])
            ):
                continue
            eligible[row["family"]].append(
                dict(
                    row,
                    license=rec["license"],
                    pmcid=rec["pmcid"],
                    max_overlap=float(peak),
                    split="fresh",
                )
            )
    seen = [
        (
            x["source"],
            normalized(x["title"]),
            ngrams(x["text"], 8),
            ngrams(x["abstract"], 4),
            grams(x["text"]),
        )
        for x in old
    ]
    selected = []
    for family in FRESH:
        group = []
        pending = []
        for x in sorted(eligible[family], key=lambda z: z["id"]):
            sig = (
                x["source"],
                normalized(x["title"]),
                ngrams(x["text"], 8),
                ngrams(x["abstract"], 4),
                grams(x["text"]),
            )
            if any(
                sig[0] == a
                or sig[1] == b
                or not sig[2].isdisjoint(c)
                or len(sig[3] & d) >= 0.25 * min(len(sig[3]), len(d))
                or len(sig[4] & e) >= 0.6 * min(len(sig[4]), len(e))
                for a, b, c, d, e in seen + pending
            ):
                continue
            pending.append(sig)
            group.append(x)
            if len(group) == 12:
                break
        print(family, len(group))
        if len(group) == 12:
            selected.extend(group)
            seen.extend(pending)
        if len(selected) == 96:
            break
    check(
        len(selected) == 96 and len({x["pmcid"] for x in selected}) == 96,
        "insufficient eligible documents",
    )
    check(
        {x["family"] for x in old}.isdisjoint(x["family"] for x in selected),
        "family overlap",
    )
    dump(folder / "fresh.jsonl", selected)


if __name__ == "__main__":
    select(*map(Path, sys.argv[1:]))
