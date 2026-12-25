"""Offline replay of the illustrative routing thresholds in tests/check.cjs."""
import json
from pathlib import Path
import sys


def route(case):
    for flag, action in (("budgetStop", "defer"), ("truncated", "retry"),
                         ("conflict", "review"), ("undisclosed", "unresolved")):
        if case.get(flag):
            return action
    if case["presence"] < 0.1:
        return "skip"
    if case["presence"] <= 0.85:
        return "expand"
    if case.get("missingSubject"):
        return "find_subject"
    if (case.get("empty") or case.get("residual") or case["coverage"] <= 0.90
            or case["top"] < 0.85 or case["top"] - case["second"] < 0.20):
        return "extract"
    return "verify"


if __name__ == "__main__":
    fixtures = Path(__file__).resolve().parents[1] / "tests/routes.json"
    with Path(sys.argv[1]).open("x", encoding="utf-8") as output:
        for case in json.loads(fixtures.read_text()):
            action = route(case)
            if action != case["expected"]:
                raise ValueError(case["name"])
            print(json.dumps({"name": case["name"], "action": action}), file=output)
