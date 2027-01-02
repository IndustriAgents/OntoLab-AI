"""Build the offline literature leaderboard from reviewed public observations."""
import argparse
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from publication import report

ROOT = Path(__file__).parent
DATASET_METRICS = {"WebNLG", "TekGen", "Unfiltered"}
METRICS = DATASET_METRICS | {"Precision", "Recall", "Entity F1", "Property F1", "Evidence F1"}


def load_catalog():
    return json.loads((ROOT / "results.json").read_text(encoding="utf-8"))


def check_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username:
        raise ValueError(f"Expected a public HTTPS source: {url}")


def validate(data):
    date.fromisoformat(data["reviewed"])
    seen = set()
    for board in data["boards"]:
        for key in ("id", "scope", "title", "metric", "source", "context", "action"):
            if not isinstance(board[key], str) or not board[key].strip():
                raise ValueError(f"Missing board field: {key}")
        if board["id"] in seen or not board["rows"]:
            raise ValueError(f"Duplicate or empty board: {board['id']}")
        seen.add(board["id"])
        if not board.get("evaluation") or "url" in board:
            check_url(board["url"])
        if board.get("code"):
            check_url(board["code"])
        text2kg = board.get("protocol") == "Text2KGBench"
        required = {"score"} | DATASET_METRICS if text2kg else {"score"}
        systems = set()
        for row in board["rows"]:
            identity = (row["model"], row["method"])
            if not all(identity) or identity in systems:
                raise ValueError(f"Duplicate or incomplete result: {identity}")
            systems.add(identity)
            if "url" in row:
                check_url(row["url"])
            for name in required | (METRICS & row.keys()):
                value = row.get(name)
                if type(value) not in (int, float) or not 0 <= value <= 100:
                    raise ValueError(f"Invalid {name} for {identity}")
            if text2kg:
                # The displayed components and the mean are rounded separately.
                if abs((row["WebNLG"] + row["TekGen"]) / 2 - row["score"]) > .010001:
                    raise ValueError(f"Inconsistent dataset mean for {identity}")
    if not seen:
        raise ValueError("No boards")


def render(data):
    validate(data)
    template = (ROOT / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    css = (ROOT / "report.css").read_text(encoding="utf-8")
    front, back = template.replace("__REPORT_CSS__", css).split("__REPORT__")
    return front + report(data) + back.replace("__CATALOG__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New HTML file outside the repository")
    args = parser.parse_args()
    html = render(load_catalog())
    with args.output.open("x", encoding="utf-8") as file:
        file.write(html)
