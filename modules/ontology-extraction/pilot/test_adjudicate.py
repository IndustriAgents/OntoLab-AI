"""Offline tests with dummy items: python -m unittest test_adjudicate (from this folder)."""
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import adjudicate
from assignments import read_json, read_jsonl


def annotation(who, n, decision="facts"):
    fact = {"s": f"T{n}", "p": "uses", "o": f"M{n}", "e": f"T{n} uses method M{n}"}
    return {"annotator": who, "aid": f"SECRET-aid-{who}{n}", "decisions": {"uses": decision},
            "facts": [fact] if decision == "facts" else [], "note": "SECRET note"}


def record(name, n, split, annotations, status, definition="The subject uses the value."):
    diagnostic = split == "diagnostic"
    return {"id": f"SECRET-{name}", "split": split, "family": "SECRET-family",
            "source": None if diagnostic else f"10.1234/SECRET.{n}",
            "pair": "SECRET-pair" if diagnostic else None, "text": f"Dummy tool T{n} uses method M{n}.",
            "schema": {"uses": {"definition": definition, "domain": "Tool", "range": "Method"}},
            "status": status, "annotations": annotations}


def dummy_records():
    return [
        record("single", 1, "explore", [annotation("A", 1)], "single"),
        record("differ", 2, "confirm", [annotation("A", 2), annotation("B", 2, "empty")], "disagree"),
        record("agree", 3, "confirm", [annotation("A", 3), annotation("B", 3)], "agree"),
        record("pair-1", 4, "diagnostic", [annotation("A", 4)], "single"),
        record("pair-2", 4, "diagnostic", [annotation("B", 4, "empty")], "single", "The value uses the subject."),
    ]


class AdjudicateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.joined, self.review, self.out = (self.tmp / n for n in ("joined.jsonl", "review.json", "gold"))
        self.write_joined(dummy_records())
        self.quiet(adjudicate.prepare, self.joined, self.review)
        self.data = read_json(self.review)

    def write_joined(self, records):
        self.joined.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    def quiet(self, function, *args):
        with redirect_stdout(io.StringIO()):
            return function(*args)

    def task(self, n, definition="The subject"):
        return next(t for t in self.data["tasks"] if f"T{n} " in t["text"]
                    and t["schema"]["uses"]["definition"].startswith(definition))

    def answer(self, task, decision, reason=""):
        n = task["text"].split()[2][1:]
        final = annotation("A", n, decision)
        task["final"] = {"decisions": final["decisions"], "facts": final["facts"],
                         "note": "Ambiguous." if decision == "unknown" else ""}
        task["reasons"] = {"uses": reason}

    def answer_all(self):
        for n in (1, 3, 4):
            self.answer(self.task(n), "facts")
        self.answer(self.task(2), "facts", "The passage states it.")
        self.answer(self.task(4, "The value"), "empty")

    def freeze(self):
        path = self.tmp / "completed.json"
        path.write_text(json.dumps(self.data), encoding="utf-8")
        self.quiet(adjudicate.freeze, self.joined, path, self.out)
        return read_json(self.out / "manifest.json")

    def assert_rejected(self, message):
        with self.assertRaisesRegex(ValueError, message):
            self.freeze()
        self.assertFalse(self.out.exists())

    def test_tasks_are_blind_and_blank(self):
        self.assertEqual(len(self.data["tasks"]), 5)
        self.assertNotIn("SECRET", self.review.read_text(encoding="utf-8"))
        for task in self.data["tasks"]:
            self.assertEqual(set(task), {"task", "text", "schema", "views", "views_differ_on", "final", "reasons"})
            self.assertTrue(all(set(v) == {"decisions", "facts"} for v in task["views"]))
            self.assertEqual(task["final"], {"decisions": {"uses": None}, "facts": [], "note": ""})
        self.assertEqual(self.task(2)["views_differ_on"], ["uses"])

    def test_nothing_is_overwritten(self):
        with self.assertRaises(FileExistsError):
            self.quiet(adjudicate.prepare, self.joined, self.review)
        before = self.joined.read_bytes()
        self.answer_all()
        self.freeze()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.freeze()
        self.assertEqual(self.joined.read_bytes(), before)

    def test_agreed_item_still_needs_review(self):
        self.answer_all()
        self.task(3)["final"]["decisions"]["uses"] = None
        self.assert_rejected("not reviewed")

    def test_differences_need_a_reason(self):
        for n, decision in ((2, "facts"), (2, "empty"), (3, "empty"), (1, "unknown")):
            with self.subTest(item=n, decision=decision):
                self.answer_all()
                self.answer(self.task(n), decision)
                self.assert_rejected("reasons must say why")

    def test_wrong_status_is_rejected(self):
        records = dummy_records()
        records[1]["status"] = "agree"
        self.write_joined(records)
        with self.assertRaisesRegex(ValueError, "should be 'disagree'"):
            adjudicate.load_joined(self.joined)

    def test_changed_or_missing_tasks_are_rejected(self):
        self.answer_all()
        views = self.task(2)["views"]
        self.task(2)["views"] = views[:1]
        self.assert_rejected("only final and reasons")
        self.task(2)["views"] = views
        self.data["tasks"].pop()
        self.assert_rejected("missing, repeated")

    def test_frozen_files_and_manifest(self):
        self.answer_all()
        manifest = self.freeze()
        common = {"id", "family", "split", "text", "schema", "facts"}
        for split, scored, extra in (("explore", 1, "source"), ("confirm", 2, "source"), ("diagnostic", 2, "pair")):
            info, path = manifest["splits"][split], self.out / f"{split}.jsonl"
            self.assertEqual(info["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual((info["items"], info["scored"]), (scored, scored))
            self.assertTrue(all(set(row) == common | {extra} for row in read_jsonl(path)))
            self.assertNotRegex(path.read_text(encoding="utf-8"), "annotator|SECRET-aid|SECRET note")
        self.assertEqual([len(r["facts"]) for r in read_jsonl(self.out / "diagnostic.jsonl")], [1, 0])

    def test_unknown_is_omitted_with_its_pair(self):
        self.answer_all()
        self.answer(self.task(2), "unknown", "Cannot be decided.")
        self.answer(self.task(4), "unknown", "Cannot be decided.")
        splits = self.freeze()["splits"]
        self.assertEqual([r["id"] for r in read_jsonl(self.out / "confirm.jsonl")], ["SECRET-agree"])
        self.assertEqual(read_jsonl(self.out / "diagnostic.jsonl"), [])
        counts = [(s["scored"], s["unresolved_unknown"], s["excluded_with_pair"]) for s in splits.values()]
        self.assertEqual(counts, [(1, 0, 0), (1, 1, 0), (0, 1, 1)])

    @unittest.skipUnless(importlib.util.find_spec("infer"), "infer.py is not in this folder")
    def test_scorer_accepts_frozen_files(self):
        from infer import load_items
        from score import load_gold
        self.answer_all()
        self.freeze()
        for split in ("explore", "confirm", "diagnostic"):
            for item in load_items(str(self.out / f"{split}.jsonl")):
                self.assertIsNotNone(load_gold(item))


if __name__ == "__main__":
    unittest.main()
