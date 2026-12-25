"""Offline tests with synthetic items: python -m unittest test_assignments

Run from this folder, with pairs.jsonl beside the scripts.
"""
import io
import json
import re
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import agreement
import assignments

FACT = re.compile(r"Dummy tool (T\d+) uses method (M\d+)")


def natural_rows():
    """20 dummy families of 3 items. SECRET marks what annotators must not see."""
    return [{"id": f"SECRET-item-{n:02d}", "family": f"SECRET-family-{n // 3:02d}",
             "split": "explore" if n < 30 else "confirm",
             "source": f"https://doi.org/10.1234/dummy.{n}",
             "text": f"Dummy tool T{n} uses method M{n}.",
             "schema": {"uses": {"definition": "The subject uses the value.",
                                 "domain": "Tool", "range": "Method"}}}
            for n in range(60)]


def complete(packet):
    """One correct fact per dummy item; confirmed empty for the diagnostic items."""
    annotations = []
    for item in packet["items"]:
        found = FACT.search(item["text"])
        facts = [{"s": found[1], "p": "uses", "o": found[2], "e": found[0]}] if found else []
        decision = "facts" if facts else "empty"
        annotations.append({"aid": item["aid"], "decisions": {p: decision for p in item["schema"]},
                            "facts": facts, "note": ""})
    return {"packet_id": packet["packet_id"], "annotator": packet["annotator"],
            "annotations": annotations}


def quiet(function, *args):
    with redirect_stdout(io.StringIO()):
        return function(*args)


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.out = self.tmp / "packets"
        self.issue(natural_rows(), self.out)
        self.packets = {w: assignments.read_json(self.out / w / "packet.json") for w in "AB"}
        self.rows = assignments.read_json(self.out / "private" / "crosswalk.json")["assignments"]
        self.repeats = sorted({r["id"] for r in self.rows if r["repeat"]})
        self.subs = {w: complete(packet) for w, packet in self.packets.items()}

    def issue(self, rows, outdir):
        path = self.tmp / "natural.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        quiet(assignments.issue, path, outdir, 42)

    def assert_not_issued(self, rows, message):
        with self.subTest(message):
            with self.assertRaisesRegex(ValueError, message):
                self.issue(rows, self.tmp / "bad")
            self.assertFalse((self.tmp / "bad").exists())

    def annotation(self, who, item_id):
        aid = next(r["aid"] for r in self.rows if (r["annotator"], r["id"]) == (who, item_id))
        return next(a for a in self.subs[who]["annotations"] if a["aid"] == aid)

    def decide(self, who, item_id, decision):
        note = "The passage is ambiguous." if decision == "unknown" else ""
        self.annotation(who, item_id).update(decisions={"uses": decision}, facts=[], note=note)

    def join(self):
        paths = [self.tmp / f"{who}.json" for who in self.subs]
        for path, sub in zip(paths, self.subs.values()):
            assignments.write_json(path, sub)
        joined = self.tmp / "joined.jsonl"
        return quiet(assignments.validate, self.out, paths, joined), joined

    # ----- issuing -----

    def test_allocation(self):
        for who in "AB":
            splits = Counter(r["split"] for r in self.rows if r["annotator"] == who)
            self.assertEqual(splits, {"explore": 15, "confirm": 25, "diagnostic": 10})
        self.assertEqual(len({r["aid"] for r in self.rows}), 100)
        repeats = {(r["id"], r["family"], r["split"]) for r in self.rows if r["repeat"]}
        self.assertEqual({split for _, _, split in repeats}, {"confirm"})
        self.assertEqual(list(Counter(family for _, family, _ in repeats).values()), [2] * 10)
        views = Counter((r["pair"], r["annotator"]) for r in self.rows if r["pair"])
        self.assertEqual(list(views.values()), [1] * 20)

    def test_packets_hide_metadata(self):
        for who, packet in self.packets.items():
            page = (self.out / who / "annotate.html").read_text(encoding="utf-8")
            embedded = re.search(r'<script id="packet"[^>]*>(.*?)</script>', page, re.S)[1]
            self.assertEqual(json.loads(embedded), packet)
            for item in packet["items"]:
                self.assertEqual(set(item), {"aid", "text", "schema"})
            for text in (page, json.dumps(packet)):
                self.assertNotIn("SECRET", text)
                self.assertNotIn("10.1234/", text)

    def test_bad_input_is_not_issued(self):
        rows = natural_rows()
        same_source = [*rows[:-1], {**rows[-1], "source": rows[0]["source"]}]
        for message, bad in (("need 10 families", rows[:-1]), ("is used twice", same_source)):
            self.assert_not_issued(bad, message)
        with self.assertRaisesRegex(ValueError, "is not empty"):
            self.issue(rows, self.out)  # never overwrites issued packets

    def test_family_in_both_splits_is_not_issued(self):
        rows = natural_rows()
        for row in rows[30:33]:  # the first confirm family; both splits keep 10 families of 3
            row["family"] = rows[0]["family"]
        self.assert_not_issued(rows, "families in both explore and confirm")

    def test_duplicate_text_is_not_issued(self):
        rows = natural_rows()
        respaced = rows[0]["text"].upper().replace(" ", "  ")  # case and spacing do not count
        pair_text = assignments.read_jsonl(assignments.PAIRS_FILE)[0]["text"]
        for message, text in (("same text as item", respaced),
                              ("same text as natural item", pair_text)):
            self.assert_not_issued([*rows[:-1], {**rows[-1], "text": text}], message)

    # ----- checking submissions -----

    def test_complete_submission_is_valid(self):
        for who, packet in self.packets.items():
            self.assertEqual(assignments.check_submission(packet, self.subs[who]), ([], []))

    def test_incomplete_submission_is_rejected(self):
        def drop(sub, ann):
            sub["annotations"].remove(ann)

        def skip(sub, ann):
            ann["decisions"]["uses"] = None

        def clear(sub, ann):
            ann["facts"] = []

        cases = ((drop, "missing annotation"), (skip, "not reviewed"), (clear, "0 facts were given"))
        for change, message in cases:
            with self.subTest(message):
                sub = complete(self.packets["A"])
                change(sub, next(a for a in sub["annotations"] if a["facts"]))
                errors, _ = assignments.check_submission(self.packets["A"], sub)
                self.assertEqual(len(errors), 1)
                self.assertIn(message, errors[0])

    def test_unknown_needs_a_note(self):
        sub = complete(self.packets["A"])
        ann = next(a for a in sub["annotations"] if a["facts"])
        ann.update(decisions={"uses": "unknown"}, facts=[])
        for note in ("", " \n"):
            with self.subTest(note=note):
                ann["note"] = note
                errors, _ = assignments.check_submission(self.packets["A"], sub)
                self.assertEqual(len(errors), 1)
                self.assertIn("unknown needs an explanation in the note", errors[0])
        ann["note"] = "The passage is ambiguous."
        self.assertEqual(assignments.check_submission(self.packets["A"], sub), ([], []))

    def test_incomplete_submission_is_not_joined(self):
        self.subs["B"]["annotations"].pop()
        ok, joined = self.join()
        self.assertFalse(ok)
        self.assertFalse(joined.exists())

    def test_evidence_must_contain_both_endpoints(self):
        for key, other in (("s", "o"), ("o", "s")):
            with self.subTest(missing=key):
                sub = complete(self.packets["A"])
                fact = next(a for a in sub["annotations"] if a["facts"])["facts"][0]
                fact["e"] = fact[other]
                errors, _ = assignments.check_submission(self.packets["A"], sub)
                self.assertEqual(len(errors), 1)
                self.assertIn(f"{key} does not appear in the evidence quote", errors[0])

    # ----- agreement -----

    def test_agreement_counts_without_identities(self):
        swapped, empty, facts = self.repeats[:3]
        fact = self.annotation("B", swapped)["facts"][0]
        fact["s"], fact["o"] = fact["o"], fact["s"]
        self.decide("A", empty, "empty")
        self.decide("B", empty, "unknown")
        self.decide("B", facts, "unknown")
        ok, joined = self.join()
        self.assertTrue(ok)

        with mock.patch("sys.argv", ["agreement.py", str(joined)]):
            with redirect_stdout(io.StringIO()) as printed:
                agreement.main()
        report = json.loads(printed.getvalue())
        self.assertEqual((report["items"], report["single_items_excluded"]), (20, 60))
        self.assertEqual(report["triples"], {"matched": 17, "unmatched": 3, "f1": 34 / 37})
        self.assertEqual(report["triples_without_unknown"],
                         {"matched": 17, "unmatched": 2, "f1": 34 / 36})
        self.assertEqual(report["unknown_empty_disagreements"], 1)
        self.assertEqual(report["decision_pairs"], {
            "empty/empty": 0, "empty/facts": 0, "empty/unknown": 1,
            "facts/facts": 18, "facts/unknown": 1, "unknown/unknown": 0})
        self.assertNotRegex(printed.getvalue(), r"SECRET|10\.1234|Dummy|\b[TM]\d|\b[AB]-[0-9a-f]{12}")
        self.assertNotIn("annotator", report)

    def test_agreement_is_undefined_without_facts(self):
        view = ({"uses": "empty"}, set())
        self.assertIsNone(agreement.measure([(view, view)])["triples"]["f1"])

    def test_agreement_rejects_incomplete_file(self):
        ok, joined = self.join()
        self.assertTrue(ok)
        records = assignments.read_jsonl(joined)
        double = next(r for r in records if len(r["annotations"]) == 2)
        missing = [r for r in records if r is not double]
        unreviewed = json.loads(json.dumps(double))
        unreviewed["annotations"][0]["decisions"]["uses"] = None
        cases = (("10 families", missing), ("line 1:", [unreviewed, *missing]))
        for message, bad in cases:
            with self.subTest(message):
                joined.write_text("".join(json.dumps(r) + "\n" for r in bad), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message) as caught:
                    agreement.load(joined)
                self.assertNotIn("SECRET", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
