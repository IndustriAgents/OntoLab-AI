"""Offline behavior checks for source-grounded inference."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).with_name("science")))
try:
    from spans import expand, phrases, parse
    from confidence import features, probability
    from evaluate import relaxed, reach, evaluate, reliability
    from evaluation_schema import PROPERTIES
    from holdout import DEV, TEST
    from ai_review import summarize
    from panel_review import majority
finally:
    sys.path.pop(0)


class FrozenScientificTests(unittest.TestCase):
    def setUp(self):
        self.text = (
            "The high-speed train (HST) serves North Vale. HST reduces journey time."
        )
        self.schema = ["vehicle|serves|place", "vehicle|reduces|metric"]
        self.triple = ("high-speed train", 1, "North Vale")

    def test_complete_source_spans(self):
        names = phrases(
            "C. avora thrives. PM2.5 fell in the high-speed train. Low rainfall persisted."
        )
        self.assertTrue(
            {"C. avora", "PM2.5", "high-speed train", "Low rainfall"} <= names
        )
        self.assertNotIn("train. Low", names)
        self.assertEqual(expand(self.text, "HST"), "high-speed train")
        self.assertEqual(expand("Red hills (RH) or river houses (RH)", "RH"), "RH")

    def test_mapping_and_offsets(self):
        result, bad = parse(
            self.text,
            self.schema,
            dict(raw="HST|serves|North Vale\nhigh speed train|1|North Vale"),
        )
        self.assertEqual(bad, 0)
        self.assertEqual(list(result), [self.triple])
        a, b = result[self.triple]["subject"]
        self.assertEqual(self.text[a:b], self.triple[0])

    def test_no_invented_or_ambiguous_names(self):
        result, bad = parse(
            self.text,
            self.schema,
            dict(raw="HST|4|North Vale\nHST|1|New Vale\nHST|1|HST"),
        )
        self.assertFalse(result)
        self.assertEqual(bad, 3)
        result, _ = parse(
            "West Hill and WEST HILL serve North Vale.",
            self.schema,
            dict(raw="west hill|1|North Vale"),
        )
        self.assertFalse(result)

    def test_json_and_injected_example(self):
        result, _ = parse(
            self.text,
            self.schema,
            dict(raw='[["HST",1,"North Vale"],["HST",2,', format="json", capped=True),
        )
        self.assertEqual(list(result), [self.triple])
        result, _ = parse(
            self.text, self.schema, dict(raw="NONE\nText: sample\nHST|1|North Vale")
        )
        self.assertFalse(result)

    def test_splits(self):
        self.assertFalse(set(DEV) & set(TEST))
        self.assertEqual(set(DEV + TEST), set(PROPERTIES))

    def test_confidence(self):
        cand = dict(
            models=["qwen", "gliner"],
            span_scores={"single": 0.9},
            forward=3.0,
            reverse=-2.0,
        )
        self.assertEqual(features(cand, "qwen")[3:], [0.0, 0.0])
        better = probability(cand, "union", [0.0, 1.0, 1.0, 1.0, 1.0])
        worse = probability(
            dict(cand, forward=-2.0, reverse=3.0), "union", [0.0, 1.0, 1.0, 1.0, 1.0]
        )
        self.assertGreater(better, worse)

    def test_strict_and_relaxed(self):
        truth = {self.triple}
        guesses = {("train", 1, "North Vale"), ("high-speed train", 1, "Vale")}
        self.assertEqual(relaxed(guesses, truth), 1)
        self.assertEqual(relaxed({("North Vale", 1, "high-speed train")}, truth), 0)
        rows = [
            dict(truth=truth, candidates=[dict(triple=self.triple)], family="f"),
            dict(truth=truth, candidates=[], family="f"),
        ]
        result = evaluate(rows, [[0.9], []], 0.5)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertAlmostEqual(reliability(rows, [[0.9], []])["brier"], 0.01)
        self.assertEqual(reach(rows, lambda _: set())["both"], 0)

    def test_audit_unknowns(self):
        result = summarize(
            [
                dict(first=None, second=[]),
                dict(first=[], second=[], final=[self.triple]),
            ]
        )
        self.assertEqual(result["unresolved_vote"], 1)
        self.assertEqual(result["same"], 1)
        self.assertEqual(result["changed_agreement"], 1)

    def test_out_of_family_calibration(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("optional frozen inference dependencies unavailable")
        from confidence import fit, select

        rows = []
        for family in DEV:
            for i in range(10):
                margin = 1 if i % 2 else -1
                c = dict(
                    triple=list(self.triple),
                    models=["example"],
                    forward=margin,
                    reverse=-margin,
                    span_scores={},
                )
                rows.append(
                    dict(
                        id=family + str(i),
                        family=family,
                        split="validation",
                        truth={self.triple} if i % 2 else set(),
                        candidates=[c],
                    )
                )
        cfg = select(rows, "example")
        self.assertLess(cfg["oof_brier"], cfg["prior_oof_brier"])
        self.assertFalse(cfg["sparse"])
        self.assertEqual(cfg["validation_f1"], 1)
        with self.assertRaises(ValueError):
            fit([dict(rows[0], split="test")], "example")
        for x in rows:
            x["truth"] = set()
        sparse = select(rows, "example")
        self.assertTrue(sparse["sparse"])
        self.assertEqual(sparse["cutoff"], 0)
        self.assertAlmostEqual(sparse["prior_oof_brier"], sparse["oof_brier"])

    def test_panel_requires_two_matching_full_answers(self):
        item = {"schema": {"p1": {}}, "text": self.text}
        triple = list(self.triple)
        unanimous = {role: [triple] for role in ("opus", "astra", "fable")}
        self.assertEqual(majority(item, unanimous), ([triple], 3, []))
        split = dict(unanimous, opus=None, astra=[])
        self.assertEqual(majority(item, split), (None, 0, []))
        self.assertEqual(majority(item, dict(split, fable=[])), ([], 2, []))
        invalid = dict(unanimous, astra=[["missing", 1, "North Vale"]])
        self.assertEqual(majority(item, invalid), ([triple], 2, ["astra"]))
