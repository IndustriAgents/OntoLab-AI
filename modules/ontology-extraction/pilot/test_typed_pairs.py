"""Small fictional tests for structured, schema-conditioned relationship verification."""

from pathlib import Path
import copy
import sys
import unittest

sys.path.insert(0, str(Path(__file__).with_name("science")))
try:
    from pair_calibration import fit, subset, vector
    from pair_candidates import describe
    from pair_judge import groups, prompts
    from pair_output import keep, properties, export, validate_output
    from pair_eval import error_type
    from pair_schema import FRESH
    from evaluation_schema import PROPERTIES
    from package import evidence
finally:
    sys.path.pop(0)


class TypedPairs(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            id="fictional",
            family="air_navigation",
            text="Cloud Bay Airport serves Moon City and Red Hill.",
        )
        self.row["schema"] = properties(self.row["family"])
        self.spans = dict(
            id=self.row["id"],
            typed={
                "airport or route": [dict(text="Cloud Bay Airport", confidence=0.90)],
                "location": [
                    dict(text=t, confidence=0.8) for t in ("Moon City", "Red Hill")
                ],
            },
            scores={"Cloud Bay Airport|1|Moon City": {"single": 0.65}},
        )
        self.row["candidates"] = describe(self.row, self.spans)["candidates"]

    def test_typed_recombination_retains_native_and_direction(self):
        native = subset([self.row], "native_verified")[0]
        self.assertEqual(len(native["candidates"]), 1)
        self.assertEqual(
            {c["triple"] for c in self.row["candidates"]},
            {("Cloud Bay Airport", 1, name) for name in ["Moon City", "Red Hill"]},
        )
        self.assertEqual(len({c["cid"] for c in self.row["candidates"]}), 2)

    def test_empty_and_abstention_are_distinct(self):
        a = export(self.row, [0.0, 0.1], 0.2)
        b = export(dict(self.row, candidates=[]), [], 0.2)
        self.assertEqual((a["status"], b["status"]), ("abstained", "no_candidates"))
        self.assertEqual(a["facts"], b["facts"])

    def test_output_is_bound_to_source(self):
        a = export(self.row, [0.6, 0.7], 0.5)
        validate_output(self.row, a, [0.6, 0.7], 0.5)
        self.assertEqual(len(a["facts"]), 2)
        for key, value in [
            ("s", "New City"),
            ("p", "p9"),
            ("candidate_id", "unknown"),
            ("confidence", 0.99),
        ]:
            b = copy.deepcopy(a)
            b["facts"][0][key] = value
            with self.assertRaises(ValueError):
                validate_output(self.row, b, [0.6, 0.7], 0.5)
        with self.assertRaises(ValueError):
            export(self.row, [float("nan"), 0.3], 0.5)

    def test_conflicting_names_suppressed_but_two_tails_allowed(self):
        c = dict(
            triple=("Airport", 1, "Moon City"),
            cid="extra",
            evidence=evidence(self.row["text"], "Airport", "Moon City"),
        )
        self.assertEqual(
            keep(self.row["candidates"] + [c], [0.85, 0.7, 0.65], 0.5), [0, 1]
        )

    def test_separate_prompt_and_capacity(self):
        for name in ("qwen", "mistral"):
            prefix, suffixes = prompts(
                name, self.row["text"], FRESH["air_navigation"], self.row["candidates"]
            )
            self.assertIn(self.row["text"], prefix)
            self.assertIn("Moon City", suffixes[0])
            self.assertNotIn("Red Hill", suffixes[0])
            self.assertIn("Red Hill", suffixes[1])
        self.assertEqual(list(groups([1] * 17, 20)), [slice(0, 16), slice(16, 17)])
        self.assertEqual(list(groups([3, 5, 4], 8)), [slice(0, 2), slice(2, 3)])
        with self.assertRaises(ValueError):
            list(groups([9], 8))

    def test_pool_and_schema_guardrails(self):
        self.assertFalse(FRESH.keys() & PROPERTIES.keys())
        for props in FRESH.values():
            self.assertEqual(len({p.split("|")[1] for p in props}), len(props))
            self.assertTrue(all(len(p.split("|")) == 3 for p in props))
        self.assertEqual(error_type({("A", 1, "B")}, ("B", 1, "A")), "reversed")
        self.assertEqual(error_type(set(), ("B", 1, "A")), "empty_reference")

    def test_judge_isolation(self):
        c = dict(
            self.row["candidates"][0],
            record=0.0,
            forward=1.0,
            reverse=0.0,
            qwen=0.0,
            mistral=-1.0,
        )
        self.assertEqual(vector(c, "qwen"), vector(dict(c, mistral=10.0), "qwen"))
        self.assertNotEqual(vector(c, "both"), vector(dict(c, mistral=10.0), "both"))
        self.assertEqual(
            vector(c, "typed_only"),
            vector(dict(c, mistral=10.0, qwen=5.0), "typed_only"),
        )

    def test_heldout_calibration_blocked(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("optional inference dependencies unavailable")
        with self.assertRaises(ValueError):
            fit([dict(self.row, split="fresh")], "both")
