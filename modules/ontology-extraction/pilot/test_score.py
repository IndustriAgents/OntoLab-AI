"""Offline tests with mock records: python -m unittest test_score"""
import unittest

from score import score_item, summarize

TEXT = "Ada manages Bo. Cy mentors Di."
BO = {"s": "Ada", "p": "p1", "o": "Bo", "e": "Ada manages Bo."}
DI = {"s": "Cy", "p": "p1", "o": "Di", "e": "Cy mentors Di."}


def make_item(id, facts, pair=None, definition="The person managed by the subject.", text=TEXT):
    item = {"id": id, "family": "people", "split": "machine", "text": text, "facts": facts,
            "schema": {"p1": {"definition": definition, "domain": "Person", "range": "Person"}}}
    return item if pair is None else {**item, "pair": pair}


def make_pair(name="pair-1"):
    return [make_item(f"{name}-a", [BO], name),
            make_item(f"{name}-b", [DI], name, "The person mentored by the subject.")]


def answer(facts, error=None):
    return {"facts": facts, "error": error, "prompt_tokens": 10, "output_tokens": 5,
            "latency_s": 0.1}


def run(items, answers=None, mode="single"):
    """answers maps an item id to its list of records; other items get their gold facts."""
    answers, records = answers or {}, {}
    for item in items:
        # Not dict.get: its default would read "facts" even for unlabeled items.
        given = answers[item["id"]] if item["id"] in answers else [answer(item["facts"])]
        for n, r in enumerate(given):
            records[item["id"], n] = {**r, "id": item["id"], "call": n}
    return summarize([score_item(item, mode, records) for item in items])


class OrdinaryTest(unittest.TestCase):
    def check(self, result, stage, tp, fp, fn, exact):
        got = result[stage]["micro"]
        self.assertEqual((got["tp"], got["fp"], got["fn"], result[stage]["exact_items"]),
                         (tp, fp, fn, exact))

    def test_perfect_gold(self):
        result = run([make_item("a", [BO, DI]), make_item("b", [])] + make_pair())
        for part in (result, result["ordinary"]):
            for stage in ("before", "after"):
                self.assertEqual(part[stage]["micro"]["f1"], 1.0)
                self.assertEqual(part[stage]["macro_family_f1"], 1.0)
                self.assertEqual(part[stage]["exact_rate"], 1.0)

    def test_reversed_triple(self):
        result = run([make_item("a", [BO])], {"a": [answer([{**BO, "s": "Bo", "o": "Ada"}])]})
        self.check(result, "after", tp=0, fp=1, fn=1, exact=0)
        self.assertEqual(result["after"]["fp_reversed"], 1)

    def test_missing_fact(self):
        result = run([make_item("a", [BO, DI])], {"a": [answer([BO])]})
        self.check(result, "after", tp=1, fp=0, fn=1, exact=0)

    def test_paraphrased_evidence(self):
        result = run([make_item("a", [BO])], {"a": [answer([{**BO, "e": "Ada is Bo's manager"}])]})
        self.check(result, "before", tp=1, fp=0, fn=0, exact=1)
        self.check(result, "after", tp=0, fp=0, fn=1, exact=0)
        self.assertEqual(result["grounding_transitions"],
                         {"both": 0, "before_only": 1, "after_only": 0, "neither": 0})

    def test_invalid_call(self):
        result = run([make_item("a", [BO])], {"a": [answer(None, "ValueError: bad JSON")]})
        self.check(result, "after", tp=0, fp=0, fn=1, exact=0)
        self.assertEqual(result["calls"], {"expected": 1, "valid": 0, "invalid": 1, "missing": 0})

    def test_missing_call_is_never_exact(self):
        result = run([make_item("a", [BO])], {"a": [answer([BO])]}, mode="repeated")
        self.check(result, "after", tp=1, fp=0, fn=0, exact=0)
        self.assertEqual(result["calls"], {"expected": 2, "valid": 1, "invalid": 0, "missing": 1})

    def test_two_true_negatives(self):
        items = [make_item("a", []), make_item("b", [])]
        result = run(items)
        self.check(result, "after", tp=0, fp=0, fn=0, exact=2)
        self.assertIsNone(result["after"]["micro"]["f1"])  # undefined: no gold or predicted facts
        result = run(items, {"b": []})  # no record for b
        self.check(result, "after", tp=0, fp=0, fn=0, exact=1)
        self.assertIsNone(result["after"]["micro"]["f1"])

    def test_bad_gold_is_rejected(self):
        cases = {"lacks s or o": [{**BO, "e": "Ada manages"}],
                 "not in the text": [{**BO, "e": "Ada is Bo's manager"}],
                 "duplicate": [BO, {**BO, "e": "Ada manages Bo"}]}
        for message, facts in cases.items():
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                run([make_item("a", facts)])


class PairTest(unittest.TestCase):
    def test_all_correct_and_separate_from_ordinary(self):
        items = [make_item("a", [BO])] + make_pair("pair-1") + make_pair("pair-2")
        result = run(items, {"a": [answer([])]})
        correct = {"correct": 2, "correct_pairs": ["pair-1", "pair-2"]}
        self.assertEqual(result["pairs"], {"pair_count": 2, "before": correct, "after": correct})
        self.assertEqual((result["items"], result["ordinary"]["items"]), (5, 1))
        self.assertEqual(result["ordinary"]["after"]["micro"]["f1"], 0.0)

    def test_union_fails(self):
        union = [answer([BO, DI])]
        result = run(make_pair(), {"pair-1-a": union, "pair-1-b": union})
        self.assertEqual(result["after"]["micro"]["recall"], 1.0)
        for stage in ("before", "after"):
            self.assertEqual(result["pairs"][stage], {"correct": 0, "correct_pairs": []})

    def test_one_correct_item_is_not_enough(self):
        result = run(make_pair(), {"pair-1-b": [answer([BO])]})
        self.assertEqual(result["after"]["exact_items"], 1)
        self.assertEqual(result["pairs"]["after"]["correct"], 0)

    def test_before_and_after_are_separate(self):
        result = run(make_pair(), {"pair-1-b": [answer([{**DI, "e": "Di is mentored by Cy"}])]})
        self.assertEqual(result["pairs"]["before"]["correct"], 1)
        self.assertEqual(result["pairs"]["after"]["correct"], 0)

    def test_incomplete_pair_is_not_correct(self):
        result = run(make_pair(), mode="repeated")  # second call of each item is missing
        self.assertEqual(result["after"]["micro"]["f1"], 1.0)
        self.assertEqual(result["pairs"]["after"]["correct"], 0)

    def test_malformed_pairs_are_rejected(self):
        a, b = make_pair()
        cases = {"found 1": [a], "found 3": [a, b, {**b, "id": "c"}],
                 "schemas are identical": [a, {**b, "schema": a["schema"]}],
                 "texts differ": [a, {**b, "text": TEXT + " Ed left."}],
                 "splits differ": [a, {**b, "split": "confirm"}]}
        for message, items in cases.items():
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                run(items)
        unlabeled = {k: v for k, v in b.items() if k != "facts"}
        with self.assertRaisesRegex(SystemExit, "need gold"):
            run([a, unlabeled], {b["id"]: [answer([DI])]})


if __name__ == "__main__":
    unittest.main()
