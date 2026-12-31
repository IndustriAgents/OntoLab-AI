"""Offline tests for the extractor. All passages are fictional."""
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

import make_train
import rows
import schema_edits
import score

SCHEMA = {
    "p1": {"definition": "was built by", "domain": "Pump", "range": "Company"},
    "p2": {"definition": "is installed in", "domain": "Pump", "range": "Plant"},
    "p3": {"definition": "has the rated speed", "domain": "Pump", "range": "integer"},
}
TEXT = "Orvex built pump T4. Pump T4 stands in Brenko and runs at 3000 rpm."
FACTS = [{"s": "pump T4", "p": "p1", "o": "Orvex"}, {"s": "Pump T4", "p": "p2", "o": "Brenko"},
         {"s": "Pump T4", "p": "p3", "o": "3000"}]


def row(i=0, family="pumps", facts=FACTS):
    return {"id": f"r{i}", "family": family, "text": TEXT, "schema": SCHEMA, "facts": facts}


def meaning(schema, facts):
    return sorted((f["s"], schema[f["p"]]["definition"], f["o"]) for f in facts)


class RowsTest(unittest.TestCase):
    def test_answer_round_trips_and_prompt_hides_facts(self):
        parsed = rows.parse(rows.answer(row()), row())
        self.assertCountEqual(parsed, FACTS)
        self.assertEqual(rows.messages(row()), rows.messages({**row(), "facts": []}))

    def test_prompt_wording_is_fixed(self):
        """Trained adapters expect this exact prompt. Change it only together with new training."""
        wording = json.dumps(rows.messages(row()), ensure_ascii=False).encode()
        self.assertEqual(hashlib.sha256(wording).hexdigest(), "aacce784b4aa362212edba85f5552ed06e1ac048396df28d36e143d9bdcefc5e")

    def test_invalid_replies_are_rejected(self):
        for reply in ("", "[]", "{}", '{"p1": [], "p2": [], "p3": [["a"]]}',
                      '{"p1": [], "p1": [], "p2": [], "p3": []}'):
            with self.assertRaises(ValueError):
                rows.parse(reply, row())


class EditsTest(unittest.TestCase):
    def test_reverse_twice_restores_facts_and_leaves_literals(self):
        schema, facts = schema_edits.reverse(SCHEMA, FACTS, random.Random(0))
        self.assertIn({"s": "Orvex", "p": "p1", "o": "pump T4"}, facts)
        self.assertIn(FACTS[2], facts)
        self.assertEqual(schema["p1"]["domain"], "Company")
        self.assertEqual(schema_edits.reverse(schema, facts, random.Random(0))[1], FACTS)

    def test_permute_and_remove_keep_meaning(self):
        schema, facts = schema_edits.permute(SCHEMA, FACTS, random.Random(1))
        self.assertNotEqual(schema, SCHEMA)
        self.assertEqual(meaning(schema, facts), meaning(SCHEMA, FACTS))
        schema, facts = schema_edits.remove(SCHEMA, FACTS, random.Random(1))
        self.assertEqual((len(schema), len(facts)), (2, 2))
        self.assertLess(set(meaning(schema, facts)), set(meaning(SCHEMA, FACTS)))

    def test_merge_combines_named_properties(self):
        schema, facts = schema_edits.merge(SCHEMA, FACTS, random.Random(1))
        self.assertEqual(len(schema), 2)
        self.assertEqual([f["p"] for f in facts], ["p1", "p1", "p2"])

    def test_training_copies(self):
        edited, control = make_train.build([row()]), make_train.build([row()], "control")
        self.assertEqual(edited, make_train.build([row()]))
        a, b = ({x["id"]: x for x in made} for made in (edited, control))
        self.assertEqual(len(a), 6)
        for n in range(3):
            self.assertEqual(a[f"r0:{n}"], b[f"r0:{n}"])
        self.assertTrue(any(a[i] != b[i] for i in a))
        with self.assertRaises(ValueError):
            make_train.build([row(facts=[{"s": "pump T9", "p": "p1", "o": "Orvex"}])])


class ScoreTest(unittest.TestCase):
    def test_exact_relaxed_and_missing(self):
        wrong_way = {"s": "Orvex", "p": "p1", "o": "pump T4"}
        predicted = {"r0": [{"s": "the pump T4", "p": "p1", "o": "Orvex"}, wrong_way]}
        result = score.evaluate([row(), row(1, facts=[])], predicted)
        self.assertEqual([result["exact"][k] for k in ("tp", "fp", "fn")], [0, 2, 3])
        self.assertEqual([result["relaxed"][k] for k in ("tp", "fp", "fn")], [1, 1, 2])
        self.assertEqual((result["empty_correct"], result["missing"]), (1, 1))
        self.assertAlmostEqual(score.f1([row()], predicted), result["relaxed"]["f1"])

    def test_wrong_files_are_rejected(self):
        for reference, predicted in (([row(), row()], {}), ([row()], {"other": []})):
            with self.assertRaises(ValueError):
                score.evaluate(reference, predicted)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.jsonl"
            rows.save(path, [{"id": "r0", "greedy": {"facts": FACTS}, "samples": []}])
            with self.assertRaises(ValueError):
                score.predictions(path)


if __name__ == "__main__":
    unittest.main()
