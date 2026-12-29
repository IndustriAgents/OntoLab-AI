"""Offline tests for the LoRA extractor and checker. All passages are fictional."""
import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).with_name("lora")
sys.path.insert(0, str(HERE))
try:
    import checker
    import folds
    import make_train
    import relaxed
    import rows
    import schema_edits
finally:
    sys.path.remove(str(HERE))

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

    def test_checker_row(self):
        q = checker.question("k", row(), "p1", "pump T4", "Orvex", "yes")
        self.assertEqual(rows.answer(q), "yes")
        self.assertNotIn("answer", checker.question("k", row(), "p1", "pump T4", "Orvex"))
        self.assertEqual([m["content"] for m in rows.messages(q)], [q["system"], q["user"]])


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


class FoldsTest(unittest.TestCase):
    def test_topics_never_overlap(self):
        data = [row(i, f"topic{i % 9}") for i in range(27)]
        groups = folds.split(data)
        families = lambda part: {r["family"] for r in part}
        kept = families(groups["calibration"][1])
        self.assertEqual(len(kept), 5)
        self.assertEqual(sum(len(held) for _, held in groups.values()), 27)
        for train, held in groups.values():
            self.assertFalse(families(train) & (families(held) | kept))
        with self.assertRaises(ValueError):
            folds.split(data[:5])


class ScoreTest(unittest.TestCase):
    def test_exact_relaxed_and_missing(self):
        wrong_way = {"s": "Orvex", "p": "p1", "o": "pump T4"}
        predicted = {"r0": [{"s": "the pump T4", "p": "p1", "o": "Orvex"}, wrong_way]}
        result = relaxed.evaluate([row(), row(1, facts=[])], predicted)
        self.assertEqual([result["exact"][k] for k in ("tp", "fp", "fn")], [0, 2, 3])
        self.assertEqual([result["relaxed"][k] for k in ("tp", "fp", "fn")], [1, 1, 2])
        self.assertEqual((result["empty_correct"], result["missing"]), (1, 1))
        self.assertAlmostEqual(relaxed.f1([row()], predicted), result["relaxed"]["f1"])


class CheckerTest(unittest.TestCase):
    def test_candidates_merge_wordings_and_count_answers(self):
        other = {"s": "the pump T4", "p": "p1", "o": "Orvex"}
        self.assertEqual(checker.candidates([FACTS[:1], [FACTS[0], other], [other], []]),
                         [("p1", "pump T4", "Orvex", 3)])

    def test_labels(self):
        self.assertEqual(checker.label(("p1", "Pump T4", "Orvex"), FACTS), "yes")
        self.assertEqual(checker.label(("p1", "Orvex", "pump T4"), FACTS), "no")
        self.assertIsNone(checker.label(("p1", "T4 pump of the northern line", "Orvex"), FACTS))

    def test_vote(self):
        a, b = {"r0": FACTS[:2]}, {"r0": FACTS[1:], "r1": []}
        self.assertEqual(checker.vote([a, b], 2), {"r0": [FACTS[1]], "r1": []})

    def test_commands_from_samples_to_checked_facts(self):
        false = {"s": "Brenko", "p": "p1", "o": "Orvex"}
        answer = lambda facts: {"facts": facts, "error": None}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = lambda name: str(Path(folder) / name)
            rows.save(path("key"), [row(i) for i in range(3)])
            rows.save(path("samples"), [{"id": f"r{i}", "greedy": answer(FACTS + [false]),
                                         "samples": [answer(FACTS), answer([])]} for i in range(3)])
            checker.main("train", path("train"), path("key"), path("samples"))
            made = rows.load(path("train"))
            self.assertEqual({q["answer"] for q in made}, {"yes", "no"})
            checker.main("ask", path("key"), path("samples"), path("ask"))
            asked = rows.load(path("ask"))
            self.assertEqual(len(asked), 12)
            self.assertFalse(any("answer" in q for q in asked))
            rows.save(path("scores"), [{"key": q["key"], "score": -4. if q["key"][2] == "Brenko" else 4.}
                                       for q in asked])
            checker.main("fit", path("key"), path("samples"), path("scores"), path("blend"))
            self.assertEqual(json.loads(Path(path("blend")).read_text())["calibration_f1"], 1.)
            checker.main("apply", path("samples"), path("scores"), path("blend"), path("out"))
            for kept in rows.load(path("out")):
                self.assertCountEqual(kept["facts"], FACTS)


if __name__ == "__main__":
    unittest.main()
