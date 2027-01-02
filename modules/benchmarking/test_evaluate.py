import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from demo import demo, fixture
from evaluate import board, evaluate, export, index, label, load, parse, prepare, reference, score


def write(folder, name, rows):
    (folder / name).write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")


def fact(o="15"):
    return dict(s="m", p="power", o=o)


def prediction(*facts):
    return {"a": dict(facts=list(facts))}


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.gold = reference({"a": dict(family="motors", facts=[fact()])})

    def test_numeric_and_direction(self):
        for wrong in [fact("-15"), fact("15.0"), fact("15 kW"), dict(s="15", p="power", o="m")]:
            metrics, _ = score(self.gold, prediction(wrong))
            self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (0, 1, 1))

    def test_all_relations_and_duplicate_counts(self):
        extra = dict(s="m", p="location", o="15")
        metrics, _ = score(self.gold, prediction(fact(), extra, fact()))
        self.assertAlmostEqual(metrics["micro"], 2/3)
        self.assertEqual(metrics["duplicates"], 1)
        self.assertEqual(score(self.gold, prediction(extra, fact(), fact()))[0], metrics)

    def test_negative_and_failure(self):
        self.gold["b"] = ("neg", set())
        answers = prediction(fact())
        for row, correct, errors in [(dict(facts=[]), 1, 0), (dict(facts=[], error="bad"), 0, 1),
                                     (dict(facts=[], status="timeout"), 0, 1)]:
            answers["b"] = row
            m, families = score(self.gold, answers)
            self.assertEqual((m["correct_empty"], m["failures"]), (correct, errors))
            self.assertEqual(families, {"motors": 1})
        answers["b"] = dict(facts=[fact()])
        m, _ = score(self.gold, answers)
        self.assertEqual(m["macro"], 1)
        self.assertAlmostEqual(m["micro"], 2/3)

    def test_reject_invalid(self):
        for answers in [{}, dict(a=dict(facts=[]), b=dict(facts=[])), prediction(fact(1)),
                        {"a": dict(facts=[fact()], status="timeout")}]:
            with self.assertRaises(ValueError):
                score(self.gold, answers)
        with self.assertRaises(ValueError):
            index([{"id": "a"}, {"id": "a"}])
        with self.assertRaises(ValueError):
            parse('{"id":"a","id":"b"}')
        for s in ("=SUM(A1)", "/secret", "a@b", "x\ny"):
            with self.assertRaises(ValueError):
                label(s)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.plan = fixture(self.folder)
        self.ref = self.folder / "reference.jsonl"

    def test_demo_and_privacy(self):
        result = demo()
        self.assertEqual(result, demo())
        self.assertEqual([(x["method"], x["tp"]) for x in result["runs"]], [("single-pass", 5)])
        self.assertEqual(result["runs"][0]["delta_ci"], [0, 0])
        self.assertEqual(result["runs"][0]["macro"], 1)
        self.assertEqual(result["runs"][0]["micro"], 1)
        result["demo"] = True
        out = self.folder / "out"
        export(result, out)
        with (out / "scores.csv").open() as f:
            headers = next(csv.reader(f))
            self.assertEqual(len(headers), len(set(headers)))
        for file in out.iterdir():
            for value in ("Aster", "Eon inspected", str(self.folder)):
                self.assertNotIn(value, file.read_text())
        with self.assertRaises(FileExistsError):
            export(result, out)

    def test_input_separation(self):
        refs = load(self.ref)
        for row in refs.values():
            row["notes"] = "hidden"
            row["schema"]["maker"]["examples"] = "hidden"
        write(self.folder, self.ref.name, refs.values())
        out = self.folder / "inputs"
        prepare(self.ref, out)
        for name in ("guided", "open"):
            path = out / (name+".jsonl")
            self.assertNotIn("hidden", path.read_text())
            fields = {"id", "text"} | ({"schema"} if name == "guided" else set())
            self.assertTrue(all(set(row) == fields for row in load(path).values()))

    def test_plan_and_drift(self):
        plan = self.plan
        evaluate(plan, self.folder)
        plan["runs"][0]["predictions_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "Predictions"):
            evaluate(plan, self.folder)
        plan["reference_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "Reference"):
            evaluate(plan, self.folder)

    def test_independent_system_and_failure(self):
        pred = self.folder / "external.jsonl"
        write(self.folder, pred.name, [dict(id=k, facts=[], status="timeout") for k in load(self.ref)])
        plan = dict(dataset="Demo", split="dev", reference=self.ref.name,
                    runs=[dict(model="Other", method="Direct", access="open", predictions=pred.name)])
        report = evaluate(plan, self.folder)
        self.assertTrue(board(report, False)["unranked"])
        self.assertEqual(report["runs"][0]["failures"], 6)

    def test_unicode_line_separator_inside_sentence(self):
        path = self.folder / "unicode.jsonl"
        path.write_text('{"id":"u","text":"first\u2028second"}\n', encoding='utf-8')
        self.assertEqual(load(path)["u"]["text"], "first\u2028second")

class BreakdownTests(unittest.TestCase):
    def test_empty_and_multi(self):
        gold = reference({"a": dict(family="x", facts=[fact("1"), fact("2")]),
                          "b": dict(family="x", facts=[]), "c": dict(family="x", facts=[])})
        answers = {"a": dict(facts=[fact("1")]), "b": dict(facts=[fact()]), "c": dict(facts=[])}
        metrics, _ = score(gold, answers)
        self.assertEqual(metrics["multi_recall"], 0.5)
        self.assertEqual(metrics["empty_fp_rate"], 0.5)
        self.assertEqual(metrics["exact_rate"], 1/3)
