"""Unit tests with synthetic documents and a dummy scorer; no benchmark data is used."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import auto_compare as ac


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fact_sets(doc, triples, kind):
    assert kind == "source"
    return {tuple(t) for t in triples}, {tuple(t) for t in doc["gold"]}


def prf(counts):
    tp, predicted, gold = counts
    return {"f1": 2 * tp / (predicted + gold) if predicted + gold else 0.0}


def paired_f1(a, b, ids):
    assert set(a["cases"]) == set(b["cases"]) == set(ids)
    return [a["f1"] - b["f1"], -1.0, 1.0]


class AutoCompareTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.test_dir, self.panel = self.root / "data", self.root / "panel"
        self.test_dir.mkdir()
        self.docs = [{"title": f"T{i}", "sents": [["Zoë", f"met{i}"], ["Bo", "."]],
                      "gold": [[f"a{i}", "P0", "b"], [f"a{i}", "P1", "c"]]} for i in range(3)]
        self.schema = {f"P{i}": {"definition": f"d{i}", "domain": "x", "range": "y"} for i in range(96)}
        self.dump(self.test_dir / "test.json", self.docs)
        self.dump(self.test_dir / "properties.json", {pid: pid.lower() for pid in self.schema})
        self.schema_path = self.root / "schema.json"
        self.dump(self.schema_path, self.schema)
        self.rd = SimpleNamespace(
            HASHES={k: digest(self.test_dir / f"{k}.json") for k in ("test", "properties")},
            digest=digest, load=lambda path: json.loads(path.read_text(encoding="utf-8")),
            fact_sets=fact_sets, prf=prf, paired_f1=paired_f1)
        self.base, self.adapter = self.root / "base.jsonl", self.root / "adapter.jsonl"

    @staticmethod
    def dump(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def dump_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def prepare(self):
        return ac.prepare(self.rd, self.test_dir, self.schema_path, self.panel)

    def score(self):
        return ac.score(self.rd, self.test_dir, self.panel, self.base, self.adapter)

    def rows(self, mode, per_doc):
        return [{"id": str(i), "call": 0, "mode": mode, "error": None,
                 "facts": [dict(zip("spo", t), e="quote") for t in doc["gold"][:per_doc]]}
                for i, doc in enumerate(self.docs)]

    def ready(self):
        self.prepare()
        (self.panel / "autore").mkdir()
        for i, doc in enumerate(self.docs):
            self.dump(self.panel / "autore" / f"{i}.json", {"triples": doc["gold"][:1]})
        self.dump_rows(self.base, self.rows("base", 0))
        self.dump_rows(self.adapter, self.rows("adapter", 2))

    def test_prepare_writes_full_gold_free_panel(self):
        self.assertEqual(self.prepare(), 3)
        self.assertEqual(self.panel.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.rd.load(self.panel / "manifest.json"), {"sample": ["0", "1", "2"]})
        self.assertEqual(self.rd.load(self.panel / "inputs.json")[1],
                         {"id": "1", "title": "T1", "text": "Zoë met1 Bo ."})
        self.assertEqual(digest(self.panel / "properties.json"), self.rd.HASHES["properties"])
        qwen = ac.read_jsonl(self.panel / "qwen.jsonl")
        self.assertEqual(len(qwen), 3)
        self.assertEqual(qwen[2], {"id": "2", "family": "redocred", "text": "Zoë met2 Bo .",
                                   "schema": self.schema, "split": "sealed"})
        self.assertEqual(ac.read_jsonl(self.panel / "reserved.jsonl")[0],
                         {"id": "0", "family": "redocred", "split": "sealed",
                          "text": "Zoë met0 Bo .", "source": "redocred:0"})
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_prepare_rejects_bad_hash_and_schema(self):
        for change in (lambda s: s.pop("P0"), lambda s: s.update(X=s.pop("P0")),
                       lambda s: s["P0"].pop("range"), lambda s: s["P0"].update(definition=" ")):
            schema = json.loads(json.dumps(self.schema))
            change(schema)
            self.dump(self.schema_path, schema)
            with self.assertRaisesRegex(ValueError, "schema"):
                self.prepare()
        self.dump(self.test_dir / "test.json", self.docs[:2])
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.prepare()
        self.assertFalse(self.panel.exists())

    def test_score_all_models(self):
        self.ready()
        report = self.score()
        self.assertEqual({name: m["counts"] for name, m in report["models"].items()},
                         {"autore": [3, 3, 6], "base": [0, 0, 6], "adapter": [6, 6, 6]})
        self.assertAlmostEqual(report["paired_f1"]["adapter,autore"][0], 1 - 2 / 3)
        self.assertEqual(set(report["paired_f1"]), {"adapter,autore", "adapter,base", "base,autore"})

    def test_failures_stay_in_the_denominator_and_are_reported(self):
        self.ready()
        rows = self.rows("adapter", 2)
        rows[1]["error"] = "truncated"  # Facts alongside an error must not score.
        rows[2]["facts"] = None
        self.dump_rows(self.adapter, rows)
        self.dump(self.panel / "autore" / "0.json", {"triples": None, "error": "server"})
        models = self.score()["models"]
        self.assertEqual(models["adapter"]["counts"], [2, 2, 6])
        self.assertEqual(models["adapter"]["cases"]["1"], [0, 0, 2])
        self.assertEqual(set(models["adapter"]["errors"]), {"1", "2"})
        self.assertEqual(models["autore"]["errors"], {"0": "server"})

    def test_non_pid_predicates_are_counted(self):
        self.ready()
        self.dump(self.panel / "autore" / "0.json", {"triples": [["a0", "country", "b"]]})
        self.assertEqual(self.score()["models"]["autore"]["non_pid_predicates"], 1)

    def test_rejects_bad_qwen_records(self):
        self.ready()
        good = self.rows("adapter", 2)
        bad = {"missing": good[:2], "duplicate": good + good[:1], "extra": good + [{**good[0], "id": "9"}],
               "mode": self.rows("base", 2), "call": [{**good[0], "call": 1}] + good[1:],
               "facts": [{**good[0], "facts": [{"s": "a", "p": "P0"}]}] + good[1:],
               "field": [{k: v for k, v in good[0].items() if k != "error"}] + good[1:]}
        for name, rows in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.dump_rows(self.adapter, rows)
                self.score()

    def test_rejects_bad_autore_coverage_or_shape(self):
        self.ready()
        path = self.panel / "autore" / "2.json"
        for value in ({}, {"triples": [["a", "P0"]]}, {"triples": "none"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.dump(path, value)
                self.score()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "1 missing"):
            self.score()

    def test_rejects_changed_panel(self):
        self.ready()
        for name in ("manifest.json", "inputs.json", "properties.json", "qwen.jsonl", "reserved.jsonl"):
            path = self.panel / name
            original = path.read_text(encoding="utf-8")
            changed = {"manifest.json": '{"sample": ["0"]}', "properties.json": original + " "}
            path.write_text(changed.get(name, original.replace("met1", "changed")), encoding="utf-8")
            with self.subTest(name), self.assertRaises(ValueError):
                self.score()
            path.write_text(original, encoding="utf-8")
        self.score()

    def test_cli_round_trip_uses_lazy_import(self):
        self.assertFalse(hasattr(ac, "redocred"))
        out = self.root / "report.json"
        with mock.patch.dict(sys.modules, {"redocred": self.rd}), contextlib.redirect_stdout(io.StringIO()):
            self.ready()
            ac.main(["prepare", str(self.test_dir), str(self.schema_path), str(self.root / "second")])
            command = ["score", str(self.test_dir), str(self.panel), "--base", str(self.base),
                       "--adapter", str(self.adapter), "--out", str(out)]
            ac.main(command)
            with self.assertRaises(FileExistsError):
                ac.main(command)
        self.assertTrue((self.root / "second" / "inputs.json").is_file())
        self.assertEqual(self.rd.load(out)["documents"], 3)


if __name__ == "__main__":
    unittest.main()
