import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from text2kg import convert, schema, submit, weights, write_rows


class TransferTests(unittest.TestCase):
    def test_multi_signature(self):
        ontology = {"concepts": [{"qid": "Q1", "label": "person"}], "relations": [
            {"label": "born in", "domain": "Q1", "range": "City"},
            {"label": "born in", "domain": "Q1", "range": "Country"},
            {"label": "ratedPower", "domain": "", "range": "number"}]}
        properties, labels = schema(ontology)
        self.assertEqual(len(properties), 3)
        self.assertEqual(properties["p2"]["domain"], "person")
        self.assertEqual(properties["p3"], dict(domain="Thing", definition="rated Power", range="decimal"))
        self.assertEqual(labels, dict(p1="born_in", p2="born_in", p3="ratedPower"))

    def test_recover_official_labels_without_gold_filter(self):
        predictions = {"case": {"facts": [{"s": "Reva", "p": "p1", "o": "Ames"}]}}
        row, = convert(["case"], {"p1": "born_in"}, predictions)
        self.assertEqual(row, {"id": "case", "triples": [["Reva", "born_in", "Ames"]]})
        predictions["case"]["status"] = "timeout"
        with self.assertRaises(ValueError):
            list(convert(["case"], {"p1": "born_in"}, predictions))

    def test_published_vs_equal(self):
        names = ["2_musicalwork", "1_university"]
        self.assertEqual(weights(names, True), ["1_university", "1_university", "2_musicalwork"])
        self.assertEqual(weights(names, False), ["1_university", "2_musicalwork"])
        with self.assertRaises(ValueError):
            weights(["1_movie"], True)

    def test_single_pass_preserves_coverage_and_counts_errors(self):
        cases = {key: {"id": key} for key in ["a", "b"]}
        mapping = {"1_test": (list(cases), {"p1": "born_in"})}
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_rows(run / "input.jsonl", cases.values())
            write_rows(run / "facts.jsonl", [
                dict(id="a", status="error", facts=[]),
                dict(id="b", status="ok", facts=[dict(s="Reva", p="p1", o="Ames")])])
            counts = submit(None, run, mapping, cases, None, run)
            self.assertEqual(counts, {"failed_cases": 1})
            saved = (run / "1_test.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(s) for s in saved], [
                dict(id="a", triples=[]), dict(id="b", triples=[["Reva", "born_in", "Ames"]])])

    def test_incomplete_or_inconsistent_results(self):
        cases = {"a": {"id": "a"}}
        mapping = {"1_test": (["a"], {"p1": "born_in"})}
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_rows(run / "input.jsonl", cases.values())
            write_rows(run / "facts.jsonl", [dict(id="other", facts=[])])
            with self.assertRaisesRegex(ValueError, "coverage"):
                submit(None, run, mapping, cases, None, run)
        invalid = dict(status="error", facts=[dict(s="a", p="p1", o="b")])
        with self.assertRaisesRegex(ValueError, "Failed extraction"):
            list(convert(["a"], {"p1": "born_in"}, {"a": invalid}))
