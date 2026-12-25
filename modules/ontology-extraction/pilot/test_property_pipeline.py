"""Offline regression tests for single-property and automatic evidence runs."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import infer
import property_pipeline as pw
import reliability


class PropertyTest(unittest.TestCase):
    def setUp(self):
        spec = dict(domain="Lamp", range="Maker", definition="Manufacturer.")
        self.item = dict(id="1", family="lamps", split="explore",
                         text="Background. The Selen light (SL) was made by Neon. Later it was sold.",
                         schema={"p1": spec, "p2": dict(spec, definition="Seller.")},
                         facts=[dict(s="Selen light", p="p1", o="Neon", e="The Selen light (SL) was made by Neon.")])
        self.fact = dict(s="The Selen light (SL)", p="p1", o="Neon")
        self.pool = {"1": dict(facts=[self.fact, self.fact])}
        jobs, _ = pw.verification_jobs([self.item], {"property": self.pool, "joint": self.pool})
        self.job, = jobs

    @staticmethod
    def response(data):
        return dict(done=True, done_reason="stop", prompt_eval_count=120, eval_count=22,
                    message={"content": json.dumps(data)})

    def test_isolated_prompts_and_budget(self):
        item = dict(self.item, schema={**self.item["schema"], "p3": self.item["schema"]["p1"]})
        jobs = pw.property_jobs([item])
        self.assertEqual(len(jobs), 3)
        self.assertEqual([j["body"]["options"]["num_predict"] for j in jobs], [683, 683, 682])
        for job in jobs:
            req = job["body"]
            self.assertEqual(list(req["format"]["properties"]), [job["property"]])
            self.assertIn(item["text"], req["messages"][1]["content"])
            self.assertFalse(req["think"])
        self.assertNotIn("Seller.", jobs[0]["body"]["messages"][1]["content"])
        self.assertEqual(jobs, pw.property_jobs([dict(item, facts=[], source="unseen metadata")]))
        self.assertEqual(self.job["body"], pw.verification_jobs(
            [dict(self.item, facts=[])], {"test": self.pool})[0][0]["body"])

    def test_auto_window_and_mentions(self):
        window = self.job["window"]
        self.assertEqual(window["text"], "Background. The Selen light (SL) was made by Neon.")
        self.assertEqual(self.item["text"][window["start"]:window["end"]], window["text"])
        self.assertEqual(self.job["subjects"], ["The Selen light (SL)", "Selen light", "SL"])
        self.assertEqual(pw.names("3.4", "3.4 3 4", "decimal"), ["3.4"])
        self.assertIsNone(pw.evidence_window("Neonatal light.", "Neon", "light"))
        self.assertIsNone(pw.evidence_window("A lamp.", "lamp", "unseen"))
        self.assertEqual(pw.evidence_window("Lumi α. Beta.", "α", "Beta")["last"], 2)

    def test_repeat_and_distant_evidence(self):
        text = "Lora built Velo. Other work. Lora sold Velo."
        w = pw.evidence_window(text, "Lora", "Velo")
        self.assertEqual(w["alternatives"], [[1, 1], [3, 3]])
        self.assertEqual(w["text"], text)
        far = "Lora built it. Time passed. Records survived. It was Velo."
        w = pw.evidence_window(far, "Lora", "Velo")
        self.assertTrue(w["fallback"])
        self.assertEqual(w["text"], far)
        w = pw.evidence_window("Someone spoke. Lora built it. It was Velo.", "Lora", "Velo")
        self.assertEqual(w["alternatives"], [[2, 3]])

    def test_verifier_parser(self):
        reply = dict(verdict="support", subject=1, object=0)
        record = pw.decode(self.job, self.response(reply), 1)
        result = pw.verdict(self.job, record)
        self.assertEqual(result["support"]["s"], self.fact["s"])
        self.assertEqual(result["repair"]["s"], "Selen light")
        self.assertEqual(result["repair"]["p"], "p1")
        self.assertEqual(result["repair"]["e"], self.job["window"]["text"])
        for bad in (dict(reply, subject=True), dict(reply, object=-1), dict(reply, object=11),
                    dict(reply, extra=0), dict(reply, verdict="unknown"), []):
            record = pw.decode(self.job, self.response(bad), 1)
            self.assertEqual(pw.verdict(self.job, record), {"status": "invalid_call"})
        with self.assertRaises(ValueError):
            pw.parse_verdict('{"subject":0,"subject":0,"verdict":"support","object":0}', self.job)
        for verdict in ("uncertain", "reverse", "unsupported"):
            record = pw.decode(self.job, self.response(dict(reply, verdict=verdict)), 1)
            self.assertEqual(pw.verdict(self.job, record), {"status": verdict})

    def test_property_failures_do_not_erase_siblings(self):
        one, two = pw.property_jobs([self.item])
        r = pw.decode(one, self.response({"p1": [["Selen light", "Neon"]]}), 2)
        bad = pw.decode(two, self.response({"p1": []}), 3)
        self.assertIsNotNone(bad["error"])
        f = dict(r["value"][0], e=self.item["text"])
        row = pw.score_row(self.item, [f], [r, bad])
        self.assertEqual(row["before"]["tp"], 1)
        self.assertFalse(row["before"]["exact"])
        self.assertFalse(row["complete"])
        self.assertEqual(row["latency_s"], 5)
        self.assertEqual(row["expected_calls"], 2)
        self.assertEqual(row["output_tokens"], 44)
        self.assertIsNotNone(pw.decode(two, dict(self.response({"p2": []}), done_reason="length"), 4)["error"])

    @patch("builtins.print")
    def test_replay_and_comparison(self, _):
        def api(path, body=None):
            if not body:
                return {"version": "unit"}
            keys = body["format"]["properties"]
            if "verdict" in keys:
                return self.response(dict(verdict="support", subject=1, object=0))
            return self.response({k: [["The Selen light (SL)", "Neon"]] if k == "p1" else [] for k in keys})
        with tempfile.TemporaryDirectory() as work, patch.object(infer, "model_digest", return_value="abc"), \
                patch.object(infer, "api", side_effect=api) as mock:
            x, y, z = [Path(work, name) for name in ("joint", "properties", "verified")]
            items = [self.item]
            reliability.run(items, x, "example")
            jobs = pw.property_jobs(items)
            h = pw.header(items, jobs, "property-v1", "abc", "unit")
            pw.run(y, h, jobs)
            _, _, jobs, h = pw.load_candidates(items, y, x)
            self.assertEqual(len(jobs), 1)
            pw.run(z, h, jobs)
            before = z.read_bytes()
            mock.reset_mock()
            with z.open("ab") as out:
                out.write(b'{"partial":')
            pw.run(z, h, jobs)
            mock.assert_not_called()
            self.assertEqual(before, z.read_bytes())
            stats = pw.evaluate(items, y, z, x)
            self.assertEqual(stats["unique_verifier_calls"], 1)
            for name, count in (("joint", 1), ("property", 2)):
                for arm, correct in (("raw", 0), ("support", 0), ("repair", 1)):
                    result = stats["arms"][name + "_" + arm]["scored"]
                    self.assertEqual(result["before"]["micro"]["tp"], correct)
                    self.assertEqual(result["calls"]["valid"], count + int(arm != "raw"))
            with self.assertRaises(SystemExit):
                pw.evaluate(items, y, z)  # missing original control log
            with self.assertRaises(SystemExit):
                pw.evaluate([dict(self.item, text="different")], y, z, x)
            z.write_bytes(before.replace(b'"latency_s":', b'"fake":1,"latency_s":'))
            with self.assertRaises(ValueError):
                pw.evaluate(items, y, z, x)
