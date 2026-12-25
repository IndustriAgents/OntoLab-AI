"""Offline, synthetic tests for the two-stage verifier."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import infer
from evidence_windows import expand, expand_outputs
import reliability
import verify_relations as vr
from verification_spans import quote, sentences


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.text = "A story. The Selen light (SL) was made by Neon. Another firm funded it. End."
        self.item = dict(id="1", family="lamps", split="explore", text=self.text,
                         schema={"p1": dict(domain="Lamp", range="Maker", definition="Manufacturer.")},
                         facts=[dict(s="Selen light", p="p1", o="Neon", e=self.text)])
        self.original = dict(s="The Selen light (SL)", p="p1", o="Neon")
        self.reply = dict(first=2, last=2, s="Selen light", o="Neon", verdict="support")

    @staticmethod
    def response(data):
        return dict(done=True, done_reason="stop", prompt_eval_count=120, eval_count=22,
                    message={"content": json.dumps(data)})

    def test_sentence_expansion_keeps_offsets(self):
        text = "X and Y arrived. Later X and Y departed."
        i = text.rindex("X")
        self.assertEqual(expand(text, {"start": i, "end": i + 7}), "Later X and Y departed.")
        self.assertEqual(expand(text, {"start": 0, "end": len(text)}), text)
        self.assertEqual(expand(text, None), "")
        with self.assertRaises(ValueError):
            expand(text, {"start": -1, "end": 1})

    def test_sentences_and_offsets(self):
        text = 'Fig. 1 uses 2.4 units.  "Another sample."\nNext.'
        self.assertEqual(sentences(text), ["Fig. 1 uses 2.4 units.", '"Another sample."', "Next."])
        self.assertEqual(quote(text, 1, 2), text.split("\n")[0])
        for pair in [(0, 1), (True, 1), (2, 1), (1, 4)]:
            with self.assertRaises(ValueError):
                quote(text, *pair)

    def test_typed_repair_and_local_evidence(self):
        result = vr.decision(self.item, self.original, self.reply)
        self.assertEqual(result["support"]["s"], self.original["s"])
        self.assertEqual(result["repair"]["s"], "Selen light")
        self.assertEqual(result["repair"]["e"], "The Selen light (SL) was made by Neon.")
        self.assertTrue(vr.related("SL", "Selen light", result["repair"]["e"], "entity"))
        self.assertFalse(vr.related("SL", "Selen light", "Selen light near SL", "entity"))
        self.assertFalse(vr.related("2.50", "2.5", "2.50 and 2.5", "decimal"))
        self.assertFalse(vr.contains("Neonatal", "Neon"))
        self.assertFalse(vr.contains("120", "20"))
        self.assertTrue(vr.contains("α⁺ and β", "β"))

    def test_never_invent_or_reverse(self):
        for verdict in ("reverse", "unsupported", "uncertain"):
            r = vr.decision(self.item, self.original, dict(self.reply, verdict=verdict))
            self.assertIsNone(r["support"])
            self.assertIsNone(r["repair"])
        for update, reason in [
                ({"last": 20}, "invalid_interval"), ({"last": 4, "first": 1}, "interval_too_wide"),
                ({"s": "Neon", "o": self.original["s"]}, "fallback_swapped"),
                ({"s": "Neon"}, "fallback_unrelated_edit"),
                ({"s": "invented"}, "fallback_unlocated_or_invalid_literal")]:
            result = vr.decision(self.item, self.original, dict(self.reply, **update))
            self.assertEqual(result["reason"], reason)
            self.assertEqual(result["repair"], result["support"])
        no_match = vr.decision(self.item, self.original, dict(self.reply, first=1, last=1))
        self.assertIsNone(no_match["repair"])

    def test_bad_reply(self):
        val = json.dumps(self.reply)
        data = {"c1": self.original}
        for raw in ["{}", '{"c1":' + val + ',"c1":' + val + '}', '[]', '{"c1":{}}',
                    json.dumps({"c1": dict(self.reply, first=True)}),
                    json.dumps({"c1": dict(self.reply, verdict="reverse")})]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                vr.parse(raw, data)

    def test_batch_dedup_empty_and_blinding(self):
        facts = [dict(s="X", p="p1", o=str(n), e="") for n in range(7)]
        base = {("1", 0): dict(error=None, facts=facts + facts)}
        jobs = vr.plan([self.item], base)
        self.assertEqual([len(j["candidates"]) for j in jobs], [6, 1])
        self.assertEqual(jobs, vr.plan([dict(self.item, facts=[], source="unseen metadata")], base))
        self.assertEqual(vr.plan([self.item], {("1", 0): dict(error=None, facts=[])}), [])
        self.assertEqual(vr.plan([self.item], {("1", 0): dict(error="invalid", facts=None)}), [])

    def test_incomplete_cannot_be_exact(self):
        bad = vr.decode(self.item, dict(id="1", call=0, candidates={"c1": self.original}),
                        dict(self.response({}), done_reason="length"), 2)
        original = dict(facts=[], call=0, error=None, prompt_tokens=4, output_tokens=1, latency_s=1)
        row, facts = vr.verified_row(dict(self.item, facts=[]), original, [bad], "repair")
        self.assertEqual(facts, [])
        self.assertFalse(row["complete"])
        self.assertFalse(row["before"]["correct_empty"])
        self.assertFalse(row["after"]["exact"])
        self.assertEqual(row["expected_calls"], 2)

    @patch("builtins.print")
    def test_complete_replay_and_tamper(self, _):
        def api(path, body=None):
            if not body:
                return {"version": "test"}
            if "p1" in body["format"]["properties"]:
                return self.response({"p1": [[self.original["s"], self.original["o"]]]})
            return self.response({"c1": self.reply})
        with tempfile.TemporaryDirectory() as work, patch.object(infer, "model_digest", return_value="abc"), \
                patch.object(infer, "api", side_effect=api):
            a, b = Path(work, "extract"), Path(work, "verify")
            items = [self.item]
            reliability.run(items, a, "example")
            vr.run(items, a, b)
            expanded, = expand_outputs(items, a)
            self.assertEqual(expanded["status"], "unverified")
            self.assertEqual(expanded["candidates"][0]["e"], "The Selen light (SL) was made by Neon.")
            raw = b.read_bytes()
            vr.run(items, a, b)
            self.assertEqual(raw, b.read_bytes())
            stats = vr.evaluate(items, a, b)
            for k, expected in (("baseline", 0), ("support", 0), ("repair", 1)):
                self.assertEqual(stats[k]["scored"]["before"]["micro"]["tp"], expected)
            self.assertEqual(stats["repair"]["scored"]["calls"]["valid"], 2)
            with self.assertRaises(SystemExit):
                vr.evaluate([dict(self.item, text="Different")], a, b)
            b.write_bytes(raw.replace(b'"reason": "edited"', b'"reason": "forged"'))
            with self.assertRaises(ValueError):
                vr.evaluate(items, a, b)
