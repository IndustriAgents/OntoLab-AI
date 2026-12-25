import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compact
import infer
import reliability as experiment


class ReliabilityTest(unittest.TestCase):
    def setUp(self):
        spec = {"definition": "The author who wrote this book.", "domain": "Book", "range": "Author"}
        self.item = dict(id="1", family="books", split="explore", text="B by X. B by Y.",
                         schema={"p1": spec, "p2": dict(spec, definition="The editor of the book.")},
                         facts=[dict(s="B", p="p1", o="X", e="B by X.")])
        self.raw = '{"p1":[["B","X"],["B","X"],["B","Z"]],"p2":[]}'
        self.response = {"message": {"content": self.raw}, "done": True, "done_reason": "stop",
                         "prompt_eval_count": 123, "eval_count": 24}

    def test_no_labels_or_metadata_in_prompts(self):
        minimal = {k: self.item[k] for k in ("text", "schema")}
        for variant in experiment.VARIANTS:
            req = experiment.payload(self.item, variant)
            self.assertEqual(req, experiment.payload(minimal, variant))
            self.assertEqual(req["messages"][1], infer.messages(self.item)[1])
            self.assertEqual(req["options"], {**infer.OPTIONS, "num_predict": infer.TOTAL_CAP})
        fmt = experiment.payload(self.item, "map")["format"]
        self.assertEqual(fmt["required"], ["p1", "p2"])
        self.assertFalse(fmt["additionalProperties"])
        self.assertEqual(fmt["properties"]["p2"]["items"]["maxItems"], 2)

    def test_invalid_is_not_rescued(self):
        rows = ['{"p1":[]}', '{"p1":[],"p2":[],"p3":[]}', '{"p1":[],"p2":[],"p2":[]}',
                '{"p1":[["X",5]],"p2":[]}', '{"p1":[["X"," "]],"p2":[]}', '{"p1":[["X"]],"p2":[]}',
                '{"p1":[["B","X"]],"p2":', json.dumps({"p1": [["s", "o"]] * 17, "p2": []})]
        for raw in rows:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                compact.parse(raw, self.item, "map")
        for raw in ('{"facts":[{"s":"B","p":"p9","o":"X"}]}', '{"facts":null}'):
            with self.assertRaises(ValueError):
                compact.parse(raw, self.item, "flat")
        interrupted = experiment.decode(self.item, "map", dict(self.response, done_reason="length"), 0)
        self.assertIsNone(interrupted["facts"])
        self.assertIn("truncated", interrupted["error"])

    def test_windows(self):
        w = experiment.locate(self.item["text"], {"s": "B", "o": "Y"})
        self.assertEqual((w["start"], w["end"], w["multiple"]), (8, 14, True))
        self.assertIsNone(experiment.locate("book", {"s": "book", "o": "Z"}))
        self.assertEqual(experiment.locate("YX", {"s": "X", "o": "Y"})["start"], 0)
        self.assertEqual(experiment.locate("aaaa", {"s": "aaa", "o": "aa"})["end"], 3)

    @patch("builtins.print")
    def test_replay_and_primary_precision(self, _print):
        with tempfile.TemporaryDirectory() as temp, patch.object(infer, "model_digest", return_value="abc"), \
                patch.object(infer, "api", side_effect=lambda path, body=None:
                             self.response if body else {"version": "test"}) as api:
            path = Path(temp, "out")
            items = [self.item]
            experiment.run(items, path, "map")
            initial = path.read_bytes()
            api.reset_mock()
            experiment.run(items, path, "map")
            self.assertEqual(api.call_count, 1)  # version lookup only
            self.assertEqual(initial, path.read_bytes())
            stats = experiment.evaluate(items, path)["scored"]
            self.assertEqual(stats["duplicate_facts_removed"], 1)
            self.assertEqual(stats["before"]["micro"]["precision"], .5)
            self.assertEqual(stats["after"]["micro"]["precision"], 1.)
            with self.assertRaises(SystemExit):
                experiment.evaluate([dict(self.item, text="changed")], path)
            with self.assertRaises(SystemExit):
                experiment.run(items, path, "example")
            path.write_bytes(initial.replace(b'"latency_s":', b'"extra": 0, "latency_s":'))
            with self.assertRaises(ValueError):
                experiment.evaluate(items, path)

    def test_map_cases(self):
        self.assertEqual(compact.parse('{"p2":[],"p1":[]}', self.item, "example"), [])
        self.assertEqual(len(compact.parse(self.raw, self.item, "map")), 3)
        f = '{"facts":[{"s":"B","p":"p1","o":"X"}]}'
        self.assertEqual(compact.parse(f, self.item, "flat")[0]["s"], "B")
