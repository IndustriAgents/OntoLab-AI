import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from demo import examples
from extract import compact, decode, extract, model_name, prediction, prompt, read, span
from train import encode, target


class Tokenizer:
    def apply_chat_template(self, messages, **options):
        self.messages, self.options = messages, options
        return messages[1]["content"]

    def encode(self, text, add_special_tokens):
        return list(text.encode())


class ExtractorTests(unittest.TestCase):
    def setUp(self):
        self.item = dict(id="1", text="König built T2.", schema={
            "p1": dict(domain="Company", range="Equipment", definition="made", iri="unused")})
        self.answer = {"p1": [["König", "T2"]]}

    def test_custom_weights_do_not_inherit_the_version(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "adapter_model.safetensors").write_bytes(b"fixture")
            self.assertEqual(model_name(directory), "OntoLab KG Extractor (custom adapter)")

    def test_inference_prompt(self):
        tokenizer = Tokenizer()
        payload = prompt(tokenizer, self.item)
        schema = {"p1": dict(definition="made", domain="Company", range="Equipment")}
        self.assertEqual(payload, "Schema:\n" + json.dumps(schema, indent=1) + "\n\nText:\nKönig built T2.")
        self.assertEqual([m["role"] for m in tokenizer.messages], ["system", "user"])
        self.assertIn("Orvex", tokenizer.messages[0]["content"])
        self.assertEqual(tokenizer.options, dict(tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False))

    def test_mentions_and_deduplication(self):
        fact, = decode(self.item, {"p1": self.answer["p1"] * 2})
        self.assertEqual(fact, dict(p="p1", s="König", o="T2", source_s="König", source_o="T2",
                                    span_s=[0, 5], span_o=[12, 14]))
        self.assertIsNone(span("T2 and T2", "T2"))
        self.assertIsNone(span("Only T2", "T3"))
        self.assertIsNone(span("aaa", "aa"))

    def test_invalid_facts_fail_the_whole_answer(self):
        for bad in [None, "invalid", "{}", "null", "[]", '{"p1":[],"p1":[]}', '{"p1":[],"x":[]}',
                    '{"p1":[["a",3]]}', '{"p1":[["a","b"],["a"]]}', '{"p1":[["","a"]]}',
                    compact({"p1": self.answer["p1"] * 17})]:
            result = prediction(self.item, bad)
            self.assertEqual((result["status"], result["facts"]), ("error", []))
        self.assertEqual(prediction(self.item, '{"p1":[]}'), dict(id="1", facts=[], status="ok"))

    def test_sorted_batches_restore_input_order(self):
        seen = []

        def respond(batch):
            for text in batch:
                seen.append(text)
                yield None if text.endswith("short") else compact(self.answer)

        rows = [dict(self.item, id=str(n), text=t)
                for n, t in enumerate(["longest passage", "short", "medium"])]
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            self.assertEqual(extract(rows, Tokenizer(), respond, out, batch_size=2), 1)
            self.assertEqual(read(out / "input.jsonl"), rows)
            saved = [json.loads(line) for line in (out / "facts.jsonl").read_text().splitlines()]
            self.assertEqual([s.splitlines()[-1] for s in seen], ["short", "medium", "longest passage"])
            self.assertEqual([r["id"] for r in saved], ["0", "1", "2"])
            self.assertEqual([r["status"] for r in saved], ["ok", "error", "ok"])
            with self.assertRaises(FileExistsError):
                extract(rows, Tokenizer(), respond, out, 1)

    def test_mismatched_response_count_is_not_published(self):
        for replies in ([], [None, None]):
            with self.subTest(count=len(replies)), TemporaryDirectory() as tmp:
                out = Path(tmp) / "run"
                with self.assertRaisesRegex(ValueError, "one response per passage"):
                    extract([self.item], Tokenizer(), lambda batch: iter(replies), out, 1)
                self.assertFalse((out / "facts.jsonl").exists())

    def test_invalid_input_and_answer_leakage(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.jsonl"
            for bad in ("", '{"id":"a","id":"b"}', compact(self.item) + "\n" + compact(self.item),
                        compact(dict(self.item, schema={"p": {}})), compact(dict(self.item, facts=[]))):
                p.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read(p)

    def test_demo_matches_training_and_inference(self):
        tokenizer = Tokenizer()
        rows = list(examples())
        self.assertEqual([len(x["facts"]) for x in rows], [3, 0, 2])
        for row in rows:
            x, y = encode(tokenizer, row)
            self.assertEqual(bytes(x).decode(), prompt(tokenizer, row))
            self.assertEqual(bytes(y).decode(), json.dumps(target(row)) + "<|im_end|>")
            self.assertEqual(len(decode(row, target(row))), len(row["facts"]))

    def test_training_targets(self):
        row = dict(self.item, text="König built T2 and T1.",
                   facts=[dict(p="p1", s="König", o=o) for o in ("T1", "T2")])
        self.assertEqual(target(row), {"p1": [["König", "T2"], ["König", "T1"]]})
        for bad in [self.item, dict(row, scope="partial"), dict(row, facts=row["facts"] * 2),
                    dict(row, text="König built T1.")]:
            with self.assertRaises(ValueError):
                target(bad)
