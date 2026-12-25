"""CPU tests with a fake model. The sentences are invented fixtures, not training data."""
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import finetune
import infer

SCHEMA = {
    "builtBy": {"definition": "Who built it", "domain": "Equipment", "range": "Company"},
    "builtIn": {"definition": "Year built", "domain": "Equipment", "range": "integer"},
}
TEXT = "Pump M1 was built by Acme in 1998. It is blue."
QUOTE = "Pump M1 was built by Acme in 1998."


class FakeTokenizer:
    """One token per character; id 0 ends a turn."""
    eos_token_id = pad_token_id = 0

    def get_added_vocab(self):
        return {"<|im_end|>": 0}

    def apply_chat_template(self, chat, *, tokenize, add_generation_prompt, enable_thinking):
        assert (tokenize, add_generation_prompt, enable_thinking) == (False, True, False)
        return "".join(m["content"] for m in chat) + "<think></think>"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens):
        return "".join(map(chr, ids))


class FinetuneTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.rows = [{
            "id": "t1", "family": "pumps", "split": "train", "text": TEXT,
            "schema": copy.deepcopy(SCHEMA),
            "facts": [{"s": "M1", "p": "builtBy", "o": "Acme", "e": QUOTE},
                      {"s": "M1", "p": "builtIn", "o": "1998", "e": QUOTE}]}]
        self.review = {
            "source": "fixture-a", "rights": "fixture", "annotator": "A", "reviewer": "B",
            "reviewed_on": "2025-01-15", "human_reviewed": True, "complete": True,
            "approved": True}
        self.manifest = {
            "benchmark_hygiene": {
                "no_benchmark_derived_rows": True, "no_heldout_derived_rows": True,
                "declared_by": "B", "declared_on": "2025-01-15", "method": "fixture"},
            "reviews": {"t1": self.review}}
        held = {"id": "h1", "family": "orchards", "split": "confirm",
                "text": "The orchard near the lake sold twelve crates of pears."}
        self.registry = [{**held, "source": "fixture-b"}]
        self.heldout = [{**held, "schema": copy.deepcopy(SCHEMA)}]

    def write(self, name, rows):
        path = self.folder / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return str(path)

    def run_preflight(self):
        train = self.write("train.jsonl", self.rows)
        digest = hashlib.sha256(Path(train).read_bytes()).hexdigest()
        args = SimpleNamespace(
            train=train,
            manifest=self.write("manifest.json", [{"train_sha256": digest, **self.manifest}]),
            registry=self.write("registry.jsonl", self.registry),
            heldout=[self.write("confirm.jsonl", self.heldout)])
        with contextlib.redirect_stdout(io.StringIO()):
            return finetune.preflight(args)

    def rejects(self, message):
        with self.assertRaisesRegex(ValueError, message):
            self.run_preflight()

    def test_valid_without_ml_packages_or_infer(self):
        blocked = dict.fromkeys(("torch", "transformers", "peft", "infer"))
        with mock.patch.dict(sys.modules, blocked):
            rows, _ = self.run_preflight()
        self.assertEqual(len(rows), 1)

    def test_empty_corpus(self):
        self.rows = []
        self.rejects("corpus is empty")

    def test_facts_must_be_explicit(self):
        self.rows[0]["facts"] = []
        self.run_preflight()
        del self.rows[0]["facts"]
        self.rejects("explicit list")

    def test_bad_facts(self):
        cases = [
            ({"e": "Pump M1 was built by Acme. It is blue."}, "contiguous quote"),
            ({"e": "Acme in 1998."}, "inside e"),
            ({"o": "acme"}, "inside e"),
            ({"p": "ownedBy"}, "schema key"),
            ({"p": "builtIn", "o": "199"}, "longer number"),
            ({"o": ""}, "non-empty"),
            ({"confidence": "1"}, "exactly the keys"),
        ]
        original = self.rows[0]["facts"][0]
        for change, message in cases:
            with self.subTest(change=change):
                self.rows[0]["facts"] = [{**original, **change}]
                self.rejects(message)

    def test_duplicate_fact(self):
        self.rows[0]["facts"].append(dict(self.rows[0]["facts"][0]))
        self.rejects("duplicate s, p, o")

    def test_bad_schema(self):
        self.rows[0]["schema"]["builtIn"]["range"] = "Integer"
        self.rejects("lowercase")
        del self.rows[0]["schema"]["builtIn"]["range"]
        self.rejects("schema entries")

    def test_only_train_split(self):
        self.rows[0]["split"] = "explore"
        self.rejects("split must be 'train'")

    def test_extra_item_key(self):
        original = self.rows[0]
        for name in ("note", "pair", "source"):
            with self.subTest(name=name):
                self.rows = [{**original, name: "x"}]
                self.rejects("item keys")

    def test_sealed_split_and_eval_metadata(self):
        self.registry[0]["split"] = self.heldout[0]["split"] = "sealed"
        self.heldout[0].update(pair="p1", source="fixture-b")
        self.run_preflight()
        self.heldout[0]["pair"] = 1
        self.rejects("pair must be")
        self.heldout[0]["pair"] = None
        self.run_preflight()
        self.heldout[0]["note"] = "x"
        self.rejects("item keys")

    def test_duplicate_ids(self):
        self.rows.append(copy.deepcopy(self.rows[0]))
        self.rejects("duplicate id")

    def test_duplicate_training_text(self):
        self.rows.append({**copy.deepcopy(self.rows[0]), "id": "t2"})
        self.manifest["reviews"]["t2"] = dict(self.review)
        self.rejects("same text and schema")

    def test_review_is_required_and_complete(self):
        for field in ("human_reviewed", "complete", "approved"):
            with self.subTest(field=field):
                self.manifest["reviews"] = {"t1": {**self.review, field: "true"}}
                self.rejects(f"{field} must be true")
        self.manifest["reviews"] = {"t1": {**self.review, "source": ""}}
        self.rejects("source is required")
        self.manifest["reviews"] = {"t1": {**self.review, "reviewed_on": "9999-01-01"}}
        self.rejects("reviewed_on")
        self.manifest["reviews"] = {}
        self.rejects("no review")

    def test_approval_is_bound_to_file(self):
        self.manifest["train_sha256"] = "0" * 64
        self.rejects("does not match the training file")

    def test_hygiene_declaration(self):
        self.manifest["benchmark_hygiene"]["no_benchmark_derived_rows"] = False
        self.rejects("no_benchmark_derived_rows must be true")

    def test_reserved_overlap(self):
        for field, value in (("id", "T1"), ("family", "Pumps"), ("source", "Fixture-A")):
            with self.subTest(field=field):
                self.registry = [self.registry[0], {
                    "id": "h2", "family": "f2", "split": "diagnostic", "source": "s2",
                    "text": "Seven boats left the harbour at dawn.", field: value}]
                self.rejects(f"{field} matches reserved")

    def test_near_duplicate(self):
        self.registry.append({
            "id": "h2", "family": "f2", "split": "machine", "source": "s2",
            "text": "PUMP M7 was built by Acme, in 2004! It is blue."})
        self.rejects("near-duplicates reserved 'h2'")

    def test_heldout_must_match_registry(self):
        self.heldout[0]["text"] += " Edited."
        self.rejects("not registered")

    def test_empty_registry(self):
        self.registry = []
        self.rejects("registry is empty")

    def test_duplicate_json_key(self):
        path = self.folder / "bad.jsonl"
        path.write_text('{"id": "a", "id": "b"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            finetune.read_jsonl(path)

    def test_encode_masks_prompt(self):
        tokenizer, row = FakeTokenizer(), self.rows[0]
        prompt = finetune.prompt_ids(tokenizer, row)
        answer = [ord(c) for c in infer.target(row)] + [0]
        ids, labels = finetune.encode(tokenizer, row, 10**6)
        self.assertEqual(ids, prompt + answer)
        self.assertEqual(labels, [-100] * len(prompt) + answer)
        with self.assertRaisesRegex(ValueError, "exceeds --max-length"):
            finetune.encode(tokenizer, row, len(ids) - 1)

    def test_read_answer_is_strict(self):
        fact = self.rows[0]["facts"][0]
        cases = [
            ("not json", True, "JSONDecodeError"),
            ('{"facts": [], "facts": []}', True, "duplicate JSON key"),
            ('{"facts": [], "note": 1}', True, "expected exactly"),
            (json.dumps({"facts": [fact, {**fact, "note": "x"}]}), True, "exactly s, p, o, e"),
            (json.dumps({"facts": [{**fact, "p": "ownedBy"}]}), True, "not in schema"),
            ('{"facts": []}', False, "truncated"),
        ]
        for raw, ended, message in cases:
            with self.subTest(raw=raw):
                facts, error = finetune.read_answer(raw, ended, SCHEMA)
                self.assertIsNone(facts)
                self.assertIn(message, error)

    def run_predict(self, name, raw, base=False, versions=None):
        """Return (prediction rows, metrics, fake PeftModel) for one labeled item."""
        registry = self.write("registry.jsonl", [{**self.registry[0], "text": TEXT}])
        self.write("run.json", [{
            "revision": "r", "versions": versions or {}, "infer_sha256": finetune.infer_sha(),
            "registry_sha256": hashlib.sha256(Path(registry).read_bytes()).hexdigest()}])
        item = {**self.heldout[0], "text": TEXT, "facts": self.rows[0]["facts"]}
        output = str(self.folder / name)
        args = SimpleNamespace(
            run=str(self.folder), input=self.write("eval.jsonl", [item]), registry=registry,
            output=output, base=base, max_new_tokens=2048)
        model, peft = mock.MagicMock(), mock.MagicMock()
        model.config.max_position_embeddings = 10**6
        generated = model.generate.return_value.__getitem__.return_value
        generated.tolist.return_value = [*map(ord, raw), 0]
        peft.PeftModel.from_pretrained.return_value = model
        with (mock.patch.dict(sys.modules, torch=mock.MagicMock(), peft=peft),
              mock.patch.multiple(finetune, load_model=lambda revision: model,
                                  load_tokenizer=lambda revision: FakeTokenizer(),
                                  runtime=lambda: {}),
              contextlib.redirect_stdout(io.StringIO())):
            finetune.predict(args)
        rows, _ = finetune.read_jsonl(output)
        metrics, _ = finetune.read_json(output + ".metrics.json")
        return rows, metrics, peft.PeftModel

    def test_predict_base_and_adapter(self):
        raw = infer.target(self.rows[0])
        for base, mode in ((False, "adapter"), (True, "base")):
            with self.subTest(mode=mode):
                rows, metrics, peft_model = self.run_predict(mode, raw, base)
                self.assertEqual(peft_model.from_pretrained.called, not base)
                self.assertEqual(len(rows), 1)  # no header line
                self.assertEqual((rows[0]["mode"], metrics["mode"]), (mode, mode))
                self.assertEqual((rows[0]["raw"], rows[0]["error"]), (raw, None))
                self.assertEqual(rows[0]["output_tokens"], len(raw) + 1)
                self.assertEqual(metrics["all"]["after"]["exact_items"], 1)

    def test_predict_keeps_ungrounded_facts(self):
        raw = json.dumps({"facts": [{**self.rows[0]["facts"][0], "e": "made up"}]})
        rows, metrics, _ = self.run_predict("ungrounded", raw)
        self.assertEqual(rows[0]["facts"][0]["e"], "made up")
        self.assertEqual(metrics["all"]["before"]["micro"]["tp"], 1)
        self.assertEqual(metrics["all"]["after"]["micro"]["tp"], 0)

    def test_predict_keeps_invalid_output(self):
        rows, metrics, _ = self.run_predict("invalid", "not json")
        self.assertEqual((rows[0]["raw"], rows[0]["facts"]), ("not json", None))
        self.assertEqual(metrics["all"]["calls"]["invalid"], 1)
        self.assertEqual(metrics["all"]["before"]["micro"]["fn"], 2)

    def test_predict_requires_training_runtime(self):
        with self.assertRaisesRegex(ValueError, "installed packages differ"):
            self.run_predict("runtime", "{}", versions={"torch": "0"})


if __name__ == "__main__":
    unittest.main()
