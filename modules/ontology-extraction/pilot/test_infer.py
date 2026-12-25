"""Offline tests for infer.py. Run from this directory: python -m unittest -v test_infer"""
import contextlib
import copy
import email.message
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from unittest import mock

import infer

HERE = Path(__file__).parent
MACHINE = HERE / "machine.jsonl"
GOOD = json.dumps({"facts": [{"s": "Tarn-9", "p": "p1", "o": "Bexley",
                              "e": "Tarn-9 was built by Bexley"}]})


def make_item(name="a", props=2, **extra):
    schema = {f"p{i}": {"definition": f"Definition {i}.", "domain": "Equipment", "range": "Company"}
              for i in range(1, props + 1)}
    return {"id": name, "family": "fam", "split": "machine",
            "text": "Tarn-9 was built by Bexley.", "schema": schema, **extra}


def reply(content=GOOD, **changes):
    return {"message": {"content": content}, "done": True, "done_reason": "stop",
            "prompt_eval_count": 100, "eval_count": 10, **changes}


class Offline(unittest.TestCase):
    """Any attempt to open a URL fails the test. Temporary files stay in this directory."""

    def setUp(self):
        guard = mock.patch.object(infer.OPENER, "open",
                                  side_effect=AssertionError("network access in a test"))
        guard.start()
        self.addCleanup(guard.stop)
        folder = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(folder.cleanup)
        self.input = Path(folder.name) / "input.jsonl"
        self.output = Path(folder.name) / "output.jsonl"

    def write(self, *items):
        self.input.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")

    def run_main(self, replies=(), mode="single", digest="digest-1"):
        """Run main() with canned replies. Return (exit code, mock of api)."""
        argv = ["infer.py", str(self.input), str(self.output), "--mode", mode]
        with mock.patch("sys.argv", argv), \
                mock.patch.object(infer, "model_digest", return_value=digest), \
                mock.patch.object(infer, "api", side_effect=list(replies)) as api, \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as caught:
            infer.main()
        return caught.exception.code, api


class MachineInput(Offline):
    def setUp(self):
        super().setUp()
        self.items = infer.load_items(MACHINE)

    def test_loads_every_item(self):
        self.assertEqual(len(self.items), 20)
        self.assertEqual({item["split"] for item in self.items}, {"machine"})

    def test_gold_is_copied_exactly_from_source(self):
        for item in self.items:
            infer.check_facts({"facts": item["facts"]}, item["schema"])
            for fact in item["facts"]:
                with self.subTest(id=item["id"], fact=fact):
                    self.assertIn(fact["e"], item["text"])
                    self.assertIn(fact["s"], fact["e"])
                    self.assertIn(fact["o"], fact["e"])
                    for key in "so":
                        self.assertNotRegex(fact[key], r"(?i)^(the|an?) ")
                    kind = item["schema"][fact["p"]]["range"]
                    if kind in ("integer", "decimal"):
                        {"integer": int, "decimal": float}[kind](fact["o"])

    def test_pairs_share_text_and_differ_in_one_property(self):
        pairs = defaultdict(list)
        for item in self.items:
            if "pair" in item:
                pairs[item["pair"]].append(item)
        self.assertEqual(len(pairs), 4)
        for name, members in pairs.items():
            with self.subTest(pair=name):
                self.assertEqual(len(members), 2)
                a, b = members
                self.assertEqual(a["text"], b["text"])
                self.assertEqual(list(a["schema"]), list(b["schema"]))
                self.assertEqual(sum(a["schema"][p] != b["schema"][p] for p in a["schema"]), 1)

    def test_gold_does_not_affect_calls_or_header(self):
        blind = [{k: v for k, v in item.items() if k != "facts"} for item in self.items]
        for mode in infer.MODES:
            with self.subTest(mode=mode):
                self.assertEqual([infer.plan(item, mode) for item in self.items],
                                 [infer.plan(item, mode) for item in blind])
                self.assertEqual(infer.make_header(self.items, mode, "d"),
                                 infer.make_header(blind, mode, "d"))

    def test_system_prompt_contains_no_gold_values(self):
        for item in self.items:
            for fact in item["facts"]:
                self.assertNotIn(fact["s"], infer.SYSTEM)
                self.assertNotIn(fact["o"], infer.SYSTEM)


class Metadata(Offline):
    def test_optional_fields_load_unchanged(self):
        items = [make_item("a"), make_item("b", pair="pair-1"),
                 make_item("c", source={"doc": "x", "page": 3}),
                 make_item("d", pair="pair-1", source="doc", note="other", facts=[])]
        self.write(*items)
        self.assertEqual(infer.load_items(self.input), items)

    def test_required_fields_are_still_checked(self):
        for key in ("id", "family", "split", "text", "schema"):
            with self.subTest(missing=key):
                item = make_item(pair="pair-1", source="doc")
                del item[key]
                self.write(item)
                with self.assertRaises(SystemExit):
                    infer.load_items(self.input)

    def test_input_hash(self):
        def header(**extra):
            return infer.make_header([make_item(**extra)], "single", "d")

        plain = header()
        self.assertEqual(plain["input_sha256"], infer.sha([make_item()]))
        self.assertEqual(plain, header(note="ignored", facts=[{"s": "x"}]))
        hashes = {plain["input_sha256"]}
        for extra in ({"pair": "1"}, {"pair": "2"}, {"source": "1"}, {"source": "2"}):
            changed = header(**extra)
            hashes.add(changed["input_sha256"])
            self.assertEqual(changed["prompts_sha256"], plain["prompts_sha256"])
        self.assertEqual(len(hashes), 5)


class Prompt(Offline):
    def test_only_text_and_schema_are_sent(self):
        fact = dict.fromkeys("soe", "SECRET-gold") | {"p": "p1"}
        item = make_item("SECRET-id", pair="SECRET-pair", source="SECRET-source",
                         note="SECRET-note", facts=[fact])
        item["family"] = "SECRET-family"
        self.assertNotIn("SECRET", json.dumps(infer.messages(item)))
        self.write(item)
        for mode in infer.MODES:
            with self.subTest(mode=mode):
                self.output.unlink(missing_ok=True)
                count = len(infer.plan(item, mode))
                code, api = self.run_main([reply() for _ in range(count)], mode)
                self.assertEqual(api.call_count, count)
                for call in api.call_args_list:
                    sent = json.dumps(call.args)
                    self.assertNotIn("SECRET", sent)
                    self.assertIn(item["text"], sent)

    def test_bare_name_rule_and_keep_alive(self):
        self.assertIn("prefer the bare name or identifier", infer.SYSTEM)
        self.assertIn("unless they are part of the name", infer.SYSTEM)
        self.assertEqual(infer.REQUEST["keep_alive"], "5m")


class Redirects(Offline):
    def test_redirects_raise_instead_of_being_followed(self):
        headers = email.message.Message()
        headers["Location"] = "http://example.invalid/"
        for data in (None, b"{}"):
            for code in (301, 302, 303, 307, 308):
                with self.subTest(code=code, data=data):
                    request = urllib.request.Request(infer.URL + "/api/chat", data)
                    # Following the redirect would call OPENER.open and trip the guard.
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        infer.OPENER.error("http", request, io.BytesIO(), code, "moved", headers)
                    self.assertEqual(caught.exception.code, code)
                    caught.exception.close()


class Resume(Offline):
    def setUp(self):
        super().setUp()
        self.items = [make_item("a", pair="pair-1", source="doc"), make_item("b")]
        self.write(*self.items)

    def test_finished_run_is_stable(self):
        self.assertEqual(self.run_main([reply(), reply()])[0], 0)
        before = self.output.read_bytes()
        code, api = self.run_main()
        self.assertEqual(code, 0)
        api.assert_not_called()
        self.assertEqual(self.output.read_bytes(), before)

    def test_interrupted_run_continues(self):
        self.assertEqual(self.run_main([reply(), SystemExit("stopped")])[0], "stopped")
        before = self.output.read_bytes()
        with self.output.open("ab") as f:
            f.write(b'{"type": "call", "id": "b"')  # partly written line
        code, api = self.run_main([reply()])
        self.assertEqual(code, 0)
        self.assertEqual(api.call_count, 1)
        self.assertTrue(self.output.read_bytes().startswith(before))
        self.assertEqual(set(infer.read_output(self.output)[1]), {("a", 0), ("b", 0)})

    def test_changes_are_rejected(self):
        self.run_main([reply(), reply()])
        before = self.output.read_bytes()

        def rejected(field, **options):
            code, api = self.run_main(**options)
            self.assertIn("made with a different", str(code))
            self.assertIn(field, str(code))
            api.assert_not_called()
            self.assertEqual(self.output.read_bytes(), before)

        for key in ("text", "pair", "source"):
            with self.subTest(changed=key):
                items = copy.deepcopy(self.items)
                items[0][key] += " changed"
                self.write(*items)
                rejected("input_sha256")
        self.write(*self.items)
        rejected("mode", mode="grouped")
        rejected("digest", digest="digest-2")

    def test_gold_and_ignored_metadata_may_change(self):
        self.run_main([reply(), reply()])
        self.items[0].update(facts=[], note="new")
        self.write(*self.items)
        code, api = self.run_main()
        self.assertEqual(code, 0)
        api.assert_not_called()

    def test_invalid_call_is_recorded_and_not_retried(self):
        self.assertEqual(self.run_main([reply("not json"), reply()])[0], 1)
        code, api = self.run_main()
        self.assertEqual(code, 1)
        api.assert_not_called()


class Replies(Offline):
    def run_call(self, response):
        with mock.patch.object(infer, "api", return_value=response):
            return infer.run_call(infer.plan(make_item(), "single")[0])

    def assert_invalid(self, response, message=""):
        record = self.run_call(response)
        self.assertIsNone(record["facts"])
        self.assertIsNotNone(record["error"])
        self.assertIn(message, record["error"])
        self.assertEqual(record["response"], response)

    def test_valid(self):
        for content in (GOOD, '{"facts": []}'):
            record = self.run_call(reply(content))
            self.assertIsNone(record["error"])
            self.assertEqual(record["facts"], json.loads(content)["facts"])

    def test_truncation(self):
        self.assert_invalid(reply(done_reason="length"), "truncated output")
        self.assert_invalid(reply(done=False), "truncated output")
        self.assert_invalid(reply(prompt_eval_count=None), "no prompt token count")
        self.assert_invalid({"error": "exceeds context length"}, "rejected")
        room = infer.NUM_CTX - infer.TOTAL_CAP
        self.assertIsNone(self.run_call(reply(prompt_eval_count=room))["error"])
        self.assert_invalid(reply(prompt_eval_count=room + 1), "exceeds context")

    def test_invalid_outputs(self):
        fact = json.loads(GOOD)["facts"][0]
        bad_facts = [{k: v for k, v in fact.items() if k != "e"}, {**fact, "x": "y"},
                     {**fact, "s": ""}, {**fact, "o": 5}, {**fact, "p": "p99"}, "text"]
        contents = ["", "not json", GOOD[:-5], GOOD + " extra", "[]", "{}", '{"facts": {}}',
                    '{"facts": [], "note": ""}', '{"facts": [], "facts": []}',
                    *(json.dumps({"facts": [fact, bad]}) for bad in bad_facts)]
        for content in contents:
            with self.subTest(content=content):
                self.assert_invalid(reply(content))


class Budgets(Offline):
    def test_caps_add_up_to_total(self):
        for mode in infer.MODES:
            for props in range(1, 8):
                with self.subTest(mode=mode, props=props):
                    calls = infer.plan(make_item(props=props), mode)
                    self.assertEqual(sum(c["cap"] for c in calls), infer.TOTAL_CAP)
                    self.assertEqual([c["call"] for c in calls], list(range(len(calls))))

    def test_groups_split_schema_in_order(self):
        for props in range(1, 8):
            with self.subTest(props=props):
                item = make_item(props=props)
                groups = [list(c["item"]["schema"]) for c in infer.plan(item, "grouped")]
                self.assertEqual(len(groups), min(props, 2))
                self.assertEqual(sum(groups, []), list(item["schema"]))
                self.assertLessEqual(len(groups[0]) - len(groups[-1]), 1)

    def test_cap_is_sent_as_num_predict(self):
        self.write(make_item(props=4))
        code, api = self.run_main([reply('{"facts": []}')] * 2, "grouped")
        self.assertEqual(code, 0)
        self.assertEqual([call.args[1]["options"]["num_predict"] for call in api.call_args_list],
                         [infer.TOTAL_CAP // 2] * 2)


if __name__ == "__main__":
    unittest.main()
