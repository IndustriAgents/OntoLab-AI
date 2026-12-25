"""Synthetic end-to-end test of compare.py; no model needed: python test_compare.py"""
import json
import tempfile
import unittest
from pathlib import Path

import compare
import infer


def fact(s, p, o, e):
    return {"s": s, "p": p, "o": o, "e": e}


def item(id, family, text, properties, facts, **extra):
    schema = {p: {"definition": p, "domain": "Thing", "range": "Thing"} for p in properties}
    return {"id": id, "family": family, "split": "confirm", "text": text, "schema": schema,
            "facts": facts, **extra}


ITEMS = [
    item("a", "jobs", "Ada works for Acme.", ["employer", "founder"],
         [fact("Ada", "employer", "Acme", "Ada works for Acme")]),
    item("b", "places", "Oslo is in Norway.", ["country"],
         [fact("Oslo", "country", "Norway", "Oslo is in Norway")]),
    item("c", "places", "Nothing here.", ["country"], []),
    item("p1", "roles", "Bo leads Zed.", ["leads"],
         [fact("Bo", "leads", "Zed", "Bo leads Zed")], pair="x"),
    item("p2", "roles", "Bo leads Zed.", ["owns"], [], pair="x"),
]
UNGROUNDED = [ITEMS[1]["facts"][0], fact("Oslo", "country", "Sweden", "Oslo is in Sweden")]


def output(mode, digest="d1", changes=None, items=ITEMS):
    """Header and records with gold answers, except for changes to the calls of an item."""
    lines = [infer.make_header(items, mode, digest)]
    for it in items:
        for c in infer.plan(it, mode):
            schema = c["item"]["schema"]
            lines.append({"type": "call", "id": c["id"], "call": c["call"], "cap": c["cap"],
                          "properties": list(schema), "error": None, "prompt_tokens": 10,
                          "facts": [f for f in it["facts"] if f["p"] in schema],
                          "output_tokens": 5, "latency_s": 1.0, **(changes or {}).get(it["id"], {})})
    return lines


class CompareTest(unittest.TestCase):
    def run_report(self, items=ITEMS, **replaced):
        files = {"single": output("single", changes={"b": {"facts": UNGROUNDED}}),
                 "repeated": output("repeated"),
                 "grouped": output("grouped", changes={"p1": {"facts": None, "error": "bad"}}),
                 **replaced}
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, lines in {"input": items, **files}.items():
                paths.append(str(Path(folder, name)))
                Path(paths[-1]).write_text("".join(json.dumps(x) + "\n" for x in lines), "utf-8")
            try:
                text = compare.report(paths)
            except SystemExit as e:
                self.assertNotIn(folder, str(e))
                raise
            self.assertNotIn(folder, text)
            return text

    def test_report_and_rejections(self):
        text = self.run_report()
        self.assertEqual(text, self.run_report())  # deterministic
        for line in (
                "| single | before | 0.667 | 1.000 | 0.800 | 0.833 | 2 | 1 | 0 | 2/3 | 1/1 |",
                "| single | after | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 0 | 0 | 3/3 | 1/1 |",
                '| `"places"` | 2 | 1 | 0.667 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |',
                "| repeated - single | before | +0.200 | +0.000 to +0.333 | 0 |",
                "| single | 1/1 | 1/1 |",
                "| grouped | 0/1 | 0/1 |",
                "| ordinary | repeated | 6 | 0 | 0/3 | 60 | 30 | 6.0 | 2.00 |",
                "| paired | grouped | 2 | 1 | 1/2 | 20 | 10 | 2.0 | 1.00 |",
                '- Incomplete, grouped: `"p1"`',
                '  - single before: FP `["Oslo", "country", "Sweden"]`',
                "  - single after: none",
                '- `"p1"` (pair `"x"`)',
                '  - grouped before and after: FN `["Bo", "leads", "Zed"]`'):
            self.assertIn(line, text.splitlines())

        unlabeled = [{k: v for k, v in ITEMS[0].items() if k != "facts"}, *ITEMS[1:]]
        for message, change in (
                ("different digest", {"repeated": output("repeated", digest="d2")}),
                ("different mode", {"repeated": output("single")}),
                ("is missing", {"grouped": output("grouped")[:-1]}),
                ("not an output file", {"single": []}),
                ("without gold facts", {"items": unlabeled})):
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                self.run_report(**change)

    def test_object_probe(self):
        def schema(definition, range="Thing"):
            return {"link": {"definition": definition, "domain": "Thing", "range": range},
                    "owns": {"definition": "owns", "domain": "Thing", "range": "Thing"}}

        hired = fact("Bo", "link", "Cy", "Bo hired Cy")
        hired_by = fact("Cy", "link", "Bo", "Bo hired Cy")
        items = [*ITEMS, *(item(id, "roles", "Bo hired Cy.", [], [f], pair="y", schema=schema(d))
                           for id, f, d in (("q1", hired, "hired"), ("q2", hired_by, "hired by")))]
        # A wrong subject and an untouched property are ignored; objects are not normalized.
        ignored = [fact("Zed", "link", "Cy", "Zed hired Cy"), fact("Bo", "owns", "Cy", "Bo hired Cy")]
        for facts, result in ((ignored, "1/1"), ([fact("Bo", "link", "cy", "Bo hired Cy")], "0/1")):
            with self.subTest(result):
                lines = self.run_report(
                    items, single=output("single", changes={"q1": {"facts": facts}}, items=items),
                    repeated=output("repeated", items=items),
                    grouped=output("grouped", changes={"q1": {"facts": None, "error": "bad"}},
                                   items=items)).splitlines()
                for line in ("| single | 1/2 | 1/2 |", f"| single | {result} |",
                             "| repeated | 1/1 |", "| grouped | 0/1 |",
                             "- Pairs: 2 total, 1 eligible, 1 excluded "
                             "(property keys or types differ: 1)"):
                    self.assertIn(line, lines)

        two_changes = schema("hired by")
        two_changes["owns"]["definition"] = "possesses"
        for reason, other, gold in (
                ("property keys or types differ", schema("hired by", "Person"), [hired_by]),
                ("not exactly one changed definition", two_changes, [hired_by]),
                ("gold object sets empty or equal", schema("hired by"), []),
                ("gold object sets empty or equal", schema("hired by"), [hired])):
            with self.subTest(reason, gold=gold):
                views = [{"pair": "y", "complete": True, "probe": {"schema": s, "gold": g, "found": g}}
                         for s, g in ((schema("hired"), [hired]), (other, gold))]
                self.assertEqual(compare.object_probe(views), ({}, {reason: 1}))

    def test_scope(self):
        self.assertIn("- Split: confirm only; no rows from other splits.",
                      self.run_report().splitlines())
        for split, label in (("machine", "Machine-only pooled rows"), ("explore", "Exploration rows"),
                             ("diagnostic", "Diagnostic rows"), ("other", "Unrecognized split")):
            with self.subTest(split):
                items = [{**it, "split": split} for it in ITEMS]
                line = compare.scope(items)
                self.assertIn(f"**{label}, not a confirm result**", line)
                self.assertEqual("machine" in line.lower(), split == "machine")
                with self.assertRaisesRegex(SystemExit, "expected one split"):
                    compare.scope([*ITEMS, *items])

    def test_paired_only(self):
        items = [{**it, "split": "diagnostic"} for it in ITEMS[3:]]
        files = {mode: output(mode, items=items) for mode in ("single", "repeated")}
        files["grouped"] = output("grouped", changes={"p1": {"facts": None, "error": "bad"}},
                                  items=items)
        text = self.run_report(items, **files)
        for line in (
                "- Items: 0 ordinary in 0 families, 2 paired",
                "Skipped: no ordinary items, so there is no primary comparison.",
                "| single | 1/1 | 1/1 |",
                "| grouped | 0/1 | 0/1 |",
                "- Pairs: 1 total, 0 eligible, 1 excluded (property keys or types differ: 1)",
                "| single | n/a |",
                "| paired | grouped | 2 | 1 | 1/2 | 20 | 10 | 2.0 | 1.00 |",
                '- Incomplete, grouped: `"p1"`',
                "### Paired"):
            self.assertIn(line, text.splitlines())
        for absent in ("Micro F1", "Bootstrap", "| ordinary |", "### Ordinary", "/0 |"):
            self.assertNotIn(absent, text)

    def test_ordinary_only(self):
        items = ITEMS[:2]  # no pairs and no items with empty gold
        text = self.run_report(items, **{mode: output(mode, items=items)
                                         for mode in ("single", "repeated", "grouped")})
        for line in (
                "| single | before | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 0 | 0 | 2/2 | n/a |",
                "| single | n/a | n/a |",
                "- Pairs: 0 total, 0 eligible, 0 excluded",
                "| single | n/a |",
                "| ordinary | single | 2 | 0 | 0/2 | 20 | 10 | 2.0 | 1.00 |"):
            self.assertIn(line, text.splitlines())
        for absent in ("| paired |", "### Paired", "/0 |"):
            self.assertNotIn(absent, text)


if __name__ == "__main__":
    unittest.main()
