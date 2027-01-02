import json
import unittest

from build import load_catalog, render, validate


class LeaderboardTests(unittest.TestCase):
    def setUp(self):
        self.data = load_catalog()
        self.board = self.data["boards"][0]

    def test_roundtrip(self):
        self.board["title"] = "</script> & test"
        html = render(self.data)
        payload = html.split('id="data">', 1)[1].split('</script>', 1)[0]
        self.assertEqual(json.loads(payload), self.data)

    def test_duplicate_group(self):
        self.data["boards"].append(self.board)
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_overnight_protocol(self):
        boards = {b["id"]: b for b in self.data["boards"]}
        full = boards["overnight-full"]
        self.assertEqual(full["protocol"], "Text2KGBench")
        self.assertEqual(len(full["rows"]), 23)
        prototype, = (r for r in full["rows"] if r["model"] == "OntoLab 8B (archived prototype)")
        self.assertEqual((prototype["WebNLG"], prototype["TekGen"], prototype["score"]),
                         (60.99, 45.24, 53.11))
        for name in ("overnight-full", "overnight-pilot"):
            self.assertNotIn("OntoLab KG Extractor v1.0", [r["model"] for r in boards[name]["rows"]])
        self.assertEqual(len(boards["overnight-pilot"]["rows"]), 31)
        self.assertTrue(boards["overnight-format"]["unranked"])
        html = render(self.data)
        self.assertIn(prototype["model"], html.split('id="data">', 1)[0])
        full["rows"][0]["score"] = 0
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            validate(self.data)

    def test_local_boards_do_not_require_a_literature_url(self):
        from discover import feeds
        literature = [b for b in self.data["boards"] if not b.get("evaluation")]
        self.assertEqual(list(feeds(literature)), list(feeds(self.data["boards"])))

    def test_duplicate_run(self):
        self.board["rows"].append(self.board["rows"][0])
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_invalid_metric(self):
        for value in (True, -1, 101, float("nan")):
            self.board["rows"][0]["score"] = value
            with self.assertRaises(ValueError):
                validate(self.data)

    def test_unsafe_link(self):
        self.board["rows"][0]["url"] = "file:///example"
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_publication(self):
        html = render(self.data)
        self.assertEqual(html.count('<td class="points">'), sum(len(b["rows"]) for b in self.data["boards"]))
        self.assertIn('Source register', html)
        self.assertIn('What earns a match?', html)
        self.assertNotIn('__REPORT__', html)
        self.assertNotIn('__REPORT_CSS__', html)
