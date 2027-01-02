import json
import unittest

from discover import ingest


class DiscoveryTests(unittest.TestCase):
    def test_paper_identity(self):
        queue = {}
        title = 'Ontology-guided knowledge graph construction'
        ingest(queue, 'Crossref', json.dumps({'message': {'items': [
            {'DOI': '10.1234/One', 'title': [title]},
            {'DOI': '10.1234/Two', 'title': ['Political ontology of soil extractivism']}]}}), 'first')
        ingest(queue, 'OpenAlex', json.dumps({'results': [
            {'doi': 'https://doi.org/10.1234/one', 'title': title,
             'publication_date': '2026-01-01'}]}), 'second')
        self.assertEqual(list(queue), ['https://doi.org/10.1234/one'])
        self.assertEqual(next(iter(queue.values()))['seen'], 'first')

    def test_repository_updates(self):
        queue = {}
        for date, seen in [('v1', 'first'), ('v1', 'repeat'), ('v2', 'next')]:
            ingest(queue, 'GitHub', json.dumps({'items': [
                {'full_name': 'example/project', 'html_url': 'https://github.com/example/project',
                 'pushed_at': date}]}), seen)
            self.assertEqual(len(queue), 1)
            self.assertEqual(next(iter(queue.values()))['seen'], 'next' if date == 'v2' else 'first')

    def test_arxiv(self):
        queue = {}
        ingest(queue, 'arXiv', b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
          <id>http://arxiv.org/abs/1234.56789v2</id><title>Open Information Extraction</title>
          <updated>2026-01-01</updated></entry></feed>""", 'now')
        self.assertIn('https://arxiv.org/abs/1234.56789v2', queue)
