"""Offline tests for the rules of the full command. No model is loaded and all passages are fictional."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pipeline
from pipeline import CHECK, SAMPLE, collect, decide
from questions import check_chat, load, save


class Pipeline(unittest.TestCase):
    PASSAGE = {'id': 'a', 'text': 'Orvex built pump T4 in Brenko.', 'schema': {
        'p1': {'definition': 'was built by', 'domain': 'Pump', 'range': 'Company'}}}

    def collected(self, *answers):
        rows = [{'facts': [{'s': s, 'p': 'p1', 'o': o} for s, o in answer]} for answer in answers]
        return collect([self.PASSAGE], [{'id': 'a', 'greedy': rows[0], 'samples': rows[1:]}])

    def test_votes_count_answers_and_ignore_case(self):
        cases, items = self.collected([('pump T4', 'Orvex'), ('Pump T4', 'orvex')], [('Pump T4', 'Orvex')], [],
                                      [('pump T4', 'Brenko')])
        self.assertEqual([(i['value'], i['votes']) for i in items], [('Orvex', 2), ('Brenko', 1)])
        self.assertEqual(cases[0]['schema'], self.PASSAGE['schema']['p1'])
        self.assertIn('support "Orvex" as the object', check_chat(cases[0], items[0]['value'])[1]['content'])

    def test_rules_need_four_answers(self):
        with self.assertRaises(ValueError):
            self.collected([], [])

    def test_rules(self):
        once = self.collected([('pump T4', 'Orvex')], [], [], [])
        always = self.collected(*[[('pump T4', 'Orvex')]] * 4)

        def kept(found, rule, *scores):
            return bool(decide(*found, [[{'id': 'f00000', 'score': score}] for score in scores], rule))

        self.assertTrue(kept(once, 'main', -.75))
        self.assertFalse(kept(once, 'main', -.76))
        self.assertTrue(kept(always, 'main', -1.5))
        self.assertFalse(kept(always, 'main', -1.51))
        self.assertFalse(kept(once, 'strict', 3.49))
        self.assertTrue(kept(once, 'strict', 3.5))
        self.assertTrue(kept(always, 'strict', .5))
        self.assertTrue(kept(once, 'main', -2.75, 1.25))

    def test_repeated_facts_are_joined(self):
        cases, items = self.collected([('pump T4', 'Orvex')], [('the pump T4', 'Orvex')], [], [('T9', 'Orvex')])
        checked = [{'id': item['id'], 'score': score} for item, score in zip(items, (1., 3., 2.))]
        self.assertEqual([fact['s'] for fact in decide(cases, items, [checked])['a']], ['the pump T4', 'T9'])

    def test_unusable_scores_are_rejected(self):
        found = self.collected([('pump T4', 'Orvex')], [], [], [])
        for score in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                decide(*found, [[{'id': 'f00000', 'score': score}]])

    def whole_command(self, facts, error=None):
        """Run main() with stand-ins that write the files the two model scripts would write."""
        calls = []

        def stand_in(script, *args):
            self.assertTrue(script.is_file())
            calls.append((script, args))
            if script == SAMPLE:
                self.assertEqual(args[-2:], ('--n', 3))
                self.assertEqual([set(row) for row in load(args[1])], [{'id', 'text', 'schema'}])
                answer = {'facts': facts, 'error': error}
                save(args[2], [{'id': 'a', 'greedy': answer, 'samples': [answer] * 3}])
            else:
                save(args[4], [{'id': item['id'], 'score': 2. if item['value'] == 'Orvex' else -9.}
                               for item in load(args[3])])

        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / 'passages.jsonl', Path(folder) / 'new'
            save(source, [{**self.PASSAGE, 'facts': [{'s': 'secret', 'p': 'p1', 'o': 'label'}]}])
            argv = ['pipeline.py', 'E', 'C', str(source), str(out), '--extractor-adapter', 'x', '--checker-adapter', 'y', 'z']
            with mock.patch('sys.argv', argv), mock.patch.object(pipeline, 'run', stand_in), \
                    contextlib.redirect_stdout(io.StringIO()):
                pipeline.main()
            return calls, load(out / 'facts.jsonl')

    def test_whole_command(self):
        fact = {'s': 'pump T4', 'p': 'p1', 'o': 'Orvex'}
        calls, result = self.whole_command([fact, {**fact, 'o': 'Brenko'}])
        self.assertEqual(result, [{'id': 'a', 'facts': [{**fact, 'votes': 4, 'score': 2.}]}])
        self.assertEqual([(script, args[-1]) for script, args in calls[1:]], [(CHECK, 'y'), (CHECK, 'z')])

    def test_no_facts_and_no_valid_answers(self):
        calls, result = self.whole_command([])
        self.assertEqual((len(calls), result), (1, [{'id': 'a', 'facts': []}]))
        with self.assertRaises(SystemExit):
            self.whole_command([], 'reply cut off')


if __name__ == '__main__':
    unittest.main()
