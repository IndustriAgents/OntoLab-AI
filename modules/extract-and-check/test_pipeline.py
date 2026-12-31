"""Offline tests for the rules of the full command. No model is loaded and all passages are fictional."""
import unittest

from pipeline import CHECK, SAMPLE, collect, decide
from questions import check_chat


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

    def test_scripts_exist(self):
        self.assertTrue(SAMPLE.is_file() and CHECK.is_file())


if __name__ == '__main__':
    unittest.main()
