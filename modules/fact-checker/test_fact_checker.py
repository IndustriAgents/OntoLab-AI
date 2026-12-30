"""Offline tests. A stand-in replaces the model."""
import unittest
from pathlib import Path

from extract import check_answers, list_answers, parse
from groups import build
from matching import alike, same
from pipeline import SAMPLE, collect, decide
from questions import cases, check_chat, definition, list_chat, load
from score import evaluate

PASSAGES = load(Path(__file__).parent / 'examples/passages.jsonl')


class FactChecker(unittest.TestCase):
    def test_examples_are_consistent(self):
        for passage in PASSAGES:
            for fact in passage['facts']:
                self.assertIn(fact['p'], passage['schema'])
                self.assertIn(fact['s'], passage['text'])
                self.assertIn(fact['o'], passage['text'])

    def test_definition(self):
        prop = {'domain': 'WaterPump', 'definition': 'is made by.', 'range': 'Organization'}
        self.assertEqual(definition(prop), 'The subject water pump is made by the object organization.')
        full = {**prop, 'definition': 'The subject is made by the object.'}
        self.assertEqual(definition(full), full['definition'])

    def test_questions_never_hold_answers(self):
        public, answers = cases(PASSAGES)
        self.assertEqual([case['id'] for case in public], [answer['id'] for answer in answers])
        self.assertTrue(all('label' not in case for case in public))
        self.assertIn([], [answer['label'] for answer in answers])
        self.assertIn('"Velm glacier"', list_chat(public[0])[1]['content'] + list_chat(public[1])[1]['content'])

    def test_prompt_text_is_not_a_template(self):
        case = {'schema': {'domain': 'A', 'definition': 'has', 'range': 'B'}, 'subject': '{value}', 'text': '{subject}'}
        content = check_chat(case, 'x')[1]['content']
        self.assertIn('Passage:\n{subject}\n', content)
        self.assertIn('support "x" as the object for the subject "{value}"', content)

    def test_groups(self):
        value, question = build(PASSAGES, 'value'), build(PASSAGES, 'question')
        self.assertEqual(len(value), sum(len(passage['facts']) for passage in PASSAGES))
        self.assertEqual([group[:3] for group in value], [group[:3] for group in question])
        for group in value + question:
            self.assertEqual([label for *_, label in group], [1, 0, 0, 0])
        for group in value:
            self.assertFalse(any(same(group[0][1], wrong) for _, wrong, _ in group[1:]))
        for group in question:
            self.assertNotEqual(group[0][0]['property'], group[3][0]['property'])
        with self.assertRaises(ValueError):
            build(PASSAGES, 'other')

    def test_parse(self):
        self.assertEqual(parse('["a", "b"]'), ['a', 'b'])
        self.assertEqual(parse('["a", "b", "cut of'), ['a', 'b'])
        self.assertEqual(parse('nothing'), [])

    def test_list_check_and_score(self):
        public, answers = cases(PASSAGES)
        label = {answer['id']: answer['label'] for answer in answers}

        def lister(chats, tokens, begin):
            self.assertEqual(len(chats), len(public))
            return [begin + '", "'.join([*label[case['id']], 'not in the passage', case['subject'], 'the']) + '"]'
                    for case in public]

        items = list_answers(public, lister)
        self.assertNotIn('not in the passage', [item['value'] for item in items])
        self.assertFalse({(case['id'], case['subject']) for case in public} & {(i['id'], i['value']) for i in items})

        def checker(chats, batch, scores):
            self.assertTrue(scores)
            return [9. if item['value'] in label[item['id']] else -9. for item in items]

        result = evaluate(answers, check_answers(public, items, checker))
        self.assertEqual((result['precision'], result['recall'], result['f1']), (100, 100, 100))
        self.assertEqual(evaluate(answers, [])['f1'], 0)

    def test_cutoff_ignores_its_own_ontology(self):
        answers = [{'id': 'a', 'family': 'one', 'label': ['x']}, {'id': 'b', 'family': 'two', 'label': ['x']}]
        checked = [{'id': 'a', 'value': 'x', 'score': 2.}, {'id': 'a', 'value': 'y', 'score': 1.},
                   {'id': 'b', 'value': 'x', 'score': 8.}, {'id': 'b', 'value': 'y', 'score': 7.}]
        cutoffs = evaluate(answers, checked)['cutoffs']
        self.assertEqual(cutoffs, {'one': 7., 'two': 1.})
        with self.assertRaises(ValueError):
            evaluate(answers[:1], [])

    def test_alike(self):
        self.assertTrue(alike('the glacier', 'Glacier'))
        self.assertTrue(same('dry season', 'dry season flow') and alike('dry season', 'dry season flow'))
        self.assertFalse(alike('dry season flow', 'wet season flow'))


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

    def test_extractor_script_exists(self):
        self.assertTrue(SAMPLE.is_file())


if __name__ == '__main__':
    unittest.main()
