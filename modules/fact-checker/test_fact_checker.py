"""Offline tests. A stand-in replaces the model."""
import hashlib
import json
import unittest
from pathlib import Path

from answers import check_answers, list_answers, parse
from groups import build
from matching import alike, same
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

    def test_prompt_wording_is_fixed(self):
        """Trained adapters expect these exact prompts. Change them only together with new training."""
        case = cases(PASSAGES)[0][0]
        wording = json.dumps([list_chat(case), check_chat(case, 'Norland')], ensure_ascii=False).encode()
        self.assertEqual(hashlib.sha256(wording).hexdigest(), '5cb2623c817e73f469b3a72961e67afe306949d10817d145ee759c09ad71f505')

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


if __name__ == '__main__':
    unittest.main()
