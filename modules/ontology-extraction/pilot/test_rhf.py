"""Standard-library checks for the separate synthetic RHF experiment."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).with_name('rhf')))
try:
    from data import DEV, check, generate, mentions, swap
    from natural import multiword
    from task import decode, gold, nodes, render
finally:
    sys.path.pop(0)


class RHFTest(unittest.TestCase):
    def setUp(self):
        self.rows = list(generate(DEV, 10, 978))

    def test_examples_are_reproducible_and_grounded(self):
        check(self.rows)
        self.assertEqual(self.rows, list(generate(DEV, 10, 978)))
        self.assertEqual(sum(len(x['facts']) for x in self.rows), 64)
        self.assertEqual(sum(not x['facts'] for x in self.rows), 4)

    def test_duplicate_and_unknown_rejected(self):
        with self.assertRaises(ValueError):
            check([self.rows[0]]*2)
        with self.assertRaises(ValueError):
            check([dict(self.rows[0],facts=[['Alien',0,'Entity']])])

    def test_proposals_are_in_text_order(self):
        self.assertEqual(mentions('The lens Velmir met Garson. Then Garson met Tilven.'),
                         ['Velmir','Garson','Tilven'])

    def test_swap_changes_property_and_preserves_surfaces(self):
        x = self.rows[1]
        self.assertEqual(swap(swap(x)), x)
        self.assertEqual(gold(swap(x)), {(1-p,s,o) for p,s,o in gold(x)})
        self.assertNotEqual(render(x['text'], x['schema']),render(x['text'],swap(x)['schema']))

    def test_all_directed_queries_and_no_self_loops(self):
        for x in self.rows:
            groups = list(nodes(x['text']))
            n = len(mentions(x['text']))
            _, questions = render(x['text'], x['schema'])
            self.assertEqual(len(questions),len(groups))
            facts = [key for stage,options in groups if stage=='F' for key in options.values()]
            self.assertEqual(len(facts),2*n*(n-1))
            self.assertEqual(len(facts),len(set(facts)))
            self.assertFalse(any(s==o for p,s,o in facts))

    def test_oracle_and_each_dropped_gate(self):
        for x in self.rows:
            for dropped in ['R','H','F',None]:
                vectors = []
                for stage,options in nodes(x['text']):
                    scores = [-1.]*7
                    for col,key in options.items():
                        if stage != dropped and any(k[:len(key)]==key for k in gold(x)):
                            scores[col] = 1.
                    vectors.append(scores)
                self.assertEqual(decode(x['text'],vectors,dict.fromkeys('RHF',0)),
                                 set() if dropped else gold(x))

    def test_multiword_preserves_unreachable_gold(self):
        text = 'The sample came from Luden Lake in Velmir.'
        x = dict(text=text, facts=[['Luden Lake',0,'Velmir'],['sample',1,'Velmir']])
        item, aliases = multiword(x)
        self.assertEqual(set(aliases.values()), {'Luden Lake','Velmir'})
        self.assertEqual(item['facts'][1][0],'sample')
        self.assertNotIn('sample',mentions(item['text']))
        self.assertEqual(multiword(dict(x,facts=[]))[0]['text'],item['text'])


if __name__ == '__main__':
    unittest.main()
