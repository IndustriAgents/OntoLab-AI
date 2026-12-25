"""Small offline checks for the real-passage preparation tool."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).with_name('science')))
try:
    from exclusions import normalized
    from prepare import passage
    from package import grounded, targets
    from schema import schema
finally:
    sys.path.pop(0)


class PassageTests(unittest.TestCase):
    def setUp(self):
        self.row=dict(id='fictional',schema=schema('irrigation'),
                      text='The Arvon trial compared two methods. Drip irrigation increased grain yield and water use efficiency.')

    def test_exact_unicode_offsets(self):
        self.row['text']='Évaluation. '+self.row['text']
        fact=grounded(self.row,[['Drip irrigation',2,'grain yield']])[0]
        self.assertEqual(fact['e'],'Drip irrigation increased grain yield and water use efficiency.')
        for name,value in [('subject',fact['s']),('object',fact['o']),('window',fact['e'])]:
            i,j=fact['offsets'][name]
            self.assertEqual(self.row['text'][i:j],value)

    def test_invalid_facts_are_not_empty(self):
        for v in [None,[['Drip irrigation',1,'irrigation']],
                  [['Drip irrigation',10,'grain yield']],[['drip irrigation',2,'grain yield']],
                  [['Drip irrigation',2,'Drip irrigation']]]:
            with self.assertRaises(ValueError):
                grounded(self.row,v)
        self.assertEqual(grounded(self.row,[]),[])

    def test_partial_words_and_distant_evidence_are_rejected(self):
        for text in ['Drip irrigation improved grain yields.',
                     'Drip irrigation was tested. Two beds were used. We observed grain yield.']:
            with self.assertRaises(ValueError):
                grounded(dict(self.row,text=text),[['Drip irrigation',2,'grain yield']])

    def test_aggregate_multiple_tails(self):
        row=self.row
        row['facts']=grounded(row,[['Drip irrigation',2,t] for t in
                                   ('water use efficiency','grain yield')])
        linked=list(targets(row))
        self.assertEqual(linked[0]['answer'],['p2'])
        self.assertEqual(sum(r['stage']=='H' for r in linked),len(row['schema']))
        self.assertEqual([r['answer'] for r in linked if r['stage']=='F'],
                         [['grain yield','water use efficiency']])

    def test_reserve_normalization(self):
        self.assertEqual(normalized('Field 23: Ä-Site!'),normalized('field 35 ä site'))

    def test_block_matches_source(self):
        text = ' '.join([self.row['text'].replace('methods. Drip','methods and drip')]*3)
        i,j = passage(text,'fixture')
        self.assertGreaterEqual(len(text[i:j].split()),42)
        self.assertTrue(text[i:j].endswith('.'))
        self.assertEqual((i,j),passage(text,'fixture'))


if __name__=='__main__':
    unittest.main()
