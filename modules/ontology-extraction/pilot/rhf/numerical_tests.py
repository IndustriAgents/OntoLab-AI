"""Optional local tests with the RHF dependencies. No downloads or private inputs."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from audit import Screen
from data import DEV, generate, write
from fit import RANK, export, load_adapter
from metrics import calibrate, evaluate, paired
from task import gold, nodes


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(generate(DEV,10,978))

    def test_roundtrip(self):
        for arch in ['llama','qwen3']:
            meta = dict(arch=arch,layer=2)
            a,b = torch.randn(RANK,16), torch.randn(4,RANK)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'test.gguf'
                export(path,meta,a,b)
                x,y = load_adapter(path,meta)
                self.assertTrue(torch.equal(x,a))
                self.assertTrue(torch.equal(y,b))

    def test_detect_duplicate(self):
        scan = Screen(self.rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.jsonl'
            write(path,[dict(text=self.rows[0]['text'].upper())])
            with self.assertRaises(ValueError):
                scan.scan(path)

    def test_calibration_and_score(self):
        scores = []
        for row in self.rows:
            matrix = []
            for stage,options in nodes(row['text']):
                v = np.zeros(7)
                for col,key in options.items():
                    v[col] = 3. if any(k[:len(key)]==key for k in gold(row)) else 1.
                matrix.append(v)
            scores.append(np.stack(matrix))
        cuts = calibrate(self.rows,scores)
        summary,predictions = evaluate(self.rows,scores,cuts)
        self.assertEqual((summary['f1'],summary['macro'],summary['tp']), (1.,1.,64))
        self.assertEqual(summary['correct_empty'],4)
        self.assertEqual(paired(summary,summary)['ci95'],[0.,0.])
        self.assertEqual(len(predictions),len(self.rows))
        summary,_ = evaluate(self.rows,scores,dict(R=10,H=0,F=0))
        self.assertEqual((summary['tp'],summary['fn']),(0,64))
        self.assertGreater(summary['local']['F']['tp'],0)


if __name__ == '__main__':
    unittest.main()
