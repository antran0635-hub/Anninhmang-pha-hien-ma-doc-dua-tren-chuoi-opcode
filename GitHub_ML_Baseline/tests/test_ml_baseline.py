import unittest
import tempfile
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, save_npz
from src.ml_baseline import run

class TestBaseline(unittest.TestCase):
    def test_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ['train', 'validation', 'test']:
                y = np.array([0, 1] * 8)
                X = csr_matrix(np.column_stack([1-y, y]).astype(float))
                save_npz(root / f'X_{split}_ml.npz', X)
                np.save(root / f'y_{split}_ml.npy', y)
            result = run(root, root / 'result')
            self.assertEqual(result['f1'], 1.0)
            self.assertTrue((root / 'result/baseline_validation.csv').exists())

if __name__ == '__main__':
    unittest.main()
