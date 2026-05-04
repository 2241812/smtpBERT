import os
import tempfile
import unittest

from src.models.evaluation import create_or_load_fixed_eval_indices


class EvaluationSplitTest(unittest.TestCase):
    def test_fixed_eval_indices_are_deterministic(self):
        labels = [0, 1, 2, 3] * 40
        with tempfile.TemporaryDirectory() as temp_dir:
            output = os.path.join(temp_dir, "fixed_eval_indices.json")
            first = create_or_load_fixed_eval_indices(labels=labels, output_path=output, max_samples=40, seed=42)
            second = create_or_load_fixed_eval_indices(labels=labels, output_path=output, max_samples=40, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 40)


if __name__ == "__main__":
    unittest.main()
