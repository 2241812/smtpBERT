import unittest

from src.models.quality_gates import compute_per_class_recall, evaluate_quality_gates


class QualityGatesTest(unittest.TestCase):
    def test_per_class_recall_and_gate(self):
        y_true = [0, 0, 1, 1, 2, 2, 3, 3]
        y_pred = [0, 1, 1, 1, 2, 0, 3, 0]
        recalls = compute_per_class_recall(y_true, y_pred)
        gates = evaluate_quality_gates(recalls, {1: 0.9, 2: 0.5, 3: 0.5})

        self.assertAlmostEqual(recalls[1], 1.0)
        self.assertAlmostEqual(recalls[2], 0.5)
        self.assertAlmostEqual(recalls[3], 0.5)
        self.assertTrue(gates["passed"])


if __name__ == "__main__":
    unittest.main()
