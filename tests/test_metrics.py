"""Сверка таблицы с условием и независимая проверка формул."""

import unittest
from fractions import Fraction

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from metrics import ConfusionCounts, confusion_counts, exact_metrics, load_predictions


class MetricsTests(unittest.TestCase):
    def test_source_table_transcription(self):
        rows = load_predictions()
        self.assertEqual([r["client_id"] for r in rows], [1, 2, 3, 4, 5])
        self.assertEqual([r["y_true"] for r in rows], [1, 1, 0, 0, 0])
        self.assertEqual([r["y_pred"] for r in rows], [1, 1, 0, 1, 0])

    def test_original_confusion_matrix(self):
        self.assertEqual(
            confusion_counts([1, 1, 0, 0, 0], [1, 1, 0, 1, 0]),
            ConfusionCounts(tp=2, fp=1, tn=2, fn=0),
        )

    def test_exact_answers(self):
        self.assertEqual(
            exact_metrics(ConfusionCounts(2, 1, 2, 0)),
            {"accuracy": Fraction(4, 5), "precision": Fraction(2, 3),
             "recall": Fraction(1), "f1": Fraction(4, 5)},
        )

    def test_independent_library_comparison(self):
        examples = [
            ([1, 1, 0, 0, 0], [1, 1, 0, 1, 0]),
            ([1, 0, 1, 0, 0, 1], [0, 1, 1, 0, 0, 1]),
            ([0, 1, 0, 1], [0, 1, 0, 1]),
        ]
        for actual, predicted in examples:
            with self.subTest(actual=actual):
                result = exact_metrics(confusion_counts(actual, predicted))
                for key, func in (
                    ("accuracy", accuracy_score), ("precision", precision_score),
                    ("recall", recall_score), ("f1", f1_score),
                ):
                    self.assertAlmostEqual(float(result[key]), func(actual, predicted))

    def test_precision_and_recall_not_interchanged(self):
        result = exact_metrics(confusion_counts([1, 1, 1, 0], [1, 0, 0, 0]))
        self.assertEqual(result["precision"], Fraction(1))
        self.assertEqual(result["recall"], Fraction(1, 3))
        self.assertEqual(result["f1"], Fraction(1, 2))

    def test_all_wrong(self):
        result = exact_metrics(confusion_counts([1, 0], [0, 1]))
        self.assertTrue(all(value == 0 for value in result.values()))

    def test_no_predicted_positives(self):
        result = exact_metrics(confusion_counts([1, 0], [0, 0]))
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["f1"], 0)

    def test_no_positive_class(self):
        result = exact_metrics(confusion_counts([0, 0], [0, 0]))
        self.assertEqual(result["accuracy"], 1)
        for name in ("precision", "recall", "f1"):
            self.assertIsNone(result[name])

    def test_invalid_labels_and_dimensions(self):
        for actual, predicted in [([], []), ([1], []), ([2], [1]), ([1], ["1"])]:
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaises(ValueError):
                    confusion_counts(actual, predicted)

    def test_invalid_confusion_counts(self):
        for counts in [ConfusionCounts(-1, 1, 1, 0), ConfusionCounts(0, 0, 0, 0),
                       ConfusionCounts(1.5, 1, 1, 0)]:
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    exact_metrics(counts)


if __name__ == "__main__":
    unittest.main()
