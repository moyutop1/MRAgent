import unittest

from utility.retrieval_metrics import (
    best_group_threshold,
    grouped_retrieval_metrics,
)


def row(group_id, label, probability):
    return {
        "operation": 1,
        "group_id": group_id,
        "label": label,
        "probability": probability,
    }


class GroupedRetrievalMetricsTest(unittest.TestCase):
    def test_scores_greedy_choices_and_terminal_stop(self):
        rows = [
            row("positive-correct", 1, 0.8),
            row("positive-correct", 0, 0.4),
            row("positive-wrong", 1, 0.6),
            row("positive-wrong", 0, 0.7),
            row("terminal", 0, 0.2),
            row("terminal", 0, 0.1),
        ]

        metrics = grouped_retrieval_metrics(rows, threshold=0.5)

        self.assertEqual(metrics["retrieval_top1_accuracy"], 0.5)
        self.assertEqual(metrics["retrieval_nonterminal_accuracy"], 0.5)
        self.assertEqual(metrics["retrieval_terminal_accuracy"], 1.0)
        self.assertEqual(metrics["retrieval_group_balanced_accuracy"], 0.75)
        self.assertAlmostEqual(metrics["retrieval_group_accuracy"], 2 / 3)

    def test_threshold_uses_terminal_and_nonterminal_groups(self):
        rows = [
            row("positive", 1, 0.8),
            row("positive", 0, 0.3),
            row("terminal", 0, 0.4),
            row("terminal", 0, 0.2),
        ]

        threshold = best_group_threshold(rows)
        metrics = grouped_retrieval_metrics(rows, threshold)

        self.assertGreater(threshold, 0.4)
        self.assertLessEqual(threshold, 0.8)
        self.assertEqual(metrics["retrieval_group_balanced_accuracy"], 1.0)

    def test_threshold_falls_back_without_terminal_groups(self):
        rows = [row("positive", 1, 0.8), row("positive", 0, 0.3)]

        self.assertIsNone(best_group_threshold(rows))


if __name__ == "__main__":
    unittest.main()
