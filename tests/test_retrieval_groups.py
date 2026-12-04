import unittest

from utility.retrieval_groups import greedy_retrieval_stages


class GreedyRetrievalStagesTest(unittest.TestCase):
    def test_keeps_all_remaining_positives_and_all_negatives(self):
        stages = list(greedy_retrieval_stages([2, 5], [1, 3, 4]))

        self.assertEqual(len(stages), 3)
        self.assertEqual(stages[0], {
            "stage": 0,
            "candidate_indices": [2, 5, 1, 3, 4],
            "positive_indices": frozenset({2, 5}),
            "selected_indices": (),
            "terminal": False,
        })
        self.assertEqual(stages[1], {
            "stage": 1,
            "candidate_indices": [5, 1, 3, 4],
            "positive_indices": frozenset({5}),
            "selected_indices": (2,),
            "terminal": False,
        })
        self.assertEqual(stages[2], {
            "stage": 2,
            "candidate_indices": [1, 3, 4],
            "positive_indices": frozenset(),
            "selected_indices": (2, 5),
            "terminal": True,
        })

    def test_no_gold_candidates_produces_one_terminal_group(self):
        stages = list(greedy_retrieval_stages([], [7, 8]))

        self.assertEqual(len(stages), 1)
        self.assertEqual(stages[0]["candidate_indices"], [7, 8])
        self.assertEqual(stages[0]["positive_indices"], frozenset())
        self.assertEqual(stages[0]["selected_indices"], ())
        self.assertTrue(stages[0]["terminal"])

    def test_no_negatives_does_not_create_an_empty_terminal_group(self):
        stages = list(greedy_retrieval_stages([0, 1], []))

        self.assertEqual(len(stages), 2)
        self.assertEqual(stages[0]["candidate_indices"], [0, 1])
        self.assertEqual(stages[1]["candidate_indices"], [1])
        self.assertFalse(any(stage["terminal"] for stage in stages))

    def test_rejects_overlapping_labels(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            list(greedy_retrieval_stages([1], [1, 2]))


if __name__ == "__main__":
    unittest.main()
