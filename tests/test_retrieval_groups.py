import unittest

from utility.retrieval_groups import (
    greedy_retrieval_stages,
    oversample_nonterminal_groups,
    stratified_question_splits,
    top_scored_indices,
)


class GreedyRetrievalStagesTest(unittest.TestCase):
    def test_keeps_top_scored_negatives_with_stable_ties(self):
        selected = top_scored_indices(
            [1, 2, 3, 4], [0.0, 0.4, 0.9, 0.9, 0.2], limit=2
        )

        self.assertEqual(selected, [2, 3])

    def test_zero_negative_limit_keeps_every_index(self):
        self.assertEqual(
            top_scored_indices([3, 1], [0.0, 0.1, 0.2, 0.3], limit=0),
            [3, 1],
        )

    def test_oversamples_only_positive_bearing_groups(self):
        nonterminal = [{"label": 1}, {"label": 0}]
        terminal = [{"label": 0}, {"label": 0}]

        expanded = oversample_nonterminal_groups(
            [nonterminal, terminal], repeat=2
        )

        self.assertEqual(expanded, [nonterminal, nonterminal, terminal])

    def test_nonterminal_repeat_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            oversample_nonterminal_groups([], repeat=0)

    def test_stratified_split_is_near_70_15_15_and_deterministic(self):
        strata = {
            ("conv-26", "1"): list(range(32)),
            ("conv-41", "1"): list(range(32, 63)),
        }

        first = stratified_question_splits(strata, seed=7)
        second = stratified_question_splits(strata, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 63)
        self.assertEqual(
            {split: list(first.values()).count(split) for split in set(first.values())},
            {"train": 44, "validation": 10, "test": 9},
        )
        for indices in strata.values():
            self.assertEqual(
                {first[index] for index in indices},
                {"train", "validation", "test"},
            )

    def test_stratified_split_rejects_too_small_stratum(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            stratified_question_splits({("conv", "category"): [0, 1]}, seed=7)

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
