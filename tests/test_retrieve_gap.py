import unittest

import torch

from utility import retrieve_gap as gap


class RetrieveGapTest(unittest.TestCase):
    def test_copy_control_cannot_pass_other_tasks(self):
        rows, roles = gap.probes()
        self.assertEqual(len(rows), 67)
        scores = [1] * len(rows)
        for i in roles["repeat"]:
            scores[i] = 0  # At zero the deployed rule skips.
        m = gap.observed_metrics(rows, roles, scores)
        self.assertEqual(m["exact"]["joint"], 17)
        self.assertEqual(m["same_state"]["joint"], 0)
        self.assertEqual(m["nonexact_switch"]["joint"], 0)
        self.assertEqual(m["nonexact_keep"]["joint"], 7)
        self.assertEqual(m["triple_correct"], 0)
        for role in ("distractor", "no_gain", "covered"):
            for i in roles[role]:
                scores[i] = -1
        m = gap.observed_metrics(rows, roles, scores)
        self.assertEqual(m["nonexact_switch"]["joint"], 2)
        self.assertEqual(m["triple_correct"], 12)
        self.assertEqual(m["partial"]["selected"], 7)

    def test_masks_and_forward(self):
        rows, roles = gap.probes()
        # Include a repeated candidate with the exact same embedding in state and query.
        rows = [rows[roles[k][0]] for k in ("gap", "repeat", "initial")]
        _, texts = gap.prepare(rows)
        emb = torch.ones(len(texts), 384) / 384**.5
        data = dict(gap.datasets(rows, texts, emb))
        full = data["full"].records[1]
        blank = data["blank_evidence"].records[1]
        for key in ("query_indices", "support_indices", "state_role_ids", "state_times", "state_item_ids"):
            self.assertEqual(blank[key], full[key])
        for mode in gap.VIEWS:
            rec = data[mode].records[1]
            roles = rec["state_role_ids"]
            for field in ("focus_visible", "question_visible"):
                value = rec["structural_features"][gap.tr.FEATURES.index(field)]
                self.assertAlmostEqual(value, float(mode in ("full", "evidence_only", "without_visible_vectors")),
                                       places=5)
            for i, role in zip(rec["state_indices"], roles, strict=True):
                masked = role == gap.tr.FIELD_ROLE_IDS["CONTENT"] and mode in (
                    "without_visible_vectors", "blank_evidence")
                self.assertEqual(i == len(texts), masked)
            self.assertEqual(gap.tr.FIELD_ROLE_IDS["TAG"] in roles, mode not in ("evidence_only", "no_state"))
            self.assertEqual(gap.tr.FIELD_ROLE_IDS["CONTENT"] in roles, mode not in ("paths_only", "no_state"))
        model = gap.tr.LifecycleUtilityModel(input_dim=394, hidden_dim=24, num_heads=6,
                                            comparison="field", structural_dim=8, relation_state_count=6,
                                            cue_relation_state_count=None).eval()
        outputs = gap.predict(model, data["no_state"], "cpu")
        self.assertAlmostEqual(outputs[0][0], outputs[1][0], places=5)

    def test_transition_discrimination(self):
        rows = [dict(judgment=dict(relation_state="redundant"))] * 6
        kinds = ["SELECT_SELECT", "SELECT_SKIP", "SKIP_SKIP"]
        m = gap.fit_metrics(rows, kinds, [1, 1, 1, -1, -1, -1])
        self.assertEqual(m["macro_joint"], 1)
        self.assertEqual(m["drop_auc"], 1)
        m = gap.fit_metrics(rows, kinds, [1, -1, 1, -1, 1, -1])
        self.assertEqual(m["drop_auc"], .5)
        self.assertEqual(m["macro_joint"], 1/3)


if __name__ == "__main__":
    unittest.main()
