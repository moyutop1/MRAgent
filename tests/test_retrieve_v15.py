import unittest

import torch

from utility import retrieve_v15 as v15
from utility.train_retrieve_v1 import objective, OPS, RELATIONS


class RetrieveV15Tests(unittest.TestCase):
    def test_rank_does_not_cross_groups_and_uses_sign(self):
        scores = torch.tensor([.1, -.1, .2, -.4, -.3, -.2, .3, .2, .1], requires_grad=True)
        gold = torch.tensor([.1, .2, 0., -.1, -.2, -.3, .1, .2, .3])
        loss = v15.ordering_loss(scores, gold)
        loss.backward()
        self.assertTrue((scores.grad[:2] < 0).all())
        self.assertGreater(scores.grad[2], 0)
        self.assertEqual(scores.grad[3:].abs().sum(), 0)
        self.assertEqual(v15.ordering_loss(scores[3:], gold[3:]), 0)
        self.assertLess(v15.ordering_loss(gold, gold), loss)

    def test_expand_penalizes_only_top_false_admission_per_group(self):
        score = torch.tensor([.8, .3, .1, .9, .1, .3, -.1, -.2, 0.], requires_grad=True)
        gold = torch.tensor([.1, 0., -.2, -.1, -.2, 0., -.3, -.1, 0.])
        expand = torch.tensor([True]*3 + [False]*3 + [True]*3)
        loss = v15.expand_loss(score, gold, expand)
        loss.backward()
        self.assertGreater(score.grad[1], 0)
        self.assertEqual(torch.count_nonzero(score.grad), 1)
        self.assertEqual(v15.expand_loss(score, gold, ~torch.ones_like(expand)), 0)

    def test_relation_gradients(self):
        logits = torch.zeros(3, len(RELATIONS), requires_grad=True)
        pred = dict(utility_logit=torch.zeros(3), delta_utility=torch.zeros(3),
                    factor_scores=torch.zeros(3, 7), relation_logits=logits)
        batch = dict(label=torch.ones(3), delta_target=torch.ones(3),
                     factor_targets=torch.zeros(3, 7), operation=torch.zeros(3),
                     relation_state_target=torch.tensor([RELATIONS.index(k) for k in
                                                         ("direct", "partial", "bridge")]))
        objective(pred, batch).backward()
        self.assertTrue(torch.allclose(logits.grad.norm(dim=1), logits.grad[0].norm().expand(3)))
        logits.grad.zero_()
        objective(pred, batch, use_v15=True).backward()
        ratio = logits.grad.norm(dim=1) / logits.grad[0].norm()
        self.assertTrue(torch.allclose(ratio, torch.tensor([1., 1.5, 2.])))

    def test_diagnostics(self):
        rows = [dict(case_id=f"g/{n}", gold=g, pred=p, relation="partial", gold_relation=rel)
                for n, (g, p, rel) in enumerate([(.2, .1, "partial"), (-.2, .1, "off_target"),
                                                 (0., -.3, "unsupported")])]
        result = v15.diagnostics(rows, RELATIONS)
        self.assertEqual(result["rank_accuracy"], .75)
        self.assertEqual(result["false_admit_rate"], .5)
        self.assertEqual(result["relations"]["partial"]["predicted"], 3)
        self.assertIsNone(result["relations"]["bridge"]["recall"])
        with self.assertRaises(ValueError):
            v15.diagnostics(rows[:2], RELATIONS)

    def test_selection(self):
        def select(retention=.96, cost=.05, previous=()):
            m = dict(critical_recall=1., positive_retention=.99, regret_3_to_1=cost,
                     admit_all_regret=.07, mae=.25)
            stats = {key: m.copy() for key in ("overall", *OPS)}
            for state in ("initial", "history"):
                for op in OPS:
                    stats[state + "_" + op] = m.copy()
            stats["history_RETRIEVE_EXPAND"]["positive_retention"] = retention
            return v15.selection(stats, OPS, previous)
        fail = select(.60, .01)
        self.assertFalse(fail["passed"])
        self.assertFalse(select(None)["passed"])
        self.assertFalse(select(.99, .07)["passed"])
        self.assertLess(select(.89, .06)["key"], fail["key"])
        first = select(previous=[fail])
        self.assertLess(first["key"], fail["key"])
        second = select(cost=.06, previous=[fail, first])
        self.assertLess(second["key"], first["key"])
        self.assertLess(select(.85, previous=[first])["key"], select(.85, previous=[fail])["key"])
        third = select(previous=[fail, first, second])
        self.assertEqual(third["consecutive_passes"], 3)
        self.assertEqual(third["window_floor"], .95)


if __name__ == "__main__":
    unittest.main()
