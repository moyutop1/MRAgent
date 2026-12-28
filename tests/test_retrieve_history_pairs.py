import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from utility import retrieve_history_pairs as hp


class HistoryPairTest(unittest.TestCase):
    def test_losses(self):
        value = torch.tensor([-.1, .4, -.3], requires_grad=True)
        loss = hp.margin_loss(value, torch.tensor([True, True, False]))
        self.assertAlmostEqual(loss.item(), .06)
        loss.backward()
        self.assertLess(value.grad[0], 0)
        self.assertEqual(value.grad[1:].abs().sum(), 0)
        self.assertEqual(hp.margin_loss(value, torch.zeros(3, dtype=torch.bool)), 0)
        target = torch.tensor([.8, -.1, .8, .7])
        self.assertAlmostEqual(hp.difference_loss(target + .1, target).item(), 0)
        pred = torch.tensor([.8, .5, .8, -.1], requires_grad=True)
        hp.difference_loss(pred, target).backward()
        self.assertGreater(pred.grad[1], 0)
        self.assertLess(pred.grad[3], 0)

    def test_review_and_rotation(self):
        rows, pairs = [], []
        for op in ("RETRIEVE_EXPAND", "RETRIEVE_CONTENT"):
            for q, after in enumerate([.8, -.2, -.1]):
                ids = []
                for t, d in enumerate([.75, after]):
                    gid = f"conv-30/{op}/{q}/{t}"
                    ids.append(gid + "/0")
                    rows.append(dict(group_id=gid, option=0, sample_id="conv-30",
                                     operation=op, question_id=q, seq=t+2, round=t,
                                     judgment=dict(delta_utility=d),
                                     inputs=dict(question=str(q), candidate={"cue": "X"},
                                                 visible_evidence=["item"] if t else [],
                                                 explored_paths=[])))
                pairs.append(ids)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.json"
            def load():
                raw = json.dumps(dict(source_sha256="data", pairs=pairs,
                                      history_critical=[pairs[0][1]])).encode()
                path.write_bytes(raw)
                with patch.object(hp, "INDEX_SHA", hashlib.sha256(raw).hexdigest()):
                    return hp.load_index(path, rows, "data")
            _, pools = load()
            a, counts = hp.pair_epoch(pools, 7, 1)
            b, _ = hp.pair_epoch(pools, 7, 2)
            self.assertEqual(a, hp.pair_epoch(pools, 7, 1)[0])
            self.assertEqual(len(set(a)), 4)
            self.assertEqual(len(set(a + b)), 6)
            self.assertTrue(all(x["sampled"] == 1 for x in counts.values()))
            with self.assertRaises(ValueError):
                hp.load_index(path, rows, "data")
            rows[1]["inputs"]["candidate"] = {"cue": "Y"}
            with self.assertRaises(ValueError):
                load()
            rows[1]["sample_id"] = "conv-47"
            with self.assertRaises(ValueError):
                load()

    def test_gating(self):
        ops = ["E", "C"]
        stats = {op: {"regret_3_to_1": .06} for op in ops}
        stats["overall"] = {"mae": .2}
        for state in ("initial", "history"):
            for op in ops:
                stats[f"{state}_{op}"] = dict(critical_recall=.95, positive_retention=.95,
                                              regret_3_to_1=.07, admit_all_regret=.08)
        passing = hp.selection_key(stats, ops)
        self.assertFalse(passing[0])
        stats["history_E"]["critical_recall"] = None
        stats["E"]["regret_3_to_1"] = .01
        self.assertLess(passing, hp.selection_key(stats, ops))


if __name__ == "__main__":
    unittest.main()
