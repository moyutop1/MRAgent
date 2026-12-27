import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from utility.train_retrieve_v1 import (
    FACTOR_NAMES, LifecycleUtilityModel, OPS, RELATIONS, batches, dataset,
    evaluate, fit, metrics, prepare,
)


def examples():
    rows = []
    for route, op in enumerate(OPS):
        for i in range(3):
            c = (dict(cue="Ada", tag=f"book {i}") if not route else
                 dict(cues=["Ada", "library"], tag="book", content=f"Reading {i}",
                      source="Ada: I read it.", time="2023-01-03"))
            delta = (0.8, 0.25, -0.14)[i] if not route else (-0.1, 0., -0.4)[i]
            rows.append(dict(sample_id="example", group_id=f"group-{route}", option=i,
                             operation=op, inputs=dict(
                                 question="Which book?", candidate=c,
                                 visible_evidence=["D3:1-1:" + "book " * 160] if route else [],
                                 explored_paths=[["Ada", "shelf"]] if route else []),
                             judgment=dict(scores=dict.fromkeys(FACTOR_NAMES, .5),
                                           delta_utility=delta,
                                           action="EXPAND" if delta > 0 else "SKIP",
                                           relation_state=RELATIONS[route * 3 + i],
                                           reason="secret judge reason")))
    return rows


class RetrieveTrainingTest(unittest.TestCase):
    def test_inputs_and_groups(self):
        rows = examples()
        records, texts = prepare(rows)
        self.assertNotIn("secret judge reason", texts)
        self.assertNotIn("D3:1-1", str(texts))
        self.assertEqual(records[0]["support_indices"], records[0]["context_indices"])
        self.assertEqual(len(records[-1]["context_indices"]), 2)
        self.assertEqual(records[-1]["state_item_ids"], [0, 0, 1, 1])
        changed = copy.deepcopy(rows)
        changed[0]["judgment"]["relation_state"] = "partial"
        self.assertEqual(prepare(changed)[1], texts)
        rows[0]["inputs"]["candidate"]["content"] = "Hidden descendant"
        with self.assertRaises(ValueError):
            prepare(rows)
        data = dataset(records, torch.randn(len(texts), 12))
        for b in batches(data, 3, 7):
            self.assertEqual(len(set(b["group_id"])), 1)

    def test_critical_cutoff(self):
        rows = [dict(gold=g, pred=p, relation="direct", gold_relation="direct")
                for g, p in [(.3, 0), (.15, .1), (-.2, .01)]]
        report = metrics(rows)
        self.assertEqual(report["critical_missed"], 1)
        self.assertEqual(report["false_skip"], 1)
        self.assertEqual(report["false_admit"], 1)

    def test_training_roundtrip(self):
        records, texts = prepare(examples())
        data = dataset(records, torch.nn.functional.normalize(torch.randn(len(texts), 12)))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(seed=7, epochs=1, batch_size=6, output=folder,
                                   lr=1e-4, hidden_dim=12, heads=3, holdout="example")
            fit(data, data, args, "cpu")
            ckpt = torch.load(folder/"model.best_internal.pt", map_location="cpu",
                              weights_only=True)
            model = LifecycleUtilityModel(**ckpt["config"])
            model.load_state_dict(ckpt["model_state_dict"])
            self.assertIsNone(model.cue_relation_state_count)
            stats, predictions = evaluate(model, data, 6, "cpu")
            self.assertEqual(len(predictions), 6)
            self.assertEqual(stats[OPS[0]]["n"], 3)
            self.assertEqual(stats[OPS[1]]["positives"], 0)
            self.assertEqual(stats["overall"], json.loads(
                (folder/"validation_metrics.json").read_text())["overall"])
            args.holdout = "none"
            fit(data, None, args, "cpu")
            self.assertTrue((folder/"model.final.pt").is_file())


if __name__ == "__main__":
    unittest.main()
