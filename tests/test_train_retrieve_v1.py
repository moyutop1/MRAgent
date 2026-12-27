import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from utility.retrieve_positive_mix import epoch_groups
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
        self.assertAlmostEqual(report["positive_retention"], 1/3)
        self.assertAlmostEqual(report["regret_5_to_1"], 1.7/3)
        self.assertAlmostEqual(report["regret_10_to_1"], 3.2/3)
        self.assertIsNone(metrics(rows[-1:])["positive_retention"])

    def test_history_mix(self):
        # Synthetic triple histograms from the frozen fit pools. No local labels needed.
        records = []
        def add(op, history, counts):
            for positives, count in enumerate(counts):
                for _ in range(count):
                    gid = str(len(records)//3)
                    for j in range(3):
                        records.append(dict(sample_id="conv-26", operation=op,
                                            group_id=gid, case_id=f"{gid}/{j}",
                                            state_indices=[1] if history else [],
                                            delta_target=.1 if j < positives else 0.))

        add(0, False, (14, 618, 205, 19))
        add(1, False, (76, 741, 511, 76))
        add(0, True, (8, 29, 8, 3))
        add(1, True, (60, 63, 41, 10))
        control, control_mix = epoch_groups(records, 7, 1, control=True)
        self.assertEqual(control_mix["exposures"]["all_history"]["distinct_groups"], 222)
        self.assertLess(len(set(control)), len(control))
        add(0, True, (447, 58, 15, 3))
        add(1, True, (583, 134, 34, 11))
        positives = [r for r in records if r["state_indices"] and r["delta_target"] > 0]
        for r in positives[:209]:
            r["delta_target"] = .3
        starts, mix = epoch_groups(records, 7, 1)
        self.assertEqual(len(set(starts)), 1360)
        self.assertEqual(mix["fit_rows"], 4080)
        self.assertEqual(mix["exposures"]["all_history"]["positive"], 561)
        self.assertEqual(mix["exposures"]["all_history"]["critical"], 209)
        self.assertEqual(mix["exposures"]["all_history"]["n"], 1632)
        self.assertEqual(starts, epoch_groups(records, 7, 1)[0])
        self.assertNotEqual(starts, epoch_groups(records, 7, 2)[0])
        self.assertEqual([i for i in starts if not records[i]["state_indices"]],
                         [i for i in control if not records[i]["state_indices"]])
        for r in records[:3]:
            r["sample_id"] = "conv-47"
        with self.assertRaisesRegex(ValueError, "Bad fit group"):
            epoch_groups(records, 7, 1)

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
