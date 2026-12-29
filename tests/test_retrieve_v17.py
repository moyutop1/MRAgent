import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import torch

from utility import train_retrieve_v1 as tr
from utility.retrieve_v17 import HEADS, restore_content_paths
from utility.run_retrieve_v17 import package


def examples():
    rows = []
    for op in tr.OPS:
        for h in (0, 1):
            for i, gold in enumerate((.7, .1, -.2)):
                candidate = (dict(cue="Ada", tag=f"Book {i}") if op == tr.OPS[0]
                             else dict(content=f"Book {i}", time="2023-01-01"))
                rows.append(dict(sample_id="conv-30", question_id=1, round=h, seq=h+1,
                                 operation=op, group_id=f"{op}-{h}", option=i,
                                 inputs=dict(question="Which book?", candidate=candidate,
                                             visible_evidence=[dict(content="Library", time="2022-01-01")]*h,
                                             explored_paths=[]),
                                 judgment=dict(delta_utility=gold, scores=dict.fromkeys(tr.FACTOR_NAMES, .5),
                                               action=tr.ACTIONS[tr.OPS.index(op)] if gold > 0 else "SKIP",
                                               relation_state=("direct", "partial", "off_target")[i])))
    old = copy.deepcopy(rows)
    for r in old:
        if r["operation"] == tr.OPS[1] and r["round"]:
            r["inputs"]["explored_paths"] = [["Ada", "Past topic"]]
            r["inputs"]["candidate"]["source"] = "hidden source"
            r["judgment"]["delta_utility"] = -1.
    return rows, old


def data():
    rows, old = examples()
    restore_content_paths(rows, old)
    rec, vocab = tr.prepare(rows, rewrite_only=True, content_paths=True)
    return tr.dataset(rec, torch.nn.functional.normalize(torch.randn(len(vocab), 12)))


class RetrieveV17Test(unittest.TestCase):
    def test_history_join_and_binding(self):
        rows, old = examples()
        self.assertEqual(restore_content_paths(rows, old), {"fit": 3})
        self.assertEqual(rows[-1]["judgment"]["delta_utility"], -.2)
        rec, vocab = tr.prepare(rows, rewrite_only=True, content_paths=True)
        self.assertNotIn("hidden source", vocab)
        self.assertEqual(rec[-1]["state_item_ids"], [0, 1, 1])
        self.assertEqual([vocab[i] for i in rec[-1]["state_indices"]], ["Library", "Ada", "Past topic"])
        with self.assertRaises(ValueError):
            tr.prepare(rows, rewrite_only=True)
        for key in ("seq", "round", "question_id", "option"):
            rows, old = examples()
            old[-1][key] += 1
            with self.assertRaisesRegex(ValueError, "mismatch"):
                restore_content_paths(rows, old)

    def test_direct_gradients_and_no_label_inputs(self):
        batch = next(iter(tr.batches(data(), 12)))
        for arm, mode in HEADS.items():
            torch.manual_seed(7)
            model = tr.LifecycleUtilityModel(input_dim=22, hidden_dim=12, num_heads=3,
                                              structural_dim=8, comparison="field", relation_state_count=6,
                                              cue_relation_state_count=None, utility_inputs=mode).eval()
            self.assertEqual(model.utility_head.in_features, dict(A=19, B=25, C=13)[arm])
            pred = tr.forward_batch(model, batch)
            if arm == "A":
                reference = pred
            for name in ("factor_scores", "relation_logits"):
                torch.testing.assert_close(pred[name], reference[name])
            changed = dict(batch, relation_state_target=None, factor_targets=None, delta_target=None, label=None)
            torch.testing.assert_close(pred["delta_utility"], tr.forward_batch(model, changed)["delta_utility"])
            pred["delta_utility"].sum().backward()
            self.assertGreater(model.factor_head.weight.grad.abs().sum(), 0)
            if arm == "A":
                self.assertIsNone(model.relation_head.weight.grad)
            else:
                self.assertGreater(model.relation_head.weight.grad.abs().sum(), 0)
            if arm == "C":
                features = torch.cat((pred["factor_scores"], pred["relation_logits"].softmax(-1)), dim=1)
                torch.testing.assert_close(model.utility_head(features).squeeze(-1), pred["utility_logit"])

    def test_training_and_zip(self):
        ds = data()
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "conv-47_seed7"
            for arm, mode in HEADS.items():
                folder = root / arm
                folder.mkdir(parents=True)
                args = SimpleNamespace(seed=7, epochs=2, batch_size=12, output=folder, lr=1e-4,
                                       hidden_dim=12, heads=3, arm="rewrite", v17=arm, holdout="conv-47")
                with patch.object(tr, "epoch_groups", return_value=([0, 3, 6, 9], {"fit_rows": 12})):
                    tr.fit(ds, ds, args, "cpu", review=(set(), {}))
                checkpoint = torch.load(folder/"model.best_internal.pt", map_location="cpu", weights_only=True)
                model = tr.LifecycleUtilityModel(**checkpoint["config"])
                model.load_state_dict(checkpoint["model_state_dict"])
                self.assertEqual(model.utility_inputs, mode)
                stats, rows = tr.evaluate(model, ds, 12, "cpu", use_v17=True)
                self.assertEqual(stats["overall"], json.loads((folder/"validation_metrics.json").read_text())["overall"])
                self.assertAlmostEqual(sum(rows[0]["relation_probabilities"].values()), 1., places=5)
                self.assertEqual(len((folder/"epoch_predictions.jsonl").read_text().splitlines()), 24)
                tr.dump(folder/"run.json", dict(v17=dict(utility_inputs=mode, history_sha256="h"),
                                                options=dict(seed=7, epochs=2), data_sha256="d",
                                                snapshot="bge", review={}))
                (folder/"train.log").touch()
            with zipfile.ZipFile(package(root, 7, 2)) as z:
                self.assertIsNone(z.testzip())
                self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
                rows = list(csv.DictReader(z.read("epoch_comparison.csv").decode("utf-8-sig").splitlines()))
                self.assertEqual(len(rows), 3 * 2 * 6)
                self.assertEqual(sum(r["selected"] == "True" for r in rows), 3 * 6)
