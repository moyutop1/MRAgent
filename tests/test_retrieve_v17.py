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
from utility.build_content_balance import observations
from utility.build_expand_balance import Graph, candidates
from utility.build_expand_positive import replay
from utility.retrieve_v17 import HEADS, restore_content_paths
from utility.run_retrieve_v17 import experiments, package, unified_experiments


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
    def test_unified_misses_both_operations_initial_and_history(self):
        batch = next(iter(tr.batches(data(), 12)))
        delta = torch.tensor([-.2, .05, .1, 0., -.04, -.2] * 2, requires_grad=True)

        def result(ratio):
            pred = dict(delta_utility=delta, utility_logit=torch.zeros(12),
                        factor_scores=torch.zeros(12, 7), relation_logits=torch.zeros(12, 6))
            loss = tr.objective(pred, batch, positive_expand=True, balanced_content=True,
                                miss_ratio=ratio, penalize_content=True)
            return loss.detach(), torch.autograd.grad(loss, delta)[0]

        base, grad = result(1)
        penalized, grad2 = result(2)
        expected = torch.zeros(12)
        expected[[0, 6]] = -1 / 12
        expected[3:5] = -tr.expand_weights(True)[0] / 12
        expected[9:11] = -tr.content_weights()[0] / 12
        torch.testing.assert_close(grad2 - grad, expected)
        self.assertGreater(penalized, base)
        with torch.no_grad():
            delta[[0, 4, 6, 10]] = 0.
        torch.testing.assert_close(result(1)[0], result(2)[0])

    def test_retrieve_warm_start_and_package(self):
        self._check_warm_start_and_package(False)

    def test_content_pairs_warm_start_and_package(self):
        self._check_warm_start_and_package(True)

    def test_content_pair_integrity_and_weighting(self):
        folder = tr.REWRITE_DATA.parent.parent / "content_pairs_v1"
        rows, kinds = tr.v110.load_pairs(folder, [])
        self.assertEqual(len(rows), 450)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            tr.v110.load_pairs(folder, [rows[-1]])
        plan = tr.v110.schedule(kinds, 7, 1, 76)
        self.assertEqual(plan, tr.v110.schedule(kinds, 7, 1, 76))
        self.assertNotEqual(plan, tr.v110.schedule(kinds, 7, 2, 76))
        self.assertEqual(sorted(i for ids, _ in plan for i in ids), list(range(450)))
        weights = dict.fromkeys(tr.v110.COUNTS, 0.)
        for ids, ws in plan:
            for i, j, w in zip(ids[::2], ids[1::2], ws, strict=True):
                self.assertEqual((i % 2, j), (0, i + 1))
                weights[kinds[i // 2]] += w
        for v in weights.values():
            self.assertAlmostEqual(v / len(plan), 1/3)

    def _check_warm_start_and_package(self, paired):
        ds = data()
        config = dict(input_dim=22, hidden_dim=12, num_heads=3, comparison="field", structural_dim=8,
                      relation_state_count=6, cue_relation_state_count=None)
        model = tr.LifecycleUtilityModel(**config)
        ck = dict(config=model.checkpoint_config(), model_state_dict=model.state_dict(),
                  features=tr.FEATURES, operations=tr.OPS, factors=tr.FACTOR_NAMES, relations=tr.RELATIONS,
                  snapshot=str(tr.SNAPSHOT), epoch=6, holdout="conv-47", arm="rewrite", v17="A",
                  review_sha256=tr.hp.INDEX_SHA, source_sha256=tr.REWRITE_SHA, history_sha256=tr.HISTORY_SHA)
        with TemporaryDirectory() as tmp, patch.dict(tr.v18.WRITE_CONFIG, config):
            src = Path(tmp) / "source.pt"
            for bad in [dict(holdout="none"), dict(snapshot="other"), dict(v18={}),
                        dict(operations=tr.OPS[::-1]), dict(v17="B")]:
                torch.save(dict(ck, **bad), src)
                with self.assertRaises(ValueError):
                    tr.load_retrieve(src)
            torch.save(ck, src)
            state, meta = tr.load_retrieve(src)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, state[key])
            root = Path(tmp) / "conv-47_seed7"
            for arm, (head, ratio) in unified_experiments(False, paired).items():
                folder = root / arm
                folder.mkdir(parents=True)
                info = dict(meta, arm=arm, mode="full", miss_scope="both", miss_ratio=ratio,
                            subquery_rows=87, subquery_sha256=tr.v18.SUBQUERY_SHA)
                args = SimpleNamespace(seed=7, epochs=1, batch_size=12, output=folder, lr=1e-4,
                                       hidden_dim=12, heads=3, arm="rewrite", v17=head, holdout="conv-47",
                                       positive_expand=True, miss_ratio=ratio, v19_retrieve=str(src),
                                       balanced_content=True)
                pairs = None
                if arm == "P1":
                    info["content_pairs"] = tr.v110.config()
                    rows, kinds = tr.v110.load_pairs(tr.REWRITE_DATA.parent.parent / "content_pairs_v1", [])
                    records, texts = tr.prepare(rows, rewrite_only=True, content_paths=True)
                    emb = torch.nn.functional.normalize(torch.randn(len(texts), 12))
                    pairs = (tr.dataset(records, emb), kinds)
                repeats = 12 if paired else 1
                with patch.object(tr, "epoch_groups", return_value=([0, 3, 6, 9]*repeats, {"fit_rows": 12*repeats})):
                    tr.fit(ds, ds, args, "cpu", review=(set(), {}), reference_dev=ds,
                           transfer=(state, info), content_pairs=pairs)
                out = torch.load(folder / "model.best_internal.pt", map_location="cpu", weights_only=True)
                self.assertEqual(out["v19"], info)
                self.assertNotIn("v18", out)
                # Simulate the production schedule count for the archive guard.
                history = folder / "history.jsonl"
                row = json.loads(history.read_text())
                row["training_mix"]["fit_rows"] = 4551
                history.write_text(json.dumps(row))
                tr.dump(folder / "run.json", dict(v19=info, options=dict(seed=7, epochs=1),
                        v17=dict(utility_inputs="latent_factors", history_sha256="h", miss_ratio=ratio),
                        reference_replay=dict(inputs_sha256=tr.v17.REFERENCE_SHA),
                        data_sha256="d", snapshot="bge", review={}))
                (folder / "train.log").touch()
            with zipfile.ZipFile(package(root, 7, 1, reference_replay=True, unified=True, content_pairs=paired)) as z:
                rows = list(csv.DictReader(z.read("epoch_comparison.csv").decode("utf-8-sig").splitlines()))
                self.assertEqual({r["arm"] for r in rows}, {"R1", "P1" if paired else "R2"})
                self.assertEqual(len(rows), 24)
                for r in rows:
                    self.assertEqual(r["miss_scope"], "both")
                    self.assertEqual(float(r["false_drop_rate"]), int(r["false_skip"]) / int(r["positives"]))
                self.assertFalse(any(name.endswith(".pt") for name in z.namelist()))

    def test_reference_join_keeps_pinned_targets_order_and_state(self):
        rows, old = examples()
        restore_content_paths(rows, old)
        inputs = copy.deepcopy(rows)
        for row in inputs:
            del row["judgment"]
        inputs[-1]["inputs"]["candidate"]["content"] = "Ada recommended Book 2."
        joined = tr.v17.replay_inputs(rows, list(reversed(inputs)))
        self.assertIs(joined[-1]["judgment"], rows[-1]["judgment"])
        self.assertEqual(joined[-1]["inputs"], inputs[-1]["inputs"])
        self.assertEqual(rows[-1]["inputs"]["candidate"]["content"], "Book 2")
        for change in (dict(judgment={}), dict(sample_id="conv-47"),
                       dict(inputs=dict(inputs[-1]["inputs"], explored_paths=[]))):
            with self.assertRaises(ValueError):
                tr.v17.replay_inputs(rows, inputs[:-1] + [dict(inputs[-1], **change)])
        inputs[-1]["inputs"]["visible_evidence"][0]["content"] = "different history"
        with self.assertRaisesRegex(ValueError, "triple"):
            tr.v17.replay_inputs(rows, inputs)

    def test_content_observation_and_supplement(self):
        graph = Graph({f"D1:1-{i}": dict(id=f"D1:1-{i}", origin="D1:1", text=f"part {i}",
                                         tag="Book", cues=["Ada"]) for i in (1, 2)})
        trace = dict(sample_id="conv-30", question_id=1, events=[
            dict(kind="round_start", round=1, seq=1, visible_messages=[
                dict(role="user", content=json.dumps(dict(key_sentences=["D1:1-1 part 1"])))]),
            dict(kind="event_by_tag", round=1, seq=2, cue="Ada", tag="Book", returned_content_ids=["D1:1-2"]),
            dict(kind="tool_result", round=1, seq=3, observation="D1:1-1 part 1\nD1:1-2 part 2")])
        item, = observations(trace, graph)
        self.assertEqual((item["mid"], item["ids"], item["prev"]), ("D1:1-2", ["D1:1-1"], []))
        rows, _ = examples()
        group = rows[9:]
        tr.v17.validate_supplement(group, rows[:9], content=True)
        with self.assertRaises(ValueError):
            tr.v17.validate_supplement(group, group, content=True)
        for bad in (dict(group[0]["inputs"]["candidate"], source="hidden"),
                    group[0]["inputs"]["visible_evidence"][0]):
            edited = copy.deepcopy(group)
            edited[0]["inputs"]["candidate"] = bad
            with self.assertRaises(ValueError):
                tr.v17.validate_supplement(edited, [], content=True)

    def test_reviewed_path_and_provenance(self):
        rows, _ = examples()
        group = rows[3:6]
        tr.v17.validate_supplement(group, rows[:3])
        with self.assertRaises(ValueError):
            tr.v17.validate_supplement(group, group)
        for key, value in (("sample_id", "conv-47"), ("round", 0)):
            with self.assertRaises(ValueError):
                tr.v17.validate_supplement([dict(r, **{key: value}) for r in group], [])
        graph = Graph({f"D1:{i}-1": dict(id=f"D1:{i}-1", origin=f"D1:{i}", text=f"text {i}",
                                         tag=f"Book {i}", cues=["Ada"]) for i in range(4)})
        initial = dict(key_sentences=["D1:3-1 earlier"], keys_candidates=[dict(key="Ada", tags=["Book 0"])])
        start = dict(seq=7, round=1, kind="round_start", visible_messages=[
            dict(role="user", content=json.dumps(initial))])
        trace = dict(sample_id="conv-30", question_id=1, category=2, question="Which?", events=[start])
        spec = dict(sample_id="conv-30", question_id=1, round=1, round_start=7,
                    observed_seq=None, cue="Ada", prior=[], visible=["D1:3-1"],
                    choices=[dict(tag=f"Book {i}", returns=[f"D1:{i}-1"],
                                  judgment=dict(r["judgment"], reason="review")) for i, r in enumerate(group)])
        def check():
            return replay("g", spec, trace, graph, {"D1:3": "2023-01-01"})
        result, audit = check()
        self.assertEqual(audit["role"], "shown_only")
        self.assertNotIn("text 0", json.dumps(result))
        self.assertNotIn("returns", json.dumps(result))
        trace["events"].append(dict(seq=9, round=2, kind="event_by_tag", cue="Ada",
                                    tag="Book 0", phase="navigation", returned_content_ids=["D1:0-1"]))
        self.assertEqual(check()[1]["role"], "shown_called_later")
        trace["events"][-1]["round"] = 1
        with self.assertRaises(ValueError):
            check()
        spec["observed_seq"] = 9
        self.assertEqual(check()[1]["role"], "called")
        spec["choices"][0]["returns"] = ["D1:2-1"]
        with self.assertRaises(ValueError):
            check()

    def test_pre_round_expand_only(self):
        nodes = {}
        for i, tag in enumerate(("old", "actual", "other", "third", "parallel"), 1):
            mid = f"D1:{i}-1"
            nodes[mid] = dict(id=mid, origin=f"D1:{i}", text=f"rewrite {i}", tag=tag, cues=["Ada"])
        graph = Graph(nodes)
        def call(seq, i, tag):
            return dict(kind="event_by_tag", round=int(seq > 1), seq=seq, cue="Ada", tag=tag,
                        phase="initial" if seq == 1 else "navigation", returned_content_ids=[f"D1:{i}-1"])
        start = dict(kind="round_start", round=1, seq=2, visible_messages=[
            dict(role="user", content=json.dumps(dict(key_sentences=["D1:1-1 previous"]))),
            dict(role="assistant", content="D1:5-1")])
        trace = dict(sample_id="conv-26", question_id=8, question="Who?", category=1,
                     events=[call(1, 1, "old"), start, call(3, 5, "parallel"), call(4, 2, "actual")])
        def groups():
            return list(candidates(trace, graph, {"D1:1": "2023-01-01"}, {("conv-26", 8, 3)}, set()))
        [(rows, audit)] = groups()
        self.assertEqual(rows[audit["observed_option"]]["inputs"]["candidate"]["tag"], "actual")
        self.assertEqual(len({r["inputs"]["candidate"]["tag"] for r in rows}), 3)
        for r in rows:
            x = r["inputs"]
            self.assertEqual(x["explored_paths"], [["Ada", "old"]])
            self.assertEqual(x["visible_evidence"], [dict(content="rewrite 1", time="2023-01-01")])
            self.assertNotIn("parallel", json.dumps(r))
            self.assertNotIn("judgment", r)
        start["visible_messages"] = []
        self.assertEqual(groups(), [])

    def test_equal_expand_weights(self):
        b = next(iter(tr.batches(data(), 12)))
        # Order is initial EXPAND, history EXPAND and two CONTENT groups.
        logit = torch.zeros(12, requires_grad=True)
        pred = dict(utility_logit=logit, delta_utility=torch.zeros(12),
                    factor_scores=torch.zeros(12, 7), relation_logits=torch.zeros(12, 6))
        base = torch.autograd.grad(tr.objective(pred, b), logit)[0].abs()
        for positive, weight in ((True, 1.5), (False, 1.5 * 27/124)):
            if not positive:
                b["delta_target"][3:6] = -.1
                b["label"][3:6] = 0
            loss = tr.objective(pred, b, equal_expand=True)
            grad = torch.autograd.grad(loss, logit)[0]
            expected = base.clone()
            expected[3:6] *= weight
            torch.testing.assert_close(grad.abs(), expected)
            loss = tr.objective(pred, b, positive_expand=True)
            grad = torch.autograd.grad(loss, logit)[0]
            expected[3:6] = base[3:6] * tr.expand_weights(True)[0 if positive else 1]
            torch.testing.assert_close(grad.abs(), expected)
            if not positive:
                b["delta_target"][9:] = -.1
                b["label"][9:] = 0
            loss = tr.objective(pred, b, positive_expand=True, balanced_content=True)
            expected[9:] *= tr.content_weights()[0 if positive else 1]
            torch.testing.assert_close(torch.autograd.grad(loss, logit)[0].abs(), expected)

    def test_miss_penalty_is_continuous_and_only_changes_missed_expand_gradients(self):
        batch = next(iter(tr.batches(data(), 12)))
        # Initial and historical EXPAND, then both CONTENT states. Include a tie,
        # a weak miss, correct positives and false admits.
        delta = torch.tensor([-.2, .05, .1, 0., -.04, -.2] + [-.2, 0., .2]*2, requires_grad=True)
        def result(ratio):
            pred = dict(delta_utility=delta, utility_logit=torch.zeros(12),
                        factor_scores=torch.zeros(12, 7), relation_logits=torch.zeros(12, 6))
            loss = tr.objective(pred, batch, positive_expand=True, miss_ratio=ratio)
            return loss.detach(), torch.autograd.grad(loss, delta)[0]

        base, gradient = result(1)
        weight = tr.expand_weights(True)[0]
        expected = torch.zeros(12)
        expected[0] = -1 / 12
        expected[3:5] = -weight / 12
        for ratio in (2, 3):
            loss, grad = result(ratio)
            torch.testing.assert_close(grad-gradient, (ratio-1)*expected)
            self.assertAlmostEqual((loss-base).item(), (ratio-1)*(.2 + .04*weight)/12, places=6)
        with torch.no_grad():
            delta[[0, 4]] = 0.
        torch.testing.assert_close(result(1)[0], result(3)[0])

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
        self._training_and_zip(False)

    def test_miss_training_and_zip(self):
        self.assertEqual(experiments(True), {"A": ("A", 1), "B": ("A", 2), "C": ("A", 3)})
        self._training_and_zip(True)

    def test_reference_training_and_zip(self):
        self._training_and_zip(True, reference_replay=True)

    def _training_and_zip(self, miss_ablation, reference_replay=False):
        ds = data()
        secondary = data() if reference_replay else None
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "conv-47_seed7"
            for arm, (head, ratio) in experiments(miss_ablation).items():
                mode = HEADS[head]
                folder = root / arm
                folder.mkdir(parents=True)
                args = SimpleNamespace(seed=7, epochs=2, batch_size=12, output=folder, lr=1e-4,
                                       hidden_dim=12, heads=3, arm="rewrite", v17=head, holdout="conv-47",
                                       positive_expand=miss_ablation, miss_ratio=ratio,
                                       balanced_content=reference_replay)
                with patch.object(tr, "epoch_groups", return_value=([0, 3, 6, 9], {"fit_rows": 12})):
                    tr.fit(ds, ds, args, "cpu", review=(set(), {}), reference_dev=secondary)
                checkpoint = torch.load(folder/"model.best_internal.pt", map_location="cpu", weights_only=True)
                model = tr.LifecycleUtilityModel(**checkpoint["config"])
                model.load_state_dict(checkpoint["model_state_dict"])
                self.assertEqual(model.utility_inputs, mode)
                stats, rows = tr.evaluate(model, ds, 12, "cpu", use_v17=True)
                self.assertEqual(stats["overall"], json.loads((folder/"validation_metrics.json").read_text())["overall"])
                self.assertAlmostEqual(sum(rows[0]["relation_probabilities"].values()), 1., places=5)
                self.assertEqual(len((folder/"epoch_predictions.jsonl").read_text().splitlines()), 24)
                config = dict(utility_inputs=mode, history_sha256="h")
                if miss_ablation:
                    config.update(supplement_sha256=tr.v17.SUPPLEMENT_SHA, miss_ratio=ratio)
                    self.assertEqual(checkpoint["miss_ratio"], ratio)
                replay_info = {}
                if reference_replay:
                    replay_info["reference_replay"] = dict(inputs_sha256=tr.v17.REFERENCE_SHA)
                    self.assertTrue(checkpoint["reference_replay"]["diagnostic_only"])
                tr.dump(folder/"run.json", dict(v17=config, **replay_info,
                                                options=dict(seed=7, epochs=2), data_sha256="d",
                                                snapshot="bge", review={}))
                (folder/"train.log").touch()
            with zipfile.ZipFile(package(root, 7, 2, miss_ablation=miss_ablation,
                                         reference_replay=reference_replay)) as z:
                self.assertIsNone(z.testzip())
                self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
                rows = list(csv.DictReader(z.read("epoch_comparison.csv").decode("utf-8-sig").splitlines()))
                if reference_replay:
                    self.assertEqual(len(rows), 3 * 2 * 6 * 2)
                    self.assertEqual({r["view"] for r in rows}, {"original", "revised"})
                    for arm in "ABC":
                        self.assertEqual(len(z.read(f"{arm}/reference_epoch_predictions.jsonl").splitlines()), 24)
                    rows = [r for r in rows if r["view"] == "original"]
                self.assertEqual(len(rows), 3 * 2 * 6)
                self.assertEqual(sum(r["selected"] == "True" for r in rows), 3 * 6)
                if miss_ablation:
                    self.assertEqual({(r["arm"], r["head"], r["miss_ratio"]) for r in rows},
                                     {("A", "A", "1"), ("B", "A", "2"), ("C", "A", "3")})
