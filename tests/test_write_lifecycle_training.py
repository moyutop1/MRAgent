import unittest


try:
    import numpy as np
    import torch

    from utility.write_lifecycle_data import FACTOR_NAMES, SCHEMA_VERSION
    from utility.evaluate_write_lifecycle_checkpoints import (
        validate_evaluation_scope,
    )
    from utility.train_write_lifecycle import (
        development_selection_key, validate_development_bundle,
    )
    from utility.write_lifecycle_encoding import build_bundle
    from utility.write_lifecycle_model import LifecycleUtilityModel
    from utility.write_lifecycle_policy import write_assessment
    from utility.reassess_write_validation import replay
    from utility.write_lifecycle_training import (
        IndexedLifecycleDataset,
        PairBatchSampler,
        collate_lifecycle,
        compute_relation_class_weights,
        forward_batch,
        lifecycle_loss,
        summarize_predictions,
    )
    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False


def factors(value):
    return {name: value for name in FACTOR_NAMES}


def finalized_row(case_id, operation, delta, sample_weight):
    candidate = {
        "tag": "Preference",
        "content": "A likes tea.",
        "origin": "D1:1",
        "conversation_time": "2024-01-01",
    }
    if operation == "WRITE_CUE":
        candidate["cue"] = "tea"
        relation_state = "NO_CUE_MATCH_IN_TOPK"
    else:
        relation_state = "NO_TAG_NO_CONTENT_IN_TOPK"
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "group_id": case_id.rsplit(":", 1)[0],
        "sample_id": "conv-1",
        "operation": operation,
        "state_variant": "natural",
        "split": "train",
        "source": {
            "speaker": "A",
            "text": "I like tea.",
            "context": [{"speaker": "A", "text": "I like tea."}],
        },
        "memory_state": [{
            "memory_id": "conv-1:D0:1-1",
            "cues": ["A"],
            "tag": "Identity",
            "content": "A lives nearby.",
            "origin": "D0:1",
            "conversation_time": "2023-12-01",
        }],
        "candidate": candidate,
        "auxiliary_targets": {"relation_state": relation_state},
        "factor_scores": factors(0.75 if delta > 0 else 0.25),
        "delta_utility": delta,
        "label": int(delta > 0),
        "sample_weight": sample_weight,
    }


@unittest.skipUnless(HAS_TORCH, "numpy and torch are required")
class WriteLifecycleTrainingTests(unittest.TestCase):
    def make_bundle(self):
        rows = [
            finalized_row("g1:WRITE_CUE:0", "WRITE_CUE", 0.6, 0.4),
            finalized_row("g2:WRITE_CONTENT", "WRITE_CONTENT", -0.4, 4.0),
        ]
        # Reuse the production first pass to obtain its exact deterministic text order.
        from utility.write_lifecycle_encoding import (
            collect_unique_texts, structured_text_record,
        )
        structured = [structured_text_record(row) for row in rows]
        texts = collect_unique_texts(structured)
        rng = np.random.default_rng(7)
        embeddings = rng.normal(size=(len(texts), 16)).astype(np.float32)
        return build_bundle(
            rows, embeddings, texts, "fake", "fake-embedding",
            weight_mode="sqrt", weight_cap=5.0, storage_dtype=torch.float32,
        )

    def test_bc_forward_backward_and_export_config(self):
        from utility.write_token_alignment import ALIGNMENT_VERSION, compute_alignment
        from types import SimpleNamespace

        def tokenize(lines, **kw):
            if kw.get("return_length"):
                return {"length": [len(s.split()) + 2 for s in lines]}
            sequences = [[1] + [len(w) + 2 for w in s.split()] + [2] for s in lines]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(s) for s in sequences], batch_first=True)
            return {"input_ids": ids, "attention_mask": ids.ne(0),
                    "special_tokens_mask": ids.le(2) & ids.ne(0)}

        def encode(input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=torch.stack(
                [input_ids.float(), torch.ones_like(input_ids)], dim=-1))

        for mode in ("field", "token"):
            bundle = self.make_bundle()
            if mode == "token":
                bundle["token_alignment"] = compute_alignment(
                    bundle, encode, tokenize, torch.device("cpu"), 2)
                bundle["alignment_version"] = ALIGNMENT_VERSION
                self.assertEqual(bundle["token_alignment"].shape, (6, 4))
                self.assertTrue(bundle["token_alignment"][3].eq(0).all())
            dataset = IndexedLifecycleDataset(bundle)
            batch = collate_lifecycle([dataset[0], dataset[1]])
            model = LifecycleUtilityModel(dataset.input_dim, hidden_dim=16,
                                          num_heads=2, comparison=mode, dropout=0)
            out = forward_batch(model, batch)
            out["delta_utility"].sum().backward()
            self.assertGreater(model.field_comparison.compare[0].weight.grad.abs().sum(), 0)
            restored = LifecycleUtilityModel(**model.checkpoint_config())
            restored.load_state_dict(model.state_dict())
            self.assertTrue(torch.allclose(out["delta_utility"],
                                           forward_batch(restored, batch)["delta_utility"]))
            if mode == "token":
                self.assertGreater(model.field_comparison.compare[0].weight.grad[:, -4:].abs().sum(), 0)
            empty = dict(dataset[0], state_items=[])
            self.assertTrue(torch.isfinite(forward_batch(
                model, collate_lifecycle([empty]))["delta_utility"]).all())

    def test_source_caption_is_encoded_but_relation_target_is_not_input(self):
        from utility.write_lifecycle_encoding import (
            FIELD_ROLE_IDS, STRUCTURAL_FEATURE_NAMES,
            source_texts,
            structured_text_record,
        )

        row = finalized_row(
            "g-caption:WRITE_CONTENT",
            "WRITE_CONTENT",
            -0.2,
            1.0,
        )
        row["source"]["image_caption"] = "a cup of tea on a table"
        row["memory_state"] = [{
            "cues": ["tea"], "tag": "Preference", "content": "A likes tea.",
            "conversation_time": "2023-12-01",
        }]
        row["auxiliary_targets"]["relation_state"] = "TAG_CONTENT_MATCH_IN_TOPK"
        record = structured_text_record(row)
        self.assertIn("Image: a cup of tea on a table", record["context_texts"])
        self.assertEqual(record["support_texts"], [])
        self.assertEqual(
            record["state_texts"], ["tea", "Preference", "A likes tea."]
        )
        self.assertEqual(record["state_item_ids"], [0, 0, 0])
        self.assertEqual(record["state_role_ids"], [
            FIELD_ROLE_IDS["CUE"],
            FIELD_ROLE_IDS["TAG"],
            FIELD_ROLE_IDS["CONTENT"],
        ])
        self.assertEqual(STRUCTURAL_FEATURE_NAMES, ())
        self.assertEqual(record["structural_features"], [])
        self.assertIsInstance(record["relation_state_target"], int)

    def test_indexed_bundle_routes_both_operations_and_backpropagates(self):
        bundle = self.make_bundle()
        dataset = IndexedLifecycleDataset(bundle)
        batch = collate_lifecycle([dataset[0], dataset[1]])
        model = LifecycleUtilityModel(
            bundle["input_dim"], factor_count=7,
            hidden_dim=24, num_heads=4, dropout=0.0,
            structural_dim=bundle["structural_dim"],
        )
        outputs = forward_batch(model, batch)
        self.assertEqual(outputs["factor_scores"].shape, (2, 7))
        self.assertEqual(outputs["delta_utility"].shape, (2,))
        self.assertEqual(outputs["relation_logits"].shape, (2, 9))
        self.assertTrue(torch.all(outputs["factor_scores"] >= 0))
        self.assertTrue(torch.all(outputs["factor_scores"] <= 1))
        self.assertTrue(torch.all(outputs["delta_utility"] >= -1))
        self.assertTrue(torch.all(outputs["delta_utility"] <= 1))
        loss, components = lifecycle_loss(outputs, batch, 1.0, 1.0, 0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(
            set(components), {
                "sign", "delta", "factors", "relation", "pair", "pair_regression",
                "pair_direction", "pair_flip", "pairs",
            }
        )
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        self.assertFalse(any("operation_embedding" in name for name, _ in model.named_parameters()))
        self.assertIsNotNone(model.query_to_neighbor.attention.in_proj_weight.grad)

    def test_relation_branch_is_invariant_to_source_context(self):
        bundle = self.make_bundle()
        dataset = IndexedLifecycleDataset(bundle)
        batch = collate_lifecycle([dataset[0], dataset[1]])
        model = LifecycleUtilityModel(
            bundle["input_dim"], factor_count=7,
            hidden_dim=24, num_heads=4, dropout=0.0,
        ).eval()
        first = forward_batch(model, batch)
        changed = dict(batch)
        changed["context"] = batch["context"] + 100.0
        second = forward_batch(model, changed)
        self.assertTrue(torch.allclose(
            first["relation_logits"], second["relation_logits"], atol=1e-6
        ))
        self.assertFalse(torch.allclose(
            first["delta_utility"], second["delta_utility"], atol=1e-6
        ))

    def test_state_collation_preserves_memory_item_boundaries(self):
        row = finalized_row(
            "g-fields:WRITE_CONTENT", "WRITE_CONTENT", -0.2, 1.0
        )
        row["memory_state"].append({
            "memory_id": "conv-1:D0:2-1",
            "cues": ["tea", "drink"],
            "tag": "Preference",
            "content": "A prefers tea.",
            "origin": "D0:2",
            "conversation_time": "2023-12-02",
        })
        row["auxiliary_targets"]["relation_state"] = (
            "TAG_MATCH_NEW_CONTENT_IN_TOPK"
        )
        from utility.write_lifecycle_encoding import (
            build_bundle, collect_unique_texts, structured_text_record,
        )
        structured = [structured_text_record(row)]
        texts = collect_unique_texts(structured)
        embeddings = np.eye(len(texts), dtype=np.float32)
        bundle = build_bundle(
            [row], embeddings, texts, "fake", "fake-embedding",
            storage_dtype=torch.float32,
        )
        dataset = IndexedLifecycleDataset(bundle)
        batch = collate_lifecycle([dataset[0]])
        self.assertEqual(tuple(batch["state"].shape[:3]), (1, 2, 4))
        self.assertEqual(batch["state_item_mask"].tolist(), [[False, False]])
        self.assertEqual(
            batch["state_field_mask"].tolist(),
            [[[False, False, False, True], [False, False, False, False]]],
        )

    def test_field_aware_model_accepts_an_empty_precommit_state(self):
        row = finalized_row(
            "g-empty:WRITE_CONTENT", "WRITE_CONTENT", 0.4, 1.0
        )
        row["memory_state"] = []
        from utility.write_lifecycle_encoding import (
            build_bundle, collect_unique_texts, structured_text_record,
        )
        structured = [structured_text_record(row)]
        texts = collect_unique_texts(structured)
        embeddings = np.eye(len(texts), dtype=np.float32)
        bundle = build_bundle(
            [row], embeddings, texts, "fake", "fake-embedding",
            storage_dtype=torch.float32,
        )
        dataset = IndexedLifecycleDataset(bundle)
        batch = collate_lifecycle([dataset[0]])
        model = LifecycleUtilityModel(
            bundle["input_dim"], factor_count=7,
            hidden_dim=24, num_heads=4, dropout=0.0,
        )
        outputs = forward_batch(model, batch)
        self.assertEqual(outputs["delta_utility"].shape, (1,))
        self.assertTrue(torch.isfinite(outputs["delta_utility"]).all())

    def test_weight_transform_is_sqrt_capped_and_normalized(self):
        bundle = self.make_bundle()
        weights = [record["sample_weight"] for record in bundle["records"]]
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0, places=6)
        self.assertLess(max(weights), 2.0)

    def test_streaming_compaction_matches_standard_encoding(self):
        rows = [
            finalized_row("g1:WRITE_CUE:0", "WRITE_CUE", 0.6, 0.4),
            finalized_row("g2:WRITE_CONTENT", "WRITE_CONTENT", -0.4, 4.0),
        ]
        from utility.write_lifecycle_encoding import (
            build_bundle_from_compact,
            collect_unique_texts,
            compact_structured_record,
            structured_text_record,
        )
        structured = [structured_text_record(row) for row in rows]
        expected_texts = collect_unique_texts(structured)
        rng = np.random.default_rng(11)
        embeddings = rng.normal(size=(len(expected_texts), 16)).astype(np.float32)
        standard = build_bundle(
            rows, embeddings.copy(), expected_texts, "fake", "fake-embedding",
            storage_dtype=torch.float32,
        )

        compact_texts = []
        text_to_index = {}
        compact = [
            compact_structured_record(record, compact_texts, text_to_index)
            for record in structured
        ]
        streamed = build_bundle_from_compact(
            compact, embeddings.copy(), compact_texts, "fake", "fake-embedding",
            storage_dtype=torch.float32,
        )
        self.assertEqual(compact_texts, expected_texts)
        self.assertEqual(streamed["counts"], standard["counts"])
        self.assertEqual(streamed["records"], standard["records"])
        self.assertTrue(torch.equal(streamed["embeddings"], standard["embeddings"]))

    def test_pair_sampler_keeps_natural_and_counterfactual_together(self):
        records = [
            {"case_id": "a-natural", "pair_id": "a"},
            {"case_id": "b-natural", "pair_id": "b"},
            {"case_id": "a-counter", "pair_id": "a"},
            {"case_id": "b-counter", "pair_id": "b"},
        ]
        batches = list(PairBatchSampler(records, batch_size=2, seed=7))
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual({records[index]["pair_id"] for index in batch}, {
                records[batch[0]]["pair_id"]
            })

    def test_zero_delta_reject_gets_boundary_pressure_without_negative_margin(self):
        outputs = {
            "delta_utility": torch.tensor([0.2, -0.2], requires_grad=True),
            "factor_scores": torch.full((2, 7), 0.5, requires_grad=True),
            "relation_logits": torch.zeros((2, 9), requires_grad=True),
        }
        batch = {
            "label": torch.tensor([0.0, 0.0]),
            "delta_target": torch.tensor([0.0, 0.0]),
            "factor_targets": torch.full((2, 7), 0.5),
            "relation_state_target": torch.tensor([0, 0]),
            "sample_weight": torch.ones(2),
            "pair_id": ["a", "b"],
            "pair_role": ["unpaired", "unpaired"],
        }
        _, components = lifecycle_loss(outputs, batch, 1.0, 0.0, 0.0)
        self.assertAlmostEqual(components["sign"], 0.1, places=6)

    def test_flip_sampler_preserves_pairs_and_original_distribution_for_evaluation(self):
        records = [
            dict(case_id=f"{i}:{role}", pair_id=str(i), pair_role=role,
                 split="train", label=label)
            for i, labels in enumerate([(1, 0)] * 60 + [(0, 1), (0, 0)])
            for role, label in zip(("natural", "counterfactual"), labels)
        ]
        sampler = PairBatchSampler(records, 15, flip_ratio=20)
        self.assertEqual(sampler.sampling["sampled_ratio"], 20)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        self.assertEqual(batches, list(PairBatchSampler(records, 15, flip_ratio=20)))
        for batch in batches:
            self.assertLessEqual(len(batch), 15)
            self.assertEqual(len(set(batch)), len(batch))
            for i in batch:
                self.assertIn(i ^ 1, batch)
        draws = [i for batch in batches for i in batch]
        self.assertEqual(draws.count(120), 3)
        self.assertEqual(len(draws), len(records) + 4)
        self.assertEqual(set(draws), set(range(len(records))))
        self.assertEqual(PairBatchSampler(records, 32, flip_ratio=100).record_count, len(records))
        records[0]["split"] = "validation"
        with self.assertRaises(ValueError):
            PairBatchSampler(records, 16, flip_ratio=20)

    def test_endpoint_penalizes_same_side_even_when_difference_is_large(self):
        for target, prediction in [
            ([-0.1, 0.35], [0.03, 0.14]), ([0.35, -0.1], [0.14, 0.03]),
            ([0.0, 0.35], [0.03, 0.14]),
        ]:
            delta = torch.tensor(target)
            batch = dict(label=(delta > 0).float(), delta_target=delta,
                         factor_targets=torch.full((2, 7), 0.5),
                         relation_state_target=torch.tensor([0, 0]), sample_weight=torch.ones(2),
                         pair_id=["a", "a"], pair_role=["natural", "counterfactual"])
            outputs = dict(delta_utility=torch.tensor(prediction, requires_grad=True),
                           factor_scores=batch["factor_targets"], relation_logits=torch.zeros(2, 9))
            _, old = lifecycle_loss(outputs, batch, 0, 0, 0)
            loss, new = lifecycle_loss(outputs, batch, 0, 0, 0, flip_loss="endpoint")
            self.assertEqual(old["pair_flip"], 0)
            self.assertGreater(new["pair_flip"], 0)
            loss.backward()
            self.assertTrue(torch.isfinite(outputs["delta_utility"].grad).all())
            outputs["delta_utility"] = delta
            _, exact = lifecycle_loss(outputs, batch, 0, 0, 0, flip_loss="endpoint")
            self.assertEqual(exact["pair_flip"], 0)

    def test_pair_direction_penalizes_counterfactual_change_in_wrong_direction(self):
        outputs = {
            "delta_utility": torch.tensor([0.2, -0.2], requires_grad=True),
            "factor_scores": torch.full((2, 7), 0.5, requires_grad=True),
            "relation_logits": torch.zeros((2, 9), requires_grad=True),
        }
        batch = {
            "label": torch.tensor([0.0, 1.0]),
            "delta_target": torch.tensor([-0.3, 0.3]),
            "factor_targets": torch.full((2, 7), 0.5),
            "relation_state_target": torch.tensor([0, 0]),
            "sample_weight": torch.ones(2),
            "pair_id": ["a", "a"],
            "pair_role": ["natural", "counterfactual"],
        }
        _, components = lifecycle_loss(
            outputs, batch, 0.0, 0.0, 0.0,
            pair_weight=1.0, pair_direction_weight=1.0, pair_margin=0.05,
        )
        self.assertGreater(components["pair_direction"], 0.0)
        self.assertGreater(components["pair_flip"], 0.0)

    def test_critical_positive_multiplier_strengthens_pointwise_loss(self):
        outputs = {
            "delta_utility": torch.tensor([-0.1], requires_grad=True),
            "factor_scores": torch.full((1, 7), 0.5, requires_grad=True),
            "relation_logits": torch.zeros((1, 9), requires_grad=True),
        }
        batch = {
            "label": torch.tensor([1.0]),
            "delta_target": torch.tensor([0.3]),
            "factor_targets": torch.full((1, 7), 0.5),
            "relation_state_target": torch.tensor([0]),
            "sample_weight": torch.ones(1),
            "pair_id": ["a"],
            "pair_role": ["natural"],
        }
        baseline, _ = lifecycle_loss(
            outputs, batch, 1.0, 1.0, 0.0,
            relation_weight=0.0, pair_weight=0.0, critical_max_weight=1.0,
        )
        strengthened, _ = lifecycle_loss(
            outputs, batch, 1.0, 1.0, 0.0,
            relation_weight=0.0, pair_weight=0.0, critical_max_weight=3.0,
        )
        self.assertGreater(
            float(strengthened.detach()), float(baseline.detach()) * 2.9
        )

    def test_counterfactual_pointwise_loss_is_downweighted_but_pair_is_not(self):
        outputs = {
            "delta_utility": torch.tensor([-0.2, 0.4], requires_grad=True),
            "factor_scores": torch.full((2, 7), 0.5, requires_grad=True),
            "relation_logits": torch.zeros((2, 9), requires_grad=True),
        }
        batch = {
            "label": torch.tensor([1.0, 1.0]),
            "delta_target": torch.tensor([0.4, 0.4]),
            "factor_targets": torch.full((2, 7), 0.5),
            "relation_state_target": torch.tensor([0, 0]),
            "sample_weight": torch.ones(2),
            "pair_id": ["a", "a"],
            "pair_role": ["natural", "counterfactual"],
        }
        equal, equal_parts = lifecycle_loss(
            outputs, batch, 1.0, 1.0, 0.0,
            relation_weight=0.0, pair_weight=1.0,
            counterfactual_pointwise_weight=1.0,
        )
        downweighted, downweighted_parts = lifecycle_loss(
            outputs, batch, 1.0, 1.0, 0.0,
            relation_weight=0.0, pair_weight=1.0,
            counterfactual_pointwise_weight=0.5,
        )
        self.assertGreater(
            float(downweighted.detach()), float(equal.detach())
        )
        self.assertAlmostEqual(
            equal_parts["pair"], downweighted_parts["pair"], places=7
        )

    def test_relation_class_weights_balance_within_each_route(self):
        records = [
            *[{"operation": 0, "relation_state_target": 0}] * 9,
            {"operation": 0, "relation_state_target": 1},
            *[{"operation": 1, "relation_state_target": 4}] * 4,
            {"operation": 1, "relation_state_target": 5},
        ]
        weights = compute_relation_class_weights(records, 9)
        self.assertGreater(float(weights[1]), float(weights[0]))
        self.assertGreater(float(weights[5]), float(weights[4]))
        self.assertLessEqual(float(weights.max()), 3.0)
        for route_records in (records[:10], records[10:]):
            sample_mean = sum(
                float(weights[row["relation_state_target"]])
                for row in route_records
            ) / len(route_records)
            self.assertAlmostEqual(sample_mean, 1.0, places=6)

    def test_summary_reports_regret_critical_recall_and_sample_metrics(self):
        base = {
            "operation": 0,
            "factor_predictions": [0.5] * 7,
            "factor_targets": [0.5] * 7,
            "state_variant": "natural",
            "sample_id": "conv-held-out",
            "relation_state_prediction": 0,
            "relation_state_target": 0,
        }
        rows = [
            {
                **base, "label": 1, "prediction": 0,
                "delta_prediction": -0.1, "delta_target": 0.6,
                "pair_id": "p", "pair_role": "natural",
            },
            {
                **base, "label": 0, "prediction": 0,
                "delta_prediction": -0.2, "delta_target": -0.2,
                "pair_id": "p", "pair_role": "counterfactual",
            },
        ]
        metrics = summarize_predictions(rows, FACTOR_NAMES)
        self.assertAlmostEqual(metrics["decision_regret"], 0.3)
        self.assertAlmostEqual(metrics["normalized_decision_regret"], 0.75)
        self.assertEqual(
            metrics["critical_positive_recall"]["delta_gte_0.50"]["recall"],
            0.0,
        )
        self.assertIn("conv-held-out", metrics["by_sample"])
        self.assertAlmostEqual(metrics["asymmetric_regret_3_1"], .9)
        self.assertAlmostEqual(metrics["natural"]["asymmetric_regret_5_1"], 3.)
        self.assertIsNone(metrics["pair_response"]["macro_flip_accuracy"])
        self.assertIsNone(metrics["natural"]["regret_improvement_over_always_keep_3_1"])
        rows.extend([
            {**rows[1], "pair_id": "q", "pair_role": "natural", "operation": 1},
            {**rows[0], "pair_id": "q", "pair_role": "counterfactual", "operation": 1,
             "prediction": 1, "delta_prediction": .5},
            {**rows[1], "pair_id": "r", "pair_role": "natural", "prediction": 1,
             "delta_prediction": .1},
            {**rows[1], "pair_id": "r"},
        ])
        metrics = summarize_predictions(rows, FACTOR_NAMES)
        self.assertEqual(metrics["pair_response"]["macro_flip_accuracy"], .5)
        recovery = metrics["pair_response"]["drop_to_keep"]
        self.assertEqual(recovery["recovery_recall"], 1)
        self.assertEqual(recovery["critical_recovery_recall"], 1)
        self.assertAlmostEqual(metrics["natural"]["positive_utility_retention"], 0)
        self.assertIsNone(metrics["natural"]["by_operation"]["WRITE_CONTENT"]["positive_utility_retention"])
        self.assertAlmostEqual(metrics["natural"]["asymmetric_regret_10_1"], 6.2 / 3)
        rows[2].update(prediction=1, delta_prediction=.2)
        reverse = summarize_predictions(rows, FACTOR_NAMES)["pair_response"]["drop_to_keep"]
        self.assertEqual(reverse["accuracy"], 0)
        self.assertEqual(reverse["recovery_recall"], 1)
        self.assertEqual(metrics["pair_response"]["unchanged_false_flip_rate"], 1)
        self.assertAlmostEqual(metrics["natural"]["asymmetric_regret_3_1"], 2 / 3)
        self.assertAlmostEqual(metrics["natural"]["always_keep_regret"], .4 / 3)
        self.assertAlmostEqual(metrics["natural"]["model_cue_keep_all_content_regret_3_1"],
                               2.2 / 3)

    def test_cross_conversation_scope_rejects_leakage(self):
        bundle = {
            "records": [{"sample_id": "conv-42", "split": "test"}],
        }
        self.assertEqual(
            validate_evaluation_scope(bundle, {"conv-26", "conv-41"}, {"conv-42"}),
            {"conv-42"},
        )
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_evaluation_scope(bundle, {"conv-42"}, {"conv-42"})

    @staticmethod
    def retention_example():
        return {
            "balanced_accuracy": .80, "delta_mae": .12,
            "critical_positive_recall": {"delta_gte_0.30": {"count": 20, "recall": .95}},
            "natural": {
                "positive_utility_retention": .95,
                "asymmetric_regret_3_1": .02, "always_keep_regret": .04,
                "by_operation": {
                    op: {"critical_count": 20, "critical_recall": .95}
                    for op in ("WRITE_CUE", "WRITE_CONTENT")
                },
            },
            "pair_response": {"macro_flip_accuracy": .6, "unchanged_false_flip_rate": .5},
        }

    def test_p0_is_independent_of_p1_and_requires_review(self):
        metrics = self.retention_example()
        report = write_assessment(metrics)
        self.assertTrue(report["numeric_pass"])
        self.assertEqual(report["review_status"], "manual_review_required")
        self.assertFalse(report["p1"]["balanced_accuracy"]["passed"])
        self.assertFalse(report["p1"]["unchanged_false_flip_rate"]["passed"])
        self.assertIsNone(report["p1"]["recovery_recall"]["passed"])
        for path, value in (
            (("critical_positive_recall", "delta_gte_0.30", "recall"), .949),
            (("critical_positive_recall", "delta_gte_0.30", "count"), 0),
            (("natural", "by_operation", "WRITE_CUE", "critical_count"), 0),
            (("natural", "by_operation", "WRITE_CONTENT", "critical_recall"), .949),
            (("natural", "positive_utility_retention"), .949),
            (("natural", "positive_utility_retention"), None),
            (("natural", "positive_utility_retention"), float("nan")),
            (("delta_mae",), .1201),
            (("natural", "asymmetric_regret_3_1"), .04),
        ):
            with self.subTest(path=path, value=value):
                candidate = self.retention_example()
                obj = candidate
                for part in path[:-1]:
                    obj = obj[part]
                obj[path[-1]] = value
                self.assertEqual(len(write_assessment(candidate)["blockers"]), 1)
                self.assertGreater(development_selection_key(metrics),
                                   development_selection_key(candidate))

    def test_selection_prefers_lower_natural_regret_then_correct_flips(self):
        best = self.retention_example()
        other = self.retention_example()
        other["balanced_accuracy"] = .99
        other["pair_response"]["predicted_sign_flip_rate_on_target_flips"] = 1.
        other["natural"]["asymmetric_regret_3_1"] = .021
        self.assertGreater(development_selection_key(best), development_selection_key(other))
        other["natural"]["asymmetric_regret_3_1"] = .02
        other["pair_response"]["macro_flip_accuracy"] = .5
        self.assertGreater(development_selection_key(best), development_selection_key(other))
        other["natural"]["asymmetric_regret_3_1"] = .001
        other["delta_mae"] = .13
        self.assertGreater(development_selection_key(best), development_selection_key(other))

    def test_development_bundle_accepts_pure_validation_without_leakage(self):
        common = {
            "embedding_provider": "fake",
            "embedding_model": "fake",
            "input_dim": 22,
            "factor_names": list(FACTOR_NAMES),
            "operation_ids": {"WRITE_CUE": 0, "WRITE_CONTENT": 1},
            "structural_feature_names": [],
            "structural_dim": 0,
            "field_role_ids": {
                "SOURCE": 0, "CUE": 1, "TAG": 2, "CONTENT": 3,
            },
            "field_role_dim": 4,
            "state_encoding": "field-separated-with-item-binding",
        }
        train = {
            **common,
            "records": [{"sample_id": "conv-26", "split": "train"}],
        }
        development = {
            **common,
            "records": [{"sample_id": "conv-42", "split": "validation"}],
        }
        validate_development_bundle(train, development)
        development["records"][0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "validation"):
            validate_development_bundle(train, development)
        development["records"][0]["split"] = "validation"
        development["records"][0]["sample_id"] = "conv-26"
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_development_bundle(train, development)

    def test_replay_recovers_retention_and_rejects_other_splits(self):
        rows = [
            dict(case_id=str(i), sample_id="conv-42", operation=i % 2,
                 split="validation", pair_role="natural", label=int(target > 0),
                 prediction=int(target >= .3), delta_target=target,
                 delta_prediction=target if target >= .3 else -.1,
                 factor_targets=[.5] * 7, factor_predictions=[.5] * 7,
                 relation_state_target=0, relation_state_prediction=0)
            for i, target in enumerate((.5, .5, .02, -.2))
        ]
        metrics = summarize_predictions(rows, FACTOR_NAMES)
        del metrics["natural"]["positive_utility_retention"]
        del metrics["by_sample"]["conv-42"]["natural"]["critical_recall"]
        history = [{"epoch": 1, "development_metrics": metrics}]
        report = replay(history, rows, 1)
        self.assertTrue(report["selected_matches_export"])
        self.assertTrue(report["development_gate_pass"])
        value = report["epochs"][0]["p0"]["natural_positive_utility_retention"]["value"]
        self.assertAlmostEqual(value, 1 / 1.02)
        rows[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "validation"):
            replay(history, rows, 1)


if __name__ == "__main__":
    unittest.main()
