import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from utility.write_lifecycle_data import (
    FACTOR_NAMES,
    attach_train_weights,
    assign_conversation_splits,
    build_judge_groups,
    expand_judged_groups,
    inverse_frequency_weights,
    load_sample_events,
    public_judge_payload,
    targeted_omission,
    validate_judgment,
)
from utility.migrate_write_lifecycle_atomic_relations import migrate_row


def jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def score(delta):
    return {
        "scores": {name: 0.75 for name in FACTOR_NAMES},
        "delta_utility": delta,
        "reason": "test",
    }


class WriteLifecycleDataTests(unittest.TestCase):
    def test_targeted_omission_removes_all_matches_and_ignores_speaker_only_overlap(self):
        event = dict(memory_id="x", content="My green bicycle", tag="Hobby",
                     source={"speaker": "A"}, cue_candidates=["A", "bicycle"], origin="D1:6")
        prior = [
            {**event, "memory_id": str(i), "content": text, "cue_candidates": cues}
            for i, (text, cues) in enumerate([
                ("I love swimming", ["A"]), ("I enjoy sports", ["A", "bicycle"]),
                ("My green bicycle", ["bike"]), ("I play soccer", ["A"]),
                ("My green bicycle", ["A"]),
            ])
        ]
        state, metadata = targeted_omission(event, prior[1:4], prior, 3)
        self.assertEqual(metadata["removed_memory_ids"], ["1", "2"])
        self.assertEqual([r["memory_id"] for r in state], ["0", "3"])
        self.assertIsNone(targeted_omission(event, state, prior, 3))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.baseline = self.root / "baseline"
        self.baseline.mkdir()
        dataset = [{
            "sample_id": "conv-1",
            "conversation": {
                "speaker_a": "A",
                "speaker_b": "B",
                "session_1_date_time": "2024-01-01",
                "session_1": [
                    {
                        "speaker": "A", "dia_id": "D1:1", "text": "A likes tea.",
                        "blip_caption": "a cup of tea on a table",
                    },
                    {"speaker": "B", "dia_id": "D1:2", "text": "B likes coffee."},
                ],
                "session_2_date_time": "2024-01-02",
                "session_2": [
                    {"speaker": "A", "dia_id": "D2:1", "text": "A bought tea."},
                ],
            },
        }]
        self.dataset = self.root / "dataset.json"
        self.dataset.write_text(json.dumps(dataset), encoding="utf-8")
        rewrites = [
            {"session_1": {
                "conversation_time": "2024-01-01",
                "sentence": [
                    {"id": "D1:1-1", "text": "A likes tea.", "tag": "Preference",
                     "origin": "D1:1", "topic": ["t1"], "time": "2024-01-01"},
                    {"id": "D1:2-1", "text": "B likes coffee.", "tag": "Preference",
                     "origin": "D1:2", "topic": ["t1"], "time": "2024-01-01"},
                ],
            }},
            {"session_2": {
                "conversation_time": "2024-01-02",
                "sentence": [
                    {"id": "D2:1-1", "text": "A bought tea.", "tag": "Purchase",
                     "origin": "D2:1", "topic": [], "time": "2024-01-02"},
                ],
            }},
        ]
        keywords = [
            {"sentence": [
                {"sentence_id": "D1:1-1", "keyword": ["A", "tea", "Tea"]},
                {"sentence_id": "D1:2-1", "keyword": ["B", "coffee"]},
            ]},
            {"sentence": [
                {"sentence_id": "D2:1-1", "keyword": ["A", "tea"]},
            ]},
        ]
        # Mixed extensions are deliberate: production files use both.
        jsonl(self.baseline / "conv-1_rewrite.json", rewrites)
        jsonl(self.baseline / "conv-1_keyword.jsonl", keywords)

    def tearDown(self):
        self.temporary.cleanup()

    def test_load_aligns_origin_namespaces_ids_and_deduplicates_cues(self):
        events = load_sample_events(self.dataset, self.baseline, "conv-1")
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0]["memory_id"], "conv-1:D1:1-1")
        self.assertEqual(events[0]["source"]["text"], "A likes tea.")
        self.assertEqual(
            events[0]["source"]["image_caption"],
            "a cup of tea on a table",
        )
        self.assertEqual(events[0]["cue_candidates"], ["A", "tea"])

    def test_speaker_is_an_ordinary_cue_before_retrieval(self):
        path = self.baseline / "conv-1_keyword.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["sentence"][0]["keyword"] = ["tea"]
        rows[0]["sentence"][1]["keyword"] = ["b", "coffee"]
        rows[1]["sentence"][0]["keyword"] = []
        jsonl(path, rows)
        old = load_sample_events(self.dataset, self.baseline, "conv-1")
        self.assertEqual(old[0]["cue_candidates"], ["tea"])
        self.assertEqual(old[2]["cue_candidates"], [])
        events = load_sample_events(
            self.dataset, self.baseline, "conv-1", include_speaker=True
        )
        self.assertEqual([e["cue_candidates"] for e in events],
                         [["tea", "A"], ["b", "coffee"], ["A"]])
        self.assertEqual(events[0]["_normalized_cues"], {"tea", "a"})
        groups = build_judge_groups({"conv-1": events}, state_limit=1)
        last = [g for g in groups if g["proposal"]["origin"] == "D2:1"]
        self.assertEqual(len(last), 2)
        self.assertEqual(last[0]["proposal"], last[1]["proposal"])
        self.assertEqual(last[0]["memory_state"][0]["cues"], ["tea", "A"])
        self.assertEqual(last[0]["auxiliary_targets"]["cue_relation_states"],
                         ["CUE_MATCH_TAG_UNSEEN_IN_TOPK"])

    def test_missing_source_speaker_fails_in_speaker_mode(self):
        rows = json.loads(self.dataset.read_text())
        rows[0]["conversation"]["session_1"][0]["speaker"] = " "
        self.dataset.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "missing SOURCE speaker"):
            load_sample_events(self.dataset, self.baseline, "conv-1", include_speaker=True)

    def test_answer_review_preserves_anchor_and_uses_answer_speaker(self):
        review = {"conv-1:D1:1-1": {
            "origin": "D1:1", "evidence": "D1:2", "speaker": "B",
            "text": "B likes coffee.", "cues": ["coffee"],
            "original_sha256": hashlib.sha256(b"A likes tea.").hexdigest(),
        }}
        events = load_sample_events(self.dataset, self.baseline, "conv-1",
                                    include_speaker=True, reviewed_answers=review)
        group = build_judge_groups({"conv-1": events})[0]
        self.assertEqual(group["proposal"]["origin"], "D1:1")
        self.assertEqual(group["source"]["origin"], "D1:2")
        self.assertEqual(group["proposal"]["cues"], ["coffee", "B"])
        self.assertEqual(group["proposal"]["content"], "B likes coffee.")
        review["conv-1:D1:1-1"]["speaker"] = "A"
        with self.assertRaisesRegex(ValueError, "stale answer"):
            load_sample_events(self.dataset, self.baseline, "conv-1", reviewed_answers=review)

    def test_groups_are_precommit_and_hide_perturbation_from_judge(self):
        events = load_sample_events(self.dataset, self.baseline, "conv-1")
        groups = build_judge_groups(
            {"conv-1": events}, state_limit=2, include_counterfactuals=True
        )
        self.assertGreaterEqual(len(groups), 3)
        self.assertEqual(len(groups), len({row["group_id"] for row in groups}))
        natural = [row for row in groups if row["state_variant"] == "natural"]
        self.assertEqual(len(natural), 3)
        self.assertEqual(natural[0]["memory_state"], [])
        self.assertEqual(
            [item["memory_id"] for item in natural[1]["memory_state"]],
            ["conv-1:D1:1-1"],
        )
        payload = public_judge_payload(groups[-1])
        self.assertNotIn("perturbation", payload)
        self.assertNotIn("state_variant", payload)
        self.assertNotIn("memory_id", payload["proposal"])
        self.assertTrue(all(
            "memory_id" not in item for item in payload["memory_state"]
        ))

    def test_relation_targets_use_visible_topk_but_are_hidden_from_inputs(self):
        events = load_sample_events(self.dataset, self.baseline, "conv-1")
        natural = [
            group for group in build_judge_groups(
                {"conv-1": events}, state_limit=2, include_counterfactuals=False
            )
            if group["state_variant"] == "natural"
        ]
        first = natural[0]["auxiliary_targets"]["cue_relation_states"]
        self.assertTrue(all(
            item == "NO_CUE_MATCH_IN_TOPK" for item in first
        ))
        second = natural[1]["auxiliary_targets"]["cue_relation_states"]
        cue_b = second[natural[1]["proposal"]["cues"].index("B")]
        self.assertEqual(cue_b, "NO_CUE_MATCH_IN_TOPK")
        third = natural[2]["auxiliary_targets"]["cue_relation_states"]
        cue_a = third[natural[2]["proposal"]["cues"].index("A")]
        self.assertEqual(
            cue_a, "CUE_MATCH_TAG_UNSEEN_IN_TOPK"
        )
        self.assertNotIn("auxiliary_targets", public_judge_payload(natural[2]))
        self.assertNotIn("relation_state", natural[2]["proposal"])

    def test_judgment_expands_cues_then_atomic_tag_content(self):
        events = load_sample_events(self.dataset, self.baseline, "conv-1")
        group = build_judge_groups(
            {"conv-1": events}, state_limit=2, include_counterfactuals=False
        )[0]
        group["judgment"] = {
            "cue_decisions": [
                {"cue_index": 0, **score(0.25)},
                {"cue_index": 1, **score(-0.10)},
            ],
            "content_decision": score(0.50),
        }
        group["judge_model"] = "fake"
        group["judge_provider"] = "fake-provider"
        group["judge_policy_version"] = "paired-v3-test"
        group["judge_prompt_sha256"] = "prompt-hash"
        group["pair_payload_sha256"] = "payload-hash"
        normalized = validate_judgment(group, group["judgment"])
        self.assertEqual(normalized["cue_decisions"][1]["delta_utility"], -0.1)
        # Add another graph so graph-held-out splitting has a training graph.
        other = dict(group)
        other["group_id"] = group["group_id"].replace("conv-1", "conv-2")
        other["sample_id"] = "conv-2"
        other["session_index"] = 1
        rows = expand_judged_groups(
            [group, other], test_sample="conv-2", validation_fraction=0.5
        )
        self.assertEqual(len(rows), 6)
        tag_row = next(
            row for row in rows
            if row["sample_id"] == "conv-1"
            and row["operation"] == "WRITE_CONTENT"
        )
        self.assertNotIn("accepted_cues", tag_row["candidate"])
        self.assertEqual(
            tag_row["auxiliary_targets"]["relation_state"],
            "NO_TAG_NO_CONTENT_IN_TOPK",
        )
        self.assertEqual(tag_row["label"], 1)
        self.assertEqual(tag_row["judge_policy_version"], "paired-v3-test")
        self.assertEqual(tag_row["judge_prompt_sha256"], "prompt-hash")
        self.assertEqual(tag_row["pair_payload_sha256"], "payload-hash")
        cue_rows = [
            row for row in rows
            if row["sample_id"] == "conv-1" and row["operation"] == "WRITE_CUE"
        ]
        self.assertEqual([row["label"] for row in cue_rows], [1, 0])

        duplicate = copy.deepcopy(group)
        duplicate["group_id"] += ":duplicate-test"
        duplicate["state_variant"] = "exact_coverage"
        duplicate["memory_state"] = [{
            "tag": duplicate["proposal"]["tag"],
            "content": duplicate["proposal"]["content"],
        }]
        duplicate["auxiliary_targets"] = {
            "cue_relation_states": duplicate["auxiliary_targets"]["cue_relation_states"],
            "content_relation_state": "TAG_CONTENT_MATCH_IN_TOPK",
        }
        duplicate_rows = expand_judged_groups(
            [duplicate], evaluation_only=True
        )
        duplicate_tag = next(
            row for row in duplicate_rows
            if row["operation"] == "WRITE_CONTENT"
        )
        self.assertEqual(
            duplicate_tag["auxiliary_targets"]["relation_state"],
            "TAG_CONTENT_MATCH_IN_TOPK",
        )
        rows[0]["split"] = "train"
        weights = attach_train_weights(rows)
        self.assertTrue(weights)
        self.assertTrue(all("sample_weight" in row for row in rows))

    def test_rejects_missing_factor(self):
        events = load_sample_events(self.dataset, self.baseline, "conv-1")
        group = build_judge_groups(
            {"conv-1": events}, state_limit=2, include_counterfactuals=False
        )[0]
        bad = {
            "cue_decisions": [
                {"cue_index": index, **score(0.2)}
                for index in range(len(group["proposal"]["cues"]))
            ],
            "content_decision": score(0.2),
        }
        del bad["content_decision"]["scores"][FACTOR_NAMES[0]]
        with self.assertRaisesRegex(ValueError, "must contain exactly"):
            validate_judgment(group, bad)

    def test_all_train_mixes_samples_without_validation_or_test(self):
        events = load_sample_events(self.dataset, self.baseline, "conv-1")
        group = build_judge_groups(
            {"conv-1": events}, state_limit=2, include_counterfactuals=False
        )[0]
        group["judgment"] = {
            "cue_decisions": [
                {"cue_index": index, **score(0.2)}
                for index in range(len(group["proposal"]["cues"]))
            ],
            "content_decision": score(0.3),
        }
        rows = expand_judged_groups([group], all_train=True)
        self.assertTrue(rows)
        self.assertEqual({row["split"] for row in rows}, {"train"})

    def test_evaluation_only_marks_every_row_as_test(self):
        events = load_sample_events(self.dataset, self.baseline, "conv-1")
        group = build_judge_groups(
            {"conv-1": events}, state_limit=2, include_counterfactuals=False
        )[0]
        group["judgment"] = {
            "cue_decisions": [
                {"cue_index": index, **score(0.2)}
                for index in range(len(group["proposal"]["cues"]))
            ],
            "content_decision": score(0.3),
        }
        rows = expand_judged_groups([group], evaluation_only=True)
        self.assertTrue(rows)
        self.assertEqual({row["split"] for row in rows}, {"test"})

    def test_split_modes_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "select exactly one"):
            expand_judged_groups([], all_train=True, evaluation_only=True)

    def test_conversation_manifest_requires_mixed_disjoint_train_and_test(self):
        rows = [{"sample_id": f"conv-{index}"} for index in range(1, 5)]
        assign_conversation_splits(rows, {
            "train": ["conv-1", "conv-2"],
            "test": ["conv-3", "conv-4"],
            "validation": [],
        })
        self.assertEqual([row["split"] for row in rows], [
            "train", "train", "test", "test",
        ])
        with self.assertRaisesRegex(ValueError, "leakage"):
            assign_conversation_splits(rows, {
                "train": ["conv-1", "conv-2"],
                "test": ["conv-2", "conv-3"],
                "validation": ["conv-4"],
            })

    def test_state_aware_weights_upweight_rare_state_label_cells(self):
        rows = [
            {
                "operation": "WRITE_CUE", "state_variant": "natural",
                "label": 1, "split": "train",
            }
            for _ in range(10)
        ]
        rows.append({
            "operation": "WRITE_CUE",
            "state_variant": "cue_tag_saturation",
            "label": 1,
            "split": "train",
        })
        weights = inverse_frequency_weights(
            rows, balance_mode="operation-state-label"
        )
        self.assertGreater(
            weights[("WRITE_CUE", "cue_tag_saturation", 1)],
            weights[("WRITE_CUE", "natural", 1)],
        )

    def test_migration_preserves_targets_and_removes_cue_outcome_inputs(self):
        row = {
            "schema_version": "write-lifecycle-v2",
            "operation": "WRITE_TAG_CONTENT",
            "candidate": {
                "accepted_cues": ["tea"],
                "accepted_cue_graph_features": [{"cue_degree": 9}],
                "tag_content_exact_exists": False,
                "tag": "Preference",
                "content": "A likes tea.",
                "origin": "D1:1",
                "conversation_time": "2024-01-01",
            },
            "memory_state": [{
                "cues": ["coffee"],
                "tag": "Preference",
                "content": "A likes coffee.",
            }],
            "factor_scores": {name: 0.75 for name in FACTOR_NAMES},
            "delta_utility": 0.3,
            "label": 1,
        }
        migrated = migrate_row(row)
        self.assertEqual(migrated["delta_utility"], 0.3)
        self.assertEqual(migrated["label"], 1)
        self.assertEqual(
            migrated["auxiliary_targets"]["relation_state"],
            "TAG_MATCH_NEW_CONTENT_IN_TOPK",
        )
        self.assertEqual(migrated["operation"], "WRITE_CONTENT")
        self.assertNotIn("relation_state", migrated["candidate"])
        self.assertNotIn("accepted_cues", migrated["candidate"])
        self.assertNotIn(
            "accepted_cue_graph_features", migrated["candidate"]
        )


if __name__ == "__main__":
    unittest.main()
