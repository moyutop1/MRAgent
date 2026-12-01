import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from agent.agent import Agent
from utility.model import SetUtilityModel
from utility.train import (
    best_balanced_threshold,
    operation_pos_weights,
    retrieval_group_id,
)
from utility.write_decision_data import build_write_text_records


class FakeUtility:
    def __init__(self, scores):
        self.scores = iter(scores)
        self.selected_sizes = []

    def score_write(self, session, selected):
        self.selected_sizes.append(len(selected))
        return next(self.scores), np.ones(8, dtype=np.float32)


class FakeMemory:
    def __init__(self):
        self.topic_id_list = ["D1:t1", "D1:t2"]
        self.topic_embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        self.topic_dict = {
            "D1:t1": type("Topic", (), {"text": "pets"})(),
            "D1:t2": type("Topic", (), {"text": "travel"})(),
        }
        self.persona_list = {
            "Caroline": type("Persona", (), {"tag_list": ["hobby", "pet"]})()
        }

    def get_tag_list(self, key):
        return ["Pet", "Plan"] if key == "Caroline" else []


class FakeController:
    def __init__(self):
        self.calls = []

    @staticmethod
    def node(node_id, route):
        return {
            "node_id": node_id,
            "node_type": "episode",
            "content": node_id,
            "raw_content": node_id,
            "origin": node_id.split("-")[0],
            "event_time": "2023-05-08",
            "conversation_time": "2023-05-08",
            "route": route,
        }

    def edges_by_tag(self, cue, tag):
        self.calls.append(("tag", cue, tag))
        return [self.node("D1:1-1", {"type": "tag", "cue": cue, "tag": tag})]

    def query_topic_events(self, topic_id):
        self.calls.append(("topic", topic_id))
        return [self.node("D1:1-1", {"type": "topic", "topic_id": topic_id})]

    def query_personal_aspect(self, person, aspect):
        self.calls.append(("personal", person, aspect))
        return [self.node(f"D1:p-{aspect}", {
            "type": "personal", "person": person, "aspect": aspect,
        })]


class SetUtilityModelTests(unittest.TestCase):
    def test_balanced_threshold_is_selected_from_validation_scores(self):
        rows = [
            {"label": 1, "probability": 0.45},
            {"label": 1, "probability": 0.40},
            {"label": 0, "probability": 0.35},
            {"label": 0, "probability": 0.10},
        ]
        self.assertEqual(best_balanced_threshold(rows), 0.40)

    def test_sample42_retrieval_records_recover_stage_group(self):
        record = {
            "operation": 1,
            "case_id": "conv-42:RETRIEVE:17:2:D4:8-1",
        }
        self.assertEqual(
            retrieval_group_id(record), "conv-42:RETRIEVE:17:2"
        )

    def test_explicit_retrieval_group_takes_precedence(self):
        record = {
            "operation": 1,
            "case_id": "legacy:value",
            "group_id": "question:3:stage:1",
        }
        self.assertEqual(retrieval_group_id(record), "question:3:stage:1")

    def test_operation_class_weights_balance_majority_positive_labels(self):
        records = (
            [{"operation": 0, "label": 1}] * 4
            + [{"operation": 0, "label": 0}]
            + [{"operation": 1, "label": 1}]
            + [{"operation": 1, "label": 0}] * 3
        )
        weights = operation_pos_weights(records, torch.device("cpu"))
        self.assertAlmostEqual(weights[0].item(), 0.25)
        self.assertAlmostEqual(weights[1].item(), 3.0)

    def test_projected_embeddings_match_operation_embedding_scale(self):
        torch.manual_seed(7)
        model = SetUtilityModel(1030, hidden_dim=24, num_heads=4, dropout=0.0)
        embeddings = torch.randn(8, 3, 1030)
        embeddings[..., :-6] = torch.nn.functional.normalize(
            embeddings[..., :-6], dim=-1
        )
        projected = model._project(embeddings)
        variance = projected.var(dim=-1, unbiased=False).mean().item()
        self.assertAlmostEqual(variance, 1.0, places=4)

    def test_selected_set_is_permutation_invariant(self):
        torch.manual_seed(7)
        model = SetUtilityModel(14, hidden_dim=24, num_heads=4, dropout=0.0).eval()
        candidate = torch.randn(2, 1, 14)
        selected = torch.randn(2, 5, 14)
        context = torch.randn(2, 4, 14)
        operation = torch.tensor([0, 1])
        original = model(candidate, selected, context, operation)
        permuted = model(candidate, selected[:, [3, 1, 4, 0, 2]], context, operation)
        torch.testing.assert_close(original, permuted, atol=1e-6, rtol=1e-6)

    def test_fixed_routes_are_all_expanded_and_deduplicated(self):
        memory = FakeMemory()
        controller = FakeController()
        agent = Agent(object(), memory, controller, utility=object())
        question_keys = {
            "keywords": [{"id": "Caroline", "alternatives": ["she"]}]
        }
        nodes, context, personal = agent.retrieve_candidates(
            "What pet does Caroline have?", np.asarray([1.0, 0.0]), question_keys
        )
        self.assertEqual(context["keys_candidates"], [{
            "key": "Caroline", "tags": ["Pet", "Plan"],
        }])
        self.assertEqual(len(context["similar_topic"]), 2)
        self.assertEqual(len(personal), 2)
        self.assertEqual(len(controller.calls), 6)
        event = next(node for node in nodes if node["node_id"] == "D1:1-1")
        self.assertEqual(len(event["routes"]), 4)
        self.assertNotIn("key_sentences", context)
        self.assertNotIn("key_tag_sentences", context)

    def test_write_utility_runs_once_before_each_session_rewrite(self):
        utility = FakeUtility([0.9, 0.1])
        agent = Agent(object(), object(), object(), utility=utility)
        rewritten = []
        agent.rewrite = lambda text: rewritten.append(text) or {"kept": text}
        sessions = {"session_1": "time:2023-01-01\nfirst", "session_2": "time:2023-01-02\nsecond"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rewrite.jsonl"
            agent.rewrite_sample(sessions, str(path))
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(utility.selected_sizes, [0, 1])
        self.assertEqual(rewritten, [sessions["session_1"]])
        self.assertEqual(records[1], {"session_2": None})

    def test_write_counterfactuals_hit_target_without_adding_keeps(self):
        with tempfile.TemporaryDirectory() as directory:
            dump_dir = Path(directory)
            rewrites = [
                {f"session_{index}": {"conversation_time": f"2022-01-0{index}"}}
                for index in range(1, 4)
            ]
            (dump_dir / "conv-42_rewrite.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rewrites) + "\n",
                encoding="utf-8",
            )
            decisions = {index: [] for index in range(1, 4)}
            selected = [{
                "id": "D1:1-1", "origin": "D1:1",
                "text": "Nate stated an existing fact.",
            }]
            for index in range(12):
                session_index = index % 3 + 1
                label = int(index < 10)
                decisions[session_index].append({
                    "operation": "WRITE",
                    "candidate_stage": "draft",
                    "judge_input": {
                        "source": f"time:2022-01-0{session_index}\nsource {index}",
                        "candidate": {
                            "id": f"D{session_index}:{index + 1}-1",
                            "origin": f"D{session_index}:{index + 1}",
                            "text": f"Nate said useful fact {index}.",
                        },
                        "selected_set": selected,
                    },
                    "label": label,
                    "session_id": f"session_{session_index}",
                    "sequence": len(decisions[session_index]) + 1,
                })
            for session_index, rows in decisions.items():
                (dump_dir / f"session_{session_index}_write_decisions.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in rows) + "\n",
                    encoding="utf-8",
                )

            records = build_write_text_records(
                dump_dir, "conv-42", target_drops=8,
                contradiction_keeps=2, seed=7,
            )

        self.assertEqual(sum(row["label"] == 1 for row in records), 10)
        self.assertEqual(sum(row["label"] == 0 for row in records), 8)
        types = {
            name: [row for row in records if row["counterfactual_type"] == name]
            for name in (
                "exact_repeat", "semantic_rewrite", "fusion_coverage",
                "contradiction_keep",
            )
        }
        self.assertEqual({name: len(rows) for name, rows in types.items()}, {
            "exact_repeat": 2,
            "semantic_rewrite": 2,
            "fusion_coverage": 2,
            "contradiction_keep": 2,
        })
        for row in types["exact_repeat"]:
            self.assertEqual(row["selected_items"][-1]["text"], row["candidate_text"])
        for row in types["semantic_rewrite"]:
            self.assertNotEqual(row["selected_items"][-1]["text"], row["candidate_text"])
        for row in types["fusion_coverage"]:
            self.assertIn("Combined stored memory:", row["selected_items"][-1]["text"])
        for row in types["contradiction_keep"]:
            self.assertEqual(row["label"], 1)
            self.assertIn("Conflicting earlier memory:", row["selected_items"][-1]["text"])
        contradiction_ids = {row["case_id"] for row in types["contradiction_keep"]}
        drop_sources = {
            row["counterfactual_of"]
            for name in ("exact_repeat", "semantic_rewrite", "fusion_coverage")
            for row in types[name]
        }
        self.assertFalse(contradiction_ids & drop_sources)


if __name__ == "__main__":
    unittest.main()
