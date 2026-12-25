import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from utility.audit_retrieve_recall import audit_one, evaluate, metrics, rankings, summarize, views


class CandidateAuditTests(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            dict(memory_id=f"conv-42:{i}", origin=o, tag="topic", cues=["name"], content=c)
            for i, (o, c) in enumerate([("D1:1", "a"), ("D1:1", "b"), ("D1:2", "c")])
        ]
        self.qa = dict(category=1, question="q", evidence=["D1:1", "D1:2"])
        self.valid = {"D1:1", "D1:2", "D1:3"}
        vectors = {"q": [1., 0.], "a": [1., 0.], "b": [0., 1.], "c": [-1., 0.]}
        for node, key in zip(self.nodes, "bca"):
            vectors[views(node)["ctc"]] = vectors[key]
        self.vectors = {k: np.array(v) for k, v in vectors.items()}

    def test_equal_budget_and_origin_deduplication(self):
        routes = next(rankings(["q"], self.nodes, self.vectors))
        self.assertEqual(routes, {"content": [0, 1, 2], "ctc": [2, 0, 1], "union": [0, 2, 1]})
        row = audit_one("conv-42", 0, self.qa, self.valid, self.nodes, routes["content"])
        self.assertEqual(metrics([row], 2)["hits"], 1)
        self.assertEqual(metrics([row], 2)["complete_questions"], 0)
        self.assertEqual(summarize([row], False)["main"]["min_k_for_all_indexed"], 3)
        self.assertEqual(metrics([row], 10)["mean_candidates"], 3)

    def test_missing_and_invalid_are_not_search_errors(self):
        q = dict(self.qa, evidence=["D", "D1:3", "D1:2", "D1:2"])
        row = audit_one("conv-42", 1, q, self.valid, self.nodes, [0, 1, 2])
        self.assertEqual(row["invalid"], ["D"])
        self.assertEqual(row["absent"], ["D1:3"])
        self.assertEqual(metrics([row], 1)["search_misses"], 1)
        self.assertEqual(metrics([row], 3)["strict_recall"], 1 / 3)
        self.assertEqual(metrics([row], 3)["indexed_recall"], 1)
        self.assertEqual(metrics([row], 3)["complete_questions"], 0)

    def test_export_separates_labels_and_adversarial_questions(self):
        case = dict(qa=[self.qa, dict(self.qa, category=5, evidence=["D1:2"])],
                    conversation={"session_1": [{"dia_id": i} for i in self.valid]})
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            rows = list(evaluate({"conv-42": case}, {"conv-42": {"full": self.nodes}},
                                 self.vectors, out))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["ranked_ids"], rows[3]["ranked_ids"])
            self.assertEqual(set(rows[0]), {"sample", "question_index", "question",
                                            "bank", "route", "ranked_ids"})
            with gzip.open(out / "recall_evidence.jsonl.gz", "rt") as stream:
                self.assertEqual(len(list(stream)), 6)
            report = json.loads((out / "recall_summary.json").read_text())
            summary = report["results"]["full/union"]
            self.assertEqual(summary["main"]["ceiling"]["questions"], 1)
            self.assertEqual(summary["adversarial"]["ceiling"]["questions"], 1)
            self.assertEqual(summary["main"]["min_k_for_all_indexed"], 2)
