import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from utility import retrieve_v18 as v18
from utility import run_retrieve_v17 as runner
from utility import train_retrieve_v1 as train
from utility.retrieve_loop import CueGraph, LocalEvaluator, retrieve


class TransferTests(unittest.TestCase):
    def test_subqueries_only_retarget_fit_history(self):
        rows, plans = [], []
        for i in range(29):
            gid = f"conv-26/q{i:04}/0001"
            inputs = dict(question="original", visible_evidence=[dict(content="known", time="2020-01-01")],
                          explored_paths=[])
            plans.append(dict(group_id=gid, round=2, plan_seq=1, query=f"query {i%20}",
                              targets=[[.4, "direct", [.5] * 7]] * 3))
            for j in range(3):
                rows.append(dict(group_id=gid, sample_id="conv-26", operation="RETRIEVE_EXPAND",
                                 round=2, seq=2, option=j, inputs=dict(inputs, candidate=dict(cue="x", tag=str(j)))))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "subqueries.jsonl"
            path.write_text("".join(json.dumps(p) + "\n" for p in plans), encoding="utf8")
            with self.assertRaises(ValueError):
                v18.subqueries(path, rows)
            with patch.object(v18, "SUBQUERY_SHA", v18.hashlib.sha256(path.read_bytes()).hexdigest()):
                result = v18.subqueries(path, rows)
                self.assertEqual(rows[0]["inputs"]["question"], "original")
                self.assertEqual(result[0]["inputs"]["question"], "query 0")
                self.assertEqual(result[0]["judgment"]["action"], "EXPAND")
                for bad in [dict(sample_id="conv-47"), dict(seq=1), dict(round=1)]:
                    with self.assertRaises(ValueError):
                        v18.subqueries(path, [dict(rows[0], **bad), *rows[1:]])

    def test_launcher_only_b(self):
        with patch.object(sys, "argv", ["run", "--v18-b", "--check-only"]), patch.object(
                runner.subprocess, "run") as run:
            runner.main()
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertEqual(Path(cmd[cmd.index("--output") + 1]).name, "B")
        self.assertEqual(cmd[cmd.index("--miss-ratio") + 1], "1")
        self.assertIn("--v18-write", cmd)
        self.assertIn("--reference-replay", cmd)

    def test_unified_launcher_checks_each_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("retrieve.pt", "write.pt")]
            for path in paths:
                path.touch()
            argv = ["run", "--v19", "--check-only", "--retrieve-checkpoint", str(paths[0]),
                    "--write-control", "--write-checkpoint", str(paths[1])]
            with patch.object(sys, "argv", argv), patch.object(runner.subprocess, "run") as run:
                runner.main()
            self.assertEqual(run.call_count, 2)
            for call, flag, path in zip(run.call_args_list, ("--v19-retrieve", "--v19-write"), paths):
                cmd = call.args[0]
                self.assertEqual(cmd[cmd.index(flag) + 1], str(path.resolve()))
                self.assertEqual(cmd[cmd.index("--miss-ratio") + 1], "2")
                self.assertIn("--reference-replay", cmd)
                self.assertIn("--balanced-content", cmd)

    def test_transfer(self):
        source = v18.LifecycleUtilityModel(**v18.WRITE_CONFIG)
        ck = dict(config=source.checkpoint_config(), model_state=source.state_dict(),
                  schema_version="write-lifecycle-checkpoint-v5", epoch=6, train_loss=0.26604063003472417,
                  embedding_provider="local", embedding_model=str(train.SNAPSHOT),
                  training_sample_ids=train.CONVERSATIONS, flip_sampling=v18.SAMPLING,
                  field_role_ids=train.FIELD_ROLE_IDS, relation_state_ids=v18.RELATION_STATE_IDS,
                  factor_names=train.FACTOR_NAMES)
        ck["config"].pop("utility_inputs")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.pt"
            torch.save(ck, path)
            shared, info = v18.load_write(path)
            for bad in [dict(epoch=7), dict(embedding_provider="other"),
                        dict(training_sample_ids=(*train.CONVERSATIONS, "conv-49"))]:
                torch.save(dict(ck, **bad), path)
                with self.assertRaises(ValueError):
                    v18.load_write(path)
        target = v18.LifecycleUtilityModel(394, comparison="field", structural_dim=8,
                                            relation_state_count=6, cue_relation_state_count=None)
        fresh = target.relation_head.weight.detach().clone()
        v18.initialize(target.requires_grad_(False), shared)
        self.assertTrue(all(p.requires_grad for p in target.parameters()))
        self.assertTrue(torch.equal(fresh, target.relation_head.weight))
        self.assertEqual(info["arm"], "B")
        self.assertTrue(torch.equal(source.input_projection.weight, target.input_projection.weight))
        with self.assertRaises(ValueError):
            v18.initialize(target, {})

    def test_unlabelled_live_batches(self):
        ev = LocalEvaluator.__new__(LocalEvaluator)
        ev.device = "cpu"
        ev.embed = lambda texts: torch.ones(len(texts), 384) / 384**.5
        ev.model = v18.LifecycleUtilityModel(394, hidden_dim=24, comparison="field", structural_dim=8,
                                             relation_state_count=6, cue_relation_state_count=None).eval()
        self.assertEqual(len(ev.rank("q", list("abcdefghijkl"), 10)), 10)
        self.assertEqual(len(ev.score(0, "q", [dict(cue="x", tag="t")], [], [])), 1)
        nodes = [dict(content=t, time="2022-01-03") for t in ["a", "b"]]
        self.assertEqual(len(ev.score(1, "q2", nodes, nodes[:1], [("x", "t")])), 2)


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.graph = CueGraph({s: dict(cues=["x"], tag=t, text=s, time="2020-01-01")
                               for s, t in zip("abcde", "11223")})
        self.seen = []

    def rank(self, question, cues, k):
        self.seen.append(question)
        return cues[:k]

    def score(self, op, question, candidates, evidence, paths):
        if op == 0:
            self.assertTrue(all(set(c) == {"cue", "tag"} for c in candidates))
            return [{"1": 1, "2": .9, "3": .8 if question == "q2" else 0}[c["tag"]]
                    for c in candidates]
        # First path yields no evidence. Accept c and then d becomes redundant.
        scores = {"q1": {"c": .9, "d": .8 if not evidence else 0},
                  "q2": {"b": .7}, "q3": {"e": .8}}
        return [scores[question].get(c["content"], -.2) for c in candidates]

    def test_cached_reconsideration_and_rescore(self):
        states = []

        def planner(state):
            states.append(state)
            if len(states) == 3:
                return dict(action="ANSWER", answer="done", evidence_ids=["e"])
            return dict(action="SEARCH", next_question="q" + str(len(states)+1))

        result = retrieve("q1", self.graph, self, planner)
        self.assertEqual(self.seen, ["q1", "q2", "q3"])
        self.assertEqual(states[0]["expanded"], [("x", "1"), ("x", "2")])
        self.assertEqual([r["new_evidence"] for r in result["rounds"]], [1, 1, 1])
        self.assertEqual([v["id"] for v in result["evidence"]], ["c", "b", "e"])
        self.assertEqual(result["stop"], "answered")
        self.assertFalse(any("returned" in json.dumps(s) for s in states))
        self.assertEqual(len(states[-1]["expanded"]), 3)
        self.assertEqual(states[-1]["original"], "q1")

    def test_no_growth_and_limit(self):
        repeat = lambda s: dict(action="SEARCH", next_question="q1")
        result = retrieve("q1", self.graph, self, repeat)
        self.assertEqual(result["stop"], "no_new_evidence")
        self.assertEqual(len(result["rounds"]), 2)
        search = lambda s: dict(action="SEARCH", next_question=f'q{len(s["evidence"])+1}')
        result = retrieve("q1", self.graph, self, search)
        self.assertEqual(result["stop"], "round_limit")
        self.assertEqual(len(result["rounds"]), 3)
        result = retrieve("q1", self.graph, self,
                          lambda s: dict(action="ANSWER", answer="?", evidence_ids=["a"]))
        self.assertEqual(result["stop"], "invalid_answer")


if __name__ == "__main__":
    unittest.main()
