import json
import random
import unittest
from collections import Counter

from utility.build_retrieve_lifecycle_data import CONTENT, EXPAND, Graph, decide, node_ids


class RetrieveTraceTest(unittest.TestCase):
    def setUp(self):
        self.g = Graph({
            f"D1:{i}-1": dict(id=f"D1:{i}-1", origin=f"D1:{i}", cues=["Alex"],
                              tag=tag, text=f"fact {i}", raw_text=f"Alex:message {i}",
                              time="2023-05-01")
            for i, tag in enumerate(["school", "sport", "work", "art", "music"], 1)
        })
        self.trace = dict(sample_id="conv-26", question_id=1, category=4,
                          question="Where does Alex study?", events=[])
        self.path = dict(kind="event_by_tag", cue="Alex", tag="school",
                         returned_content_ids=["D1:1-1"], selection="tool_request")

    def build(self, events):
        for seq, e in enumerate(events, 1):
            e.update(seq=seq, phase="navigation", round=1)
        self.trace["events"] = events
        return list(decide(self.trace, dict(evidence=["D1:1"]), self.g, random.Random(7), Counter()))

    def test_roles_and_state_boundary(self):
        msgs = [dict(role="user", content=json.dumps({"key_sentences": ["earlier"]})),
                dict(role="assistant", content="hidden"),
                dict(role="user", content="final tool round")]
        events = [dict(kind="round_start", visible_messages=msgs), self.path,
                  dict(kind="tool_result", observation="D1:1-1:Alex:message 1")]
        rows = self.build(events)
        for op in (CONTENT, EXPAND):
            choices = [r for r in rows if r["operation"] == op]
            self.assertEqual(len(choices), 3)
            self.assertEqual(sum(r["supervision"]["weak_label"] for r in choices), 1)
            self.assertEqual(len({r["inputs"]["candidate"]["tag"] for r in choices}), 3)
            for r in choices:
                self.assertEqual(r["inputs"]["visible_evidence"], ["earlier"])
                self.assertEqual(r["inputs"]["explored_paths"], [])
                if op == EXPAND:
                    self.assertEqual(set(r["inputs"]["candidate"]), {"cue", "tag"})

    def test_origin_reference_alone_is_not_a_returned_node(self):
        self.assertEqual(node_ids("D1:1:2023-05-01", self.g), [])
        self.assertEqual(node_ids("D1:1:Alex:message 1", self.g), ["D1:1-1"])

    def test_unbound_edge_rejected(self):
        with self.assertRaises(ValueError):
            self.build([dict(self.path, tag="work")])

    def test_never_pad_with_protected_paths(self):
        self.trace["support_origins"] = ["D1:2", "D1:3", "D1:4"]
        self.assertEqual(self.build([self.path]), [])

    def test_observed_unrelated_path_is_not_an_automatic_positive(self):
        self.assertEqual(self.build([dict(self.path, tag="art", returned_content_ids=["D1:4-1"])]), [])
