import unittest
from unittest.mock import Mock

import torch

from utility import build_history_contrasts as b
from utility import retrieve_acd as acd
from utility import train_history_contrasts as ctl


def row(text, i=0, action="SELECT"):
    candidate = dict(time="2022-01-01", content=text)
    x = dict(question="Which books?", candidate=candidate, visible_evidence=[], explored_paths=[])
    return dict(operation=b.CONTENT, group_id="conv-30/q0001/g", option=i, question_id=1,
                sample_id="conv-30", inputs=x, judgment=dict(action=action))


class ContrastTest(unittest.TestCase):
    def test_controlled_initial_history(self):
        pos, neg = row("Book"), row("Song", 1, "SKIP")
        pair = b.contrast(pos, b.defaultdict(list), {"conv-30": [neg]}, {},
                          {b.key(pos): "D1:1-1", b.key(neg): "D1:2-1"})
        b.validate(pair, pos)
        self.assertFalse(pos["inputs"]["visible_evidence"])
        self.assertEqual(pair["before"]["visible_evidence"], [neg["inputs"]["candidate"]])
        self.assertNotIn("judgment", pair["after"])
        pair["after"]["explored_paths"] = [["changed", "path"]]
        with self.assertRaises(ValueError):
            b.validate(pair, pos)

    def test_true_transition_requires_positive_before(self):
        pos = row("Book")
        x = pos["inputs"]
        x["visible_evidence"] = [row("Earlier")["inputs"]["candidate"]]
        y = dict(x, visible_evidence=x["visible_evidence"] + [x["candidate"]])
        ids = {b.key(pos): "D1:1-1"}
        events = {("conv-30", 1, "D1:1-1"): [(1, 2, x, ["D1:2-1"]),
                                              (2, 6, y, ["D1:2-1", "D1:1-1"])]}
        self.assertIsNone(b.real_pair(pos, ids, events, {}))
        p = b.real_pair(pos, ids, events, {b.fingerprint(x): {True}})
        b.validate(p, pos)
        self.assertEqual(p["source"], "trace")
        labels = {b.fingerprint(x): {True}, b.fingerprint(y): {True}}
        self.assertIsNone(b.real_pair(pos, ids, events, labels))
        with self.assertRaises(ValueError):
            b.validate(p, dict(pos, sample_id="conv-47"))

    def test_label_free_pair_gradient(self):
        logits = torch.zeros(4, requires_grad=True)
        ctl.sign_loss(logits).backward()
        self.assertEqual(logits.grad.sign().tolist(), [-1, 1, -1, 1])
        report = ctl.fit_report([dict(source=s) for s in ["trace"]*2 + ["counterfactual"]*2],
                                [(1, 0), (0, 0), (0, 0), (-1, 0)])
        self.assertEqual(report["trace"]["joint"], 1)
        self.assertEqual(report["counterfactual"]["joint"], 0)

    def test_prompt_visibility(self):
        x = row("Book")["inputs"]
        x["explored_paths"] = [["cue", "tag"]]
        x["visible_evidence"] = [row("History")["inputs"]["candidate"]]
        query, candidate = acd.documents(x)
        self.assertIn("History", query)
        self.assertIn("cue", query)
        self.assertIn("Book", candidate)
        with self.assertRaises(ValueError):
            acd.documents(dict(x, gold="secret"))
        tok = Mock()
        acd.encode("C", tok, x)
        self.assertEqual(tok.call_args.args, (query, candidate))
        self.assertFalse(tok.call_args.kwargs["truncation"])
        acd.encode("D", tok, x)
        message = tok.apply_chat_template.call_args.args[0][0]
        self.assertEqual(message["content"], query + "\n" + candidate)
        self.assertFalse(tok.call_args.kwargs["truncation"])


if __name__ == "__main__":
    unittest.main()
