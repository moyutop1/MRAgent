import unittest

from utility.rejudge_write_lifecycle_pairs import (
    build_pairs,
    validate_paired_judgment,
)
from utility.write_lifecycle_data import FACTOR_NAMES


def scores(value=0.75):
    return {name: value for name in FACTOR_NAMES}


def decision(delta, grounding=0.8, reason="adds distinct retrieval access"):
    values = scores()
    values["grounding"] = grounding
    return {
        "scores": values,
        "delta_utility": delta,
        "reason": reason,
    }


def group(state_variant, exact_cue=False, exact_tag_content=False):
    memory_state = []
    if exact_tag_content:
        memory_state.append({"tag": "Preference", "content": "A likes tea."})
    return {
        "group_id": f"conv-1:D1:1-1:STATE:{state_variant}",
        "state_variant": state_variant,
        "source": {
            "origin": "D1:1",
            "speaker": "A",
            "text": "A likes tea.",
            "context": [],
        },
        "proposal": {
            "memory_id": "conv-1:D1:1-1",
            "origin": "D1:1",
            "conversation_time": "2024-01-01",
            "cues": ["tea"],
            "tag": "Preference",
            "content": "A likes tea.",
            "cue_graph_features": [{
                "cue": "tea",
                "cue_tag_exact_exists": exact_cue,
                "cue_tag_content_max_similarity": 1.0 if exact_cue else 0.0,
            }],
        },
        "memory_state": memory_state,
        "state_summary": {"full_memory_count": len(memory_state)},
    }


def paired_judgment(
    natural_delta=0.4,
    counter_delta=-0.2,
    natural_tag_delta=0.3,
    counter_tag_delta=-0.1,
):
    return {
        "natural": {
            "cue_decisions": [{"cue_index": 0, **decision(natural_delta)}],
            "tag_content_decision": decision(natural_tag_delta),
        },
        "counterfactual": {
            "cue_decisions": [{"cue_index": 0, **decision(counter_delta)}],
            "tag_content_decision": decision(counter_tag_delta),
        },
    }


class PairedRejudgeTests(unittest.TestCase):
    def test_accepts_consistent_pair_and_builds_roles(self):
        natural = group("natural")
        counter = group("hard_distractor")
        pairs = build_pairs([counter, natural])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][0]["state_variant"], "natural")
        normalized = validate_paired_judgment(
            natural, counter, paired_judgment()
        )
        self.assertEqual(normalized["natural"]["cue_decisions"][0]["delta_utility"], 0.4)

    def test_rejects_positive_exact_cue_relation(self):
        natural = group("natural")
        counter = group("exact_coverage", exact_cue=True)
        with self.assertRaisesRegex(ValueError, "positive delta to an exact relation"):
            validate_paired_judgment(
                natural, counter, paired_judgment(counter_delta=0.1)
            )

    def test_rejects_positive_exact_tag_content_duplicate(self):
        natural = group("natural")
        counter = group("exact_coverage", exact_tag_content=True)
        with self.assertRaisesRegex(ValueError, "positive delta to an exact duplicate"):
            validate_paired_judgment(
                natural, counter, paired_judgment(counter_tag_delta=0.1)
            )

    def test_rejects_grounding_that_changes_with_memory_state(self):
        natural = group("natural")
        counter = group("hard_distractor")
        value = paired_judgment()
        value["counterfactual"]["cue_decisions"][0]["scores"]["grounding"] = 0.9
        with self.assertRaisesRegex(ValueError, "grounding changed"):
            validate_paired_judgment(natural, counter, value)

    def test_rejects_positive_delta_with_nonpositive_reason(self):
        natural = group("natural")
        counter = group("hard_distractor")
        value = paired_judgment()
        value["natural"]["cue_decisions"][0]["reason"] = (
            "The cue is grounded but adds no retrieval value."
        )
        with self.assertRaisesRegex(ValueError, "contradicts its reason"):
            validate_paired_judgment(natural, counter, value)

    def test_accepts_positive_delta_when_existing_cue_adds_new_relation(self):
        natural = group("natural")
        counter = group("hard_distractor")
        reasons = (
            "Grounded cue already exists but the new Pride relation adds some distinct access.",
            "Grounded cue already exists with an edge, so the new relation adds only modest distinct access.",
        )
        for reason in reasons:
            with self.subTest(reason=reason):
                value = paired_judgment()
                value["natural"]["cue_decisions"][0]["reason"] = reason
                normalized = validate_paired_judgment(natural, counter, value)
                self.assertEqual(
                    normalized["natural"]["cue_decisions"][0]["delta_utility"],
                    0.4,
                )

    def test_accepts_positive_delta_when_reason_denies_exact_duplicate(self):
        natural = group("natural")
        counter = group("hard_distractor")
        value = paired_judgment()
        value["natural"]["tag_content_decision"]["reason"] = (
            "The grounded Tag+Content is not an exact duplicate and adds a "
            "modest distinct gratitude retrieval point."
        )
        normalized = validate_paired_judgment(natural, counter, value)
        self.assertEqual(
            normalized["natural"]["tag_content_decision"]["delta_utility"],
            0.3,
        )

    def test_rejects_positive_delta_for_stated_exact_duplicate(self):
        natural = group("natural")
        counter = group("hard_distractor")
        value = paired_judgment()
        value["natural"]["tag_content_decision"]["reason"] = (
            "The proposal is an exact duplicate."
        )
        with self.assertRaisesRegex(ValueError, "contradicts its reason"):
            validate_paired_judgment(natural, counter, value)

    def test_rejects_unknown_counterfactual_variant(self):
        with self.assertRaisesRegex(ValueError, "unsupported state_variant"):
            build_pairs([group("natural"), group("mystery")])


if __name__ == "__main__":
    unittest.main()
