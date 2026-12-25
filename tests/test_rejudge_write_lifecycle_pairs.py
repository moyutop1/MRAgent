import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from utility.rejudge_write_lifecycle_pairs import (
    build_pairs,
    JUDGE_POLICY_VERSION,
    POLICY_INSTRUCTIONS,
    POLICY_PROMPT_SHA256,
    payload_sha256,
    rejudge_pair,
    seed_unchanged_pairs,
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
    if exact_cue:
        memory_state.append({
            "cues": ["tea"], "tag": "Preference", "content": "A likes tea."
        })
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
            "content_decision": decision(natural_tag_delta),
        },
        "counterfactual": {
            "cue_decisions": [{"cue_index": 0, **decision(counter_delta)}],
            "content_decision": decision(counter_tag_delta),
        },
    }


class PairedRejudgeTests(unittest.TestCase):
    def test_policy_makes_tag_content_independent_and_rejects_counts(self):
        self.assertIn("judged independently", POLICY_INSTRUCTIONS)
        self.assertIn("do not use graph", POLICY_INSTRUCTIONS)
        self.assertNotIn("conditioned only on Cues", POLICY_INSTRUCTIONS)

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
        value["natural"]["content_decision"]["reason"] = (
            "The grounded Tag+Content is not an exact duplicate and adds a "
            "modest distinct gratitude retrieval point."
        )
        normalized = validate_paired_judgment(natural, counter, value)
        self.assertEqual(
            normalized["natural"]["content_decision"]["delta_utility"],
            0.3,
        )

    def test_no_exact_duplicate_is_not_an_affirmative_duplicate_claim(self):
        for reason in (
            "Grounded content adds distinct information, with no exact duplicate pair present.",
            "No exact duplicate was found in the visible state.",
            "The cue adds a new access path without an exact duplicate.",
        ):
            with self.subTest(reason=reason):
                value = paired_judgment()
                value["natural"]["content_decision"]["reason"] = reason
                result = validate_paired_judgment(group("natural"), group("hard_distractor"), value)
                self.assertEqual(result["natural"]["content_decision"]["reason"], reason)

    def test_duplicate_negation_does_not_override_independent_rejections(self):
        for reason, exact, error in (
            ("No exact duplicate, but it adds no retrieval value.", False, "contradicts its reason"),
            ("No exact duplicate Cue, but Content is an exact duplicate.", False, "contradicts its reason"),
            ("No exact duplicate pair present.", True, "positive delta to an exact duplicate"),
        ):
            with self.subTest(reason=reason):
                value = paired_judgment()
                value["natural"]["content_decision"]["reason"] = reason
                with self.assertRaisesRegex(ValueError, error):
                    validate_paired_judgment(
                        group("natural", exact_tag_content=exact), group("hard_distractor"), value
                    )

    def test_rejects_positive_delta_for_stated_exact_duplicate(self):
        natural = group("natural")
        counter = group("hard_distractor")
        value = paired_judgment()
        value["natural"]["content_decision"]["reason"] = (
            "The proposal is an exact duplicate."
        )
        with self.assertRaisesRegex(ValueError, "contradicts its reason"):
            validate_paired_judgment(natural, counter, value)

    def test_rejects_unknown_counterfactual_variant(self):
        with self.assertRaisesRegex(ValueError, "unsupported state_variant"):
            build_pairs([group("natural"), group("mystery")])

    def test_validation_retry_receives_exact_failure_feedback(self):
        natural = group("natural")
        counter = group("exact_coverage", exact_cue=True)
        responses = [
            paired_judgment(counter_delta=0.1),
            paired_judgment(counter_delta=-0.1),
        ]

        class Completions:
            def __init__(self):
                self.requests = []

            def create(self, **request):
                self.requests.append(request)
                value = responses[len(self.requests) - 1]
                message = SimpleNamespace(content=json.dumps(value))
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        completions = Completions()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        args = SimpleNamespace(
            model="deepseek-chat", max_tokens=6000,
            validation_retries=1, provider="deepseek",
        )
        natural_row, counter_row = rejudge_pair(client, natural, counter, args)
        self.assertEqual(len(completions.requests), 2)
        feedback = completions.requests[1]["messages"][-1]["content"]
        self.assertIn("Validator error", feedback)
        self.assertIn("positive delta to an exact relation", feedback)
        self.assertEqual(
            counter_row["judgment"]["cue_decisions"][0]["delta_utility"],
            -0.1,
        )
        self.assertEqual(natural_row["judge_policy_version"], JUDGE_POLICY_VERSION)

    def test_seeds_only_identical_paired_payloads(self):
        natural = group("natural")
        counter = group("hard_distractor")
        judgments = paired_judgment()
        fingerprint = payload_sha256(natural, counter)
        common = {
            "judge_provider": "deepseek",
            "judge_model": "deepseek-chat",
            "judge_policy_version": JUDGE_POLICY_VERSION,
            "judge_prompt_sha256": POLICY_PROMPT_SHA256,
            "pair_payload_sha256": fingerprint,
        }
        old_rows = [
            {**natural, **common, "judgment": judgments["natural"]},
            {**counter, **common, "judgment": judgments["counterfactual"]},
        ]
        args = SimpleNamespace(provider="deepseek", model="deepseek-chat")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            seed = root / "old.jsonl"
            seed.write_text(
                "".join(json.dumps(row) + "\n" for row in old_rows),
                encoding="utf-8",
            )
            output = root / "seeded.jsonl"
            count = seed_unchanged_pairs(
                output, [(natural, counter)], seed, args
            )
            self.assertEqual(count, 1)
            self.assertEqual(len(output.read_text().splitlines()), 2)

            changed_natural = dict(natural)
            changed_natural["source"] = {
                **natural["source"],
                "image_caption": "a new source image",
            }
            changed_counter = dict(counter)
            changed_counter["source"] = changed_natural["source"]
            changed_output = root / "changed.jsonl"
            count = seed_unchanged_pairs(
                changed_output,
                [(changed_natural, changed_counter)],
                seed,
                args,
            )
            self.assertEqual(count, 0)
            self.assertFalse(changed_output.exists())


if __name__ == "__main__":
    unittest.main()
