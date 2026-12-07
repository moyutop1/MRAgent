import json
import unittest
from pathlib import Path

from utility.retrieval_supervision import (
    bundle_candidates,
    enrich_bundles_with_raw_sources,
    evidence_units,
    inject_missing_gold_bundles,
    parse_origins,
)


class RetrievalSupervisionTest(unittest.TestCase):
    def test_tracked_locomo_questions_all_have_parseable_evidence(self):
        dataset_path = Path(__file__).parents[1] / "data" / "dataset_locomo.json"
        samples = json.loads(dataset_path.read_text(encoding="utf-8"))

        failures = []
        for sample in samples:
            for index, question in enumerate(sample.get("qa") or []):
                units, invalid = evidence_units(question.get("evidence"))
                if not units or invalid:
                    failures.append((sample["sample_id"], index, invalid))

        self.assertEqual(failures, [])

    def test_corrected_inference_questions_use_multi_hop_evidence(self):
        dataset_path = Path(__file__).parents[1] / "data" / "dataset_locomo.json"
        samples = json.loads(dataset_path.read_text(encoding="utf-8"))
        questions = {
            question["question"]: question
            for sample in samples
            for question in sample.get("qa") or []
        }

        self.assertEqual(
            parse_origins(questions[
                "Would Melanie be considered an ally to the transgender community?"
            ]["evidence"]),
            ["D3:2", "D3:4"],
        )
        self.assertEqual(
            parse_origins(questions[
                "Based on the conversation, did Calvin and Dave have a meeting in "
                "Boston between August and November 2023? Answer in yes or no."
            ]["evidence"]),
            ["D15:10", "D17:7", "D17:8", "D21:1", "D26:1"],
        )

    def test_preserves_composite_evidence_as_one_unit(self):
        units, invalid = evidence_units(["D8:6; D9:17"])

        self.assertEqual(invalid, [])
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]["origins"], ["D8:6", "D9:17"])

    def test_repairs_known_origin_format_and_rejects_unusable_token(self):
        self.assertEqual(parse_origins("D:11:26"), ["D11:26"])
        units, invalid = evidence_units(["D"])
        self.assertEqual(units, [])
        self.assertEqual(invalid, ["D"])

    def test_bundles_same_origin_without_losing_details(self):
        candidates = [
            {
                "node_id": "D1:2-1", "origin": "D1:2",
                "node_type": "episode", "content": "fact one",
                "raw_content": "complete raw turn", "routes": [{"type": "tag"}],
            },
            {
                "node_id": "D1:2-2", "origin": "D1:2",
                "node_type": "episode", "content": "fact two",
                "raw_content": "complete raw turn", "routes": [{"type": "topic"}],
            },
        ]

        bundles = bundle_candidates(candidates)

        self.assertEqual(len(bundles), 1)
        self.assertEqual(bundles[0]["origins"], ["D1:2"])
        self.assertEqual(bundles[0]["contents"], ["fact one", "fact two"])
        self.assertEqual(bundles[0]["raw_contents"], ["complete raw turn"])
        self.assertEqual(len(bundles[0]["routes"]), 2)

    def test_injects_missing_raw_gold_with_provenance(self):
        bundles = []
        injected = inject_missing_gold_bundles(
            bundles, ["D2:4"], {
                "D2:4": {
                    "raw_content": "Speaker: full evidence",
                    "conversation_time": "2023-01-01",
                }
            },
        )

        self.assertEqual(len(injected), 1)
        self.assertEqual(bundles[0]["origins"], ["D2:4"])
        self.assertTrue(bundles[0]["oracle_injected"])
        self.assertIn("full evidence", bundles[0]["raw_content"])

    def test_canonical_source_is_added_to_existing_bundle(self):
        bundles = bundle_candidates([{
            "node_id": "D6:10-1",
            "origin": "D6:10",
            "content": "Melanie asked Caroline a question.",
            "raw_content": "incomplete rewrite source",
        }])

        enrich_bundles_with_raw_sources(bundles, {
            "D6:10": {"raw_content": "Melanie: Charlotte's Web was my favorite."}
        })

        self.assertEqual(
            bundles[0]["raw_contents"][0],
            "Melanie: Charlotte's Web was my favorite.",
        )


if __name__ == "__main__":
    unittest.main()
