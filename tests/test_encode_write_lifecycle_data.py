import tempfile
import sys
import types
import unittest
from pathlib import Path

import numpy as np

from unittest.mock import patch

from utility.encode_write_lifecycle_data import embed_missing, load_cache, save_cache


class EncodeWriteLifecycleDataTests(unittest.TestCase):
    def test_cache_reuses_vectors_by_text_after_inventory_reorder(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache.pt"
            texts = ["first", "second", "third"]
            vectors = [
                np.asarray([1.0, 0.0], dtype=np.float32),
                np.asarray([0.0, 1.0], dtype=np.float32),
                np.asarray([0.5, 0.5], dtype=np.float32),
            ]
            save_cache(cache, "fake", "fake-model", texts, vectors)
            reordered = ["third", "first", "second"]
            matrix = embed_missing(
                reordered, cache, batch_size=2, retries=0,
                provider="fake", model="fake-model", cache_every=1,
            )
            np.testing.assert_array_equal(matrix[0], vectors[2])
            np.testing.assert_array_equal(matrix[1], vectors[0])
            np.testing.assert_array_equal(matrix[2], vectors[1])

    def test_cache_save_preserves_texts_from_other_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache.pt"
            save_cache(
                cache, "fake", "fake-model", ["train-only"],
                [np.asarray([1.0, 0.0], dtype=np.float32)],
            )
            fake_module = types.ModuleType("llm.rag_utils")
            fake_module.get_embeddings = lambda texts: np.asarray(
                [[0.0, 1.0] for _ in texts], dtype=np.float32
            )
            with patch.dict(sys.modules, {"llm.rag_utils": fake_module}):
                embed_missing(
                    ["validation-only"], cache, batch_size=1, retries=0,
                    provider="fake", model="fake-model", cache_every=1,
                )
            texts, _ = load_cache(cache, "fake", "fake-model")
            self.assertEqual(texts, ["train-only", "validation-only"])

    def test_partial_batch_cache_excludes_not_yet_embedded_texts(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache.pt"
            fake_module = types.ModuleType("llm.rag_utils")
            fake_module.get_embeddings = lambda texts: np.asarray(
                [[float(len(text)), 1.0] for text in texts], dtype=np.float32
            )
            with patch.dict(sys.modules, {"llm.rag_utils": fake_module}):
                matrix = embed_missing(
                    ["first", "second", "third"], cache,
                    batch_size=1, retries=0, provider="fake",
                    model="fake-model", cache_every=1,
                )
            cached_texts, cached_vectors = load_cache(
                cache, "fake", "fake-model"
            )
            self.assertEqual(cached_texts, ["first", "second", "third"])
            np.testing.assert_array_equal(cached_vectors, matrix)


if __name__ == "__main__":
    unittest.main()
