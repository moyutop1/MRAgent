import tempfile
import unittest
from pathlib import Path

import numpy as np

from utility.encode_write_lifecycle_data import embed_missing, save_cache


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


if __name__ == "__main__":
    unittest.main()
