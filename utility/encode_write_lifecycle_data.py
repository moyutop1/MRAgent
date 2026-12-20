"""Embed finalized lifecycle JSONL once and save an indexed training bundle."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utility.write_lifecycle_encoding import (
    build_bundle_from_compact,
    compact_structured_record,
    iter_jsonl,
    structured_text_record,
)


def atomic_torch_save(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_cache(path: Path, provider: str, model: str) -> tuple[list[str], list[np.ndarray]]:
    if not path.exists():
        return [], []
    cache = torch.load(path, map_location="cpu", weights_only=False)
    if cache.get("provider") != provider or cache.get("model") != model:
        raise ValueError(
            f"cache provider/model is {cache.get('provider')}/{cache.get('model')}, "
            f"requested {provider}/{model}; use another --cache path"
        )
    texts = list(cache.get("texts") or [])
    vectors = np.asarray(cache.get("vectors"), dtype=np.float32)
    if len(texts) != len(vectors):
        raise ValueError("embedding cache text/vector lengths differ")
    return texts, [vector for vector in vectors]


def save_cache(
    path: Path, provider: str, model: str,
    texts: list[str], vectors: list[np.ndarray],
) -> None:
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.empty((0, 0), np.float32)
    atomic_torch_save({
        "provider": provider,
        "model": model,
        "texts": texts,
        "vectors": matrix,
    }, path)


def embed_missing(
    all_texts: list[str], cache_path: Path, batch_size: int,
    retries: int, provider: str, model: str, cache_every: int,
) -> np.ndarray:
    cached_texts, cached_vectors = load_cache(cache_path, provider, model)
    if len(cached_texts) != len(set(cached_texts)):
        raise ValueError("embedding cache contains duplicate texts")
    cached_by_text = dict(zip(cached_texts, cached_vectors))
    vectors = [cached_by_text.get(text) for text in all_texts]
    missing_indices = [
        index for index, vector in enumerate(vectors) if vector is None
    ]
    reused = len(all_texts) - len(missing_indices)

    def save_union_cache() -> None:
        # Preserve cached texts belonging only to another split. Otherwise a
        # train -> validation -> test sequence would repeatedly embed texts
        # that disappear when the smaller validation cache is saved.
        union = dict(cached_by_text)
        union.update(
            (text, vector) for text, vector in zip(all_texts, vectors)
            if vector is not None
        )
        ordered = list(cached_texts)
        ordered.extend(
            text for text, vector in zip(all_texts, vectors)
            if vector is not None and text not in cached_by_text
        )
        save_cache(
            cache_path, provider, model, ordered,
            [union[text] for text in ordered],
        )
    if not missing_indices:
        print(f"embedding cache complete: {len(all_texts)} texts")
        return np.stack(vectors).astype(np.float32)
    if reused:
        print(f"embedding cache reused by text: {reused}/{len(all_texts)}")

    # Import only after environment variables have been read by the process.
    from llm.rag_utils import get_embeddings

    batches_since_cache = 0
    for start in range(0, len(missing_indices), batch_size):
        batch_indices = missing_indices[start:start + batch_size]
        batch = [all_texts[index] for index in batch_indices]
        last_error = None
        for attempt in range(retries + 1):
            try:
                encoded = np.asarray(get_embeddings(batch), dtype=np.float32)
                if encoded.ndim != 2 or encoded.shape[0] != len(batch):
                    raise ValueError(
                        f"provider returned shape {encoded.shape} for {len(batch)} texts"
                    )
                for index, vector in zip(batch_indices, encoded):
                    vectors[index] = vector
                batches_since_cache += 1
                if (
                    batches_since_cache >= cache_every
                    or start + len(batch_indices) == len(missing_indices)
                ):
                    save_union_cache()
                    batches_since_cache = 0
                completed_count = sum(vector is not None for vector in vectors)
                print(f"embedded={completed_count}/{len(all_texts)}")
                break
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2**attempt, 8))
        else:
            if batches_since_cache:
                save_union_cache()
            raise RuntimeError(
                f"embedding missing batch starting at {start} failed after "
                f"{retries + 1} "
                f"attempts: {type(last_error).__name__}: {last_error}"
            )
    return np.stack(vectors).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Encode lifecycle WRITE JSONL with one shared embedding matrix."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--cache-every", type=int, default=5,
        help="Persist the resumable embedding cache every N successful batches.",
    )
    parser.add_argument("--weight-mode", choices=("none", "sqrt", "raw"), default="sqrt")
    parser.add_argument("--weight-cap", type=float, default=5.0)
    parser.add_argument("--storage-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--neighbor-k", type=int, default=8)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"),
        help="Encode only this conversation-disjoint finalized split.",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.cache_every < 1 or args.neighbor_k < 1:
        raise ValueError("batch-size, cache-every, and neighbor-k must be positive")

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ModuleNotFoundError:
        # Explicitly exported variables remain sufficient in minimal runtimes.
        pass

    provider = os.getenv("EMBEDDING_PROVIDER", "local")
    if provider == "openrouter":
        if not os.getenv("OPENROUTER_API_KEY"):
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouter embeddings")
        model = os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-large")
    elif provider == "local":
        model = os.getenv("LOCAL_EMBEDDING_MODEL", "/autodl-pub/models/bge-large-en-v1.5")
    else:
        model = os.getenv("OFOX_EMBEDDING_MODEL", "text-embedding-3-large")

    # A finalized lifecycle JSONL contains heavily repeated memory states.  A
    # 187 MB file can expand beyond 2 GB when all raw dictionaries are kept.
    # Convert one row at a time, intern its text, and immediately release both
    # the raw and verbose structured object graphs.
    records = []
    texts = []
    text_to_index = {}
    for count, row in enumerate(iter_jsonl(args.input), start=1):
        if args.split and row.get("split") != args.split:
            continue
        structured = structured_text_record(row)
        records.append(compact_structured_record(structured, texts, text_to_index))
        if count % 1000 == 0:
            print(f"structured={count}")
    if not records:
        raise ValueError("input contains no finalized records")
    output = Path(args.output)
    cache = Path(args.cache) if args.cache else output.with_suffix(output.suffix + ".embeddings.pt")
    print(
        f"records={len(records)} unique_texts={len(texts)} "
        f"provider={provider} model={model} cache={cache}"
    )
    embeddings = embed_missing(
        texts, cache, args.batch_size, args.retries, provider, model,
        args.cache_every,
    )
    bundle = build_bundle_from_compact(
        records, embeddings, texts, provider, model,
        weight_mode=args.weight_mode,
        weight_cap=args.weight_cap,
        storage_dtype=torch.float16 if args.storage_dtype == "float16" else torch.float32,
        neighbor_k=args.neighbor_k,
    )
    atomic_torch_save(bundle, output)
    print(f"saved: {output}")
    print(
        f"embedding_dim={bundle['embedding_dim']} input_dim={bundle['input_dim']} "
        f"counts={bundle['counts']} weight_config={bundle['weight_config']}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
