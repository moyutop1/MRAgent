"""Offline per-field late interaction for experiment C, using the v8 BGE snapshot."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ALIGNMENT_VERSION = "bge-bidirectional-maxsim-128-v1"


def field_pairs(records, n):
    # One integer per state field, in exactly the indexed bundle's flat order.
    # Unrouted fields (e.g. Cue on WRITE_CONTENT) use the zero sentinel.
    for row in records:
        candidates = {}
        for prefix in ("query", "support"):
            candidates.update(zip(row[prefix + "_role_ids"], row[prefix + "_indices"], strict=True))
        for role, index in zip(row["state_role_ids"], row["state_indices"], strict=True):
            yield 1 + n * candidates[role] + index if role in candidates else 0


def maxsim(a, b, valid_a, valid_b):
    """For each direction, measure mean and weakest best-token match."""
    dots = torch.bmm(a, b.transpose(1, 2)).float().clamp(-1, 1)

    def directed(scores, source, target):
        best = scores.masked_fill(~target[:, None, :], -2).amax(-1)
        mean = (best * source).sum(-1) / source.sum(-1).clamp_min(1)
        low = best.masked_fill(~source, 2).amin(-1)
        return mean, low

    return torch.stack((*directed(dots, valid_a, valid_b),
                        *directed(dots.transpose(1, 2), valid_b, valid_a)), -1)


@torch.inference_mode()
def encode_tokens(texts, ids, model, tokenizer, device, batch_size):
    # Store unpadded token sequences contiguously. Skip SOURCE-only texts.
    lengths = np.zeros(len(texts), dtype=np.int64)
    parts = []
    truncated = 0
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        lines = [texts[i] for i in batch]
        raw = tokenizer(lines, truncation=False, padding=False, return_length=True)
        truncated += sum(length > 128 for length in raw["length"])
        tokens = tokenizer(lines, truncation=True, max_length=128, padding=True,
                           return_special_tokens_mask=True, return_tensors="pt")
        special = tokens.pop("special_tokens_mask").bool()
        valid = tokens["attention_mask"].bool() & ~special
        if not valid.any(1).all():
            raise ValueError("empty token sequence in a visible field")
        lengths[batch] = valid.sum(1).numpy()
        outputs = model(**{k: v.to(device) for k, v in tokens.items()})
        features = F.normalize(outputs.last_hidden_state[valid.to(device)].float(), dim=-1)
        parts.append(features.half().cpu())
    print(f"unique_fields={len(ids)} truncated_at_128={truncated}")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    return torch.cat(parts).to(device=device, dtype=dtype), lengths


@torch.inference_mode()
def compute_alignment(bundle, model, tokenizer, device, batch_size=64):
    texts = bundle["embedding_texts"]
    n = len(texts)
    slots = np.fromiter(field_pairs(bundle["records"], n), dtype=np.int64)
    codes, inverse = np.unique(slots, return_inverse=True)
    result = torch.zeros(len(codes), 4, dtype=torch.float16)
    active = np.flatnonzero(codes)
    if not len(active):
        return result[torch.from_numpy(inverse)]
    a, b = np.divmod(codes[active] - 1, n)
    ids = np.union1d(a, b)
    bank, lengths = encode_tokens(texts, ids, model, tokenizer, device, batch_size)
    offsets = lengths.cumsum() - lengths
    # Bucket by both lengths to avoid a single long Content padding every Cue.
    order = np.argsort((lengths[a] // 8) * 32 + lengths[b] // 8)
    def gather(indices):
        size = lengths[indices]
        positions = torch.arange(int(size.max()), device=device)[None, :]
        valid = positions < torch.as_tensor(size, device=device)[:, None]
        starts = torch.as_tensor(offsets[indices], device=device)[:, None]
        return bank[starts + positions * valid], valid

    for start in range(0, len(order), batch_size * 4):
        idx = order[start:start + batch_size * 4]
        left, ml = gather(a[idx])
        right, mr = gather(b[idx])
        result[torch.from_numpy(active[idx])] = maxsim(left, right, ml, mr).half().cpu()
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite token matches")
    print(f"matched_pairs={len(active)} field_slots={len(slots)}")
    return result[torch.from_numpy(inverse)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.data.resolve() == args.output.resolve() or args.batch_size < 1:
        parser.error("choose a different output and a positive batch size")
    bundle = torch.load(args.data, map_location="cpu", weights_only=False)
    if "token_alignment" in bundle:
        parser.error("expected an original v8 bundle")
    if {r["split"] for r in bundle["records"]} not in ({"train"}, {"validation"}):
        parser.error("use a pure train or validation split")
    snapshot = Path(bundle["embedding_model"])
    if (bundle["embedding_provider"] != "local" or not snapshot.is_dir()
            or snapshot.parent.name != "snapshots"
            or snapshot.parent.parent.name != "models--BAAI--bge-small-en-v1.5"):
        parser.error(f"expected the AutoDL-local BGE-small snapshot recorded in v8: {snapshot}")
    from transformers import AutoModel, AutoTokenizer
    device = torch.device(args.device)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if model.config.hidden_size != bundle["embedding_dim"]:
        raise ValueError("snapshot dimension differs from v8")
    bundle["token_alignment"] = compute_alignment(
        bundle, model, tokenizer, device, args.batch_size
    )
    bundle["alignment_version"] = ALIGNMENT_VERSION
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    torch.save(bundle, tmp)
    tmp.replace(args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
