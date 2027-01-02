"""Train a pinned RETRIEVE-only release on AutoDL."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from utility.audit_retrieve_recall import SNAPSHOT
from utility import retrieve_history_pairs as hp
from utility import retrieve_v15 as v15
from utility import retrieve_v17 as v17
from utility import retrieve_v18 as v18
from utility import retrieve_v110 as v110
from utility.retrieve_positive_mix import content_weights, expand_weights, epoch_groups
from utility.run_write_v9 import ROOT
from utility.write_lifecycle_data import FACTOR_NAMES, read_jsonl
from utility.write_lifecycle_encoding import (
    ENCODING_SCHEMA_VERSION, FIELD_ROLE_IDS, clean_text, temporal_features,
)
from utility.write_lifecycle_model import LifecycleUtilityModel
from utility.write_lifecycle_training import (
    IndexedLifecycleDataset, collate_lifecycle, forward_batch, move_batch,
)

DATA = ROOT / "data/utility/retrieve_lifecycle/semantic_v1_1/train.semantic.jsonl.gz"
SHA = "6f63db16417fb55676ae6eca406f4b5f9d34ce10fc22d9406aca9625fb0b77b2"
OUT = ROOT / "result/utility/retrieve_v1_1"
HISTORY_DATA = DATA.parent.parent / "history_v1_2/train.semantic.jsonl.gz"
HISTORY_SHA = "3ee9bacc6d3503b27bb4438790b82e2d5b2bca2ef38c521cb26243771307b57a"
REWRITE_DATA = DATA.parent.parent / "semantic_v1_3/train.semantic.jsonl.gz"
REWRITE_SHA = "54b2fb770246bbad8e8a94a9f138e52b12ab969d27ea66f96c5514ecddca8ea4"
RELEASES = {"baseline": (DATA, SHA), "history": (HISTORY_DATA, HISTORY_SHA),
            "resample": (HISTORY_DATA, HISTORY_SHA), "rewrite": (REWRITE_DATA, REWRITE_SHA)}
OPS = ("RETRIEVE_EXPAND", "RETRIEVE_CONTENT")
ACTIONS = ("EXPAND", "SELECT")
RELATIONS = ("direct", "partial", "bridge", "redundant", "off_target", "unsupported")
CONVERSATIONS = ("conv-26", "conv-30", "conv-41", "conv-43", "conv-44", "conv-47")
FEATURES = ("question_tag", "question_focus", "question_source", "source_focus",
            "question_best_cue", "focus_visible", "tag_explored", "question_visible")


def load_retrieve(path):
    """Warm-start all layers from a compatible, internally held-out v1.7 model."""
    raw = Path(path).read_bytes()
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected = dict(arm="rewrite", holdout="conv-47", v17="A", source_sha256=REWRITE_SHA,
                    history_sha256=HISTORY_SHA, review_sha256=hp.INDEX_SHA, snapshot=str(SNAPSHOT),
                    features=FEATURES, operations=OPS, relations=RELATIONS, factors=FACTOR_NAMES)
    config = dict(v18.WRITE_CONFIG, structural_dim=len(FEATURES), relation_state_count=len(RELATIONS),
                  cue_relation_state_count=None, dropout=.1)
    if (any(ck.get(k) != v for k, v in expected.items()) or ck.get("config") != config
            or "v18" in ck or "v19" in ck or not isinstance(ck.get("epoch"), int) or ck["epoch"] < 1):
        raise ValueError("Expected a compatible v1.7 latent_factors checkpoint with conv-47 held out")
    for key, digest in (("supplement_sha256", v17.SUPPLEMENT_SHA), ("content_sha256", v17.CONTENT_SHA)):
        if key in ck and ck[key] != digest:
            raise ValueError(f"Unexpected v1.7 {key}")
    if "reference_replay" in ck and ck["reference_replay"].get("inputs_sha256") != v17.REFERENCE_SHA:
        raise ValueError("Unexpected v1.7 reference inputs")
    state = ck["model_state_dict"]
    with torch.random.fork_rng(devices=[]):
        LifecycleUtilityModel(**config).load_state_dict(state, strict=True)
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Non-finite RETRIEVE weights")
    return state, dict(retrieve_sha256=hashlib.sha256(raw).hexdigest(), retrieve_epoch=ck["epoch"],
                       prior_miss_ratio=ck.get("miss_ratio", 1), prior_refs="reference_replay" in ck,
                       transferred_parameters=sum(v.numel() for v in state.values()), fresh_modules=[])


def load_release(path, arm="baseline"):
    expected = RELEASES[arm][1]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected {arm} data at {path}, expected SHA256 {expected}")
    rows = read_jsonl(path)
    if len(rows) != (8820 if arm == "baseline" else 12675) or {r["sample_id"] for r in rows} != set(CONVERSATIONS):
        raise ValueError("Unexpected training split")
    # The pinned v1.2 archive begins with the unchanged 8,820 v1.1 rows.
    if arm == "resample":
        rows = rows[:8820]
    for start in range(0, len(rows), 3):
        group = rows[start:start + 3]
        first = group[0]
        if [r["option"] for r in group] != [0, 1, 2]:
            raise ValueError("Bad option order")
        for row in group:
            if any(row[k] != first[k] for k in ("group_id", "sample_id", "operation", "question_id")):
                raise ValueError("Mixed group")
            if row["inputs"] != dict(first["inputs"], candidate=row["inputs"]["candidate"]):
                raise ValueError("Group has inconsistent decision states")
    return rows


def chunks(text):
    # Some tool observations contain many turns. Retain the whole observation
    # as consecutive windows instead of silently encoding just the prefix.
    text = clean_text(re.sub(r"\bD\d+:\d+(?:-\d+)?\b", "", text))
    while len(text) > 420:
        end = text.rfind(" ", 0, 421)
        end = end if end >= 200 else 420
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


def prepare(rows, *, rewrite_only=False, content_paths=False, inference=False):
    """Only inputs and the route determine features. Supervision is separate."""
    vocabulary = {}

    def index(text):
        text = clean_text(text)
        if not text:
            raise ValueError("Empty semantic field")
        return vocabulary.setdefault(text, len(vocabulary))

    records = []
    for row in rows:
        op = OPS.index(row["operation"])
        x = row["inputs"]
        c = x["candidate"]
        if rewrite_only and (set(x) != {"question", "candidate", "explored_paths", "visible_evidence"}
                             or (op and x["explored_paths"] and not content_paths)):
            raise ValueError("Unexpected rewrite decision fields")
        expected = ({"cue", "tag"} if op == 0 else
                    {"content", "time"} if rewrite_only else {"tag", "content", "source", "cues", "time"})
        if set(c) != expected:
            raise ValueError(f"Unexpected candidate fields for {OPS[op]}")
        when = c.get("time")
        now = temporal_features(when, when)
        question = x["question"]
        rec = dict(case_id=f"{row['group_id']}/{row['option']}", group_id=row["group_id"],
                   sample_id=row["sample_id"], operation=op, sample_weight=1.0)
        if inference:
            # The shared collator expects targets. forward_batch never reads them.
            rec.update(factor_targets=[0.] * len(FACTOR_NAMES), relation_state_target=0,
                       label=0, delta_target=0.)
        else:
            j = row["judgment"]
            delta = j["delta_utility"]
            factors = [j["scores"][k] for k in FACTOR_NAMES]
            if (not -1 <= delta <= 1 or not all(0 <= f <= 1 for f in factors)
                    or j["action"] != (ACTIONS[op] if delta > 0 else "SKIP")):
                raise ValueError(f"Inconsistent labels: {row['group_id']}")
            rec.update(factor_targets=factors, relation_state_target=RELATIONS.index(j["relation_state"]),
                       label=int(delta > 0), delta_target=delta)

        def fields(name, values):
            rec[name + "_indices"] = [index(t) for t, _, _ in values]
            rec[name + "_role_ids"] = [FIELD_ROLE_IDS[role] for _, role, _ in values]
            rec[name + "_times"] = [tm for _, _, tm in values]

        query = ([(c["cue"], "CUE", now), (c["tag"], "TAG", now)] if op == 0
                 else [(c["content"], "CONTENT", now)] if rewrite_only
                 else [(c["tag"], "TAG", now), (c["content"], "CONTENT", now)])
        fields("query", query)
        # Only legacy CONTENT records carry the original utterance.
        fields("support", [(question, "SOURCE", [0.] * 6)])
        fields("context", [(question, "SOURCE", [0.] * 6)] +
               [(part, "SOURCE", now) for part in chunks(c.get("source", ""))])
        rec["neighbor_indices"] = [index(t) for t in c.get("cues", []) if clean_text(t)]
        rec["neighbor_features"] = [now] * len(rec["neighbor_indices"])
        state, item_ids = [], []
        for i, evidence in enumerate(x["visible_evidence"]):
            if rewrite_only:
                if not isinstance(evidence, dict) or set(evidence) != {"content", "time"}:
                    raise ValueError("Expected a dated rewrite node")
                state.append((evidence["content"], "CONTENT", temporal_features(evidence["time"], when)))
                item_ids.append(i)
                continue
            for part in chunks(evidence):
                state.append((part, "CONTENT", temporal_features(part, when)))
                item_ids.append(i)
        for i, (cue, tag) in enumerate(x["explored_paths"], len(x["visible_evidence"])):
            state.extend([(cue, "CUE", [0.] * 6), (tag, "TAG", [0.] * 6)])
            item_ids.extend([i, i])
        fields("state", state)
        rec["state_item_ids"] = item_ids
        records.append(rec)
    return records, list(vocabulary)


def embed(texts, batch_size):
    if not (SNAPSHOT / "config.json").is_file():
        raise FileNotFoundError(f"Missing local WRITE BGE snapshot: {SNAPSHOT}")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(str(SNAPSHOT), device="cuda")
    vectors = encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=True)
    emb = torch.as_tensor(vectors, dtype=torch.float32)
    if emb.shape != (len(texts), 384) or not torch.isfinite(emb).all():
        raise ValueError("Unexpected BGE embeddings")
    return emb


def dataset(records, emb):
    # Fixed cosine comparisons use only runtime fields, never a group rank,
    # hidden descendants, sampling role, reference answer or gold relation.
    for r in records:
        q = emb[r["support_indices"][0]]
        if r["operation"] and len(r["query_indices"]) == 1:
            tag, focus = None, r["query_indices"][0]
        else:
            first, second = r["query_indices"]
            tag, focus = (first, second) if r["operation"] else (second, first)
        cues = r["neighbor_indices"] if r["operation"] else [focus]
        visible = [i for i, role in zip(r["state_indices"], r["state_role_ids"])
                   if role == FIELD_ROLE_IDS["CONTENT"]]
        explored = [i for i, role in zip(r["state_indices"], r["state_role_ids"])
                    if role == FIELD_ROLE_IDS["TAG"]]
        source = r["context_indices"][1:]

        def best(vector, indices):
            return (emb[indices] @ vector).max().item() if indices else 0.

        r["structural_features"] = [
            (q @ emb[tag]).item() if tag is not None else 0., (q @ emb[focus]).item(), best(q, source),
            best(emb[focus], source), best(q, cues), best(emb[focus], visible),
            best(emb[tag], explored) if tag is not None else 0., best(q, visible)]
    return IndexedLifecycleDataset(dict(
        schema_version=ENCODING_SCHEMA_VERSION, field_role_ids=FIELD_ROLE_IDS,
        state_encoding="field-separated-with-item-binding", embeddings=emb, records=records,
        input_dim=emb.shape[1] + 10, field_role_dim=4, structural_dim=len(FEATURES)))


def batches(data, batch_size, seed=None, *, starts=None):
    # Shuffle whole triples, not labels. Group by approximate state length
    # to limit padding of the many empty-state examples.
    ids = list(range(0, len(data), 3)) if starts is None else list(starts)
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(ids)
        ids.sort(key=lambda i: len(data.records[i]["state_indices"]) // 8)
    step = batch_size // 3
    blocks = [[i + off for i in ids[b:b + step] for off in range(3)]
              for b in range(0, len(ids), step)]
    if seed is not None:
        rng.shuffle(blocks)
    return DataLoader(data, batch_sampler=blocks, collate_fn=collate_lifecycle)


def objective(pred, b, *, use_v15=False, equal_expand=False, positive_expand=False, miss_ratio=1,
              balanced_content=False, penalize_content=False):
    # Continuous pair gaps also handle all-negative and multi-positive groups.
    delta, gold = pred["delta_utility"], b["delta_target"]
    err = (delta - gold).reshape(-1, 3)
    gaps = err[:, :, None] - err[:, None, :]
    if balanced_content and not positive_expand:
        raise ValueError("Balanced CONTENT requires the reviewed EXPAND pool")
    if miss_ratio != 1 and (not positive_expand or miss_ratio not in (2, 3)):
        raise ValueError("Miss ablation requires the supplemented EXPAND schedule and ratio 1, 2 or 3")
    if equal_expand or positive_expand:
        if use_v15:
            raise ValueError("Equal EXPAND uses the v1.7 objective")
        # Keep the effective historical EXPAND sign mix, including weak positives.
        bearing, nonpositive = expand_weights(positive_expand)
        history = ~b["state_item_mask"].all(dim=1)
        path = b["operation"] == OPS.index("RETRIEVE_EXPAND")
        negative = (gold <= 0).reshape(-1, 3).all(1).repeat_interleave(3)
        scale = torch.where(negative, nonpositive, bearing)
        weight = torch.where(history & path, scale, 1.)
        if balanced_content:
            bearing, nonpositive = content_weights()
            weight = torch.where(history & ~path, torch.where(negative, nonpositive, bearing), weight)
        regression = F.smooth_l1_loss(delta, gold, beta=.1, reduction="none")
        if miss_ratio > 1:
            # Only the error beyond the SKIP boundary is charged extra. The
            # loss is continuous at zero, with the miss-side gradient at ties.
            at_zero = F.smooth_l1_loss(torch.zeros_like(delta), gold, beta=.1, reduction="none")
            missed = (gold > 0) & (delta <= 0)
            if not penalize_content:  # Historical EXPAND-only ablations.
                missed = missed & path
            regression = regression + (miss_ratio - 1) * torch.where(missed, regression - at_zero, 0.)
        per_row = (regression
                   + .15 * F.binary_cross_entropy_with_logits(4 * pred["utility_logit"], b["label"], reduction="none")
                   + .2 * (pred["factor_scores"] - b["factor_targets"]).square().mean(1)
                   + .1 * F.cross_entropy(pred["relation_logits"], b["relation_state_target"], reduction="none")
                   + .25 * F.smooth_l1_loss(gaps, torch.zeros_like(gaps), beta=.1,
                                            reduction="none").mean(2).flatten())
        return (weight * per_row).mean()
    weights = None
    if use_v15:
        weights = delta.new_tensor([v15.RELATION_WEIGHTS.get(k, 1.) for k in RELATIONS])
    loss = (F.smooth_l1_loss(delta, gold, beta=.1)
            + .15 * F.binary_cross_entropy_with_logits(4 * pred["utility_logit"], b["label"])
            + .2 * F.mse_loss(pred["factor_scores"], b["factor_targets"])
            + .1 * F.cross_entropy(pred["relation_logits"], b["relation_state_target"], weight=weights)
            + .25 * F.smooth_l1_loss(gaps, torch.zeros_like(gaps), beta=.1))
    if use_v15:
        expand = b["operation"] == OPS.index("RETRIEVE_EXPAND")
        loss = (loss + v15.RANK_WEIGHT * v15.ordering_loss(delta, gold)
                + v15.EXPAND_WEIGHT * v15.expand_loss(delta, gold, expand))
    return loss


def metrics(rows):
    n = len(rows)
    tp = sum(r["gold"] > 0 and r["pred"] > 0 for r in rows)
    p = sum(r["gold"] > 0 for r in rows)
    selected = sum(r["pred"] > 0 for r in rows)
    critical = [r for r in rows if r["gold"] >= .30]
    missed = sum(max(0, r["gold"]) for r in rows if r["pred"] <= 0)
    extra = sum(max(0, -r["gold"]) for r in rows if r["pred"] > 0)
    positive_mass = sum(max(0, r["gold"]) for r in rows)
    return dict(n=n, positives=p, selected=selected, false_skip=p-tp, false_admit=selected-tp,
                missed_positive_mass=missed, admitted_negative_mass=extra,
                positive_retention=1-missed/positive_mass if positive_mass else None,
                regret_5_to_1=(5*missed+extra)/n, regret_10_to_1=(10*missed+extra)/n,
                recall=tp/p if p else None, precision=tp/selected if selected else None,
                critical_count=len(critical), critical_missed=sum(r["pred"] <= 0 for r in critical),
                critical_recall=sum(r["pred"] > 0 for r in critical)/len(critical) if critical else None,
                mae=sum(abs(r["pred"]-r["gold"]) for r in rows)/n,
                relation_accuracy=sum(r["relation"] == r["gold_relation"] for r in rows)/n,
                regret_3_to_1=(3*missed+extra)/n,
                admit_all_regret=sum(max(0, -r["gold"]) for r in rows)/n)


@torch.no_grad()
def evaluate(model, data, batch_size, device, *, use_v15=False, use_v17=False):
    model.eval()
    rows = []
    for raw in batches(data, batch_size):
        out = forward_batch(model, move_batch(raw, device))
        delta = out["delta_utility"].tolist()
        relation = out["relation_logits"].argmax(1).tolist()
        factors = out["factor_scores"].tolist()
        if use_v17:
            probs = out["relation_logits"].softmax(dim=-1).tolist()
            targets = raw["factor_targets"].tolist()
        for i, value in enumerate(delta):
            op = raw["operation"][i].item()
            if not math.isfinite(value):
                raise ValueError("Non-finite validation prediction")
            rows.append(dict(case_id=raw["case_id"][i], operation=OPS[op],
                             gold=round(raw["delta_target"][i].item(), 5), pred=value,
                             action=ACTIONS[op] if value > 0 else "SKIP",
                             gold_relation=RELATIONS[raw["relation_state_target"][i].item()],
                             relation=RELATIONS[relation[i]], factors=dict(zip(FACTOR_NAMES, factors[i])),
                             has_history=not raw["state_item_mask"][i].all().item()))
            if use_v17:
                rows[-1].update(relation_probabilities=dict(zip(RELATIONS, probs[i])),
                                gold_factors=dict(zip(FACTOR_NAMES, targets[i])))
    slices = defaultdict(list)
    for r in rows:
        slices[r["operation"]].append(r)
        state = "history" if r["has_history"] else "initial"
        slices[state].append(r)
        slices[state + "_" + r["operation"]].append(r)
    groups = {"overall": rows, **slices}
    stats = {key: metrics(group) for key, group in groups.items()}
    if use_v15 or use_v17:
        for key, group in groups.items():
            stats[key].update(v15.diagnostics(group, RELATIONS))
            if use_v17:
                stats[key].update(v17.diagnostics(group))
    return stats, rows


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def fit(train, dev, args, device, *, review=None, reference_dev=None, transfer=None, content_pairs=None):
    torch.manual_seed(args.seed)
    head_arm = getattr(args, "v17", None)
    equal_expand = getattr(args, "equal_expand", False)
    positive_expand = getattr(args, "positive_expand", False)
    balanced_content = getattr(args, "balanced_content", False)
    miss_ratio = getattr(args, "miss_ratio", 1)
    unified = bool(getattr(args, "v19_retrieve", None) or getattr(args, "v19_write", None))
    config = dict(input_dim=train.input_dim, hidden_dim=args.hidden_dim, num_heads=args.heads,
                  comparison="field", structural_dim=len(FEATURES),
                  relation_state_count=len(RELATIONS), cue_relation_state_count=None,
                  utility_inputs=v17.HEADS[head_arm] if head_arm else "latent_factors")
    model = LifecycleUtilityModel(**config).to(device)
    if getattr(args, "v19_retrieve", None):
        model.load_state_dict(transfer[0], strict=True)
    elif transfer is not None:
        v18.initialize(model, transfer[0])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    folder = args.output
    arm = getattr(args, "arm", "baseline")
    variant = getattr(args, "v14", None)
    use_v15 = getattr(args, "v15", False)
    replay = bool(use_v15 or head_arm)
    use_margin = replay or variant in ("A", "C")
    selections = []
    if variant or replay:
        critical, pools = review
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        starts = mix = None
        if arm != "baseline":
            starts, mix = epoch_groups(train.records, args.seed, epoch, control=arm == "resample",
                                       rewrite=arm == "rewrite", equal_expand=equal_expand,
                                       positive_expand=positive_expand, balanced_content=balanced_content,
                                       subqueries=transfer is not None)
        seen = 0
        loader = batches(train, args.batch_size, args.seed + epoch, starts=starts)
        if content_pairs is not None:
            paired, kinds = content_pairs
            plan = v110.schedule(kinds, args.seed, epoch, len(loader))
            pair_seen, pair_total = 0, 0.
        pair_steps = defaultdict(list)
        margin_count = 0
        if variant in ("B", "C"):
            pairs, mix["pair_counts"] = hp.pair_epoch(pools, args.seed, epoch)
            # Keep the original triples and optimizer step count intact.
            for n, pair in enumerate(pairs):
                pair_steps[n * len(loader) // len(pairs)].extend(pair)
            mix["pair_exposures"] = 2 * len(pairs)
            mix["pair_distinct_groups"] = len({
                train.records[i]["group_id"] for pair in pairs for i in pair})
        for step, raw in enumerate(loader):
            b = move_batch(raw, device)
            opt.zero_grad(set_to_none=True)
            pred = forward_batch(model, b)
            loss = objective(pred, b, use_v15=use_v15, equal_expand=equal_expand,
                             positive_expand=positive_expand, miss_ratio=miss_ratio, balanced_content=balanced_content,
                             penalize_content=unified)
            if use_margin:
                mask = [case in critical for case in raw["case_id"]]
                margin_count += sum(mask)
                if any(mask):
                    loss = loss + hp.MARGIN_WEIGHT * hp.margin_loss(
                        pred["delta_utility"], torch.tensor(mask, device=device))
            if step in pair_steps:
                extra = collate_lifecycle([train[i] for i in pair_steps[step]])
                extra = move_batch(extra, device)
                pair_pred = forward_batch(model, extra)
                loss = loss + hp.PAIR_WEIGHT * hp.difference_loss(
                    pair_pred["delta_utility"], extra["delta_target"])
            if content_pairs is not None and plan[step][0]:
                indices, weights = plan[step]
                paired_batch = move_batch(collate_lifecycle([paired[i] for i in indices]), device)
                # Give the auxiliary forward its own dropout stream so the next main
                # batch uses the same RNG state as the control.
                cuda = torch.device(device).type == "cuda"
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
                    seed = args.seed + 1000000 + epoch * len(loader) + step
                    torch.random.default_generator.manual_seed(seed)
                    if cuda:
                        torch.cuda.manual_seed(seed)
                    aux = v110.objective(forward_batch(model, paired_batch), paired_batch, weights)
                loss = loss + v110.WEIGHT * aux
                pair_total += aux.item()
                pair_seen += len(indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(raw["case_id"])
            seen += len(raw["case_id"])
        if seen != (mix["fit_rows"] if mix else len(train)):
            raise ValueError("Incomplete training epoch")
        report = dict(epoch=epoch, train_loss=total/seen)
        if content_pairs is not None:
            if pair_seen != len(paired):
                raise ValueError("Incomplete CONTENT pair epoch")
            report["content_pairs"] = dict(states=pair_seen, counts=Counter(kinds),
                                           loss=pair_total / len(loader))
        if mix:
            report["training_mix"] = mix
        if variant or replay:
            if variant:
                report["v14"] = variant
            mix["margin_targets"] = margin_count
            if use_margin and margin_count != len(critical):
                raise ValueError("Reviewed history positives missing from epoch")
        metadata = {"v19" if unified else "v18": transfer[1]} if transfer is not None else {}
        if dev is not None:
            stats, predictions = evaluate(model, dev, args.batch_size, device,
                                          use_v15=use_v15, use_v17=bool(head_arm))
            report["internal_validation"] = stats
            key = (sum(stats[op]["regret_3_to_1"] for op in OPS)/2, stats["overall"]["mae"])
            if replay:
                decision = v15.selection(stats, OPS, selections)
                selections.append(decision)
                key = decision["key"]
                metadata.update(selection=decision, slice_checks_pass=decision["passed"])
                if head_arm:
                    metadata.update(v17=head_arm, history_sha256=HISTORY_SHA,
                                    equal_expand=equal_expand or positive_expand, positive_expand=positive_expand)
                    if positive_expand:
                        metadata["supplement_sha256"] = v17.SUPPLEMENT_SHA
                        metadata["miss_ratio"] = miss_ratio
                    if balanced_content:
                        metadata["content_sha256"] = v17.CONTENT_SHA
                else:
                    metadata.update(v15=True)
                report.update(metadata)
                # All epochs can be replayed under either selector without another GPU run.
                with (folder/"epoch_predictions.jsonl").open("a", encoding="utf8") as f:
                    for row in predictions:
                        f.write(json.dumps(dict(epoch=epoch, **row), allow_nan=False) + "\n")
                if reference_dev is not None:
                    # DataLoader advances the CPU RNG. Keep this diagnostic out of
                    # the training trajectory and the original four-slice selector.
                    with torch.random.fork_rng(devices=[]):
                        ref_stats, ref_rows = evaluate(model, reference_dev, args.batch_size,
                                                       device, use_v17=True)
                    if ([r["case_id"] for r in ref_rows] != [r["case_id"] for r in predictions]):
                        raise ValueError("Reference validation cases out of order")
                    report["reference_validation"] = ref_stats
                    metadata["reference_replay"] = dict(inputs_sha256=v17.REFERENCE_SHA,
                                                        targets="frozen_v17_content", diagnostic_only=True)
                    with (folder/"reference_epoch_predictions.jsonl").open("a", encoding="utf8") as f:
                        for row in ref_rows:
                            f.write(json.dumps(dict(epoch=epoch, **row), allow_nan=False) + "\n")
            elif variant:
                key = hp.selection_key(stats, OPS)
                report["slice_checks_pass"] = not key[0]
                metadata.update(v14=variant, slice_checks_pass=not key[0])
            save = best is None or key < best
            if save:
                best = key
                selected = dict(epoch=epoch, **stats, **metadata)
                dump(folder/"validation_metrics.json", selected)
                with (folder/"validation_predictions.jsonl").open("w", encoding="utf8") as f:
                    for r in predictions:
                        f.write(json.dumps(r, allow_nan=False) + "\n")
        else:
            save = epoch == args.epochs
        if save:
            target = folder / ("model.best_internal.pt" if dev is not None else "model.final.pt")
            temp = target.with_suffix(".tmp")
            torch.save(dict(model_state_dict=model.state_dict(), config=model.checkpoint_config(),
                            epoch=epoch, relations=RELATIONS, factors=FACTOR_NAMES,
                            operations=OPS, features=FEATURES, snapshot=str(SNAPSHOT),
                            source_sha256=RELEASES[arm][1],
                            arm=arm, holdout=args.holdout,
                            **(dict(review_sha256=hp.INDEX_SHA, **metadata) if metadata else {})), temp)
            temp.replace(target)
        with (folder/"history.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(report, allow_nan=False) + "\n")
        print("epoch", epoch, "loss", round(report["train_loss"], 5),
              report.get("internal_validation", {}).get("overall", {}), "saved", save, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=tuple(RELEASES), default="baseline")
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v14", choices=("A", "B", "C"), help="Reviewed rewrite-only ablation")
    versions.add_argument("--v15", action="store_true", help="v1.4-A plus relation, ranking and EXPAND losses")
    versions.add_argument("--v17", choices=tuple(v17.HEADS), help="Utility inputs with pre-round path evidence")
    schedule = p.add_mutually_exclusive_group()
    schedule.add_argument("--equal-expand", action="store_true", help="1:1 on the original fit pool")
    schedule.add_argument("--positive-expand", action="store_true", help="1:1 including reviewed fit additions")
    p.add_argument("--balanced-content", action="store_true", help="Use 453:453 CONTENT groups with reviewed history")
    p.add_argument("--reference-replay", action="store_true",
                   help="Diagnostic only: revised fit text with frozen targets and paired dev inputs")
    p.add_argument("--miss-ratio", type=int, choices=(1, 2, 3), default=1,
                   help="Missed positive regression multiplier (v1.9 both operations, legacy EXPAND only)")
    p.add_argument("--data", type=Path)
    init = p.add_mutually_exclusive_group()
    init.add_argument("--v18-write", help="B only, initialize all compatible parameters from WRITE v9")
    init.add_argument("--v19-retrieve", help="Full v1.7 RETRIEVE initialization, unified miss penalty")
    init.add_argument("--v19-write", help="WRITE control with unified miss penalty")
    p.add_argument("--content-pairs", action="store_true", help="v1.10 P1 on top of R1")
    p.add_argument("--output", type=Path)
    p.add_argument("--holdout", choices=(*CONVERSATIONS, "none"), default="conv-47")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=60)
    p.add_argument("--embed-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--hidden-dim", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--check-only", action="store_true", help="Validate data without loading BGE")
    args = p.parse_args()
    unified = args.v19_retrieve is not None or args.v19_write is not None
    if args.content_pairs and (not args.v19_retrieve or args.miss_ratio != 1):
        p.error("--content-pairs requires --v19-retrieve and --miss-ratio 1")
    if unified and (not (args.v19_retrieve or args.v19_write) or not args.reference_replay
                    or args.hidden_dim != 384 or args.heads != 6 or args.output is None):
        p.error("v1.9 requires a checkpoint, --reference-replay, 384/6 and a separate --output")
    if args.v18_write is not None and (not args.v18_write or not args.reference_replay
            or args.miss_ratio != 1 or args.hidden_dim != 384 or args.heads != 6 or args.output is None):
        p.error("B requires --reference-replay, 1x, 384/6 and a separate --output")
    if args.reference_replay and (args.v17 != "A" or not args.balanced_content):
        p.error("--reference-replay requires --v17 A --positive-expand --balanced-content")
    if args.balanced_content and not args.positive_expand:
        p.error("--balanced-content requires --positive-expand")
    if args.miss_ratio > 1 and (args.v17 != "A" or not args.positive_expand):
        p.error("--miss-ratio 2/3 requires --v17 A --positive-expand")
    if (args.equal_expand or args.positive_expand) and not args.v17:
        p.error("EXPAND schedules require --v17")
    reviewed = bool(args.v14 or args.v15 or args.v17)
    if reviewed and args.arm != "rewrite":
        p.error("--v14, --v15 and --v17 require --arm rewrite")
    balanced = args.arm != "baseline"
    if balanced and args.holdout != "conv-47":
        p.error("Balanced arms require conv-47 as the internal holdout")
    if args.data is None:
        args.data = RELEASES[args.arm][0]
        if args.data == HISTORY_DATA and not args.data.is_file():
            local = HISTORY_DATA.parent / "release" / HISTORY_DATA.name
            if local.is_file():
                args.data = local
    if args.holdout == "none" and args.epochs is None:
        p.error("Set --epochs explicitly for a full train refit")
    if args.epochs is None:
        args.epochs = 16
    if (min(args.epochs, args.batch_size, args.embed_batch_size, args.hidden_dim, args.heads) < 1
            or args.batch_size % 3 or args.hidden_dim % args.heads or not 0 < args.lr < 1):
        p.error("Invalid hyperparameters. Batch size must be a multiple of 3.")
    if args.output is None:
        root = OUT.parent / f"retrieve_v1_2_1_{args.arm}" if balanced else OUT
        if args.arm == "rewrite":
            root = OUT.parent / "retrieve_v1_3_rewrite"
        if args.v14:
            root = OUT.parent / f"retrieve_v1_4_{args.v14}"
        if args.v15:
            root = OUT.parent / "retrieve_v1_5"
        if args.v17:
            root = OUT.parent / v17.run_name(args.equal_expand, args.positive_expand) / args.v17
            if args.miss_ratio > 1:
                root = OUT.parent / "retrieve_v1_7_miss" / f"ratio_{args.miss_ratio}"
            if args.balanced_content:
                root = OUT.parent / "retrieve_v1_7_content" / args.v17 / f"ratio_{args.miss_ratio}"
            if args.reference_replay:
                root = OUT.parent / "retrieve_v1_7_refs" / args.v17 / f"ratio_{args.miss_ratio}"
        args.output = root / f"{args.holdout}_seed{args.seed}"
    rows = load_release(args.data, args.arm)
    review = None
    if reviewed:
        review = hp.load_index(args.data.with_name("reviewed_pairs_v14.json"),
                               rows, REWRITE_SHA)
    if args.v17:
        history_path = HISTORY_DATA
        if not history_path.is_file():
            history_path = HISTORY_DATA.parent / "release" / HISTORY_DATA.name
        restored = v17.restore_content_paths(rows, load_release(history_path, "history"))
        if restored != {"fit": 2259, "internal": 75}:
            raise ValueError(f"Unexpected CONTENT history coverage: {restored}")
        if args.positive_expand:
            # Append only after resolving v1.4 review IDs and joining the two frozen base releases.
            supplement = args.data.parent.parent / "expand_positive_v1/fit.semantic.jsonl.gz"
            rows.extend(v17.load_supplement(supplement, rows))
        if args.balanced_content:
            content_file = args.data.parent.parent / "content_balance_v1/fit.semantic.jsonl.gz"
            rows.extend(v17.load_supplement(content_file, rows, content=True))
    secondary = []
    transfer = None
    extra = []
    if args.reference_replay:
        revised_fit, secondary, replay_info = v17.load_reference_replay(
            args.data.parent.parent / "references_v1", rows)
        if args.v18_write or unified:
            transfer = (load_retrieve(args.v19_retrieve) if args.v19_retrieve
                        else v18.load_write(args.v18_write or args.v19_write))
            if unified:
                info = transfer[1]
                info.update(arm=("R" if args.v19_retrieve else "W") + str(args.miss_ratio),
                            mode="full", miss_scope="both", miss_ratio=args.miss_ratio,
                            subquery_sha256=v18.SUBQUERY_SHA, subquery_rows=87)
            extra = v18.subqueries(args.data.parent.parent / "v1_8/subqueries.jsonl", revised_fit)
        rows = revised_fit + extra + [r for r in rows if r["sample_id"] == args.holdout]
    pair_rows = []
    if args.content_pairs:
        pair_rows, kinds = v110.load_pairs(args.data.parent.parent / "content_pairs_v1", revised_fit + extra)
        transfer[1].update(arm="P1", content_pairs=v110.config())
    records, texts = prepare(rows + secondary + pair_rows, rewrite_only=args.arm == "rewrite",
                             content_paths=bool(args.v17))
    end = len(rows) + len(secondary)
    reference_records = records[len(rows):end]
    pair_records = records[end:]
    records = records[:len(rows)]
    training = [r for r in records if r["sample_id"] != args.holdout]
    validation = [r for r in records if r["sample_id"] == args.holdout]
    summary = dict(data_sha256=RELEASES[args.arm][1], snapshot=str(SNAPSHOT), unique_texts=len(texts),
                   train=Counter(r["sample_id"] for r in training),
                   internal_validation=Counter(r["sample_id"] for r in validation),
                   options=vars(args) | {"output": str(args.output), "data": str(args.data)})
    if args.reference_replay:
        summary["reference_replay"] = replay_info
    if transfer is not None:
        summary["v19" if unified else "v18"] = transfer[1]
    if balanced:
        expected = 7446 if args.arm == "resample" else 11301
        expected += 105 * (int(args.positive_expand) + int(args.balanced_content))
        if len(training) != expected + len(extra) or len(validation) != 1374:
            raise ValueError("Unexpected internal split")
        _, mix = epoch_groups(training, args.seed, 1, control=args.arm == "resample",
                              rewrite=args.arm == "rewrite", equal_expand=args.equal_expand,
                              positive_expand=args.positive_expand, balanced_content=args.balanced_content,
                              subqueries=transfer is not None)
        summary.update(arm=args.arm, epoch_1=mix, pool_groups=len(training)//3,
                       fit_pool=summary.pop("train"))
    if reviewed:
        critical, pools = review
        summary["review"] = dict(index_sha256=hp.INDEX_SHA,
                                 critical_pool=len(critical), margin=hp.MARGIN,
                                 margin_weight=hp.MARGIN_WEIGHT if args.v14 != "B" else 0.,
                                 pair_weight=hp.PAIR_WEIGHT if args.v14 in ("B", "C") else 0.,
                                 pair_plan=hp.pair_epoch(pools, args.seed, 1)[1] if args.v14 else {})
    if args.v15:
        summary["v15"] = v15.config()
    if args.v17:
        summary["v17"] = dict(arm=args.v17, utility_inputs=v17.HEADS[args.v17],
                              loss="v1.4-A", selection="v1.5", content_paths=restored,
                              history_sha256=HISTORY_SHA, history_path=str(history_path))
        if args.positive_expand:
            summary["v17"].update(supplement_sha256=v17.SUPPLEMENT_SHA, supplement_path=str(supplement),
                                  miss_ratio=args.miss_ratio)
        if args.balanced_content:
            bearing, nonpositive = content_weights()
            summary["v17"].update(content_sha256=v17.CONTENT_SHA, content_path=str(content_file),
                                  history_content_group_weights=dict(all_nonpositive=nonpositive,
                                                                     positive_bearing=bearing))
        if args.equal_expand or args.positive_expand:
            bearing, nonpositive = expand_weights(args.positive_expand)
            summary["v17"]["history_expand_group_weights"] = dict(
                all_nonpositive=nonpositive, positive_bearing=bearing)
    print(json.dumps(summary), flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available():
        p.error("CUDA required on AutoDL")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Output directory not empty. Choose a new --output.")
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output/"run.json", summary)
    torch.set_num_threads(1)
    emb = embed(texts, args.embed_batch_size)
    torch.cuda.empty_cache()
    train = dataset(training, emb)
    dev = dataset(validation, emb) if validation else None
    reference_dev = dataset(reference_records, emb) if reference_records else None
    content_pairs = (dataset(pair_records, emb), kinds) if pair_records else None
    fit(train, dev, args, torch.device("cuda"), review=review, reference_dev=reference_dev,
        transfer=transfer, content_pairs=content_pairs)
    print("Completed:", args.output, flush=True)


if __name__ == "__main__":
    main()
