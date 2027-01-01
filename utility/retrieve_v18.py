"""RETRIEVE v1.8 B. Load only the selected WRITE initialization and fit-only subqueries."""
from collections import defaultdict
import hashlib
import io
from pathlib import Path

import torch

from utility.audit_retrieve_recall import SNAPSHOT
from utility.retrieve_positive_mix import FIT
from utility.write_lifecycle_data import FACTOR_NAMES, read_jsonl
from utility.write_lifecycle_encoding import FIELD_ROLE_IDS, RELATION_STATE_IDS
from utility.write_lifecycle_model import LifecycleUtilityModel

SUBQUERY_SHA = "4f1269606897aaf8ea9b3144a9e6d3f7ff6a0c97f03fbadd18819c13c6be9081"
WRITE_CONFIG = dict(input_dim=394, hidden_dim=384, num_heads=6, comparison="field",
                    structural_dim=0, relation_state_count=9, cue_relation_state_count=4,
                    factor_count=7, utility_inputs="latent_factors")
SAMPLING = dict(target_max_ratio=20, keep_to_drop=9539, drop_to_keep=348, sampled_drop_to_keep=477)


def load_write(path):
    raw = Path(path).read_bytes()
    src = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    # Old WRITE checkpoints predate utility_inputs. Identify the exact run by
    # its recorded epoch loss as well as the split, sampling and model schema.
    cfg = {"utility_inputs": "latent_factors", **src["config"]}
    if (src["schema_version"] != "write-lifecycle-checkpoint-v5"
            or src["epoch"] != 6 or src["train_loss"] != 0.26604063003472417
            or set(src["training_sample_ids"]) != FIT | {"conv-47"}
            or any(src["flip_sampling"].get(k) != v for k, v in SAMPLING.items())
            or src["embedding_provider"] != "local" or Path(src["embedding_model"]) != SNAPSHOT
            or src["field_role_ids"] != FIELD_ROLE_IDS or src["relation_state_ids"] != RELATION_STATE_IDS
            or tuple(src["factor_names"]) != tuple(FACTOR_NAMES)
            or any(cfg.get(k) != v for k, v in WRITE_CONFIG.items())):
        raise ValueError("Expected WRITE v9 B_full seed7 epoch 6 with the original split and BGE snapshot")
    state = src["model_state"]
    with torch.random.fork_rng(devices=[]):
        LifecycleUtilityModel(**cfg).load_state_dict(state, strict=True)
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Non-finite WRITE weights")
    shared = {k: v for k, v in state.items() if not k.startswith("relation_head.")}
    info = dict(arm="B", mode="full", write_epoch=6, write_sha256=hashlib.sha256(raw).hexdigest(),
                transferred_parameters=sum(v.numel() for v in shared.values()),
                fresh_modules=["relation_head", "structural_projection"],
                subquery_sha256=SUBQUERY_SHA, subquery_rows=87)
    return shared, info


def initialize(model, shared):
    fresh = {k for k in model.state_dict() if k.startswith(("relation_head.", "structural_projection."))}
    if set(shared) != set(model.state_dict()) - fresh:
        raise ValueError("Unexpected WRITE to RETRIEVE transfer keys")
    model.load_state_dict({**model.state_dict(), **shared}, strict=True)
    model.requires_grad_(True)


def subqueries(path, fit):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SUBQUERY_SHA:
        raise ValueError("Unexpected v1.8 subqueries")
    groups = defaultdict(list)
    for row in fit:
        groups[row["group_id"]].append(row)
    result = []
    for plan in read_jsonl(path):
        gid = plan["group_id"]
        group = groups.pop(gid)
        query = plan["query"].strip()
        if ([r["option"] for r in group] != [0, 1, 2] or len(plan["targets"]) != 3
                or plan["round"] not in (2, 3) or not query):
            raise ValueError(f"Bad subquery group {gid}")
        for row, (delta, relation, factors) in zip(group, plan["targets"]):
            x = row["inputs"]
            if (row["sample_id"] not in FIT or not x["visible_evidence"] or query == x["question"]
                    or row["round"] != plan["round"] or plan["plan_seq"] >= row["seq"]
                    or len(factors) != len(FACTOR_NAMES)):
                raise ValueError(f"Invalid historical state {gid}")
            action = "EXPAND" if row["operation"] == "RETRIEVE_EXPAND" else "SELECT"
            judgment = dict(delta_utility=delta, relation_state=relation,
                            scores=dict(zip(FACTOR_NAMES, factors)), action=action if delta > 0 else "SKIP")
            result.append(dict(row, group_id=gid + "/qt", inputs=dict(x, question=query), judgment=judgment))
    if len(result) != 87 or len({r["inputs"]["question"] for r in result}) != 20:
        raise ValueError("Incomplete pilot")
    return result
