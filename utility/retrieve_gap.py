"""Frozen v1.10 missing-fact diagnostics. No fitting, selection, or new training targets."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import zipfile

import torch

from utility import train_retrieve_v1 as tr
from utility.build_retrieve_gap_fixture import CASES, SINGLES

BASE = tr.REWRITE_DATA.parent.parent
RUN = tr.OUT.parent / "retrieve_v1_10/conv-47_seed7"
OUT = tr.OUT.parent / "retrieve_gap_v1/conv-47_seed7.zip"
INPUT_SHA = "aba25f74bc15eaba182475cebaad8976a88fb90899b79efec988578d5949b25e"
PRIOR_SHA = "03a16aba4e33b8b2660d1e7d2deebdb68b2334ee88b84fcbc1a4867df72e4a28"
EPOCHS = {"R1": 13, "P1": 11}
VIEWS = ("full", "blank_evidence", "paths_only", "evidence_only", "no_state",
         "without_visible_cosines", "without_visible_vectors")
# A fact about the same answer/event is already present, e.g. examination -> vaccination.
PARTIAL = {3, 19, 46, 50, 110, 114, 42}
# Same candidate observed initially and later without a verbatim match.
KEEP = {91, 95, 67, 131, 140, 86, 72}
COVERED = {10, 100}
EPS = 1e-6


def case_id(row):
    return f"{row['group_id']}/{row['option']}"


def probes():
    raw = Path(__file__).with_name("retrieve_gap_inputs.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != INPUT_SHA:
        raise ValueError("Unexpected conv-47 observation fixture")
    source = json.loads(raw)
    texts = source["texts"]
    observations = {(x["q"], x["seq"], x["candidate"]): x for x in source["observations"]}
    rows, roles = [], defaultdict(list)

    def add(q, seq, mid, role, initial=False):
        obs = observations[q, seq, mid]
        if initial:
            seq = obs["initial"]
            if not seq or seq >= obs["seq"]:
                raise ValueError("Missing initial appearance")
        state = dict(question=obs["question"], candidate=texts[mid],
                     visible_evidence=[] if initial else [texts[m] for m in obs["evidence"]],
                     explored_paths=[] if initial else obs["paths"])
        duplicate = any(t["content"] == texts[mid]["content"] for t in state["visible_evidence"])
        if duplicate != (role == "repeat") or (not initial and not state["visible_evidence"]):
            raise ValueError((q, seq, role))
        row = dict(sample_id="conv-47", question_id=q, operation=tr.OPS[1], inputs=state,
                   group_id=f"conv-47/q{q:04d}/probe{seq:04d}-{mid}", option=0)
        roles[role].append(len(rows))
        rows.append(row)
        return state

    for q, seq, mid, later, other, alt in CASES:
        x = add(q, seq, mid, "gap")
        y = add(q, later, mid, "repeat")
        if (seq >= later or x["question"] != y["question"]
                or any(t not in y["visible_evidence"] for t in x["visible_evidence"])):
            raise ValueError("Unmatched repeat")
        if alt:
            z = add(q, other, alt, "distractor")
            if dict(z, candidate=x["candidate"]) != x:
                raise ValueError("Different pre-decision states")
    for q, seq, mid in SINGLES:
        role = "covered" if q in COVERED else "gap" if q in {114, 42, 86, 72} else "no_gain"
        add(q, seq, mid, role)
    for q, seq, mid, *_ in CASES + SINGLES:
        if q in KEEP | COVERED:
            add(q, seq, mid, "initial", True)
    if len(rows) != len(observations) + len(KEEP | COVERED):
        raise ValueError("Incomplete fixture")
    return rows, roles


def load_data():
    dev = tr.load_release(tr.REWRITE_DATA, "rewrite")
    path = tr.HISTORY_DATA
    if not path.is_file():
        path = path.parent / "release" / path.name
    tr.v17.restore_content_paths(dev, tr.load_release(path, "history"))
    dev = [r for r in dev if r["sample_id"] == "conv-47"]
    path = BASE / "references_v1/internal.inputs.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != tr.v17.REFERENCE_SHA["internal"]:
        raise ValueError("Unexpected internal references")
    refs = tr.v17.replay_inputs(dev, tr.read_jsonl(path))
    pairs, kinds = tr.v110.load_pairs(BASE / "content_pairs_v1", [])
    observed, roles = probes()
    if len(dev) != 1374 or sum(slice_name(r) == "history_CONTENT" for r in refs) != 93:
        raise ValueError("Unexpected internal split")
    return dict(original=dev, references=refs, fit=pairs, observed=observed), kinds, roles


def slice_name(row):
    x = row["inputs"]
    prefix = "history" if x["visible_evidence"] or x["explored_paths"] else "initial"
    return prefix + "_" + row["operation"].removeprefix("RETRIEVE_")


def prepare(rows):
    return tr.prepare(rows, rewrite_only=True, content_paths=True, inference=True)


def datasets(rows, texts, emb):
    # Mask at inference only. Recompute item binding and all cosine features for each view.
    index = {t: i for i, t in enumerate(texts)}
    emb = torch.cat([emb, emb.new_zeros(1, emb.shape[1])])
    cosines = [tr.FEATURES.index(k) for k in ("focus_visible", "question_visible")]
    for view in VIEWS:
        inputs = []
        for row in rows:
            x = row["inputs"].copy()
            if view in ("paths_only", "no_state"):
                x["visible_evidence"] = []
            if view in ("evidence_only", "no_state"):
                x["explored_paths"] = []
            inputs.append(dict(row, inputs=x))
        records, vocab = prepare(inputs)
        lookup = [index[t] for t in vocab]
        for r in records:
            for key in ("support", "query", "neighbor", "context", "state"):
                field = key + "_indices"
                r[field] = [lookup[i] for i in r[field]]
        # Mask after computing the maxima only when isolating the visible vector channel.
        data = tr.dataset(records, emb) if view == "without_visible_vectors" else None
        if view in ("blank_evidence", "without_visible_vectors"):
            for r in records:
                r["state_indices"] = [
                    len(texts) if role == tr.FIELD_ROLE_IDS["CONTENT"] else i
                    for i, role in zip(r["state_indices"], r["state_role_ids"], strict=True)]
        if data is None:
            data = tr.dataset(records, emb)
        if view == "without_visible_cosines":
            for r in records:
                for k in cosines:
                    r["structural_features"][k] = 0.
        yield view, data


def checkpoint(path, arm):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(tr.v18.WRITE_CONFIG, structural_dim=len(tr.FEATURES),
                  relation_state_count=len(tr.RELATIONS), cue_relation_state_count=None, dropout=.1)
    expected = dict(arm="rewrite", holdout="conv-47", epoch=EPOCHS[arm], v17="A",
                    source_sha256=tr.REWRITE_SHA, history_sha256=tr.HISTORY_SHA,
                    review_sha256=tr.hp.INDEX_SHA, snapshot=str(tr.SNAPSHOT), config=config,
                    features=tr.FEATURES, operations=tr.OPS, relations=tr.RELATIONS, factors=tr.FACTOR_NAMES)
    meta = ck["v19"]
    if (any(ck.get(k) != v for k, v in expected.items())
            or ck["reference_replay"]["inputs_sha256"] != tr.v17.REFERENCE_SHA
            or meta["arm"] != arm or meta["retrieve_sha256"] != PRIOR_SHA
            or meta["miss_ratio"] != 1 or meta["miss_scope"] != "both"
            or meta.get("content_pairs") != (tr.v110.config() if arm == "P1" else None)):
        raise ValueError(f"Expected v1.10 {arm} epoch {EPOCHS[arm]} at {path}")
    model = tr.LifecycleUtilityModel(**config)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval(), dict(epoch=ck["epoch"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@torch.inference_mode()
def predict(model, data, device):
    scores = []
    for batch in tr.DataLoader(data, batch_size=60, collate_fn=tr.collate_lifecycle):
        result = tr.forward_batch(model, tr.move_batch(batch, device))
        if not all(torch.isfinite(result[k]).all() for k in ("delta_utility", "relation_logits")):
            raise ValueError("Non-finite output")
        scores.extend(zip(result["delta_utility"].tolist(), result["relation_logits"].argmax(1).tolist()))
    return scores


def compare(pairs):
    # Gap first, covered or irrelevant second. Ranking and the actual signed action differ.
    return dict(n=len(pairs), rank=sum(a-b > EPS for a, b in pairs),
                mean_margin=mean(a-b for a, b in pairs),
                joint=sum(a > 0 >= b for a, b in pairs))


def observed_metrics(rows, roles, scores):
    selections = {}
    by_role = {}
    for role, ids in roles.items():
        selections[role] = dict(n=len(ids), selected=sum(scores[i] > 0 for i in ids))
        by_role[role] = {rows[i]["question_id"]: scores[i] for i in ids}
    gap, repeat, distractor = (by_role[k] for k in ("gap", "repeat", "distractor"))
    initial = by_role["initial"]
    return dict(actions=selections,
                partial=dict(n=len(PARTIAL), selected=sum(gap[q] > 0 for q in PARTIAL)),
                exact=compare([(gap[q], s) for q, s in repeat.items()]),
                same_state=compare([(gap[q], s) for q, s in distractor.items()]),
                triple_correct=sum(gap[q] > 0 >= max(repeat[q], s) for q, s in distractor.items()),
                nonexact_switch=compare([(initial[q], by_role["covered"][q]) for q in sorted(COVERED)]),
                nonexact_keep=dict(n=len(KEEP), joint=sum(min(initial[q], gap[q]) > 0 for q in KEEP)))


def fit_metrics(rows, kinds, scores):
    buckets = defaultdict(list)
    for i, kind in enumerate(kinds):
        pair = scores[2*i:2*i+2]
        buckets[kind].append(pair)
        if kind == "SELECT_SKIP" and rows[2*i+1]["judgment"]["relation_state"] == "redundant":
            buckets["redundant"].append(pair)
    result = {}
    for kind, pairs in buckets.items():
        need = (True, False) if kind == "redundant" else tuple(x == "SELECT" for x in kind.split("_"))
        hits = sum((a > 0, b > 0) == need for a, b in pairs)
        result[kind] = dict(n=len(pairs), joint=hits, joint_rate=hits/len(pairs),
                            before_select=sum(a > 0 for a, b in pairs),
                            after_select=sum(b > 0 for a, b in pairs),
                            mean_drop=mean(a-b for a, b in pairs))
    result["macro_joint"] = mean(result[k]["joint_rate"] for k in tr.v110.COUNTS)
    # Probability a redundant candidate drops more than a still-useful one.
    result["drop_auc"] = mean(.5 if abs(d) <= EPS else float(d > 0)
                              for a, b in buckets["redundant"] for c, e in buckets["SELECT_SELECT"]
                              for d in [(a-b)-(c-e)])
    return result


def anchor_metrics(rows, predictions):
    slices = defaultdict(list)
    for row, (score, relation) in zip(rows, predictions, strict=True):
        j = row["judgment"]
        slices[slice_name(row)].append(dict(gold=j["delta_utility"], pred=score,
                                             gold_relation=j["relation_state"], relation=tr.RELATIONS[relation]))
    result = {key: tr.metrics(values) for key, values in slices.items()}
    history = slices["history_CONTENT"]
    pairs = []
    for i in range(0, len(history), 3):
        group = history[i:i+3]
        pairs.extend((a["pred"], b["pred"]) for a in group for b in group
                     if a["gold"] >= .30 and b["gold"] <= 0)
    result["critical_vs_nonpositive"] = compare(pairs)
    return result


def archived(folder, groups):
    """Replay both common epochs without comparing only the two differently selected epochs."""
    report, expected = {}, {}
    for key, filename in (("original", "epoch_predictions.jsonl"),
                          ("references", "reference_epoch_predictions.jsonl")):
        path = folder / filename
        if not path.is_file():
            continue
        by_epoch = defaultdict(dict)
        with path.open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                epoch = row["epoch"]
                if epoch in EPOCHS.values():
                    by_epoch[epoch][row["case_id"]] = row
        report[key], expected[key] = {}, {}
        for epoch in sorted(EPOCHS.values()):
            rows = groups[key]
            pred = [by_epoch[epoch][case_id(r)] for r in rows]
            if len(by_epoch[epoch]) != len(rows) or any(
                    p["gold"] != round(r["judgment"]["delta_utility"], 5)
                    for p, r in zip(pred, rows, strict=True)):
                raise ValueError(f"Archive mismatch at {path}")
            scores = [(p["pred"], tr.RELATIONS.index(p["relation"])) for p in pred]
            report[key][epoch] = anchor_metrics(rows, scores)["history_CONTENT"]
            expected[key][epoch] = scores
    return report, expected


def summarize(groups, kinds, roles, predictions):
    result = {}
    for key, rows in groups.items():
        values = predictions[key]
        scores = [s for s, _ in values]
        if key == "fit":
            result[key] = fit_metrics(rows, kinds, scores)
        elif key == "observed":
            result[key] = observed_metrics(rows, roles, scores)
        else:
            result[key] = anchor_metrics(rows, values)
    return result


def verify_no_state(groups, predictions):
    # Equal model-visible inputs must give equal predictions up to floating point noise.
    by_input = defaultdict(list)
    for key in ("fit", "observed"):
        for row, (score, _) in zip(groups[key], predictions[key], strict=True):
            x = row["inputs"]
            by_input[x["question"], x["candidate"]["content"], x["candidate"]["time"]].append(score)
    drift = max(max(v) - min(v) for v in by_input.values())
    if drift > 1e-5:
        raise ValueError(f"History leaked through no_state or numerical drift {drift}")
    return drift


def evaluate(model, device, groups, kinds, roles, texts, emb, expected, epoch):
    summary, details = {}, []
    names = {i: role for role, ids in roles.items() for i in ids}
    rows = [r for values in groups.values() for r in values]
    for view, data in datasets(rows, texts, emb):
        scores = predict(model, data, device)
        offset, parts = 0, {}
        for key, records in groups.items():
            part = parts[key] = scores[offset:offset+len(records)]
            offset += len(records)
            if view == "full":
                for i, row in enumerate(records):
                    x = row["inputs"]
                    item = dict(group=key, case_id=case_id(row), q=row["question_id"],
                                slice=slice_name(row), n_evidence=len(x["visible_evidence"]),
                                n_paths=len(x["explored_paths"]))
                    if key == "observed":
                        item.update(role=names[i], inputs=x,
                                    partial=names[i] == "gap" and row["question_id"] in PARTIAL)
                    else:
                        item.update(gold=row["judgment"]["delta_utility"],
                                    gold_relation=row["judgment"]["relation_state"])
                    if key == "fit":
                        item.update(transition=kinds[i//2], pair=i//2, endpoint=i%2)
                    details.append(item)
            for i, (score, relation) in enumerate(part, offset-len(records)):
                details[i][view] = dict(delta=score, relation=tr.RELATIONS[relation])
        if len(scores) != offset:
            raise ValueError("Incomplete model predictions")
        report = summary[view] = summarize(groups, kinds, roles, parts)
        if view == "no_state":
            report["max_duplicate_drift"] = verify_no_state(groups, parts)
        if view == "full":
            report["replay"] = {}
            for key, old in expected.items():
                pairs = list(zip(old[epoch], parts[key], strict=True))
                report["replay"][key] = dict(
                    max_abs_error=max(abs(a[0]-b[0]) for a, b in pairs),
                    action_changes=sum((a[0] > 0) != (b[0] > 0) for a, b in pairs))
        observed = report["observed"]
        history = report["references"]["history_CONTENT"]
        print(view, "partial", observed["partial"]["selected"], "/7",
              "triples", observed["triple_correct"], "/12",
              "fit drop AUC", round(report["fit"]["drop_auc"], 4),
              "history misses", history["false_skip"], "false admits", history["false_admit"])
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN, help="Directory containing R1/ and P1/")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check-only", action="store_true", help="CPU input checks, no checkpoints needed")
    args = parser.parse_args()
    if args.output.suffix != ".zip":
        parser.error("Choose a .zip report path")
    torch.set_num_threads(2)
    groups, kinds, roles = load_data()
    rows = [r for values in groups.values() for r in values]
    _, texts = prepare(rows)
    controls = {}
    for policy in ("admit_all", "reject_exact"):
        values = []
        for row in groups["observed"]:
            x = row["inputs"]
            dup = any(e["content"] == x["candidate"]["content"] for e in x["visible_evidence"])
            values.append(-1 if policy == "reject_exact" and dup else 1)
        controls[policy] = observed_metrics(groups["observed"], roles, values)
    report = dict(counts={k: len(v) for k, v in groups.items()}, controls=controls,
                  fixture_sha256=INPUT_SHA, snapshot=str(tr.SNAPSHOT), prior_sha256=PRIOR_SHA,
                  epochs=EPOCHS, models={})
    print(report["counts"], "unique texts", len(texts))
    if args.check_only:
        print("Roles", {k: len(v) for k, v in roles.items()})
        print("Input check passed. No model scored.")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required by the frozen local BGE encoder")
    models = {}
    for arm in EPOCHS:
        path = args.run / arm / "model.best_internal.pt"
        models[arm], report["models"][arm] = checkpoint(path, arm)
    emb = tr.embed(texts, 128)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for arm, model in models.items():
            print(arm, "epoch", EPOCHS[arm])
            entry = report["models"][arm]
            entry["matched_epochs"], expected = archived(args.run / arm, groups)
            entry["views"], details = evaluate(model.cuda(), "cuda", groups, kinds, roles, texts,
                                                emb, expected, EPOCHS[arm])
            model.cpu()
            print("Replay vs saved scores", entry["views"]["full"]["replay"])
            content = "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in details)
            archive.writestr(arm + ".jsonl", content)
        archive.writestr("summary.json", json.dumps(report, indent=2, allow_nan=False))
    temp.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
