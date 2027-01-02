"""Matched continuation from A with and without history contrasts."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import zipfile

import torch
from torch.nn import functional as F

from utility import build_history_contrasts as b
from utility import retrieve_acd as acd
from utility import retrieve_gap as gap
from utility import train_retrieve_v1 as tr

OUT = tr.OUT.parent / "retrieve_history_controls_v1"
# Check member content, independent of zlib version and ZIP timestamps.
PAIR_SHA = {"trace": "97ec127d6bd61a29e6e820ebe4a4c9e26c6df09f38562c99d75034c3711a0538",
            "counterfactual": "401a7b3173f268d7bf6fd6a8fbcd6f6bdcc221e1c0c3c2ea5ffd67f3048d8adc"}
LINK_SHA = "936324c1160a60ffa2a961d0855acea0fea24e08d8b2ed999fe8c58505df6956"
PAIR_WEIGHT = .10


def load_release(path):
    with zipfile.ZipFile(path) as z:
        def checked(name, expected):
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected release member {name}")
            return data
        pool = list(map(json.loads, gzip.decompress(checked("fit.semantic.jsonl.gz", b.FIT_SHA)).splitlines()))
        schedule = list(map(json.loads, gzip.decompress(checked("epochs.jsonl.gz", b.EPOCH_SHA)).splitlines()))
        links = json.loads(checked("links.json", LINK_SHA))
        pairs = {}
        for source, sha in PAIR_SHA.items():
            for p in map(json.loads, checked(source + ".jsonl", sha).splitlines()):
                uid = b.fingerprint([p["before"], p["after"]])
                if p["uid"] != uid or p["source"] != source or uid in pairs:
                    raise ValueError("Repeated or inconsistent pair")
                pairs[uid] = p
    path = b.BASE / "references_v1/fit.inputs.jsonl.gz"
    if b.digest(path) != tr.v17.REFERENCE_SHA["fit"]:
        raise ValueError("Unexpected references")
    extra = tr.v18.subqueries(b.BASE / "v1_8/subqueries.jsonl", tr.read_jsonl(path))
    old, kinds = tr.v110.load_pairs(b.BASE / "content_pairs_v1", [])
    main = pool + extra
    rows = {b.key(r): r for r in main + old}
    positive = {k for k, r in rows.items() if r["judgment"]["action"] == "SELECT"}
    if (len(rows) != 8823 or any(r["sample_id"] not in b.FIT for r in rows.values())
            or positive != set(links) or set(links.values()) != set(pairs)):
        raise ValueError("Missing coverage or fit leakage")
    anchors = {}
    for k, uid in links.items():
        b.validate(pairs[uid], rows[k])
        anchors[uid] = rows[k]
    contrasts = []
    for uid, pair in pairs.items():
        r = anchors[uid]
        for i, endpoint in enumerate(("before", "after")):
            contrasts.append(dict(sample_id=r["sample_id"], question_id=r["question_id"],
                                  operation=b.CONTENT, group_id=uid, option=i, inputs=pair[endpoint],
                                  source=pair["source"]))
    starts = {r["group_id"]: i for i, r in enumerate(pool) if i % 3 == 0}
    epochs = []
    for epoch, plan in enumerate(schedule, 1):
        expected = Counter({(op, flag): 576 for op in tr.OPS for flag in (False, True)})
        ids = [starts[g] for g in plan["groups"]]
        if (epoch != plan["epoch"] or len(set(ids)) != len(ids)
                or Counter((pool[i]["operation"], bool(pool[i]["inputs"]["visible_evidence"]))
                           for i in ids) != expected):
            raise ValueError("Bad reviewed triple schedule")
        epochs.append(ids + list(range(len(pool), len(main), 3)))
    if len(epochs) != 16 or set().union(*epochs) != set(range(0, len(main), 3)):
        raise ValueError("Training schedule omitted existing triples")
    return main, old, kinds, contrasts, epochs


def sign_loss(logits):
    """Pair order supplies signs only. Do not impute deltas, factors or relations."""
    before, after = logits.reshape(-1, 2).unbind(1)
    return ((F.softplus(-4*before) + F.softplus(4*after)) / 2
            + F.softplus(4*(after-before)) / 4).mean()


def fit_report(contrasts, scores):
    if len(contrasts) != len(scores) or len(scores) % 2:
        raise ValueError("Incomplete pair predictions")
    by_source = defaultdict(list)
    for i in range(0, len(scores), 2):
        by_source[contrasts[i]["source"]].append((scores[i][0], scores[i+1][0]))
    return {source: dict(gap.compare(pairs), selected_before=sum(x > 0 for x, _ in pairs),
                         selected_after=sum(y > 0 for _, y in pairs)) for source, pairs in by_source.items()}


def prepare(main, old, contrasts, evaluation):
    # Supervision only for original data. Inference placeholders for both new sides.
    records, prefix = tr.prepare(main + old, rewrite_only=True, content_paths=True)
    all_records, texts = gap.prepare(main + old + contrasts + evaluation)
    if texts[:len(prefix)] != prefix:
        raise ValueError("Vocabulary mismatch")
    n, m = len(records), len(records) + len(contrasts)
    return [records[:len(main)], records[len(main):], all_records[n:m], all_records[m:]], texts


def train_epoch(model, optimizer, datasets, starts, kinds, seed, epoch, enabled, device):
    main, old, contrasts, _ = datasets
    model.train()
    loader = tr.batches(main, 60, seed + epoch, starts=list(starts))
    plan = tr.v110.schedule(kinds, seed, epoch, len(loader))
    order = list(range(len(contrasts)//2))
    random.Random(f"history:{seed}:{epoch}").shuffle(order)
    totals = Counter()

    def forward(dataset, indices):
        raw = tr.collate_lifecycle([dataset[i] for i in indices])
        batch = tr.move_batch(raw, device)
        return tr.forward_batch(model, batch), batch

    for step, raw in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        batch = tr.move_batch(raw, device)
        pred = tr.forward_batch(model, batch)
        loss = tr.objective(pred, batch, equal_expand=True, positive_expand=True,
                            balanced_content=True, penalize_content=True)
        loss.backward()
        totals["main_rows"] += len(raw["case_id"])
        totals["main_loss"] += loss.item()
        ids, weights = plan[step]
        if ids:
            out, batch = forward(old, ids)
            old_loss = tr.v110.objective(out, batch, weights)
            (tr.v110.WEIGHT * old_loss).backward()
            totals["old_pairs"] += len(ids)//2
        chosen = order[step::len(loader)]
        if enabled and chosen:
            # Preserve exactly the same main and v1.10 pair dropout stream in both arms.
            cuda = torch.device(device).type == "cuda"
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
                aux_seed = 1000000 + seed + epoch * len(loader) + step
                torch.random.default_generator.manual_seed(aux_seed)
                if cuda:
                    torch.cuda.manual_seed(aux_seed)
                out, _ = forward(contrasts, [j for i in chosen for j in (2*i, 2*i+1)])
                new_loss = sign_loss(out["utility_logit"])
                (PAIR_WEIGHT * len(chosen)*len(loader)/len(order) * new_loss).backward()
                totals["new_pairs"] += len(chosen)
                totals["sign_loss"] += new_loss.item() * len(chosen)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    if (totals["main_rows"] != len(starts)*3 or totals["old_pairs"] != len(kinds)
            or totals["new_pairs"] != len(order)*int(enabled)):
        raise ValueError("Incomplete training epoch")
    totals["main_loss"] /= len(loader)
    if enabled:
        totals["sign_loss"] /= len(order)
    return dict(totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, default=b.RELEASE)
    p.add_argument("--run", type=Path, default=gap.RUN)
    p.add_argument("--epochs", type=int, choices=range(1, 17), default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    main_rows, old, kinds, contrasts, epochs = load_release(args.release)
    groups, dev_kinds, roles = gap.load_data()
    evaluation = [r for rows in groups.values() for r in rows]
    blocks, texts = prepare(main_rows, old, contrasts, evaluation)
    print("main, old pair endpoints, new endpoints, diagnostic rows", list(map(len, blocks)))
    print("texts", len(texts), "scheduled rows per epoch", len(epochs[0])*3)
    if args.check_only:
        print("Fit split, release checksums, coverage, input schema and schedule OK")
        return
    if not torch.cuda.is_available():
        p.error("CUDA required")
    init = args.run / "P1/model.best_internal.pt"
    base, meta = gap.checkpoint(init, "P1")
    emb = tr.embed(texts, 128)
    datasets = [tr.dataset(block, emb) for block in blocks]
    folder = OUT / f"conv-47_seed{args.seed}_epochs{args.epochs}"
    folder.mkdir(parents=True, exist_ok=True)
    summary = dict(initial=meta, seed=args.seed, epochs=args.epochs, release=b.digest(args.release),
                   pair_weight=PAIR_WEIGHT, learning_rate=1e-5, history={})
    results = {}
    for arm in ("A0", "A1"):
        model = tr.LifecycleUtilityModel(**base.checkpoint_config())
        model.load_state_dict(base.state_dict())
        model.cuda()
        torch.manual_seed(args.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=summary["learning_rate"], weight_decay=.01)
        history = summary["history"][arm] = []
        for e, starts in enumerate(epochs[:args.epochs], 1):
            train = train_epoch(model, optimizer, datasets, starts, kinds, args.seed, e, arm == "A1", "cuda")
            model.eval()
            with torch.random.fork_rng(devices=[]):
                pred = gap.predict(model, datasets[-1], "cuda")
                fit_scores = gap.predict(model, datasets[2], "cuda")
            split = {}
            offset = 0
            for k, rows in groups.items():
                split[k] = pred[offset:offset+len(rows)]
                offset += len(rows)
            metrics = gap.summarize(groups, dev_kinds, roles, split)
            metrics["fit_contrasts_only"] = fit_report(contrasts, fit_scores)
            history.append(dict(epoch=e, train=train, metrics=metrics))
            print(arm, e, train, "switch", metrics["observed"]["exact"]["joint"],
                  "retention", metrics["references"]["history_CONTENT"]["positive_retention"], flush=True)
        # Fixed final epoch. No selection on the new probes.
        results[arm] = [v for v, _ in pred]
        torch.save(dict(config=model.checkpoint_config(), model_state_dict=model.state_dict(),
                        epoch=args.epochs, initial=meta, arm=arm, seed=args.seed, release=summary["release"]),
                   folder / (arm + ".final.pt"))
        del model, optimizer
    target = folder.with_suffix(".zip")
    acd.save(target, groups, summary, results)
    print(target)


if __name__ == "__main__":
    main()
