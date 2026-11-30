import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from llm.rag_utils import get_embeddings
from utility.evaluator import temporal_features


ORIGIN_RE = re.compile(r"D(\d+):\d+")
NEGATION_RE = re.compile(r"\b(?:not|never|cannot|can't|won't|didn't|doesn't)\b", re.I)
PARAPHRASES = (
    (" shared a photo of ", " showed a picture of "),
    (" recently ", " lately "),
    (" said ", " stated "),
    (" thought ", " believed "),
    (" thinks ", " believes "),
    (" started ", " began "),
    (" finished ", " completed "),
    (" made ", " created "),
    (" got ", " obtained "),
    (" plans to ", " intends to "),
    (" wants to ", " intends to "),
    (" enjoys ", " likes "),
    (" really ", " genuinely "),
    (" photo ", " picture "),
)
NEGATED_VERBS = (
    ("said", "did not say"),
    ("shared", "did not share"),
    ("asked", "did not ask"),
    ("told", "did not tell"),
    ("felt", "did not feel"),
    ("thought", "did not think"),
    ("found", "did not find"),
    ("won", "did not win"),
    ("made", "did not make"),
    ("got", "did not get"),
    ("started", "did not start"),
    ("finished", "did not finish"),
    ("watched", "did not watch"),
    ("recommended", "did not recommend"),
    ("received", "did not receive"),
    ("wrote", "did not write"),
    ("went", "did not go"),
    ("took", "did not take"),
    ("gave", "did not give"),
    ("tried", "did not try"),
    ("learned", "did not learn"),
    ("loves", "does not love"),
    ("likes", "does not like"),
    ("enjoys", "does not enjoy"),
    ("wants", "does not want"),
    ("plans", "does not plan"),
    ("thinks", "does not think"),
    ("believes", "does not believe"),
    ("considers", "does not consider"),
    ("prefers", "does not prefer"),
    ("needs", "does not need"),
    ("owns", "does not own"),
    ("plays", "does not play"),
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def session_times(dump_dir, sample_id):
    times = {}
    for row in read_jsonl(dump_dir / f"{sample_id}_rewrite.jsonl"):
        session_id, rewrite = next(iter(row.items()))
        times[session_id] = rewrite["conversation_time"]
    return times


def item_time(item, times, fallback):
    match = ORIGIN_RE.search(str(item.get("origin") or ""))
    if not match:
        return fallback
    return times.get(f"session_{match.group(1)}", fallback)


def source_lines(source):
    if isinstance(source, str):
        return [line for line in source.splitlines() if line.strip()]
    return [json.dumps(source, ensure_ascii=False)]


def paraphrase(text):
    padded = f" {text.strip()} "
    changed = False
    for old, new in PARAPHRASES:
        if old.lower() in padded.lower():
            padded = re.sub(re.escape(old), new, padded, count=1, flags=re.I)
            changed = True
    result = padded.strip()
    if changed:
        return result
    return f"An equivalent stored fact records: {result}"


def contradiction(text):
    for auxiliary in ("is", "are", "was", "were", "has", "have", "had", "can", "could", "will", "would", "should", "must"):
        pattern = re.compile(rf"\b{auxiliary}\b", re.I)
        if pattern.search(text):
            return "Conflicting earlier memory: " + pattern.sub(
                lambda match: match.group(0) + " not", text, count=1
            )
    for verb, replacement in NEGATED_VERBS:
        pattern = re.compile(rf"\b{verb}\b", re.I)
        if pattern.search(text):
            return "Conflicting earlier memory: " + pattern.sub(
                replacement, text, count=1
            )
    return "Conflicting earlier memory denies that " + text[0].lower() + text[1:]


def spread_sample(records, count, rng, require_selected=False):
    groups = defaultdict(list)
    for record in records:
        if require_selected and not record["selected_items"]:
            continue
        groups[record["session_id"]].append(record)
    for group in groups.values():
        rng.shuffle(group)
    session_ids = sorted(groups, key=lambda value: int(value.split("_")[1]))
    chosen = []
    while len(chosen) < count:
        progressed = False
        for session_id in session_ids:
            if groups[session_id]:
                chosen.append(groups[session_id].pop())
                progressed = True
                if len(chosen) == count:
                    break
        if not progressed:
            raise ValueError(f"Only {len(chosen)} records available for {count} examples")
    return chosen


def load_natural_records(dump_dir, sample_id):
    times = session_times(dump_dir, sample_id)
    records = []
    paths = sorted(
        dump_dir.glob("session_*_write_decisions.jsonl"),
        key=lambda path: int(path.name.split("_")[1]),
    )
    for path in paths:
        for decision in read_jsonl(path):
            if decision["operation"] != "WRITE":
                continue
            session_id = decision["session_id"]
            conversation_time = times[session_id]
            candidate = decision["judge_input"]["candidate"]
            selected = decision["judge_input"]["selected_set"]
            case_id = f"{sample_id}:WRITE:{session_id}:{decision['sequence']}"
            records.append({
                "case_id": case_id,
                "sample_id": sample_id,
                "session_id": session_id,
                "sequence": decision["sequence"],
                "candidate_stage": decision["candidate_stage"],
                "candidate_text": candidate["text"],
                "candidate_origin": candidate["origin"],
                "candidate_time": conversation_time,
                "selected_items": [
                    {
                        "id": item["id"],
                        "text": item["text"],
                        "origin": item["origin"],
                        "time": item_time(item, times, conversation_time),
                    }
                    for item in selected
                ],
                "context_texts": [
                    "operation: estimate marginal WRITE utility",
                    *source_lines(decision["judge_input"]["source"]),
                ],
                "context_time": conversation_time,
                "label": decision["label"],
                "split": "train",
                "synthetic": False,
                "counterfactual_type": "natural",
            })
    return records, times


def add_contradiction_keeps(records, count, times, rng):
    eligible = [
        record for record in records
        if record["label"] == 1
        and int(record["session_id"].split("_")[1]) > 1
        and not NEGATION_RE.search(record["candidate_text"])
    ]
    for record in spread_sample(eligible, count, rng):
        session_index = int(record["session_id"].split("_")[1])
        earlier_time = times.get(
            f"session_{session_index - 1}", record["candidate_time"]
        )
        record["selected_items"].append({
            "id": f"synthetic:conflict:{record['case_id']}",
            "text": contradiction(record["candidate_text"]),
            "origin": "synthetic",
            "time": earlier_time,
        })
        record["synthetic"] = True
        record["counterfactual_type"] = "contradiction_keep"


def add_drop_counterfactuals(records, target_drops, rng):
    natural_drops = sum(record["label"] == 0 for record in records)
    needed = target_drops - natural_drops
    if needed < 0:
        raise ValueError(
            f"Natural DROP count {natural_drops} exceeds target {target_drops}"
        )
    counts = {
        "exact_repeat": needed // 3,
        "semantic_rewrite": needed // 3,
        "fusion_coverage": needed // 3,
    }
    for name in list(counts)[:needed % 3]:
        counts[name] += 1

    positives = [
        record for record in records
        if record["label"] == 1
        and record["counterfactual_type"] == "natural"
    ]
    available = list(positives)
    additions = []
    for negative_type, count in counts.items():
        chosen = spread_sample(
            available, count, rng,
            require_selected=negative_type == "fusion_coverage",
        )
        chosen_ids = {record["case_id"] for record in chosen}
        available = [
            record for record in available if record["case_id"] not in chosen_ids
        ]
        for source in chosen:
            record = copy.deepcopy(source)
            if negative_type == "exact_repeat":
                covering_text = source["candidate_text"]
            elif negative_type == "semantic_rewrite":
                covering_text = paraphrase(source["candidate_text"])
            else:
                related = source["selected_items"][-1]["text"]
                covering_text = (
                    f"Combined stored memory: {paraphrase(source['candidate_text'])} "
                    f"Related information: {related}"
                )
            record["selected_items"].append({
                "id": f"synthetic:{negative_type}:{source['case_id']}",
                "text": covering_text,
                "origin": source["candidate_origin"],
                "time": source["candidate_time"],
            })
            record["case_id"] = f"{source['case_id']}:CF:{negative_type}"
            record["label"] = 0
            record["synthetic"] = True
            record["counterfactual_type"] = negative_type
            record["counterfactual_of"] = source["case_id"]
            additions.append(record)
    records.extend(additions)


def build_write_text_records(
    decision_dir, sample_id, target_drops=155, contradiction_keeps=40, seed=7,
):
    rng = random.Random(seed)
    records, times = load_natural_records(Path(decision_dir), sample_id)
    add_contradiction_keeps(records, contradiction_keeps, times, rng)
    add_drop_counterfactuals(records, target_drops, rng)
    return records


def encode_write_records(text_records):
    texts = list(dict.fromkeys(
        text
        for record in text_records
        for text in (
            [record["candidate_text"]]
            + [item["text"] for item in record["selected_items"]]
            + record["context_texts"]
        )
    ))
    embeddings = get_embeddings(texts)
    vectors = dict(zip(texts, embeddings))
    input_dim = embeddings.shape[1] + 6

    def vector(text, event_time, conversation_time):
        return np.concatenate((
            vectors[text],
            np.asarray(
                temporal_features(event_time, conversation_time),
                dtype=np.float32,
            ),
        )).astype(np.float32)

    tensors = []
    metadata = []
    for record in text_records:
        selected = [
            vector(item["text"], item["time"], item["time"])
            for item in record["selected_items"]
        ]
        tensors.append({
            "operation": 0,
            "candidate": vector(
                record["candidate_text"],
                record["candidate_time"],
                record["candidate_time"],
            )[None],
            "selected": (
                np.stack(selected)
                if selected else np.empty((0, input_dim), dtype=np.float32)
            ),
            "context": np.stack([
                vector(text, record["context_time"], record["context_time"])
                for text in record["context_texts"]
            ]),
            "label": record["label"],
            "split": record["split"],
            "sample_id": record["sample_id"],
            "case_id": record["case_id"],
        })
        metadata.append({
            key: value for key, value in record.items()
            if key not in {"context_texts", "selected_items"}
        } | {
            "operation": "WRITE",
            "selected_items": record["selected_items"],
        })
    return tensors, metadata


def build_write_examples(
    decision_dir, sample_id, target_drops=155, contradiction_keeps=40, seed=7,
):
    text_records = build_write_text_records(
        decision_dir, sample_id, target_drops, contradiction_keeps, seed
    )
    tensors, metadata = encode_write_records(text_records)
    counts = Counter((record["label"], record["counterfactual_type"])
                     for record in text_records)
    return tensors, metadata, counts
