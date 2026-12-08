import random


def oversample_nonterminal_groups(groups, repeat):
    """Repeat positive-bearing groups without duplicating terminal stop groups."""
    if repeat < 1:
        raise ValueError("nonterminal repeat must be at least 1")
    expanded = []
    for group in groups:
        copies = repeat if any(record["label"] for record in group) else 1
        expanded.extend([group] * copies)
    return expanded


def top_scored_indices(indices, scores, limit):
    """Keep the highest-scoring indices with a stable index tie-break."""
    indices = list(indices)
    if limit <= 0 or len(indices) <= limit:
        return indices
    return sorted(indices, key=lambda index: (-scores[index], index))[:limit]


def stratified_question_splits(strata, seed):
    """Return near-70/15/15 splits while keeping every stratum represented."""
    rng = random.Random(seed)
    splits = {}
    for key in sorted(strata):
        indices = list(strata[key])
        if len(indices) < 3:
            raise ValueError(
                f"Stratum {key!r} needs at least three questions, got {len(indices)}"
            )
        rng.shuffle(indices)
        train_count = min(round(len(indices) * 0.70), len(indices) - 2)
        validation_count = max(1, round(len(indices) * 0.15))
        validation_count = min(
            validation_count, len(indices) - train_count - 1
        )
        train_end = train_count
        validation_end = train_end + validation_count
        for index in indices[:train_end]:
            splits[index] = "train"
        for index in indices[train_end:validation_end]:
            splits[index] = "validation"
        for index in indices[validation_end:]:
            splits[index] = "test"
    return splits


def greedy_retrieval_stages(positive_indices, negative_indices):
    """Build teacher-forced groups that mirror greedy online retrieval.

    At each stage every unselected gold candidate is a valid next choice and
    every negative candidate remains available.  Once all positives have been
    selected, a terminal all-negative group teaches the selector to stop.
    """
    positives = list(positive_indices)
    negatives = list(negative_indices)
    if len(set(positives)) != len(positives):
        raise ValueError("positive_indices contains duplicates")
    if len(set(negatives)) != len(negatives):
        raise ValueError("negative_indices contains duplicates")
    if set(positives) & set(negatives):
        raise ValueError("positive_indices and negative_indices overlap")

    selected = []
    for stage, chosen_index in enumerate(positives):
        remaining_positives = positives[stage:]
        yield {
            "stage": stage,
            "candidate_indices": remaining_positives + negatives,
            "positive_indices": frozenset(remaining_positives),
            "selected_indices": tuple(selected),
            "terminal": False,
        }
        selected.append(chosen_index)

    if negatives:
        yield {
            "stage": len(positives),
            "candidate_indices": negatives,
            "positive_indices": frozenset(),
            "selected_indices": tuple(selected),
            "terminal": True,
        }
