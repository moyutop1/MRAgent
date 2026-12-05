import math
from collections import defaultdict


def grouped_retrieval_metrics(rows, threshold):
    """Measure one greedy keep/stop decision per retrieval group."""
    groups = defaultdict(list)
    for row in rows:
        if row.get("operation") == 1 and row.get("group_id") is not None:
            groups[row["group_id"]].append(row)

    nonterminal = []
    terminal = []
    for group in groups.values():
        if any(row["label"] for row in group):
            nonterminal.append(group)
        else:
            terminal.append(group)
    if not groups:
        return {}

    top1_correct = sum(
        max(group, key=lambda row: row["probability"])["label"] == 1
        for group in nonterminal
    )
    accepted_correct = sum(
        (best := max(group, key=lambda row: row["probability"]))["label"] == 1
        and best["probability"] >= threshold
        for group in nonterminal
    )
    stopped_correct = sum(
        max(row["probability"] for row in group) < threshold
        for group in terminal
    )

    result = {
        "retrieval_group_count": len(groups),
        "retrieval_nonterminal_group_count": len(nonterminal),
        "retrieval_terminal_group_count": len(terminal),
    }
    if nonterminal:
        result["retrieval_top1_accuracy"] = top1_correct / len(nonterminal)
        result["retrieval_nonterminal_accuracy"] = (
            accepted_correct / len(nonterminal)
        )
    if terminal:
        result["retrieval_terminal_accuracy"] = stopped_correct / len(terminal)
    if nonterminal and terminal:
        result["retrieval_group_balanced_accuracy"] = 0.5 * (
            accepted_correct / len(nonterminal)
            + stopped_correct / len(terminal)
        )
    result["retrieval_group_accuracy"] = (
        accepted_correct + stopped_correct
    ) / len(groups)
    return result


def best_group_threshold(rows):
    """Calibrate keep/stop threshold on group-balanced greedy accuracy."""
    initial = grouped_retrieval_metrics(rows, 0.5)
    if (
        not initial
        or not initial.get("retrieval_nonterminal_group_count")
        or not initial.get("retrieval_terminal_group_count")
    ):
        return None

    groups = defaultdict(list)
    for row in rows:
        if row.get("operation") == 1 and row.get("group_id") is not None:
            groups[row["group_id"]].append(row)
    # Keep/stop decisions change only when the maximum score of a group is
    # crossed, so using every one of the tens of thousands of candidate scores
    # would be equivalent but unnecessarily quadratic.
    values = sorted({
        max(row["probability"] for row in group)
        for group in groups.values()
    })
    candidates = {0.0, 1.000001}
    for value in values:
        candidates.add(value)
        candidates.add(math.nextafter(value, math.inf))

    best_threshold = 0.5
    best_key = (float("-inf"),) * 3
    for threshold in candidates:
        metrics = grouped_retrieval_metrics(rows, threshold)
        key = (
            metrics["retrieval_group_balanced_accuracy"],
            metrics["retrieval_group_accuracy"],
            -abs(threshold - 0.5),
        )
        if key > best_key:
            best_key = key
            best_threshold = threshold
    return best_threshold
