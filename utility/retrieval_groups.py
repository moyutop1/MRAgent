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
