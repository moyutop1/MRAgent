"""WRITE evaluation policy. Thresholds never change the learned utility or actions."""
from __future__ import annotations

import math

POLICY = "write-retention-v1"
CRITICAL_DELTA = 0.30
MIN_RECALL = 0.95
MIN_RETENTION = 0.95
MAX_MAE = 0.12
OPERATIONS = ("WRITE_CUE", "WRITE_CONTENT")


def _finite(value):
    return value is not None and math.isfinite(value)


def _check(value, threshold, comparison):
    passed = None
    if _finite(value) and _finite(threshold):
        if comparison == ">=":
            passed = value >= threshold
        elif comparison == "<=":
            passed = value <= threshold
        else:
            passed = value < threshold
    return dict(value=value, comparison=comparison, threshold=threshold, passed=passed)


def write_assessment(metrics):
    """Separate numeric eligibility from manual review and non-blocking diagnostics."""
    natural = metrics.get("natural", {})
    ops = natural.get("by_operation", {})
    critical = metrics.get("critical_positive_recall", {}).get(f"delta_gte_{CRITICAL_DELTA:.2f}", {})
    pairs = metrics.get("pair_response", {})
    up = pairs.get("drop_to_keep", {})
    p0 = {
        "overall_critical_recall": _check(
            critical.get("recall") if critical.get("count") else None, MIN_RECALL, ">="
        )
    }
    for name in OPERATIONS:
        op = ops.get(name, {})
        p0[f"natural_{name.lower()}_critical_recall"] = _check(
            op.get("critical_recall") if op.get("critical_count") else None, MIN_RECALL, ">="
        )
    p0.update({
        "natural_positive_utility_retention": _check(
            natural.get("positive_utility_retention"), MIN_RETENTION, ">="
        ),
        "delta_mae": _check(metrics.get("delta_mae"), MAX_MAE, "<="),
        "natural_regret_3_1_vs_keep_all": _check(
            natural.get("asymmetric_regret_3_1"), natural.get("always_keep_regret"), "<"
        ),
    })
    p1 = {
        "balanced_accuracy": _check(metrics.get("balanced_accuracy"), .85, ">="),
        "relation_state_accuracy": _check(metrics.get("relation_state_accuracy"), .95, ">="),
        "keep_to_drop_accuracy": _check(pairs.get("keep_to_drop", {}).get("accuracy"), .80, ">="),
        "recovery_recall": _check(up.get("recovery_recall"), .85, ">="),
        "unchanged_false_flip_rate": _check(pairs.get("unchanged_false_flip_rate"), .10, "<="),
        "drop_to_keep_accuracy": {"value": up.get("accuracy"), "trend": "higher"},
        "natural_content_ba": {
            "value": ops.get("WRITE_CONTENT", {}).get("balanced_accuracy"), "trend": "higher"
        },
    }
    blockers = [name for name, result in p0.items() if result["passed"] is not True]
    return {
        "policy": POLICY,
        "numeric_pass": not blockers,
        "p0": p0,
        "blockers": blockers,
        "p1": p1,
        "review_status": "manual_review_required" if not blockers else "numeric_gate_failed",
        "manual_checks": ["per_conversation_critical_misses", "operation_and_relation_collapse"],
        "natural_critical_by_sample": {
            sample: {key: values.get("natural", {}).get(key)
                     for key in ("critical_count", "critical_missed", "critical_recall")}
            for sample, values in metrics.get("by_sample", {}).items()
        },
    }


def development_selection_key(metrics: dict) -> tuple:
    """Maximize this key on validation only. Keep the first epoch on an exact tie."""
    report = write_assessment(metrics)
    checks = report["p0"]
    # Failing checkpoints are diagnostic. Prefer the longest completed P0
    # prefix (all three recalls together, then retention, MAE, then regret).
    recalls = [entry for name, entry in checks.items() if name.endswith("_critical_recall")]
    stages = (
        all(entry["passed"] for entry in recalls),
        checks["natural_positive_utility_retention"]["passed"],
        checks["delta_mae"]["passed"],
        checks["natural_regret_3_1_vs_keep_all"]["passed"],
    )
    prefix = next((i for i, passed in enumerate(stages) if not passed), len(stages))

    def higher(value):
        return value if _finite(value) else -1.

    def lower(value):
        return -value if _finite(value) else -math.inf

    regret = checks["natural_regret_3_1_vs_keep_all"]["value"]
    failure_scores = (
        min(higher(r["value"]) for r in recalls),
        higher(checks["natural_positive_utility_retention"]["value"]),
        lower(metrics.get("delta_mae")),
        lower(regret),
    )
    diagnostic = 0. if report["numeric_pass"] else failure_scores[prefix]
    by_sample = [higher(s.get("natural", {}).get("critical_recall"))
                 for s in metrics.get("by_sample", {}).values()]
    return (
        int(report["numeric_pass"]), prefix, diagnostic, lower(regret),
        higher(metrics.get("pair_response", {}).get("macro_flip_accuracy")),
        higher(metrics.get("balanced_accuracy")), min(by_sample, default=-1.),
    )
