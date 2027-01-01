"""Train-only sampling of complete triples. Never apply this to evaluation data."""
from collections import defaultdict, Counter
import hashlib
import random

# (operation id, has history) -> group counts with 0, 1, 2, 3 positive options
# All 409 positive-bearing history groups are retained in each main-arm epoch.
QUOTAS = {
    (0, False): (3, 146, 48, 4),
    (1, False): (33, 325, 224, 33),
    (0, True): (18, 87, 23, 6),
    (1, True): (117, 197, 75, 21),
}
# v1.3 uses only the five fit conversations. Retain every positive-bearing
# history triple, with 40% history for each route and 511/1488 positive
# history rows. The rotating windows cover every pool within 16 epochs.
REWRITE_QUOTAS = {
    (0, False): (4, 211, 70, 6),
    (1, False): (24, 225, 179, 25),
    (0, True): (27, 133, 26, 8),
    (1, True): (77, 158, 57, 10),
}
REWRITE_COUNTS = (1240, 1488, 511, 249)
# Interim 1:1 fit schedule on the already judged release. Rotate more distinct
# all-negative groups, never duplicate a positive triple or borrow dev rows.
EQUAL_EXPAND = {**REWRITE_QUOTAS, (0, True): (124, 133, 26, 8)}
POSITIVE_EXPAND = {**EQUAL_EXPAND, (0, True): (89, 163, 31, 8)}
BALANCED_CONTENT = {**POSITIVE_EXPAND, (1, True): (193, 191, 59, 10)}
FIT = {'conv-26', 'conv-30', 'conv-41', 'conv-43', 'conv-44'}


def history_weights(old, new):
    """Match the original weighted positive fraction at the new group count."""
    old_positives = sum(n * k for k, n in enumerate(old))
    new_positives = sum(n * k for k, n in enumerate(new))
    bearing = sum(new) * old_positives / (sum(old) * new_positives)
    nonpositive = (sum(new) - bearing * sum(new[1:])) / new[0]
    return bearing, nonpositive


def expand_weights(positive_expand=False):
    return history_weights(REWRITE_QUOTAS[0, True], (POSITIVE_EXPAND if positive_expand else EQUAL_EXPAND)[0, True])


def content_weights():
    return history_weights(REWRITE_QUOTAS[1, True], BALANCED_CONTENT[1, True])


def epoch_groups(records, seed, epoch, control=False, *, rewrite=False, equal_expand=False,
                 positive_expand=False, balanced_content=False, subqueries=False):
    if control and rewrite:
        raise ValueError('Resampling is only defined for the v1.1 control')
    plan = REWRITE_QUOTAS if rewrite else QUOTAS
    if balanced_content and not positive_expand:
        raise ValueError("Balanced CONTENT requires the reviewed EXPAND pool")
    if equal_expand or positive_expand:
        if not rewrite:
            raise ValueError("Equal EXPAND requires rewrite groups")
        plan = POSITIVE_EXPAND if positive_expand else EQUAL_EXPAND
        if balanced_content:
            plan = BALANCED_CONTENT
    if epoch < 1 or len(records) % 3:
        raise ValueError('Expected full triples and one-based epoch')
    pools = defaultdict(list)
    extra = []
    seen = set()
    for i in range(0, len(records), 3):
        group = records[i:i+3]
        first = group[0]
        key = (first['operation'], bool(first['state_indices']))
        gid = first['group_id']
        if (gid in seen or key not in plan or first['sample_id'] not in FIT or
                any(r['sample_id'] != first['sample_id'] or r['group_id'] != gid or
                    (r['operation'], bool(r['state_indices'])) != key or
                    r['case_id'] != f'{gid}/{j}' for j, r in enumerate(group))):
            raise ValueError('Bad fit group: ' + gid)
        seen.add(gid)
        if subqueries and gid.endswith('/qt'):
            if not key[1]:
                raise ValueError('Subquery requires history')
            extra.append(i)
            continue
        pools[key, sum(r['delta_target'] > 0 for r in group)].append(i)
    ids = []
    for key, quotas in plan.items():
        for positives, count in enumerate(quotas):
            pool = pools[key, positives]
            if not pool or (len(pool) < count and not (control and key[1])):
                raise ValueError(f'Insufficient groups for {key}, {positives} positives')
            if not control and key[1] and positives and len(pool) != count:
                raise ValueError('Unexpected positive history pool')
            # A fixed shuffled ring gives disjoint successive windows until wraparound.
            # Only the v1.1 control may wrap more than once in a single epoch.
            random.Random(f'balanced:{seed}:{key}:{positives}').shuffle(pool)
            start = (epoch-1)*count
            ids.extend(pool[j % len(pool)] for j in range(start, start+count))
    if subqueries:
        if not balanced_content or len(extra) != 29:
            raise ValueError('Missing subquery groups or base schedule')
        ids.extend(extra)
    if not control and len(set(ids)) != len(ids):
        raise ValueError('Duplicate in main epoch')
    metrics = {}
    for op, title in [(0, 'expand'), (1, 'content'), (None, 'all')]:
        for h in (False, True):
            selected = [i for i in ids if bool(records[i]['state_indices']) == h
                        and (op is None or records[i]['operation'] == op)]
            rows = [r for i in selected for r in records[i:i+3]]
            p = sum(r['delta_target'] > 0 for r in rows)
            metrics[title + ('_history' if h else '_initial')] = dict(
                n=len(rows), positive=p, rate=p/len(rows), distinct_groups=len(set(selected)),
                critical=sum(r['delta_target'] >= .30 for r in rows))
    history = metrics['all_history']
    expected = REWRITE_COUNTS if rewrite else (1360, 1632, 561, 209)
    if equal_expand or positive_expand:
        expected = (1337, 1779, 551, 275) if positive_expand else (1337, 1779, 511, 249)
        if metrics["expand_history"]["distinct_groups"] != metrics["expand_initial"]["distinct_groups"] + sum(
                records[i]["operation"] == 0 for i in extra):
            raise ValueError("EXPAND must have equal distinct group counts")
    if balanced_content:
        expected = (1488, 2232, 588, 302)
        if metrics["content_history"]["distinct_groups"] != metrics["content_initial"]["distinct_groups"] + sum(
                records[i]["operation"] == 1 for i in extra):
            raise ValueError("CONTENT must have equal distinct group counts")
    if extra:
        targets = [r["delta_target"] for i in extra for r in records[i:i+3]]
        expected = (expected[0] + len(extra), expected[1] + len(targets),
                    expected[2] + sum(t > 0 for t in targets), expected[3] + sum(t >= .30 for t in targets))
    if ((len(ids), history['n'], history['positive']) != expected[:3] or
            (not control and history['critical'] != expected[3])):
        raise ValueError('Unexpected exposure counts')
    digest = hashlib.sha256('\n'.join(records[i]['group_id'] for i in ids).encode()).hexdigest()
    return ids, dict(fit_rows=3*len(ids), history_fraction=history['n']/(3*len(ids)),
                     group_order_sha256=digest, exposures=metrics,
                     by_conversation=Counter(records[i]['sample_id'] for i in ids))
