"""Paired percentile intervals from resampling restaurant groups."""

import numpy as np


def summarize(y, old, new, groups):
    keys, ids = np.unique(groups, return_inverse=True)

    def contributions(pred):
        return np.column_stack(
            [
                np.bincount(ids, weights=v)
                for v in (
                    pred == y,
                    np.ones(len(y)),
                    (y == 0) & (pred == 0),
                    pred == 0,
                    y == 0,
                )
            ]
        )

    def metrics(total):
        right, count, tp, calls, support = total.T
        return np.column_stack(
            [right / count, tp / calls, tp / support, 2 * tp / (support + calls)]
        )

    left, right = contributions(old), contributions(new)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(20):
        draw = rng.integers(len(keys), size=(100, len(keys)))
        diffs.append(metrics(right[draw].sum(1)) - metrics(left[draw].sum(1)))
    print("Changes in percentage points: accuracy, neutral precision, recall, F1")
    print(
        "Paired 95% intervals",
        np.percentile(np.vstack(diffs) * 100, [2.5, 97.5], axis=0).round(3),
    )
