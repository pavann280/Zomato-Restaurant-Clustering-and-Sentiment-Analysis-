"""Choose the precision-maximizing rule with development-only guardrails."""

import numpy as np
from ordinal import metrics, decide


def select_rule(y, baseline, linear, ordered):
    base = metrics(y, baseline.argmax(1) - 1)
    print("Development precision, recall, accuracy and negative recall", base)
    chosen = []
    for weight in (0, 0.25, 0.50, 0.75, 1):
        scores = weight * ordered + (1 - weight) * linear
        for neg in np.arange(-6, 26) / 10:
            for neutral in np.arange(-3, 36) / 10:
                pred = decide(scores, (neg, neutral))
                hits = ((pred == 0) & (y == 0)).sum()
                accuracy = (pred == y).mean()
                negative = ((pred == -1) & (y == -1)).sum() / (y == -1).sum()
                recall = hits / (y == 0).sum()
                if (
                    recall >= base[1] + 0.01
                    and accuracy >= base[2]
                    and negative >= base[3] + 0.02
                ):
                    chosen.append(
                        (
                            hits / (pred == 0).sum(),
                            accuracy,
                            weight,
                            neg,
                            neutral,
                            recall,
                            negative,
                        )
                    )
    if not chosen:
        raise ValueError("No eligible setting on development businesses")
    best = max(chosen)
    print("Best development setting", np.round(best, 5))
    return best[2:5]
