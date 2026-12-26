"""Lock the decision rule using development data before scoring fresh businesses."""

from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from malaysia import prepare_transfer, reference
from local_rating import model_scores
from ordinal import metrics, decide
from intervals import summarize
from gate import select_rule
from sklearn.model_selection import GroupKFold


def assess(test, baseline, scores, rule):
    weight, neg, mid = rule
    linear, ordinal = scores
    old = baseline.argmax(1) - 1
    new = decide((1 - weight) * linear + weight * ordinal, (neg, mid))
    y = np.sign(test.stars.to_numpy() - 3).astype(int)
    print("Businesses, reviews", test.group.nunique(), len(y))
    for name, pred in [("Previous", old), ("Local", new)]:
        print(
            name,
            "neutral precision, recall, accuracy, negative recall",
            metrics(y, pred),
        )
        print(confusion_matrix(y, pred, labels=[-1, 0, 1]))
    print("Negative reviews recovered", sum((y == -1) & (old != -1) & (new == -1)))
    print("Correct negative reviews lost", sum((y == -1) & (old == -1) & (new != -1)))
    before, after = metrics(y, old), metrics(y, new)
    print(
        "All four targets met",
        bool(
            after[0] >= 0.50
            and after[0] > before[0]
            and (after[1:] >= before[1:]).all()
            and after[3] > before[3]
        ),
    )
    summarize(y, old, new, test.group.to_numpy())


def run(paths):
    source, previous, dev, test = prepare_transfer(*paths)
    a, b = next(GroupKFold(4).split(dev, groups=dev.group))
    tr, va = dev.iloc[a], dev.iloc[b]
    assert set(tr.group).isdisjoint(va.group)
    base = reference(source, previous, va)
    rule = select_rule(np.sign(va.stars.to_numpy() - 3), base, *model_scores(tr, va))
    print("Locked weight and offsets", rule, flush=True)
    assess(test, reference(source, previous, test), model_scores(dev, test), rule)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(sys.argv[1:])
