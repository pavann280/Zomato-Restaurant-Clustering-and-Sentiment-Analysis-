"""Compare the Bangalore configuration and a local adaptation at unseen businesses."""

import sys
import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from intervals import summarize
from ordinal import fit_scores, metrics, decide
from fresh import build


def compare_businesses(dev, test):
    assert set(dev["group"]).isdisjoint(test["group"])
    with threadpool_limits(limits=2):
        offsets = (0.6, 0.7, 0.9)  # locked before examining held-out predictions
        print("Locked offsets", offsets)
        weight, neg, neutral = offsets
        ordered, linear = fit_scores(dev, test)
        scores = weight * ordered + (1 - weight) * linear
    y = test["y"]
    original = decide(test["scores"], (0, 0))
    updated = decide(scores, (neg, neutral))
    for part in (dev, test):
        print("Businesses and reviews:", len(set(part["group"])), len(part["y"]))
    for name, pred in [("Previous", original), ("Candidate", updated)]:
        print(
            name,
            "neutral precision, neutral recall, accuracy, negative recall",
            metrics(y, pred),
        )
        print(confusion_matrix(y, pred, labels=[-1, 0, 1]))
    print(
        "Negative reviews recovered:",
        int(sum((y == -1) & (original != -1) & (updated == -1))),
    )
    print(
        "Correct negatives lost:",
        int(sum((y == -1) & (original == -1) & (updated != -1))),
    )
    summarize(y, original, updated, test["group"])
    base = metrics(y, original)
    after = metrics(y, updated)
    print(
        "All targets met:",
        bool(
            after[0] >= 0.50
            and after[0] > base[0]
            and (after[1:] >= base[1:]).all()
            and after[3] > base[3]
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        compare_businesses(*build(sys.argv[1], sys.argv[2]))
