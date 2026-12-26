"""Build the published model's scores on new Yelp restaurant reviews."""

from external import prepare, clean, key
from calibration import correct
from sentiment import predict_fold
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits


def fresh(path, source, previous):
    data = pd.read_csv(path)
    data["group"] = (
        data["Yelp URL"].str.split("?").str[0].str.rstrip("/").str.split("/").str[-1]
    )
    data["text"] = data["Review Text"].fillna("").map(clean)
    data["stars"] = pd.to_numeric(data.Rating, errors="coerce")
    excluded = set(source.text) | set(previous.text)
    data = (
        data[
            data.group.notna()
            & data.stars.between(1, 5)
            & data.text.ne("")
            & ~data.text.isin(excluded)
        ]
        .drop_duplicates("text", keep=False)
        .reset_index(drop=True)
    )
    return data


def build(bangalore, yelp):
    source, previous = prepare(bangalore)
    data = fresh(yelp, source, previous)
    dev = previous[previous.split == 0]
    both = pd.concat([dev, data], ignore_index=True)
    y = np.sign(source.stars.to_numpy() - 3).astype(int)
    scores = predict_fold(source.text, both.text, y, raw=True)

    def pack(d, s):
        return dict(
            scores=s,
            y=np.sign(d.stars.to_numpy() - 3).astype(int),
            text=d.text.str.slice(0, 2500).to_numpy(dtype=str),
            group=d.group.to_numpy(dtype=str),
        )

    training = pack(dev, scores[: len(dev)])
    sample = pack(data, scores[len(dev) :])
    sample["scores"] = correct(training, sample, 3) + np.array([0, 0.8, 0])
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42).split(
            data, groups=data.group
        )
    )
    assert set(data.group[a]).isdisjoint(data.group[b])
    return [{k: v[ids] for k, v in sample.items()} for ids in [a, b]]
