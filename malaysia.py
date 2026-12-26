"""Independent country check using Google reviews from the Malaysian restaurant archive."""

import zipfile
from external import prepare
from fresh import fresh
from sentiment import predict_fold
from calibration import correct
from external import clean, key
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def load_sample(path, old_texts, old_names):
    with zipfile.ZipFile(path) as archive:
        member = next(
            m for m in archive.namelist() if m.endswith("GoogleReview_data_cleaned.csv")
        )
        with archive.open(member) as stream:
            d = pd.read_csv(stream, usecols=["Restaurant", "Review", "Rating"])
    d["text"] = d.Review.fillna("").map(clean)
    d["group"] = d.Restaurant.fillna("").map(key)
    d["stars"] = pd.to_numeric(d.Rating, errors="coerce")
    d = d[
        d.group.ne("")
        & d.text.ne("")
        & d.stars.between(1, 5)
        & ~d.text.isin(old_texts)
        & ~d.group.isin(old_names)
    ].drop_duplicates("text", keep=False)
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(
            d, groups=d.group
        )
    )
    return d.iloc[a], d.iloc[b]


def prepare_transfer(bangalore, yelp, malaysia):
    source, previous = prepare(bangalore)
    sample = fresh(yelp, source, previous)
    names = (
        set(source.Restaurant.map(key))
        | set(previous.group)
        | set(sample.group.map(key))
    )
    excluded = (
        set(source.text) | set(previous.text) | set(sample.text.str.slice(0, 2500))
    )
    dev, test = load_sample(malaysia, excluded, names)
    assert set(dev.group).isdisjoint(test.group)
    return source, previous[previous.split == 0], dev, test


def reference(source, development, target):
    both = pd.concat([development, target], ignore_index=True)
    labels = np.sign(source.stars.to_numpy() - 3).astype(int)
    raw = predict_fold(source.text, both.text, labels, raw=True)
    train = dict(
        text=development.text.str.slice(0, 2500),
        scores=raw[: len(development)],
        y=np.sign(development.stars.to_numpy() - 3).astype(int),
    )
    held = dict(text=target.text.str.slice(0, 2500), scores=raw[len(development) :])
    return correct(train, held, 3) + [0, 0.8, 0]
