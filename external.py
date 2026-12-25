"""Evaluate the frozen Zomato model on a separately sourced Bangalore archive."""
import ast
import hashlib
import re
import sys
import zipfile
from pathlib import Path
from calibration import correct, tune, measure, adjust
from intervals import summarize
from sklearn.metrics import confusion_matrix
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from sentiment import predict_fold


def key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def clean(text):
    return " ".join(text.lower().split())


def prepare(archive):
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != "5dd6486770611a4dd07a43df3ff9e19581f424498ceB8A6014B2D749600B94BD".lower():
        raise ValueError("Archive version differs from the benchmark. Check README for the SHA-256.")
    source = pd.read_csv("Zomato_Restaurant_reviews.csv")
    source["stars"] = pd.to_numeric(source.Rating, errors="coerce")
    source["text"] = source.Review.fillna("").map(clean)
    train = source[source.stars.between(1, 5) & source.text.ne("")].drop_duplicates("text", keep=False)
    excluded = set(source.Restaurant.map(key))
    seen = set(source.text)
    samples = []
    with zipfile.ZipFile(archive) as bundle, bundle.open("zomato.csv") as csv:
        rows = pd.read_csv(csv, usecols=["name", "reviews_list"]).drop_duplicates("reviews_list")
    for name, reviews in rows.dropna().itertuples(index=False):
        restaurant = key(name)
        if not restaurant or restaurant in excluded:
            continue
        for rating, body in ast.literal_eval(reviews):
            text = clean(re.sub(r"^\s*rated\s*", "", body, flags=re.I))
            if len(text.split()) < 5 or text in seen:
                continue
            if not isinstance(rating, str) or not re.fullmatch(r"Rated [1-5](?:[.]0|[.]5)?", rating):
                continue
            stars = float(rating.split()[-1])
            if 1 <= stars <= 5:
                samples.append((restaurant, text, stars))
                seen.add(text)
    data = pd.DataFrame(samples, columns=["group","text","stars"])
    data["split"] = data.group.map(lambda n: hashlib.sha256(n.encode()).digest()[0] % 2)
    data = data.groupby("group").head(10)
    assert set(train.text).isdisjoint(data.text)
    assert set(data.group).isdisjoint(excluded)
    assert len(train) == 9211 and data.groupby("split").group.nunique().tolist() == [3413, 3481]
    return train, data



def evaluate(archive):
    train, data = prepare(archive)
    with threadpool_limits(limits=2):
        labels = np.sign(train.stars.to_numpy() - 3).astype(int)
        scores = predict_fold(train.text, data.text, labels, raw=True)

        def subset(part):
            mask = data.split == part
            return dict(scores=scores[mask], y=np.sign(data.stars[mask].to_numpy()-3),
                        text=data.text[mask].str.slice(0, 2500).to_numpy(dtype=str),
                        group=data.group[mask].to_numpy(dtype=str))

        dev = subset(0)
        strength, bias = tune(dev)
        print("Selected C and neutral offset", strength, bias)
        test = subset(1)
        assert set(dev["group"]).isdisjoint(test["group"])
        print("Development and evaluation sizes", len(dev["y"]), len(test["y"]))
        old = adjust(test["scores"], 0, 0)
        new = adjust(correct(dev, test, strength), -bias, -bias)
        y = test["y"]
        for name, pred in [("Published", old), ("Calibrated", new)]:
            print(name, measure(y, pred))
            print(confusion_matrix(y, pred, labels=[-1, 0, 1]))
        print("Fixed", sum((new == y) & (old != y)), "Lost", sum((new != y) & (old == y)))
        summarize(y, old, new, test["group"])


if __name__ == "__main__":
    evaluate(sys.argv[1])
