"""Estimate the chance of three stars from both sides of the rating scale."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from scipy.sparse import hstack
import numpy as np


def model_scores(train, test):
    views = []
    for options, weight in [
        ({}, 1.0),
        (dict(analyzer="char_wb", ngram_range=(3, 5)), 0.55),
    ]:
        vec = TfidfVectorizer(
            min_df=5,
            sublinear_tf=True,
            max_features=155000,
            **({"ngram_range": (1, 2)} | options)
        )
        views.append(
            (vec.fit_transform(train.text) * weight, vec.transform(test.text) * weight)
        )
    x, z = [hstack(pair).tocsr() for pair in zip(*views)]
    y = np.sign(train.stars.to_numpy() - 3).astype(int)

    def train_binary(label):
        def probability(mask):
            values = np.asarray(x[mask].sum(axis=0)).ravel() + 0.35
            return values / values.sum()

        scale = np.sqrt(np.abs(np.log(probability(label) / probability(~label))))
        clf = LogisticRegression(C=4, solver="liblinear", max_iter=300)
        clf.fit(normalize(x.multiply(scale)), label)
        return clf.decision_function(normalize(z.multiply(scale)))

    margins = np.column_stack([train_binary(y == i) for i in (-1, 0, 1)])
    from scipy.special import expit

    low = expit(train_binary(y <= -1))
    high = expit(train_binary(y >= 1))
    ordered = np.log(np.maximum(1e-8, np.column_stack([low, 1 - low - high, high])))
    return margins, ordered
