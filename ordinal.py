"""Learn decision margins from reviews grouped by business, never from test labels."""

import re
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix


def style(text):
    """Mixed experiences often contain both positive and negative phrases."""
    words = re.findall(r"[a-z]+", text)
    patterns = [
        r"\b(?:but|though|however|except|although|yet|unfortunately|otherwise|only downside)\b",
        r"\b(?:average|decent|mediocre|ok|okay|alright|fine|ordinary|meh|nothing special|not bad|just ok|pretty good|not great|not terrible)\b",
        r"\b(?:delicious|love|awesome|amazing|best|perfect|great|favorite|excellent|fantastic|wonderful|fresh|recommend|friendly)\b",
        r"\b(?:terrible|worst|bad|disappointed|rude|never|horrible|gross|disgusting|poor|awful|waste|disappointing|ridiculous|bland|overpriced)\b",
        r"\b(?:not|no|wasn.t|didn.t|wouldn.t|couldn.t|don.t|isn.t|can.t)\b",
        r"\b(?:better|could|would|should|wish|expected|pricey|expensive|improve|lacking)\b",
        r"\b(?:won.t|not worth|never again|will not|avoid|stay away|don.t bother|no stars|zero stars)\b",
    ]
    counts = [len(re.findall(p, text)) for p in patterns]
    explicit = [
        bool(
            re.search(r"\b(?:" + n + r")\s*(?:stars?|/5|out of five|out of 5)\b", text)
        )
        for n in ("one|1|two|2", "three|3", "four|4|five|5")
    ]
    return [
        np.log1p(len(words)),
        np.log1p(text.count("!")),
        *np.log1p(counts),
        *explicit,
        counts[2] > 0 and counts[3] > 0,
    ]


def signals(data):
    reviews = data["text"]
    features = np.asarray([style(s) for s in reviews])
    scores = data["scores"]
    mixed = []
    for t in reviews:
        words = t.split()
        mixed.append(
            [
                len(t),
                len(words),
                t.count("..."),
                t.count("?"),
                t.count("$"),
                len(set(words)) / max(1, len(words)),
                bool(re.search(r"\b(?:a|one|1|2|two) star", t)),
                bool(re.search(r"\b(?:3|three) (?:solid )?stars?\b", t)),
                bool(re.search(r"\b(?:4|four|5|five) stars?", t)),
                bool(
                    re.search(
                        r"\b(?:simply|absolutely|definitely|highly|super|so good|to die for|must try|highly recommend|worth the wait|can.t wait)\b",
                        t,
                    )
                ),
                bool(
                    re.search(
                        r"\b(?:not worth|won.t be back|not be back|not coming back|never again|don.t recommend|disappointed|waste of|save your)\b",
                        t,
                    )
                ),
                bool(
                    re.search(
                        r"\b(?:hit or miss|overrated|so so|so-so|nothing to|a bit|a little|pretty|alright|not sure|on the fence|underwhelming|mixed|hype|middle|expected more|i guess|just fine|mediocre)\b",
                        t,
                    )
                ),
            ]
        )
    return np.column_stack([scores, np.abs(scores), features, mixed])


def fit_scores(train, test):
    flags_train, flags_test = signals(train), signals(test)
    # Standardize continuous cues using only training restaurants.
    scale = np.maximum(0.1, flags_train.std(axis=0))
    center = flags_train.mean(axis=0)
    vectorizer = TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2))

    def transform(d, fitting, flags):
        t = d["text"]
        words = vectorizer.fit_transform(t) if fitting else vectorizer.transform(t)
        scores = d["scores"]

        return hstack([words, csr_matrix(0.25 * (flags - center) / scale)])

    x = transform(train, True, flags_train)
    z = transform(test, False, flags_test)
    model = LogisticRegression(C=3, max_iter=600)
    model.fit(x, train["y"])
    # Learn the two boundaries of the ordered star scale.
    edges = []
    for cutoff in (-1, 0):
        boundary = LogisticRegression(C=6, max_iter=500)
        boundary.fit(x, train["y"] > cutoff)
        edges.append(boundary.predict_proba(z)[:, 1])
    lo, hi = edges
    ordinal = np.log(np.maximum(1e-6, np.column_stack([1 - lo, lo - hi, hi])))
    return ordinal, model.decision_function(z)


def metrics(y, p):
    m = confusion_matrix(y, p, labels=[-1, 0, 1])
    return np.array(
        [
            m[1, 1] / max(1, m[:, 1].sum()),
            m[1, 1] / m[1].sum(),
            m.trace() / m.sum(),
            m[0, 0] / m[0].sum(),
        ]
    )


def decide(scores, offsets):
    return (scores + np.array([offsets[0], offsets[1], 0])).argmax(1) - 1


def choose(dev):
    y = dev["y"]
    base = metrics(y, dev["scores"].argmax(1) - 1)
    out = np.zeros_like(dev["scores"])
    ordinal = np.zeros_like(out)
    for a, b in GroupKFold(4).split(y, groups=dev["group"]):
        tr, va = [{k: v[i] for k, v in dev.items()} for i in [a, b]]
        ordinal[b], out[b] = fit_scores(tr, va)
    print("Development reference", base, flush=True)
    choices = []
    for weight in (0, 0.2, 0.4, 0.6, 0.8, 1):
        mix = weight * ordinal + (1 - weight) * out
        for neg in np.arange(-6, 21) / 10:
            for mid in np.arange(-4, 24) / 10:
                score = metrics(y, decide(mix, (neg, mid)))
                if (score[1:] >= base[1:] + [0.015, 0.002, 0.03]).all():
                    choices.append(
                        (score[0], score[2], weight, neg, mid, score[1], score[3])
                    )
    print("Best eligible", sorted(choices, reverse=True)[:3], flush=True)
    return max(choices)[2:5]
