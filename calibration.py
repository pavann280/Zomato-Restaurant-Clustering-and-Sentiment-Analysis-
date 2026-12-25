"""Learn a small correction using development reviews only."""
import numpy as np

def measure(y, pred):
    n = int((y == 0).sum())
    hits = int(((pred == 0) & (y == 0)).sum())
    calls = int((pred == 0).sum())
    return dict(correct=int((y == pred).sum()), neutral_hits=hits,
                neutral_calls=calls, support=n, accuracy=(y == pred).mean(),
                precision=hits / max(calls, 1), recall=hits / n, f1=2*hits/(calls+n))


def adjust(scores, neg, pos):
    return (scores + np.array([neg, 0, pos])).argmax(axis=1) - 1



from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit




def correct(train, test, strength=1):
    vec = TfidfVectorizer(min_df=3, sublinear_tf=True, ngram_range=(1, 2))
    def features(data, fit):
        x = vec.fit_transform(data["text"]) if fit else vec.transform(data["text"])
        scores = data["scores"]
        length = np.log1p([len(t.split()) for t in data["text"]])
        return hstack([x, csr_matrix(np.column_stack([scores, length, np.abs(scores)]))])
    clf = LogisticRegression(C=strength, max_iter=800)
    clf.fit(features(train, True), train["y"])
    return clf.decision_function(features(test, False))


def tune(dev):
    a,b = next(GroupShuffleSplit(n_splits=1, test_size=.3, random_state=42).split(dev["scores"],groups=dev["group"]))
    train, test = [{k:dev[k][idx] for k in dev} for idx in (a,b)]
    y = test["y"]
    base = measure(y, adjust(test["scores"],0,0))
    print("Inner baseline",base)
    choices = []
    for strength in [.3, 1, 3, 10]:
        scores=correct(train,test,strength)
        for bias in np.arange(0,1.51,.05):
            m=measure(y,adjust(scores,-bias,-bias))
            if m["accuracy"]>=base["accuracy"] and m["recall"]>=base["recall"]+.015:
                choices.append((m["precision"],m["accuracy"],strength,bias,m["recall"]))
    if not choices:
        raise ValueError("No setting met the development constraints")
    return max(choices)[2:4]


