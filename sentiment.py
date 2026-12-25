"""Compare the published word model with a text-only ensemble by restaurant."""
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def cues(text):
    """Count hedging, contrast, praise, complaints, negation and expectations."""
    words = re.findall(r"[a-z]+", text)
    groups = [
        "average avg okay ok decent mediocre ordinary fine passable",
        "but though however although yet except otherwise whereas",
        "good great amazing delicious excellent awesome nice best love loved tasty perfect wonderful friendly fantastic",
        "bad worst horrible terrible poor disappointing disappointed pathetic tasteless slow rude overpriced",
        "not never no nothing neither",
        "better improve improved improvement could expected lacking less",
    ]
    counts = [sum(w in group.split() for w in words) for group in groups]
    flags = []
    for i, count in enumerate(counts):
        flags.extend([f"cue{i}"] * min(4, count))
    if counts[2] and any(counts[3:]):
        flags.append("mixedtone")
    if counts[2] >= 2 and not any(counts[3:]):
        flags.append("strongpraise")
    if re.search(r"\b(?:3|three)\s*(?:/\s*5|star|out of|on 5)", text):
        flags.append("explicitthree")
    return " ".join(flags)


def vectorize(vectorizer, train, test):
    return vectorizer.fit_transform(train), vectorizer.transform(test)


def distribution(matrix):
    frequency = np.asarray(matrix.sum(axis=0)).ravel() + 0.1
    return frequency / frequency.sum()


def predict_fold(train, test, labels, raw=False):
    word, query = vectorize(
        TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True), train, test
    )
    chars, query_chars = vectorize(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4, sublinear_tf=True),
        train, test
    )
    x = hstack([word, 0.6 * chars]).tocsr()
    z = hstack([query, 0.6 * query_chars]).tocsr()
    margins = []
    # Estimate discriminative feature weights separately for each one-vs-rest task.
    for label in [-1, 0, 1]:
        mask = labels == label
        ratio = np.sqrt(np.abs(np.log(distribution(x[mask]) / distribution(x[~mask]))))
        model = LogisticRegression(C=3, class_weight="balanced", max_iter=500)
        model.fit(normalize(x.multiply(ratio)), mask)
        margins.append(model.decision_function(normalize(z.multiply(ratio))))

    flags, query_flags = vectorize(
        TfidfVectorizer(use_idf=False, sublinear_tf=True), train.map(cues), test.map(cues)
    )
    auxiliary = LogisticRegression(C=2, class_weight="balanced", max_iter=500)
    auxiliary.fit(hstack([word, 0.7 * flags]), labels)
    scores = auxiliary.decision_function(hstack([query, 0.7 * query_flags]))
    combined = (np.column_stack(margins) + scores) / 2
    combined[:, 1] += 0.6  # development offset for the underrepresented three-star class
    if raw:
        return combined
    return auxiliary.classes_[combined.argmax(axis=1)]


def compare(texts):
    y = np.sign(texts.stars.to_numpy() - 3).astype(int)
    old, new = np.empty_like(y), np.empty_like(y)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    rows = []
    for fold, (a, b) in enumerate(folds.split(texts.text, y, texts.Restaurant), 1):
        assert set(texts.Restaurant[a]).isdisjoint(texts.Restaurant[b])
        train, test = texts.text[a], texts.text[b]
        x, z = vectorize(TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True), train, test)
        old[b] = LogisticRegression(class_weight="balanced", max_iter=500).fit(x, y[a]).predict(z)
        new[b] = predict_fold(train, test, y[a])
        for name, p in [("Baseline", old), ("Ensemble", new)]:
            rows.append([fold, name, len(b), (p[b] == y[b]).mean(),
                         f1_score(y[b], p[b], average="macro"),
                         f1_score(y[b] == 0, p[b] == 0)])
    report = pd.DataFrame(rows, columns=["fold","model","reviews","accuracy","macro_f1","neutral_f1"])
    print(report.round(4).to_string(index=False))
    print(report.groupby("model")[["accuracy","macro_f1","neutral_f1"]].mean().round(4))
    for name, p in [("Baseline", old), ("Ensemble", new)]:
        print(name, "correct", sum(p == y), "of", len(y))
        print(confusion_matrix(y, p, labels=[-1,0,1]))
        print(classification_report(y, p, target_names=["negative","neutral","positive"], digits=4))
        for j in [-1, 0, 1]:
            group = texts.text[(y == 0) & (p == j)]
            print("Neutral predicted", j, len(group), "median words", group.str.split().str.len().median(),
                  "contrast %", round(100*group.str.contains(r"\b(?:but|however|although|though)\b").mean(),1),
                  "moderate %", round(100*group.str.contains(r"\b(?:average|okay|ok|decent)\b").mean(),1))
    print("Neutral misses recovered:", sum((y == 0) & (old != 0) & (new == 0)))
    print("Previously correct neutral lost:", sum((y == 0) & (old == 0) & (new != 0)))
    report.to_csv("fold_metrics.csv", index=False)
    return report
