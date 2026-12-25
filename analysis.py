"""Compare restaurant segments and test text classification on unseen restaurants."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, classification_report, f1_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def analyze():
    reviews = pd.read_csv("Zomato_Restaurant_reviews.csv")
    meta = pd.read_csv("Zomato_Restaurant_names_and_Metadata.csv")
    reviews["stars"] = pd.to_numeric(reviews.Rating, errors="coerce")
    valid = reviews[reviews.stars.between(1, 5)].copy()
    meta["cost"] = pd.to_numeric(meta.Cost.str.replace(",", "", regex=False))
    meta["breadth"] = meta.Cuisines.str.split(",").str.len()
    stats = valid.groupby("Restaurant").agg(rating=("stars","mean"), spread=("stars","std"),
                                           low_share=("stars",lambda x: (x<3).mean()))
    table = stats.join(meta.set_index("Name")[["cost","breadth"]], validate="one_to_one")
    assert len(table)==100 and table.notna().all().all()
    x = StandardScaler().fit_transform(table[["cost","breadth","rating","spread"]])
    runs = {}
    for k in range(2,7):
        labels = [KMeans(n_clusters=k, random_state=s, n_init=10).fit_predict(x) for s in range(5)]
        quality = silhouette_score(x,labels[0])
        stability = np.mean([adjusted_rand_score(labels[0], l) for l in labels[1:]])
        print(k, "silhouette",round(quality,3),"seed agreement",round(stability,3))
        runs[k] = (quality,labels[0])
    k = max(runs,key=lambda n:runs[n][0])
    table["segment"] = runs[k][1]
    print(table.groupby("segment").mean().round(3).assign(count=table.segment.value_counts()))
    table.to_csv("segments.csv")
    valid["text"] = valid.Review.fillna("").str.lower().str.replace(r"\s+"," ",regex=True).str.strip()
    texts = valid[valid.text.ne("")].drop_duplicates("text",keep=False).reset_index(drop=True)
    y = np.sign(texts.stars.to_numpy()-3).astype(int)
    print("Rows, rated, unique texts:",len(reviews),len(valid),len(y))
    for name,model in [
        ("Majority",DummyClassifier(strategy="most_frequent")),
        ("TF-IDF",make_pipeline(TfidfVectorizer(min_df=3,ngram_range=(1,2),sublinear_tf=True),
                                LogisticRegression(class_weight="balanced",max_iter=500)))]:
        pred = np.empty_like(y)
        scores = []
        for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(texts.text,y,texts.Restaurant):
            assert set(texts.Restaurant[a]).isdisjoint(texts.Restaurant[b])
            model.fit(texts.text[a],y[a])
            pred[b] = model.predict(texts.text[b])
            scores.append(f1_score(y[b],pred[b],average="macro"))
        print(name, "macro F1 by fold",np.round(scores,3),"mean",round(np.mean(scores),3))
        print(classification_report(y,pred,zero_division=0,digits=3))
    return table

if __name__ == "__main__":
    with threadpool_limits(limits=2):
        analyze()
