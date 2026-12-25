# Zomato · Restaurant segments and review sentiment

The new text classifier identified **671 of 1,153 three-star reviews**, up from 600. Overall, it got **7,612 of 9,211 reviews right**, up from 7,587. These results use five folds that keep each restaurant together.

![Neutral F1 by restaurant fold and counts by predicted class](overview.png)

[Explore the notebook](Zomato_Restaurant_Clustering_and_Sentiment_Analysis%20%282%29.ipynb) · [Restaurant profiles](segments.csv) · [Full metrics](results.txt)

## Two restaurant groups

I joined 100 reviewed restaurants to 105 metadata records by exact name. I standardized listed cost, cuisine count, mean rating and rating spread. Two groups had the highest silhouette (0.382) among k = 2 through 6. All five seeds produced equivalent partitions at k = 2. The modest separation suggests overlap.

| Group | Restaurants | Mean cost | Mean stars | Share below 3 stars |
|---|---:|---:|---:|---:|
| Lower cost, wider rating spread | 75 | 659 | 3.42 | 28.8% |
| Higher cost, narrower rating spread | 25 | 1,510 | 4.16 | 11.6% |

For a service review, start with low-rated comments in the larger group and compare restaurants at similar costs. Ratings helped form the groups, so the difference cannot establish that higher prices cause better experiences.

## Sentiment on unseen restaurants

Of 10,000 rows, 9,961 had valid ratings. Removing blank texts and every repeated normalized text left 9,211 examples. Ratings below 3, equal to 3 and above 3 supply the negative, neutral and positive labels. These are proxies for tone. Only review text enters the classifier.

| Measure | Word TF-IDF baseline | Text ensemble |
|---|---:|---:|
| Overall accuracy | 82.37% | **82.64%** |
| Mean macro F1 across folds | 0.7347 | **0.7443** |
| Neutral F1, pooled | 0.4644 | **0.4834** |
| Neutral recall | 52.04% | **58.20%** |
| Neutral precision | 41.93% | 41.34% |

[Fold metrics](fold_metrics.csv) · [Classifier code](sentiment.py) · [Confusion matrices and error analysis](results.txt)

Neutral F1 rose in all five folds. Accuracy improved in three, tied in one and fell by 0.16 percentage points in fold 1. The models use identical restaurant splits and learn their vocabularies within each training fold. We compared settings and selected the neutral offset on these same folds, so a fresh restaurant sample is needed for an independent estimate.

### Why three-star reviews are difficult

Three stars describe a rating, which can reflect mixed experiences. A diner might praise the food and criticize the wait. Only 12.5% of the reviews are three-star. Of the 600 three-star reviews the baseline recognized, 68.2% contained *but*, *however*, *although* or *though*. Only 38.7% of those it called negative and 41.1% of those it called positive contained these words. The model missed more subtle contrasts. These associations cannot explain every individual prediction.

The new classifier combines word and character sequences with cues for contrast, hedging, praise and criticism. It also recognizes explicit three-star references in the text. Such mentions can reveal the target rating, so these numbers measure rating prediction from full reviews. We increased the neutral decision score by 0.6. This recovered 107 missed neutral reviews and lost 36 previously correct ones. False neutral predictions rose from 831 to 952. Human review is especially important for neutral predictions.

| Actual rating group | Predicted negative | Predicted neutral | Predicted positive |
|---|---:|---:|---:|
| Negative | 1,974 | 361 | 50 |
| Neutral | 218 | 671 | 264 |
| Positive | 115 | 591 | 4,967 |

## Reproduce

Both CSVs are included. From the repository root in a fresh Python environment run:

~~~bash
python -m pip install -r requirements.txt
python analysis.py
~~~

The script prints both evaluations and regenerates segments.csv and fold_metrics.csv. Open the notebook in a Jupyter kernel using the same environment for the full exploration. The first run needs internet for NLTK data. The later random-split experiments save their own models in the working directory and use a vocabulary fitted before splitting. Use the grouped comparison for new restaurants. The ensemble runs inside each fold and the historical joblib files belong to the original experiments.
