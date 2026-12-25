# Zomato · Restaurant segments and review sentiment

## Fresh restaurants in Bangalore

On **20,538 reviews from 3,481 held-out restaurant names**, the calibrated model found 66 more three-star reviews while making 144 fewer false neutral predictions. It correctly classified 302 more reviews overall. The published model and the new version saw exactly the same final reviews.

| Measure | Published ensemble | Calibrated ensemble | Change in percentage points (95% interval) |
|---|---:|---:|---:|
| Neutral precision | 44.87% | **47.40%** | +2.53 [1.42, 3.75] |
| Neutral recall | 57.33% | **59.40%** | +2.08 [0.39, 3.78] |
| Neutral F1 | 50.34% | **52.73%** | +2.39 [1.17, 3.67] |
| Overall accuracy | 80.60% | **82.07%** | +1.47 [1.01, 1.93] |

**Where the model still struggles.** Only 1,889 of 3,985 neutral predictions matched three-star ratings. The classifier identified 3,391 negative reviews, down from 3,460. In particular, it called 191 negative reviews positive, up from 115. For complaint routing, check negative recall before using this configuration.

### How the comparison works

1. Train the previous classifier on the original 9,211 unique reviews. Its word and character vocabularies are frozen for the comparison. Remove the leading RATED marker from Bangalore reviews. Use only individual review text for prediction. A three-star mention in the text can still reveal the target.
2. Exclude matching restaurant names after removing punctuation and spaces and lowercasing. Exclude exact normalized review matches with the source and keep one copy of each remaining text. Require five words and a numeric review rating between 1 and 5. Keep up to ten reviews per name in archive order. Group outlets with the same normalized name. Spelling variants and the same reviewer can still cross groups.
3. Assign names by the parity of the first SHA-256 byte. Use 3,413 development names (20,247 reviews) to learn a correction from the original scores, their magnitudes, review length and local TF-IDF words and phrases. Compare logistic regression strengths 0.3, 1, 3 and 10 and neutral score adjustments from 0 to 1.5 in 0.05 steps on a 30% grouped development split. Maximize precision subject to matching baseline accuracy and increasing recall by at least 1.5 percentage points. The correction reads the first 2,500 characters. The original classifier reads the entire review. The selected values were C = 3 and +0.8. Refit on all development reviews.
4. Evaluate once on the other 3,481 names. The intervals resample restaurant names 2,000 times with replacement, using the same draws for both models. They reflect variation in this restaurant sample. They exclude training variability. These are Bangalore results after local adaptation, so compare the two columns here separately from the original benchmark.

### Reproduce the new evaluation

Download [Zomato Bangalore Restaurants by Himanshu Poddar](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants) as a ZIP containing zomato.csv. Keep the archive outside Git. Expected SHA-256 is 5dd6486770611a4dd07a43df3ff9e19581f424498ceb8a6014b2d749600b94bd.

~~~bash
python -m pip install -r requirements.txt
python external.py /path/to/bangalore.zip
~~~

[Evaluation code](external.py) · [Calibration](calibration.py) · [Full output](external_results.txt)

## Original restaurant-grouped benchmark

The original ensemble identified **671 of 1,153 three-star reviews**, up from 600. Overall, it got **7,612 of 9,211 reviews right**, up from 7,587. These results use five folds that keep each restaurant together.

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
