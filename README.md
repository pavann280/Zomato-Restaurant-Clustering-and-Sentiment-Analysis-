# Zomato · How often does a three-star prediction hold up?

On Yelp, **487 of 1,058** reviews predicted as neutral actually had three stars. The updated classifier caught more negative reviews, too. Its neutral precision still fell short of the 50% goal, so the original model stays available as the reference.

[Read the notebook](Zomato_Restaurant_Clustering_and_Sentiment_Analysis%20%282%29.ipynb) · [Compare fold scores](fold_metrics.csv) · [Explore the two restaurant segments](segments.csv)

![Neutral F1 across restaurant folds and predictions for three-star reviews](overview.png)

## Where did the extra correct predictions come from?

| Test sample | Negative reviews correctly classified, net change | Neutral, net change | Positive, net change |
|---|---:|---:|---:|
| Yelp | +206 | +12 | +160 |
| Malaysia | +135 | +119 | +1,481 |

On Yelp, the model made 276 fewer false neutral calls. On the Malaysian sample, the largest gain came from positive reviews. Looking at each class separately shows why a high overall accuracy can coexist with a weak neutral score.

Run `python review_audit.py` from the repository root after installing the dependencies. The [audit](review_audit.py) reads the two saved confusion matrices per dataset, checks that the actual class counts agree and recalculates precision, recall and accuracy without downloading reviews. Rows represent ratings and columns represent predictions, in negative, neutral, positive order.

**Which result should I use?** Start with the [original Zomato analysis](#original-zomato-results) to understand how the model performs across restaurants in the source data. Use the two comparisons below to see how much local training helps when the platform changes.

## Results by dataset

**Neutral precision improved on both samples but stayed below 50%.** Both candidates also improved neutral recall, overall accuracy and negative recall compared with the previous model on the same reviews. The main analysis retains its previous classifier. The new models run through the two benchmark scripts below.

| Held-out businesses | Model | Neutral precision | Neutral recall | Overall accuracy | Negative recall |
|---|---|---:|---:|---:|---:|
| Yelp, 25 businesses | Previous | 35.93% | 50.69% | 83.69% | 56.46% |
| Yelp, 25 businesses | Local | **46.03%** | **51.97%** | **87.55%** | **73.10%** |
| Malaysia, 326 names | Previous | 33.41% | 46.56% | 80.86% | 59.67% |
| Malaysia, 326 names | Local | **39.21%** | **48.71%** | **84.33%** | **62.37%** |

On **9,787 Yelp reviews**, the candidate recovered 222 previously missed negatives and lost 16 previously correct negatives. It caught 905 of 1,238 negatives. Of 1,058 neutral calls, 487 were correct. The 95% interval for the neutral recall change includes zero, so this sample leaves uncertainty about recall on other businesses.

On **49,930 Malaysian Google reviews**, the second candidate recovered 647 missed negatives and lost 512 previously correct negatives. It caught 3,110 of 4,986 negatives. Of 6,858 neutral calls, 2,689 were correct. This comparison measures local training on a different platform. The earlier Bangalore errors involved different reviews.

### What changed

The previous Zomato model, including its Bangalore adjustment, scores the same reviews as each local candidate. A rating below three is negative, exactly three is neutral, and above three is positive. Reviews sometimes state their own star rating. These are tests of rating classification from text. Mixed experiences and star ratings can disagree.

**Yelp.** I split businesses by URL with seed 42, keeping 24 businesses (10,107 reviews) for local training and 25 for the final comparison. I removed blank text, duplicate normalized text, and matches to the source and earlier Bangalore benchmark. I compared two ways to predict ratings: one classifier per class and two classifiers for the boundaries below and above three stars. The final rule gives the ordered scores 60% weight and the direct classifier 40%. It adds 0.7 to the negative and 0.9 to the neutral score. Four business-grouped development folds selected these settings before the final test. The sample includes many bakeries and dessert shops.

**Malaysia.** After seeing the Yelp shortfall, I started a separate experiment with Google reviews. I excluded normalized name and text matches with earlier sources, removed repeated review text, and grouped by normalized restaurant name. The split reserves 25% of names with seed 42. Within the 136,131 development reviews, 34,033 served as validation. A local classifier learns word and character patterns and the boundaries between low, middle and high ratings. The locked rule blends both approaches equally and adds 0.6 to negative and 1.4 to neutral. This is a separate locally trained model. The Yelp test remains unchanged.

Both tests compare models on identical reviews within each dataset. Neither test is a repeat of the Bangalore benchmark. Restaurants can have aliases and reviewers may visit several businesses. Three-star precision depends on the prevalence of three-star ratings. The output includes paired 95% intervals resampling businesses 2,000 times. These intervals exclude training variability.

### Reproduce the transfer tests

Use the existing repository CSVs and the archives below. Keep downloaded reviews outside Git. Each script fits the classifiers locally and reports confusion matrices with negative, neutral and positive rows (actual) and columns (predicted).

Kaggle archives: Zomato Bangalore Restaurants (zomato.csv), Yelp Restaurant Reviews (Yelp Restaurant Reviews.csv) and Malaysia Restaurant Review Datasets (cleaned Google review CSV).

Archive SHA-256 values

- Bangalore · 5dd6486770611a4dd07a43df3ff9e19581f424498ceb8a6014b2d749600b94bd
- Yelp · 4253af0efcd4806829c7773e68539e7bc8840f9a09a9c93e732abe6644cec6ef
- Malaysia · f2c04e5d92c1eb1ba9a8d464e97422c276a6edd55d129a5ac5027982b1f17a06

~~~bash
python -m pip install -r requirements.txt
python restaurant_test.py bangalore.zip yelp.zip
python malaysia_test.py bangalore.zip yelp.zip malaysia.zip
~~~

[Full Yelp output](yelp_results.txt) · [Full Malaysia output](malaysia_results.txt) · [Model selection](gate.py)

## Original Zomato results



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
