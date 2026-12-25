# Zomato · Restaurant segments and review sentiment

**Can review text predict a rating for a restaurant the model has never seen?** Across five restaurant-level folds, TF-IDF and logistic regression reached **0.735 mean macro F1**. The majority baseline scored 0.254. Neutral language is the main weakness.

![Cost versus mean rating and class F1](overview.png)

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

| Label | Reviews | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Negative | 2,385 | .827 | .847 | .837 |
| Neutral | 1,153 | .419 | .520 | .464 |
| Positive | 5,673 | .931 | .876 | .902 |

Each fold fits its own vocabulary and classifier. Restaurants never cross the train and validation boundary in a fold. Reviewers may appear across folds. Pooled accuracy was 82.4%. Inspect mixed opinions before relying on the neutral category.

## Reproduce

Both CSVs are included. From the repository root in a fresh Python environment run:

~~~bash
python -m pip install -r requirements.txt
python analysis.py
~~~

The script prints metrics and regenerates segments.csv. The notebook starts with this benchmark and retains the original exploratory analysis, which also downloads NLTK resources. Its historical scores use a different split. Use the grouped results above for unseen restaurants.
