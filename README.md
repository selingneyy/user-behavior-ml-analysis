# User Behavior Analysis with Machine Learning

Term project for **İST439 Machine Learning**, Department of Statistics, Faculty of Science, Hacettepe University (June 2026).

We applied the methods covered in the course to a mobile device usage dataset and classified users into five behavior classes. The full write-up (in Turkish) is included in this repository as a PDF report.

**Authors:** Selin Güney, Ayşenaz Kara
**Instructor:** Assoc. Prof. Duygu İçen

---

## Dataset

[Mobile Device Usage and User Behavior Dataset](https://www.kaggle.com/datasets/valakhorasani/mobile-device-usage-and-user-behavior-dataset) (Khorasani, 2024, Kaggle).

- 700 users, 11 columns (one row per user)
- **Target:** `User Behavior Class` (5 classes, 1 to 5)
- **Numeric features:** app usage time (min/day), screen-on time (hours/day), battery drain (mAh/day), number of installed apps, data usage (MB/day), age
- **Categorical features:** device model, operating system, gender
- `User ID` was dropped. After one-hot encoding there are 15 features.

> **Important caveat:** the target looks almost directly derived from the features. For example, the `App Usage Time` ranges of the five classes do not overlap at all, so a single threshold nearly separates the classes. This is the main reason most models reach ~100% accuracy, and it is not evidence of model superiority. The dataset appears to be synthetic.

## Methods

The project followed the weekly course structure, with one method applied each week:

| Topic | Methods |
|---|---|
| Dimensionality reduction | PCA, LDA |
| Decision trees | CART, cost-complexity pruning |
| Linear models | Logistic regression with Ridge (L2), Lasso (L1), ElasticNet |
| Clustering | K-Means (elbow, silhouette), hierarchical clustering (ward, complete, average, single) |
| Ensemble methods | Bagging, Random Forest, Gradient Boosting |
| Model tuning | GridSearchCV, RandomizedSearchCV (tuned on training data only) |
| Probabilistic | Naive Bayes (CategoricalNB with `KBinsDiscretizer`) |
| Kernel methods | SVM (RBF and linear, tuned with GridSearchCV) |
| Neural network | PyTorch MLP (CrossEntropyLoss, Adam, Dropout, 100 epochs) |

## Key Results

**Dimensionality reduction**
- PCA: 6 of 15 components keep more than 90% of the variance. PC1 is driven by app usage time, battery drain, and number of installed apps.
- LDA: LD1 alone explains 99.48% of the between-class separation, and the five classes line up along it with almost no overlap.

**Clustering**
- K-Means silhouette scores stay low (about 0.23 to 0.31, best at k = 8), so the clusters are not sharply separated.
- Hierarchical clustering gave its best result with the ward linkage at k = 6.

**Supervised classification (test accuracy)**

| Method | Test accuracy |
|---|---|
| Logistic Regression (baseline) | 1.00 |
| Decision Tree (CART) | 1.00 |
| Ridge / Lasso / ElasticNet | 1.00 |
| Random Forest | 1.00 |
| Gradient Boosting | 1.00 |
| Bagging | 1.00 |
| SVM (optimized, linear kernel, C = 0.1) | 1.00 |
| Neural network (PyTorch) | 0.99 |
| Naive Bayes (CategoricalNB) | 0.96 |

- The unpruned decision tree already has only 5 leaves, and the best pruning alpha was 0.0 (no pruning needed).
- Naive Bayes and the neural network score slightly lower, which we attribute to discretizing the continuous features (Naive Bayes) and gradual training (neural network).
- For logistic regression, very strong regularization hurt accuracy (C = 0.001 gave a CV accuracy of 0.59), while C ≥ 0.5 reached 1.00.

**Conclusion:** All classifiers separate the classes well, but because the classes are almost perfectly separable, the results say more about the dataset than about the models. App usage time, number of installed apps, and battery drain are the variables most strongly related to the behavior class.

## Repository Contents

- `IST439_SelinGüney_AyşenazKara.pdf`: full project report (Turkish)
- `son/`: project files (notebooks, figures)

## Tech Stack

Python, pandas, NumPy, scikit-learn, PyTorch, matplotlib, Jupyter Notebook

## Division of Work

| Weeks | Topics | Author |
|---|---|---|
| 2 to 6 | CART, PCA/LDA, logistic regression and regularization, clustering, tree pruning | Selin Güney |
| 7 to 11 | Ensemble methods, hyperparameter optimization, Naive Bayes, SVM, neural network | Ayşenaz Kara |

## Reference

Khorasani, V. (2024). *Mobile Device Usage and User Behavior Dataset*. Kaggle.
