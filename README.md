# Telco Customer Churn Prediction

CM2604 Machine Learning, Part 01 (individual coursework)

Binary classification project that predicts whether a telecom customer will churn. It compares **KNN**, **Logistic Regression** and **Random Forest** under two experimental settings, checks for overfitting, audits the models for fairness, and discusses AI ethics.

## Project structure

```
ChurnPrediction/
├── data/
│   ├── raw/          original Telco dataset (never edited)
│   ├── splits/       train.csv and test.csv (after cleaning, feature engineering and split)
│   └── processed/    scaled and one-hot encoded versions (for inspection)
├── notebooks/
│   ├── 01_eda.ipynb             Task 1: exploratory data analysis
│   ├── 02_preprocessing.ipynb   Task 2: cleaning, feature engineering, split, saving data
│   └── 03_models.ipynb          Tasks 2 and 3: models, tuning, evaluation, overfitting, fairness
├── figures/          charts used in the report and the final results table
├── models/           saved tuned models (created when you run notebook 03, not tracked by Git)
└── README.md
```

## How to run

1. Install Python 3.10 or newer and the libraries:
   ```
   pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
   ```
2. Run the notebooks **in this order**, using Restart and Run All in each:
   1. `notebooks/01_eda.ipynb`
   2. `notebooks/02_preprocessing.ipynb` (creates `data/splits/` and `data/processed/`)
   3. `notebooks/03_models.ipynb` (takes about 5 minutes because of the grid searches)

The notebooks use relative paths (`../data/...`), so run them from inside the `notebooks/` folder or let your IDE use the notebook's folder as the working directory.

## Dataset

IBM Telco Customer Churn dataset: 7,043 customers and 21 columns. About 26.5% of customers churned (1,869), so the classes are imbalanced.

## Method

- **Preprocessing:** `TotalCharges` blanks (11 new customers) set to 0. Five engineered features: `tenure_group`, `num_addons`, `has_protection`, `auto_pay`, `has_family`. `customerID` dropped.
- **Split:** stratified 80/20 (5,634 train / 1,409 test), `random_state=42`.
- **No data leakage:** scaling (`StandardScaler`) and one-hot encoding are inside a scikit-learn `Pipeline`, so they are fitted on training data only, including inside each cross-validation fold.
- **Setting A:** default models.
- **Setting B:** `GridSearchCV` (5-fold stratified, scored by F1) with `class_weight='balanced'` for Logistic Regression and Random Forest (KNN has no class weights).
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves, feature importance.
- **Overfitting and underfitting:** train vs test scores, log loss, learning curves and validation curves.
- **Fairness:** error rates by gender and senior-citizen status, plus a test with those attributes removed.

## Results (test set, Setting B: tuned)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN | 0.796 | 0.622 | 0.586 | 0.603 | 0.833 |
| Logistic Regression | 0.740 | 0.507 | 0.778 | 0.614 | 0.839 |
| Random Forest | 0.764 | 0.538 | 0.783 | 0.638 | 0.842 |

Main findings:
- Tuning with class weights raised recall from about 0.5 to about 0.78 for Logistic Regression and Random Forest, at the cost of lower accuracy and precision.
- Random Forest has the best F1. Its ROC-AUC is almost the same as Logistic Regression, which is easier to interpret.
- The default Random Forest overfits heavily (train F1 0.996 vs test 0.541). Tuning reduces the gap, but the tuned Random Forest still overfits slightly. Logistic Regression and KNN are well fitted.
- Senior citizens are flagged as likely churners more often (about 64% vs 34%), partly because they genuinely churn more. Removing gender and SeniorCitizen changes F1 by less than 0.01.

## Report

The accompanying report (PDF) discusses the results, the AI ethics strategies during development and after deployment, and the limitations and future work.
