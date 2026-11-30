# Customer Transaction Prediction (PRCP-1003)

A banking project where the goal is to predict which customers will make a transaction in the future, no matter how much money is involved.

## Problem

- **Task 1:** Data analysis report on the given data
- **Task 2:** Build a model that predicts whether a customer will make a transaction (`target` = 1) or not (`target` = 0)
- Also included: model comparison report and a report on challenges faced

## Dataset

- 200,000 rows and 202 columns: `ID_code`, `target` and 200 anonymous features (`var_0` to `var_199`)
- All features are numeric, and there are no missing values or duplicates
- The target is imbalanced: about 90% are 0 and 10% are 1
- Features are almost uncorrelated with each other, and each one is only weakly related to the target, so the signal is spread across many columns

Dataset link: https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1003-CustTransPred.zip

## Approach

1. Checked data quality, target balance, skewness, outliers and correlations
2. Split the data 80/20 with stratification
3. Fitted scaling and missing-value handling on the training data only, to avoid leakage
4. Handled the imbalance with class weights instead of SMOTE
5. Trained several models and compared them on the same validation set
6. Chose the decision threshold by best F1 instead of the default 0.5
7. Checked the best model with 5-fold cross-validation
8. Saved the final model

## Models

- Logistic Regression
- Gaussian Naive Bayes
- Random Forest
- XGBoost
- LightGBM
- LightGBM with count features (how often each value appears in the data)

## Results

Main metric: ROC-AUC (accuracy is misleading because of the imbalance).

| Model | ROC-AUC |
|---|---|
| Logistic Regression | ~0.860 |
| Naive Bayes | ~0.888 |
| Random Forest | _fill in_ |
| XGBoost | _fill in_ |
| LightGBM | _fill in_ |
| LightGBM + counts | _fill in_ |

**Best model:** _fill in after running_

## Files

| File | Description |
|---|---|
| `PRCP-1003_Customer_Transaction_Prediction.ipynb` | Main notebook with analysis, models, comparison and challenges |
| `PRCP-1003-CustTransPred_1.zip` | Dataset (contains `Data/train(1).csv`) |
| `best_model.pkl` | Saved final model (created when the notebook is run) |

## How to run

1. Open the notebook in Google Colab
2. Upload `PRCP-1003-CustTransPred_1.zip` using the folder icon on the left
3. Go to **Runtime → Run all**

Libraries used: pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, lightgbm, joblib

Note: the notebook can take several minutes to run because the dataset is large.

## Using the saved model

```python
import joblib
import pandas as pd

art = joblib.load('best_model.pkl')
new = pd.read_csv('new_data.csv')

X_new = new[[c for c in new.columns if c.startswith('var_')]]
# if the best model uses count features, add them first (see the notebook)
new['probability'] = art['model'].predict_proba(X_new[art['columns']])[:, 1]
new['prediction'] = (new['probability'] >= art['threshold']).astype(int)
```

## Challenges (short)

- Large dataset made training slow, so I used histogram-based boosting and early stopping
- Imbalanced target, handled with class weights and ROC-AUC / F1
- Anonymous features, so no domain knowledge; relied on statistics and feature importance
- Weak signal in each feature, so boosting with regularization and low column sampling
- Overfitting, handled with early stopping, shallow trees and cross-validation

Full details are in the notebook.
