# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01). Predicts whether a telecom customer will churn using **KNN**, **Logistic Regression** and **Random Forest**.

## Dataset
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) - 7,043 customers, 21 columns, 26.5% churn.

## What the notebook does
1. Cleaning (blank `TotalCharges`, drop `customerID`)
2. EDA with plots (saved in `figures/`)
3. Feature engineering (`NumServices`, merged "No service" values, label + one-hot encoding)
4. Stratified 80/20 split
5. **Experiment 1:** default models
6. **Experiment 2:** SMOTE + GridSearchCV (stratified 5-fold, F1 scoring)
7. Model comparison, ROC curves, feature importance and a simple fairness check

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN (default) | 0.746 | 0.522 | 0.497 | 0.510 | 0.770 |
| LogReg (default) | 0.807 | 0.659 | 0.564 | 0.608 | 0.842 |
| RandomForest (default) | 0.790 | 0.633 | 0.497 | 0.557 | 0.827 |
| KNN (tuned) | 0.706 | 0.470 | 0.832 | 0.600 | 0.824 |
| **LogReg (tuned)** | 0.742 | 0.509 | 0.791 | 0.619 | 0.840 |
| RandomForest (tuned) | 0.755 | 0.527 | 0.751 | 0.620 | 0.832 |

Selected model: **tuned Logistic Regression** (C = 0.1 with SMOTE).

## How to run
```bash
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```
All results use `random_state=42`.