# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01). Predicts whether a telecom customer will churn using **KNN**, **Logistic Regression** and **Random Forest**.

## Dataset
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 columns, 26.5% churn.

## What the notebook does
1. Cleaning (blank `TotalCharges` set to 0, drop `customerID`)
2. EDA with plots (saved in `figures/`)
3. Feature engineering (`NumServices`, merged "No service" values, label and one-hot encoding)
4. Stratified 80/20 train/test split (`random_state=42`)
5. Scaling for KNN and Logistic Regression (scaler fitted on training data only)
6. **Experiment 1:** default models
7. **Experiment 2:** hyperparameter tuning with GridSearchCV (stratified 5-fold, F1 scoring) and `class_weight="balanced"` for the imbalanced data
8. Model comparison and ROC curves
9. Fairness check (recall and predicted churn rate by gender and senior citizen status)

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN (default) | 0.746 | 0.522 | 0.497 | 0.510 | 0.770 |
| LogReg (default) | 0.807 | 0.659 | 0.564 | 0.608 | 0.842 |
| RandomForest (default) | 0.790 | 0.633 | 0.497 | 0.557 | 0.827 |
| KNN (tuned) | 0.776 | 0.580 | 0.575 | 0.577 | 0.825 |
| **LogReg (tuned)** | 0.743 | 0.511 | 0.778 | 0.617 | 0.838 |
| RandomForest (tuned) | 0.764 | 0.537 | 0.786 | 0.638 | 0.843 |

Selected model for the fairness check: **tuned Logistic Regression** (`C = 0.01`, `class_weight = "balanced"`).

## How to run
```bash
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```
All results use `random_state=42`. Run the notebook from the project folder so it can find the CSV file and save the `figures/` charts.