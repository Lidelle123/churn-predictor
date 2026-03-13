# Churn Predictor

End-to-end machine learning pipeline for customer churn prediction in the telecom sector.

Covers the full ML workflow: exploratory analysis, preprocessing, model training and comparison, explainability with SHAP, and a scoring interface for new customers.

![alt text](image.png)
---

## Problem

Acquiring a new customer costs 5x more than retaining an existing one. Telecom companies lose significant revenue to churn that could have been prevented with early intervention.

This project builds a system that scores every customer by their probability of churning — and explains why — so retention teams can act before it is too late.

---

## Architecture

```
data/telco_churn.csv
        │
        ▼
src/preprocess.py       — encoding, feature engineering, train/test split
        │
        ▼
src/train.py            — trains 3 models, evaluates, saves best
        │
        ▼
models/best_model.pkl   — selected model (highest ROC-AUC)
        │
        ▼
app/main.py             — Streamlit scoring interface + SHAP explanations
```

---

## Models Trained

| Model | Description |
|---|---|
| Logistic Regression | Baseline linear model — interpretable, fast |
| Random Forest | Ensemble of decision trees — handles non-linearity |
| XGBoost | Gradient boosted trees — typically highest performance |

Selection criterion: highest ROC-AUC on held-out test set.

---

## Features Used

| Feature | Type | Description |
|---|---|---|
| tenure | Numeric | Months as a customer |
| monthly_charges | Numeric | Monthly bill amount |
| total_charges | Numeric | Cumulative charges |
| num_products | Numeric | Number of services subscribed |
| contract_type | Categorical | Month-to-month / 1 year / 2 year |
| payment_method | Categorical | Electronic check, bank transfer, etc. |
| internet_service | Categorical | DSL, Fiber optic, None |
| tech_support | Binary | Has technical support service |
| online_security | Binary | Has online security service |
| senior_citizen | Binary | Customer is 65+ |

---

## Setup

```bash
pip install -r requirements.txt

# Train models
python src/train.py

# Launch dashboard
streamlit run app/main.py
```

---

## Key findings from the data

- Month-to-month contracts show the highest churn rate
- Short tenure (under 12 months) is the strongest early churn signal
- High monthly charges without tech support correlates strongly with churn
- Customers with 2-year contracts have near-zero churn regardless of other factors

SHAP analysis confirms these patterns and provides per-customer explanations.

---

## Project structure

```
churn-predictor/
├── data/
│   └── telco_churn.csv
├── src/
│   ├── preprocess.py
│   └── train.py
├── models/
│   ├── best_model.pkl       (generated after training)
│   ├── feature_columns.pkl  (generated after training)
│   └── results.json         (generated after training)
├── app/
│   └── main.py
├── requirements.txt
└── README.md
```

---

*Author: Vanella Dzikang*
