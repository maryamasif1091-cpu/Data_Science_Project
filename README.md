# Home Credit Default Risk: Loan Default Prediction

**Course:** CS4048 Data Science

**Team:**  (23F-0773), (23F-6030)

## Overview
Financial institutions often evaluate loan applicants who have no credit bureau history. Approving risky borrowers causes default losses, while rejecting reliable borrowers reduces access to credit. This project builds a leak-free, end-to-end binary classification pipeline that predicts whether an applicant will have payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`).

The project covers six phases: data cleaning, exploratory data analysis, feature engineering with imbalance handling, classification modeling, evaluation with explainability, and documentation.

## Dataset
| File | Rows | Columns | Use |
|---|---|---|---|
| `application_train.csv` | 307,511 | 122 | Training, cross-validation and test evaluation |
| `application_test.csv` | 48,744 | 121 | Unlabelled inference table |


## Setup
Python 3.11 or newer is required.
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run
Run the notebooks in this order (select the `.venv` kernel and run all cells):
1. `notebooks/Cleaning_EDA_Features.ipynb` covers Phases 1 to 3 and saves the processed data in `data/processed/`.
2. `notebooks/Modeling_Evaluation.ipynb` covers Phases 4 and 5 and loads the processed data.


## Methodology
- **Cleaning:** Columns with more than 60% missing values were dropped. Columns with 10% or more missing values got a binary missing flag, then median (numeric) or mode (categorical) imputation. The `DAYS_EMPLOYED = 365243` sentinel was flagged in `DAYS_EMPLOYED_ANOM` and set to NaN. `XNA` values became NaN, and skewed amounts were reduced with `log1p`.
- **Anti-leakage:** A stratified 80/20 train/test split is done before any imputer, scaler or encoder is fitted. Validation uses 5-fold stratified cross-validation inside the training part.
- **Features:** 10 engineered features, including `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM`, `CREDIT_GOODS_RATIO` and `EXT_SOURCE_MEAN`.
- **Encoding and scaling:** `ColumnTransformer` with `StandardScaler` for numeric columns, One-Hot Encoding for low-cardinality categoricals and frequency encoding for `ORGANIZATION_TYPE`. The final matrix has 190 features.
- **Class imbalance:** Only 8.07% of loans default, so models use `class_weight="balanced"`. Accuracy is not used as the main metric, because predicting "repaid" for everyone already gives 91.93%.
- **Models:** OLS diagnostic (to show why linear regression fails), Vanilla, L2 (Ridge) and L1 (Lasso) Logistic Regression, Decision Tree and Random Forest.


## Key Findings
- Logistic Regression with L1 penalty is the best model (test ROC-AUC 0.753). It zeroes out 44 of 190 coefficients.
- The external credit scores (`EXT_SOURCE_1/2/3`) are the strongest risk drivers; the engineered `EXT_SOURCE_MEAN` correlates with default more strongly than any single score.
- A plain Decision Tree without depth limits overfits (train AUC 1.00, test AUC 0.545), which is why a depth-limited tree is used.
- Ordinary Linear Regression predicts values below 0 for 11.98% of test applicants, so it cannot be used as a probability model.
