# models/features.py
"""
Layer 2a: Feature engineering pipeline
A reusable sklearn Pipeline that handles all preprocessing steps in the
correct order. Saved as an artifact alongside the model so that the API
can transform raw applicant data identically to training data.

Why a Pipeline instead of manual transforms?
  - Prevents train/test leakage (fit only on train, transform both)
  - Single serializable object — one joblib.dump covers everything
  - Guarantees identical transforms in training and inference
  - Makes Optuna hyperparameter tuning clean — swap preprocessor steps
    without rewriting the training loop
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
import joblib
import os

# ── Feature groups ────────────────────────────────────────────────────────────
# Separating features by type lets ColumnTransformer apply the right
# transform to each group independently.

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "loan_amount_requested",
    "loan_to_income_ratio",
    "debt_to_income_ratio",
    "existing_emis",
    "emi_burden_ratio",
    "savings_balance",
    "credit_utilization",
    "upi_txn_freq_monthly",
    "bill_payment_score",
    "monthly_spend_ratio",
    "emi_history_months",
    "emi_default_count",
    "missed_emi_last_6m",
    "num_prev_loans",
    "credit_score",
    "years_employed",
    "salary_stability",
    "num_dependents",
    "has_property",
    "bankruptcy_history",
]

CATEGORICAL_FEATURES = [
    "employment_type",
    "employer_type",
    "loan_purpose",
    "region",
    "gender",
]

# Features excluded from the model entirely:
#   applicant_id, name — identifiers, not signals
#   persona — ground-truth label used only for analysis
#   default — the target variable
EXCLUDED = ["applicant_id", "name", "persona", "default"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ── Engineered features ───────────────────────────────────────────────────────
# These are computed before the pipeline runs.
# Why here and not inside the pipeline?
#   sklearn FunctionTransformer works on numpy arrays, losing column names.
#   Computing these as pandas operations before fitting keeps the code readable
#   and lets us inspect each engineered feature independently.

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features that the raw data doesn't express directly.
    These are the features a credit analyst would compute manually.
    """
    df = df.copy()

    # Repayment capacity score: how much of income is available after
    # existing obligations? Banks call this FOIR (Fixed Obligation to Income Ratio).
    # FOIR > 0.65 is typically a rejection criterion.
    df["foir"] = (
        df["emi_burden_ratio"] + df["debt_to_income_ratio"] * 0.1
    ).clip(0, 1)

    # Behavioral reliability index: composite of payment behavior signals.
    # Combines bill payment consistency, UPI activity, and missed EMI history.
    # Each term normalized to [0,1] before combining.
    df["behavioral_score"] = (
        df["bill_payment_score"] / 100 * 0.4
        + (df["upi_txn_freq_monthly"].clip(0, 100) / 100) * 0.3
        + (1 - df["missed_emi_last_6m"] / 6) * 0.3
    ).clip(0, 1)

    # Credit stress indicator: how stretched is the applicant?
    # High loan-to-income + high credit utilization + high debt-to-income = stressed
    df["credit_stress"] = (
        df["loan_to_income_ratio"].clip(0, 6) / 6 * 0.4
        + df["credit_utilization"] * 0.4
        + df["debt_to_income_ratio"].clip(0, 3) / 3 * 0.2
    ).clip(0, 1)

    # Stability score: employment duration + salary stability + property ownership
    # Long-tenured salaried employees with property = very stable
    df["stability_score"] = (
        df["years_employed"].clip(0, 20) / 20 * 0.5
        + df["salary_stability"] * 0.3
        + df["has_property"] * 0.2
    ).clip(0, 1)

    # Savings cushion ratio: savings relative to requested loan amount
    # Higher = more buffer if income drops temporarily
    df["savings_cushion"] = (
        df["savings_balance"] / df["loan_amount_requested"].clip(1)
    ).clip(0, 2)

    # Log transforms for highly skewed features
    # LightGBM handles skew reasonably but log transforms speed up tree splits
    df["log_income"] = np.log1p(df["annual_income"])
    df["log_savings"] = np.log1p(df["savings_balance"])
    df["log_loan"] = np.log1p(df["loan_amount_requested"])

    return df


ENGINEERED_NUMERIC = [
    "foir",
    "behavioral_score",
    "credit_stress",
    "stability_score",
    "savings_cushion",
    "log_income",
    "log_savings",
    "log_loan",
]

ALL_NUMERIC = NUMERIC_FEATURES + ENGINEERED_NUMERIC


# ── Pipeline builder ──────────────────────────────────────────────────────────

def build_preprocessor() -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      - Imputes then scales numeric features
      - Imputes then ordinal-encodes categorical features

    Why OrdinalEncoder over OneHotEncoder?
      LightGBM has native categorical support and handles ordinal integers
      efficiently. OneHotEncoder would add 15+ columns for no benefit
      with a tree-based model — it matters more for linear models.

    Why StandardScaler?
      LightGBM doesn't need scaling (trees are scale-invariant), but
      fairlearn's ExponentiatedGradient uses a linear model internally
      during constraint optimization — scaling helps it converge.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return feature names in the order ColumnTransformer outputs them."""
    return ALL_NUMERIC + CATEGORICAL_FEATURES


def prepare_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Full preparation: engineer features, split X/y/sensitive.
    Returns (X, y, sensitive_gender).
    """
    df = engineer_features(df)
    X = df[ALL_NUMERIC + CATEGORICAL_FEATURES]
    y = df["default"]
    sensitive = df["gender"]
    return X, y, sensitive


def save_preprocessor(preprocessor: ColumnTransformer, out_dir: str = "models"):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(preprocessor, f"{out_dir}/preprocessor.pkl")
    joblib.dump(ALL_NUMERIC + CATEGORICAL_FEATURES, f"{out_dir}/feature_names.pkl")
    print(f"Preprocessor saved → {out_dir}/preprocessor.pkl")
    print(f"Features: {len(ALL_NUMERIC)} numeric + {len(CATEGORICAL_FEATURES)} categorical")
    print(f"  Engineered: {ENGINEERED_NUMERIC}")


if __name__ == "__main__":
    from data.generate import generate_applicants

    print("Generating sample data...")
    df = generate_applicants(2000)

    X, y, sensitive = prepare_dataframe(df)

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X, y)

    print(f"\nInput shape:  {X.shape}")
    print(f"Output shape: {X_transformed.shape}")
    print(f"\nEngineered feature sample (first 3 rows):")
    eng_df = engineer_features(df)
    print(eng_df[ENGINEERED_NUMERIC].head(3).round(3).to_string())

    save_preprocessor(preprocessor)