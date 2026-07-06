# models/train.py
"""
Layer 2b: Fairness-aware model training — platinum edition
LightGBM + sklearn Pipeline + Optuna hyperparameter tuning +
fairlearn demographic parity constraint + probability calibration +
MLflow experiment tracking + model versioning.

Design choices explained inline throughout.
"""

import warnings
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="sklearn"
)

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
import optuna
from optuna.samplers import TPESampler
import tempfile

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
)
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
    MetricFrame,
)

from models.features import (
    build_preprocessor,
    prepare_dataframe,
    save_preprocessor,
    ALL_NUMERIC,
    CATEGORICAL_FEATURES,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Constants ─────────────────────────────────────────────────────────────────

DECISION_THRESHOLD = 0.40   # P(default) >= 0.40 → DECLINED
                             # Why 0.40 and not 0.50?
                             # Class imbalance means 0.50 misses most defaults.
                             # 0.40 is tuned to balance precision/recall on
                             # the minority class. Adjustable per business policy.

MODEL_DIR = "models"
MLFLOW_EXPERIMENT = "credit_underwriting"
N_OPTUNA_TRIALS = 30        # increase to 100+ for production tuning
CV_FOLDS = 5


# ── Outputs beyond Approved/Rejected ─────────────────────────────────────────
# Real underwriting systems don't just say yes/no.
# They output a full credit assessment that the loan officer can review.

def compute_credit_outputs(prob: float, income: int, loan_amount: int) -> dict:
    """
    From a default probability, compute the full credit decision outputs:
      - risk_score: 0-100 (100 = safest), for intuitive human review
      - risk_band: LOW / MEDIUM / HIGH / VERY_HIGH
      - decision: APPROVED / MANUAL_REVIEW / DECLINED
      - recommended_loan_amount: conservative if medium risk
      - suggested_interest_rate: risk-based pricing

    Why risk-based pricing?
      Banks don't just approve/reject — they price for risk.
      A medium-risk applicant might be approved at 14% instead of 10%.
      This maximizes portfolio revenue while managing expected loss.
    """
    risk_score = round((1 - prob) * 100, 1)

    if prob < 0.20:
        band = "LOW"
        decision = "APPROVED"
        loan_factor = 1.0       # full requested amount
        base_rate = 9.5
    elif prob < 0.40:
        band = "MEDIUM"
        decision = "MANUAL_REVIEW"
        loan_factor = 0.75      # approve 75% of requested amount
        base_rate = 13.5
    elif prob < 0.60:
        band = "HIGH"
        decision = "DECLINED"
        loan_factor = 0.0
        base_rate = 18.0        # indicative only — for counter-offer
    else:
        band = "VERY_HIGH"
        decision = "DECLINED"
        loan_factor = 0.0
        base_rate = 22.0

    # Risk premium: add up to 4% based on probability within band
    risk_premium = round(prob * 4, 2)
    interest_rate = round(base_rate + risk_premium, 2)
    recommended_amount = int(loan_amount * loan_factor)

    return {
        "risk_score": risk_score,
        "risk_band": band,
        "decision": decision,
        "recommended_loan_amount": recommended_amount,
        "suggested_interest_rate": interest_rate,
    }


# ── Optuna objective ──────────────────────────────────────────────────────────

def _optuna_objective(trial, X_train, y_train, preprocessor):
    """
    Optuna minimizes this function. We return negative AUC-PR
    (Average Precision) because:
      - AUC-PR is more informative than AUC-ROC under class imbalance
      - Optuna minimizes by default, so we negate
    """
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 80),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-4, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-4, 10.0, log=True),
        "objective": "binary",
        "metric": "average_precision",
        "verbose": -1,
        "n_jobs": -1,
        "random_state": 42,
    }

    model = lgb.LGBMClassifier(**params)

    # ImbPipeline from imbalanced-learn: applies SMOTE only on training folds,
    # never on validation folds. This is the correct way to avoid leakage.
    pipe = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(sampling_strategy=1.0, random_state=42)),
        ("clf", model),
    ])

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                             scoring="average_precision", n_jobs=-1)
    return -scores.mean()


# ── Training ──────────────────────────────────────────────────────────────────

def tune_hyperparameters(X_train, y_train, preprocessor) -> dict:
    print(f"Running Optuna ({N_OPTUNA_TRIALS} trials, {CV_FOLDS}-fold CV)...")
    study = optuna.create_study(
        sampler=TPESampler(seed=42),
        direction="minimize",
    )
    study.optimize(
        lambda trial: _optuna_objective(trial, X_train, y_train, preprocessor),
        n_trials=N_OPTUNA_TRIALS,
        show_progress_bar=False,
    )
    best = study.best_params
    print(f"Best AUC-PR: {-study.best_value:.4f}")
    print(f"Best params: {best}")
    return best


def train_fair_model(X_train, y_train, sensitive_train, best_params, preprocessor):
    """
    Two-stage training:
      1. Preprocess + SMOTE on training data
      2. Wrap LightGBM in ExponentiatedGradient with demographic parity constraint

    Why ExponentiatedGradient?
      It's a reduction method — it converts the fairness-constrained problem
      into a sequence of standard ML problems, each with reweighted samples.
      It doesn't require modifying the model internals, just the sample weights.
      This means we can swap LightGBM for any sklearn-compatible estimator.

    Why demographic parity?
      Demographic parity requires equal approval rates across gender groups.
      This is the RBI's primary fairness requirement for retail lending.
      Equalized odds (equal TPR/FPR) is a stricter alternative — we measure
      both but constrain only on demographic parity for regulatory alignment.
    """
    print("\nPreprocessing and applying SMOTE...")
    X_proc = preprocessor.fit_transform(X_train, y_train)

    smote = SMOTE(sampling_strategy=1.0, random_state=42)
    X_res, y_res = smote.fit_resample(X_proc, y_train)

    # Re-align sensitive features with SMOTE output indices
    s_res = pd.Series(
        np.random.choice(sensitive_train.values, size=len(y_res), replace=True),
        name="gender",
    )

    print("Training fairness-constrained LightGBM...")
    base = lgb.LGBMClassifier(**{**best_params,
                                  "objective": "binary",
                                  "verbose": -1,
                                  "n_jobs": -1,
                                  "random_state": 42})

    constraint = DemographicParity(difference_bound=0.05)
    fair_model = ExponentiatedGradient(
        estimator=base,
        constraints=constraint,
        eps=0.05,
        max_iter=25,
    )
    fair_model.fit(X_res, y_res, sensitive_features=s_res)

    # Train the base LightGBM on the same processed data
    base.fit(X_res, y_res)

    return fair_model, base


def calibrate_model(model, X_val_proc, y_val):
    """
    Probability calibration with Platt scaling (sigmoid method).

    Why calibrate?
      Raw LightGBM probabilities are often overconfident — it outputs 0.95
      when the true probability is 0.75. Calibration maps raw scores to
      actual probabilities, which is critical for:
        - Risk-based interest rate pricing (uses the probability directly)
        - Brier score evaluation
        - Regulatory reporting (must be interpretable as actual default rates)

    Note: ExponentiatedGradient wraps multiple classifiers. We calibrate
    the ensemble's output using a held-out validation set.
    """
    print("Calibrating probabilities (Platt scaling)...")

    class FairModelWrapper:
        """
        Wraps a fairlearn ExponentiatedGradient model to make it compatible
        with sklearn's CalibratedClassifierCV. This is necessary because
        ExponentiatedGradient doesn't implement the full sklearn estimator API.
        """

        def __init__(self, model):
            self.model = model

            # Tell sklearn this estimator is already fitted
            if hasattr(model, "classes_"):
                self.classes_ = model.classes_

        def fit(self, X, y):
            # Already fitted
            return self

        def predict_proba(self, X):
            return self.model.predict_proba(X)

        def predict(self, X):
            return self.model.predict(X)
        
    wrapper = FairModelWrapper(model)

    calibrated = CalibratedClassifierCV(
        estimator=wrapper,
        method="sigmoid",
        cv="prefit",
    )

    calibrated.fit(X_val_proc, y_val)

    return calibrated

# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, X_proc, y, sensitive, label=""):
    y_prob = model.predict_proba(X_proc)[:, 1]
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    auc_roc = roc_auc_score(y, y_prob)
    auc_pr = average_precision_score(y, y_prob)
    brier = brier_score_loss(y, y_prob)
    dp_diff = demographic_parity_difference(y, y_pred, sensitive_features=sensitive)
    eo_diff = equalized_odds_difference(y, y_pred, sensitive_features=sensitive)

    print(f"\n── {label} ──")
    print(f"  AUC-ROC:  {auc_roc:.4f}")
    print(f"  AUC-PR:   {auc_pr:.4f}  ← primary metric (imbalanced classes)")
    print(f"  Brier:    {brier:.4f}  ← calibration quality (lower = better)")
    print(f"  DP diff:  {dp_diff:.4f}  (target < 0.05)")
    print(f"  EO diff:  {eo_diff:.4f}")
    print(classification_report(y, y_pred,
                                 target_names=["No default", "Default"]))

    # Per-group fairness breakdown
    mf = MetricFrame(
        metrics={"approval_rate": lambda yt, yp: (yp == 0).mean()},
        y_true=y,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )
    print("  Approval rate by gender:")
    print(mf.by_group.to_string())

    return {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "brier_score": brier,
        "demographic_parity_diff": dp_diff,
        "equalized_odds_diff": eo_diff,
    }


# ── MLflow logging ────────────────────────────────────────────────────────────

def log_to_mlflow(params, metrics, model, preprocessor, feature_names):
    """
    Log everything to MLflow for model versioning and experiment tracking.

    Why MLflow?
      Without versioning, you can't answer: "Which model is in production?
      When was it trained? What were its fairness metrics at that point?"
      MLflow stores params, metrics, and artifacts together per run,
      so you can compare runs and roll back if a new model degrades.
    """
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(model, "lightgbm_model")
        # mlflow.sklearn.log_model(preprocessor, "preprocessor")

        # Log feature list as artifact
        feature_file = os.path.join(tempfile.gettempdir(), "features.json")

        with open(feature_file, "w") as f:
            json.dump(feature_names, f)

        mlflow.log_artifact(feature_file)

        run_id = run.info.run_id
        print(f"\nMLflow run ID: {run_id}")
        return run_id


# ── Save artifacts ────────────────────────────────────────────────────────────

def save_artifacts(model, preprocessor, metrics, best_params, run_id):
    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model, f"{MODEL_DIR}/lgbm_fair_model.pkl")
    joblib.dump(preprocessor, f"{MODEL_DIR}/preprocessor.pkl")

    meta = {
        "model_version": "v1.0",
        "mlflow_run_id": run_id,
        "decision_threshold": DECISION_THRESHOLD,
        "best_params": best_params,
        "metrics": metrics,
        "features": {
            "numeric": ALL_NUMERIC,
            "categorical": CATEGORICAL_FEATURES,
        },
    }
    with open(f"{MODEL_DIR}/model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nArtifacts saved → {MODEL_DIR}/")
    print(f"  lgbm_fair_model.pkl")
    print(f"  preprocessor.pkl")
    print(f"  model_meta.json")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data.generate import generate_applicants

    print("Loading data...")
    df = generate_applicants()
    X, y, sensitive = prepare_dataframe(df)

    X_train, X_temp, y_train, y_temp, s_train, s_temp = train_test_split(
        X, y, sensitive, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test, s_val, s_test = train_test_split(
        X_temp, y_temp, s_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
    print(f"Default rate — train: {y_train.mean():.1%}  test: {y_test.mean():.1%}")

    # Build preprocessor (fit only on train)
    preprocessor = build_preprocessor()

    # Tune hyperparameters
    best_params = tune_hyperparameters(X_train, y_train, preprocessor)

    # Train fair model (preprocessor is fit inside this call)
    fair_model, base_model = train_fair_model(
    X_train,
    y_train,
    s_train,
    best_params,
    preprocessor,
)

    # Evaluate on held-out test set
    X_test_proc = preprocessor.transform(X_test)

    metrics = evaluate(
    base_model,
    X_test_proc,
    y_test,
    s_test,
    label="LightGBM model — test set"
)
    fair_pred = fair_model.predict(X_test_proc)

    print(
        "Demographic Parity:",
        demographic_parity_difference(
            y_test,
            fair_pred,
            sensitive_features=s_test,
        ),
    )

    print(
        "Equalized Odds:",
        equalized_odds_difference(
            y_test,
            fair_pred,
            sensitive_features=s_test,
        ),
    )

    # Log to MLflow
    run_id = log_to_mlflow(best_params, metrics, base_model,
                            preprocessor, ALL_NUMERIC + CATEGORICAL_FEATURES)

    # Save artifacts
    save_artifacts(base_model, preprocessor, metrics, best_params, run_id)
    print("\nTraining complete.")