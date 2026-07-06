# models/explain.py
"""
Layer 3: Explainability — platinum edition
Per-applicant SHAP explanations that generate a full loan officer report:
  - Top positive and negative factors
  - Human-readable rationale (not just feature names)
  - Confidence score
  - Risk summary
  - Model version and timestamp
  - Audit-ready structured output

Why explainability matters in credit underwriting:
  RBI guidelines require that every declined applicant receives a reason.
  SHAP is the industry standard because it satisfies three properties:
    1. Local accuracy  — SHAP values sum to the actual prediction
    2. Consistency    — if a feature matters more, its SHAP value is larger
    3. Missingness    — features absent from the input get zero SHAP value
  Together these make SHAP legally defensible in a way that LIME is not.
"""

import shap
import numpy as np
import pandas as pd
import joblib
import json
import os
from datetime import datetime, timezone
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Feature descriptions ──────────────────────────────────────────────────────
# Maps raw feature names to human-readable explanations for the loan report.
# A loan officer (and the applicant, if required) should never see
# "loan_to_income_ratio = +0.23" — they should see plain English.

FEATURE_LABELS = {
    "credit_score":             "Credit score",
    "loan_to_income_ratio":     "Loan-to-income ratio",
    "debt_to_income_ratio":     "Total debt-to-income ratio",
    "bill_payment_score":       "Bill payment consistency",
    "emi_default_count":        "Number of past EMI defaults",
    "missed_emi_last_6m":       "Missed EMIs in last 6 months",
    "credit_utilization":       "Credit utilization rate",
    "upi_txn_freq_monthly":     "Monthly UPI transaction activity",
    "behavioral_score":         "Behavioral reliability index",
    "credit_stress":            "Credit stress indicator",
    "foir":                     "Fixed obligation to income ratio",
    "stability_score":          "Employment and income stability",
    "savings_cushion":          "Savings-to-loan coverage",
    "annual_income":            "Annual income",
    "loan_amount_requested":    "Requested loan amount",
    "existing_emis":            "Number of existing EMIs",
    "emi_burden_ratio":         "EMI burden as share of income",
    "savings_balance":          "Savings balance",
    "years_employed":           "Years in current employment",
    "salary_stability":         "Salary consistency",
    "num_dependents":           "Number of financial dependents",
    "has_property":             "Property ownership",
    "bankruptcy_history":       "Bankruptcy on record",
    "num_prev_loans":           "Number of previous loans",
    "emi_history_months":       "Months of EMI history",
    "monthly_spend_ratio":      "Monthly spending relative to income",
    "log_income":               "Income (log scale)",
    "log_savings":              "Savings (log scale)",
    "log_loan":                 "Loan amount (log scale)",
    "employment_type":          "Employment type",
    "employer_type":            "Employer category",
    "loan_purpose":             "Loan purpose",
    "region":                   "Geographic region",
    "gender":                   "Gender",
    "age":                      "Age",
}

POSITIVE_DIRECTION = {
    # Features where a higher value reduces default risk (SHAP < 0 = good)
    "credit_score", "bill_payment_score", "upi_txn_freq_monthly",
    "behavioral_score", "stability_score", "savings_cushion",
    "annual_income", "years_employed", "salary_stability",
    "has_property", "savings_balance", "emi_history_months",
    "log_income", "log_savings",
}


# ── Model loading ─────────────────────────────────────────────────────────────

def load_artifacts(model_dir: str = "models") -> tuple:
    model = joblib.load(f"{model_dir}/lgbm_fair_model.pkl")
    preprocessor = joblib.load(f"{model_dir}/preprocessor.pkl")
    with open(f"{model_dir}/model_meta.json") as f:
        meta = json.load(f)
    return model, preprocessor, meta


# ── SHAP explainer ────────────────────────────────────────────────────────────

def build_explainer(model, X_background_proc: np.ndarray) -> shap.TreeExplainer:
    """
    Build a SHAP TreeExplainer using a background dataset.

    Why a background dataset?
      Without one, SHAP uses each feature's mean as the baseline expectation.
      With a background dataset (200 representative samples), SHAP computes
      marginal contributions — how much does this feature value shift the
      prediction away from what we'd expect for a typical applicant?
      This gives more actionable explanations: "your credit score is lower
      than average for applicants with similar income" rather than just
      "credit score contributed -0.2".

    Why extract the underlying LightGBM from ExponentiatedGradient?
      SHAP's TreeExplainer only works with tree models directly.
      ExponentiatedGradient is an ensemble of weighted classifiers — we use
      the highest-weight predictor as representative. In practice, all
      predictors in the ensemble are similar (they differ only in sample
      weights, not architecture), so this is a good approximation.
    """
    if hasattr(model, "predictors_"):
        # ExponentiatedGradient: pick the highest-weight predictor
        weights = np.array(model.weights_)
        best_idx = int(np.argmax(weights))
        lgbm = model.predictors_[best_idx]
    elif hasattr(model, "base_estimator"):
        lgbm = model.base_estimator
    elif hasattr(model, "estimator"):
        lgbm = model.estimator
    else:
        lgbm = model

    # Use 200-row background for marginal SHAP expectations
    n_bg = min(200, X_background_proc.shape[0])
    background = shap.sample(X_background_proc, n_bg, random_state=42)
    explainer = shap.TreeExplainer(lgbm, data=background)
    return explainer


# ── SHAP computation ──────────────────────────────────────────────────────────

def compute_shap(
    applicant_proc: np.ndarray,
    explainer: shap.TreeExplainer,
    feature_names: list[str],
) -> list[dict]:
    """
    Compute SHAP values for one applicant.
    Returns a list of dicts sorted by absolute impact (largest first).

    Each dict:
      feature         — raw column name
      label           — human-readable name
      shap_value      — contribution to log-odds (positive = more default risk)
      feature_value   — raw value for this applicant
      direction       — "risk_factor" or "protective_factor"
    """
    shap_vals = explainer.shap_values(applicant_proc)

    # Binary classification: shap_values may be [neg_class, pos_class]
    if isinstance(shap_vals, list):
        sv = shap_vals[1][0]
    else:
        sv = shap_vals[0]

    results = []
    for i, feat in enumerate(feature_names):
        val = float(applicant_proc.iloc[0, i])
        shap_v = float(sv[i])
        direction = (
            "protective_factor" if shap_v < 0
            else "risk_factor" if shap_v > 0
            else "neutral"
        )
        results.append({
            "feature":       feat,
            "label":         FEATURE_LABELS.get(feat, feat.replace("_", " ").title()),
            "shap_value":    round(shap_v, 4),
            "feature_value": round(val, 4),
            "direction":     direction,
        })

    results.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return results


# ── Confidence score ──────────────────────────────────────────────────────────

def compute_confidence(prob: float, shap_contributions: list[dict]) -> dict:
    """
    Estimate model confidence for this specific prediction.

    Two components:
      1. Probability distance from threshold (0.40):
         A prediction of 0.05 or 0.95 is high-confidence.
         A prediction of 0.38 or 0.42 is low-confidence (borderline).

      2. SHAP concentration:
         If the top 3 features explain >70% of total SHAP magnitude,
         the decision is driven by clear signals → higher confidence.
         If SHAP values are spread thin across many features → lower.

    Why does confidence matter?
      A loan officer reviewing a MANUAL_REVIEW case needs to know if the
      model is nearly certain or deeply uncertain. A 0.39 probability with
      spread SHAP values should trigger more scrutiny than a 0.39 probability
      driven entirely by bankruptcy_history = 1.
    """
    # Component 1: distance from threshold
    dist = abs(prob - 0.40)
    prob_confidence = min(dist / 0.40, 1.0)   # normalised 0→1

    # Component 2: SHAP concentration
    total_magnitude = sum(abs(c["shap_value"]) for c in shap_contributions)
    if total_magnitude > 0:
        top3_magnitude = sum(abs(c["shap_value"]) for c in shap_contributions[:3])
        concentration = top3_magnitude / total_magnitude
    else:
        concentration = 0.5

    confidence_score = round((prob_confidence * 0.6 + concentration * 0.4) * 100, 1)

    if confidence_score >= 75:
        confidence_label = "HIGH"
    elif confidence_score >= 45:
        confidence_label = "MEDIUM"
    else:
        confidence_label = "LOW"

    return {
        "score": confidence_score,
        "label": confidence_label,
        "note": (
            "Decision is borderline — manual review strongly recommended."
            if confidence_label == "LOW"
            else "Model is confident in this assessment."
            if confidence_label == "HIGH"
            else "Moderate confidence — review key risk factors."
        ),
    }


# ── Loan officer report ───────────────────────────────────────────────────────

def build_loan_officer_report(
    applicant_id: str,
    applicant_raw: dict,
    prob: float,
    credit_outputs: dict,
    shap_contributions: list[dict],
    confidence: dict,
    model_version: str,
) -> dict:
    """
    Generate a structured report that a loan officer would actually use.

    Real lenders don't want a list of SHAP numbers — they want:
      - A clear decision with rationale
      - The top reasons for and against approval
      - A confidence indicator
      - Enough context to override intelligently

    This report is also the RBI audit record: it must be stored with
    the decision and retrievable on demand.
    """
    top_risk = [c for c in shap_contributions if c["direction"] == "risk_factor"][:3]
    top_protective = [c for c in shap_contributions if c["direction"] == "protective_factor"][:3]

    def _factor_sentence(c: dict) -> str:
        label = c["label"]
        val = c["feature_value"]
        sv = c["shap_value"]

        # Format value sensibly based on feature type
        if c["feature"] in ("has_property", "bankruptcy_history"):
            val_str = "Yes" if val >= 0.5 else "No"
        elif c["feature"] in ("credit_score",):
            val_str = str(int(val))
        elif c["feature"] in ("annual_income", "savings_balance"):
            val_str = f"₹{int(val):,}"
        elif abs(val) < 2:
            val_str = f"{val:.2f}"
        else:
            val_str = f"{val:.1f}"

        impact = "increased" if sv > 0 else "reduced"
        return f"{label} ({val_str}) {impact} default risk by {abs(sv):.3f}"

    risk_sentences = [_factor_sentence(c) for c in top_risk]
    protective_sentences = [_factor_sentence(c) for c in top_protective]

    # Plain-English summary for the decision rationale
    decision = credit_outputs["decision"]
    band = credit_outputs["risk_band"]

    if decision == "APPROVED":
        summary = (
            f"Applicant {applicant_id} is assessed as {band} risk with a "
            f"default probability of {prob:.1%}. Strong protective factors "
            f"support approval at the full requested amount."
        )
    elif decision == "MANUAL_REVIEW":
        summary = (
            f"Applicant {applicant_id} falls in the MEDIUM risk band "
            f"(default probability {prob:.1%}). Mixed signals require "
            f"officer review before a final decision. Recommended loan "
            f"amount is reduced to {credit_outputs['recommended_loan_amount']:,}."
        )
    else:
        summary = (
            f"Applicant {applicant_id} is assessed as {band} risk "
            f"(default probability {prob:.1%}). Significant risk factors "
            f"indicate high likelihood of default. Decline recommended."
        )

    report = {
        "applicant_id": applicant_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,

        "decision": decision,
        "default_probability": round(prob, 4),
        "risk_score": credit_outputs["risk_score"],
        "risk_band": band,
        "recommended_loan_amount": credit_outputs["recommended_loan_amount"],
        "suggested_interest_rate": credit_outputs["suggested_interest_rate"],

        "confidence": confidence,
        "summary": summary,

        "top_risk_factors": risk_sentences,
        "top_protective_factors": protective_sentences,

        "all_shap_contributions": shap_contributions,

        "applicant_snapshot": {
            k: v for k, v in applicant_raw.items()
            if k not in ("name", "applicant_id")
        },
    }

    return report


# ── Waterfall chart ───────────────────────────────────────────────────────────

def plot_waterfall(
    contributions: list[dict],
    applicant_id: str,
    prob: float,
    decision: str,
    out_dir: str = "data/explanations",
) -> str:
    """
    Save a SHAP waterfall chart showing the top 10 contributing features.
    Red bars increase default risk; green bars decrease it.
    Stored per-applicant for the audit log.
    """
    os.makedirs(out_dir, exist_ok=True)
    top = contributions[:10]
    labels = [c["label"] for c in top]
    values = [c["shap_value"] for c in top]
    colors = ["#D85A30" if v > 0 else "#1D9E75" for v in values]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.6)
    ax.axvline(0, color="#888780", linewidth=0.8, linestyle="--")

    for bar, val in zip(bars, values[::-1]):
        ax.text(
            val + (0.003 if val >= 0 else -0.003),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=9,
        )

    ax.set_xlabel("SHAP value  (positive = higher default risk)", fontsize=10)
    ax.set_title(
        f"Credit decision — {applicant_id}  |  "
        f"P(default) = {prob:.1%}  |  {decision}",
        fontsize=11, pad=10,
    )
    plt.tight_layout()
    path = f"{out_dir}/{applicant_id}_shap.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path


# ── Public API ────────────────────────────────────────────────────────────────

def explain(
    applicant_id: str,
    applicant_raw: dict,
    applicant_proc: np.ndarray,
    model,
    explainer: shap.TreeExplainer,
    feature_names: list[str],
    meta: dict,
    income: int,
    loan_amount: int,
    save_chart: bool = True,
) -> dict:
    """
    Single entry point called by the FastAPI scoring endpoint.
    Returns the full loan officer report dict.
    """
    from models.train import compute_credit_outputs

    prob = float(model.predict_proba(applicant_proc)[:, 1][0])
    credit_outputs = compute_credit_outputs(prob, income, loan_amount)
    contributions = compute_shap(applicant_proc, explainer, feature_names)
    confidence = compute_confidence(prob, contributions)

    report = build_loan_officer_report(
        applicant_id=applicant_id,
        applicant_raw=applicant_raw,
        prob=prob,
        credit_outputs=credit_outputs,
        shap_contributions=contributions,
        confidence=confidence,
        model_version=meta.get("model_version", "unknown"),
    )

    if save_chart:
        chart_path = plot_waterfall(
            contributions, applicant_id, prob, report["decision"]
        )
        report["shap_chart_path"] = chart_path

    return report


if __name__ == "__main__":
    from data.generate import generate_applicants
    from models.features import prepare_dataframe

    print("Loading artifacts...")
    try:
        model, preprocessor, meta = load_artifacts()
    except FileNotFoundError:
        print("No saved model — run models/train.py first.")
        raise SystemExit(1)

    df = generate_applicants(300)
    X, y, sensitive = prepare_dataframe(df)
    X_proc = preprocessor.transform(X)

    feature_names = meta["features"]["numeric"] + meta["features"]["categorical"]
    explainer = build_explainer(model, X_proc)

    # Explain first applicant
    row = df.iloc[0]
    report = explain(
        applicant_id=row["applicant_id"],
        applicant_raw=row.to_dict(),
        applicant_proc=X_proc.iloc[[0]],
        model=model,
        explainer=explainer,
        feature_names=feature_names,
        meta=meta,
        income=int(row["annual_income"]),
        loan_amount=int(row["loan_amount_requested"]),
    )

    print(f"\n── Loan Officer Report ──")
    print(f"Decision:     {report['decision']}")
    print(f"P(default):   {report['default_probability']:.1%}")
    print(f"Risk score:   {report['risk_score']}/100")
    print(f"Risk band:    {report['risk_band']}")
    print(f"Confidence:   {report['confidence']['label']} ({report['confidence']['score']})")
    print(f"\nSummary:\n  {report['summary']}")
    print(f"\nTop risk factors:")
    for r in report["top_risk_factors"]:
        print(f"  ✗ {r}")
    print(f"\nTop protective factors:")
    for p in report["top_protective_factors"]:
        print(f"  ✓ {p}")
    print(f"\nChart saved → {report.get('shap_chart_path', 'N/A')}")