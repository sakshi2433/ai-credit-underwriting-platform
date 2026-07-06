# data/generate.py
"""
Layer 1: Synthetic data generation — platinum edition
Generates 10,000 realistic loan applicant profiles with:
  - 3 customer personas (low / medium / high risk)
  - 20+ correlated features (not random — behaviorally linked)
  - Realistic default probability via a logistic ground-truth model
  - Injected regional bias for fairlearn to correct in Layer 2

Why synthetic data?
  Real loan data is PII-heavy and legally restricted. Synthetic data
  lets you build and demo the full pipeline without compliance risk.
  The correlations here mirror what banks actually observe:
  high UPI frequency → better repayment behavior, high loan-to-income
  → higher default risk, etc.
"""

import numpy as np
import pandas as pd
from faker import Faker
import os

fake = Faker("en_IN")
np.random.seed(42)

N = 10_000

# ── Persona definitions ───────────────────────────────────────────────────────
# Real underwriting systems segment applicants before scoring.
# Each persona has different base distributions for income, credit score, etc.
# This makes the dataset realistic — not a uniform blob.

PERSONAS = {
    "low_risk": {
        "weight": 0.45,
        "income_mean": 12.2,      # log-normal mean (≈ ₹2L/yr)
        "income_sigma": 0.4,
        "credit_score_base": 720,
        "bill_payment_alpha": 8,   # beta distribution — skewed high
        "bill_payment_beta": 2,
        "emi_default_rate": 0.05,
        "upi_freq_lambda": 65,
    },
    "medium_risk": {
        "weight": 0.35,
        "income_mean": 11.5,
        "income_sigma": 0.6,
        "credit_score_base": 620,
        "bill_payment_alpha": 5,
        "bill_payment_beta": 3,
        "emi_default_rate": 0.20,
        "upi_freq_lambda": 40,
    },
    "high_risk": {
        "weight": 0.20,
        "income_mean": 10.8,
        "income_sigma": 0.7,
        "credit_score_base": 520,
        "bill_payment_alpha": 2,
        "bill_payment_beta": 5,    # skewed low — poor payment history
        "emi_default_rate": 0.55,
        "upi_freq_lambda": 20,
    },
}


def _assign_personas(n: int) -> np.ndarray:
    weights = [v["weight"] for v in PERSONAS.values()]
    labels = list(PERSONAS.keys())
    return np.random.choice(labels, n, p=weights)


def generate_applicants(n: int = N) -> pd.DataFrame:
    personas = _assign_personas(n)
    rows = []

    for persona_name in PERSONAS:
        mask = personas == persona_name
        k = mask.sum()
        p = PERSONAS[persona_name]

        # ── Demographics ──────────────────────────────────────────────────────
        ages = np.random.normal(35, 10, k).clip(21, 65).astype(int)
        genders = np.random.choice(["M", "F", "Other"], k, p=[0.55, 0.43, 0.02])
        regions = np.random.choice(
            ["Metro", "Tier1", "Tier2", "Rural"], k, p=[0.30, 0.35, 0.25, 0.10]
        )
        employment = np.random.choice(
            ["Salaried", "Self-employed", "Business", "Freelance"],
            k, p=[0.50, 0.25, 0.18, 0.07],
        )
        employer_type = np.where(
            employment == "Salaried",
            np.random.choice(["PSU", "Private", "MNC"], k, p=[0.20, 0.55, 0.25]),
            "NA",
        )
        loan_purpose = np.random.choice(
            ["Home", "Vehicle", "Education", "Personal", "Business"],
            k, p=[0.30, 0.20, 0.15, 0.25, 0.10],
        )

        # ── Financial features ────────────────────────────────────────────────
        # Income: log-normal so distribution is right-skewed (realistic)
        incomes = np.random.lognormal(p["income_mean"], p["income_sigma"], k).clip(120_000, 8_000_000)

        # Loan amount: correlated with income + persona
        loan_multiplier = np.random.uniform(0.5, 4.0, k)
        if persona_name == "high_risk":
            loan_multiplier = np.random.uniform(2.0, 6.0, k)  # over-leverage
        loan_amounts = (incomes * loan_multiplier).astype(int)

        loan_to_income = loan_amounts / incomes          # key underwriting ratio
        existing_emis = np.random.poisson(
            1.2 if persona_name == "low_risk" else 2.5, k
        ).clip(0, 6)
        emi_burden_ratio = (existing_emis * incomes * 0.03) / incomes

        # Debt-to-income: existing obligations / income
        # Why it matters: a DTI > 0.5 is a red flag in most lending policies
        other_debt = incomes * np.random.uniform(0.05, 0.6, k)
        debt_to_income = (other_debt + loan_amounts * 0.01) / incomes

        # Savings balance: proxy for financial cushion
        # Correlated with income but not perfectly — persona affects savings rate
        savings_rate = np.random.uniform(0.05, 0.35, k)
        if persona_name == "high_risk":
            savings_rate = np.random.uniform(0.0, 0.08, k)
        savings_balance = (incomes * savings_rate * np.random.uniform(1, 5, k)).astype(int)

        # Credit utilization: % of available credit limit being used
        # > 70% utilization is a strong negative signal
        credit_utilization = np.random.beta(
            2 if persona_name == "low_risk" else 5,
            5 if persona_name == "low_risk" else 2,
            k,
        ).clip(0, 1)

        # ── Behavioral features ───────────────────────────────────────────────
        # UPI transaction frequency: proxy for financial activity and stability
        # More transactions → more financially active → better repayment tendency
        upi_txn_freq = np.random.poisson(p["upi_freq_lambda"], k).clip(0, 250)

        # Bill payment score: 0-100, derived from utility/telecom payment history
        # Higher = more consistent → lower default risk
        bill_payment_score = (
            np.random.beta(p["bill_payment_alpha"], p["bill_payment_beta"], k) * 100
        ).clip(0, 100)

        # Monthly spending pattern: ratio of spending to income
        # High spenders relative to income → higher risk
        monthly_spend_ratio = np.random.beta(3, 4, k).clip(0.1, 1.0)
        if persona_name == "high_risk":
            monthly_spend_ratio = np.random.beta(6, 2, k).clip(0.4, 1.2)

        # ── Credit history ─────────────────────────────────────────────────────
        emi_history_months = np.random.randint(0, 72, k)
        emi_default_count = np.random.binomial(
            emi_history_months.clip(0, 20), p["emi_default_rate"], k
        ).clip(0, 10)
        missed_emi_last_6m = np.random.binomial(6, p["emi_default_rate"], k).clip(0, 6)
        num_prev_loans = np.random.poisson(2.0, k).clip(0, 10)

        years_employed = np.random.exponential(
            scale=6 if persona_name == "low_risk" else 3, size=k
        ).clip(0, 35)

        # Salary stability: 1 = stable (salaried), 0 = variable (freelance/self-emp)
        # Banks treat variable income as higher risk — uncertain repayment capacity
        salary_stability = np.where(
            np.isin(employment, ["Salaried"]), 1.0,
            np.random.uniform(0.3, 0.8, k)
        )

        # ── Credit score: derived from behavioral signals ─────────────────────
        # This is the composite underwriting score — not a raw feature
        credit_score = (
            p["credit_score_base"]
            + (bill_payment_score - 50) * 0.9
            + emi_history_months * 0.4
            - emi_default_count * 25
            - (loan_to_income - 2) * 15
            - credit_utilization * 80
            - missed_emi_last_6m * 20
            + years_employed * 1.5
            + np.random.normal(0, 25, k)
        ).clip(300, 900).astype(int)

        num_dependents = np.random.poisson(1.5, k).clip(0, 7)
        has_property = np.random.choice(
            [0, 1], k,
            p=[0.35, 0.65] if persona_name == "low_risk" else [0.70, 0.30]
        )
        bankruptcy_history = np.random.binomial(
            1, 0.01 if persona_name != "high_risk" else 0.08, k
        )

        # ── Ground-truth default probability ─────────────────────────────────
        # This logistic model is the "true" data-generating process.
        # The ML model will learn an approximation of this.
        # None of these coefficients are exposed to the model as-is.
        log_odds = (
            -2.8
            + (-0.9 * (credit_score - 600) / 100)
            + (0.7 * loan_to_income.clip(0, 6))
            + (0.5 * debt_to_income.clip(0, 3))
            + (0.4 * emi_burden_ratio * 10)
            + (-0.35 * bill_payment_score / 100)
            + (-0.3 * (upi_txn_freq - 40) / 40)
            + (0.45 * emi_default_count)
            + (0.5 * missed_emi_last_6m)
            + (-0.15 * has_property)
            + (0.25 * (num_dependents - 1.5))
            + (-0.2 * salary_stability)
            + (0.6 * credit_utilization)
            + (0.5 * monthly_spend_ratio)
            + (0.8 * bankruptcy_history)
            + np.random.normal(0, 0.4, k)
        )
        default_prob = (1 / (1 + np.exp(-log_odds))).clip(0, 1)

        # Inject regional bias (rural applicants face higher friction)
        # fairlearn in Layer 2 will detect and correct this
        default_prob[regions == "Rural"] *= 1.12
        default_prob[genders == "F"] *= 1.04   # subtle gender bias to correct
        default_prob = default_prob.clip(0, 1)

        default = (np.random.uniform(0, 1, k) < default_prob).astype(int)

        # ── Assemble rows ──────────────────────────────────────────────────────
        ids = np.where(mask)[0]
        for i in range(k):
            rows.append({
                "applicant_id": f"APP{ids[i]:06d}",
                "name": fake.name(),
                "persona": persona_name,
                "age": int(ages[i]),
                "gender": genders[i],
                "region": regions[i],
                "employment_type": employment[i],
                "employer_type": employer_type[i],
                "loan_purpose": loan_purpose[i],
                "annual_income": int(incomes[i]),
                "loan_amount_requested": int(loan_amounts[i]),
                "loan_to_income_ratio": round(float(loan_to_income[i]), 3),
                "debt_to_income_ratio": round(float(debt_to_income[i]), 3),
                "existing_emis": int(existing_emis[i]),
                "emi_burden_ratio": round(float(emi_burden_ratio[i]), 4),
                "savings_balance": int(savings_balance[i]),
                "credit_utilization": round(float(credit_utilization[i]), 3),
                "upi_txn_freq_monthly": int(upi_txn_freq[i]),
                "bill_payment_score": round(float(bill_payment_score[i]), 2),
                "monthly_spend_ratio": round(float(monthly_spend_ratio[i]), 3),
                "emi_history_months": int(emi_history_months[i]),
                "emi_default_count": int(emi_default_count[i]),
                "missed_emi_last_6m": int(missed_emi_last_6m[i]),
                "num_prev_loans": int(num_prev_loans[i]),
                "credit_score": int(credit_score[i]),
                "years_employed": round(float(years_employed[i]), 1),
                "salary_stability": round(float(salary_stability[i]), 2),
                "num_dependents": int(num_dependents[i]),
                "has_property": int(has_property[i]),
                "bankruptcy_history": int(bankruptcy_history[i]),
                "default": int(default[i]),
            })

    df = pd.DataFrame(rows).sort_values("applicant_id").reset_index(drop=True)
    return df


def save_data(df: pd.DataFrame, path: str = "data/applicants.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

    print(f"Saved {len(df):,} applicants → {path}")
    print(f"\nDefault rate by persona:")
    print(df.groupby("persona")["default"].mean().round(3).to_string())
    print(f"\nOverall default rate: {df['default'].mean():.1%}")
    print(f"\nFeature summary:")
    print(df.describe(include="all").round(2).to_string())


if __name__ == "__main__":
    df = generate_applicants()
    save_data(df)