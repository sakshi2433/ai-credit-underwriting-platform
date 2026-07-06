# rules/engine.py
"""
Layer 4: Pre-ML Rule Engine
Hard deterministic rules that gate applications before the ML model runs.

Why rules before ML?
  ML models are probabilistic — they assign a 12% default probability even
  to someone with an active bankruptcy. Rules are deterministic and legally
  unambiguous. Banks use them for three reasons:

  1. Regulatory compliance: RBI mandates hard rejection for certain criteria
     (e.g. KYC incomplete, age outside 21-65). These cannot be overridden
     by any model score.

  2. Cost efficiency: running LightGBM + SHAP + fairlearn on every application
     is expensive. Rules are O(1) and eliminate ~8-12% of applications before
     the ML pipeline starts.

  3. Legal defensibility: "The applicant was 19 years old" is a cleaner
     rejection reason than "the model assigned 0.73 default probability."
     Deterministic rules are easier to explain to regulators and applicants.

Rule engine outputs:
  PASS        — eligible for ML scoring
  HARD_REJECT — deterministic rejection with specific reason code
  REFER       — borderline case, requires manual KYC/document verification
                before ML scoring (not implemented as DECLINED)

Design principle: rules are data-driven, not hardcoded.
  Thresholds live in RULE_CONFIG so compliance teams can update them
  without touching code. In production these would be in a database
  with version history and approval workflow.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
import json


# ── Rule configuration ────────────────────────────────────────────────────────
# All thresholds in one place. Compliance team owns these values.
# Never scatter magic numbers through rule logic.

RULE_CONFIG = {
    # Demographic eligibility
    "min_age":                  21,
    "max_age":                  65,

    # Income floor (annual, INR)
    # Below this, capacity to repay any standard loan product is unviable
    "min_annual_income":        120_000,

    # Loan amount bounds
    "min_loan_amount":          10_000,
    "max_loan_amount":          50_000_000,   # 5 crore ceiling

    # Hard debt/repayment signals
    "max_foir":                 0.65,         # Fixed Obligation to Income Ratio
    "max_existing_emis":        6,
    "max_emi_defaults_ever":    5,            # lifetime
    "max_missed_emi_last_6m":   3,            # last 6 months

    # Credit score hard floor
    # Below 500, even a generous model cannot approve — too much history of default
    "min_credit_score":         500,

    # Fraud / blacklist / bankruptcy
    "allow_bankruptcy_history": False,        # hard block — no exceptions
    "allow_fraud_flag":         False,

    # KYC completeness
    # These fields must be non-null and non-empty for KYC to pass
    "kyc_required_fields": [
        "applicant_id", "name", "age", "gender",
        "annual_income", "employment_type", "region",
        "loan_amount_requested",
    ],
}


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class RuleResult:
    """
    Structured output from the rule engine for one application.
    Stored in the database regardless of outcome — every rule check
    is part of the audit trail.
    """
    applicant_id: str
    outcome: str  = "PASS"                 # PASS | HARD_REJECT | REFER
    triggered_rules: list[str] = field(default_factory=list)
    rule_details: list[dict] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    eligible_for_ml: bool = False   # True only on PASS

    def to_dict(self) -> dict:
        return {
            "applicant_id": self.applicant_id,
            "outcome": self.outcome,
            "triggered_rules": self.triggered_rules,
            "rule_details": self.rule_details,
            "timestamp": self.timestamp,
            "eligible_for_ml": self.eligible_for_ml,
        }

    def primary_rejection_reason(self) -> Optional[str]:
        """Return the first rejection reason in plain English."""
        if self.rule_details:
            return self.rule_details[0].get("message")
        return None


# ── Individual rule functions ─────────────────────────────────────────────────
# Each rule returns (passed: bool, detail: dict).
# Rules are composable — add new ones without touching the engine loop.

def _rule_kyc_complete(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    KYC completeness check.
    Missing or null required fields = automatic REFER for document collection.
    Why REFER and not HARD_REJECT?
      Incomplete KYC is often a data entry issue, not a disqualification.
      The applicant should be asked to resubmit with complete information.
    """
    missing = [
        f for f in cfg["kyc_required_fields"]
        if app.get(f) is None or str(app.get(f, "")).strip() == ""
    ]
    if missing:
        return False, {
            "rule":    "KYC_INCOMPLETE",
            "outcome": "REFER",
            "message": f"Missing required KYC fields: {', '.join(missing)}. "
                       f"Please resubmit with complete documentation.",
            "fields":  missing,
        }
    return True, {}


def _rule_age_eligibility(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Age eligibility: 21–65 years.
    Why 65 maximum?
      Loan tenure typically 1–20 years. A 65-year-old taking a 10-year loan
      would repay into retirement — income certainty drops sharply.
      Most Indian banks and NBFC guidelines set this ceiling.
    """
    age = app.get("age", 0)
    if age < cfg["min_age"]:
        return False, {
            "rule":    "AGE_BELOW_MINIMUM",
            "outcome": "HARD_REJECT",
            "message": f"Applicant age {age} is below the minimum eligible age "
                       f"of {cfg['min_age']} years.",
            "value":   age,
            "limit":   cfg["min_age"],
        }
    if age > cfg["max_age"]:
        return False, {
            "rule":    "AGE_ABOVE_MAXIMUM",
            "outcome": "HARD_REJECT",
            "message": f"Applicant age {age} exceeds the maximum eligible age "
                       f"of {cfg['max_age']} years.",
            "value":   age,
            "limit":   cfg["max_age"],
        }
    return True, {}


def _rule_minimum_income(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Minimum income floor.
    Below ₹1.2L/year, standard EMI schedules consume an unsustainable
    share of income even for the smallest loan products.
    """
    income = app.get("annual_income", 0)
    if income < cfg["min_annual_income"]:
        return False, {
            "rule":    "INCOME_BELOW_MINIMUM",
            "outcome": "HARD_REJECT",
            "message": f"Annual income ₹{income:,} is below the minimum "
                       f"required income of ₹{cfg['min_annual_income']:,}.",
            "value":   income,
            "limit":   cfg["min_annual_income"],
        }
    return True, {}


def _rule_loan_amount_bounds(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Loan amount must be within product bounds.
    Too small: not worth the origination cost.
    Too large: exceeds our credit limit — refer to wholesale/corporate desk.
    """
    amount = app.get("loan_amount_requested", 0)
    if amount < cfg["min_loan_amount"]:
        return False, {
            "rule":    "LOAN_AMOUNT_TOO_SMALL",
            "outcome": "HARD_REJECT",
            "message": f"Requested amount ₹{amount:,} is below the minimum "
                       f"loan amount of ₹{cfg['min_loan_amount']:,}.",
            "value":   amount,
            "limit":   cfg["min_loan_amount"],
        }
    if amount > cfg["max_loan_amount"]:
        return False, {
            "rule":    "LOAN_AMOUNT_EXCEEDS_CEILING",
            "outcome": "HARD_REJECT",
            "message": f"Requested amount ₹{amount:,} exceeds the maximum "
                       f"loan ceiling of ₹{cfg['max_loan_amount']:,}. "
                       f"Please contact the corporate lending desk.",
            "value":   amount,
            "limit":   cfg["max_loan_amount"],
        }
    return True, {}


def _rule_bankruptcy_history(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Bankruptcy is a hard block — no exceptions.
    Why?
      A bankruptcy legally discharges previous debts and resets the credit
      slate. Lending to an undischarged bankrupt is illegal in most Indian
      jurisdictions. Even post-discharge, most banks impose a 7-year
      cooling-off period before re-eligibility.
    """
    if app.get("bankruptcy_history", 0) and not cfg["allow_bankruptcy_history"]:
        return False, {
            "rule":    "BANKRUPTCY_ON_RECORD",
            "outcome": "HARD_REJECT",
            "message": "Application declined: bankruptcy history on record. "
                       "Re-application may be considered after a 7-year "
                       "cooling-off period post-discharge.",
            "value":   True,
        }
    return True, {}


def _rule_fraud_flag(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Fraud flag: hard block with regulatory reporting trigger.
    In production this would also fire an alert to the fraud operations team
    and log to the RBI fraud registry.
    """
    if app.get("fraud_flag", False) and not cfg["allow_fraud_flag"]:
        return False, {
            "rule":    "FRAUD_FLAG_ACTIVE",
            "outcome": "HARD_REJECT",
            "message": "Application declined: active fraud flag on this "
                       "applicant ID. Flagged for fraud operations review.",
            "value":   True,
        }
    return True, {}


def _rule_blacklist(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Blacklist check: applicant_id or PAN in internal or RBI defaulter list.
    In production this queries a Redis-cached blacklist refreshed daily
    from CIBIL, RBI wilful defaulter list, and internal credit history.
    Here we simulate with a hardcoded set.
    """
    BLACKLISTED_IDS = {"APP999999", "APP000001"}   # simulated blacklist
    app_id = app.get("applicant_id", "")
    if app_id in BLACKLISTED_IDS:
        return False, {
            "rule":    "APPLICANT_BLACKLISTED",
            "outcome": "HARD_REJECT",
            "message": f"Applicant {app_id} is on the internal credit "
                       f"blacklist. Application cannot be processed.",
            "value":   app_id,
        }
    return True, {}


def _rule_foir(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Fixed Obligation to Income Ratio.
    FOIR = (existing EMI obligations + new EMI) / monthly income.
    RBI circular DBR.Dir.BC.10/13.03.00/2018-19 requires FOIR < 0.65
    for retail lending products.
    We compute a proxy from available fields — in production this uses
    actual bureau-verified EMI data.
    """
    income = app.get("annual_income", 1)
    foir = app.get("foir", app.get("emi_burden_ratio", 0))

    # If foir not pre-computed, estimate from emi_burden_ratio
    if foir == 0:
        existing_emis = app.get("existing_emis", 0)
        foir = (existing_emis * income * 0.03) / income

    if foir > cfg["max_foir"]:
        return False, {
            "rule":    "FOIR_EXCEEDS_LIMIT",
            "outcome": "HARD_REJECT",
            "message": f"Fixed Obligation to Income Ratio ({foir:.2f}) exceeds "
                       f"the maximum permitted FOIR of {cfg['max_foir']}. "
                       f"Existing obligations leave insufficient repayment capacity.",
            "value":   round(foir, 3),
            "limit":   cfg["max_foir"],
        }
    return True, {}


def _rule_credit_score_floor(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Hard credit score floor.
    Below 500, the applicant's credit history indicates systemic default
    behaviour that no model can safely lend through.
    """
    score = app.get("credit_score", 0)
    if score < cfg["min_credit_score"]:
        return False, {
            "rule":    "CREDIT_SCORE_BELOW_FLOOR",
            "outcome": "HARD_REJECT",
            "message": f"Credit score {score} is below the minimum required "
                       f"score of {cfg['min_credit_score']}. Please work to "
                       f"improve your credit history before reapplying.",
            "value":   score,
            "limit":   cfg["min_credit_score"],
        }
    return True, {}


def _rule_emi_default_history(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Lifetime EMI default count.
    5+ defaults over a loan history signals a pattern, not an incident.
    """
    defaults = app.get("emi_default_count", 0)
    if defaults > cfg["max_emi_defaults_ever"]:
        return False, {
            "rule":    "EXCESSIVE_EMI_DEFAULTS",
            "outcome": "HARD_REJECT",
            "message": f"{defaults} EMI defaults on record, exceeding the "
                       f"maximum permitted of {cfg['max_emi_defaults_ever']}. "
                       f"Credit history indicates persistent repayment difficulty.",
            "value":   defaults,
            "limit":   cfg["max_emi_defaults_ever"],
        }
    return True, {}


def _rule_recent_missed_emis(app: dict, cfg: dict) -> tuple[bool, dict]:
    """
    Recent missed EMIs (last 6 months).
    Recent distress is a stronger signal than historical defaults.
    Someone who defaulted 5 years ago but has been clean since is
    different from someone who missed 3 EMIs last quarter.
    """
    missed = app.get("missed_emi_last_6m", 0)
    if missed > cfg["max_missed_emi_last_6m"]:
        return False, {
            "rule":    "RECENT_MISSED_EMIS",
            "outcome": "HARD_REJECT",
            "message": f"{missed} EMIs missed in the last 6 months, exceeding "
                       f"the limit of {cfg['max_missed_emi_last_6m']}. "
                       f"Recent payment distress indicates current financial stress.",
            "value":   missed,
            "limit":   cfg["max_missed_emi_last_6m"],
        }
    return True, {}


# ── Rule registry ─────────────────────────────────────────────────────────────
# Rules are evaluated in this order. Earlier rules are cheaper to compute
# and more definitive — KYC and fraud checks before financial ratio checks.
# Order also determines which rejection reason appears first in the report.

RULES = [
    _rule_kyc_complete,
    _rule_fraud_flag,
    _rule_blacklist,
    _rule_bankruptcy_history,
    _rule_age_eligibility,
    _rule_minimum_income,
    _rule_loan_amount_bounds,
    _rule_credit_score_floor,
    _rule_foir,
    _rule_emi_default_history,
    _rule_recent_missed_emis,
]


# ── Engine ────────────────────────────────────────────────────────────────────

class RuleEngine:
    """
    Evaluates all rules against an applicant dict.
    Fails fast on first HARD_REJECT (no point checking FOIR if bankrupt).
    Collects all REFER triggers (KYC issues can stack).
    """

    def __init__(self, config: dict = RULE_CONFIG):
        self.config = config

    def evaluate(self, app: dict) -> RuleResult:
        result = RuleResult(
                applicant_id=app.get("applicant_id", "UNKNOWN"),
                outcome="PASS",
            )

        refer_details = []

        for rule_fn in RULES:
            passed, detail = rule_fn(app, self.config)

            if not passed:
                outcome = detail.get("outcome", "HARD_REJECT")

                if outcome == "REFER":
                    # Collect all REFER triggers before deciding
                    refer_details.append(detail)
                    result.triggered_rules.append(detail["rule"])
                    result.rule_details.append(detail)
                else:
                    # HARD_REJECT: fail fast, no further rule evaluation
                    result.triggered_rules.append(detail["rule"])
                    result.rule_details.append(detail)
                    result.outcome = "HARD_REJECT"
                    result.eligible_for_ml = False
                    return result

        # All HARD_REJECT rules passed — check if any REFERs accumulated
        if refer_details:
            result.outcome = "REFER"
            result.eligible_for_ml = False
        else:
            result.outcome = "PASS"
            result.eligible_for_ml = True

        return result

    def evaluate_batch(self, apps: list[dict]) -> list[RuleResult]:
        """Evaluate a list of applications. Used for batch processing."""
        return [self.evaluate(app) for app in apps]

    def summary_stats(self, results: list[RuleResult]) -> dict:
        """Aggregate statistics for monitoring and reporting."""
        total = len(results)
        outcomes = {"PASS": 0, "HARD_REJECT": 0, "REFER": 0}
        rule_counts: dict[str, int] = {}

        for r in results:
            outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
            for rule in r.triggered_rules:
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

        return {
            "total":           total,
            "outcomes":        outcomes,
            "pass_rate":       round(outcomes["PASS"] / total, 3),
            "reject_rate":     round(outcomes["HARD_REJECT"] / total, 3),
            "refer_rate":      round(outcomes["REFER"] / total, 3),
            "top_reject_rules": sorted(
                rule_counts.items(), key=lambda x: x[1], reverse=True
            )[:5],
        }


# ── Singleton for FastAPI startup ─────────────────────────────────────────────

_engine_instance: Optional[RuleEngine] = None

def get_engine() -> RuleEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = RuleEngine()
    return _engine_instance


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data.generate import generate_applicants

    print("Generating applicants...")
    df = generate_applicants(500)
    apps = df.to_dict(orient="records")

    engine = RuleEngine()
    results = engine.evaluate_batch(apps)
    stats = engine.summary_stats(results)

    print(f"\nRule engine summary (n={stats['total']:,})")
    print(f"  PASS:        {stats['outcomes']['PASS']:>4}  ({stats['pass_rate']:.1%})")
    print(f"  HARD_REJECT: {stats['outcomes']['HARD_REJECT']:>4}  ({stats['reject_rate']:.1%})")
    print(f"  REFER:       {stats['outcomes']['REFER']:>4}  ({stats['refer_rate']:.1%})")
    print(f"\nTop triggered rules:")
    for rule, count in stats["top_reject_rules"]:
        print(f"  {rule:<35} {count:>4}")

    # Show a sample rejection
    rejected = [r for r in results if r.outcome == "HARD_REJECT"]
    if rejected:
        sample = rejected[0]
        print(f"\nSample rejection ({sample.applicant_id}):")
        print(f"  Rules:   {sample.triggered_rules}")
        print(f"  Reason:  {sample.primary_rejection_reason()}")