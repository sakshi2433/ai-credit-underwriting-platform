# api/schemas.py
"""
Pydantic v2 request and response schemas for every API endpoint.

Why strict schemas matter in a credit system:
  Every field that enters the scoring pipeline is a potential attack surface.
  Pydantic validates types, ranges, and formats before any business logic runs.
  A loan_amount of -500000 or a credit_score of 9999 should never reach
  the model — the schema rejects it at the boundary.

  Schemas also serve as living documentation: a new engineer can read
  ApplicantRequest and know exactly what the API expects without reading
  the model code.

Schema design principles used here:
  - Strict field-level validation with ge/le/pattern constraints
  - Computed fields for derived values (loan_to_income, foir)
  - Separate request and response schemas — never return internal fields
  - Nested schemas for complex sub-objects (SHAP contributions, audit entries)
  - Example values on every field for automatic OpenAPI docs
"""

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional
from datetime import datetime
from enum import Enum


# ── Enums ─────────────────────────────────────────────────────────────────────
# Using enums instead of plain strings constrains the valid input space
# and makes OpenAPI docs show a dropdown instead of a free-text box.

class Gender(str, Enum):
    M     = "M"
    F     = "F"
    OTHER = "Other"

class Region(str, Enum):
    METRO = "Metro"
    TIER1 = "Tier1"
    TIER2 = "Tier2"
    RURAL = "Rural"

class EmploymentType(str, Enum):
    SALARIED      = "Salaried"
    SELF_EMPLOYED = "Self-employed"
    BUSINESS      = "Business"
    FREELANCE     = "Freelance"

class EmployerType(str, Enum):
    PSU     = "PSU"
    PRIVATE = "Private"
    MNC     = "MNC"
    NA      = "NA"

class LoanPurpose(str, Enum):
    HOME      = "Home"
    VEHICLE   = "Vehicle"
    EDUCATION = "Education"
    PERSONAL  = "Personal"
    BUSINESS  = "Business"

class RiskBand(str, Enum):
    LOW       = "LOW"
    MEDIUM    = "MEDIUM"
    HIGH      = "HIGH"
    VERY_HIGH = "VERY_HIGH"

class Decision(str, Enum):
    APPROVED      = "APPROVED"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    DECLINED      = "DECLINED"

class RuleOutcome(str, Enum):
    PASS        = "PASS"
    HARD_REJECT = "HARD_REJECT"
    REFER       = "REFER"

class ReviewDecision(str, Enum):
    APPROVED = "APPROVED"
    DECLINED = "DECLINED"

class ConfidenceLabel(str, Enum):
    HIGH   = "HIGH"
    MEDIUM = "MEDIUM"
    LOW    = "LOW"


# ── Request schemas ───────────────────────────────────────────────────────────

class ApplicantRequest(BaseModel):
    """
    Full application submitted via POST /apply.
    All financial fields validated against realistic bounds.
    """
    applicant_id:           str             = Field(..., min_length=3, max_length=20,
                                                    pattern=r"^APP\d{6}$",
                                                    examples=["APP001234"])
    name:                   str             = Field(..., min_length=2, max_length=100,
                                                    examples=["Priya Sharma"])

    # Demographics
    age:                    int             = Field(..., ge=21, le=65,           examples=[34])
    gender:                 Gender          = Field(...,                          examples=["F"])
    region:                 Region          = Field(...,                          examples=["Metro"])
    employment_type:        EmploymentType  = Field(...,                          examples=["Salaried"])
    employer_type:          EmployerType    = Field(EmployerType.NA,              examples=["MNC"])
    loan_purpose:           LoanPurpose     = Field(...,                          examples=["Home"])

    # Financial
    annual_income:          int             = Field(..., ge=120_000, le=50_000_000,
                                                    examples=[900_000])
    loan_amount_requested:  int             = Field(..., ge=10_000, le=50_000_000,
                                                    examples=[2_000_000])
    existing_emis:          int             = Field(0, ge=0, le=10,              examples=[1])
    savings_balance:        int             = Field(0, ge=0,                     examples=[250_000])

    # Credit behavior
    credit_score:           int             = Field(..., ge=300, le=900,         examples=[720])
    credit_utilization:     float           = Field(0.3, ge=0.0, le=1.0,        examples=[0.32])
    upi_txn_freq_monthly:   int             = Field(30, ge=0, le=500,            examples=[52])
    bill_payment_score:     float           = Field(75.0, ge=0.0, le=100.0,     examples=[82.5])
    monthly_spend_ratio:    float           = Field(0.5, ge=0.0, le=2.0,        examples=[0.45])
    emi_history_months:     int             = Field(0, ge=0, le=360,             examples=[24])
    emi_default_count:      int             = Field(0, ge=0, le=50,              examples=[0])
    missed_emi_last_6m:     int             = Field(0, ge=0, le=6,              examples=[0])
    num_prev_loans:         int             = Field(0, ge=0, le=20,              examples=[2])
    debt_to_income_ratio:   float           = Field(0.2, ge=0.0, le=10.0,       examples=[0.25])

    # Stability
    years_employed:         float           = Field(0.0, ge=0.0, le=50.0,       examples=[5.5])
    salary_stability:       float           = Field(0.8, ge=0.0, le=1.0,        examples=[0.95])
    num_dependents:         int             = Field(0, ge=0, le=15,              examples=[2])
    has_property:           int             = Field(0, ge=0, le=1,               examples=[1])
    bankruptcy_history:     int             = Field(0, ge=0, le=1,               examples=[0])

    # Fraud flag — set by upstream fraud detection system, not the applicant
    fraud_flag:             bool            = Field(False,                        examples=[False])

    @field_validator("applicant_id")
    @classmethod
    def applicant_id_uppercase(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def validate_loan_viability(self) -> "ApplicantRequest":
        """
        Cross-field validation: loan amount should not exceed 10x income.
        This is a soft sanity check — the rule engine does the hard check.
        We catch obviously erroneous inputs here before they waste compute.
        """
        max_ratio = 10.0
        ratio = self.loan_amount_requested / max(self.annual_income, 1)
        if ratio > max_ratio:
            raise ValueError(
                f"Loan-to-income ratio {ratio:.1f}x exceeds maximum "
                f"allowed value of {max_ratio}x. "
                f"Check loan_amount_requested and annual_income."
            )
        return self

    def to_rule_engine_dict(self) -> dict:
        """Convert to dict format expected by the rule engine."""
        d = self.model_dump()
        # Compute FOIR for rule engine
        d["foir"] = (
            self.existing_emis * self.annual_income * 0.03
        ) / max(self.annual_income, 1)
        d["loan_to_income_ratio"] = (
            self.loan_amount_requested / max(self.annual_income, 1)
        )
        return d


# ── Sub-schemas ───────────────────────────────────────────────────────────────

class SHAPContribution(BaseModel):
    feature:        str
    label:          str
    shap_value:     float
    feature_value:  float
    direction:      str     # "risk_factor" | "protective_factor" | "neutral"


class ConfidenceScore(BaseModel):
    score:  float           # 0-100
    label:  ConfidenceLabel
    note:   str


class CreditOutputs(BaseModel):
    risk_score:              float   # 0-100, higher = safer
    risk_band:               RiskBand
    decision:                Decision
    recommended_loan_amount: int
    suggested_interest_rate: float


class RuleDetail(BaseModel):
    rule:    str
    outcome: str
    message: str
    value:   Optional[float | str | bool] = None
    limit:   Optional[float | int] = None


# ── Response schemas ──────────────────────────────────────────────────────────

class RuleEngineResponse(BaseModel):
    """
    Result of the pre-ML rule check.
    Returned immediately on HARD_REJECT — ML never runs.
    """
    applicant_id:     str
    outcome:          RuleOutcome
    eligible_for_ml:  bool
    triggered_rules:  list[str]
    rule_details:     list[RuleDetail]
    timestamp:        datetime
    primary_reason:   Optional[str] = None


class ScoreResponse(BaseModel):
    """
    Full scoring result returned by POST /score.
    Contains the rule check result, ML outputs, and full explanation.
    """
    applicant_id:           str
    timestamp:              datetime
    model_version:          str

    # Rule engine
    rule_outcome:           RuleOutcome
    rule_details:           list[RuleDetail] = []

    # ML outputs (None if rule engine rejected)
    default_probability:    Optional[float]     = None
    risk_score:             Optional[float]     = None
    risk_band:              Optional[RiskBand]  = None
    decision:               Optional[Decision]  = None
    recommended_loan_amount: Optional[int]      = None
    suggested_interest_rate: Optional[float]    = None

    # Explainability (None if rule engine rejected)
    confidence:             Optional[ConfidenceScore]       = None
    summary:                Optional[str]                   = None
    top_risk_factors:       list[str]                       = []
    top_protective_factors: list[str]                       = []
    shap_contributions:     list[SHAPContribution]          = []


class ApplicationStatusResponse(BaseModel):
    """Returned by GET /application/{applicant_id}."""
    applicant_id:   str
    submitted_at:   datetime
    decision:       Optional[str]   = None
    risk_band:      Optional[str]   = None
    status:         str             # PENDING | SCORED | IN_REVIEW | CLOSED
    last_updated:   datetime


class ExplanationResponse(BaseModel):
    """Returned by GET /explanation/{applicant_id}."""
    applicant_id:           str
    timestamp:              datetime
    model_version:          str
    decision:               str
    default_probability:    float
    risk_score:             float
    confidence:             ConfidenceScore
    summary:                str
    top_risk_factors:       list[str]
    top_protective_factors: list[str]
    shap_contributions:     list[SHAPContribution]
    shap_chart_url:         Optional[str] = None


class ManualReviewRequest(BaseModel):
    """
    Submitted by a loan officer via POST /manual-review.
    Officer must provide a decision AND a written rationale.
    The rationale is stored in the audit log — regulators can request it.
    """
    applicant_id:   str             = Field(..., examples=["APP001234"])
    decision:       ReviewDecision  = Field(..., examples=["APPROVED"])
    comment:        str             = Field(
                                        ...,
                                        min_length=20,
                                        max_length=2000,
                                        examples=[
                                            "Applicant has 8 years stable employment "
                                            "at PSU. Credit score dip due to medical "
                                            "emergency in 2022, now resolved. "
                                            "Approving with reduced loan amount."
                                        ])
    override_amount: Optional[int]  = Field(None, ge=10_000, examples=[1_500_000])
    override_rate:   Optional[float]= Field(None, ge=6.0, le=36.0, examples=[12.5])

    @field_validator("comment")
    @classmethod
    def comment_must_be_substantive(cls, v: str) -> str:
        """
        Prevent one-word overrides like "looks fine" or "approved".
        Officers must write a real rationale — this is an audit requirement.
        """
        word_count = len(v.strip().split())
        if word_count < 8:
            raise ValueError(
                f"Override comment must contain at least 8 words "
                f"({word_count} provided). Provide a substantive rationale."
            )
        return v.strip()


class ManualReviewResponse(BaseModel):
    review_id:      str
    applicant_id:   str
    officer_id:     str
    decision:       str
    comment:        str
    override_amount: Optional[int]
    override_rate:   Optional[float]
    timestamp:      datetime
    audit_logged:   bool = True


class AuditRecord(BaseModel):
    """Single entry in the audit log. Returned by GET /audit/{applicant_id}."""
    record_id:          str
    applicant_id:       str
    timestamp:          datetime
    event_type:         str     # RULE_CHECK | ML_SCORE | MANUAL_REVIEW | STATUS_CHANGE
    actor_id:           str     # user_id of who triggered the event
    actor_role:         str
    decision:           Optional[str]   = None
    default_probability: Optional[float] = None
    risk_band:          Optional[str]   = None
    summary:            Optional[str]   = None
    rule_triggered:     Optional[str]   = None
    model_version:      Optional[str]   = None


class AuditLogResponse(BaseModel):
    """Returned by GET /audit/{applicant_id}."""
    applicant_id:   str
    total_events:   int
    records:        list[AuditRecord]


class MetricsResponse(BaseModel):
    """Returned by GET /metrics. Used by risk analysts and the dashboard."""
    period_start:           datetime
    period_end:             datetime
    total_applications:     int
    rule_rejection_rate:    float
    refer_rate:             float
    ml_approval_rate:       float
    ml_manual_review_rate:  float
    ml_decline_rate:        float
    avg_default_probability: float
    avg_risk_score:         float
    model_version:          str
    avg_response_ms:        float


class HealthResponse(BaseModel):
    status:         str
    model_loaded:   bool
    db_connected:   bool
    timestamp:      datetime
    model_version:  Optional[str] = None


class ErrorResponse(BaseModel):
    """
    Consistent error format across all endpoints.
    Never return raw Python exceptions to the client — they leak internals.
    """
    error:      str
    detail:     str
    timestamp:  datetime
    request_id: Optional[str] = None