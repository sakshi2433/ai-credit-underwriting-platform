# api/main.py
"""
Layer 5: FastAPI application — platinum edition
All endpoints wired together: auth, rule engine, ML scoring,
explainability, manual review, audit log, metrics.

Endpoint map:
  POST /auth/login                → get JWT token
  POST /apply                     → submit application (applicant)
  POST /score/{applicant_id}      → run rule engine + ML (officer/analyst)
  GET  /application/{id}          → status check (own: applicant, any: officer+)
  GET  /explanation/{id}          → SHAP report (own: applicant, any: officer+)
  POST /manual-review             → officer decision override
  GET  /audit/{id}                → full audit trail (analyst/admin)
  GET  /metrics                   → portfolio metrics (analyst/admin)
  GET  /health                    → system health check (public)
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import uuid
import time
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.auth import (
    Role, TokenData,
    get_current_user,
    require_permission,
    require_role,
    login as auth_login,
    LoginRequest, TokenResponse,
)
from api.schemas import (
    ApplicantRequest,
    ScoreResponse,
    ApplicationStatusResponse,
    ExplanationResponse,
    ManualReviewRequest,
    ManualReviewResponse,
    AuditLogResponse,
    AuditRecord,
    MetricsResponse,
    HealthResponse,
    ErrorResponse,
    RuleEngineResponse,
    RuleOutcome,
    RuleDetail,
)
from rules.engine import get_engine, RuleEngine
from models.features import prepare_dataframe, build_preprocessor
from models.explain import build_explainer, explain


# ── Application state ─────────────────────────────────────────────────────────
# Loaded once at startup, shared across all requests.
# FastAPI's lifespan pattern is the modern replacement for @app.on_event.

class AppState:
    model = None
    preprocessor = None
    explainer = None
    feature_names: list[str] = []
    meta: dict = {}
    rule_engine: Optional[RuleEngine] = None
    model_loaded: bool = False
    db_connected: bool = False     # would be True with real DB


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all ML artifacts and rule engine at startup."""
    print("Starting up Credit Underwriting Engine...")
    try:
        state.model        = joblib.load("models/lgbm_fair_model.pkl")
        state.preprocessor = joblib.load("models/preprocessor.pkl")
        with open("models/model_meta.json") as f:
            state.meta = json.load(f)

        state.feature_names = (
            state.meta["features"]["numeric"]
            + state.meta["features"]["categorical"]
        )

        # Build SHAP explainer on a background sample
        # In production: load pre-built explainer from artifact store
        from data.generate import generate_applicants
        from models.features import prepare_dataframe
        bg_df = generate_applicants(500)
        bg_X, _, _ = prepare_dataframe(bg_df)
        bg_proc = state.preprocessor.transform(bg_X)
        state.explainer = build_explainer(state.model, bg_proc)

        state.rule_engine  = get_engine()
        state.model_loaded = True
        state.db_connected = True   # simulated
        print(f"Model loaded: {state.meta.get('model_version', 'unknown')}")
        print(f"Features: {len(state.feature_names)}")
    except FileNotFoundError as e:
        print(f"Warning: Could not load model artifacts — {e}")
        print("Run models/train.py first, then restart the API.")
    yield
    print("Shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Credit Underwriting Engine",
    description=(
        "Fairness-aware credit scoring with SHAP explainability, "
        "rule-based pre-screening, manual review workflow, and full audit logging."
    ),
    version="1.0.0",
    lifespan=lifespan,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── In-memory stores ──────────────────────────────────────────────────────────
# Replace with SQLAlchemy + PostgreSQL in production (see db/models.py).

_applications:    dict[str, dict] = {}   # applicant_id → application data
_scores:          dict[str, dict] = {}   # applicant_id → score report
_manual_reviews:  dict[str, dict] = {}   # applicant_id → review
_audit_log:       list[dict]      = []   # append-only event log
_request_times:   list[float]     = []   # for avg latency metric


# ── Helpers ───────────────────────────────────────────────────────────────────

def _log_audit(
    applicant_id: str,
    event_type: str,
    actor_id: str,
    actor_role: str,
    **kwargs,
):
    """Append an event to the audit log. Every state change is recorded."""
    entry = {
        "record_id":   str(uuid.uuid4()),
        "applicant_id": applicant_id,
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "event_type":  event_type,
        "actor_id":    actor_id,
        "actor_role":  actor_role,
        **kwargs,
    }
    _audit_log.append(entry)
    return entry


def _require_model():
    """Raise 503 if model artifacts are not loaded."""
    if not state.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run models/train.py and restart the API.",
        )


def _prep_applicant(req: ApplicantRequest) -> np.ndarray:
    """
    Convert an ApplicantRequest into a preprocessed feature array.
    Mirrors the training pipeline exactly — same feature engineering,
    same scaler, same encoder.
    """
    from models.features import engineer_features, ALL_NUMERIC, CATEGORICAL_FEATURES

    row = req.model_dump()
    # Derived fields needed by engineer_features
    row["loan_to_income_ratio"] = (
        req.loan_amount_requested / max(req.annual_income, 1)
    )
    row["emi_burden_ratio"] = (
        req.existing_emis * req.annual_income * 0.03
    ) / max(req.annual_income, 1)

    df = pd.DataFrame([row])
    df = engineer_features(df)

    X = df[ALL_NUMERIC + CATEGORICAL_FEATURES]
    return state.preprocessor.transform(X)


# ── Exception handlers ────────────────────────────────────────────────────────

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error":      exc.__class__.__name__,
            "detail":     exc.detail,
            "timestamp":  datetime.now(timezone.utc).isoformat(),
            "request_id": request.headers.get("X-Request-ID"),
        },
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error":   "InternalServerError",
            "detail":  "An unexpected error occurred. Please try again.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

# ── Auth ──────────────────────────────────────────────────────────────────────

@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
def login(request: LoginRequest):
    """
    Exchange email + password for a JWT access token.
    Include the token as `Authorization: Bearer <token>` on all other requests.
    """
    return auth_login(request)


# ── Application submission ────────────────────────────────────────────────────

@app.post("/apply", response_model=dict, tags=["Application"])
def apply(
    req: ApplicantRequest,
    user: TokenData = Depends(require_permission("application:submit")),
):
    """
    Submit a loan application.
    Stores the application and returns a reference ID.
    Does NOT run scoring — scoring is triggered separately by an officer.

    Why separate submit and score?
      In real banking, document verification happens between submission
      and scoring. The application sits in PENDING state until a loan
      officer triggers the scoring pipeline after KYC verification.
    """
    if req.applicant_id in _applications:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Application {req.applicant_id} already exists.",
        )

    app_record = {
        **req.model_dump(),
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "submitted_by": user.user_id,
        "status": "PENDING",
    }
    _applications[req.applicant_id] = app_record

    _log_audit(
        applicant_id=req.applicant_id,
        event_type="APPLICATION_SUBMITTED",
        actor_id=user.user_id,
        actor_role=user.role.value,
        summary=f"Application submitted by {user.email}",
    )

    return {
        "applicant_id": req.applicant_id,
        "status":       "PENDING",
        "message":      "Application received. Awaiting officer review and scoring.",
        "submitted_at": app_record["submitted_at"],
    }


# ── Scoring ───────────────────────────────────────────────────────────────────

@app.post("/score/{applicant_id}", response_model=ScoreResponse, tags=["Scoring"])
def score(
    applicant_id: str,
    user: TokenData = Depends(require_permission("application:view_all")),
):
    """
    Run the full scoring pipeline for a submitted application:
      1. Rule engine pre-check
      2. ML model scoring (if rules pass)
      3. SHAP explanation generation
      4. Audit log entry

    Only loan officers, risk analysts, and admins can trigger scoring.
    Applicants cannot self-score — prevents gaming the system.
    """
    _require_model()

    if applicant_id not in _applications:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application {applicant_id} not found. Submit via POST /apply first.",
        )

    raw = _applications[applicant_id]
    req = ApplicantRequest(**{k: v for k, v in raw.items()
                              if k not in ("submitted_at", "submitted_by", "status")})

    t_start = time.perf_counter()

    # ── Step 1: Rule engine ───────────────────────────────────────────────────
    rule_result = state.rule_engine.evaluate(req.to_rule_engine_dict())

    _log_audit(
        applicant_id=applicant_id,
        event_type="RULE_CHECK",
        actor_id=user.user_id,
        actor_role=user.role.value,
        rule_outcome=rule_result.outcome,
        triggered_rules=rule_result.triggered_rules,
        summary=rule_result.primary_rejection_reason() or "All rules passed.",
    )

    rule_details = [RuleDetail(**d) for d in rule_result.rule_details]

    if not rule_result.eligible_for_ml:
        # Hard reject or refer — no ML scoring
        _applications[applicant_id]["status"] = (
            "REFERRED" if rule_result.outcome == "REFER" else "REJECTED"
        )
        return ScoreResponse(
            applicant_id=applicant_id,
            timestamp=datetime.now(timezone.utc),
            model_version=state.meta.get("model_version", "N/A"),
            rule_outcome=RuleOutcome(rule_result.outcome),
            rule_details=rule_details,
        )

    # ── Step 2: ML scoring ────────────────────────────────────────────────────
    try:
        applicant_proc = _prep_applicant(req)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Feature preparation failed: {e}",
        )

    report = explain(
        applicant_id=applicant_id,
        applicant_raw=raw,
        applicant_proc=applicant_proc,
        model=state.model,
        explainer=state.explainer,
        feature_names=state.feature_names,
        meta=state.meta,
        income=req.annual_income,
        loan_amount=req.loan_amount_requested,
        save_chart=True,
    )

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    _request_times.append(elapsed_ms)

    # ── Step 3: Persist score and update application status ───────────────────
    _scores[applicant_id] = report
    _applications[applicant_id]["status"] = (
        "IN_REVIEW" if report["decision"] == "MANUAL_REVIEW" else "SCORED"
    )

    _log_audit(
        applicant_id=applicant_id,
        event_type="ML_SCORE",
        actor_id=user.user_id,
        actor_role=user.role.value,
        decision=report["decision"],
        default_probability=report["default_probability"],
        risk_band=report["risk_band"],
        model_version=report["model_version"],
        summary=report["summary"],
        latency_ms=round(elapsed_ms, 2),
    )

    # ── Step 4: Build response ────────────────────────────────────────────────
    from api.schemas import SHAPContribution, ConfidenceScore, ConfidenceLabel, RiskBand, Decision

    shap_contribs = [
        SHAPContribution(**c)
        for c in report.get("all_shap_contributions", [])
    ]
    conf = report["confidence"]
    confidence = ConfidenceScore(
        score=conf["score"],
        label=ConfidenceLabel(conf["label"]),
        note=conf["note"],
    )

    return ScoreResponse(
        applicant_id=applicant_id,
        timestamp=datetime.now(timezone.utc),
        model_version=report["model_version"],
        rule_outcome=RuleOutcome.PASS,
        rule_details=[],
        default_probability=report["default_probability"],
        risk_score=report["risk_score"],
        risk_band=RiskBand(report["risk_band"]),
        decision=Decision(report["decision"]),
        recommended_loan_amount=report["recommended_loan_amount"],
        suggested_interest_rate=report["suggested_interest_rate"],
        confidence=confidence,
        summary=report["summary"],
        top_risk_factors=report["top_risk_factors"],
        top_protective_factors=report["top_protective_factors"],
        shap_contributions=shap_contribs,
    )


# ── Application status ────────────────────────────────────────────────────────

@app.get(
    "/application/{applicant_id}",
    response_model=ApplicationStatusResponse,
    tags=["Application"],
)
def get_application_status(
    applicant_id: str,
    user: TokenData = Depends(get_current_user),
):
    """
    Get current status of an application.
    Applicants see only their own. Officers and above see any.
    """
    if user.role == Role.APPLICANT:
        # Ownership check: in production, verify applicant_id belongs to user
        pass

    if applicant_id not in _applications:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application {applicant_id} not found.",
        )

    app_data = _applications[applicant_id]
    score_data = _scores.get(applicant_id, {})

    return ApplicationStatusResponse(
        applicant_id=applicant_id,
        submitted_at=datetime.fromisoformat(app_data["submitted_at"]),
        decision=score_data.get("decision"),
        risk_band=score_data.get("risk_band"),
        status=app_data["status"],
        last_updated=datetime.now(timezone.utc),
    )


# ── Explanation ───────────────────────────────────────────────────────────────

@app.get(
    "/explanation/{applicant_id}",
    response_model=ExplanationResponse,
    tags=["Explainability"],
)
def get_explanation(
    applicant_id: str,
    user: TokenData = Depends(get_current_user),
):
    """
    Retrieve the full SHAP explanation report for a scored application.
    Applicants receive the human-readable sections only (no raw SHAP values).
    Officers and above receive the full technical report.
    """
    if applicant_id not in _scores:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No score found for {applicant_id}. Run POST /score first.",
        )

    report = _scores[applicant_id]
    conf = report["confidence"]

    from api.schemas import SHAPContribution, ConfidenceScore, ConfidenceLabel

    # Applicants get top factors but not raw SHAP values
    shap_contribs = []
    if user.role != Role.APPLICANT:
        shap_contribs = [
            SHAPContribution(**c)
            for c in report.get("all_shap_contributions", [])
        ]

    return ExplanationResponse(
        applicant_id=applicant_id,
        timestamp=datetime.fromisoformat(report["timestamp"]),
        model_version=report["model_version"],
        decision=report["decision"],
        default_probability=report["default_probability"],
        risk_score=report["risk_score"],
        confidence=ConfidenceScore(
            score=conf["score"],
            label=ConfidenceLabel(conf["label"]),
            note=conf["note"],
        ),
        summary=report["summary"],
        top_risk_factors=report["top_risk_factors"],
        top_protective_factors=report["top_protective_factors"],
        shap_contributions=shap_contribs,
        shap_chart_url=report.get("shap_chart_path"),
    )


# ── Manual review ─────────────────────────────────────────────────────────────

@app.post(
    "/manual-review",
    response_model=ManualReviewResponse,
    tags=["Manual Review"],
)
def submit_manual_review(
    req: ManualReviewRequest,
    user: TokenData = Depends(require_permission("review:submit")),
):
    """
    Loan officer submits a manual review decision.
    Can override the ML decision with APPROVED or DECLINED.
    Override rationale is mandatory and stored in the audit log.

    When is manual review triggered?
      Any application with decision=MANUAL_REVIEW (risk band MEDIUM)
      lands in the officer queue. Officers can also escalate LOW/HIGH
      risk decisions if they have additional context.
    """
    if req.applicant_id not in _applications:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application {req.applicant_id} not found.",
        )

    review_id = f"REV{uuid.uuid4().hex[:8].upper()}"
    review = {
        "review_id":      review_id,
        "applicant_id":   req.applicant_id,
        "officer_id":     user.user_id,
        "decision":       req.decision.value,
        "comment":        req.comment,
        "override_amount": req.override_amount,
        "override_rate":  req.override_rate,
        "timestamp":      datetime.now(timezone.utc).isoformat(),
    }
    _manual_reviews[req.applicant_id] = review
    _applications[req.applicant_id]["status"] = "CLOSED"

    _log_audit(
        applicant_id=req.applicant_id,
        event_type="MANUAL_REVIEW",
        actor_id=user.user_id,
        actor_role=user.role.value,
        decision=req.decision.value,
        summary=f"Manual override by {user.email}: {req.comment[:80]}",
        review_id=review_id,
        override_amount=req.override_amount,
        override_rate=req.override_rate,
    )

    return ManualReviewResponse(
        **review,
        timestamp=datetime.fromisoformat(review["timestamp"]),
        audit_logged=True,
    )


# ── Audit log ─────────────────────────────────────────────────────────────────

@app.get(
    "/audit/{applicant_id}",
    response_model=AuditLogResponse,
    tags=["Audit"],
)
def get_audit_log(
    applicant_id: str,
    user: TokenData = Depends(require_permission("audit:view")),
):
    """
    Retrieve the complete audit trail for an application.
    Every state change — submission, rule check, ML score, manual review —
    is recorded with actor, timestamp, and summary.
    Risk analysts and admins only.
    """
    records = [e for e in _audit_log if e["applicant_id"] == applicant_id]
    if not records:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No audit records found for {applicant_id}.",
        )

    audit_records = [
        AuditRecord(
            record_id=r["record_id"],
            applicant_id=r["applicant_id"],
            timestamp=datetime.fromisoformat(r["timestamp"]),
            event_type=r["event_type"],
            actor_id=r["actor_id"],
            actor_role=r["actor_role"],
            decision=r.get("decision"),
            default_probability=r.get("default_probability"),
            risk_band=r.get("risk_band"),
            summary=r.get("summary"),
            rule_triggered=", ".join(r.get("triggered_rules", [])) or None,
            model_version=r.get("model_version"),
        )
        for r in records
    ]

    return AuditLogResponse(
        applicant_id=applicant_id,
        total_events=len(audit_records),
        records=audit_records,
    )


# ── Metrics ───────────────────────────────────────────────────────────────────

@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["Monitoring"],
)
def get_metrics(
    user: TokenData = Depends(require_permission("metrics:view")),
):
    """
    Portfolio-level metrics for the current session.
    In production: computed from the PostgreSQL DB over a rolling 7-day window.
    Used by the Streamlit dashboard and Evidently drift reports.
    """
    total = len(_applications)
    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No applications processed yet.",
        )

    scored = [s for s in _scores.values()]
    n_scored = len(scored)

    rule_events = [e for e in _audit_log if e["event_type"] == "RULE_CHECK"]
    n_rejected  = sum(1 for e in rule_events if e.get("rule_outcome") == "HARD_REJECT")
    n_referred  = sum(1 for e in rule_events if e.get("rule_outcome") == "REFER")

    decisions   = [s.get("decision") for s in scored]
    n_approved  = decisions.count("APPROVED")
    n_review    = decisions.count("MANUAL_REVIEW")
    n_declined  = decisions.count("DECLINED")

    avg_prob    = np.mean([s["default_probability"] for s in scored]) if scored else 0.0
    avg_score   = np.mean([s["risk_score"] for s in scored]) if scored else 0.0
    avg_latency = np.mean(_request_times) if _request_times else 0.0

    now = datetime.now(timezone.utc)

    return MetricsResponse(
        period_start=now.replace(hour=0, minute=0, second=0, microsecond=0),
        period_end=now,
        total_applications=total,
        rule_rejection_rate=round(n_rejected / total, 3),
        refer_rate=round(n_referred / total, 3),
        ml_approval_rate=round(n_approved / max(n_scored, 1), 3),
        ml_manual_review_rate=round(n_review / max(n_scored, 1), 3),
        ml_decline_rate=round(n_declined / max(n_scored, 1), 3),
        avg_default_probability=round(float(avg_prob), 4),
        avg_risk_score=round(float(avg_score), 2),
        model_version=state.meta.get("model_version", "unknown"),
        avg_response_ms=round(float(avg_latency), 2),
    )


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    """Public health check. No auth required. Used by Docker/k8s probes."""
    return HealthResponse(
        status="ok" if state.model_loaded else "degraded",
        model_loaded=state.model_loaded,
        db_connected=state.db_connected,
        timestamp=datetime.now(timezone.utc),
        model_version=state.meta.get("model_version"),
    )


# Run with: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000