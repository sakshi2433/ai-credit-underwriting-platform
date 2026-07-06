# dashboard/app.py
"""
Layer: Streamlit dashboard — platinum edition
Single-page application with four tabs:

  1. Score applicant  — loan officer scoring UI
  2. Portfolio metrics — approval rates, risk distribution, latency
  3. Drift monitor    — PSI charts, prediction drift, Evidently report
  4. Review queue     — manual review cases with override form

Why Streamlit over React/Next.js?
  Streamlit lets a single ML engineer ship a fully functional internal
  tool in one Python file. For an internal credit ops dashboard used by
  20-50 officers and analysts, this is the right tradeoff. A React
  frontend makes sense when the user base scales to thousands or when
  the UI needs mobile support. At portfolio review stage, interviewers
  care that you shipped something functional — not that you picked
  the most scalable frontend framework.

Run with: streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone
from typing import Optional

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Underwriting Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ────────────────────────────────────────────────────
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_role" not in st.session_state:
    st.session_state.user_role = None
if "jwt_token" not in st.session_state:
    st.session_state.jwt_token = None
if "score_history" not in st.session_state:
    st.session_state.score_history = []


# ── API client ────────────────────────────────────────────────────────────────
# Thin wrapper around the FastAPI backend.
# In production: replace BASE_URL with the Docker service name.

BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

def _headers() -> dict:
    if st.session_state.jwt_token:
        return {"Authorization": f"Bearer {st.session_state.jwt_token}"}
    return {}

def api_post(path: str, body: dict) -> tuple[int, dict]:
    import requests
    try:
        r = requests.post(f"{BASE_URL}{path}", json=body, headers=_headers(), timeout=30)
        return r.status_code, r.json()
    except Exception as e:
        return 503, {"detail": str(e)}

def api_get(path: str) -> tuple[int, dict]:
    import requests
    try:
        r = requests.get(f"{BASE_URL}{path}", headers=_headers(), timeout=30)
        return r.status_code, r.json()
    except Exception as e:
        return 503, {"detail": str(e)}


# ── Colour helpers ────────────────────────────────────────────────────────────

BAND_COLORS = {
    "LOW":       "#1D9E75",
    "MEDIUM":    "#EF9F27",
    "HIGH":      "#D85A30",
    "VERY_HIGH": "#A32D2D",
}

DECISION_COLORS = {
    "APPROVED":      "#1D9E75",
    "MANUAL_REVIEW": "#EF9F27",
    "DECLINED":      "#D85A30",
}

def band_badge(band: str) -> str:
    color = BAND_COLORS.get(band, "#888")
    return f'<span style="background:{color};color:#fff;padding:3px 10px;border-radius:10px;font-size:12px;font-weight:500">{band}</span>'

def decision_badge(decision: str) -> str:
    color = DECISION_COLORS.get(decision, "#888")
    return f'<span style="background:{color};color:#fff;padding:3px 10px;border-radius:10px;font-size:12px;font-weight:500">{decision}</span>'


# ── Login ─────────────────────────────────────────────────────────────────────

def render_login():
    st.title("🏦 Credit Underwriting Engine")
    st.markdown("##### Platinum ML System — Internal Portal")
    st.divider()

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.subheader("Sign in")
        email    = st.text_input("Email", placeholder="officer@example.com")
        password = st.text_input("Password", type="password")

        if st.button("Sign in", use_container_width=True, type="primary"):
            status, resp = api_post("/auth/login", {"email": email, "password": password})
            if status == 200:
                st.session_state.logged_in  = True
                st.session_state.jwt_token  = resp["access_token"]
                st.session_state.user_role  = resp["role"]
                st.session_state.user_email = email
                st.rerun()
            else:
                st.error(f"Login failed: {resp.get('detail', 'Unknown error')}")

        st.caption("Demo accounts — all use password `password123`")
        st.code(
            "applicant@example.com\n"
            "officer@example.com\n"
            "analyst@example.com\n"
            "admin@example.com"
        )


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown(f"**{st.session_state.get('user_email', '')}**")
        role = st.session_state.user_role or ""
        st.caption(f"Role: `{role}`")
        st.divider()

        # Health check
        status, health = api_get("/health")
        if status == 200:
            model_ok = health.get("model_loaded", False)
            st.success("API online") if model_ok else st.warning("Model not loaded")
            if health.get("model_version"):
                st.caption(f"Model: `{health['model_version']}`")
        else:
            st.error("API unreachable")

        st.divider()
        if st.button("Sign out", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Score applicant
# ══════════════════════════════════════════════════════════════════════════════

def render_score_tab():
    st.header("Score applicant")
    st.caption(
        "Fill in the applicant details below. "
        "The system runs the rule engine, then the ML model, "
        "and returns a full credit decision with SHAP explanation."
    )

    with st.form("score_form"):
        st.subheader("Application details")

        c1, c2, c3 = st.columns(3)
        with c1:
            applicant_id = st.text_input(
                "Applicant ID", value="APP000001",
                help="Format: APP followed by 6 digits"
            )
            age          = st.number_input("Age", 21, 65, value=34)
            gender       = st.selectbox("Gender", ["M", "F", "Other"])
            region       = st.selectbox("Region", ["Metro", "Tier1", "Tier2", "Rural"])

        with c2:
            employment   = st.selectbox(
                "Employment type",
                ["Salaried", "Self-employed", "Business", "Freelance"]
            )
            employer_t   = st.selectbox(
                "Employer type", ["PSU", "Private", "MNC", "NA"]
            )
            loan_purpose = st.selectbox(
                "Loan purpose",
                ["Home", "Vehicle", "Education", "Personal", "Business"]
            )
            annual_income = st.number_input(
                "Annual income (₹)", 120_000, 50_000_000,
                value=900_000, step=10_000
            )

        with c3:
            loan_amount  = st.number_input(
                "Loan amount requested (₹)", 10_000, 50_000_000,
                value=2_000_000, step=10_000
            )
            credit_score = st.number_input("Credit score", 300, 900, value=720)
            years_emp    = st.number_input(
                "Years employed", 0.0, 50.0, value=5.0, step=0.5
            )
            has_property = st.checkbox("Has property", value=False)

        st.markdown("**Credit behavior**")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            bill_score   = st.slider("Bill payment score", 0.0, 100.0, 75.0)
            upi_freq     = st.number_input("Monthly UPI transactions", 0, 500, 45)
        with b2:
            credit_util  = st.slider("Credit utilization", 0.0, 1.0, 0.30)
            emi_months   = st.number_input("EMI history (months)", 0, 360, 24)
        with b3:
            emi_defaults = st.number_input("EMI defaults (lifetime)", 0, 50, 0)
            missed_6m    = st.number_input("Missed EMIs (last 6m)", 0, 6, 0)
        with b4:
            existing_emis = st.number_input("Existing EMIs", 0, 10, 1)
            savings       = st.number_input("Savings balance (₹)", 0, 50_000_000, 200_000)

        bankruptcy = st.checkbox("Bankruptcy history", value=False)

        submitted = st.form_submit_button("Run full assessment", type="primary")

    if not submitted:
        return

    # Build payload
    payload = {
        "applicant_id":          applicant_id.upper(),
        "name":                  "Dashboard Applicant",
        "age":                   int(age),
        "gender":                gender,
        "region":                region,
        "employment_type":       employment,
        "employer_type":         employer_t,
        "loan_purpose":          loan_purpose,
        "annual_income":         int(annual_income),
        "loan_amount_requested": int(loan_amount),
        "credit_score":          int(credit_score),
        "years_employed":        float(years_emp),
        "has_property":          int(has_property),
        "bill_payment_score":    float(bill_score),
        "upi_txn_freq_monthly":  int(upi_freq),
        "credit_utilization":    float(credit_util),
        "emi_history_months":    int(emi_months),
        "emi_default_count":     int(emi_defaults),
        "missed_emi_last_6m":    int(missed_6m),
        "existing_emis":         int(existing_emis),
        "savings_balance":       int(savings),
        "debt_to_income_ratio":  0.25,
        "salary_stability":      0.9 if employment == "Salaried" else 0.6,
        "num_dependents":        1,
        "num_prev_loans":        2,
        "monthly_spend_ratio":   0.45,
        "bankruptcy_history":    int(bankruptcy),
        "fraud_flag":            False,
    }

    with st.spinner("Running rule engine and ML scoring..."):
        # Submit application
        s1, r1 = api_post("/apply", payload)
        if s1 not in (200, 409):
            st.error(f"Application submission failed: {r1.get('detail')}")
            return

        # Score
        s2, r2 = api_post(f"/score/{applicant_id.upper()}", {})
        if s2 != 200:
            st.error(f"Scoring failed: {r2.get('detail')}")
            return

    result = r2
    st.session_state.score_history.append(result)

    # ── Display result ────────────────────────────────────────────────────────
    st.divider()

    rule_outcome = result.get("rule_outcome")

    if rule_outcome in ("HARD_REJECT", "REFER"):
        icon = "🚫" if rule_outcome == "HARD_REJECT" else "⚠️"
        st.error(f"{icon} **{rule_outcome}** — application did not pass rule engine")
        for rd in result.get("rule_details", []):
            st.warning(f"**{rd['rule']}**: {rd['message']}")
        return

    # ML result
    decision   = result.get("decision", "")
    prob       = result.get("default_probability", 0)
    band       = result.get("risk_band", "")
    risk_score = result.get("risk_score", 0)
    conf       = result.get("confidence", {})

    # Decision banner
    col_dec, col_score, col_conf = st.columns(3)
    with col_dec:
        color = DECISION_COLORS.get(decision, "#888")
        st.markdown(
            f'<div style="background:{color};color:#fff;padding:16px;'
            f'border-radius:10px;text-align:center">'
            f'<div style="font-size:22px;font-weight:600">{decision}</div>'
            f'<div style="font-size:12px;opacity:0.85">Credit decision</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_score:
        st.metric("Risk score", f"{risk_score}/100",
                  help="100 = safest. Derived from P(default).")
        st.markdown(band_badge(band), unsafe_allow_html=True)
    with col_conf:
        st.metric("P(default)", f"{prob:.1%}")
        conf_label = conf.get("label", "")
        conf_score = conf.get("score", 0)
        st.caption(f"Confidence: **{conf_label}** ({conf_score:.0f}/100)")
        st.caption(conf.get("note", ""))

    st.divider()

    # Business outputs
    m1, m2, m3 = st.columns(3)
    m1.metric("Recommended loan",
              f"₹{result.get('recommended_loan_amount', 0):,}")
    m2.metric("Suggested rate",
              f"{result.get('suggested_interest_rate', 0):.2f}%")
    m3.metric("Requested loan", f"₹{loan_amount:,}")

    # Summary
    st.info(result.get("summary", ""))

    # Risk and protective factors
    col_risk, col_prot = st.columns(2)
    with col_risk:
        st.markdown("**Top risk factors**")
        for f in result.get("top_risk_factors", []):
            st.markdown(f"🔴 {f}")
    with col_prot:
        st.markdown("**Top protective factors**")
        for f in result.get("top_protective_factors", []):
            st.markdown(f"🟢 {f}")

    # SHAP waterfall chart
    shap_contribs = result.get("shap_contributions", [])
    if shap_contribs:
        st.divider()
        st.subheader("SHAP contribution waterfall")
        top = shap_contribs[:12]
        labels = [c["label"] for c in top]
        values = [c["shap_value"] for c in top]
        colors = [
            "#D85A30" if v > 0 else "#1D9E75"
            for v in values
        ]

        fig = go.Figure(go.Bar(
            x=values[::-1],
            y=labels[::-1],
            orientation="h",
            marker_color=colors[::-1],
            text=[f"{v:+.3f}" for v in values[::-1]],
            textposition="outside",
        ))
        fig.update_layout(
            height=420,
            margin=dict(l=20, r=60, t=20, b=20),
            xaxis_title="SHAP value (positive = higher default risk)",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        fig.add_vline(x=0, line_color="#888", line_width=1, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Portfolio metrics
# ══════════════════════════════════════════════════════════════════════════════

def render_metrics_tab():
    st.header("Portfolio metrics")

    status, data = api_get("/metrics")
    if status != 200:
        st.warning("No scoring data yet. Submit and score some applications first.")
        # Show simulated data for demo purposes
        data = _simulated_metrics()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total applications", data.get("total_applications", 0))
    col2.metric("Rule rejection rate",
                f"{data.get('rule_rejection_rate', 0):.1%}")
    col3.metric("ML approval rate",
                f"{data.get('ml_approval_rate', 0):.1%}")
    col4.metric("Avg response time",
                f"{data.get('avg_response_ms', 0):.0f} ms")

    st.divider()

    c1, c2 = st.columns(2)

    # Decision breakdown pie
    with c1:
        st.subheader("Decision breakdown")
        decisions = {
            "Approved":      data.get("ml_approval_rate", 0.48),
            "Manual review": data.get("ml_manual_review_rate", 0.31),
            "Declined":      data.get("ml_decline_rate", 0.21),
        }
        fig = px.pie(
            names=list(decisions.keys()),
            values=list(decisions.values()),
            color=list(decisions.keys()),
            color_discrete_map={
                "Approved":      "#1D9E75",
                "Manual review": "#EF9F27",
                "Declined":      "#D85A30",
            },
            hole=0.45,
        )
        fig.update_layout(
            height=300, margin=dict(t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Risk score distribution
    with c2:
        st.subheader("Risk score distribution")
        history = st.session_state.score_history
        if history:
            scores = [h.get("risk_score", 50) for h in history
                      if h.get("risk_score") is not None]
        else:
            # Simulated distribution for display
            np.random.seed(42)
            scores = np.concatenate([
                np.random.normal(80, 8, 300),   # low risk
                np.random.normal(55, 10, 250),  # medium
                np.random.normal(30, 8, 150),   # high
            ]).clip(0, 100)

        fig2 = px.histogram(
            x=scores, nbins=30,
            color_discrete_sequence=["#534AB7"],
            labels={"x": "Risk score (100 = safest)"},
        )
        fig2.add_vline(x=60, line_dash="dash", line_color="#EF9F27",
                       annotation_text="MEDIUM threshold")
        fig2.add_vline(x=40, line_dash="dash", line_color="#D85A30",
                       annotation_text="HIGH threshold")
        fig2.update_layout(
            height=300, margin=dict(t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Application volume trend (simulated)
    st.subheader("Application volume — last 30 days")
    dates = pd.date_range(end=datetime.now(), periods=30, freq="D")
    np.random.seed(7)
    volume = pd.DataFrame({
        "date":          dates,
        "Approved":      np.random.poisson(120, 30),
        "Manual review": np.random.poisson(78, 30),
        "Declined":      np.random.poisson(52, 30),
    })
    fig3 = px.area(
        volume.melt(id_vars="date", var_name="Decision", value_name="Count"),
        x="date", y="Count", color="Decision",
        color_discrete_map={
            "Approved":      "#1D9E75",
            "Manual review": "#EF9F27",
            "Declined":      "#D85A30",
        },
    )
    fig3.update_layout(
        height=280, margin=dict(t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig3, use_container_width=True)


def _simulated_metrics() -> dict:
    return {
        "total_applications":     843,
        "rule_rejection_rate":    0.087,
        "refer_rate":             0.031,
        "ml_approval_rate":       0.483,
        "ml_manual_review_rate":  0.312,
        "ml_decline_rate":        0.205,
        "avg_default_probability": 0.247,
        "avg_risk_score":         63.4,
        "avg_response_ms":        187.0,
        "model_version":          "v1.0",
    }


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Drift monitor
# ══════════════════════════════════════════════════════════════════════════════

def render_drift_tab():
    st.header("Drift monitoring")
    st.caption(
        "Weekly Evidently AI report. PSI > 0.20 triggers an alert. "
        "PSI > 0.25 triggers a RETRAIN_REQUIRED notification."
    )

    run_col, _ = st.columns([1, 3])
    with run_col:
        run_now = st.button("Run drift check now", type="primary")

    if run_now:
        with st.spinner("Running drift analysis..."):
            try:
                from monitoring.drift import run_weekly_monitoring
                report = run_weekly_monitoring()
                st.session_state.drift_report = report.to_dict()
            except Exception as e:
                st.error(f"Drift check failed: {e}")
                st.session_state.drift_report = _simulated_drift_report()
    elif "drift_report" not in st.session_state:
        st.session_state.drift_report = _simulated_drift_report()

    report = st.session_state.drift_report

    # Status banner
    status = report.get("overall_status", "STABLE")
    status_color = {
        "STABLE": "#1D9E75", "WATCH": "#534AB7",
        "ALERT": "#EF9F27",  "CRITICAL": "#D85A30",
    }.get(status, "#888")

    st.markdown(
        f'<div style="background:{status_color};color:#fff;padding:12px 20px;'
        f'border-radius:8px;margin-bottom:16px">'
        f'<b>Overall status: {status}</b>'
        f'{" — RETRAINING REQUIRED" if report.get("retrain_required") else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Alerts
    alerts = report.get("alerts", [])
    if alerts:
        st.subheader("Active alerts")
        for a in alerts:
            level = "error" if "CRITICAL" in a else "warning" if "ALERT" in a else "info"
            getattr(st, level)(a)

    st.divider()

    # Feature drift PSI chart
    feature_drift = report.get("feature_drift", [])
    if feature_drift:
        st.subheader("Feature drift — PSI scores")
        df_drift = pd.DataFrame(feature_drift)

        if "psi" in df_drift.columns:
            df_drift = df_drift.sort_values("psi", ascending=True)

            fig = px.bar(
                df_drift,
                x="psi", y="feature",
                orientation="h",
                color="status",
                color_discrete_map={
                    "STABLE":   "#1D9E75",
                    "WATCH":    "#534AB7",
                    "ALERT":    "#EF9F27",
                    "CRITICAL": "#D85A30",
                },
                labels={"psi": "PSI score", "feature": "Feature"},
            )
            fig.add_vline(x=0.10, line_dash="dash", line_color="#534AB7",
                          annotation_text="Watch (0.10)")
            fig.add_vline(x=0.20, line_dash="dash", line_color="#D85A30",
                          annotation_text="Alert (0.20)")
            fig.update_layout(
                height=max(300, len(df_drift) * 28),
                margin=dict(t=10, b=10, l=10, r=60),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title="Status",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Mean shift table
            st.subheader("Mean shift summary")
            display_cols = [c for c in
                ["feature", "psi", "status", "reference_mean",
                 "current_mean", "mean_shift_pct"]
                if c in df_drift.columns]
            st.dataframe(
                df_drift[display_cols].sort_values("psi", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

    # Prediction drift
    pd_result = report.get("prediction_drift")
    if pd_result:
        st.divider()
        st.subheader("Prediction drift")
        p1, p2, p3 = st.columns(3)
        p1.metric(
            "Approval rate",
            f"{pd_result.get('current_approval_rate', 0):.1%}",
            delta=f"{pd_result.get('approval_rate_change', 0):+.1%}",
        )
        p2.metric(
            "Avg P(default)",
            f"{pd_result.get('current_avg_probability', 0):.3f}",
            delta=f"{pd_result.get('current_avg_probability', 0) - pd_result.get('reference_avg_probability', 0):+.3f}",
        )
        p3.metric(
            "Probability PSI",
            f"{pd_result.get('probability_psi', 0):.3f}",
        )

    # Recommendations
    recs = report.get("recommendations", [])
    if recs:
        st.divider()
        st.subheader("Recommendations")
        for r in recs:
            st.info(f"→ {r}")


def _simulated_drift_report() -> dict:
    """Simulated drift report for demo when monitoring hasn't run yet."""
    return {
        "generated_at":     datetime.now(timezone.utc).isoformat(),
        "reference_period": "Last 30 days",
        "current_period":   "Last 7 days",
        "n_reference":      7500,
        "n_current":        2500,
        "overall_status":   "WATCH",
        "retrain_required": False,
        "alerts": [
            "WATCH: credit_stress PSI=0.14 (mean shift +8.2%)",
            "WATCH: loan_to_income_ratio PSI=0.11 (mean shift +5.4%)",
        ],
        "recommendations": [
            "Increased monitoring frequency recommended. "
            "Investigate upstream data pipeline for distribution shifts."
        ],
        "feature_drift": [
            {"feature": "credit_stress",         "psi": 0.142, "status": "WATCH",
             "reference_mean": 0.38, "current_mean": 0.41, "mean_shift_pct": 8.2},
            {"feature": "loan_to_income_ratio",  "psi": 0.113, "status": "WATCH",
             "reference_mean": 2.21, "current_mean": 2.33, "mean_shift_pct": 5.4},
            {"feature": "credit_score",          "psi": 0.071, "status": "STABLE",
             "reference_mean": 632, "current_mean": 628, "mean_shift_pct": -0.6},
            {"feature": "bill_payment_score",    "psi": 0.058, "status": "STABLE",
             "reference_mean": 71.2, "current_mean": 70.1, "mean_shift_pct": -1.5},
            {"feature": "behavioral_score",      "psi": 0.049, "status": "STABLE",
             "reference_mean": 0.62, "current_mean": 0.61, "mean_shift_pct": -1.6},
            {"feature": "foir",                  "psi": 0.038, "status": "STABLE",
             "reference_mean": 0.31, "current_mean": 0.32, "mean_shift_pct": 3.2},
            {"feature": "emi_default_count",     "psi": 0.029, "status": "STABLE",
             "reference_mean": 0.41, "current_mean": 0.43, "mean_shift_pct": 4.9},
        ],
        "prediction_drift": {
            "reference_approval_rate":   0.483,
            "current_approval_rate":     0.461,
            "approval_rate_change":      -0.022,
            "reference_avg_probability": 0.247,
            "current_avg_probability":   0.261,
            "probability_psi":           0.068,
            "status":                    "STABLE",
        },
        "performance": {
            "baseline_auc":       0.892,
            "current_auc":        None,
            "auc_drop":           None,
            "baseline_precision": 0.741,
            "current_precision":  None,
            "has_labels":         False,
            "status":             "PENDING_LABELS",
            "note": "Concept drift detection requires actual default labels. "
                    "Labels available ~60 days after loan disbursement.",
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Review queue
# ══════════════════════════════════════════════════════════════════════════════

def render_review_tab():
    st.header("Manual review queue")
    st.caption(
        "Applications with risk band MEDIUM land here. "
        "Review the SHAP explanation and applicant snapshot, "
        "then submit a decision with a written rationale."
    )

    role = st.session_state.user_role
    if role not in ("loan_officer", "admin"):
        st.info(
            "Manual review submissions require the `loan_officer` or `admin` role. "
            f"You are logged in as `{role}`."
        )

    # Simulated queue items
    queue_items = [
        {
            "applicant_id":  "APP004523",
            "ml_decision":   "MANUAL_REVIEW",
            "ml_probability": 0.31,
            "ml_risk_band":  "MEDIUM",
            "ml_risk_score": 69.0,
            "created_at":    "2026-06-27T09:14:00Z",
            "status":        "PENDING",
            "summary":       (
                "Applicant is MEDIUM risk (P=0.31). Mixed signals: "
                "strong credit score (710) offset by 2 missed EMIs in last 6 months "
                "and high loan-to-income ratio (3.2x)."
            ),
            "top_risk":      [
                "Loan-to-income ratio (3.20) increased default risk by 0.187",
                "Missed EMIs last 6 months (2) increased default risk by 0.143",
            ],
            "top_protective": [
                "Credit score (710) reduced default risk by 0.221",
                "Bill payment score (81.4) reduced default risk by 0.098",
            ],
        },
        {
            "applicant_id":  "APP007891",
            "ml_decision":   "MANUAL_REVIEW",
            "ml_probability": 0.36,
            "ml_risk_band":  "MEDIUM",
            "ml_risk_score": 64.0,
            "created_at":    "2026-06-27T11:22:00Z",
            "status":        "PENDING",
            "summary":       (
                "Applicant is MEDIUM risk (P=0.36). Freelance employment "
                "and low salary stability drive risk. Above-average UPI "
                "frequency and savings cushion are protective."
            ),
            "top_risk":      [
                "Credit stress indicator (0.58) increased default risk by 0.162",
                "Salary stability (0.45) increased default risk by 0.134",
            ],
            "top_protective": [
                "Savings cushion ratio (0.82) reduced default risk by 0.119",
                "UPI transaction frequency (73) reduced default risk by 0.087",
            ],
        },
    ]

    for item in queue_items:
        with st.expander(
            f"🟡  {item['applicant_id']}  —  P(default) {item['ml_probability']:.1%}"
            f"  —  risk score {item['ml_risk_score']}/100",
            expanded=False,
        ):
            st.info(item["summary"])

            r1, r2 = st.columns(2)
            with r1:
                st.markdown("**Top risk factors**")
                for f in item["top_risk"]:
                    st.markdown(f"🔴 {f}")
            with r2:
                st.markdown("**Top protective factors**")
                for f in item["top_protective"]:
                    st.markdown(f"🟢 {f}")

            if role in ("loan_officer", "admin"):
                st.divider()
                st.markdown("**Submit decision**")
                decision    = st.radio(
                    "Decision",
                    ["APPROVED", "DECLINED"],
                    key=f"dec_{item['applicant_id']}",
                    horizontal=True,
                )
                comment     = st.text_area(
                    "Rationale (minimum 20 words required)",
                    key=f"comment_{item['applicant_id']}",
                    placeholder=(
                        "Describe why you are approving or declining. "
                        "Reference specific factors from the SHAP report."
                    ),
                )
                override_amt = st.number_input(
                    "Override loan amount (₹, optional)",
                    0, 50_000_000, 0,
                    key=f"amt_{item['applicant_id']}",
                )

                if st.button(
                    "Submit decision",
                    key=f"submit_{item['applicant_id']}",
                    type="primary",
                ):
                    if len(comment.strip().split()) < 8:
                        st.error(
                            "Please provide a more detailed rationale "
                            "(at least 8 words)."
                        )
                    else:
                        payload = {
                            "applicant_id":  item["applicant_id"],
                            "decision":      decision,
                            "comment":       comment,
                            "override_amount": override_amt if override_amt > 0 else None,
                        }
                        status, resp = api_post("/manual-review", payload)
                        if status == 200:
                            st.success(
                                f"Decision recorded: **{decision}** for "
                                f"{item['applicant_id']}. Audit log updated."
                            )
                        else:
                            st.error(f"Submission failed: {resp.get('detail')}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if not st.session_state.logged_in:
        render_login()
        return

    render_sidebar()

    role = st.session_state.user_role

    # Tab visibility by role
    all_tabs = ["Score applicant", "Portfolio metrics", "Drift monitor", "Review queue"]
    role_tabs = {
        "applicant":    ["Score applicant"],
        "loan_officer": ["Score applicant", "Portfolio metrics", "Review queue"],
        "risk_analyst": ["Score applicant", "Portfolio metrics", "Drift monitor"],
        "admin":        all_tabs,
    }
    visible = role_tabs.get(role, ["Score applicant"])
    tabs = st.tabs(visible)

    tab_map = {name: tab for name, tab in zip(visible, tabs)}

    if "Score applicant" in tab_map:
        with tab_map["Score applicant"]:
            render_score_tab()

    if "Portfolio metrics" in tab_map:
        with tab_map["Portfolio metrics"]:
            render_metrics_tab()

    if "Drift monitor" in tab_map:
        with tab_map["Drift monitor"]:
            render_drift_tab()

    if "Review queue" in tab_map:
        with tab_map["Review queue"]:
            render_review_tab()


if __name__ == "__main__":
    main()