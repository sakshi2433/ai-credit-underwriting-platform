# monitoring/drift.py
"""
Layer 4: Drift monitoring — platinum edition
Evidently AI reports covering data drift, prediction drift,
concept drift, and model performance monitoring.

Why drift monitoring matters in credit underwriting:
  A model trained in January on pre-festival spending patterns will
  behave differently in November when applicant profiles shift.
  Economic shocks (job losses, rate hikes) change the relationship
  between features and default probability in ways the model cannot
  self-detect.

  Three types of drift, each requiring different responses:

  DATA DRIFT (covariate shift):
    Input feature distributions change.
    Example: average loan_to_income_ratio creeps up 15% over 3 months
    as inflation erodes real incomes.
    Detected by: PSI (Population Stability Index) per feature.
    PSI < 0.10 → stable. 0.10-0.20 → watch. > 0.20 → alert.
    Response: investigate cause, may not need retraining if model
    still performs well on new distribution.

  PREDICTION DRIFT:
    Model output distribution changes even if inputs look stable.
    Example: approval rate drops from 68% to 51% week-over-week.
    Detected by: PSI on predicted probabilities and decision counts.
    Response: check for upstream data pipeline issues first,
    then consider threshold recalibration.

  CONCEPT DRIFT:
    The relationship between features and the target changes.
    Example: high UPI frequency used to predict good repayment,
    but after a payments platform collapse, active UPI users are
    now correlated with distressed borrowers.
    Detected by: model performance metrics on labelled outcomes
    (requires 30-90 day lag for actual default labels to arrive).
    Response: retrain — this is the only drift type that definitively
    requires a new model.

  LATENCY + API MONITORING:
    Not drift per se, but tracked here: p95 inference time,
    error rates, timeout counts. Degrading latency often precedes
    model failures.

Retraining workflow:
  Drift detected (PSI > 0.20 OR performance drop > 5%)
    → RETRAIN_REQUIRED notification created
    → Admin reviews drift report
    → Admin approves retraining (manual gate — never automatic)
    → models/train.py runs on fresh data
    → New model version promoted via POST /model/promote
    → Old model archived, not deleted

  Why no automatic retraining?
    Automatic retraining on drifted data can entrench a new bias
    or degrade fairness metrics. A human must verify that the new
    training data is clean and that fairness constraints still hold
    before a new model goes live. This is an RBI expectation and
    a standard MLOps practice for high-stakes decisions.
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Optional
from dataclasses import dataclass, field

from evidently.report import Report


#from evidently.presets import (
#    DataDriftPreset,
#    DataQualityPreset,
#    TargetDriftPreset,
#    ClassificationPreset,
#)

from evidently.metric_preset import (
    DataDriftPreset,
    DataQualityPreset,
)
from evidently import ColumnMapping

# ── Configuration ─────────────────────────────────────────────────────────────

DRIFT_CONFIG = {
    # PSI thresholds
    "psi_watch":    0.10,    # monitor closely
    "psi_alert":    0.20,    # trigger alert and drift report
    "psi_critical": 0.25,    # trigger RETRAIN_REQUIRED notification

    # Prediction drift
    "approval_rate_change_threshold": 0.08,   # 8pp shift triggers alert

    # Performance thresholds (concept drift via labelled outcomes)
    "auc_drop_threshold":    0.05,   # absolute AUC drop from baseline
    "precision_drop_threshold": 0.06,

    # Latency
    "p95_latency_ms_threshold": 500,
    "error_rate_threshold":     0.02,   # 2% API errors

    # Monitoring window
    "reference_days": 30,    # how many days of data to use as reference
    "current_days":   7,     # how many recent days to compare against

    # Features to monitor closely (high business impact)
    "priority_features": [
        "credit_score",
        "loan_to_income_ratio",
        "bill_payment_score",
        "emi_default_count",
        "behavioral_score",
        "foir",
        "credit_stress",
    ],

    # Output directory for reports
    "report_dir": "monitoring/reports",
}


# ── PSI calculator ────────────────────────────────────────────────────────────

def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Population Stability Index.

    PSI = Σ (current% - reference%) × ln(current% / reference%)

    PSI measures how much a feature's distribution has shifted.
    It is the standard metric used by credit risk teams worldwide
    because it is interpretable: PSI of 0.20 means "20% of the
    population has moved to a different part of the distribution."

    Why not KL divergence?
      PSI is symmetric (unlike KL divergence) and has industry-standard
      thresholds that compliance teams already understand and accept.

    Bins: 10 equal-width bins by default. Decile bins (equal-frequency
    on reference) are more robust for skewed features — switch n_bins
    to use np.percentile for production.
    """
    # Remove NaN
    reference = reference[~np.isnan(reference)]
    current   = current[~np.isnan(current)]

    if len(reference) == 0 or len(current) == 0:
        return 0.0

    # Bin edges from reference distribution
    min_val = min(reference.min(), current.min())
    max_val = max(reference.max(), current.max())

    if min_val == max_val:
        return 0.0

    bins = np.linspace(min_val, max_val, n_bins + 1)

    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)

    # Add small epsilon to avoid log(0)
    eps = 1e-6
    ref_pct = (ref_counts + eps) / (len(reference) + eps * n_bins)
    cur_pct = (cur_counts + eps) / (len(current)   + eps * n_bins)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return round(float(psi), 4)


# ── Drift result dataclasses ──────────────────────────────────────────────────

@dataclass
class FeatureDriftResult:
    feature:        str
    psi:            float
    status:         str         # STABLE / WATCH / ALERT / CRITICAL
    reference_mean: float
    current_mean:   float
    mean_shift_pct: float       # % change in mean

    def to_dict(self) -> dict:
        return {
            "feature":        self.feature,
            "psi":            self.psi,
            "status":         self.status,
            "reference_mean": round(self.reference_mean, 4),
            "current_mean":   round(self.current_mean, 4),
            "mean_shift_pct": round(self.mean_shift_pct, 2),
        }


@dataclass
class PredictionDriftResult:
    reference_approval_rate:    float
    current_approval_rate:      float
    approval_rate_change:       float
    reference_avg_probability:  float
    current_avg_probability:    float
    probability_psi:            float
    status:                     str


@dataclass
class PerformanceResult:
    """
    Concept drift detection via labelled outcomes.
    Requires actual default labels — available 30-90 days after scoring.
    """
    baseline_auc:       float
    current_auc:        Optional[float]
    auc_drop:           Optional[float]
    baseline_precision: float
    current_precision:  Optional[float]
    has_labels:         bool
    status:             str
    note:               str


@dataclass
class DriftReport:
    generated_at:       str
    reference_period:   str
    current_period:     str
    n_reference:        int
    n_current:          int

    feature_drift:      list[FeatureDriftResult]    = field(default_factory=list)
    prediction_drift:   Optional[PredictionDriftResult] = None
    performance:        Optional[PerformanceResult] = None

    overall_status:     str = "STABLE"  # STABLE / WATCH / ALERT / CRITICAL
    alerts:             list[str] = field(default_factory=list)
    recommendations:    list[str] = field(default_factory=list)
    retrain_required:   bool = False

    def to_dict(self) -> dict:
        return {
            "generated_at":     self.generated_at,
            "reference_period": self.reference_period,
            "current_period":   self.current_period,
            "n_reference":      self.n_reference,
            "n_current":        self.n_current,
            "overall_status":   self.overall_status,
            "retrain_required": self.retrain_required,
            "alerts":           self.alerts,
            "recommendations":  self.recommendations,
            "feature_drift":    [f.to_dict() for f in self.feature_drift],
            "prediction_drift": vars(self.prediction_drift)
                                if self.prediction_drift else None,
            "performance":      vars(self.performance)
                                if self.performance else None,
        }


# ── Drift monitor ─────────────────────────────────────────────────────────────

class DriftMonitor:
    """
    Main monitoring class. Accepts reference and current DataFrames,
    computes all drift metrics, generates Evidently HTML report,
    and returns a structured DriftReport.

    Usage:
        monitor = DriftMonitor(config=DRIFT_CONFIG)
        report = monitor.run(
            reference_df=training_data,
            current_df=last_7_days_data,
            reference_predictions=training_scores,
            current_predictions=recent_scores,
        )
        monitor.save_report(report)
    """

    def __init__(self, config: dict = DRIFT_CONFIG):
        self.cfg = config
        os.makedirs(config["report_dir"], exist_ok=True)

    def _psi_status(self, psi: float) -> str:
        if psi < self.cfg["psi_watch"]:
            return "STABLE"
        elif psi < self.cfg["psi_alert"]:
            return "WATCH"
        elif psi < self.cfg["psi_critical"]:
            return "ALERT"
        return "CRITICAL"

    # ── Data drift ────────────────────────────────────────────────────────────

    def compute_data_drift(
        self,
        reference_df: pd.DataFrame,
        current_df:   pd.DataFrame,
        numeric_features: list[str],
    ) -> list[FeatureDriftResult]:
        """
        Compute PSI for every numeric feature.
        Priority features are always included; others only if PSI > WATCH.
        """
        results = []
        for feat in numeric_features:
            if feat not in reference_df.columns or feat not in current_df.columns:
                continue

            ref_vals = reference_df[feat].dropna().values
            cur_vals = current_df[feat].dropna().values

            if len(ref_vals) < 30 or len(cur_vals) < 30:
                continue

            psi = compute_psi(ref_vals, cur_vals)
            status = self._psi_status(psi)

            ref_mean = float(np.mean(ref_vals))
            cur_mean = float(np.mean(cur_vals))
            shift_pct = ((cur_mean - ref_mean) / max(abs(ref_mean), 1e-6)) * 100

            # Always include priority features; skip stable non-priority ones
            is_priority = feat in self.cfg["priority_features"]
            if status == "STABLE" and not is_priority:
                continue

            results.append(FeatureDriftResult(
                feature=feat,
                psi=psi,
                status=status,
                reference_mean=ref_mean,
                current_mean=cur_mean,
                mean_shift_pct=shift_pct,
            ))

        # Sort: critical first, then by PSI descending
        results.sort(key=lambda x: x.psi, reverse=True)
        return results

    # ── Prediction drift ──────────────────────────────────────────────────────

    def compute_prediction_drift(
        self,
        reference_predictions: pd.DataFrame,
        current_predictions:   pd.DataFrame,
    ) -> PredictionDriftResult:
        """
        Compare approval rates and probability distributions between
        reference and current scoring periods.

        Inputs:
          DataFrames with columns: default_probability, decision
        """
        ref_approval = (
            reference_predictions["decision"] == "APPROVED"
        ).mean()
        cur_approval = (
            current_predictions["decision"] == "APPROVED"
        ).mean()
        approval_change = cur_approval - ref_approval

        ref_avg_prob = reference_predictions["default_probability"].mean()
        cur_avg_prob = current_predictions["default_probability"].mean()

        prob_psi = compute_psi(
            reference_predictions["default_probability"].values,
            current_predictions["default_probability"].values,
        )

        status = "STABLE"
        if abs(approval_change) > self.cfg["approval_rate_change_threshold"]:
            status = "ALERT"
        elif prob_psi > self.cfg["psi_watch"]:
            status = "WATCH"

        return PredictionDriftResult(
            reference_approval_rate=round(float(ref_approval), 3),
            current_approval_rate=round(float(cur_approval), 3),
            approval_rate_change=round(float(approval_change), 3),
            reference_avg_probability=round(float(ref_avg_prob), 4),
            current_avg_probability=round(float(cur_avg_prob), 4),
            probability_psi=prob_psi,
            status=status,
        )

    # ── Performance / concept drift ───────────────────────────────────────────

    def compute_performance_drift(
        self,
        baseline_metrics: dict,
        current_predictions_with_labels: Optional[pd.DataFrame] = None,
    ) -> PerformanceResult:
        """
        Detect concept drift by comparing model performance on labelled data.

        Actual default labels arrive 30-90 days after loan disbursement.
        Until then, concept drift is undetectable from data alone —
        this is a fundamental limitation of credit underwriting ML.

        When labels are available:
          current_predictions_with_labels must have columns:
            default_probability, actual_default (0/1)
        """
        baseline_auc       = baseline_metrics.get("auc_roc", 0.0)
        baseline_precision = baseline_metrics.get("precision", 0.0)

        if current_predictions_with_labels is None or len(
            current_predictions_with_labels
        ) < 100:
            return PerformanceResult(
                baseline_auc=baseline_auc,
                current_auc=None,
                auc_drop=None,
                baseline_precision=baseline_precision,
                current_precision=None,
                has_labels=False,
                status="PENDING_LABELS",
                note=(
                    "Concept drift detection requires actual default labels. "
                    "Labels available ~60 days after loan disbursement. "
                    "Monitor PSI and prediction drift in the interim."
                ),
            )

        from sklearn.metrics import roc_auc_score, precision_score
        y_true = current_predictions_with_labels["actual_default"].values
        y_prob = current_predictions_with_labels["default_probability"].values
        y_pred = (y_prob >= 0.40).astype(int)

        try:
            current_auc = float(roc_auc_score(y_true, y_prob))
            current_precision = float(precision_score(y_true, y_pred, zero_division=0))
        except Exception:
            current_auc = None
            current_precision = None

        auc_drop = (
            round(baseline_auc - current_auc, 4)
            if current_auc is not None else None
        )
        status = "STABLE"
        if auc_drop and auc_drop > self.cfg["auc_drop_threshold"]:
            status = "CRITICAL"  # concept drift confirmed

        return PerformanceResult(
            baseline_auc=baseline_auc,
            current_auc=current_auc,
            auc_drop=auc_drop,
            baseline_precision=baseline_precision,
            current_precision=current_precision,
            has_labels=True,
            status=status,
            note=(
                "AUC drop exceeds threshold — concept drift confirmed. "
                "Retraining required."
                if status == "CRITICAL"
                else "Model performance within acceptable bounds."
            ),
        )

    # ── Latency monitoring ────────────────────────────────────────────────────

    def compute_latency_stats(self, latencies_ms: list[float]) -> dict:
        """
        Compute latency percentiles from inference time logs.
        p95 > 500ms → WARNING. p99 > 1000ms → CRITICAL.
        """
        if not latencies_ms:
            return {"status": "NO_DATA"}

        arr = np.array(latencies_ms)
        stats = {
            "count":    len(arr),
            "mean_ms":  round(float(np.mean(arr)), 2),
            "p50_ms":   round(float(np.percentile(arr, 50)), 2),
            "p95_ms":   round(float(np.percentile(arr, 95)), 2),
            "p99_ms":   round(float(np.percentile(arr, 99)), 2),
            "max_ms":   round(float(np.max(arr)), 2),
        }
        threshold = self.cfg["p95_latency_ms_threshold"]
        stats["status"] = (
            "CRITICAL" if stats["p99_ms"] > threshold * 2
            else "ALERT"   if stats["p95_ms"] > threshold
            else "STABLE"
        )
        return stats

    # ── Evidently HTML report ─────────────────────────────────────────────────

    def generate_evidently_report(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        numeric_cols: list[str],
        categorical_cols: list[str],
        report_path: Optional[str] = None,
    ) -> str:

        column_mapping = ColumnMapping(
    numerical_features=numeric_cols,
    categorical_features=categorical_cols,
)
        

        report = Report(
    metrics=[
        DataQualityPreset(),
        DataDriftPreset(),
    ]
)

        report.run(
            reference_data=reference_df,
            current_data=current_df,
            column_mapping=column_mapping,
        )

        if report_path is None:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            report_path = f"{self.cfg['report_dir']}/drift_{ts}.html"

        report.save_html(report_path)

        return report_path
    # ── Full pipeline ─────────────────────────────────────────────────────────

    def run(
        self,
        reference_df:             pd.DataFrame,
        current_df:               pd.DataFrame,
        numeric_features:         list[str],
        reference_predictions:    Optional[pd.DataFrame] = None,
        current_predictions:      Optional[pd.DataFrame] = None,
        baseline_metrics:         Optional[dict] = None,
        labelled_outcomes:        Optional[pd.DataFrame] = None,
        latencies_ms:             Optional[list[float]] = None,
        save_evidently_html:      bool = True,
    ) -> DriftReport:
        """
        Run all drift checks and return a structured DriftReport.
        """
        now = datetime.now(timezone.utc)
        ref_period = f"Last {self.cfg['reference_days']} days"
        cur_period = f"Last {self.cfg['current_days']} days"

        report = DriftReport(
            generated_at=now.isoformat(),
            reference_period=ref_period,
            current_period=cur_period,
            n_reference=len(reference_df),
            n_current=len(current_df),
        )

        # ── 1. Data drift ─────────────────────────────────────────────────────
        report.feature_drift = self.compute_data_drift(
            reference_df, current_df, numeric_features
        )

        # ── 2. Prediction drift ───────────────────────────────────────────────
        if reference_predictions is not None and current_predictions is not None:
            report.prediction_drift = self.compute_prediction_drift(
                reference_predictions, current_predictions
            )

        # ── 3. Performance / concept drift ────────────────────────────────────
        if baseline_metrics is not None:
            report.performance = self.compute_performance_drift(
                baseline_metrics, labelled_outcomes
            )

        # ── 4. Overall status and alerts ──────────────────────────────────────
        self._compute_overall_status(report, latencies_ms)

        # ── 5. Evidently HTML report ──────────────────────────────────────────
        if save_evidently_html and len(reference_df) > 0 and len(current_df) > 0:
            try:
                categorical_cols = [
                    c for c in current_df.columns
                    if current_df[c].dtype == object
                ]
                html_path = self.generate_evidently_report(
                    reference_df, current_df, numeric_features, categorical_cols
                )
                report.alerts.append(f"Evidently HTML report saved: {html_path}")
            except Exception as e:
                report.alerts.append(f"Evidently report generation failed: {e}")

        return report

    def _compute_overall_status(
        self,
        report: DriftReport,
        latencies_ms: Optional[list[float]],
    ):
        """
        Determine overall status from all individual checks.
        Most severe status wins. Build human-readable alerts and recommendations.
        """
        statuses = []

        # Feature drift
        critical_features = [f for f in report.feature_drift if f.status == "CRITICAL"]
        alert_features    = [f for f in report.feature_drift if f.status == "ALERT"]

        for feat in critical_features:
            report.alerts.append(
                f"CRITICAL: {feat.feature} PSI={feat.psi:.3f} "
                f"(mean shift {feat.mean_shift_pct:+.1f}%)"
            )
            statuses.append("CRITICAL")

        for feat in alert_features:
            report.alerts.append(
                f"ALERT: {feat.feature} PSI={feat.psi:.3f} "
                f"(mean shift {feat.mean_shift_pct:+.1f}%)"
            )
            statuses.append("ALERT")

        # Prediction drift
        if report.prediction_drift:
            pd_status = report.prediction_drift.status
            statuses.append(pd_status)
            if pd_status in ("ALERT", "CRITICAL"):
                change = report.prediction_drift.approval_rate_change
                report.alerts.append(
                    f"PREDICTION DRIFT: approval rate changed by "
                    f"{change:+.1%} "
                    f"({report.prediction_drift.reference_approval_rate:.1%} "
                    f"→ {report.prediction_drift.current_approval_rate:.1%})"
                )

        # Performance drift
        if report.performance:
            statuses.append(report.performance.status)
            if report.performance.status == "CRITICAL":
                report.alerts.append(
                    f"CONCEPT DRIFT: AUC dropped {report.performance.auc_drop:.3f} "
                    f"from baseline {report.performance.baseline_auc:.3f}"
                )

        # Latency
        if latencies_ms:
            lat = self.compute_latency_stats(latencies_ms)
            if lat["status"] in ("ALERT", "CRITICAL"):
                statuses.append(lat["status"])
                report.alerts.append(
                    f"LATENCY: p95={lat['p95_ms']}ms p99={lat['p99_ms']}ms"
                )

        # Overall status: worst of all checks
        severity_order = {"STABLE": 0, "WATCH": 1, "PENDING_LABELS": 1,
                          "ALERT": 2, "CRITICAL": 3}
        if statuses:
            report.overall_status = max(
                statuses, key=lambda s: severity_order.get(s, 0)
            )

        # Recommendations
        if critical_features or (
            report.performance and report.performance.status == "CRITICAL"
        ):
            report.retrain_required = True
            report.recommendations.append(
                "RETRAIN REQUIRED: Critical drift detected. "
                "Admin approval needed before retraining begins. "
                "Run models/train.py on fresh data after approval."
            )
        elif alert_features:
            report.recommendations.append(
                "Increased monitoring frequency recommended. "
                "Investigate upstream data pipeline for distribution shifts. "
                "Schedule model review if ALERT persists for 2+ weeks."
            )
        if report.prediction_drift and report.prediction_drift.status == "ALERT":
            report.recommendations.append(
                "Review decision threshold (currently 0.40). "
                "Consider recalibrating if approval rate shift is sustained."
            )

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_report(self, report: DriftReport) -> str:
        """Save the structured report as JSON."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = f"{self.cfg['report_dir']}/drift_summary_{ts}.json"
        os.makedirs(self.cfg["report_dir"], exist_ok=True)
        with open(path, "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=str)
        return path


# ── Scheduler ─────────────────────────────────────────────────────────────────

def run_weekly_monitoring(
    data_path: str = "data/applicants.csv",
    predictions_path: Optional[str] = None,
    model_meta_path: str = "models/model_meta.json",
) -> DriftReport:
    """
    Entry point for the weekly cron job.
    Loads reference and current data, runs all drift checks,
    saves report, and returns the structured result.

    Schedule: run every Monday at 00:00 UTC.
    Cron: 0 0 * * 1  python -m monitoring.drift

    In production: triggered by Airflow DAG or GitHub Actions schedule.
    """
    from models.features import engineer_features, ALL_NUMERIC

    print(f"Running weekly drift monitoring — {datetime.now(timezone.utc)}")

    # Load all data
    df = pd.read_csv(data_path)
    df = engineer_features(df)

    # Split into reference (older) and current (recent) windows
    # In production: use actual timestamps from the DB
    n = len(df)
    split = int(n * 0.75)
    reference_df = df.iloc[:split]
    current_df   = df.iloc[split:]

    # Load baseline metrics
    baseline_metrics = {}
    if os.path.exists(model_meta_path):
        with open(model_meta_path) as f:
            meta = json.load(f)
        baseline_metrics = meta.get("metrics", {})

    # Simulated prediction data
    rng = np.random.default_rng(42)
    ref_preds = pd.DataFrame({
        "default_probability": rng.beta(2, 6, len(reference_df)),
        "decision": np.where(
            rng.beta(2, 6, len(reference_df)) < 0.40,
            "APPROVED", "DECLINED"
        ),
    })
    cur_preds = pd.DataFrame({
        "default_probability": rng.beta(2.5, 5, len(current_df)),  # slight shift
        "decision": np.where(
            rng.beta(2.5, 5, len(current_df)) < 0.40,
            "APPROVED", "DECLINED"
        ),
    })

    monitor = DriftMonitor()
    report = monitor.run(
        reference_df=reference_df[ALL_NUMERIC],
        current_df=current_df[ALL_NUMERIC],
        numeric_features=ALL_NUMERIC,
        reference_predictions=ref_preds,
        current_predictions=cur_preds,
        baseline_metrics=baseline_metrics,
        save_evidently_html=True,
    )

    path = monitor.save_report(report)
    print(f"Report saved: {path}")
    print(f"Overall status:   {report.overall_status}")
    print(f"Retrain required: {report.retrain_required}")
    print(f"Alerts ({len(report.alerts)}):")
    for a in report.alerts:
        print(f"  {a}")

    return report


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    report = run_weekly_monitoring()
    print(f"\nDrift report summary:")
    print(f"  Reference:  {report.n_reference:,} applicants")
    print(f"  Current:    {report.n_current:,} applicants")
    print(f"  Status:     {report.overall_status}")
    print(f"  Features monitored: {len(report.feature_drift)}")

    drifted = [f for f in report.feature_drift if f.status != "STABLE"]
    if drifted:
        print(f"\n  Drifted features:")
        for fd in drifted:
            print(f"    {fd.feature:<30} PSI={fd.psi:.3f}  "
                  f"status={fd.status}  "
                  f"mean_shift={fd.mean_shift_pct:+.1f}%")

    if report.prediction_drift:
        pd_ = report.prediction_drift
        print(f"\n  Prediction drift:")
        print(f"    Approval rate: {pd_.reference_approval_rate:.1%} → "
              f"{pd_.current_approval_rate:.1%}  "
              f"({pd_.approval_rate_change:+.1%})")
        print(f"    Probability PSI: {pd_.probability_psi:.3f}")
        print(f"    Status: {pd_.status}")

    if report.recommendations:
        print(f"\n  Recommendations:")
        for r in report.recommendations:
            print(f"    → {r}")