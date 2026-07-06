# api/review.py
"""
Manual review queue — the human-in-the-loop layer.

Why manual review exists:
  ML models are calibrated on historical data. They cannot see:
    - A doctor whose income drops during residency but recovers in 2 years
    - A seasonal business owner with 3 bad months every year
    - A recent immigrant with thin credit history but strong fundamentals
    - An applicant who called in and explained a one-time medical crisis

  The manual review queue captures the MEDIUM risk band (P(default) 0.20-0.40)
  where the model is genuinely uncertain. A loan officer adds context the
  model cannot access. Their decision — and crucially, their written rationale
  — is stored permanently in the audit log.

Workflow:
  Application submitted
    → Rule engine: PASS
    → ML score: decision = MANUAL_REVIEW
    → Lands in review queue (status = IN_REVIEW)
    → Loan officer picks it up, reads the SHAP report, calls applicant if needed
    → Officer submits: APPROVED or DECLINED with written rationale
    → Status → CLOSED, audit event written

Override policy:
  Officers can override in both directions:
    - APPROVED  → DECLINED  (e.g. fraud suspicion not captured by model)
    - DECLINED  → APPROVED  (e.g. context explains the risk signal)
  All overrides are logged. Override rate is monitored — a high override rate
  signals model drift or a miscalibrated threshold.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum


# ── Status lifecycle ──────────────────────────────────────────────────────────

class ReviewStatus(str, Enum):
    PENDING   = "PENDING"     # in queue, not yet assigned
    ASSIGNED  = "ASSIGNED"    # officer has opened it
    COMPLETED = "COMPLETED"   # officer submitted a decision


class EscalationReason(str, Enum):
    """
    Why did this application enter manual review?
    Tracked separately from the ML decision for reporting.
    """
    MEDIUM_RISK_BAND     = "MEDIUM_RISK_BAND"      # standard ML route
    OFFICER_ESCALATION   = "OFFICER_ESCALATION"    # officer flagged a LOW/HIGH case
    SYSTEM_OVERRIDE      = "SYSTEM_OVERRIDE"       # admin forced review
    FRAUD_SUSPICION      = "FRAUD_SUSPICION"       # post-score fraud signal


# ── Review record ─────────────────────────────────────────────────────────────

@dataclass
class ReviewRecord:
    """
    One item in the manual review queue.
    Created when an application enters MANUAL_REVIEW state.
    Completed when an officer submits their decision.
    """
    review_id:          str
    applicant_id:       str
    escalation_reason:  EscalationReason
    ml_decision:        str                 # original ML decision
    ml_probability:     float               # original P(default)
    ml_risk_band:       str
    ml_risk_score:      float
    created_at:         str
    status:             ReviewStatus        = ReviewStatus.PENDING

    # Set when assigned
    assigned_to:        Optional[str]       = None   # officer user_id
    assigned_at:        Optional[str]       = None

    # Set when completed
    officer_decision:   Optional[str]       = None
    officer_comment:    Optional[str]       = None
    override_amount:    Optional[int]       = None
    override_rate:      Optional[float]     = None
    completed_at:       Optional[str]       = None

    # Derived
    is_override:        bool                = False  # did officer reverse ML decision?

    def assign(self, officer_id: str):
        """Mark as assigned to an officer."""
        self.assigned_to  = officer_id
        self.assigned_at  = datetime.now(timezone.utc).isoformat()
        self.status       = ReviewStatus.ASSIGNED

    def complete(
        self,
        decision: str,
        comment: str,
        override_amount: Optional[int] = None,
        override_rate: Optional[float] = None,
    ):
        """Record the officer's final decision."""
        self.officer_decision = decision
        self.officer_comment  = comment
        self.override_amount  = override_amount
        self.override_rate    = override_rate
        self.completed_at     = datetime.now(timezone.utc).isoformat()
        self.status           = ReviewStatus.COMPLETED
        self.is_override      = (decision != self.ml_decision)

    def to_dict(self) -> dict:
        return {
            "review_id":         self.review_id,
            "applicant_id":      self.applicant_id,
            "escalation_reason": self.escalation_reason.value,
            "ml_decision":       self.ml_decision,
            "ml_probability":    self.ml_probability,
            "ml_risk_band":      self.ml_risk_band,
            "ml_risk_score":     self.ml_risk_score,
            "created_at":        self.created_at,
            "status":            self.status.value,
            "assigned_to":       self.assigned_to,
            "assigned_at":       self.assigned_at,
            "officer_decision":  self.officer_decision,
            "officer_comment":   self.officer_comment,
            "override_amount":   self.override_amount,
            "override_rate":     self.override_rate,
            "completed_at":      self.completed_at,
            "is_override":       self.is_override,
        }


# ── Review queue ──────────────────────────────────────────────────────────────

class ReviewQueue:
    """
    In-memory queue of manual review cases.

    Production implementation:
      - PostgreSQL table: manual_reviews
      - Redis pub/sub to notify officers of new items in real time
      - SLA tracking: items pending > 48h trigger escalation alert
      - Load balancing: round-robin assignment across available officers

    This implementation exposes the same interface so switching to
    PostgreSQL only requires replacing this class body.
    """

    def __init__(self):
        self._queue: dict[str, ReviewRecord] = {}   # applicant_id → record

    def enqueue(
        self,
        applicant_id: str,
        ml_decision: str,
        ml_probability: float,
        ml_risk_band: str,
        ml_risk_score: float,
        escalation_reason: EscalationReason = EscalationReason.MEDIUM_RISK_BAND,
    ) -> ReviewRecord:
        """
        Add a new case to the queue.
        Called automatically when ML score returns MANUAL_REVIEW.
        """
        if applicant_id in self._queue:
            existing = self._queue[applicant_id]
            if existing.status != ReviewStatus.COMPLETED:
                # Already in queue and not yet resolved — return existing
                return existing

        review_id = f"REV{uuid.uuid4().hex[:8].upper()}"
        record = ReviewRecord(
            review_id=review_id,
            applicant_id=applicant_id,
            escalation_reason=escalation_reason,
            ml_decision=ml_decision,
            ml_probability=ml_probability,
            ml_risk_band=ml_risk_band,
            ml_risk_score=ml_risk_score,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._queue[applicant_id] = record
        return record

    def assign(self, applicant_id: str, officer_id: str) -> ReviewRecord:
        """
        Assign a pending case to an officer.
        In production: officers pick from their own queue, not a global pool.
        """
        record = self._get_or_404(applicant_id)
        if record.status == ReviewStatus.COMPLETED:
            raise ValueError(
                f"Review for {applicant_id} is already completed. "
                f"Cannot reassign."
            )
        record.assign(officer_id)
        return record

    def complete(
        self,
        applicant_id: str,
        officer_id: str,
        decision: str,
        comment: str,
        override_amount: Optional[int] = None,
        override_rate: Optional[float] = None,
    ) -> ReviewRecord:
        """
        Officer submits their final decision.
        Validates that the officer completing is the one assigned.
        """
        record = self._get_or_404(applicant_id)

        if record.status == ReviewStatus.COMPLETED:
            raise ValueError(
                f"Review for {applicant_id} is already completed by "
                f"{record.assigned_to}."
            )

        # In production: allow supervisors to complete unassigned reviews
        if record.assigned_to and record.assigned_to != officer_id:
            raise PermissionError(
                f"Review {record.review_id} is assigned to {record.assigned_to}. "
                f"Officer {officer_id} cannot complete it. "
                f"Contact a supervisor to reassign."
            )

        record.complete(
            decision=decision,
            comment=comment,
            override_amount=override_amount,
            override_rate=override_rate,
        )
        return record

    def get(self, applicant_id: str) -> Optional[ReviewRecord]:
        return self._queue.get(applicant_id)

    def get_pending(self) -> list[ReviewRecord]:
        """All unassigned cases, oldest first — officer dashboard view."""
        return sorted(
            [r for r in self._queue.values() if r.status == ReviewStatus.PENDING],
            key=lambda r: r.created_at,
        )

    def get_assigned_to(self, officer_id: str) -> list[ReviewRecord]:
        """Cases currently assigned to a specific officer."""
        return [
            r for r in self._queue.values()
            if r.assigned_to == officer_id and r.status == ReviewStatus.ASSIGNED
        ]

    def get_completed(self) -> list[ReviewRecord]:
        """All completed reviews — for metrics and model monitoring."""
        return [r for r in self._queue.values() if r.status == ReviewStatus.COMPLETED]

    def queue_stats(self) -> dict:
        """
        Summary statistics for the review queue.
        Monitored by admins and the drift dashboard.

        High override_rate (> 20%) is a signal that:
          a) The ML threshold needs recalibrating, OR
          b) Officers are approving risky cases (requires investigation)
        """
        all_records    = list(self._queue.values())
        completed      = [r for r in all_records if r.status == ReviewStatus.COMPLETED]
        overrides      = [r for r in completed if r.is_override]

        pending_count  = sum(1 for r in all_records if r.status == ReviewStatus.PENDING)
        assigned_count = sum(1 for r in all_records if r.status == ReviewStatus.ASSIGNED)

        # Average time-to-complete (hours) for SLA tracking
        ttc_hours: list[float] = []
        for r in completed:
            if r.created_at and r.completed_at:
                created  = datetime.fromisoformat(r.created_at)
                finished = datetime.fromisoformat(r.completed_at)
                ttc_hours.append((finished - created).total_seconds() / 3600)

        avg_ttc = round(sum(ttc_hours) / len(ttc_hours), 2) if ttc_hours else None

        override_by_direction: dict[str, int] = {}
        for r in overrides:
            key = f"{r.ml_decision}→{r.officer_decision}"
            override_by_direction[key] = override_by_direction.get(key, 0) + 1

        return {
            "total_in_queue":        len(all_records),
            "pending":               pending_count,
            "assigned":              assigned_count,
            "completed":             len(completed),
            "override_count":        len(overrides),
            "override_rate":         round(len(overrides) / max(len(completed), 1), 3),
            "avg_time_to_complete_h": avg_ttc,
            "override_by_direction": override_by_direction,
            "sla_breach_count":      sum(1 for h in ttc_hours if h > 48),
        }

    def _get_or_404(self, applicant_id: str) -> ReviewRecord:
        record = self._queue.get(applicant_id)
        if not record:
            raise KeyError(
                f"No review record found for applicant {applicant_id}."
            )
        return record

    def __len__(self) -> int:
        return len(self._queue)


# ── Singleton ─────────────────────────────────────────────────────────────────

_review_queue = ReviewQueue()

def get_review_queue() -> ReviewQueue:
    """FastAPI dependency — returns the shared review queue."""
    return _review_queue


# ── SLA monitor ───────────────────────────────────────────────────────────────

def check_sla_breaches(queue: ReviewQueue, sla_hours: float = 48.0) -> list[dict]:
    """
    Return all pending/assigned reviews that have exceeded the SLA.
    Called by the monitoring cron job and the dashboard.

    Why 48 hours?
      RBI guidelines suggest credit decisions within 30 days for retail loans,
      but internal SLAs at most banks are 24-72 hours for ML-assisted review.
      48 hours is a reasonable default. Configurable per product.

    In production: this triggers a Slack/email alert to the team lead
    and escalates to the next level of the officer hierarchy.
    """
    now = datetime.now(timezone.utc)
    breaches = []

    for record in queue._queue.values():
        if record.status == ReviewStatus.COMPLETED:
            continue
        created = datetime.fromisoformat(record.created_at)
        age_hours = (now - created).total_seconds() / 3600
        if age_hours > sla_hours:
            breaches.append({
                "review_id":    record.review_id,
                "applicant_id": record.applicant_id,
                "status":       record.status.value,
                "assigned_to":  record.assigned_to,
                "age_hours":    round(age_hours, 1),
                "sla_hours":    sla_hours,
                "breach_by_h":  round(age_hours - sla_hours, 1),
            })

    return sorted(breaches, key=lambda x: x["age_hours"], reverse=True)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    print("── Manual review queue smoke test ──\n")

    queue = ReviewQueue()

    # Enqueue three MEDIUM risk applications
    for app_id, prob in [("APP001234", 0.28), ("APP005678", 0.35), ("APP009012", 0.22)]:
        record = queue.enqueue(
            applicant_id=app_id,
            ml_decision="MANUAL_REVIEW",
            ml_probability=prob,
            ml_risk_band="MEDIUM",
            ml_risk_score=round((1 - prob) * 100, 1),
        )
        print(f"Enqueued: {record.review_id}  {app_id}  P={prob}")

    print(f"\nPending: {len(queue.get_pending())}")

    # Officer picks up and completes APP001234
    queue.assign("APP001234", "USR002")
    queue.complete(
        applicant_id="APP001234",
        officer_id="USR002",
        decision="APPROVED",
        comment=(
            "Applicant is a senior engineer at a PSU bank with 9 years tenure. "
            "Score dip caused by a one-time credit card settlement in 2021, "
            "no defaults since. Strong savings buffer. Approving at reduced "
            "amount with standard rate."
        ),
        override_amount=1_500_000,
        override_rate=11.5,
    )

    # Officer completes APP005678 with DECLINED (agrees with ML)
    queue.assign("APP005678", "USR002")
    queue.complete(
        applicant_id="APP005678",
        officer_id="USR002",
        decision="DECLINED",
        comment=(
            "Verified with applicant directly. Three missed EMIs in last "
            "6 months due to job loss. Currently unemployed. Income stated "
            "on application is from previous role. Declining until stable "
            "employment is re-established."
        ),
    )

    stats = queue.queue_stats()
    print(f"\nQueue stats:")
    print(f"  Total:         {stats['total_in_queue']}")
    print(f"  Pending:       {stats['pending']}")
    print(f"  Completed:     {stats['completed']}")
    print(f"  Override rate: {stats['override_rate']:.0%}")
    print(f"  Overrides:     {stats['override_by_direction']}")

    # SLA check
    breaches = check_sla_breaches(queue, sla_hours=0.0)  # 0h for test
    print(f"\nSLA breaches (threshold=0h for test): {len(breaches)}")
    for b in breaches:
        print(f"  {b['applicant_id']}  age={b['age_hours']}h  "
              f"assigned_to={b['assigned_to']}")

    # Immutability of completed records
    record = queue.get("APP001234")
    print(f"\nCompleted record: {record.review_id}")
    print(f"  Officer decision: {record.officer_decision}")
    print(f"  Is override:      {record.is_override}")
    print(f"  Override amount:  ₹{record.override_amount:,}")

    try:
        queue.complete("APP001234", "USR002", "APPROVED", "Try again")
    except ValueError as e:
        print(f"\nDouble-complete blocked: {e}")