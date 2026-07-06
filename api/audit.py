# api/audit.py
"""
Audit log writer and retrieval helpers.
Separated from main.py so the audit logic can be imported
by any module that needs to log events — rule engine, scoring,
manual review — without importing the entire FastAPI app.

Why a dedicated audit module?
  In credit underwriting, the audit log is not optional infrastructure.
  It is the primary artifact regulators inspect. RBI's guidelines require:
    - Every credit decision stored with reason, timestamp, and actor
    - Decisions retrievable on demand for up to 7 years
    - Tamper-evidence: no delete or update operations on audit records

  Separating audit logic from route logic enforces this — no route
  can "forget" to log by accident. They import _log_event and call it.

  In production: audit records write to an append-only PostgreSQL table
  with a trigger that blocks UPDATE and DELETE at the DB level.
  Here we use an in-memory list with the same interface.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional, Any
from enum import Enum


# ── Event types ───────────────────────────────────────────────────────────────
# Fixed vocabulary for event_type field.
# Using an enum prevents typos like "ml_score" vs "ML_SCORE" that break
# filtering queries and dashboard aggregations.

class AuditEventType(str, Enum):
    APPLICATION_SUBMITTED  = "APPLICATION_SUBMITTED"
    RULE_CHECK             = "RULE_CHECK"
    ML_SCORE               = "ML_SCORE"
    MANUAL_REVIEW          = "MANUAL_REVIEW"
    STATUS_CHANGE          = "STATUS_CHANGE"
    EXPLANATION_VIEWED     = "EXPLANATION_VIEWED"
    AUDIT_LOG_ACCESSED     = "AUDIT_LOG_ACCESSED"
    MODEL_PROMOTED         = "MODEL_PROMOTED"
    DRIFT_ALERT            = "DRIFT_ALERT"
    RULE_CONFIG_CHANGED    = "RULE_CONFIG_CHANGED"


# ── Audit record ──────────────────────────────────────────────────────────────

class AuditEvent:
    """
    A single immutable audit record.
    Once created, no fields can be modified — enforced by __setattr__.

    Why immutability?
      A mutable audit record is a liability. If code can modify
      a stored event after the fact, so can a bad actor with DB access.
      Immutability at the application layer is a second line of defence
      behind the DB-level trigger.
    """

    __slots__ = (
        "record_id", "applicant_id", "timestamp", "event_type",
        "actor_id", "actor_role", "payload", "_frozen",
    )

    def __init__(
        self,
        applicant_id: str,
        event_type: AuditEventType,
        actor_id: str,
        actor_role: str,
        payload: Optional[dict] = None,
    ):
        object.__setattr__(self, "_frozen", False)
        object.__setattr__(self, "record_id",    str(uuid.uuid4()))
        object.__setattr__(self, "applicant_id", applicant_id)
        object.__setattr__(self, "timestamp",    datetime.now(timezone.utc).isoformat())
        object.__setattr__(self, "event_type",   event_type.value)
        object.__setattr__(self, "actor_id",     actor_id)
        object.__setattr__(self, "actor_role",   actor_role)
        object.__setattr__(self, "payload",      payload or {})
        object.__setattr__(self, "_frozen",      True)

    def __setattr__(self, name: str, value: Any):
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"AuditEvent is immutable. Cannot set '{name}' after creation."
            )
        object.__setattr__(self, name, value)

    def to_dict(self) -> dict:
        return {
            "record_id":    self.record_id,
            "applicant_id": self.applicant_id,
            "timestamp":    self.timestamp,
            "event_type":   self.event_type,
            "actor_id":     self.actor_id,
            "actor_role":   self.actor_role,
            **self.payload,
        }


# ── Audit store ───────────────────────────────────────────────────────────────

class AuditStore:
    """
    Append-only in-memory audit store.
    Interface mirrors what a PostgreSQL implementation would expose,
    so swapping to a real DB requires changing only this class.

    Production implementation:
      - SQLAlchemy with PostgreSQL
      - DB-level trigger: BEFORE UPDATE OR DELETE → RAISE EXCEPTION
      - Partitioned by month for query performance
      - S3 archival after 90 days, retained for 7 years (RBI requirement)
    """

    def __init__(self):
        self._records: list[AuditEvent] = []

    def append(self, event: AuditEvent) -> AuditEvent:
        """
        Write an event. No update, no delete — ever.
        Returns the event for chaining or logging.
        """
        self._records.append(event)
        return event

    def get_by_applicant(self, applicant_id: str) -> list[dict]:
        """All events for one applicant, chronological order."""
        return [
            r.to_dict() for r in self._records
            if r.applicant_id == applicant_id
        ]

    def get_by_event_type(self, event_type: AuditEventType) -> list[dict]:
        """All events of a given type — used for drift monitoring and metrics."""
        return [
            r.to_dict() for r in self._records
            if r.event_type == event_type.value
        ]

    def get_by_actor(self, actor_id: str) -> list[dict]:
        """All events by a specific user — used for officer activity audit."""
        return [
            r.to_dict() for r in self._records
            if r.actor_id == actor_id
        ]

    def get_recent(self, n: int = 100) -> list[dict]:
        """Most recent n events across all applicants."""
        return [r.to_dict() for r in self._records[-n:]]

    def search(
        self,
        applicant_id: Optional[str] = None,
        event_type: Optional[AuditEventType] = None,
        actor_id: Optional[str] = None,
        from_timestamp: Optional[str] = None,
        to_timestamp: Optional[str] = None,
    ) -> list[dict]:
        """
        Filtered search across the audit log.
        In production: translates to a parameterized SQL WHERE clause.
        """
        results = self._records

        if applicant_id:
            results = [r for r in results if r.applicant_id == applicant_id]
        if event_type:
            results = [r for r in results if r.event_type == event_type.value]
        if actor_id:
            results = [r for r in results if r.actor_id == actor_id]
        if from_timestamp:
            results = [r for r in results if r.timestamp >= from_timestamp]
        if to_timestamp:
            results = [r for r in results if r.timestamp <= to_timestamp]

        return [r.to_dict() for r in results]

    def summary(self) -> dict:
        """
        Aggregate counts by event type.
        Used by the Streamlit dashboard and /metrics endpoint.
        """
        counts: dict[str, int] = {}
        for r in self._records:
            counts[r.event_type] = counts.get(r.event_type, 0) + 1

        total = len(self._records)
        unique_applicants = len({r.applicant_id for r in self._records})
        unique_actors = len({r.actor_id for r in self._records})

        return {
            "total_events":       total,
            "unique_applicants":  unique_applicants,
            "unique_actors":      unique_actors,
            "events_by_type":     counts,
        }

    def __len__(self) -> int:
        return len(self._records)


# ── Module-level singleton ────────────────────────────────────────────────────
# Shared across the entire application — imported by main.py, monitoring, etc.
# In production: replace with a SQLAlchemy session factory.

_audit_store = AuditStore()


def get_audit_store() -> AuditStore:
    """FastAPI dependency — returns the shared audit store."""
    return _audit_store


# ── Convenience writer ────────────────────────────────────────────────────────

def log_event(
    applicant_id: str,
    event_type: AuditEventType,
    actor_id: str,
    actor_role: str,
    **payload_kwargs,
) -> AuditEvent:
    """
    Single function every module calls to write an audit event.
    Keeps the call site clean — no need to construct AuditEvent directly.

    Usage:
        from api.audit import log_event, AuditEventType

        log_event(
            applicant_id="APP001234",
            event_type=AuditEventType.ML_SCORE,
            actor_id=user.user_id,
            actor_role=user.role.value,
            decision="APPROVED",
            default_probability=0.12,
            model_version="v1.0",
            summary="Low risk — auto approved.",
        )
    """
    event = AuditEvent(
        applicant_id=applicant_id,
        event_type=event_type,
        actor_id=actor_id,
        actor_role=actor_role,
        payload=payload_kwargs,
    )
    return _audit_store.append(event)


# ── Compliance report builder ─────────────────────────────────────────────────

def build_compliance_report(applicant_id: str) -> dict:
    """
    Generate a compliance report for one applicant — the document a
    regulator or applicant's lawyer would request under DPDP/RBI guidelines.

    Contains:
      - Full chronological event trail
      - All decisions and their reasons
      - All actors who accessed the record
      - All model versions used
      - Any manual overrides with their rationale
    """
    events = _audit_store.get_by_applicant(applicant_id)

    if not events:
        return {
            "applicant_id": applicant_id,
            "error": "No records found for this applicant.",
        }

    decisions = [
        e for e in events
        if e.get("decision") and e["event_type"] in (
            AuditEventType.ML_SCORE.value,
            AuditEventType.MANUAL_REVIEW.value,
        )
    ]

    overrides = [
        e for e in events
        if e["event_type"] == AuditEventType.MANUAL_REVIEW.value
    ]

    rule_checks = [
        e for e in events
        if e["event_type"] == AuditEventType.RULE_CHECK.value
    ]

    accessed_by = list({e["actor_id"] for e in events})
    model_versions_used = list({
        e.get("model_version") for e in events
        if e.get("model_version")
    })

    final_decision = decisions[-1].get("decision") if decisions else "PENDING"

    return {
        "applicant_id":        applicant_id,
        "report_generated_at": datetime.now(timezone.utc).isoformat(),
        "report_type":         "DPDP_COMPLIANCE_REPORT",
        "total_events":        len(events),
        "final_decision":      final_decision,
        "rule_checks":         rule_checks,
        "decisions":           decisions,
        "manual_overrides":    overrides,
        "accessed_by":         accessed_by,
        "model_versions_used": model_versions_used,
        "full_event_trail":    events,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("── Audit module smoke test ──\n")

    # Write a sequence of events for one applicant
    log_event("APP001234", AuditEventType.APPLICATION_SUBMITTED,
              "USR001", "applicant",
              summary="Application submitted via portal")

    log_event("APP001234", AuditEventType.RULE_CHECK,
              "USR002", "loan_officer",
              rule_outcome="PASS",
              triggered_rules=[],
              summary="All rules passed.")

    log_event("APP001234", AuditEventType.ML_SCORE,
              "USR002", "loan_officer",
              decision="MANUAL_REVIEW",
              default_probability=0.31,
              risk_band="MEDIUM",
              model_version="v1.0",
              summary="Medium risk — referred for manual review.")

    log_event("APP001234", AuditEventType.MANUAL_REVIEW,
              "USR002", "loan_officer",
              decision="APPROVED",
              summary="Officer approved: stable PSU employment, temporary score dip.",
              override_amount=1_500_000,
              override_rate=12.5)

    # Retrieve and display
    store = get_audit_store()
    events = store.get_by_applicant("APP001234")

    print(f"Events for APP001234: {len(events)}")
    for e in events:
        print(f"  [{e['timestamp'][:19]}] {e['event_type']:<30} "
              f"actor={e['actor_id']}  "
              f"{e.get('summary', '')[:60]}")

    # Immutability test
    event = AuditEvent(
        applicant_id="TEST",
        event_type=AuditEventType.ML_SCORE,
        actor_id="USR001",
        actor_role="loan_officer",
    )
    try:
        event.decision = "APPROVED"   # should raise
    except AttributeError as ex:
        print(f"\nImmutability enforced: {ex}")

    # Compliance report
    report = build_compliance_report("APP001234")
    print(f"\nCompliance report for APP001234:")
    print(f"  Final decision:  {report['final_decision']}")
    print(f"  Total events:    {report['total_events']}")
    print(f"  Manual overrides: {len(report['manual_overrides'])}")
    print(f"  Accessed by:     {report['accessed_by']}")

    print(f"\nAudit store summary: {store.summary()}")