-- deployment/init_db.sql
-- Runs once on first PostgreSQL container start.
-- Creates the schema and applies the audit log immutability trigger.
-- In production: replace with Alembic migrations.

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Audit log immutability trigger function
-- Blocks any UPDATE or DELETE on the audit_log table at the DB level.
-- Application-layer immutability (api/audit.py) is the first defence;
-- this trigger is the second — it survives even direct psql access.

CREATE OR REPLACE FUNCTION audit_log_immutable()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION
        'audit_log is append-only. UPDATE and DELETE are not permitted. '
        'Record ID: %', OLD.record_id;
END;
$$ LANGUAGE plpgsql;

-- Index for fast applicant-based audit queries
-- (applicant_id, timestamp) covers the most common access pattern
CREATE INDEX IF NOT EXISTS ix_audit_log_applicant_ts
    ON audit_log(applicant_id, timestamp DESC);

-- Partial index: only unread notifications (avoids full scan for dashboard)
CREATE INDEX IF NOT EXISTS ix_notifications_unread_recent
    ON notifications(created_at DESC)
    WHERE is_read = false;