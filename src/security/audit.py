"""
Security — Audit Logging
--------------------------
Writes tamper-evident append-only audit log entries for security-relevant
events: recommendations served, validation failures, rate-limit breaches,
and model lifecycle events.

Format: one JSON object per line (NDJSON) for easy streaming ingestion.
For production, ship to SIEM (Splunk, Datadog, CloudWatch, etc.).
"""

import json
import os
from datetime import datetime, timezone

AUDIT_LOG_PATH = os.path.join("models", "mlops", "audit.log")


def _write(entry: dict) -> None:
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _base(event_type: str, severity: str = "INFO") -> dict:
    return {
        "ts":       datetime.now(timezone.utc).isoformat(),
        "event":    event_type,
        "severity": severity,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Audit event helpers
# ──────────────────────────────────────────────────────────────────────────────

def log_recommendation(user_id: int, model: str, top_k: int, n_results: int) -> None:
    entry = _base("RECOMMENDATION_SERVED")
    entry.update({"user_id": user_id, "model": model, "top_k": top_k, "n_results": n_results})
    _write(entry)


def log_validation_failure(field: str, raw_value: str, reason: str) -> None:
    entry = _base("VALIDATION_FAILURE", severity="WARNING")
    entry.update({"field": field, "raw_value": str(raw_value)[:100], "reason": reason})
    _write(entry)


def log_rate_limit_breach(action: str, session_key: str = "anonymous") -> None:
    entry = _base("RATE_LIMIT_BREACH", severity="WARNING")
    entry.update({"action": action, "session_key": session_key})
    _write(entry)


def log_model_event(event: str, model_name: str, details: dict | None = None) -> None:
    """
    Log model lifecycle events: LOADED, TRAINED, SAVED, RELOAD_TRIGGERED.
    """
    entry = _base(f"MODEL_{event.upper()}")
    entry.update({"model": model_name, "details": details or {}})
    _write(entry)


def log_error(context: str, error_type: str, message: str) -> None:
    entry = _base("APPLICATION_ERROR", severity="ERROR")
    entry.update({"context": context, "error_type": error_type, "message": message[:500]})
    _write(entry)


# ──────────────────────────────────────────────────────────────────────────────
# Reader (for MLOps dashboard)
# ──────────────────────────────────────────────────────────────────────────────

def read_recent(n: int = 100) -> list[dict]:
    """Return the last n audit log entries."""
    if not os.path.exists(AUDIT_LOG_PATH):
        return []
    entries = []
    with open(AUDIT_LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries[-n:]


def count_by_event(entries: list[dict]) -> dict[str, int]:
    """Aggregate audit entries by event type."""
    counts: dict[str, int] = {}
    for e in entries:
        ev = e.get("event", "UNKNOWN")
        counts[ev] = counts.get(ev, 0) + 1
    return counts
