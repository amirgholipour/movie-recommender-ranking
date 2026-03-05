"""
MLOps — Model Monitor
-----------------------
Tracks evaluation metrics across training runs, detects performance drift,
logs prediction requests, and surfaces health alerts.

Storage: JSON files under models/mlops/ (lightweight, no DB required).
For production, replace with PostgreSQL / InfluxDB / MLflow.
"""

import json
import os
import time
from datetime import datetime, timezone


MLOPS_DIR = os.path.join("models", "mlops")
METRICS_FILE     = os.path.join(MLOPS_DIR, "metrics_history.json")
PREDICTIONS_FILE = os.path.join(MLOPS_DIR, "predictions.json")
ALERTS_FILE      = os.path.join(MLOPS_DIR, "alerts.json")
HEALTH_FILE      = os.path.join(MLOPS_DIR, "health.json")


def _load(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def _save(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ──────────────────────────────────────────────────────────────────────────────
# Metrics logging
# ──────────────────────────────────────────────────────────────────────────────

def log_training_run(
    model_name: str,
    metrics: dict,
    hyperparams: dict | None = None,
    epoch: int | None = None,
    training_loss: list[float] | None = None,
) -> dict:
    """
    Persist evaluation metrics for a model training run.

    Parameters
    ----------
    model_name : str
        One of 'bpr', 'user_cf', 'item_cf', 'hybrid'.
    metrics : dict
        Evaluation metrics dict, e.g. {'precision@10': 0.31, ...}.
    hyperparams : dict | None
        Hyperparameters used for this run.
    epoch : int | None
        Final epoch number (BPR only).
    training_loss : list[float] | None
        Per-epoch BPR training loss values.

    Returns
    -------
    dict  The logged entry.
    """
    history = _load(METRICS_FILE, [])
    entry = {
        "run_id":         _next_run_id(history, model_name),
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "model":          model_name,
        "epoch":          epoch,
        "metrics":        metrics,
        "hyperparams":    hyperparams or {},
        "training_loss":  training_loss or [],
    }
    history.append(entry)
    _save(METRICS_FILE, history)
    return entry


def _next_run_id(history: list, model_name: str) -> int:
    run_ids = [e["run_id"] for e in history if e.get("model") == model_name]
    return (max(run_ids) + 1) if run_ids else 1


# ──────────────────────────────────────────────────────────────────────────────
# Prediction logging
# ──────────────────────────────────────────────────────────────────────────────

def log_prediction(
    user_id: int,
    model_name: str,
    top_k: int,
    response_ms: float,
    n_results: int,
) -> None:
    """Log a single inference request for latency and usage monitoring."""
    preds = _load(PREDICTIONS_FILE, [])
    preds.append({
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "user_id":     int(user_id),
        "model":       model_name,
        "top_k":       top_k,
        "response_ms": round(response_ms, 2),
        "n_results":   n_results,
    })
    # Rolling window: keep last 5 000 requests
    if len(preds) > 5_000:
        preds = preds[-5_000:]
    _save(PREDICTIONS_FILE, preds)


# ──────────────────────────────────────────────────────────────────────────────
# Drift detection
# ──────────────────────────────────────────────────────────────────────────────

def check_drift(
    model_name: str,
    current_metrics: dict,
    relative_threshold: float = 0.05,
) -> list[dict]:
    """
    Compare current metrics against the best historical run.
    Raises an alert dict for each metric that drops by more than threshold.

    Parameters
    ----------
    relative_threshold : float
        Relative drop (e.g. 0.05 = 5%) that triggers an alert.
    """
    history = _load(METRICS_FILE, [])
    past = [e for e in history if e.get("model") == model_name]
    if len(past) < 2:
        return []

    # Best value for each metric across all past runs (excluding current)
    best: dict[str, float] = {}
    for entry in past[:-1]:
        for k, v in entry.get("metrics", {}).items():
            if k not in best or v > best[k]:
                best[k] = v

    alerts = []
    for metric, current_val in current_metrics.items():
        if metric not in best:
            continue
        if best[metric] == 0:
            continue
        drop = (best[metric] - current_val) / best[metric]
        if drop > relative_threshold:
            severity = "CRITICAL" if drop > 0.15 else ("HIGH" if drop > 0.10 else "MEDIUM")
            alerts.append({
                "metric":   metric,
                "best":     round(best[metric], 4),
                "current":  round(current_val, 4),
                "drop_pct": round(drop * 100, 1),
                "severity": severity,
            })

    if alerts:
        _append_alerts(model_name, alerts)
    return alerts


def _append_alerts(model_name: str, alerts: list) -> None:
    all_alerts = _load(ALERTS_FILE, [])
    all_alerts.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model":     model_name,
        "alerts":    alerts,
    })
    _save(ALERTS_FILE, all_alerts)


# ──────────────────────────────────────────────────────────────────────────────
# Health snapshot
# ──────────────────────────────────────────────────────────────────────────────

def update_health(model_files: dict[str, str]) -> dict:
    """
    Record model file sizes and last-modified timestamps as a health snapshot.

    Parameters
    ----------
    model_files : dict[str, str]
        Mapping of model_name → file_path.
    """
    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "models": {},
    }
    for name, path in model_files.items():
        if os.path.exists(path):
            stat = os.stat(path)
            snapshot["models"][name] = {
                "path":          path,
                "size_kb":       round(stat.st_size / 1024, 1),
                "last_modified": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
                "status": "OK",
            }
        else:
            snapshot["models"][name] = {"status": "MISSING", "path": path}

    _save(HEALTH_FILE, snapshot)
    return snapshot


# ──────────────────────────────────────────────────────────────────────────────
# Dashboard data accessors
# ──────────────────────────────────────────────────────────────────────────────

def get_metrics_history(model_name: str | None = None) -> list[dict]:
    history = _load(METRICS_FILE, [])
    if model_name:
        return [e for e in history if e.get("model") == model_name]
    return history


def get_prediction_stats() -> dict:
    preds = _load(PREDICTIONS_FILE, [])
    if not preds:
        return {"total_requests": 0}

    rts = [p["response_ms"] for p in preds]
    by_model = {}
    for p in preds:
        m = p["model"]
        by_model.setdefault(m, []).append(p["response_ms"])

    return {
        "total_requests": len(preds),
        "avg_response_ms": round(sum(rts) / len(rts), 1),
        "p95_response_ms": round(sorted(rts)[int(len(rts) * 0.95)], 1),
        "max_response_ms": round(max(rts), 1),
        "requests_by_model": {
            m: {"count": len(v), "avg_ms": round(sum(v) / len(v), 1)}
            for m, v in by_model.items()
        },
        "recent_requests": preds[-20:][::-1],
    }


def get_alerts() -> list[dict]:
    return _load(ALERTS_FILE, [])


def get_health() -> dict:
    return _load(HEALTH_FILE, {})
