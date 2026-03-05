"""
Security — Input Validation & Sanitisation
-------------------------------------------
All user-facing inputs pass through this module before reaching model code.
Prevents injection, path traversal, out-of-bounds access, and type confusion.
"""

import re
import html
from typing import Any


# ──────────────────────────────────────────────────────────────────────────────
# Constants (enterprise tuning via env or config)
# ──────────────────────────────────────────────────────────────────────────────

MAX_TOP_K         = 100
MIN_TOP_K         = 1
MAX_WEIGHT_VALUE  = 1.0
MIN_WEIGHT_VALUE  = 0.0
MAX_MODEL_NAME_LEN = 32
_SAFE_NAME_RE     = re.compile(r"^[a-zA-Z0-9_\-]+$")


# ──────────────────────────────────────────────────────────────────────────────
# Validators
# ──────────────────────────────────────────────────────────────────────────────

def validate_user_id(raw: Any, n_users: int) -> int:
    """
    Validate and return a clean integer user ID.

    Raises
    ------
    ValueError  On type mismatch, out-of-range, or overflow.
    """
    try:
        uid = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"user_id must be an integer; received {type(raw).__name__!r}")

    if uid < 0:
        raise ValueError(f"user_id must be ≥ 0; received {uid}")
    if uid >= n_users:
        raise ValueError(
            f"user_id {uid} out of range — dataset has {n_users:,} users (0–{n_users - 1})"
        )
    return uid


def validate_top_k(raw: Any) -> int:
    """Validate the top-K recommendation count."""
    try:
        k = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"top_k must be an integer; received {type(raw).__name__!r}")

    if k < MIN_TOP_K:
        raise ValueError(f"top_k must be ≥ {MIN_TOP_K}")
    if k > MAX_TOP_K:
        raise ValueError(f"top_k must be ≤ {MAX_TOP_K}; received {k}")
    return k


def validate_weights(bpr_w: Any, ucf_w: Any, icf_w: Any) -> tuple[float, float, float]:
    """
    Validate hybrid ensemble weights.
    Returns normalised (bpr, ucf, icf) floats summing to 1.0.
    """
    weights = {}
    for name, val in [("bpr_weight", bpr_w), ("user_cf_weight", ucf_w), ("item_cf_weight", icf_w)]:
        try:
            w = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric")
        if w < MIN_WEIGHT_VALUE:
            raise ValueError(f"{name} must be ≥ 0")
        if w > MAX_WEIGHT_VALUE:
            raise ValueError(f"{name} must be ≤ 1")
        weights[name] = w

    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one weight must be > 0")

    # Normalise
    return (
        weights["bpr_weight"] / total,
        weights["user_cf_weight"] / total,
        weights["item_cf_weight"] / total,
    )


def sanitise_model_name(raw: Any) -> str:
    """
    Sanitise a model name string.
    Prevents path traversal and injection in filenames / log keys.
    """
    name = html.escape(str(raw).strip())
    if len(name) > MAX_MODEL_NAME_LEN:
        raise ValueError(f"model_name exceeds {MAX_MODEL_NAME_LEN} characters")
    if not _SAFE_NAME_RE.match(name):
        raise ValueError(
            "model_name may only contain letters, digits, underscores, and hyphens"
        )
    return name


def sanitise_free_text(raw: Any, max_len: int = 256) -> str:
    """
    Escape and truncate a free-text string (e.g. search queries).
    Prevents XSS if text is ever rendered as HTML.
    """
    text = html.escape(str(raw).strip())
    return text[:max_len]
