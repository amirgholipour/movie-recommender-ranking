"""
Security — Session-Based Rate Limiter
---------------------------------------
Tracks requests per Streamlit session using st.session_state.
No external dependency; works on Streamlit Cloud.

For production, replace with Redis-backed token bucket or sliding window
(e.g., using `redis-py` with a TTL key per user/IP).
"""

import time
import streamlit as st


# Default policy (can be overridden at call-site)
DEFAULT_MAX_REQUESTS  = 60    # requests per window
DEFAULT_WINDOW_SECS   = 60    # sliding window duration (seconds)


def check_rate_limit(
    action: str = "default",
    max_requests: int = DEFAULT_MAX_REQUESTS,
    window_secs:  int = DEFAULT_WINDOW_SECS,
) -> tuple[bool, int, float]:
    """
    Check whether the current session has exceeded the rate limit.

    Uses a sliding-window counter stored in st.session_state.

    Parameters
    ----------
    action : str
        Logical action name (supports separate limits per action).
    max_requests : int
        Maximum number of allowed requests per window.
    window_secs : int
        Window duration in seconds.

    Returns
    -------
    allowed : bool
        True if the request is within limits.
    remaining : int
        Requests remaining in the current window.
    wait_secs : float
        Seconds until the window resets (0 if allowed).
    """
    key_ts    = f"_rl_timestamps_{action}"
    now       = time.monotonic()
    cutoff    = now - window_secs

    # Initialise or retrieve the timestamp queue
    if key_ts not in st.session_state:
        st.session_state[key_ts] = []

    # Evict timestamps outside the current window
    st.session_state[key_ts] = [
        t for t in st.session_state[key_ts] if t > cutoff
    ]
    window_count = len(st.session_state[key_ts])

    if window_count >= max_requests:
        oldest    = min(st.session_state[key_ts])
        wait_secs = window_secs - (now - oldest)
        return False, 0, max(0.0, wait_secs)

    # Record this request
    st.session_state[key_ts].append(now)
    remaining = max_requests - (window_count + 1)
    return True, remaining, 0.0


def rate_limit_guard(
    action: str = "default",
    max_requests: int = DEFAULT_MAX_REQUESTS,
    window_secs:  int = DEFAULT_WINDOW_SECS,
) -> None:
    """
    Convenience wrapper: calls check_rate_limit and calls st.stop() with an
    error message if the limit is exceeded.
    """
    allowed, remaining, wait = check_rate_limit(action, max_requests, window_secs)
    if not allowed:
        st.error(
            f"Rate limit reached ({max_requests} requests / {window_secs}s). "
            f"Please wait {wait:.0f} seconds before retrying."
        )
        st.stop()
