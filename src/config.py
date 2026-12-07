"""Runtime configuration for SolarSense decision-support features."""

from __future__ import annotations

import os


DEFAULT_GENERATION_ALERT_THRESHOLD_PCT = 15.0


def generation_alert_threshold_pct() -> float:
    """Read the alert threshold from the environment with a safe default.

    Set ``SOLARSENSE_GENERATION_ALERT_THRESHOLD_PCT`` (for example, ``20``)
    before starting the API to change the threshold without changing code.
    """
    raw_value = os.getenv("SOLARSENSE_GENERATION_ALERT_THRESHOLD_PCT", str(DEFAULT_GENERATION_ALERT_THRESHOLD_PCT))
    try:
        value = float(raw_value)
    except ValueError:
        return DEFAULT_GENERATION_ALERT_THRESHOLD_PCT
    return value if value > 0 else DEFAULT_GENERATION_ALERT_THRESHOLD_PCT
