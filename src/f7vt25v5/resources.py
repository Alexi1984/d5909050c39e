"""Optional deployment limits, in bytes and seconds."""
import math
import os


def storage_blockers(estimated_bytes, free_bytes):
    reserve = int(os.environ.get("FLOW_MIN_FREE_BYTES", "0"))
    maximum = int(os.environ.get("FLOW_MAX_OUTPUT_BYTES", "0"))
    if min(estimated_bytes, free_bytes, reserve, maximum) < 0:
        raise ValueError("Storage sizes must be nonnegative")
    issues = []
    if maximum and estimated_bytes > maximum:
        issues.append("output_exceeds_limit")
    if free_bytes - estimated_bytes < reserve:
        issues.append("insufficient_free_space")
    return issues


def time_limit_seconds():
    value = float(os.environ.get("FLOW_TIME_LIMIT_SECONDS", "inf"))
    if math.isnan(value) or value <= 0:
        raise ValueError("Time limit must be positive")
    return value
