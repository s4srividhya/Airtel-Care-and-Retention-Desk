"""Part E3: stop bad input before it reaches the model, and limit how often it can be called."""
import os
import re

import pandas as pd

MAX_CHARS = 300
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7}", flags=re.DOTALL)  # one character, then the same one 7 more times


def guard(text):
    """Return the first rule that matches, in this order, or 'allow'."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:  # counted exactly as typed
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most max_calls in any window of window_seconds."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        # Keep only the allowed calls inside (timestamp - window, timestamp].
        start = timestamp - self.window_seconds
        self.allowed_times = [t for t in self.allowed_times if t > start]
        if len(self.allowed_times) >= self.max_calls:
            return False  # a denied call is not recorded
        self.allowed_times.append(timestamp)
        return True


def main():
    os.makedirs("outputs", exist_ok=True)

    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)  # keeps the empty input as ""
    results = tests[["test_id", "expected"]].copy()
    results["got"] = [guard(text) for text in tests["text"]]
    results["pass"] = [str(a == b).lower() for a, b in zip(results["expected"], results["got"])]
    results.to_csv("outputs/guard_results.csv", index=False)
    print(results.to_string(index=False))

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rows = [(i, t, str(limiter.allow(t)).lower()) for i, t in enumerate(timestamps)]
    limits = pd.DataFrame(rows, columns=["index", "timestamp", "allowed"])
    limits.to_csv("outputs/rate_limit_results.csv", index=False)
    print("\n" + limits.to_string(index=False))


if __name__ == "__main__":
    main()
