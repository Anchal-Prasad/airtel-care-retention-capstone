import os
import re
import pandas as pd

os.makedirs("outputs", exist_ok=True)
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    if text is None or not str(text).strip():
        return "empty"
    s = str(text)
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(p in low for p in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.timestamps = [t for t in self.timestamps if t > cutoff]
        if len(self.timestamps) < self.max_calls:
            self.timestamps.append(timestamp)
            return True
        return False


def main():
    gt = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    g_rows = []
    for _, row in gt.iterrows():
        got = guard(row["text"])
        g_rows.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "got": got,
            "pass": got == row["expected"],
        })
    g_df = pd.DataFrame(g_rows)
    g_df.to_csv("outputs/guard_results.csv", index=False)

    rl = RateLimiter(max_calls=10, window_seconds=60)
    ts_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = [{"index": i, "timestamp": t, "allowed": rl.allow(t)} for i, t in enumerate(ts_list)]
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)

    print("E3 Guards complete. Passed:", int(g_df["pass"].sum()), "/", len(g_df))


if __name__ == "__main__":
    main()