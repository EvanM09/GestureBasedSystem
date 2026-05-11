from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Optional

def summarize_debug_log(log_path: Path) -> None:
    if not log_path.exists():
        raise RuntimeError(f"Debug log not found: {log_path}")

    rows = 0
    first_timestamp: Optional[float] = None
    last_timestamp: Optional[float] = None
    tracking_frames = 0
    pointer_frames = 0
    low_light_frames = 0
    raw_counts: Counter[str] = Counter()
    stable_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    blocked_counts: Counter[str] = Counter()
    stable_confidence_total = 0.0

    with log_path.open("r", newline="", encoding="utf-8") as log_file:
        reader = csv.DictReader(log_file)
        for row in reader:
            rows += 1
            timestamp_text = row.get("timestamp_monotonic", "")
            try:
                timestamp = float(timestamp_text)
            except ValueError:
                timestamp = None

            if timestamp is not None:
                first_timestamp = timestamp if first_timestamp is None else first_timestamp
                last_timestamp = timestamp

            if row.get("tracking") == "1":
                tracking_frames += 1
            if row.get("pointer_active") == "1":
                pointer_frames += 1
            if row.get("low_light_boost") == "1":
                low_light_frames += 1

            raw_counts[row.get("raw_gesture", "UNKNOWN") or "UNKNOWN"] += 1
            stable_counts[row.get("stable_gesture", "UNKNOWN") or "UNKNOWN"] += 1

            try:
                stable_confidence_total += float(row.get("stable_confidence", "0") or 0)
            except ValueError:
                pass

            if row.get("action_executed") == "1":
                action_counts[row.get("action_id", "UNKNOWN") or "UNKNOWN"] += 1

            blocked_reason = row.get("blocked_reason", "")
            if blocked_reason:
                blocked_counts[blocked_reason] += 1

    duration = 0.0
    if first_timestamp is not None and last_timestamp is not None:
        duration = max(0.0, last_timestamp - first_timestamp)

    print(f"Evaluation summary for {log_path}")
    print(f"Rows sampled:       {rows}")
    print(f"Approx duration:    {duration:.1f}s")
    print(f"Tracking coverage:  {_percent(tracking_frames, rows)}")
    print(f"Pointer active:     {_percent(pointer_frames, rows)}")
    print(f"Low-light boost:    {_percent(low_light_frames, rows)}")
    print(f"Avg stable confidence: {(stable_confidence_total / rows if rows else 0.0):.2f}")
    print()
    print("Stable gestures:")
    for gesture, count in stable_counts.most_common():
        print(f"  {gesture:12s} {count:5d}  {_percent(count, rows)}")
    print()
    print("Executed actions:")
    if action_counts:
        for action_id, count in action_counts.most_common():
            print(f"  {action_id:16s} {count:5d}")
    else:
        print("  None")
    print()
    print("Blocked actions:")
    if blocked_counts:
        for reason, count in blocked_counts.most_common():
            print(f"  {reason:16s} {count:5d}")
    else:
        print("  None")


def _percent(value: int, total: int) -> str:
    if total <= 0:
        return "0.0%"
    return f"{(value / total) * 100:.1f}%"
