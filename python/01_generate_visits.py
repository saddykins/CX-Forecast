"""
CX Forecast — synthetic daily branch visit generator.

Creates one row per branch per day with the number of customer visits, plus the
calendar facts that drive it (day of week, payday week, public holiday, season).

The true "volume recipe" is planted on purpose and saved to
data/true_effects.json, so the regression's estimates are checked against it.
Effects are stated as a share of each branch's normal Monday volume, so a big
branch gains more visits from the same effect than a small one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
START, END = "2024-01-01", "2026-10-31"

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Same 10 branches as CX Pulse. Base = visits on a normal Monday at the start of 2024.
BRANCH_BASE = {
    "City Centre": 420, "Harbour": 380, "Northgate": 340, "Riverside": 300, "Old Town": 280,
    "Parkside": 260, "Westfield": 240, "Hillview": 200, "Lakeside": 170, "Meadow": 140,
}

# ---------------------------------------------------------------------------
# The planted "truth", as a share of the branch's base volume
# ---------------------------------------------------------------------------
TRUE_EFFECTS = {
    "day_of_week": {             # compared with Monday, the busiest day
        "Mon": 0.00, "Tue": -0.12, "Wed": -0.15, "Thu": -0.10,
        "Fri": -0.05, "Sat": -0.40, "Sun": -0.55,
    },
    "payday_week": 0.18,         # days 25 onwards in the month: salaries arrive
    "public_holiday": -0.60,     # most customers stay away
    "summer": -0.15,             # July and August: people travel
    "december": 0.10,            # year-end rush
    "trend_per_year": -0.08,     # steady shift from branches to the App
    "noise_sd": 0.06,            # day-to-day randomness
}

# Public holidays (fixed dates, repeated every year)
HOLIDAYS = ["01-01", "05-01", "08-15", "12-02", "12-25"]


def generate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END, freq="D")
    t = TRUE_EFFECTS

    cal = pd.DataFrame({"date": dates})
    cal["day_of_week"] = cal["date"].dt.strftime("%a")
    cal["payday_week"] = (cal["date"].dt.day >= 25).astype(int)
    cal["public_holiday"] = cal["date"].dt.strftime("%m-%d").isin(HOLIDAYS).astype(int)
    cal["summer"] = cal["date"].dt.month.isin([7, 8]).astype(int)
    cal["december"] = (cal["date"].dt.month == 12).astype(int)
    cal["years_since_start"] = ((cal["date"] - pd.Timestamp(START)).dt.days / 365.25).round(4)

    share = (
        1
        + cal["day_of_week"].map(t["day_of_week"])
        + t["payday_week"] * cal["payday_week"]
        + t["public_holiday"] * cal["public_holiday"]
        + t["summer"] * cal["summer"]
        + t["december"] * cal["december"]
        + t["trend_per_year"] * cal["years_since_start"]
    )

    frames = []
    for branch, base in BRANCH_BASE.items():
        b = cal.copy()
        b.insert(1, "branch", branch)
        noise = rng.normal(0, t["noise_sd"], len(b))
        # A branch is never completely empty: at least 10% of its base volume walks in
        b["visits"] = np.round(base * np.maximum(share + noise, 0.10)).astype(int)
        frames.append(b)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = generate()
    out = DATA_DIR / "branch_visits.csv"
    df.to_csv(out, index=False)
    (DATA_DIR / "true_effects.json").write_text(json.dumps(
        {"branch_base": BRANCH_BASE, "effects": TRUE_EFFECTS, "holidays": HOLIDAYS}, indent=2))
    print(f"Wrote {len(df):,} rows ({df['date'].nunique()} days x {df['branch'].nunique()} branches) to {out}")
    print(df.groupby("branch")["visits"].mean().round(0).sort_values(ascending=False))
