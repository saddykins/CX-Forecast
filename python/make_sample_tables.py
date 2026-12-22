"""
Builds data/sample_tables/: sample versions of the tables the production jobs write, from the synthetic
branch KPI data (data/kpi/), so the dashboard can be designed before the real Hive tables exist.

It replays production with the same code (forecast_model.py), without needing Spark:
    train_model.py           trained once on 8 December 2025 (a year of history, including Ramadan 2025)
    weekly_forecast_job.py   every Monday from 8 December 2025 to 30 November 2026, from the saved coefficients

    model_params.csv           the saved coefficients (one row per branch, plus the network pattern)
    v_forecast_vs_actual.csv   what the dashboard view returns: forecasts + region + actual customer volume,
                               runs from the last 12 months
"""

from pathlib import Path

import pandas as pd

from forecast_model import VIEW_MONTHS, branch_totals, forecast_all, prepare_calendar, train

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample_tables"
OUT.mkdir(parents=True, exist_ok=True)
TRAINED_ON, LAST_RUN = "2025-12-08", "2026-11-30"

kpi = pd.read_csv(ROOT / "data" / "kpi" / "branch_kpi.csv")
cal = prepare_calendar(pd.read_csv(ROOT / "data" / "kpi" / "uae_calendar.csv"))
totals = branch_totals(kpi)

# train_model.py: once
version = pd.Timestamp(TRAINED_ON).date()
params = train(totals, version, cal).assign(model_version=version)

# weekly_forecast_job.py: every Monday, no history read
runs = pd.date_range(TRAINED_ON, LAST_RUN, freq="7D")
log = pd.concat([forecast_all(params, r.date(), cal) for r in runs], ignore_index=True)

# The view: rolling 12 months of runs, plus region and actual customer volume (known up to the last run)
latest = runs[-1]
log = log[pd.to_datetime(log["run_date"]) > latest - pd.DateOffset(months=VIEW_MONTHS)]
regions = kpi.groupby("branch")["region"].first()
actual = totals[totals["date"] < latest].assign(target_date=lambda d: d["date"].dt.date)
view = log.merge(actual[["target_date", "branch", "visits"]].rename(columns={"visits": "actual"}),
                 on=["target_date", "branch"], how="left")
view["region"] = view["branch"].map(regions)
view["is_latest_run"] = (view["run_date"] == latest.date()).astype(int)
view["abs_miss"] = (view["actual"] - view["forecast"]).abs().round(2)
outside = (view["actual"] < view["likely_low"]) | (view["actual"] > view["likely_high"])
view["outside_range"] = outside.astype("Int64").where(view["actual"].notna())   # empty until the day has happened
view = view[["run_date", "target_date", "weeks_ahead", "is_latest_run", "region", "branch", "forecast",
             "likely_low", "likely_high", "model_type", "model_version", "actual", "abs_miss", "outside_range"]]

params.to_csv(OUT / "model_params.csv", index=False)
view.to_csv(OUT / "v_forecast_vs_actual.csv", index=False)
for f in sorted(OUT.glob("*.csv")):
    print(f"{f.name:28} {sum(1 for _ in open(f)) - 1:>7,} rows")
print(f"View: runs {view['run_date'].min()} to {view['run_date'].max()} ({view['run_date'].nunique()} Mondays), "
      f"{view['branch'].nunique()} branches")
