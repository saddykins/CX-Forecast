"""
CX Forecast: the model, shared by the training job and the weekly forecast job.

    train_model.py          reads the branch KPI history ONCE (rolling 24 months), fits every branch,
                            saves the coefficients to cx_forecast.model_params
    weekly_forecast_job.py  reads ONLY cx_forecast.model_params and cx_forecast.calendar, writes the forecast log

What is forecast: each branch's total daily customer volume (all job types added up), for every open day
in the next 4 weeks. A forecast needs no past visits: it is the saved coefficients applied to the calendar.

    volume = Monday level + Tuesday..Friday effect + payday effect (25th onwards) + Ramadan effect
             + reopening effect (first open day after 3+ closed days) + summer effect + trend x years

Branches are closed on weekends and public holidays, so those days have no rows and no forecast.
The pandas functions have no Spark dependency and are tested directly (test_forecast_model.py);
the Hive helpers at the bottom are used by both Spark jobs.
"""

from __future__ import annotations

import math
from datetime import date
from statistics import NormalDist

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

try:
    from pyspark.sql import functions as F
except ImportError:   # the pandas part works without Spark
    F = None

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
HORIZON_DAYS = 28            # forecast 4 weeks ahead (open days only)
LIKELY_RANGE = 0.80          # "likely range" = 8 times out of 10
TREND_START = pd.Timestamp("2024-01-01")   # fixed, so the trend means the same thing in every model
ESTABLISHED_DAYS = 365       # a branch gets its own regression once it has a full year (every season, Ramadan)
LEVEL_WINDOW_DAYS = 56       # a new branch's level is measured on its last 8 weeks (or fewer, if it's younger)
REOPEN_AFTER_CLOSED_DAYS = 3 # "reopening" = first open day after this many closed days in a row (Eid, National Day)
TRAIN_MONTHS = 24            # training reads only the 24 months before its as-of date (rolling)
VIEW_MONTHS = 12             # the dashboard view shows runs from the last 12 months; the log keeps all history
NETWORK = "*network*"        # model_params row holding the network pattern (relative units)

FORMULA = ("visits ~ C(day_of_week, Treatment('Mon')) + payday_week + ramadan + reopening"
           " + summer + years_since_start")
COEFS = ["intercept", "tue", "wed", "thu", "fri", "payday_week", "ramadan", "reopening", "summer", "years_since_start"]
DAY_COEF = {"Tue": "tue", "Wed": "wed", "Thu": "thu", "Fri": "fri"}
FLAGS = ["payday_week", "ramadan", "reopening", "summer", "years_since_start"]

PARAM_COLUMNS = ["branch", "model_type", *COEFS, "resid_sd", "floor",
                 "opened_on", "fitted_on", "history_days", "note", "model_version"]   # model_version last: partition
LOG_COLUMNS = ["branch", "target_date", "weeks_ahead", "forecast", "likely_low", "likely_high",
               "model_type", "model_version", "run_date"]                            # run_date last: partition


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def prepare_calendar(cal: pd.DataFrame) -> pd.DataFrame:
    """The calendar table (date, is_open, is_ramadan, ...) with the closed-days-in-a-row count the model needs."""
    cal = cal.assign(date=pd.to_datetime(cal["date"])).sort_values("date").reset_index(drop=True)
    run, closed_before = 0, []
    for open_ in cal["is_open"].astype(int):
        closed_before.append(run)
        run = 0 if open_ else run + 1
    cal["closed_days_before"] = closed_before
    return cal


def add_calendar(days: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Turn a date column into the calendar facts the model uses. `cal` comes from prepare_calendar()."""
    days = days.assign(date=pd.to_datetime(days["date"]))
    facts = cal[["date", "is_ramadan", "closed_days_before"]]
    out = days.merge(facts, on="date", how="left", validate="many_to_one")
    if out["is_ramadan"].isna().any():
        missing = out.loc[out["is_ramadan"].isna(), "date"]
        raise ValueError(f"The calendar has no entry for {missing.min():%Y-%m-%d} to {missing.max():%Y-%m-%d}")
    d = out["date"]
    out["day_of_week"] = d.dt.strftime("%a")
    out["payday_week"] = (d.dt.day >= 25).astype(int)
    out["ramadan"] = out["is_ramadan"].astype(int)
    out["reopening"] = (out["closed_days_before"] >= REOPEN_AFTER_CLOSED_DAYS).astype(int)
    out["summer"] = d.dt.month.isin([7, 8]).astype(int)
    out["years_since_start"] = (d - TREND_START).dt.days / 365.25
    return out.drop(columns=["is_ramadan", "closed_days_before"])


def _coefs_from_fit(params: pd.Series) -> dict:
    """statsmodels' names ("C(day_of_week, Treatment('Mon'))[T.Fri]") to model_params columns ("fri")."""
    out = {c: 0.0 for c in COEFS}
    for name, value in params.items():
        if name == "Intercept":
            out["intercept"] = float(value)
        elif "[T." in name:
            out[DAY_COEF[name.split("[T.")[1].rstrip("]")]] = float(value)
        elif name in out:
            out[name] = float(value)
    return out


def apply_coefs(coefs: dict, days: pd.DataFrame) -> np.ndarray:
    """The recipe: coefficients x calendar facts, added up. `days` has gone through add_calendar()."""
    total = np.full(len(days), coefs["intercept"], dtype=float)
    for day, col in DAY_COEF.items():
        total += coefs[col] * (days["day_of_week"] == day).values
    for col in FLAGS:
        total += coefs[col] * days[col].values
    return total


def branch_totals(kpi: pd.DataFrame) -> pd.DataFrame:
    """The bank's KPI rows (date x branch x job type) to daily branch totals (date, branch, visits)."""
    return (kpi.assign(date=pd.to_datetime(kpi["date"]))
            .groupby(["date", "branch"], as_index=False)["customer_volume"].sum()
            .rename(columns={"customer_volume": "visits"}))


# ---------------------------------------------------------------------------
# Training (reads history; run once, or when a branch is added)
# ---------------------------------------------------------------------------
def train_window(as_of: date) -> tuple[date, date]:
    """The days training reads: the 24 months before as_of (as_of itself excluded)."""
    end = pd.Timestamp(as_of)
    return (end - pd.DateOffset(months=TRAIN_MONTHS)).date(), end.date()


def in_window(df: pd.DataFrame, as_of: date) -> pd.DataFrame:
    start, end = train_window(as_of)
    d = pd.to_datetime(df["date"])
    return df[(d >= pd.Timestamp(start)) & (d < pd.Timestamp(end))]


def fit_network_pattern(totals: pd.DataFrame, as_of: date, cal: pd.DataFrame) -> dict | None:
    """
    The calendar pattern shared by all established branches, for branches too new to have their own model.

    Calendar effects are about the same SHARE of a branch's normal level everywhere, so each established branch's
    visits are divided by its own average over the last 8 weeks, and one regression on all of them gives the
    pattern in relative units. Returns a model_params row, or None if no branch is established yet.
    """
    t = totals.assign(date=pd.to_datetime(totals["date"]))
    as_of = pd.Timestamp(as_of)
    opened = t.groupby("branch")["date"].transform("min")
    est = t[(as_of - opened).dt.days >= ESTABLISHED_DAYS].copy()
    if est.empty:
        return None
    recent_mean = est[est["date"] >= as_of - pd.Timedelta(days=LEVEL_WINDOW_DAYS)].groupby("branch")["visits"].mean()
    est["visits"] = est["visits"] / est["branch"].map(recent_mean)
    fit = smf.ols(FORMULA, data=add_calendar(est, cal)).fit()
    return {"branch": NETWORK, "model_type": "pattern", **_coefs_from_fit(fit.params),
            "resid_sd": float(np.sqrt(fit.scale)), "floor": float(est["visits"].min()),
            "opened_on": None, "fitted_on": as_of.date(), "history_days": int(est["date"].nunique()),
            "note": f"network pattern from {est['branch'].nunique()} established branches"}


def fit_branch(history: pd.DataFrame, as_of: date, cal: pd.DataFrame, pattern: dict | None) -> dict:
    """
    One branch's model_params row. history: its daily total visits (date, branch, visits), open days before as_of.
    A branch with a full year gets its own regression; a younger one gets the network pattern scaled to its level.
    """
    branch = history["branch"].iloc[0]
    h = add_calendar(history, cal).sort_values("date")
    as_of = pd.Timestamp(as_of)
    opened = h["date"].min()
    row = {"branch": branch, "opened_on": opened.date(), "fitted_on": as_of.date(), "history_days": int(h["date"].nunique())}

    if (as_of - opened).days >= ESTABLISHED_DAYS:
        fit = smf.ols(FORMULA, data=h).fit()
        return {**row, "model_type": "own", **_coefs_from_fit(fit.params), "resid_sd": float(np.sqrt(fit.scale)),
                # Safety net: never forecast below the quietest open day in the history used
                "floor": float(h["visits"].min()), "note": "own regression"}

    if pattern is None:
        raise RuntimeError(f"{branch} is under a year old and there is no network pattern to borrow.")
    recent = h[h["date"] >= as_of - pd.Timedelta(days=LEVEL_WINDOW_DAYS)]
    level = float(recent["visits"].sum() / apply_coefs(pattern, recent).sum())
    # Uncertainty = day-to-day noise + how well the level is known from only len(recent) days
    return {**row, "model_type": "network_pattern", **{c: level * pattern[c] for c in COEFS},
            "resid_sd": level * pattern["resid_sd"] * math.sqrt(1 + 1 / len(recent)),
            "floor": level * pattern["floor"], "note": f"network pattern x level from its first {len(recent)} open days"}


def train(totals: pd.DataFrame, as_of: date, cal: pd.DataFrame) -> pd.DataFrame:
    """Full training on the 24 months before as_of: the network pattern plus one row per branch."""
    past = in_window(totals, as_of)
    pattern = fit_network_pattern(past, as_of, cal)
    rows = [pattern] if pattern else []
    rows += [fit_branch(h, as_of, cal, pattern) for _, h in past.groupby("branch")]
    return pd.DataFrame(rows)


def add_branch(params: pd.DataFrame, history: pd.DataFrame, as_of: date, cal: pd.DataFrame) -> pd.DataFrame:
    """A new model version: the current rows, with this branch added (or refitted) from its own days only."""
    pattern = params[params["branch"] == NETWORK]
    if pattern.empty:
        raise RuntimeError("The current model has no network pattern; run a full training first.")
    row = fit_branch(in_window(history, as_of), as_of, cal, pattern.iloc[0].to_dict())
    row["note"] = f"added on {pd.Timestamp(as_of):%Y-%m-%d}: " + row["note"]
    return pd.concat([params[params["branch"] != row["branch"]], pd.DataFrame([row])], ignore_index=True)


# ---------------------------------------------------------------------------
# Forecasting (weekly; reads no history)
# ---------------------------------------------------------------------------
def open_days(run_date: date, cal: pd.DataFrame) -> pd.DataFrame:
    """The open days in the 4 weeks from run_date, with their calendar facts."""
    run = pd.Timestamp(run_date)
    window = cal[(cal["date"] >= run) & (cal["date"] < run + pd.Timedelta(days=HORIZON_DAYS))]
    if len(window) < HORIZON_DAYS:
        raise ValueError(f"The calendar doesn't cover the 4 weeks from {run:%Y-%m-%d}: extend it.")
    return add_calendar(window[window["is_open"].astype(int) == 1][["date"]], cal)


def forecast_from_params(p: dict, days: pd.DataFrame, run_date: date) -> pd.DataFrame:
    """One branch's forecast for the given open days, from its model_params row."""
    z = NormalDist().inv_cdf(0.5 + LIKELY_RANGE / 2)
    forecast = np.maximum(apply_coefs(p, days), p["floor"])
    run = pd.Timestamp(run_date)
    return pd.DataFrame({
        "branch": p["branch"], "target_date": days["date"].dt.date.values,
        "weeks_ahead": ((days["date"] - run).dt.days // 7 + 1).astype("int32").values,
        "forecast": forecast.round(2), "likely_low": np.clip(forecast - z * p["resid_sd"], 0, None).round(2),
        "likely_high": (forecast + z * p["resid_sd"]).round(2),
        "model_type": p["model_type"], "model_version": p["model_version"], "run_date": run.date(),
    })[LOG_COLUMNS]


def forecast_all(params: pd.DataFrame, run_date: date, cal: pd.DataFrame) -> pd.DataFrame:
    """Every branch in the model (the network pattern row is not a branch)."""
    days = open_days(run_date, cal)
    branches = params[params["branch"] != NETWORK]
    return pd.concat([forecast_from_params(p, days, run_date) for p in branches.to_dict("records")], ignore_index=True)


# ---------------------------------------------------------------------------
# Hive helpers (both Spark jobs)
# ---------------------------------------------------------------------------
def read(spark, source: str):
    """A Hive table name (schema.table) or, for testing, a .csv file / Parquet folder."""
    if source.endswith(".csv"):
        return spark.read.csv(source, header=True, inferSchema=True)
    if "/" in source:
        return spark.read.parquet(source)
    return spark.table(source)


def read_calendar(spark, source: str) -> pd.DataFrame:
    df = read(spark, source).select(F.to_date("date").alias("date"), F.col("is_open").cast("int"),
                                    F.col("is_ramadan").cast("int"))
    return prepare_calendar(df.toPandas())


def create_params_table(spark, schema: str) -> None:
    spark.sql(f"CREATE DATABASE IF NOT EXISTS {schema}")
    coef_cols = ",\n".join(f"            {c:<17} DOUBLE" for c in COEFS)
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {schema}.model_params (
            branch            STRING  COMMENT 'Branch name, or *network* for the shared pattern (relative units)',
            model_type        STRING  COMMENT 'own, network_pattern, or pattern for the *network* row',
{coef_cols},
            resid_sd          DOUBLE  COMMENT 'Typical day-to-day scatter around the forecast, in customers',
            floor             DOUBLE  COMMENT 'The forecast never goes below this',
            opened_on         DATE    COMMENT 'First day of data used: the opening date for a branch opened inside the 24-month window',
            fitted_on         DATE    COMMENT 'Day this row was fitted (data before it was used)',
            history_days      INT     COMMENT 'Open days of history the row was fitted on',
            note              STRING
        )
        COMMENT 'CX Forecast: saved model coefficients. Each model version is a partition; the weekly job uses the latest.'
        PARTITIONED BY (model_version DATE COMMENT 'Day this version of the model was saved')
        STORED AS PARQUET
    """)


def create_log_table(spark, schema: str) -> None:
    spark.sql(f"CREATE DATABASE IF NOT EXISTS {schema}")
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {schema}.forecast_log (
            branch         STRING  COMMENT 'Branch name',
            target_date    DATE    COMMENT 'The open day being forecast',
            weeks_ahead    INT     COMMENT '1 = the week starting run_date, up to 4',
            forecast       DOUBLE  COMMENT 'Expected customer volume (all job types)',
            likely_low     DOUBLE  COMMENT 'Low end of the 80% likely range',
            likely_high    DOUBLE  COMMENT 'High end of the 80% likely range',
            model_type     STRING  COMMENT 'own = regression on this branch; network_pattern = branch under a year old',
            model_version  DATE    COMMENT 'The model_params version that made this forecast'
        )
        COMMENT 'CX Forecast: every forecast ever made. Never edited, only added to.'
        PARTITIONED BY (run_date DATE COMMENT 'The Monday the forecast was made')
        STORED AS PARQUET
    """)


def create_view(spark, schema: str, kpi_source: str) -> None:
    """The one view the dashboard reads: forecasts + region + actual customer volume, runs from the last 12 months."""
    spark.sql(f"""
        CREATE OR REPLACE VIEW {schema}.v_forecast_vs_actual AS
        WITH actuals AS (
            SELECT `date`, branch, SUM(customer_volume) AS actual
            FROM {kpi_source} GROUP BY `date`, branch
        ),
        regions AS (
            SELECT branch, MAX(region) AS region FROM {kpi_source} GROUP BY branch
        )
        SELECT l.run_date,
               l.target_date,
               l.weeks_ahead,
               CASE WHEN l.run_date = m.latest_run THEN 1 ELSE 0 END AS is_latest_run,
               r.region,
               l.branch,
               l.forecast,
               l.likely_low,
               l.likely_high,
               l.model_type,
               l.model_version,
               a.actual,
               ABS(a.actual - l.forecast)  AS abs_miss,
               -- 1 = a real miss: actual fell outside the 80% likely range; NULL = hasn't happened yet
               CASE WHEN a.actual IS NULL THEN NULL
                    WHEN a.actual < l.likely_low OR a.actual > l.likely_high THEN 1
                    ELSE 0 END             AS outside_range
        FROM {schema}.forecast_log l
        CROSS JOIN (SELECT MAX(run_date) AS latest_run FROM {schema}.forecast_log) m
        LEFT JOIN regions r ON r.branch = l.branch
        LEFT JOIN actuals a ON a.branch = l.branch AND a.`date` = l.target_date
        -- Rolling 12 months: only runs made in the year up to the latest one (the log itself keeps everything)
        WHERE l.run_date > ADD_MONTHS(m.latest_run, -{VIEW_MONTHS})
    """)


def spark_session(app: str):
    from pyspark.sql import SparkSession
    return (SparkSession.builder.appName(app)
            # Writing a partition replaces only that partition (one run date / one model version), never the table
            .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
            .config("hive.exec.dynamic.partition", "true")
            .config("hive.exec.dynamic.partition.mode", "nonstrict")
            .enableHiveSupport()
            .getOrCreate())
