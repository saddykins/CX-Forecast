"""
CX Forecast: weekly forecast job (PySpark)
==========================================

Runs every Monday morning. It reads NO history: the forecast is the saved coefficients (from train_model.py)
applied to the calendar of the next 4 weeks.

    1. READ      the latest model version from cx_forecast.model_params, and the calendar
    2. FORECAST  each branch's total customer volume (all job types) for every open day in the next 4 weeks:
                 Monday level + day-of-week, payday, Ramadan, reopening and summer effects + trend,
                 with an 80% likely range, never below the branch's floor
    3. SAVE      add this Monday to the forecast log (one partition per run date; old weeks are never touched)

Hive tables (schema "cx_forecast" by default; change it with --schema):

    READS   cx_forecast.model_params   saved coefficients, one partition per model version (from train_model.py)
            cx_forecast.calendar       every day: is_open, is_ramadan (weekends and public holidays are closed)
    WRITES  cx_forecast.forecast_log   every forecast ever made, partitioned by run_date (grows each week)

The dashboard reads the view cx_forecast.v_forecast_vs_actual (created by train_model.py): the forecast log
plus region and actual customer volume from the KPI table, for runs made in the last 12 months.

Submit it with (example):

    spark-submit --master yarn --deploy-mode cluster --py-files python/forecast_model.py \\
        python/weekly_forecast_job.py --run-date 2026-12-07

Leave out --run-date and it uses this week's Monday.
Running it twice for the same Monday is safe: it replaces that Monday's forecasts.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta

import pandas as pd
from pyspark.sql import functions as F

from forecast_model import (ESTABLISHED_DAYS, LOG_COLUMNS, create_log_table, forecast_all, read_calendar,
                            spark_session)


def main() -> None:
    parser = argparse.ArgumentParser(description="CX Forecast weekly job")
    parser.add_argument("--run-date", help="The Monday to forecast from (YYYY-MM-DD). Default: this week's Monday.")
    parser.add_argument("--schema", default="cx_forecast", help="Hive schema for all tables")
    parser.add_argument("--calendar", help="Default: <schema>.calendar")
    args = parser.parse_args()
    schema = args.schema

    today = date.today()
    run_date = date.fromisoformat(args.run_date) if args.run_date else today - timedelta(days=today.weekday())
    if run_date.weekday() != 0:
        raise ValueError(f"--run-date must be a Monday, got {run_date:%A %d %B %Y}")

    spark = spark_session(f"cx-forecast-{run_date}")
    create_log_table(spark, schema)

    # 1. READ: the latest model version saved on or before the run date (a few rows per branch), and the calendar
    params_all = spark.table(f"{schema}.model_params").filter(F.col("model_version") <= F.lit(run_date))
    version = params_all.agg(F.max("model_version")).first()[0]
    if version is None:
        raise RuntimeError(f"No model saved on or before {run_date}: run train_model.py first.")
    params = params_all.filter(F.col("model_version") == F.lit(version)).toPandas()
    cal = read_calendar(spark, args.calendar or f"{schema}.calendar")

    # Reminders: new branches ready for their own model, an old model
    for r in params[params["model_type"] == "network_pattern"].itertuples():
        if (pd.Timestamp(run_date) - pd.Timestamp(r.opened_on)).days >= ESTABLISHED_DAYS:
            print(f"NOTE: {r.branch} has a full year of history now. A full training will give it its own model.")
    if (pd.Timestamp(run_date) - pd.Timestamp(version)).days > ESTABLISHED_DAYS:
        print(f"NOTE: the model ({version}) is over a year old. Consider a full training.")

    # 2. FORECAST: plain arithmetic on a few numbers per branch, done on the driver
    forecasts = forecast_all(params, run_date, cal)

    # 3. SAVE: this Monday's partition (insertInto matches columns by position; run_date is last)
    log_table = f"{schema}.forecast_log"
    (spark.createDataFrame(forecasts[LOG_COLUMNS], schema=spark.table(log_table).schema)
     .write.insertInto(log_table, overwrite=True))

    new = params[params["model_type"] == "network_pattern"]["branch"].tolist()
    print(f"Forecast made on {run_date} with model version {version}: {len(forecasts)} rows, "
          f"{forecasts['branch'].nunique()} branches x {forecasts['target_date'].nunique()} open days"
          + (f" (network pattern: {', '.join(new)})" if new else "") + ".")
    spark.stop()


if __name__ == "__main__":
    main()
