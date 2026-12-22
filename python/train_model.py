"""
CX Forecast: training job (PySpark). Run once, then only when the model needs refreshing or a branch opens.

This is the only job that reads history, and only the 24 months before --as-of (rolling). It adds up each
branch's customer volume over all job types per day, fits every branch, and saves the coefficients to
cx_forecast.model_params as a new model version (a partition); the weekly job uses the latest version.

    Full training (all branches):
        spark-submit --py-files python/forecast_model.py python/train_model.py --as-of 2026-12-07

    Add a new branch to the current model (reads only that branch's rows):
        spark-submit --py-files python/forecast_model.py python/train_model.py --as-of 2026-12-07 --add-branch "Riverbend"

When to run a full training again:
    - % off stays above about 12% for a few weeks (customer behaviour has changed), or
    - a branch on the network pattern reaches a full year (the weekly job prints a reminder), or
    - once a year, to refresh the trend and the latest Ramadan.

Branches with a full year of history get their own regression. Younger ones use the network pattern
(the calendar pattern of all established branches) scaled to their own level.

Hive tables (schema "cx_forecast" by default):
    READS   branch_kpi (date, region, branch, job_type, customer_volume, ...), the bank's daily KPI table
            calendar (date, is_open, is_ramadan, holiday_name): every day, past and the coming weeks
    WRITES  model_params, partitioned by model_version
    CREATES forecast_log and the view v_forecast_vs_actual if they don't exist yet
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta

from pyspark.sql import functions as F

from forecast_model import (NETWORK, PARAM_COLUMNS, TRAIN_MONTHS, add_branch, create_log_table, create_params_table,
                            create_view, read, read_calendar, spark_session, train, train_window)


def main() -> None:
    parser = argparse.ArgumentParser(description="CX Forecast training job")
    parser.add_argument("--as-of", help="Train on the 24 months before this day (YYYY-MM-DD). Default: today.")
    parser.add_argument("--add-branch", help="Add (or refit) one branch in the current model, instead of a full training")
    parser.add_argument("--schema", default="cx_forecast")
    parser.add_argument("--kpi", help="The daily branch KPI table. Default: <schema>.branch_kpi")
    parser.add_argument("--calendar", help="Default: <schema>.calendar")
    args = parser.parse_args()
    schema = args.schema
    kpi_source = args.kpi or f"{schema}.branch_kpi"
    as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()

    spark = spark_session(f"cx-forecast-train-{as_of}")
    create_params_table(spark, schema)
    create_log_table(spark, schema)
    if "/" not in kpi_source:
        create_view(spark, schema, kpi_source)
    cal = read_calendar(spark, args.calendar or f"{schema}.calendar")
    params_table = f"{schema}.model_params"

    # Rolling 24 months: only the days from 24 months before --as-of up to the day before it are read,
    # and only the columns the model needs, added up over job types
    start, end = train_window(as_of)
    kpi = (read(spark, kpi_source)
           .select(F.to_date("date").alias("date"), "branch", F.col("customer_volume").cast("double"))
           .filter((F.col("date") >= F.lit(start)) & (F.col("date") < F.lit(end))))
    print(f"Reading customer volume from {start} to {end - timedelta(days=1)} ({TRAIN_MONTHS} months).")

    if args.add_branch:
        current = spark.table(params_table)
        latest = current.agg(F.max("model_version")).first()[0]
        if latest is None:
            raise RuntimeError("No model saved yet: run a full training first.")
        params = current.filter(F.col("model_version") == F.lit(latest)).toPandas().drop(columns="model_version")
        mine = (kpi.filter(F.col("branch") == args.add_branch)
                .groupBy("date", "branch").agg(F.sum("customer_volume").alias("visits")).toPandas())
        if mine.empty:
            raise RuntimeError(f"No customer volume for {args.add_branch} before {as_of}.")
        new = add_branch(params, mine, as_of, cal)
        print(f"Added {args.add_branch} to model version {latest}, saved as version {as_of}.")
    else:
        # Daily branch totals are small (about 250 open days per branch per year), so fitting runs on the driver
        totals = kpi.groupBy("date", "branch").agg(F.sum("customer_volume").alias("visits")).toPandas()
        new = train(totals, as_of, cal)
        print(f"Trained model version {as_of} on {totals['date'].min()} to {totals['date'].max()}, "
              f"{totals['branch'].nunique()} branches.")

    new["model_version"] = as_of
    out = spark.createDataFrame(new[PARAM_COLUMNS].astype({"history_days": "int32"}),
                                schema=spark.table(params_table).schema)
    out.write.insertInto(params_table, overwrite=True)   # replaces only this version's partition
    shown = new[new["branch"] != NETWORK].sort_values("branch")
    for r in (shown if args.add_branch is None else shown[shown["branch"] == args.add_branch]).itertuples():
        print(f"  {r.branch:<24} {r.model_type:<16} Monday level {r.intercept:7.1f}  scatter {r.resid_sd:5.1f}  ({r.note})")
    spark.stop()


if __name__ == "__main__":
    main()
