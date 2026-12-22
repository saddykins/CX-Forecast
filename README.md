# CX Forecast

### 📊 [View the Tableau dashboard →](https://public.tableau.com/app/profile/sadia7899/viz/CXForecast/BranchForecast)

[![CX Forecast Tableau dashboard: last week's accuracy, the next 4 weeks of customer volume, and where the forecast misses most](images/tableau_dashboard.png)](https://public.tableau.com/app/profile/sadia7899/viz/CXForecast/BranchForecast)

The dashboard covers the 67-branch production pipeline ([how it works](#running-it-in-production), [how the workbook is built](tableau/README.md)).
The notebooks explain the method step by step on a smaller 10-branch dataset.

A rolling forecast of daily customer visits for 10 bank branches. It uses **multiple linear regression** on the calendar
(day of week, payday, holidays, season and trend), is tested by replaying history week by week with every forecast saved to a
forecast log, and is turned into a day-by-day staffing plan.

A companion to [CX Pulse](https://github.com/saddykins/CX-Pulse) (what drives customer satisfaction) and CX Momentum, using the same 10 branches.
The dataset is synthetic, with the true effects planted so every result can be checked.

## The three parts

| Part | Question | How regression helps | Notebook |
|---|---|---|---|
| 1 | What drives branch volume? | Measures how many visits each part of the calendar adds or removes | [01_what_drives_volume.ipynb](notebooks/01_what_drives_volume.ipynb) |
| 2 | How accurate is a rolling forecast? | Refits every week and forecasts 4 weeks ahead; saves all 260 forecasts to a log and measures WAPE, forecast value added, a horizon × origin grid, error over time and revision stability | [02_rolling_forecast.ipynb](notebooks/02_rolling_forecast.ipynb) |
| 3 | What does next month look like, and how many staff are needed? | Forecasts November 2026 with an 80% likely range and converts it into staff | [03_forecast_and_staffing.ipynb](notebooks/03_forecast_and_staffing.ipynb) |

Every notebook is written in plain English: what each step does, the code, what you see, and what it means for the bank.

## Results

| | |
|---|---|
| Daily ups and downs explained by the calendar | 94% (City Centre; 93–94% at every branch) |
| Biggest effects | Sunday −55% and Saturday −40% vs Monday, public holiday −58%, payday week +19%, trend −8% a year |
| Rolling forecast error (WAPE), 1–4 weeks ahead | **8.3%** of visits |
| "Same as last week" benchmark | 21.2% (forecast value added: −12.9 points) |
| Share of that gain from payday, holidays and season | 8.8 of the 12.9 points |
| Forecast stability | Same accuracy 1 to 4 weeks ahead; weekly revisions move a day's forecast by 0.4 visits; no drift over 6 months |
| Weakness found by the forecast log | Public holidays on a weekend were under-forecast by up to 18%; fixed in the production job with a minimum-visits floor |
| Forecast-based rota vs staffing every day for the busiest day | 28% fewer staff-days |

## Dataset

`data/branch_visits.csv`: one row per branch per day, 1 January 2024 to 31 October 2026 (10,350 rows).

| Column | Description |
|---|---|
| `date`, `branch` | Day and branch (same 10 branches as CX Pulse) |
| `day_of_week` | Mon to Sun |
| `payday_week` | 1 from the 25th of the month onwards |
| `public_holiday` | 1 on a public holiday |
| `summer`, `december` | 1 in July–August / December |
| `years_since_start` | Time since 1 January 2024, in years (captures the trend) |
| `visits` | Customer visits that day |

`data/forecast_log.csv` is the forecast memory written by notebook 02: one row per forecast run (`run_date`), target day, branch and
`weeks_ahead`, with the `actual` and four methods' forecasts (same as last week, average of last 4 weeks, basic regression, full regression).

`data/true_effects.json` holds the planted recipe: each effect as a share of the branch's normal Monday volume.

## Running it in production

The production pipeline works on the bank's data shape: one row per day × branch × job type (TELLER, CSA, PBA)
with customer volume, wait times, SLA results and agents. It forecasts **each branch's total daily customer
volume** for every open day in the next 4 weeks.

[python/generate_branch_kpi.py](python/generate_branch_kpi.py) creates synthetic data in that shape for 67 branches
in four regions, December 2024 to November 2026 (`data/kpi/branch_kpi.csv`, 100,701 rows), with the UAE calendar
(`data/kpi/uae_calendar.csv`): open Monday to Friday 9:00–18:00, 9:30–13:30 in Ramadan, closed on weekends and
public holidays. Wait times and % within SLA come from an Erlang C queue, so they move with volume, agents and
opening hours. The volume recipe is planted in `data/kpi/true_effects.json`; the model recovers every effect exactly
(Ramadan −35%, Friday −18%, payday +18%, first day back after Eid or National Day +25%, summer −15%, trend −6% a year).
Ramadan and public holiday dates for 2024–2026 are the official UAE ones; 2027 dates are estimates until announced.

Two PySpark jobs share the model code in [python/forecast_model.py](python/forecast_model.py).

**1. Training: once, then only when needed.** [python/train_model.py](python/train_model.py) is the only job that
reads history, and only a **rolling 24 months** (the 24 months before `--as-of`). It adds up each branch's customer
volume over job types, fits every branch (Monday level, Tuesday–Friday, payday, Ramadan, reopening, summer and trend,
plus the day-to-day scatter and a floor) and saves the coefficients to `cx_forecast.model_params` as a new model version.

```bash
spark-submit --py-files python/forecast_model.py python/train_model.py --as-of 2026-12-07                          # full training
spark-submit --py-files python/forecast_model.py python/train_model.py --as-of 2026-12-07 --add-branch "Riverbend"  # new branch
```

A full training is needed again only when % off stays above about 12% for a few weeks, when a new branch reaches a
full year, or once a year to refresh the trend and the latest Ramadan. Trained once, the model stayed at 10% off per
day (5% per week) over the following 51 weekly runs, including a Ramadan it had seen only once before.

**2. Weekly forecast: every Monday.** [python/weekly_forecast_job.py](python/weekly_forecast_job.py) reads **no
history**: only the latest `model_params` version and the calendar. It applies the coefficients to the open days of
the next 4 weeks and adds one partition to the forecast log. Rerunning a Monday replaces that partition.

```bash
spark-submit --py-files python/forecast_model.py python/weekly_forecast_job.py --run-date 2026-12-07
```

| Hive object | Grain (one row per…) | |
|---|---|---|
| `cx_forecast.branch_kpi` | date × branch × job type | the bank's KPI table, read by the training job only |
| `cx_forecast.calendar` | day: `is_open`, `is_ramadan`, `holiday_name` | input, must run at least 4 weeks ahead |
| `cx_forecast.model_params` | model version × branch | written by the training job |
| `cx_forecast.forecast_log` | run date × open day × branch | written by the weekly job (incl. `model_type`, `model_version`) |
| `cx_forecast.v_forecast_vs_actual` | same as the log, plus region, actual customer volume and an `outside_range` flag, for runs from the **last 12 months** (rolling) | view the dashboard reads |

**New branches.** A branch under a year old hasn't seen a Ramadan or a summer, so `--add-branch` gives it the
**network pattern** (one regression on all established branches, each scaled to its own level) applied to its own
level from its first days, as a new model version that leaves every other branch unchanged. Tested with a made-up
branch: 6% off the true expected volume after 3 open days, 0.7% after 2 weeks.

**Accuracy alarm.** The weekly job reads no actuals, so accuracy is watched from the view, for example a scheduled
query on `SUM(abs_miss) / SUM(actual)` for last week's `weeks_ahead = 1` rows, alerting above 12%.

[python/test_forecast_model.py](python/test_forecast_model.py) tests the model code (8 tests).
`data/sample_tables/` holds sample `model_params` and view outputs, built by
[python/make_sample_tables.py](python/make_sample_tables.py): trained once on 8 December 2025, then every Monday to
30 November 2026 forecast from the saved coefficients.

## Run it

```bash
cd CX-Forecast
python3 -m venv .venv
.venv/bin/pip install pandas numpy statsmodels matplotlib seaborn jupyter nbformat nbconvert
.venv/bin/python python/01_generate_visits.py   # regenerate the data (optional)
.venv/bin/jupyter lab notebooks/
```
