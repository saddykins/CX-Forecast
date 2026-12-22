# CX Forecast

**How many customers will walk into each branch next week?** This project answers that, every Monday, for 67 bank branches.

### 📊 [See the Tableau dashboard →](https://public.tableau.com/app/profile/sadia7899/viz/CXForecast/BranchForecast)

[![CX Forecast Tableau dashboard: last week's accuracy, the next 4 weeks of customer volume, and where the forecast misses most](images/tableau_dashboard.png)](https://public.tableau.com/app/profile/sadia7899/viz/CXForecast/BranchForecast)

## Why bother?

- Too few staff = long queues and unhappy customers.
- Too many staff = money spent on people waiting for customers.
- Know the crowd in advance, staff for it. That's it.

## The idea in one line

**Branch visits follow the calendar.** Mondays are busy, payday is busier, Ramadan is quieter, holidays are closed.
Learn how much each of those moves the numbers, then apply it to the weeks ahead.

No crystal ball. Just regression. 🔮➡️📈

## How it works (no jargon)

1. **Learn the pattern:** look back at 2 years of visits and work out what each day type adds or takes away.
   - e.g. "Ramadan days get 35% fewer customers"
2. **Save the recipe:** store those numbers in a table, once.
3. **Forecast every Monday:** apply the recipe to the next 4 weeks. No need to re-read 2 years of data each time.
4. **Check the score:** when the real numbers come in, compare them with what we said. Every forecast is kept, so nothing gets swept under the rug.

## How it works (with jargon)

- **Model:** multiple linear regression (OLS), one per branch
- **Inputs:** day of week, payday, Ramadan, first day back after a holiday, summer, trend
- **Accuracy measure:** % off = total miss ÷ total actual customers (WAPE)
- **Likely range:** 80% of days should land inside it
- **Production:** two PySpark jobs writing Hive tables (details [below](#running-it-in-production))

## Results

| What | Number |
|---|---|
| Forecast off by, per day | **10%** |
| Forecast off by, per week | **5%** |
| Weekly runs from one training | 51, including a Ramadan it had only seen once |
| Effects the model found vs the ones planted | all of them, spot on (see [Is the data real?](#is-the-data-real)) |
| A brand-new branch, after 2 weeks | 0.7% off |

## What's on the dashboard

| Part | What it tells you |
|---|---|
| Top line | Last week's miss and next week's customers, in one sentence |
| 5 score cards | % off, days outside the likely range, customers last week, next week, next 4 weeks |
| Calendar strip | Last week's actual vs forecast, then the next 4 weeks. Gold = Ramadan, grey = closed |
| Next week by branch | Heatmap of the 12 busiest branches, day by day |
| % off by region | One small chart per region, with the whole network as a dashed line |
| Furthest off | The branches the model finds hardest, last 12 weeks |

More on how it's built: [tableau/README.md](tableau/README.md)

## Is the data real?

**No.** It's synthetic, on purpose.

- Real bank data stays at the bank.
- The fake data has the answers planted in it (e.g. "Ramadan = −35%"), so you can check the model finds them. It does.
- It copies the real shape: one row per day × branch × job type (Teller, CSA, PBA), with volume, wait times, SLA and agents.
- 67 branches, 4 regions, December 2024 to November 2026.
- Open Monday to Friday, 9:00–18:00. Ramadan hours 9:30–13:30. Closed weekends and public holidays.
- Ramadan and holiday dates for 2024–2026 are the official UAE ones. 2027 dates are estimates until announced.

| Planted effect | Size |
|---|---|
| Ramadan | −35% |
| Friday | −18% |
| Payday week | +18% |
| First day back after Eid or National Day | +25% |
| Summer | −15% |
| Trend | −6% a year |

## Running it in production

Two jobs. One learns, one forecasts.

### 1. Training: once, then only when needed

[python/train_model.py](python/train_model.py)

- The **only** job that reads history, and only the last **24 months**.
- Adds up each branch's customers across job types.
- Fits one model per branch and saves the numbers to `cx_forecast.model_params`.

```bash
spark-submit --py-files python/forecast_model.py python/train_model.py --as-of 2026-12-07                          # full training
spark-submit --py-files python/forecast_model.py python/train_model.py --as-of 2026-12-07 --add-branch "Riverbend"  # add a new branch
```

Retrain when:
- % off stays above 12% for a few weeks
- a new branch turns 1 year old
- once a year, to catch the latest Ramadan and trend

### 2. Weekly forecast: every Monday

[python/weekly_forecast_job.py](python/weekly_forecast_job.py)

- Reads **no history**. Just the saved model and the calendar.
- Forecasts every open day in the next 4 weeks.
- Adds that Monday's forecasts to the log. Rerun a Monday and it replaces them, no duplicates.

```bash
spark-submit --py-files python/forecast_model.py python/weekly_forecast_job.py --run-date 2026-12-07
```

### The tables

| Table | One row per | What it's for |
|---|---|---|
| `cx_forecast.branch_kpi` | day × branch × job type | The bank's KPI data. Only training reads it |
| `cx_forecast.calendar` | day | Open or closed, Ramadan or not, holiday name. Must cover 4 weeks ahead |
| `cx_forecast.model_params` | model version × branch | The saved recipe |
| `cx_forecast.forecast_log` | run date × day × branch | Every forecast ever made |
| `cx_forecast.v_forecast_vs_actual` | same as the log | Forecast + what actually happened, last 12 months. The dashboard reads this |

### New branches

- A new branch hasn't lived through a Ramadan or a summer yet, so it can't learn its own pattern.
- Fix: borrow the **network's pattern** and scale it to the new branch's size.
- Other branches aren't touched.
- Tested on a made-up branch: 6% off after 3 days, 0.7% after 2 weeks.

### Accuracy alarm

- The Monday job doesn't look at actuals, so keep an eye on accuracy from the view.
- e.g. a scheduled query on last week's `SUM(abs_miss) / SUM(actual)`, alert above 12%.

## The notebooks: the method, step by step

Same method on a smaller, simpler dataset (10 branches), written in plain English.

| # | Question | Notebook |
|---|---|---|
| 1 | What drives branch visits? | [01_what_drives_volume.ipynb](notebooks/01_what_drives_volume.ipynb) |
| 2 | Does the forecast actually hold up, week after week? | [02_rolling_forecast.ipynb](notebooks/02_rolling_forecast.ipynb) |
| 3 | What does next month look like, and how many staff do we need? | [03_forecast_and_staffing.ipynb](notebooks/03_forecast_and_staffing.ipynb) |

What they found:
- The calendar explains **94%** of the daily ups and downs.
- The forecast is **8.3%** off, against **21.2%** for "same as last week". Way better than guessing.
- Just as good 4 weeks out as 1 week out.
- Weekend holidays were under-forecast by up to 18%. Fixed in production with a minimum-visits floor.
- Staffing to the forecast instead of the busiest day = **28% fewer staff-days**.

## What's in the folder

| Path | What |
|---|---|
| `python/forecast_model.py` | The model code both jobs share |
| `python/train_model.py`, `python/weekly_forecast_job.py` | The two production jobs |
| `python/test_forecast_model.py` | 8 tests that check the model finds the planted effects |
| `python/generate_branch_kpi.py` | Makes the 67-branch synthetic data |
| `python/make_sample_tables.py` | Makes sample outputs: trained once on 8 Dec 2025, then forecast every Monday to 30 Nov 2026 |
| `python/01_generate_visits.py` | Makes the 10-branch data for the notebooks |
| `data/kpi/` | 67-branch data, UAE calendar, planted effects |
| `data/sample_tables/` | Sample `model_params` and `v_forecast_vs_actual` |
| `data/` (top level) | 10-branch data and forecast log for the notebooks |
| `tableau/` | The dashboard workbook |

## Run it

```bash
cd CX-Forecast
python3 -m venv .venv
.venv/bin/pip install pandas numpy statsmodels matplotlib seaborn jupyter nbformat nbconvert
.venv/bin/python python/test_forecast_model.py   # run the tests
.venv/bin/jupyter lab notebooks/                 # open the notebooks
```

Part of a series with [CX Pulse](https://github.com/saddykins/CX-Pulse) (what drives customer satisfaction) and CX Momentum.
