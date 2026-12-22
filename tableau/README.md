# Branch Forecast dashboard in Tableau

**[View it on Tableau Public](https://public.tableau.com/app/profile/sadia7899/viz/CXForecast/BranchForecast)**

![CX Forecast dashboard](../images/tableau_dashboard.png)

`Branch Forecast edit.twbx` is the finished CX Forecast dashboard: one 16:9 dashboard (1600 × 900, Tableau's PowerPoint size) that shows last week's accuracy, the next 4 weeks of customer volume and where the forecast misses most. Open it in Tableau Desktop or Tableau Public. The data is packaged inside the file.

```
┌──────────────────────────────────────────────────────────────────────────┐
│ CX Forecast                                         [Run] [Region] [Branch]│
│ Last week the forecast was 9.8% off. Next week: 22,266 customers ...     │
├──────────┬──────────┬──────────┬──────────┬──────────────────────────────┤
│ % off    │ Outside  │ Customers│ Next week│ Next 4 weeks                 │
├──────────┴──────────┴──────────┴──────────┴──────────────────────────────┤
│ Calendar strip: last week's actual vs its forecast, the next 4 weeks,    │
│ Ramadan shaded gold, weekends and public holidays shaded grey            │
├────────────────────────┬─────────────────────────┬───────────────────────┤
│ Next week by branch    │ % off by region         │ Furthest off,         │
│ (teal heatmap)         │ (4 panels + network)    │ last 12 weeks (claret)│
└────────────────────────┴─────────────────────────┴───────────────────────┘
```

## How it is built

**One flat table.** The workbook's data is a single Tableau extract, made from [`v_forecast_vs_actual.csv`](../data/sample_tables/v_forecast_vs_actual.csv) and [`uae_calendar.csv`](../data/kpi/uae_calendar.csv), with two kinds of row:

| `row_type` | Rows | What they carry |
|---|---|---|
| `forecast` | every row of `v_forecast_vs_actual` | run date, day, branch, region, forecast, likely range, actual, miss |
| `calendar` | one per day, open or closed | `is_open`, `is_ramadan`, the holiday name on its first day |

The calendar rows are what let the strip show weekends, Eid and National Day as grey gaps, and shade Ramadan. They have no branch and never count in a figure.

**Parameters, not filters.** Run date, Region and Branch are parameters. Every figure is a calculated field such as:

```
// Is last week: the run a week earlier, forecasting 1 week ahead
[In selection] AND [weeks_ahead] = 1 AND [run_date] = DATEADD('day', -7, [Run date])

// % off last week: total miss over total actual, never an average of percentages
SUM(IF [Is last week] THEN [abs_miss] END) / SUM(IF [Is last week] THEN [actual] END)
```

A normal filter on region or branch would also remove the calendar rows. A parameter only changes the calculations, so the closed days stay on the strip.

**Change lines in two colours.** Each scoreboard figure has a *better* field and a *worse* field, for example `% off better` and `% off worse`. Only one of them has a value at a time. The *better* one is drawn in teal and the *worse* one in claret, so the line under each figure takes the right colour.

**The calendar strip** has two axes on one chart:
- the lines: last week's actual, the forecast made the week before, the latest forecast and its likely range
- see-through bars coloured by `Day type` (Ramadan or closed)

Lines break across closed days instead of joining over them. Each holiday's name sits above its first closed day.

## Check it

With **Run date** 30 Nov 2026, Region and Branch `All`, the dashboard shows:

| Figure | Value |
|---|---|
| % off last week | 9.8% |
| Outside likely range | 25.4% |
| Customers last week | 39,528 |
| Next week | 22,266 over 3 open days (National Day closes 2 and 3 Dec) |
| Next 4 weeks | 127,327 |

Pick **9 Mar 2026** to see Ramadan shaded gold, the Eid al-Fitr gap and the rush on the first day back.

## Publish

In Tableau Public: **File > Save to Tableau Public**.

## In production

The production dashboard reads the Hive view `cx_forecast.v_forecast_vs_actual` and the table `cx_forecast.calendar`. To give it the same flat shape, union the two in a custom SQL data source:
- forecast rows with `row_type = 'forecast'`
- calendar rows with `row_type = 'calendar'` and the forecast columns null

Then use **Data > Replace Data Source**: every calculated field keeps working. Schedule the extract to refresh after the Monday forecast job.
