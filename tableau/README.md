# The Tableau dashboard

**[See it on Tableau Public →](https://public.tableau.com/app/profile/sadia7899/viz/CXForecast/BranchForecast)**

![CX Forecast dashboard](../images/tableau_dashboard.png)

- **File:** `Branch Forecast edit.twbx`. The data is packed inside, so it opens on its own.
- **Size:** 1600 × 900, the same shape as a PowerPoint slide.
- **Opens in:** Tableau Desktop or Tableau Public.

## How to read it

| Part | What it tells you |
|---|---|
| Top line | Last week's miss and next week's customers, in one sentence |
| Score cards | Each has a ▲ or ▼ vs the week before. Teal = good news, claret = bad news |
| Calendar strip | Black = what happened. Light teal = what we forecast for it. Dark teal = the next 4 weeks, with the likely range around it |
| Gold / grey bars | Gold = Ramadan. Grey = closed (weekend or holiday, name on top) |
| Next week by branch | Darker = busier |
| % off by region | Lower = better. Teal line = the region, dashed line = all branches |
| Furthest off | Darker claret = further off. The second number is how often the real count landed outside the likely range |

Pick a **Run date**, **Region** or **Branch** at the top and everything updates.

## How it's built

### One table, two kinds of row

| `row_type` | What's in it |
|---|---|
| `forecast` | Every row of [`v_forecast_vs_actual.csv`](../data/sample_tables/v_forecast_vs_actual.csv): forecast, likely range, actual, miss |
| `calendar` | One row per day from [`uae_calendar.csv`](../data/kpi/uae_calendar.csv): open or closed, Ramadan or not, holiday name |

- The calendar rows draw the grey and gold bars.
- They have no branch, so they never sneak into a number.

### Parameters, not filters

- Run date, Region and Branch are **parameters**.
- Why? A normal filter on branch would throw out the calendar rows too, and the closed days would vanish.
- A parameter only changes the maths, so the calendar stays put.

Every number is a calculated field, like these:

```
// Is last week: the run a week earlier, forecasting 1 week ahead
[In selection] AND [weeks_ahead] = 1 AND [run_date] = DATEADD('day', -7, [Run date])

// % off last week: total miss ÷ total actual. Never an average of percentages
SUM(IF [Is last week] THEN [abs_miss] END) / SUM(IF [Is last week] THEN [actual] END)
```

### Teal or claret?

- Each score card has two change fields, e.g. `% off better` and `% off worse`.
- Only one of them has a value at a time.
- `better` is coloured teal, `worse` is coloured claret. Whichever shows up brings its own colour.

### The calendar strip

- Two charts stacked on one axis: the lines, and see-through bars behind them.
- Lines break on closed days instead of joining across them. No customers, no line.

## Check the numbers

Set **Run date** to 30 Nov 2026, Region and Branch to `All`:

| Card | Should say |
|---|---|
| % off last week | 9.8% |
| Outside likely range | 25.4% |
| Customers last week | 39,528 |
| Next week | 22,266 over 3 open days (National Day closes 2 and 3 Dec) |
| Next 4 weeks | 127,327 |

Want to see Ramadan? Pick **9 Mar 2026**: gold days, the Eid gap, then the rush on the first day back.

## Hooking it up to the real thing

The real dashboard reads Hive instead of CSVs.

1. Write a custom SQL data source that stacks:
   - `cx_forecast.v_forecast_vs_actual` with `row_type = 'forecast'`
   - `cx_forecast.calendar` with `row_type = 'calendar'` and the forecast columns empty
2. **Data > Replace Data Source.** Every calculated field keeps working.
3. Schedule the extract to refresh after the Monday forecast job.
