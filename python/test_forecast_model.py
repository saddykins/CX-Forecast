"""
Tests for forecast_model.py on the branch KPI data (plain pandas, no Spark needed).

The data (data/kpi/branch_kpi.csv, from generate_branch_kpi.py) has a planted recipe for customer volume
(data/kpi/true_effects.json), so the tests check the model against the known answer.

    .venv/bin/python python/test_forecast_model.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_model as fm
import generate_branch_kpi as gen

ROOT = Path(__file__).resolve().parents[1]
KPI = pd.read_csv(ROOT / "data" / "kpi" / "branch_kpi.csv")
CAL = fm.prepare_calendar(pd.read_csv(ROOT / "data" / "kpi" / "uae_calendar.csv"))
TOTALS = fm.branch_totals(KPI)
TRUTH = json.loads((ROOT / "data" / "kpi" / "true_effects.json").read_text())["effects"]
NEW_BRANCH, NEW_BASE, OPENED = "Riverbend", 150, "2026-09-16"   # a made-up branch opening on a Wednesday


def true_expected(dates, base: float) -> np.ndarray:
    """Expected customers from the planted recipe, before random noise (open days only)."""
    days = fm.add_calendar(pd.DataFrame({"date": pd.to_datetime(dates)}), CAL)
    t = TRUTH
    share = (1 + days["day_of_week"].map(t["day_of_week"]) + t["payday_week"] * days["payday_week"]
             + t["ramadan"] * days["ramadan"] + t["after_long_closure"] * days["reopening"]
             + t["summer"] * days["summer"]
             + t["trend_per_year"] * (days["date"] - pd.Timestamp(gen.START)).dt.days / 365.25)
    return base * np.maximum(share, 0.05).values


def with_new_branch() -> pd.DataFrame:
    """The 67 branches plus Riverbend, open from 16 Sep 2026."""
    rng = np.random.default_rng(3)
    days = CAL[(CAL["date"] >= OPENED) & (CAL["date"] <= "2026-11-30") & (CAL["is_open"] == 1)]["date"]
    new = pd.DataFrame({"date": days.values, "branch": NEW_BRANCH,
                        "visits": rng.poisson(true_expected(days, NEW_BASE) * rng.lognormal(0, 0.07, len(days)))})
    return pd.concat([TOTALS, new], ignore_index=True)


def wape(actual, predicted) -> float:
    return float(np.abs(np.asarray(actual) - np.asarray(predicted)).sum() / np.asarray(actual).sum())


# ---------------------------------------------------------------------------
def test_saved_coefficients_reproduce_the_regression():
    as_of = pd.Timestamp("2026-11-30")
    hist = TOTALS[(TOTALS["branch"] == "Docklands") & (TOTALS["date"] < as_of)]
    row = fm.fit_branch(hist, as_of.date(), CAL, None)
    days = fm.open_days(as_of.date(), CAL)
    direct = fm.smf.ols(fm.FORMULA, data=fm.add_calendar(hist, CAL)).fit().predict(days).values
    assert row["model_type"] == "own"
    assert np.allclose(fm.apply_coefs(row, days), direct)


def test_finds_the_planted_effects():
    """The network pattern, as shares of a normal Monday, matches the recipe planted in the data."""
    p = fm.train(TOTALS, pd.Timestamp("2026-11-30").date(), CAL).set_index("branch").loc[fm.NETWORK]
    monday = p["intercept"] + p["years_since_start"] * (pd.Timestamp(gen.START) - fm.TREND_START).days / 365.25
    found = {"Fri": p["fri"] / monday, "Tue": p["tue"] / monday, "payday": p["payday_week"] / monday,
             "Ramadan": p["ramadan"] / monday, "reopening": p["reopening"] / monday, "summer": p["summer"] / monday,
             "trend/yr": p["years_since_start"] / monday}
    planted = {"Fri": TRUTH["day_of_week"]["Fri"], "Tue": TRUTH["day_of_week"]["Tue"], "payday": TRUTH["payday_week"],
               "Ramadan": TRUTH["ramadan"], "reopening": TRUTH["after_long_closure"], "summer": TRUTH["summer"],
               "trend/yr": TRUTH["trend_per_year"]}
    print("  " + ", ".join(f"{k} {found[k]:+.0%} (planted {planted[k]:+.0%})" for k in found))
    for k in found:
        assert abs(found[k] - planted[k]) < 0.03, k


def test_trained_once_stays_accurate_for_a_year():
    """Train on 8 Dec 2025 (a year of data, one Ramadan), then forecast every Monday for a year from the saved model."""
    as_of = pd.Timestamp("2025-12-08")
    params = fm.train(TOTALS, as_of.date(), CAL).assign(model_version=as_of.date())
    runs = pd.date_range(as_of, "2026-11-23", freq="7D")
    week1 = pd.concat([fm.forecast_all(params, r.date(), CAL).query("weeks_ahead == 1") for r in runs])
    daily = week1.merge(TOTALS.assign(target_date=TOTALS["date"].dt.date), on=["branch", "target_date"])
    inside = ((daily["visits"] >= daily["likely_low"]) & (daily["visits"] <= daily["likely_high"])).mean()
    ram = daily["target_date"].map(CAL.set_index(CAL["date"].dt.date)["is_ramadan"]) == 1
    weekly = daily.groupby(["branch", "run_date"])[["visits", "forecast"]].sum()
    print(f"  one model, {len(runs)} weekly runs: {wape(daily['visits'], daily['forecast']):.1%} off per day, "
          f"{wape(weekly['visits'], weekly['forecast']):.1%} per week; Ramadan 2026 days {wape(daily[ram]['visits'], daily[ram]['forecast']):.1%}; "
          f"{inside:.0%} of days inside the likely range")
    assert wape(daily["visits"], daily["forecast"]) < 0.15
    assert 0.75 <= inside <= 0.88


def test_only_open_days_are_forecast():
    params = fm.train(TOTALS, pd.Timestamp("2026-03-02").date(), CAL).assign(model_version=pd.Timestamp("2026-03-02").date())
    fc = fm.forecast_all(params, pd.Timestamp("2026-03-16").date(), CAL)   # covers Eid al-Fitr 20-22 Mar
    days = pd.to_datetime(fc["target_date"])
    assert (days.dt.day_of_week < 5).all(), "no weekend forecasts"
    assert not days.dt.strftime("%Y-%m-%d").isin(["2026-03-20"]).any(), "no forecast on Eid"
    docklands = fc[fc["branch"] == "Docklands"].set_index("target_date")["forecast"]
    ramadan_mon, after_eid_mon = docklands[pd.Timestamp("2026-03-16").date()], docklands[pd.Timestamp("2026-03-23").date()]
    print(f"  Docklands: Monday 16 Mar (Ramadan) {ramadan_mon:.0f}, Monday 23 Mar (first day after Eid) {after_eid_mon:.0f}")
    assert after_eid_mon > ramadan_mon * 1.5


def test_new_branch_added_from_its_own_days():
    totals = with_new_branch()
    params = fm.train(totals[totals["branch"] != NEW_BRANCH], pd.Timestamp("2026-09-14").date(), CAL)
    for as_of in ["2026-09-21", "2026-10-05", "2026-11-02"]:
        mine = totals[totals["branch"] == NEW_BRANCH]
        v2 = fm.add_branch(params, mine, pd.Timestamp(as_of).date(), CAL)
        assert v2.set_index("branch").drop(columns="note").loc[params["branch"]].equals(
            params.set_index("branch").drop(columns="note")), "other branches unchanged"
        row = v2[v2["branch"] == NEW_BRANCH].assign(model_version=pd.Timestamp(as_of).date())
        assert row["model_type"].iloc[0] == "network_pattern"
        fc = fm.forecast_all(row, pd.Timestamp(as_of).date(), CAL)
        err = wape(true_expected(fc["target_date"], NEW_BASE), fc["forecast"])
        print(f"  {NEW_BRANCH} added on {as_of} ({len(mine[mine['date'] < as_of])} open days): {err:.1%} off the true expected volume")
        assert err < 0.10


def test_network_pattern_beats_its_own_model_for_a_new_branch():
    totals = with_new_branch()
    as_of = pd.Timestamp("2026-11-02")
    hist = totals[(totals["branch"] == NEW_BRANCH) & (totals["date"] < as_of)]
    days = fm.open_days(as_of.date(), CAL)
    with warnings.catch_warnings():   # 7 weeks can't identify Ramadan or summer: that's the point
        warnings.simplefilter("ignore")
        own = fm.smf.ols(fm.FORMULA, data=fm.add_calendar(hist, CAL)).fit().predict(days)
    row = fm.train(totals, as_of.date(), CAL).query("branch == @NEW_BRANCH").assign(model_version=as_of.date())
    new = fm.forecast_all(row, as_of.date(), CAL)["forecast"]
    truth = true_expected(days["date"], NEW_BASE)
    print(f"  {NEW_BRANCH}: own 7-week regression {wape(truth, own):.1%} off, network pattern {wape(truth, new):.1%} off")
    assert wape(truth, new) < wape(truth, own)


def test_training_reads_only_the_24_month_window():
    start, end = fm.train_window(pd.Timestamp("2026-11-30").date())
    assert (str(start), str(end)) == ("2024-11-30", "2026-11-30")
    later = TOTALS.assign(date=TOTALS["date"] + pd.DateOffset(years=3))       # data after as_of is never used
    a = fm.train(TOTALS, pd.Timestamp("2026-06-01").date(), CAL).set_index("branch")[fm.COEFS]
    b = fm.train(pd.concat([TOTALS, later[later["date"] <= "2027-12-31"]]), pd.Timestamp("2026-06-01").date(), CAL)
    assert np.allclose(a.astype(float), b.set_index("branch")[fm.COEFS].astype(float))


def test_switches_to_own_model_after_a_year():
    cut = lambda start: TOTALS[(TOTALS["branch"] != "Docklands") | (TOTALS["date"] >= start)]   # Docklands "opened" on start
    young = fm.train(cut("2025-12-08"), pd.Timestamp("2026-11-30").date(), CAL).set_index("branch")
    grown = fm.train(cut("2025-11-24"), pd.Timestamp("2026-11-30").date(), CAL).set_index("branch")
    assert young.loc["Docklands", "model_type"] == "network_pattern"
    assert grown.loc["Docklands", "model_type"] == "own"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"All {len(tests)} tests passed.")
