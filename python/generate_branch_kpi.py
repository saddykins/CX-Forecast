"""
Synthetic daily branch KPI data in the bank's grain: one row per open day x branch x job type.

    date, region, branch, job_type, customer_volume,
    pct_within_sla_wait_time, pct_within_sla_wait_time_target,
    avg_queue_wait_time_sec, avg_queue_wait_time_target_sec,
    avg_service_time_sec, avg_service_time_target_sec, number_of_agents

    .venv/bin/python python/generate_branch_kpi.py                # 67 branches (default)
    .venv/bin/python python/generate_branch_kpi.py --branches 40  # any count

Calendar (UAE): branches open Monday to Friday, 9:00-18:00; during Ramadan 9:30-13:30; closed on weekends and
public holidays (closed days have no rows). Holidays are the UAE private-sector dates announced by MoHRE, and
Ramadan as moon-sighted, for December 2024 to December 2026. 2027 is not announced yet, so its Islamic dates are
estimates (confirmed = 0 in uae_calendar.csv): update them when they are announced.

Customer volume follows a planted recipe (saved to data/kpi/true_effects.json) so a model's findings can be
checked. Wait times and % within SLA come from an Erlang C queue: the day's arrivals spread over the opening
hours (with a lunchtime peak), the day's service time and the number of agents on shift. That ties the KPIs
together: Ramadan's short hours squeeze the same customers into less time, and a missing agent shows up as
longer waits.

Writes data/kpi/branch_kpi.csv, data/kpi/uae_calendar.csv and data/kpi/true_effects.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
START, END = "2024-12-01", "2026-11-30"          # 2 years of history
CALENDAR_END = "2027-12-31"                      # the calendar runs on, for forecasting
OUT = Path(__file__).resolve().parents[1] / "data" / "kpi"

REGIONS = {   # 67 branches of a fictional bank
    "Central": ["City Centre", "Old Town", "Riverside", "Parkside", "Kingsway", "Market Square", "Cathedral", "Victoria",
                "Westgate", "Eastgate", "Station Road", "Castle Hill", "University", "Library Square", "Museum Quarter",
                "Hillcrest", "Greenfield", "Meadowbank"],
    "Metro": ["Harbour Point", "Bayview", "Canal Street", "Docklands", "Financial District", "Tech Park", "Airport",
              "Northgate", "Southgate", "Lakeside", "Brookfield", "Maple Grove", "Oakwood", "Cedar Park", "Pine Ridge",
              "Willow Creek", "Elm Street", "Ashford", "Birchwood", "Rosewood", "Silver Lake", "Golden Mile",
              "Crown Plaza", "Grand Central"],
    "Coastal": ["Seafront", "Marina", "Lighthouse", "Bay Bridge", "Pier Road", "Sandy Point", "Coral Bay", "Cliffside",
                "Port Royal", "Shell Beach", "Anchor Point", "Tidewater"],
    "Northern": ["Highland", "Stonebridge", "Ironbridge", "Fairview", "Summit", "Valley View", "Glenwood", "Hawthorne",
                 "Foxhill", "Redcliffe", "Windmill", "Millbrook", "Northfield"],
}

# Targets per job type, as in the bank's data
JOB_TYPES = {
    #           SLA target  wait target (s)  service target (s)  typical service (s)  share of a branch's customers
    "TELLER": {"sla": 0.95, "wait": 300, "service": 300, "mean_service": 150, "share": 0.66},
    "CSA":    {"sla": 0.90, "wait": 600, "service": 600, "mean_service": 420, "share": 0.26},
    "PBA":    {"sla": 0.80, "wait": 900, "service": 900, "mean_service": 780, "share": 0.08},
}

NORMAL_HOURS, RAMADAN_HOURS = 9.0, 4.0           # 9:00-18:00 and 9:30-13:30
PEAK_FACTOR = 1.6                                # the busiest hour has 1.6x the day's average arrivals

# The planted recipe for a branch's total daily customer volume, as a share of its normal Monday
TRUE_EFFECTS = {
    "day_of_week": {"Mon": 0.00, "Tue": -0.08, "Wed": -0.10, "Thu": -0.06, "Fri": -0.18},
    "payday_week": 0.18,            # from the 25th: salaries arrive
    "ramadan": -0.35,               # four opening hours instead of nine
    "after_long_closure": 0.25,     # first open day after 3+ closed days (Eid, National Day): backlog
    "summer": -0.15,                # July and August: residents travel
    "trend_per_year": -0.06,        # steady shift to digital banking
    "noise_sd": 0.07,               # day-to-day randomness (on top of Poisson counts)
}

# UAE private-sector public holidays (MoHRE announcements, which banks follow) and Ramadan, as moon-sighted.
# 2024-2026 are the official dates. 2027 is not announced yet: those dates are estimates (confirmed = 0 in the
# calendar file) and must be updated when the UAE Cabinet / MoHRE announce them.
UAE_CALENDAR = {
    "holidays": {
        "New Year's Day": ["2025-01-01", "2026-01-01", "2027-01-01"],
        "Eid al-Fitr": ["2025-03-30", "2025-03-31", "2025-04-01",                 # Ramadan 2025 had 29 days
                        "2026-03-19", "2026-03-20", "2026-03-21", "2026-03-22",   # 30 days: 4-day break
                        "2027-03-10", "2027-03-11", "2027-03-12"],
        "Arafat Day and Eid al-Adha": ["2025-06-05", "2025-06-06", "2025-06-07", "2025-06-08",
                                       "2026-05-26", "2026-05-27", "2026-05-28", "2026-05-29",
                                       "2027-05-15", "2027-05-16", "2027-05-17", "2027-05-18"],
        "Islamic New Year": ["2025-06-27", "2026-06-15", "2027-06-06"],
        "Prophet's Birthday": ["2025-09-05", "2026-08-28", "2027-08-14"],          # 2026: moved to the Friday
        "National Day (Eid Al Etihad)": ["2024-12-02", "2024-12-03",
                                         "2025-12-01", "2025-12-02",               # 2025: moved to Mon-Tue
                                         "2026-12-02", "2026-12-03",
                                         "2027-12-02", "2027-12-03"],
    },
    "ramadan": [("2025-03-01", "2025-03-29"), ("2026-02-18", "2026-03-19"), ("2027-02-08", "2027-03-09")],
    "confirmed_until": "2026-12-31",
}


def branch_list(count: int) -> pd.DataFrame:
    rows = [(r, b) for r, names in REGIONS.items() for b in names]
    while len(rows) < count:                     # more branches than names: numbered extras, round the regions
        r = list(REGIONS)[len(rows) % len(REGIONS)]
        rows.append((r, f"{r.split(' &')[0]} Branch {len(rows) + 1}"))
    return pd.DataFrame(rows[:count], columns=["region", "branch"])


def make_calendar() -> pd.DataFrame:
    cal = pd.DataFrame({"date": pd.date_range(START, CALENDAR_END, freq="D")})
    names = {pd.Timestamp(d): n for n, ds in UAE_CALENDAR["holidays"].items() for d in ds}
    cal["holiday_name"] = cal["date"].map(names)
    cal["is_ramadan"] = 0
    for a, b in UAE_CALENDAR["ramadan"]:
        cal.loc[cal["date"].between(a, b), "is_ramadan"] = 1
    weekend = cal["date"].dt.day_of_week >= 5
    cal["is_open"] = (~weekend & cal["holiday_name"].isna()).astype(int)
    cal["opening_hours"] = np.where(cal["is_open"] == 0, 0.0, np.where(cal["is_ramadan"] == 1, RAMADAN_HOURS, NORMAL_HOURS))
    cal["confirmed"] = (cal["date"] <= UAE_CALENDAR["confirmed_until"]).astype(int)   # 0 = estimated Islamic dates
    # Closed days in a row before each day (for the reopening rush after Eid or National Day)
    closed_run, run = [], 0
    for open_ in cal["is_open"]:
        closed_run.append(run)
        run = 0 if open_ else run + 1
    cal["closed_days_before"] = closed_run
    return cal


def erlang_c(c: int, a: float) -> float:
    """Probability an arriving customer has to wait, with c agents and offered load a (= arrivals x service time)."""
    if a >= c:
        return 1.0
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / math.factorial(c) * c / (c - a)
    return top / (s + top)


def sla_share(daily: float, agents: int, service_sec: float, hours: float, job: dict) -> float:
    """Expected share of customers served within the wait target (no randomness): used to plan the rota."""
    if agents == 0:
        return 0.0
    lam = daily / (hours * 3600) * PEAK_FACTOR
    mu = 1 / service_sec
    if lam / mu >= agents * 0.98:
        return 0.0
    pw = erlang_c(agents, lam / mu)
    return 1 - pw * math.exp(-(agents * mu - lam) * job["wait"])


def queue_kpis(volume: int, agents: int, service_sec: float, hours: float, job: dict, rng) -> tuple[float, float]:
    """Average wait (seconds) and share served within the SLA wait target, for one branch, job type and day."""
    if volume == 0:
        return np.nan, 0.0
    c = max(agents, 1)                                   # no agent on shift: another desk serves them, slowly
    lam = volume / (hours * 3600) * PEAK_FACTOR          # arrivals per second in the busy hours
    mu = 1 / service_sec
    a = lam / mu
    if a >= c * 0.98:                                    # overloaded: the queue keeps growing through the peak
        wait = job["wait"] * rng.uniform(0.9, 2.5)
        within = rng.uniform(0.2, 0.65)
    else:
        pw = erlang_c(c, a)
        wait = pw / (c * mu - lam)
        within = 1 - pw * math.exp(-(c * mu - lam) * job["wait"])
    if agents == 0:
        wait, within = wait * 2.5 + 120, within * 0.7
    wait *= rng.lognormal(0, 0.35)
    within = rng.binomial(volume, min(max(within, 0), 1)) / volume   # each customer either made it or didn't
    return within, wait


def generate(n_branches: int, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cal = make_calendar()
    days = cal[(cal["date"] <= END) & (cal["is_open"] == 1)].reset_index(drop=True)
    t = TRUE_EFFECTS
    share = (1 + days["date"].dt.strftime("%a").map(t["day_of_week"])
             + t["payday_week"] * (days["date"].dt.day >= 25)
             + t["ramadan"] * days["is_ramadan"]
             + t["after_long_closure"] * (days["closed_days_before"] >= 3)
             + t["summer"] * days["date"].dt.month.isin([7, 8])
             + t["trend_per_year"] * (days["date"] - pd.Timestamp(START)).dt.days / 365.25)

    branches = branch_list(n_branches)
    # A normal Monday's customers: mostly 60-260, with a few small branches
    branches["base"] = np.round(rng.lognormal(np.log(130), 0.55, len(branches)).clip(25, 420))
    rows = []
    for b in branches.itertuples():
        expected = b.base * np.maximum(share, 0.05) * rng.lognormal(0, t["noise_sd"], len(days))
        total = rng.poisson(expected)
        mix = rng.dirichlet([JOB_TYPES[j]["share"] * 200 for j in JOB_TYPES])
        speed = rng.uniform(0.85, 1.15)                  # some branches are quicker than others
        split = np.array([rng.multinomial(n, mix) for n in total])
        for k, (job, cfg) in enumerate(JOB_TYPES.items()):
            # Rota: the fewest agents that meet the SLA on a normal (non-Ramadan) day, as a planner would set it.
            # Misses then come from absences, busy days and Ramadan's short hours.
            normal_daily = b.base * mix[k] * 0.9
            plan = 0 if job == "PBA" and normal_daily < 3 else 1
            while sla_share(normal_daily, plan, cfg["mean_service"] * speed, NORMAL_HOURS, cfg) < cfg["sla"]:
                plan += 1
            for i, d in days.iterrows():
                n = int(split[i, k])
                agents = max(0, plan - int(rng.random() < 0.08))           # about 1 day in 12 someone is off
                if job != "PBA":
                    agents = max(agents, 1)
                service = (cfg["mean_service"] * speed * rng.lognormal(0, 0.45 / math.sqrt(max(n, 1)))) if n else 0.0
                within, wait = queue_kpis(n, agents, service or cfg["mean_service"], d["opening_hours"], cfg, rng)
                rows.append((d["date"].date(), b.region, b.branch, job, n,
                             round(within, 6), cfg["sla"], round(0.0 if np.isnan(wait) else wait, 6), cfg["wait"],
                             round(service, 6), cfg["service"], agents))
    cols = ["date", "region", "branch", "job_type", "customer_volume",
            "pct_within_sla_wait_time", "pct_within_sla_wait_time_target",
            "avg_queue_wait_time_sec", "avg_queue_wait_time_target_sec",
            "avg_service_time_sec", "avg_service_time_target_sec", "number_of_agents"]
    return pd.DataFrame(rows, columns=cols), branches


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branches", type=int, default=67, help="How many branches to generate (default 67)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    kpi, branches = generate(args.branches)
    kpi.to_csv(OUT / "branch_kpi.csv", index=False)
    cal = make_calendar()
    cal.assign(date=cal["date"].dt.date).drop(columns="closed_days_before").to_csv(OUT / "uae_calendar.csv", index=False)
    (OUT / "true_effects.json").write_text(json.dumps({
        "what": "Each effect is a share of the branch's normal Monday total customer volume",
        "branch_monday_volume": dict(zip(branches["branch"], branches["base"].astype(int))),
        "effects": TRUE_EFFECTS, "job_types": JOB_TYPES,
        "opening_hours": {"normal": "09:00-18:00", "ramadan": "09:30-13:30", "closed": "Saturday, Sunday, public holidays"},
    }, indent=2))
    print(f"Wrote {len(kpi):,} rows: {kpi['date'].nunique()} open days x {kpi['branch'].nunique()} branches x "
          f"{kpi['job_type'].nunique()} job types, {kpi['date'].min()} to {kpi['date'].max()}")
