"""
Metrics of a ScheduleResult (results.py), the same for the pipeline, the weekly MILP and the annealing.

    coverage_metrics(res, day=None)          coverage and excess capacity [%], of one day or of the whole horizon
    fluid_curves(res, day, drain_rate)       df_curves of one day with the drain and the fluid queue, for plot_day
    demand_grids(res, day)                   layer grid and inherited grid of one day, for plot_day
    peak_ratio(arrivals, bin_minutes)        how peaked the arrivals of one day are: busiest hour / average hour
    day_table(res, drain_rate)               one row per day with the metrics above: the input of pooled
    pooled(g)                                the same metrics over all the days of a day table

    budget_coverage_ratio(arrivals, ...)     before any solver: can the window budget cover the demand?

The fluid queue is that of fluid_approx: drain_rate = pax per hour served once the last lane closes; None = the lanes of the
last open slot keep working until the queue is empty.
"""
from typing import Optional

import numpy as np
import pandas as pd

from app.services.coverage_dp import effective_grid
from app.services.fluid_approx import fluid_diagnostics, fluid_stats
from app.services.results import ScheduleResult, service_gaps, service_slots
from app.services.utils import get_processing_rate_by_label, mean_processing_rate

# -- one result
def coverage_metrics(res: ScheduleResult, day=None) -> dict:
    """
    Slot by slot, a = arrivals and c = capacity of the open lanes, over one day or all the days:
        coverage        (%) = 100 * sum min(a, c) / sum a        share of the arriving pax that fits in the capacity
        excess_capacity (%) = 100 * sum max(c - a, 0) / sum c    share of the planned capacity left unused
    """
    curves = res.df_curves.values() if day is None else [res.df_curves[day]]
    a = np.concatenate([c["demand"].to_numpy(float) for c in curves])
    cap = np.concatenate([c["processing"].to_numpy(float) for c in curves])
    return dict(coverage=float(100.0 * np.minimum(a, cap).sum() / a.sum()) if a.sum() > 0 else float("nan"),
                excess_capacity=float(100.0 * np.maximum(cap - a, 0.0).sum() / cap.sum()) if cap.sum() > 0 else float("nan"))

def fluid_curves(res: ScheduleResult, day, drain_rate: Optional[float] = None, refine: int = 15) -> pd.DataFrame:
    """
    df_curves of one day plus two columns from fluid_approx.fluid_diagnostics, so the plot shows the queue that fluid_metrics
    measures:
        drain      pax per slot served after the last lane closes (drain_rate, or the lanes of the last open slot)
        queue_end  fluid queue at the end of the slot [pax]
    The queue still waiting at midnight is served after the end of the day grid, outside the table.
    """
    c = res.df_curves[day]
    cap = c["processing"].to_numpy(float)
    diag = fluid_diagnostics(c["demand"].to_numpy(float), cap, res.bin_minutes, refine, drain_rate)
    T = len(c)
    drain = diag["capacity"].to_numpy()[:T] - cap
    return c.assign(drain=np.where(np.abs(drain) > 1e-9, drain, 0.0), queue_end=diag["queue_end"].to_numpy()[:T])

def demand_grids(res: ScheduleResult, day, mean_rate: Optional[float] = None) -> tuple:
    """
    Layer grid and inherited grid of one day for plot_day (demand_grid=, demand_grid_eff=, labels=), the same for every method:
        row r = lane res.labels[r] (priority order)
        demand_grid[r, t] = clip(a_t / mu - r, 0, 1), mu = mean rate of the lanes [pax per slot]
        demand_grid_eff   what each row sees after inheriting what the rows below left uncovered (coverage_dp.effective_grid),
                          with the lanes the schedule opens

    mean_rate: pax per slot of an average lane, as in the planner (utils.mean_processing_rate * bin_minutes / 60); None = plain mean of the lanes to optimise.
    The grids on which the pipeline optimised are in res.extras.
    Returns (demand_grid, demand_grid_eff, labels).
    """
    c = res.df_curves[day]
    labels = list(res.labels)
    mu = mean_rate if mean_rate is not None else float(np.mean(list(res.rates.values())))
    a = c["demand"].to_numpy(float)
    grid = np.clip(a[None, :] / mu - np.arange(len(labels))[:, None], 0.0, 1.0)
    is_open = [c["servers"].map(lambda servers, lab=lab: lab in servers).to_numpy() for lab in labels]
    return grid, effective_grid(grid, is_open), labels

def peak_ratio(arrivals, bin_minutes: float, window_min: float = 60.0, trim: float = 0.01) -> float:
    """
    How peaked the arrivals of one day are: busiest hour / average hour.
        peak_ratio = max over t of (arrivals in the window_min minutes from t) / (average arrivals in window_min minutes
                     over the operating day)
    The operating day goes from the slot where the cumulative arrivals reach `trim` to the slot where they reach 1 - trim
    (the first and last pax of the long tails do not stretch it). 1 = perfectly flat day; 2 = the busiest hour has twice the
    pax of an average hour. nan if nobody arrives.
    arrivals: pax per slot of one day (e.g. the column "demand" of df_curves).
    """
    a = np.asarray(arrivals, dtype=np.float64)
    if a.sum() <= 0:
        return float("nan")
    w = max(1, int(round(window_min / bin_minutes)))
    cum = np.cumsum(a) / a.sum()
    lo, hi = int(np.searchsorted(cum, trim)), int(np.searchsorted(cum, 1.0 - trim)) + 1
    day = a[lo:hi]
    hours = max(len(day), w) / w                                       # length of the operating day in windows
    busiest = np.convolve(a, np.ones(w), mode="valid").max() if len(a) >= w else a.sum()
    return float(busiest / (day.sum() / hours))

def day_table(res: ScheduleResult, drain_rate: Optional[float] = None, refine: int = 15, service_hours: Optional[tuple] = None) -> pd.DataFrame:
    """
    One row per day, the input of pooled (the simulator cell adds its sim_* columns, one row per day):
        date, method, schedule
        windows, lane_hours            windows opened and their lane-hours
        pax, capacity                  expected arrivals and capacity of the open lanes [pax]
        peak_ratio                     busiest hour / average hour of the arrivals of the day (1 = flat, see peak_ratio)
        coverage, excess_capacity      coverage_metrics of the day [%]
        fluid_total, fluid_mean, fluid_p50, fluid_p95, fluid_drain_pax, fluid_drain_slots, fluid_idle_total
                                       fluid_metrics of the day
        solve_s, gap                   of the run, the same on every row
        service_gaps                   required slots of the service hours with no lane open (0 without service_hours)
    """
    rows = []

    gaps = service_gaps(res, service_hours) if service_hours is not None else {}
    for day, c in res.df_curves.items():
        w = res.windows[res.windows["day"] == day]

        c = res.df_curves[day]
        fluid = fluid_stats(c["demand"].to_numpy(float), c["processing"].to_numpy(float), res.bin_minutes, refine, drain_rate,
                       lanes=c["servers"].map(len).to_numpy(float))

        rows.append(dict(date=day, method=res.method, schedule=res.schedules[day],
                         windows=len(w), lane_hours=float(w["length_h"].sum()),
                         pax=float(c["demand"].sum()), capacity=float(c["processing"].sum()),
                         peak_ratio=peak_ratio(c["demand"].to_numpy(float), res.bin_minutes),
                         **coverage_metrics(res, day), **{f"fluid_{k}": v for k, v in fluid.items()},
                         solve_s=res.info["solve_seconds"], gap=res.info["gap"], service_gaps=gaps.get(day, 0)))
    return pd.DataFrame(rows)

# -- several days
def pooled(g: pd.DataFrame) -> pd.Series:
    """
    The metrics of a day table (day_table, plus the sim_* columns of the simulator if any) over all its days:
        sums            windows, lane_hours, pax, capacity, *_total, *_idle_total, *_drain_pax, *_drain_slots
        weighted means  coverage by pax and excess_capacity by capacity (= the values of the whole horizon);
                        *_mean, *_p50, *_p95 by the pax of each day (for sim_*, the simulated pax = total / mean).
                        The pooled percentiles are averages of the daily ones, not percentiles of all the waits
        worst day       *_mean_worst, *_p95_worst: the largest daily mean wait and daily p95 (a bad day the mean hides)
        peak_ratio      mean of the days weighted by their pax, and peak_ratio_max = the most peaked day
        taken once      method, budget_ratio, solve_s, gap (values of the run)
    """
    out = dict(date_start=g["date"].min(), date_end=g["date"].max(), n_days=g["date"].nunique(),
               schedule=dict(zip(g["date"], g["schedule"])))
    out.update({k: g[k].iloc[0] for k in ("method", "budget_ratio", "solve_s", "gap") if k in g})
    out.update({k: g[k].sum() for k in ("windows", "lane_hours", "pax", "capacity", "service_gaps") if k in g})
    out["coverage"] = np.average(g["coverage"], weights=g["pax"])
    out["excess_capacity"] = np.average(g["excess_capacity"], weights=g["capacity"])
    if "peak_ratio" in g:
        out["peak_ratio"] = np.average(g["peak_ratio"], weights=g["pax"])
        out["peak_ratio_max"] = g["peak_ratio"].max()
    for src in ("fluid", "sim"):
        if f"{src}_total" not in g:                                      # no simulator
            continue
        pax = (g[f"{src}_total"] / g[f"{src}_mean"]).where(g[f"{src}_mean"] > 0, g["pax"])
        out[f"{src}_total"] = g[f"{src}_total"].sum()
        out[f"{src}_mean"] = out[f"{src}_total"] / pax.sum()
        for q in ("p50", "p95"):
            out[f"{src}_{q}"] = np.average(g[f"{src}_{q}"], weights=pax)
        for c in [c for c in g if c.startswith(f"{src}_over_") and not c.endswith("_worst")]:
            out[c] = np.average(g[c], weights=pax)                 # share of the pax over the threshold: exact over the days
            out[f"{c}_worst"] = g[c].max()                         # the worst day

        out[f"{src}_mean_worst"], out[f"{src}_p95_worst"] = g[f"{src}_mean"].max(), g[f"{src}_p95"].max()
        for k in ("idle_total", "drain_pax", "drain_slots"):
            if f"{src}_{k}" in g:
                out[f"{src}_{k}"] = g[f"{src}_{k}"].sum()
    return pd.Series({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()})

# -- before any solver
def budget_coverage_ratio(arrivals, server_registry, lengths, length_total=None, length_per_day=None,
                          service_hours=None) -> float:
    """beta of the paper: (mean rate * min{sum l*Bbar_l, N*M*T} slots) / total demand."""
    a = arrivals.to_numpy(float)
    N = a.shape[0]
    pax = float(a.sum())
    if pax <= 0:
        return float("inf")
    tod = pd.TimedeltaIndex(arrivals.columns)
    dt = float((tod[1] - tod[0]) / pd.Timedelta(minutes=1))
    first = int(np.flatnonzero(a.sum(axis=0) > 0)[0])
    req = [t for v in service_slots(service_hours, list(arrivals.index), tod).values() for t in v]
    if req:
        first = min(first, min(req))
    T = len(tod) - first                                           # slots of the model
    rates, _ = get_processing_rate_by_label(server_registry, dt)
    M = len(rates)
    if M == 0:
        raise ValueError("server_registry has no lane to optimise")
    wb = {float(h): v for h, v in (length_total or {}).items()}
    db = {float(h): v for h, v in (length_per_day or {}).items()}
    lane_slots = 0.0
    for h in sorted({float(x) for x in lengths}):
        ell = int(round(h * 60.0 / dt))
        if ell > T:                                                # cannot be opened
            continue
        caps = [N * M * (T // ell)]
        if wb.get(h) is not None:
            caps.append(wb[h])
        if db.get(h) is not None:
            caps.append(N * db[h])
        lane_slots += min(caps) * ell
    lane_slots = min(lane_slots, N * M * T)
    return lane_slots * dt / 60.0 * mean_processing_rate(server_registry) / pax