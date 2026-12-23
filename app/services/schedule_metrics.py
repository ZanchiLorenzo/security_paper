"""
Metrics of a ScheduleResult (results.py), the same for every model (sizing, rostering) and every method.

    coverage_metrics(res, day=None)          coverage and excess capacity [%], of one day or of the whole horizon
    fluid_curves(res, day, drain_rate)       df_curves of one day with the drain and the fluid queue, for plot_day
    demand_grids(res, day)                   layer grid and inherited grid of one day, for plot_day
    peak_ratio(arrivals, bin_minutes)        how peaked the arrivals of one day are: busiest hour / average hour
    simulate(res, flight_demand, ...)        FastWeekSimulator on every day of a result
    day_table(res, drain_rate, sim=...)      one row per day with the metrics above (+ sim_* if sim is given): the input of pooled
    pooled(g, sim=None)                      the same metrics over all the days of a day table
    evaluate(res, model, sim=..., ...)       day_table + pooled: (table by day, pooled row) of one result

The budget ratio (before any solver) is in planning.instance.budget_ratio.

The fluid queue is that of fluid_approx: drain_rate = pax per hour served once the last lane closes; None = the lanes of the
last open slot keep working until the queue is empty.
"""
from typing import Optional

import numpy as np
import pandas as pd

from app.services.coverage_dp import effective_grid
from app.services.simulator.fast_simulator import FastSimResults, FastWeekSimulator
from app.services.fluid_approx import fluid_diagnostics, fluid_stats
from app.services.results import ScheduleResult, service_gaps
from app.services.utils import intervals_of_week

# -- simulator
def simulate(res: ScheduleResult, flight_demand, server_registry, drain_rate: Optional[float] = None,
             n_scenarios: int = 100, base_seed: int = 42) -> FastSimResults:
    """FastWeekSimulator on every day of a result (the schedules of res.schedules)."""
    return FastWeekSimulator(flight_demand, intervals_of_week(res.schedules), server_registry,
                             drain_rate=drain_rate).run(n_scenarios=n_scenarios, base_seed=base_seed)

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

def day_table(res: ScheduleResult, drain_rate: Optional[float] = None, refine: int = 15, service_hours: Optional[tuple] = None,
              sim: Optional[FastSimResults] = None, **columns) -> pd.DataFrame:
    """
    One row per day, the input of pooled:
        date, method, schedule
        windows, lane_hours            windows opened and their lane-hours (rostering: opening intervals of the lanes)
        shifts, staff_hours            rostering only: shifts worked (staff) and their paid hours
        pax, capacity                  expected arrivals and capacity of the open lanes [pax]
        peak_ratio                     busiest hour / average hour of the arrivals of the day (1 = flat, see peak_ratio)
        coverage, excess_capacity      coverage_metrics of the day [%]
        fluid_total, fluid_mean, fluid_p50, fluid_p95, fluid_drain_pax, fluid_drain_slots, fluid_idle_total
                                       fluid_metrics of the day
        solve_s, gap                   of the run, the same on every row
        service_gaps                   required slots of the service hours with no lane open (0 without service_hours)
        sim_total, sim_mean, sim_p50, sim_p95, sim_over_<m>
                                       wait_kpis of the day in the simulator, if sim is given (see simulate)
        **columns                      constant columns, e.g. model=..., budget_ratio=...; they replace the columns above
                                       with the same name (e.g. solve_s of pipeline + annealing)
    """
    rows = []

    gaps = service_gaps(res, service_hours) if service_hours is not None else {}
    for day, c in res.df_curves.items():
        w = res.windows[res.windows["day"] == day]

        c = res.df_curves[day]
        # fluid = fluid_stats(c["demand"].to_numpy(float), c["processing"].to_numpy(float), res.bin_minutes, refine, drain_rate,
        #                lanes=c["servers"].map(len).to_numpy(float))
        fluid={} # no fluid evaluation

        staff = {}
        if res.shifts is not None:                                       # rostering: the shifts of the day
            sh = res.shifts[res.shifts["day"] == day]
            staff = dict(shifts=int(sh["staff"].sum()), staff_hours=float((sh["staff"] * sh["paid_h"]).sum()))
        rows.append(dict(date=day, method=res.method, schedule=res.schedules[day],
                         windows=len(w), lane_hours=float(w["length_h"].sum()), **staff,
                         pax=float(c["demand"].sum()), capacity=float(c["processing"].sum()),
                         peak_ratio=peak_ratio(c["demand"].to_numpy(float), res.bin_minutes),
                         **coverage_metrics(res, day), **{f"fluid_{k}": v for k, v in fluid.items()},
                         solve_s=res.info["solve_seconds"], gap=res.info["gap"], service_gaps=gaps.get(day, 0),
                         **({f"sim_{k}": v for k, v in sim.kpis[pd.Timestamp(day)].items()} if sim is not None else {})))
    return pd.DataFrame(rows).assign(**columns)

# -- several days
def pooled(g: pd.DataFrame, sim: Optional[FastSimResults] = None) -> pd.Series:
    """
    The metrics of a day table (day_table, with the sim_* columns if any) over all its days:
        sums            windows, lane_hours, shifts, staff_hours, pax, capacity, *_total, *_idle_total, *_drain_pax,
                        *_drain_slots
        weighted means  coverage by pax and excess_capacity by capacity (= the values of the whole horizon);
                        *_mean, *_p50, *_p95, *_over_<m> by the pax of each day (for sim_*, the simulated pax = total / mean).
                        Exact for totals, means and over_<m>; the pooled percentiles are averages of the daily ones, not
                        percentiles of all the waits, except sim_p50 and sim_p95 when sim is given: then they are the
                        percentiles of the waits of all the pax of the days of g
        worst day       *_mean_worst, *_p95_worst: the largest daily mean wait and daily p95 (a bad day the mean hides)
        peak_ratio      mean of the days weighted by their pax, and peak_ratio_max = the most peaked day
        taken once      method, budget_ratio, solve_s, gap (values of the run)
    """
    out = dict(date_start=g["date"].min(), date_end=g["date"].max(), n_days=g["date"].nunique(),
               schedule=dict(zip(g["date"], g["schedule"])))
    out.update({k: g[k].iloc[0] for k in ("method", "budget_ratio", "solve_s", "gap") if k in g})
    out.update({k: g[k].sum() for k in ("windows", "lane_hours", "shifts", "staff_hours", "pax", "capacity", "service_gaps")
                if k in g})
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
    if sim is not None and "sim_total" in g:                         # exact percentiles over all the pax of these days
        waits = np.concatenate([sim.waits[pd.Timestamp(d)] for d in g["date"]], axis=1)
        out["sim_p50"], out["sim_p95"] = (float(v) for v in np.percentile(waits, [50, 95]))
    return pd.Series({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()})

def evaluate(res: ScheduleResult, model: str, sim: Optional[FastSimResults] = None, drain_rate: Optional[float] = None,
             service_hours: Optional[tuple] = None, refine: int = 15, **columns) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    (table by day indexed by (model, date), pooled row indexed by model) of one result.
    sim: simulate(res, ...) of the same result, or None (no sim_* columns). **columns: constant columns, as in day_table.
    """
    g = day_table(res, drain_rate, refine, service_hours, sim=sim, model=model, **columns)
    return g.set_index(["model", "date"]), pooled(g, sim).to_frame(model).T
