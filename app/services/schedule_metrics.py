"""
Metrics of a ScheduleResult (results.py), the same for the pipeline, the weekly MILP and the annealing.

    coverage_metrics(res, day=None)          coverage and excess capacity [%], of one day or of the whole horizon
    fluid_curves(res, day, drain_rate)       df_curves of one day with the drain and the fluid queue, for plot_day
    demand_grids(res, day)                   layer grid and inherited grid of one day, for plot_day
    day_table(res, drain_rate)               one row per day with the metrics above: the input of pooled
    pooled(g)                                the same metrics over all the days of a day table

    budget_coverage_ratio(arrivals, ...)     before any solver: can the window budget cover the demand?
                                             (kind: backlog [default], total, slot)

The fluid queue is that of fluid_approx: drain_rate = pax per hour served once the last lane closes; None = the lanes of the
last open slot keep working until the queue is empty.
"""
from typing import Optional

import numpy as np
import pandas as pd

from app.services.coverage_dp import effective_grid
from app.services.fluid_approx import fluid_diagnostics, fluid_stats
from app.services.results import ScheduleResult, slots_between, service_gaps
from app.services.utils import _fixed_lane, get_processing_rate_by_label, mean_processing_rate

# -- one result
def coverage_metrics(res: ScheduleResult, day=None) -> dict:
    """
    Slot by slot, a = arrivals and c = capacity of the open lanes (fixed lane included), over one day or all the days:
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

def demand_grids(res: ScheduleResult, day) -> tuple:
    """
    Layer grid and inherited grid of one day for plot_day (demand_grid=, demand_grid_eff=, labels=), the same for every method:
        row r = lane res.labels[r] (priority order, the fixed lane first)
        demand_grid[r, t] = clip(a_t / mu - r, 0, 1), mu = mean rate of the lanes [pax per slot]
        demand_grid_eff   what each row sees after inheriting what the rows below left uncovered (coverage_dp.effective_grid),
                          with the lanes the schedule opens
    The grids on which the pipeline optimised (fixed lane taken out first) are in res.extras.
    Returns (demand_grid, demand_grid_eff, labels).
    """
    c = res.df_curves[day]
    labels = list(res.labels)
    mu = float(np.mean(list(res.rates.values())))
    a = c["demand"].to_numpy(float)
    grid = np.clip(a[None, :] / mu - np.arange(len(labels))[:, None], 0.0, 1.0)
    is_open = [c["servers"].map(lambda servers, lab=lab: lab in servers).to_numpy() for lab in labels]
    return grid, effective_grid(grid, is_open), labels

def day_table(res: ScheduleResult, drain_rate: Optional[float] = None, refine: int = 15, service_hours: Optional[tuple] = None) -> pd.DataFrame:
    """
    One row per day, the input of pooled (the simulator cell adds its sim_* columns, one row per day):
        date, method, schedule
        windows, lane_hours            windows opened and their lane-hours (fixed lane left out: what the budgets pay for)
        pax, capacity                  expected arrivals and capacity of the open lanes [pax]
        coverage, excess_capacity      coverage_metrics of the day [%]
        fluid_total, fluid_mean, fluid_p50, fluid_p95, fluid_drain_pax, fluid_drain_slots, fluid_idle_total
                                       fluid_metrics of the day
        solve_s, gap                   of the run, the same on every row
    """
    free = res.windows[~res.windows["fixed"]]
    rows = []

    gaps = service_gaps(res, service_hours) if service_hours is not None else {}
    for day, c in res.df_curves.items():
        w = free[free["day"] == day]

        c = res.df_curves[day]
        fluid = fluid_stats(c["demand"].to_numpy(float), c["processing"].to_numpy(float), res.bin_minutes, refine, drain_rate,
                       lanes=c["servers"].map(len).to_numpy(float))

        rows.append(dict(date=day, method=res.method, schedule=res.schedules[day],
                         windows=len(w), lane_hours=float(w["length_h"].sum()),
                         pax=float(c["demand"].sum()), capacity=float(c["processing"].sum()),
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
        taken once      method, budget_ratio, solve_s, gap (values of the run)
    """
    out = dict(date_start=g["date"].min(), date_end=g["date"].max(), n_days=g["date"].nunique(),
               schedule=dict(zip(g["date"], g["schedule"])))
    out.update({k: g[k].iloc[0] for k in ("method", "budget_ratio", "solve_s", "gap") if k in g})
    out.update({k: g[k].sum() for k in ("windows", "lane_hours", "pax", "capacity", "service_gaps") if k in g})
    out["coverage"] = np.average(g["coverage"], weights=g["pax"])
    out["excess_capacity"] = np.average(g["excess_capacity"], weights=g["capacity"])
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
def budget_coverage_ratio(arrivals: pd.DataFrame, server_registry: dict, lengths, length_total: Optional[dict] = None,
                          length_per_day: Optional[dict] = None, fixed_server: Optional[dict] = None,
                          kind: str = "backlog") -> float:
    """
    Can the window budget serve the demand? Only arrivals and budgets: computed before any model.

        numerator = capacity of the budget = sum over lengths l of (windows of length l) * l [h] * mean rate [pax/h]

    kind="backlog": ratio = capacity of the budget / backlog
        backlog = sum over days of the fluid queue that the fixed lane alone leaves at midnight
                = max over s of sum_{t >= s} (a_t - c_t), at least 0  (c_t = capacity of the fixed lane)
        the work that the windows must do for the queue to be empty at midnight.
        Without a fixed lane the backlog is the total demand.
    kind="total": ratio = (capacity of the budget + capacity of the fixed lane) / total demand
        the fixed lane counts with all its hours, also those without demand: too optimistic

    Number of windows of length l = the smaller of the weekly budget length_total[l] and
    N * length_per_day[l] (N = days of `arrivals`)
    Mean rate: utils.mean_processing_rate of the registry, the rate the planner uses for its layers.
    fixed_server: dict as in solve_weekly_milp, separate from the registry; on the slot grid as in every model
    (results.slots_between).
    """
    if kind not in ("backlog", "total", "slot"):
        raise ValueError("kind must be 'backlog', 'total' or 'slot'")
    a = arrivals.to_numpy(float)
    N = a.shape[0]
    tod = pd.TimedeltaIndex(arrivals.columns)
    dt = float((tod[1] - tod[0]) / pd.Timedelta(minutes=1))

    rates, _ = get_processing_rate_by_label(server_registry, dt)
    labels = {str(k) for k in rates}
    if not labels:
        raise ValueError("server_registry has no lane to optimise")
    fixed_cap = np.zeros(len(tod))                                                 # pax per slot of the fixed lane
    if fixed_server is not None:
        _, mu_f, lo, hi = _fixed_lane(fixed_server, dt, labels)
        s, length = slots_between(tod, lo, hi)
        fixed_cap[s:s + length] = mu_f

    wb = {float(h): v for h, v in (length_total or {}).items()}
    db = {float(h): v for h, v in (length_per_day or {}).items()}
    hours = 0.0
    for h in sorted({float(x) for x in lengths}):
        caps = ([wb[h]] if wb.get(h) is not None else []) + ([N * db[h]] if db.get(h) is not None else [])
        hours += (min(caps) if caps else float("inf")) * h
    budget_pax = hours * mean_processing_rate(server_registry)

    if kind == "total":
        num, den = budget_pax + N * float(fixed_cap.sum()), float(a.sum())
    else:                                                                          # tail sums: queue at midnight, fixed lane only
        tails = np.cumsum((a - fixed_cap[None, :])[:, ::-1], axis=1)
        num, den = budget_pax, float(np.clip(tails.max(axis=1), 0.0, None).sum())
    return num / den if den > 0 else float("inf")