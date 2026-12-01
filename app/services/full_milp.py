"""
Integrated weekly MILP: decides, for every day of the horizon and every group of lanes, how many windows of each
length open and where they start, minimising the fluid queue directly.

Inputs
    arrivals      DataFrame (days x slots): expected pax per slot, index = days, columns = slot start as time of day
                  (TimedeltaIndex), one row per day (see arrivals_by_day). Queues do not carry over from one day to the next.
    server_registry  lane registry; the pax per slot of every lane comes from get_processing_rate_by_label. The order of the lanes is
                  the priority order, the first one is the fixed lane when first_server is used
    lengths       allowed window lengths, in hours
    week_budget   {length [h]: max number of windows of that length over the whole horizon}   (None = no limit)
    day_budget    {length [h]: max number of windows of that length on each day}              (None = no limit)
    first_server  optional ("HH:MM", "HH:MM"): the first lane of `rates` is open for that whole interval on every day; it is not
                  optimised and does not use the budgets.
No other constraint: a window lies inside the day and a lane hosts one window at a time.

Notation: day n, slot t = 0..T-1 (from the first slot with arrivals of any day to the end of the day), dt = slot length in
minutes, a[n,t] = expected arrivals in slot t, mu_g = pax per slot of each lane in rate group g.

Variables
    y[n,g,l,s]  integer >= 0   number of windows of length l that start in slot s on lanes of group g. Lanes with the same rate
                               are interchangeable, so they are aggregated; the windows are assigned to lanes afterwards with
                               first fit, which is exact for intervals.
    Q[n,t]      >= 0           fluid queue at the end of slot t

Derived quantities (linear in y)
    open[n,g,t] = sum over l, and over the starts s that cover slot t, of y[n,g,l,s]     lanes of group g open in slot t
    c[n,t]      = sum_g mu_g * open[n,g,t] + fixed lane                                 capacity of slot t (pax)

Constraints
    (1) open[n,g,t] <= |g|
        A group cannot have more lanes open than it owns.
    (2) Q[n,t] >= Q[n,t-1] + a[n,t] - c[n,t],   Q[n,-1] = 0
        Queue balance (Lindley recursion in its fluid form): what is queued at the end of slot t is at least what was queued
        before, plus the arrivals, minus what the open lanes can serve. The queue has no reason to be larger than the
        right-hand side, because the objective penalises it, so the inequality holds with equality at the optimum.
    (3) Q[n,T-1] = 0
        Nobody is left in the queue at midnight: every passenger is served by the open lanes (no drain in the model).
    (4) sum over n,g,s of y[n,g,l,s] <= week_budget[l]       for every length l
        Maximum number of windows of each length over the whole horizon.
    (5) sum over g,s of y[n,g,l,s] <= day_budget[l]          for every length l and every day n
        Maximum number of windows of each length on each day.

Objective (single, no weights): total waiting time = dt * sum of the trapezoids of Q over the day, plus a tiny cost per window
so that a window with no effect on the queue is not opened. Every passenger is served by midnight, so total wait / pax is the mean
wait of all passengers: the same quantity as fluid_wait and as the simulator's queue time (Little's law: the area under the queue is
the sum of the waits). The trapezoid is exact when the queue does not empty inside a slot and a slight over-estimate otherwise.
A drain rate does not enter the model: it is only used afterwards, by fluid_approx and by the simulator, for what a schedule leaves
unserved in a stochastic run.

Output: schedules[day] = {lane: [(start, end), ...]} for every lane, in priority order (res.rates). df_curves[day] covers the whole
day (the slots before the model have no arrivals and no windows). Columns: time, demand, processing (capacity of the open lanes),
queue_end, servers.
demand_grid[day] / demand_grid_eff[day] (rows = labels) are the demand layers and the demand each lane sees after inheriting what
the lanes below left uncovered, the same objects as in the DP pipeline, so plot_day shows both results alike.
"""
import dataclasses
import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from app.services.utils import get_processing_rate_by_label


# ----------------------------------------------------------------------------- data
def arrivals_by_day(arrivals: pd.Series) -> pd.DataFrame:
    """
    Series of expected pax per slot over several days (what preprocessing.get_flights returns, DatetimeIndex with a regular
    step) -> DataFrame days x slots on a full-day grid (columns = slot start as time of day, missing slots = 0).
    """
    step = arrivals.index[1] - arrivals.index[0]
    day = arrivals.index.normalize()
    df = pd.DataFrame({"day": day, "tod": arrivals.index - day, "v": arrivals.to_numpy(float)})
    out = df.pivot_table(index="day", columns="tod", values="v", aggfunc="sum")
    full = pd.to_timedelta(np.arange(int(pd.Timedelta(days=1) / step)) * (step / pd.Timedelta(minutes=1)), unit="min")
    out = out.reindex(columns=full).fillna(0.0)
    out.index.name = "day"
    return out


# ----------------------------------------------------------------------------- result
@dataclasses.dataclass
class WeeklyMILPResult:
    windows: pd.DataFrame        # one row per window: day, lane, length_h, start, end, start_slot, length_slots
    schedules: dict              # day -> {lane label: [(start, end), ...]}  (same format as PlannerResults.server_schedule)
    df_curves: dict              # day -> DataFrame(time, demand, processing, queue_end, servers), full day
    labels: list                 # lane labels in priority order (the rows of the demand grids)
    rates: dict                  # lane label -> pax per slot, in priority order
    demand_grid: dict            # day -> (n_lanes, T) demand layers in [0, 1], like the grid of the DP pipeline
    demand_grid_eff: dict        # day -> same shape: what each lane sees after inheriting what the lanes below left uncovered
    info: dict

def _effective_grid(D: np.ndarray, coverages: list) -> np.ndarray:
    """Demand each row sees when it inherits what the rows below left uncovered (same as coverage_dp.effective_grid)."""
    rho = D.sum(axis=0)
    n_open, out = np.zeros(D.shape[1]), np.empty_like(D)
    for r in range(D.shape[0]):
        out[r] = np.clip(rho - n_open, 0.0, 1.0)
        n_open += coverages[r]
    return out

def _first_fit(windows, labels):
    """Assign windows [(start, length)] to lanes `labels` (interval graph: first fit by start time is exact)."""
    free_at, out = {r: -1 for r in labels}, {r: [] for r in labels}
    for s, l in sorted(windows, key=lambda w: (w[0], -w[1])):
        r = next(r for r in labels if free_at[r] <= s)
        out[r].append((s, l)); free_at[r] = s + l
    return out

# ----------------------------------------------------------------------------- MILP
def solve_weekly_milp(arrivals: pd.DataFrame, server_registry: dict, lengths, week_budget: Optional[dict] = None,
                      day_budget: Optional[dict] = None,
                      first_server: Optional[tuple] = None,
                      window_cost: float = 1e-6, time_limit: Optional[float] = None, mip_gap: float = 0.0,
                      verbose: bool = False) -> WeeklyMILPResult:
    """
    first_server : see the module docstring.
    window_cost : tiny cost per window so that windows with no effect on the queue are not opened.
    time_limit : seconds; mip_gap: relative gap.
    """
    A_full = arrivals.copy()
    tod_full = pd.TimedeltaIndex(A_full.columns)
    dt = float((tod_full[1] - tod_full[0]) / pd.Timedelta(minutes=1))
    # model horizon: from the first slot with arrivals (of any day) to the end of the day, so that the queue can be cleared by
    # lanes that stay open after the last arrival; the earlier slots are dropped
    if not (A_full.to_numpy(float) > 0).any():
        raise ValueError("no arrivals")
    off = int(np.flatnonzero(A_full.to_numpy(float).sum(axis=0) > 0)[0])      # first slot of the model, on the full-day grid
    A, tod = A_full.iloc[:, off:], tod_full[off:]
    days = list(A.index)
    a = A.to_numpy(float)
    N, T = a.shape
    if (a < 0).any():
        raise ValueError("arrivals must be non-negative")

    # lanes grouped by rate (interchangeable)
    rates, _ = get_processing_rate_by_label(server_registry, dt)
    rates = {str(k): float(v) for k, v in rates.items()}
    fixed_cap, fixed_cnt, lab0 = np.zeros(T), np.zeros(T), None
    free = dict(rates)
    if first_server is not None:                               # fixed lane: out of the optimisation
        lo_f, hi_f = (pd.Timedelta(f"{h}:00") for h in first_server)
        lab0 = next(iter(rates))
        on = np.asarray((tod >= lo_f) & (tod < hi_f))
        fixed_cap[on], fixed_cnt[on] = rates[lab0], 1.0
        free.pop(lab0)
        if not free:
            raise ValueError("no lane left to optimise besides the first server")
    groups = {}
    for lab, mu in free.items():
        groups.setdefault(round(float(mu), 9), []).append(lab)
    G = list(groups.items())                                   # [(mu, [labels])]

    # lengths in slots; budgets keyed by length in hours
    hours = sorted({float(h) for h in lengths})
    cells = {h: int(round(h * 60.0 / dt)) for h in hours}
    if any(abs(cells[h] * dt / 60.0 - h) > 1e-9 for h in hours):
        raise ValueError(f"lengths {hours} h are not a multiple of the slot ({dt:g} min)")
    if max(cells.values()) > T:
        raise ValueError("longest window does not fit between the first arrival and midnight")
    wb = {float(h): v for h, v in (week_budget or {}).items()}
    db = {float(h): v for h, v in (day_budget or {}).items()}
    for name, b in (("week_budget", wb), ("day_budget", db)):
        bad = set(b) - set(hours)
        if bad:
            raise ValueError(f"{name} has lengths {sorted(bad)} that are not in lengths={hours}")

    cover = {h: [list(range(max(0, t - cells[h] + 1), min(t, T - cells[h]) + 1)) for t in range(T)] for h in hours}
    m = pyo.ConcreteModel()
    idx = [(n, g, h, s) for n in range(N) for g in range(len(G)) for h in hours for s in range(T - cells[h] + 1)]
    m.I = pyo.Set(initialize=idx, dimen=4)
    m.y = pyo.Var(m.I, domain=pyo.NonNegativeIntegers)
    m.Q = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.NonNegativeReals)

    # lanes of group g open in slot t of day n (linear in y), built once
    opened = {(n, g, t): pyo.quicksum(m.y[n, g, h, s] for h in hours for s in cover[h][t])
              for n in range(N) for g in range(len(G)) for t in range(T)}

    m.lanes = pyo.ConstraintList()
    m.queue = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            for g, (mu, labs) in enumerate(G):
                # (1) a group cannot have more lanes open than it owns
                m.lanes.add(opened[n, g, t] <= len(labs))
            # (2) queue balance: previous queue + arrivals - capacity of the open lanes
            cap_t = pyo.quicksum(float(mu) * opened[n, g, t] for g, (mu, _) in enumerate(G)) + float(fixed_cap[t])
            m.queue.add(m.Q[n, t] >= (m.Q[n, t - 1] if t > 0 else 0.0) + float(a[n, t]) - cap_t)
        # (3) nobody is left in the queue at midnight
        m.queue.add(m.Q[n, T - 1] <= 0)

    def count(n=None, h=None):
        return pyo.quicksum(m.y[i] for i in idx if (n is None or i[0] == n) and (h is None or i[2] == h))

    m.week = pyo.ConstraintList()
    for h, cap_ in wb.items():
        # (4) at most week_budget[h] windows of length h over the whole horizon
        m.week.add(count(h=h) <= int(cap_))
    m.day = pyo.ConstraintList()
    for n in range(N):
        for h, cap_ in db.items():
            # (5) at most day_budget[h] windows of length h on day n
            m.day.add(count(n=n, h=h) <= int(cap_))

    wait_area = pyo.quicksum(dt * 0.5 * ((m.Q[n, t - 1] if t > 0 else 0.0) + m.Q[n, t]) for n in range(N) for t in range(T))
    m.obj = pyo.Objective(expr=wait_area + float(window_cost) * pyo.quicksum(m.y[i] for i in idx), sense=pyo.minimize)

    opt = pyo.SolverFactory("appsi_highs")
    opt.config.stream_solver = bool(verbose)
    opt.config.mip_gap = float(mip_gap)
    opt.highs_options["output_flag"] = bool(verbose)
    if time_limit:
        opt.config.time_limit = float(time_limit)
        opt.highs_options["time_limit"] = float(time_limit)
    quiet = logging.getLogger("highs_quiet"); quiet.setLevel(logging.CRITICAL)
    opt.config.solver_output_logger = quiet
    t0 = time.time()
    res = opt.solve(m, load_solutions=False)                   # check the termination before loading
    tc = res.solver.termination_condition
    if tc == pyo.TerminationCondition.infeasible:
        raise RuntimeError("MILP infeasible: with these budgets and lanes the queue cannot be empty at midnight")
    if tc not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"MILP failed ({tc})")
    m.solutions.load_from(res)
    try:
        bound = float(res.problem.lower_bound)
    except Exception:
        bound = float("nan")

    # ---- solution: curves on the full-day grid of the arrivals
    chosen = [(i, int(round(pyo.value(m.y[i])))) for i in idx if pyo.value(m.y[i]) > 0.5]
    T_full, labels = len(tod_full), list(rates)                  # labels in the order of rates (first = highest priority)
    mean_rate = float(np.mean(list(rates.values())))             # pax per slot of an average lane (demand layers, as in the DP)
    rows, schedules, curves, grids, grids_eff = [], {}, {}, {}, {}
    for n, day in enumerate(days):
        sched = {lab: [] for lab in labels}
        cap, servers = np.zeros(T_full), [[] for _ in range(T_full)]
        if lab0 is not None:                                      # fixed lane, as given
            on = np.asarray((tod_full >= lo_f) & (tod_full < hi_f))
            cap[on] += rates[lab0]
            for t in np.flatnonzero(on):
                servers[t].append(lab0)
            sched[lab0].append((day + lo_f, day + hi_f))
            rows.append(dict(day=day, lane=lab0, length_h=(hi_f - lo_f) / pd.Timedelta(hours=1), start=day + lo_f, end=day + hi_f,
                             start_slot=None, length_slots=None, fixed=True))
        for g, (mu, labs) in enumerate(G):
            wins = [(s, cells[h]) for (nn, gg, h, s), k in chosen if nn == n and gg == g for _ in range(k)]
            for lab, ws in _first_fit(wins, labs).items():
                for s, l in sorted(ws):
                    s_full = off + s                              # slot on the full-day grid
                    start, end = day + tod_full[s_full], day + tod_full[s_full] + pd.Timedelta(minutes=l * dt)
                    sched[lab].append((start, end))
                    rows.append(dict(day=day, lane=lab, length_h=l * dt / 60.0, start=start, end=end, start_slot=s_full,
                                     length_slots=l, fixed=False))
                    cap[s_full:s_full + l] += mu
                    for t in range(s_full, s_full + l):
                        servers[t].append(lab)
        schedules[day] = sched

        # queue: model slots are off .. T_full-1 of the full-day grid
        q_full = np.zeros(T_full)
        q_full[off:] = [pyo.value(m.Q[n, t]) for t in range(T)]
        a_full = A_full.loc[day].to_numpy(float)
        curves[day] = pd.DataFrame(dict(
            time=day + tod_full, demand=a_full, processing=cap, queue_end=q_full, servers=[tuple(x) for x in servers]))

        # demand layers and what each lane sees after inheriting, as in the DP pipeline
        t_full = day + tod_full
        open_ = [np.any([np.asarray((t_full >= s) & (t_full < e)) for s, e in sched[lab]], axis=0) if sched[lab] else np.zeros(T_full)
                 for lab in labels]
        grids[day] = np.clip(a_full[None, :] / mean_rate - np.arange(len(labels))[:, None], 0.0, 1.0)
        grids_eff[day] = _effective_grid(grids[day], open_)
    windows = pd.DataFrame(rows, columns=["day", "lane", "length_h", "start", "end", "start_slot", "length_slots", "fixed"])

    obj = float(pyo.value(m.obj))
    n_pax = float(a.sum())
    area = float(pyo.value(wait_area))
    info = dict(status=str(tc), wait_area=area, wait_mean=area / n_pax if n_pax > 0 else float("nan"),
                n_windows=int((~windows["fixed"]).sum()),
                windows_by_length=windows[~windows["fixed"]].groupby("length_h").size().to_dict() if len(windows) else {},
                bound=bound, gap=(obj - bound) / abs(obj) if np.isfinite(bound) and obj else float("nan"),
                n_integers=len(idx), solve_seconds=time.time() - t0)
    return WeeklyMILPResult(windows=windows, schedules=schedules, df_curves=curves, labels=labels, demand_grid=grids,
                            demand_grid_eff=grids_eff, rates=rates, info=info)


# ----------------------------------------------------------------------------- check
def check_with_fluid(res: WeeklyMILPResult, arrivals: pd.DataFrame, drain_rate: Optional[float] = None,
                     refine: int = 15) -> pd.DataFrame:
    """
    Independent check of the MILP: the capacity of every slot is rebuilt from the schedules (lane rates and window times, not from
    the model; rates = res.rates) on the full-day grid of `arrivals`, and the mean wait is recomputed with fluid_approx.fluid_stats (drain_rate in pax per hour, default None: the
    queue is empty at midnight by construction, so the drain is not used). Returns one row per day plus a row 'all' (weighted by pax):
        pax, milp_wait (area under df_curves queue_end / pax), fluid_wait (recomputed), diff, diff_pct, plus the fluid p50, p90,
        p95, P(W>15).
    The two means agree up to the trapezoid (the MILP slightly over-estimates when the queue empties inside a slot).
    """
    import app.services.fluid_approx as fa
    rates = res.rates
    tod = pd.TimedeltaIndex(arrivals.columns)
    dt = float((tod[1] - tod[0]) / pd.Timedelta(minutes=1))
    rows = []
    for day in arrivals.index:
        a = arrivals.loc[day].to_numpy(float)
        t = day + tod
        cap = np.zeros(len(tod))
        for lab, ivs in res.schedules[day].items():
            for s, e in ivs:
                cap[np.asarray((t >= pd.Timestamp(s)) & (t < pd.Timestamp(e)))] += rates[str(lab)]
        st = fa.fluid_stats(a, cap, dt, refine=refine, drain_rate=drain_rate)
        c = res.df_curves[day]
        q = c["queue_end"].to_numpy(float)
        area = dt * float(np.sum(0.5 * (np.concatenate([[0.0], q[:-1]]) + q)))
        pax = float(a.sum())
        rows.append(dict(day=day, pax=pax, milp_wait=area / pax if pax else np.nan, fluid_wait=st["mean"],
                         fluid_p50=st["p50"], fluid_p90=st["p90"], fluid_p95=st["p95"], fluid_P15=st["P(W>15)"]))
    out = pd.DataFrame(rows).set_index("day")
    w = out["pax"]
    tot = {c: float(np.average(out[c], weights=w)) for c in out.columns if c != "pax"}
    out.loc["all"] = {"pax": float(w.sum()), **tot}
    out["diff"] = out["milp_wait"] - out["fluid_wait"]
    out["diff_pct"] = 100 * out["diff"] / out["fluid_wait"]
    return out