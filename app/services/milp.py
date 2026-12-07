"""
Integrated weekly MILP: decides, for every day of the horizon and every group of lanes, how many windows of each length open
and where they start.
 
Inputs
    arrivals        DataFrame (days x slots) from security_class.arrivals_by_day: expected pax per slot, index = days, columns =
                    slot start as time of day. Queues do not carry over from one day to the next.
    server_registry lane registry; pax per slot of every lane from get_processing_rate_by_label. The order of the lanes is the
                    priority order; the first one is the fixed lane when first_server is used.
    lengths         allowed window lengths, in hours
    length_total    {length [h]: max number of windows of that length over the whole horizon}   (None = no limit)
    length_per_day   {length [h]: max number of windows of that length on each day}              (None = no limit)
    first_server    optional ("HH:MM", "HH:MM"): the first lane is open for that interval on every day; it is not optimised and
                    does not use the budgets.
    same_windows    optional consistency between days: the windows (length, start) of this set are the same on every day, i.e.
                    y[n,g,l,s] = y[n',g,l,s] for every pair of days n != n', every group g and every (l, s) of the set. The set is
                    given as pairs (length [h], start "HH:MM"); a start None stands for all the starts of that length; "all" for
                    every admissible (length, start). None = no constraint. The starts must be slots of the model grid.
 
Notation: day n, slot t = 0..T-1 (from the first slot with arrivals of any day to the end of the day), dt = slot length in minutes,
a[n,t] = expected arrivals in slot t, mu_g = pax per slot of each lane of rate group g.
y[n,g,l,s] (integer) = windows of length l starting in slot s on lanes of group g. Lanes with the same rate are interchangeable;
the windows are assigned to lanes afterwards with first fit, which is exact for intervals.
Model B: mean rate mu_bar of ALL the lanes, rho = a / mu_bar, h[n,t] = covered load of slot t in lane units,
    h <= rho, h <= capacity / mu_bar, maximise  sum h - theta * (lane-slots opened).
    coverage of a schedule = sum min(a, capacity) / sum a  (coverage_of_schedules).
Model B*: step 1 solve B (value V*); step 2 solve A plus  sum h - theta * lane-slots >= V* - rel_tol * |V*|.
 
Output: schedules[day] = {lane: [(start, end), ...]} in priority order (res.rates). df_curves[day] covers the whole day; columns:
time, demand, processing (capacity of the open lanes), queue_end, servers. For B the queue is the fluid queue of the schedule,
computed afterwards (it can be > 0 at midnight).
info: status, wait_area, wait_mean, n_windows, windows_by_length, bound, gap, n_integers, solve_seconds.
"""
import dataclasses
import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from app.services.utils import get_processing_rate_by_label, sort_labels_by_priority

# result
@dataclasses.dataclass
class WeeklyMILPResult:
    windows: pd.DataFrame        # one row per window: day, lane, length_h, start, end, start_slot, length_slots, fixed
    schedules: dict              # day -> {lane label: [(start, end), ...]}  (same format as PlannerResults.server_schedule)
    df_curves: dict              # day -> DataFrame(time, demand, processing, queue_end, servers), full day
    labels: list                 # lane labels in priority order
    rates: dict                  # lane label -> pax per slot, in priority order
    info: dict

def _first_fit(windows, labels):
    """Assign windows [(start, length)] to lanes `labels` (interval graph: first fit by start time is exact)."""
    free_at, out = {r: -1 for r in labels}, {r: [] for r in labels}
    for s, l in sorted(windows, key=lambda w: (w[0], -w[1])):
        r = next(r for r in labels if free_at[r] <= s)
        out[r].append((s, l)); free_at[r] = s + l
    return out

# data shared by the models
@dataclasses.dataclass
class _Setup:
    """Grid, lanes, window lengths and budgets."""
    A_full: pd.DataFrame
    tod_full: pd.TimedeltaIndex
    dt: float
    off: int                     # first slot of the model on the full-day grid
    days: list
    a: np.ndarray                # (N, T) arrivals of the model slots
    rates: dict
    mean_rate: float             # pax per slot of an average lane
    fixed_cap: np.ndarray        # (T,) capacity of the fixed lane
    lab0: Optional[str]
    lo_f: Optional[pd.Timedelta]
    hi_f: Optional[pd.Timedelta]
    G: list                      # [(mu, [labels])] free lanes grouped by rate
    hours: list
    cells: dict                  # length [h] -> slots
    wb: dict                     # week budget {length: max windows}
    db: dict                     # day budget {length: max windows}
    cover: dict                  # length -> for every slot t, the start slots of the windows that cover t
    idx: list                    # index set of y: (day, group, length, start slot)
    same: list                   # set C of consistency between days: [(length [h], start slot)]

def _same_pairs(same_windows, hours, cells, tod, T, dt) -> list:
    """Set C of (length [h], start slot of the model) whose windows are the same on every day (see module docstring)."""
    if same_windows is None:
        return []
    if isinstance(same_windows, str):
        if same_windows != "all":
            raise ValueError("same_windows must be None, 'all' or a list of (length, start) pairs")
        return [(h, s) for h in hours for s in range(T - cells[h] + 1)]
    pairs = set()
    for h, start in same_windows:
        h = float(h)
        if h not in cells:
            raise ValueError(f"same_windows: length {h} h is not in lengths={hours}")
        if start is None:                                        # every start of this length
            pairs.update((h, s) for s in range(T - cells[h] + 1))
            continue
        x = (pd.Timedelta(f"{start}:00") if isinstance(start, str) else pd.Timedelta(start)) - tod[0]
        s = x / pd.Timedelta(minutes=dt)
        if abs(s - round(s)) > 1e-9 or not 0 <= round(s) <= T - cells[h]:
            raise ValueError(f"same_windows: a window of {h} h cannot start at {start} (slots of the model: from {tod[0]} every "
                             f"{dt:g} min, the window must end by midnight)")
        pairs.add((h, int(round(s))))
    return sorted(pairs)

def _setup(arrivals, server_registry, lengths, week_budget, day_budget, first_server, same_windows=None) -> _Setup:
    A_full = arrivals.copy()
    tod_full = pd.TimedeltaIndex(A_full.columns)
    dt = float((tod_full[1] - tod_full[0]) / pd.Timedelta(minutes=1))
    # model horizon: from the first slot with arrivals (of any day) to the end of the day, so that the queue can be cleared by
    # lanes that stay open after the last arrival; the earlier slots are dropped
    if not (A_full.to_numpy(float) > 0).any():
        raise ValueError("no arrivals")
    off = int(np.flatnonzero(A_full.to_numpy(float).sum(axis=0) > 0)[0])
    A, tod = A_full.iloc[:, off:], tod_full[off:]
    a = A.to_numpy(float)
    N, T = a.shape
    if (a < 0).any():
        raise ValueError("arrivals must be non-negative")

    rates, _ = get_processing_rate_by_label(server_registry, dt)
    rates = {str(k): float(v) for k, v in rates.items()}
    rates = {str(lab): rates[str(lab)] for lab in sort_labels_by_priority(server_registry)}   # priority order, not registry order
    fixed_cap, lab0, lo_f, hi_f = np.zeros(T), None, None, None
    free = dict(rates)
    if first_server is not None:                               # fixed lane: out of the optimisation
        lo_f, hi_f = (pd.Timedelta(f"{h}:00") for h in first_server)
        lab0 = next(iter(rates))
        fixed_cap[np.asarray((tod >= lo_f) & (tod < hi_f))] = rates[lab0]
        free.pop(lab0)
        if not free:
            raise ValueError("no lane left to optimise besides the first server")
    groups = {}
    for lab, mu in free.items():
        groups.setdefault(round(float(mu), 9), []).append(lab)
    G = list(groups.items())

    hours = sorted({float(h) for h in lengths})
    cells = {h: int(round(h * 60.0 / dt)) for h in hours}
    if any(abs(cells[h] * dt / 60.0 - h) > 1e-9 for h in hours):
        raise ValueError(f"lengths {hours} h are not a multiple of the slot ({dt:g} min)")
    if max(cells.values()) > T:
        raise ValueError("longest window does not fit between the first arrival and midnight")
    wb = {float(h): v for h, v in (week_budget or {}).items()}
    db = {float(h): v for h, v in (day_budget or {}).items()}
    for name, b in (("length_total", wb), ("length_per_day", db)):
        bad = set(b) - set(hours)
        if bad:
            raise ValueError(f"{name} has lengths {sorted(bad)} that are not in lengths={hours}")

    cover = {h: [list(range(max(0, t - cells[h] + 1), min(t, T - cells[h]) + 1)) for t in range(T)] for h in hours}
    idx = [(n, g, h, s) for n in range(N) for g in range(len(G)) for h in hours for s in range(T - cells[h] + 1)]
    same = _same_pairs(same_windows, hours, cells, tod, T, dt)
    return _Setup(A_full, tod_full, dt, off, list(A.index), a, rates, float(np.mean(list(rates.values()))), fixed_cap, lab0,
                  lo_f, hi_f, G, hours, cells, wb, db, cover, idx, same)

def _solve(m, time_limit, mip_gap, verbose, upper_bound: bool = False):
    """appsi_highs. Returns (termination condition, best bound). Raises RuntimeError if infeasible or failed."""
    opt = pyo.SolverFactory("appsi_highs")
    opt.config.stream_solver = bool(verbose)
    opt.config.mip_gap = float(mip_gap)
    opt.highs_options["output_flag"] = bool(verbose)
    if time_limit:
        opt.config.time_limit = float(time_limit)
        opt.highs_options["time_limit"] = float(time_limit)
    if not verbose:
        quiet = logging.getLogger("highs_quiet"); quiet.setLevel(logging.CRITICAL)
        opt.config.solver_output_logger = quiet
    res = opt.solve(m, load_solutions=False, tee=bool(verbose))
    tc = res.solver.termination_condition
    if tc == pyo.TerminationCondition.infeasible:
        raise RuntimeError("MILP infeasible: with these budgets and lanes the queue cannot be empty at midnight")
    if tc not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"MILP failed ({tc})")
    m.solutions.load_from(res)
    try:
        bound = float(res.problem.upper_bound if upper_bound else res.problem.lower_bound)
    except Exception:
        bound = float("nan")
    return tc, bound

def _result(m, S: _Setup, tc, bound: float, wait_area: Optional[float] = None, t0: float = None) -> WeeklyMILPResult:
    """Schedules, curves and info from the solved model. wait_area=None: no queue in the model (B): the fluid queue of the
    schedule (no drain) is computed afterwards."""
    tod_full, off, dt = S.tod_full, S.off, S.dt
    T = S.a.shape[1]
    T_full, labels = len(tod_full), list(S.rates)                # labels in the order of rates (first = highest priority)
    chosen = [(i, int(round(pyo.value(m.y[i])))) for i in S.idx if pyo.value(m.y[i]) > 0.5]
    rows, schedules, curves = [], {}, {}
    area_fluid = 0.0
    for n, day in enumerate(S.days):
        sched = {lab: [] for lab in labels}
        cap, servers = np.zeros(T_full), [[] for _ in range(T_full)]
        if S.lab0 is not None:                                    # fixed lane, as given
            on = np.asarray((tod_full >= S.lo_f) & (tod_full < S.hi_f))
            cap[on] += S.rates[S.lab0]
            for t in np.flatnonzero(on):
                servers[t].append(S.lab0)
            sched[S.lab0].append((day + S.lo_f, day + S.hi_f))
            rows.append(dict(day=day, lane=S.lab0, length_h=(S.hi_f - S.lo_f) / pd.Timedelta(hours=1), start=day + S.lo_f,
                             end=day + S.hi_f, start_slot=None, length_slots=None, fixed=True))
        for g, (mu, labs) in enumerate(S.G):
            wins = [(s, S.cells[h]) for (nn, gg, h, s), k in chosen if nn == n and gg == g for _ in range(k)]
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

        a_full = S.A_full.loc[day].to_numpy(float)
        q_full = np.zeros(T_full)
        if hasattr(m, "Q"):                                       # queue of the model (model slots are off .. T_full-1)
            q_full[off:] = [pyo.value(m.Q[n, t]) for t in range(T)]
        else:                                                     # fluid queue of the schedule (no drain)
            q = 0.0
            for t in range(T_full):
                q = max(0.0, q + a_full[t] - cap[t])
                q_full[t] = q
        area_fluid += float(dt * 0.5 * (np.r_[0.0, q_full[:-1]] + q_full).sum())
        curves[day] = pd.DataFrame(dict(
            time=day + tod_full, demand=a_full, processing=cap, queue_end=q_full, servers=[tuple(x) for x in servers]))
    windows = pd.DataFrame(rows, columns=["day", "lane", "length_h", "start", "end", "start_slot", "length_slots", "fixed"])

    obj = float(pyo.value(m.obj))
    n_pax = float(S.a.sum())
    area = area_fluid if wait_area is None else wait_area
    info = dict(status=str(tc), wait_area=area, wait_mean=area / n_pax if n_pax > 0 else float("nan"),
                n_windows=int((~windows["fixed"]).sum()),
                windows_by_length=windows[~windows["fixed"]].groupby("length_h").size().to_dict() if len(windows) else {},
                bound=bound, gap=abs(obj - bound) / abs(obj) if np.isfinite(bound) and obj else float("nan"),
                n_integers=len(S.idx), solve_seconds=time.time() - t0 if t0 else float("nan"))
    return WeeklyMILPResult(windows=windows, schedules=schedules, df_curves=curves, labels=labels, rates=S.rates, info=info)

# model A: minimum waiting time
def solve_weekly_milp(arrivals: pd.DataFrame, server_registry: dict,
                      lengths, length_total: Optional[dict] = None, length_per_day: Optional[dict] = None, first_server: Optional[tuple] = None,
                      window_cost: float = 1e-6, time_limit: Optional[float] = None, mip_gap: float = 0.0,
                      verbose: bool = False, same_windows=None) -> WeeklyMILPResult:
    """
    Model A: minimum waiting time
    same_windows : windows (length, start) that must be the same on every day (None, "all" or [(length_h, "HH:MM"), ...]).
    window_cost : tiny cost per window so that a window with no effect on the queue is not opened.
    time_limit : seconds; mip_gap: relative gap.
    """
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, first_server, same_windows)
    N, T = S.a.shape
    n_groups = len(S.G)

    m = pyo.ConcreteModel()

    # ---- variables
    # y[n,g,l,s]: number of windows of length l starting in slot s, on day n, on lanes of rate group g
    m.I = pyo.Set(initialize=S.idx, dimen=4)
    m.y = pyo.Var(m.I, domain=pyo.NonNegativeIntegers)
    # Q[n,t]: fluid queue (pax) at the end of slot t of day n
    m.Q = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.NonNegativeReals)

    # ---- derived quantities (linear in y)
    # lanes of group g open in slot t: windows of any length that start in a slot covering t
    opened = {(n, g, t): pyo.quicksum(m.y[n, g, h, s] for h in S.hours for s in S.cover[h][t])
              for n in range(N) for g in range(n_groups) for t in range(T)}
    # capacity of slot t (pax): open lanes of every group at their rate, plus the fixed lane
    capacity = {(n, t): pyo.quicksum(float(mu) * opened[n, g, t] for g, (mu, _) in enumerate(S.G)) + float(S.fixed_cap[t])
                for n in range(N) for t in range(T)}

    # ---- constraints
    m.lanes = pyo.ConstraintList()
    m.queue = pyo.ConstraintList()
    m.empty = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            # (2) a group cannot have more lanes open than it owns
            for g, (mu, labs) in enumerate(S.G):
                m.lanes.add(opened[n, g, t] <= len(labs))
            # (3) queue balance: queue at the end of slot t >= queue before + arrivals - capacity of the open lanes
            #     (equality at the optimum, since the objective penalises the queue)
            m.queue.add(m.Q[n, t] >= (m.Q[n, t - 1] if t > 0 else 0.0) + float(S.a[n, t]) - capacity[n, t])
        # (5) nobody is left in the queue at midnight
        m.empty.add(m.Q[n, T - 1] <= 0)

    # (6) windows of each length over the whole horizon
    m.week = pyo.ConstraintList()
    for h, limit in S.wb.items():
        m.week.add(pyo.quicksum(m.y[i] for i in S.idx if i[2] == h) <= int(limit))
    # (7) windows of each length on each day
    m.day = pyo.ConstraintList()
    for n in range(N):
        for h, limit in S.db.items():
            m.day.add(pyo.quicksum(m.y[i] for i in S.idx if i[0] == n and i[2] == h) <= int(limit))

    # (8) consistency between days: for every (length, start) of the set, every group has the same number of windows on every day
    #     (y[n] = y[n'] for all n != n' is the same as y[n] = y[first day] for all n)
    m.same = pyo.ConstraintList()
    for h, s in S.same:
        for n in range(1, N):
            for g in range(n_groups):
                m.same.add(m.y[n, g, h, s] == m.y[0, g, h, s])

    # ---- objective: total waiting time = dt * area under Q (trapezoids) + tiny cost per window
    wait_area = pyo.quicksum(S.dt * 0.5 * ((m.Q[n, t - 1] if t > 0 else 0.0) + m.Q[n, t]) for n in range(N) for t in range(T))
    m.obj = pyo.Objective(expr=wait_area + float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.minimize)

    t0 = time.time()
    tc, bound = _solve(m, time_limit, mip_gap, verbose)
    return _result(m, S, tc, bound, wait_area=float(pyo.value(wait_area)), t0=t0)

# coverage of a given schedule
def coverage_of_schedules(schedules: dict, arrivals: pd.DataFrame, rates: dict, theta: float = 0.0,
                          fixed_label: Optional[str] = None) -> dict:
    """
    Coverage of schedules {day: {lane: [(start, end), ...]}} on the full-day grid of `arrivals`, with the real lane rates.
    coverage = sum min(a, capacity) / sum a;  C = covered load in lane units (mean rate of all the lanes), U = lane-slots opened
    (the fixed lane, `fixed_label`, is not counted), value = C - theta * U (the objective of model B).
    Works for any schedule (model A, B, B*, DP pipeline).
    """
    rates = {str(k): float(v) for k, v in rates.items()}
    mu_bar = float(np.mean(list(rates.values())))
    tod = pd.TimedeltaIndex(arrivals.columns)
    covered, pax, C, U = 0.0, 0.0, 0.0, 0
    for day, sched in schedules.items():
        a = arrivals.loc[day].to_numpy(float)
        t = day + tod
        cap = np.zeros(len(tod))
        for lab, ivs in sched.items():
            for s, e in ivs:
                on = np.asarray((t >= pd.Timestamp(s)) & (t < pd.Timestamp(e)))
                cap[on] += rates[str(lab)]
                if fixed_label is None or str(lab) != str(fixed_label):
                    U += int(on.sum())
        covered += float(np.minimum(a, cap).sum())
        pax += float(a.sum())
        C += float(np.minimum(a / mu_bar, cap / mu_bar).sum())
    return dict(coverage=covered / pax if pax else float("nan"), C=C, U=U, value=C - theta * U)





# ----------------------------------------------------------------------------- pieces of B and B*

def _add_windows(S: _Setup):
    """Variables y and constraints (1), (4), (5). Returns the model and open[n,g,t] (linear in y)."""
    m = pyo.ConcreteModel()
    N, T = S.a.shape
    m.I = pyo.Set(initialize=S.idx, dimen=4)
    m.y = pyo.Var(m.I, domain=pyo.NonNegativeIntegers)
    opened = {(n, g, t): pyo.quicksum(m.y[n, g, h, s] for h in S.hours for s in S.cover[h][t])
              for n in range(N) for g in range(len(S.G)) for t in range(T)}

    m.lanes = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            for g, (mu, labs) in enumerate(S.G):
                m.lanes.add(opened[n, g, t] <= len(labs))                              # (1)

    m.week = pyo.ConstraintList()
    for h, limit in S.wb.items():
        m.week.add(pyo.quicksum(m.y[i] for i in S.idx if i[2] == h) <= int(limit))     # (4)
    m.day = pyo.ConstraintList()
    for n in range(N):
        for h, limit in S.db.items():
            m.day.add(pyo.quicksum(m.y[i] for i in S.idx if i[0] == n and i[2] == h) <= int(limit))   # (5)
    return m, opened

def _capacity(S: _Setup, opened: dict, n: int, t: int):
    """c[n,t]: pax capacity of slot t of day n (open lanes + fixed lane), linear in y."""
    return pyo.quicksum(float(mu) * opened[n, g, t] for g, (mu, _) in enumerate(S.G)) + float(S.fixed_cap[t])

def _add_queue(m, S: _Setup, opened: dict):
    """Variables Q and constraints (2), (3) of model A. Returns the waiting-time area (expression)."""
    N, T = S.a.shape
    m.Q = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.NonNegativeReals)
    m.queue = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            m.queue.add(m.Q[n, t] >= (m.Q[n, t - 1] if t > 0 else 0.0) + float(S.a[n, t]) - _capacity(S, opened, n, t))   # (2)
        m.queue.add(m.Q[n, T - 1] <= 0)                                                                                  # (3)
    return pyo.quicksum(S.dt * 0.5 * ((m.Q[n, t - 1] if t > 0 else 0.0) + m.Q[n, t]) for n in range(N) for t in range(T))

def _add_coverage(m, S: _Setup, opened: dict, theta: float):
    """Variables h and constraints (6), (7) of model B. Returns the coverage value  sum h - theta * lane-slots  (expression)."""
    N, T = S.a.shape
    m.h = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.NonNegativeReals)
    m.cov = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            m.cov.add(m.h[n, t] <= float(S.a[n, t]) / S.mean_rate)                     # (6) not more than the load
            m.cov.add(m.h[n, t] <= _capacity(S, opened, n, t) / S.mean_rate)           # (7) not more than the capacity
    lane_slots = pyo.quicksum(S.cells[i[2]] * m.y[i] for i in S.idx)
    return pyo.quicksum(m.h[n, t] for n in range(N) for t in range(T)) - float(theta) * lane_slots

# ----------------------------------------------------------------------------- model B: maximum coverage
def solve_weekly_coverage_milp(arrivals: pd.DataFrame, server_registry: dict, lengths, length_total: Optional[dict] = None,
                               length_per_day: Optional[dict] = None, first_server: Optional[tuple] = None, theta: float = 0.0,
                               window_cost: float = 1e-6, time_limit: Optional[float] = None, mip_gap: float = 0.0,
                               verbose: bool = False) -> WeeklyMILPResult:
    """
    Model B: maximum coverage. Same arguments and result as solve_weekly_milp, plus theta in [0, 1] = price of an open lane-slot
    (theta = 0: the whole budget is used if it helps the coverage).
    info['wait_mean'] is the fluid waiting time of the schedule WITHOUT drain (what is left at midnight is not counted).
    """
    if not 0 <= theta <= 1:
        raise ValueError("theta must be in [0, 1]")
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, first_server)
    m, opened = _add_windows(S)                                                       # y, (1), (4), (5)
    cov_value = _add_coverage(m, S, opened, theta)                                    # h, (6), (7)
    m.obj = pyo.Objective(expr=cov_value - float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.maximize)
    t0 = time.time()
    tc, bound = _solve(m, time_limit, mip_gap, verbose, upper_bound=True)
    return _result(m, S, tc, bound, t0=t0)


# ----------------------------------------------------------------------------- model B*: tie-break
def solve_weekly_coverage_lex(arrivals: pd.DataFrame, server_registry: dict, lengths, length_total: Optional[dict] = None,
                              length_per_day: Optional[dict] = None, first_server: Optional[tuple] = None, theta: float = 0.0,
                              window_cost: float = 1e-6, time_limit: Optional[float] = None,
                              time_limit_wait: Optional[float] = None, rel_tol: float = 1e-2, mip_gap: float = 0.0,
                              verbose: bool = False):
    """
    Model B* (tie-break), returns (res_B, res_Bstar).
      step 1: model B -> res_B and its value V* = C - theta U.
      step 2: model A plus (8) coverage value >= V* - rel_tol |V*| -> res_Bstar, the minimum waiting time among the
              (near) coverage-optimal schedules. None if none of them empties the queue at midnight.
    time_limit is for step 1, time_limit_wait for step 2 (default: the same).
    """
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, first_server)
    res_b = solve_weekly_coverage_milp(arrivals, server_registry, lengths, length_total, length_per_day, first_server,
                                       theta=theta, window_cost=window_cost, time_limit=time_limit, mip_gap=mip_gap,
                                       verbose=verbose)
    value_b = coverage_of_schedules(res_b.schedules, arrivals, res_b.rates, theta=theta, fixed_label=S.lab0)["value"]
    floor = value_b - max(rel_tol * abs(value_b), 1e-7)

    m, opened = _add_windows(S)                                                       # y, (1), (4), (5)
    wait_area = _add_queue(m, S, opened)                                              # Q, (2), (3)
    cov_value = _add_coverage(m, S, opened, theta)                                    # h, (6), (7)
    m.floor = pyo.Constraint(expr=cov_value >= float(floor))                          # (8)
    m.obj = pyo.Objective(expr=wait_area + float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.minimize)
    t0 = time.time()
    try:
        tc, bound = _solve(m, time_limit_wait if time_limit_wait is not None else time_limit, mip_gap, verbose)
    except RuntimeError as e:
        logging.getLogger(__name__).warning(f"tie-break (step 2) failed: {e}")
        return res_b, None
    res_s = _result(m, S, tc, bound, wait_area=float(pyo.value(wait_area)), t0=t0)
    res_s.info["floor"] = floor
    return res_b, res_s


# ----------------------------------------------------------------------------- smallest feasible budget
def min_windows_to_clear(arrivals: pd.DataFrame, server_registry: dict, length: float, day_budget: Optional[int] = None,
                         first_server: Optional[tuple] = None, time_limit: Optional[float] = None, verbose: bool = False) -> dict:
    """
    Smallest number of windows of `length` hours (single length) with which the queue is empty at midnight on every day (model A
    constraints (1)-(3), no weekly budget; optional daily budget). The days are independent, so this is also the minimum of
    each day. It is the smallest weekly budget for which models A and B* are feasible.
    Returns dict(total=int, by_day={day: int}). Raises RuntimeError if the lanes (or the daily budget) cannot empty the queue.
    """
    S = _setup(arrivals, server_registry, [length], None, None if day_budget is None else {float(length): day_budget}, first_server)
    m, opened = _add_windows(S)
    _add_queue(m, S, opened)
    m.obj = pyo.Objective(expr=pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.minimize)
    _solve(m, time_limit, 0.0, verbose)
    by_day = {day: int(round(sum(pyo.value(m.y[i]) for i in S.idx if i[0] == n))) for n, day in enumerate(S.days)}
    return dict(total=sum(by_day.values()), by_day=by_day)