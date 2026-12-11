"""
Integrated weekly MILP
 
Inputs
    arrivals        DataFrame (days x slots) from security_class.arrivals_by_day: expected pax per slot.
    server_registry lane registry of the lanes to optimise; pax per slot of every lane from get_processing_rate_by_label. The order
                    of the lanes is the priority order.
    lengths         allowed window lengths, in hours
    length_total    {length [h]: max number of windows of that length over the whole horizon}
    length_per_day   {length [h]: max number of windows of that length on each day}
    fixed_server    optional dict, separate from the registry: {"label", "processing_rate", "processing_unit" [min], "start_time",
                    "end_time"} ("HH:MM"). A lane that serves processing_rate pax every processing_unit minutes and is open between
                    start_time and end_time on every day; it is not optimised and does not use the budgets.
    drain_rate      pax per hour served once all the lanes are closed, the fixed one included (the drain of the simulator and of
                    fluid_approx). The queue left at midnight is served by the drain in E extra slots after midnight, with no
                    arrivals; every passenger is served, so the model is feasible for every budget. None = no drain: the queue
                    must be empty at midnight (the model can then be infeasible).
    service_hours   optional service hours: at least one lane (any lane, the fixed one included) must be open in every slot that
                    overlaps [start, end). (start, end) for every day or {day: (start, end)}, as "HH:MM" or Timestamps (see
                    results.service_slots; results.service_hours_from_flights builds them from the departures). The windows that
                    provide this service use the budgets like any other window. None = no service required.
    same_windows    optional consistency between days: the windows (length, start) of this set are the same on every day, i.e.
                    y[n,g,l,s] = y[n',g,l,s] for every pair of days n != n', every group g and every (l, s) of the set. The set is
                    given as pairs (length [h], start "HH:MM"); a start None stands for all the starts of that length; "all" for
                    every admissible (length, start). None = no constraint. The starts must be slots of the model grid.
 
Notation: day n, slot t = 0..T-1 (from the first slot with arrivals or with required service of any day to the end of the day),
dt = slot length in minutes,
a[n,t] = expected arrivals in slot t, mu_g = pax per slot of each lane of rate group g.
y[n,g,l,s] (integer) = windows of length l starting in slot s on lanes of group g. Lanes with the same rate are interchangeable;
the windows are assigned to lanes afterwards with first fit, which is exact for intervals.
Service hours: sum_g u[n,g,t] + 1[fixed lane open in t] >= 1 for every required slot t of day n (slots with the fixed lane open
are left out, the constraint holds there already).
With the drain (d = pax per slot): z[n,t] (binary, t < T) = 1 if the drain is active in slot t; nondecreasing in t, 0 while the
fixed lane is open, and no lane open where it is 1; the capacity of slot t gets + d z[n,t]. Slots T .. T+E-1 come after midnight:
no arrivals, no lane, capacity d, queue empty at the end. E = slots the drain needs to empty the largest queue the fixed lane alone
would leave at midnight, an upper bound of the queue at midnight of any schedule.

Output: a ScheduleResult (results.py). info: status, solve_seconds, gap, bound, wait_area (waiting time of the model, area
under Q, pax * min), wait_mean (wait_area / pax), n_integers, drain_rate, and, with the drain, drain_used (the drain served
someone on some day), drain_slots (slots in which it served someone, over the horizon) and drain_slots_by_day.
"""
import dataclasses
import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import math
import pyomo.environ as pyo

from app.services.utils import get_processing_rate_by_label, sort_labels_by_priority, _fixed_lane
from app.services.results import ScheduleResult, build_result, first_fit, slots_between, service_slots

class MILPInfeasible(RuntimeError):
    """Proved infeasible: with these budgets the queue cannot be empty at midnight or the service hours cannot be covered."""

class MILPNoSolution(RuntimeError):
    """Time limit reached without any feasible solution: unknown, not proved infeasible."""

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
    d: Optional[float]           # pax per slot served by the drain, None = no drain
    E: int                       # slots after midnight, in which only the drain works (0 without drain)
    rates: dict
    fixed_cap: np.ndarray        # (T,) capacity of the fixed lane
    fixed_label: Optional[str]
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
    open_slots: list             # [day n] -> model slots of the service hours without the fixed lane (at least one lane open)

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

def _setup(arrivals, server_registry, lengths, week_budget, day_budget, fixed_server, same_windows=None,
           drain_rate=None, service_hours=None) -> _Setup:
    A_full = arrivals.copy()
    tod_full = pd.TimedeltaIndex(A_full.columns)
    dt = float((tod_full[1] - tod_full[0]) / pd.Timedelta(minutes=1))
    # model horizon: from the first slot with arrivals or with required service (of any day) to the end of the day, so that the
    # queue can be cleared by lanes that stay open after the last arrival; the earlier slots are dropped
    if not (A_full.to_numpy(float) > 0).any():
        raise ValueError("no arrivals")
    off = int(np.flatnonzero(A_full.to_numpy(float).sum(axis=0) > 0)[0])
    req_full = service_slots(service_hours, list(A_full.index), tod_full)        # required slots, on the day grid
    if any(req_full.values()):
        off = min(off, min(min(v) for v in req_full.values() if v))
    A, tod = A_full.iloc[:, off:], tod_full[off:]
    a = A.to_numpy(float)
    N, T = a.shape
    if (a < 0).any():
        raise ValueError("arrivals must be non-negative")

    rates, _ = get_processing_rate_by_label(server_registry, dt)
    rates = {str(k): float(v) for k, v in rates.items()}
    free = {str(lab): rates[str(lab)] for lab in sort_labels_by_priority(server_registry)}   # lanes to optimise, priority order
    if not free:
        raise ValueError("server_registry has no lane to optimise")
    fixed_cap, fixed_label, lo_f, hi_f = np.zeros(T), None, None, None
    rates = dict(free)
    if fixed_server is not None:                               # fixed lane: separate from the registry, out of the optimisation
        fixed_label, mu_f, lo_f, hi_f = _fixed_lane(fixed_server, dt, set(free))
        fixed_cap[np.asarray((tod >= lo_f) & (tod < hi_f))] = mu_f
        rates = {fixed_label: mu_f, **free}                           # in the output the fixed lane comes first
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

    # drain: pax per slot, and the slots after midnight it needs for the largest possible queue at midnight (the queue that the
    # fixed lane alone leaves: windows and drain can only lower it)
    d, E = None, 0
    if drain_rate is not None:
        if drain_rate <= 0:
            raise ValueError("drain_rate must be > 0 (or None: no drain)")
        d = float(drain_rate) * dt / 60.0
        tails = np.cumsum((a - fixed_cap[None, :])[:, ::-1], axis=1)
        E = int(np.ceil(max(0.0, float(tails.max())) / d - 1e-9))

    cover = {h: [list(range(max(0, t - cells[h] + 1), min(t, T - cells[h]) + 1)) for t in range(T)] for h in hours}
    idx = [(n, g, h, s) for n in range(N) for g in range(len(G)) for h in hours for s in range(T - cells[h] + 1)]
    same = _same_pairs(same_windows, hours, cells, tod, T, dt)
    open_slots = [[t - off for t in req_full[day] if fixed_cap[t - off] <= 0] for day in A.index]   # model grid, no fixed lane
    return _Setup(A_full, tod_full, dt, off, list(A.index), a, d, E, rates, fixed_cap, fixed_label,
                  lo_f, hi_f, G, hours, cells, wb, db, cover, idx, same, open_slots)

def _solve(m, time_limit, mip_gap, verbose):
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
        raise MILPInfeasible("MILP infeasible: with these budgets and lanes the queue cannot be empty at midnight (without drain) "
                             "or the service hours cannot be covered")
    if tc not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"MILP failed ({tc})")
    try:
        m.solutions.load_from(res)
    except ValueError as e:                      # time limit reached with no solution: Pyomo has nothing to load
        raise MILPNoSolution(f"no feasible solution within time_limit={time_limit} s") from e

    try:
        bound = float(res.problem.lower_bound)
    except Exception:
        bound = float("nan")
    return tc, bound

def _result(m, S: _Setup, tc, bound: float, wait_area: float, t0: float) -> ScheduleResult:
    """Windows of the solved model -> ScheduleResult. wait_area: total waiting time of the model [pax * min]."""
    chosen = [(i, int(round(pyo.value(m.y[i])))) for i in S.idx if pyo.value(m.y[i]) > 0.5]
    fixed_slots = slots_between(S.tod_full, S.lo_f, S.hi_f) if S.fixed_label is not None else None
    windows = []
    for n, day in enumerate(S.days):
        if fixed_slots is not None:
            windows.append((day, S.fixed_label) + fixed_slots)
        for g, (mu, labs) in enumerate(S.G):                                 # windows of a group -> its lanes
            wins = [(s, S.cells[h]) for (nn, gg, h, s), k in chosen if nn == n and gg == g for _ in range(k)]
            for lab, ws in first_fit(wins, labs).items():
                windows += [(day, lab, S.off + s, l) for s, l in ws]       # model slot -> day grid

    drain = {}
    if S.d is not None:                                  # slots in which the drain served someone: active, with pax to serve
        N, T = S.a.shape
        for n, day in enumerate(S.days):
            used = 0
            for t in range(T + S.E):
                active = t >= T or pyo.value(m.z[n, t]) > 0.5
                waiting = (pyo.value(m.Q[n, t - 1]) if t > 0 else 0.0) + (S.a[n, t] if t < T else 0.0)
                used += int(active and waiting > 1e-6)
            drain[day] = used
    obj = float(pyo.value(m.obj))
    n_pax = float(S.a.sum())
    info = dict(status=str(tc), solve_seconds=time.time() - t0,
                gap=abs(obj - bound) / abs(obj) if np.isfinite(bound) and obj else float("nan"), bound=bound,
                wait_area=wait_area, wait_mean=wait_area / n_pax if n_pax > 0 else float("nan"), n_integers=len(S.idx),
                drain_rate=None if S.d is None else S.d * 60.0 / S.dt)
    if S.d is not None:
        info.update(drain_used=any(v > 0 for v in drain.values()), drain_slots=int(sum(drain.values())),
                    drain_slots_by_day=drain)
    return build_result("milp", S.A_full, S.rates, windows, S.hours, fixed_label=S.fixed_label, info=info, days=S.days)

# model: minimum waiting time
def _build_model(S: _Setup):
    """Variables, queue, drain and budget constraints shared by the models. Returns (model, wait_area expression)."""
    N, T = S.a.shape
    TE = T + S.E                                         # slots of the day and slots after midnight
    n_groups = len(S.G)
    drain = S.d is not None

    m = pyo.ConcreteModel()

    # ---- variables
    # y[n,g,l,s]: number of windows of length l starting in slot s, on day n, on lanes of rate group g
    m.I = pyo.Set(initialize=S.idx, dimen=4)
    m.y = pyo.Var(m.I, domain=pyo.NonNegativeIntegers)
    # Q[n,t]: fluid queue (pax) at the end of slot t of day n, slots after midnight included
    m.Q = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, TE - 1), domain=pyo.NonNegativeReals)
    # z[n,t]: 1 if the drain is active in slot t of day n (after midnight it always is: not a variable there)
    if drain:
        m.z = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.Binary)

    # ---- derived quantities (linear in y and z)
    # lanes of group g open in slot t: windows of any length that start in a slot covering t
    opened = {(n, g, t): pyo.quicksum(m.y[n, g, h, s] for h in S.hours for s in S.cover[h][t])
              for n in range(N) for g in range(n_groups) for t in range(T)}
    # capacity of slot t (pax): open lanes of every group at their rate, the fixed lane and the drain; after midnight the drain
    def capacity(n, t):
        if t >= T:
            return S.d
        cap = pyo.quicksum(float(mu) * opened[n, g, t] for g, (mu, _) in enumerate(S.G)) + float(S.fixed_cap[t])
        return cap + S.d * m.z[n, t] if drain else cap

    # ---- constraints
    m.lanes = pyo.ConstraintList()
    m.drain = pyo.ConstraintList()
    m.queue = pyo.ConstraintList()
    m.empty = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            # a group cannot have more lanes open than it owns, and none where the drain is active
            for g, (mu, labs) in enumerate(S.G):
                m.lanes.add(opened[n, g, t] <= len(labs) * ((1 - m.z[n, t]) if drain else 1))
            if drain:
                if t < T - 1:                            # once active, the drain stays active
                    m.drain.add(m.z[n, t] <= m.z[n, t + 1])
                if S.fixed_cap[t] > 0:                   # no drain while the fixed lane is open
                    m.z[n, t].fix(0)
        for t in range(TE):
            # queue balance: queue at the end of slot t >= queue before + arrivals - capacity (equality at the optimum)
            a_t = float(S.a[n, t]) if t < T else 0.0
            m.queue.add(m.Q[n, t] >= (m.Q[n, t - 1] if t > 0 else 0.0) + a_t - capacity(n, t))
        # nobody is left in the queue at the end: at midnight without drain, after the slots of the drain with it
        m.empty.add(m.Q[n, TE - 1] <= 0)

    # service hours: at least one lane open in every required slot (the slots with the fixed lane open are left out)
    m.service = pyo.ConstraintList()
    for n in range(N):
        for t in S.open_slots[n]:
            m.service.add(pyo.quicksum(opened[n, g, t] for g in range(n_groups)) >= 1)

    # windows of each length over the whole horizon
    m.week = pyo.ConstraintList()
    for h, limit in S.wb.items():
        m.week.add(pyo.quicksum(m.y[i] for i in S.idx if i[2] == h) <= int(limit))
    # windows of each length on each day
    m.day = pyo.ConstraintList()
    for n in range(N):
        for h, limit in S.db.items():
            m.day.add(pyo.quicksum(m.y[i] for i in S.idx if i[0] == n and i[2] == h) <= int(limit))

    # consistency between days: for every (length, start) of the set, every group has the same number of windows on every day
    #     (y[n] = y[n'] for all n != n' is the same as y[n] = y[first day] for all n)
    m.same = pyo.ConstraintList()
    for h, s in S.same:
        for n in range(1, N):
            for g in range(n_groups):
                m.same.add(m.y[n, g, h, s] == m.y[0, g, h, s])

    # total waiting time = dt * area under Q (trapezoids), slots after midnight included
    wait_area = pyo.quicksum(S.dt * 0.5 * ((m.Q[n, t - 1] if t > 0 else 0.0) + m.Q[n, t]) for n in range(N) for t in range(TE))
    return m, wait_area

# model: minimum waiting time
def solve_weekly_milp(arrivals: pd.DataFrame, server_registry: dict,
                      lengths, length_total: Optional[dict] = None, length_per_day: Optional[dict] = None, fixed_server: Optional[dict] = None,
                      window_cost: float = 1e-6, time_limit: Optional[float] = None, mip_gap: float = 0.0,
                      verbose: bool = False, same_windows=None, drain_rate: Optional[float] = None,
                      service_hours=None) -> ScheduleResult:
    """
    Model A: minimum waiting time
    drain_rate : pax per hour served once all the lanes are closed (see the module docstring); None = queue empty at midnight.
    service_hours : slots in which at least one lane must be open (see the module docstring); None = no service required.
    same_windows : windows (length, start) that must be the same on every day (None, "all" or [(length_h, "HH:MM"), ...]).
    window_cost : tiny cost per window so that a window with no effect on the queue is not opened.
    time_limit : seconds; mip_gap: relative gap.
    """
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, fixed_server, same_windows, drain_rate,
               service_hours)
    m, wait_area = _build_model(S)
    # objective: waiting time + tiny cost per window
    m.obj = pyo.Objective(expr=wait_area + float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.minimize)

    t0 = time.time()
    tc, bound = _solve(m, time_limit, mip_gap, verbose)
    return _result(m, S, tc, bound, wait_area=float(pyo.value(wait_area)), t0=t0)

# minimum weekly budget with which model A is feasible
def min_windows_to_clear(arrivals: pd.DataFrame, server_registry: dict, length: float, day_budget: Optional[int] = None,
                         fixed_server: Optional[dict] = None, time_limit: Optional[float] = None,
                         verbose: bool = False, same_windows=None, service_hours=None) -> dict:
    """
    Smallest number of windows of `length` hours (single length) with which the queue is empty at midnight on every day: the
    constraints of model A (service hours included) without the weekly budget (optional daily budget) and without drain. It is the smallest weekly budget
    for which solve_weekly_milp without drain is feasible (with the drain every budget is). Without same_windows the days are independent, so the total is the sum of the minimum of each
    day; with same_windows they are coupled and the minimum can be higher.
    Returns dict(total, by_day={day: windows}, optimal, lower_bound). optimal=False: the time limit stopped the search, total is an
    upper bound of the minimum and lower_bound the proved minimum so far.
    Raises MILPInfeasible if the lanes (or the daily budget, or the consistency constraint) cannot empty the queue, MILPNoSolution
    if the time limit ends without any solution.
    """
    S = _setup(arrivals, server_registry, [length], None, None if day_budget is None else {float(length): day_budget},
               fixed_server, same_windows, service_hours=service_hours)
    m, _ = _build_model(S)
    m.obj = pyo.Objective(expr=pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.minimize)
    tc, bound = _solve(m, time_limit, 0.0, verbose)
    by_day = {day: int(round(sum(pyo.value(m.y[i]) for i in S.idx if i[0] == n))) for n, day in enumerate(S.days)}
    return dict(total=sum(by_day.values()), by_day=by_day, optimal=tc == pyo.TerminationCondition.optimal,
                lower_bound=math.ceil(bound - 1e-6) if np.isfinite(bound) else None)