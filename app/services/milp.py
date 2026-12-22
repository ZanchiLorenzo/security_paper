"""
Integrated weekly MILP
 
Inputs
    arrivals        DataFrame (days x slots): expected pax per slot.
    server_registry lane registry of the lanes to optimize; pax per slot of every lane from get_processing_rate_by_label.
    lengths         allowed window lengths, in hours
    length_total    {length [h]: max number of windows of that length over the whole horizon}
    length_per_day  {length [h]: max number of windows of that length on each day}
    drain_rate      pax per hour served once all the lanes are closed
    service_hours   optional service hours: at least one lane must be open in every slot that overlaps [start, end).
    same_windows    optional consistency between days: the windows (length, start) of this set are the same on every day
 
Notation: day n, slot t = 0..T-1 (from the first slot with arrivals or with required service of any day to the end of the day),
dt = slot length in minutes,
a[n,t] = expected arrivals in slot t, mu_g = pax per slot of each lane of rate group g.
y[n,g,l,s] (integer) = windows of length l starting in slot s on lanes of group g. Lanes with the same rate are interchangeable;
the windows are assigned to lanes afterwards with first fit.
With the drain (d = pax per slot): z[n,t] (binary, t < T) = 1 if the drain is active in slot t; nondecreasing in t, and no lane open
where it is 1; the capacity of slot t gets + d z[n,t]. Slots T .. T+E-1 come after midnight: no arrivals, no lane, capacity d, queue
empty at the end. E = ceil(max_n sum_t a[n,t] / d): the drain alone can clear any queue, since the queue at midnight is at most
the demand of the day.

Output: a ScheduleResult (results.py). info: status, solve_seconds, gap, bound, wait_area (waiting time of the model, area
under Q, pax * min), wait_mean (wait_area / pax), n_integers, drain_rate, and, with the drain, drain_used (the drain served
someone on some day), drain_slots (slots in which it served someone, over the horizon) and drain_slots_by_day.

Progress (progress=True): the solver reports every improving solution and its bounds while it runs (HiGHS callbacks), so
one long run tells where a shorter time limit would have stopped:
    res.extras["progress"]     DataFrame time_s, objective, bound: incumbent and bound over time
    milp_incumbent(res, t)     the best schedule after t seconds, as a ScheduleResult (None if there was none yet)
"""
import dataclasses
import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import math
import pyomo.environ as pyo

from app.services.utils import get_processing_rate_by_label, sort_labels_by_priority
from app.services.results import ScheduleResult, build_result, first_fit, service_slots

class MILPInfeasible(RuntimeError):
    """Proved infeasible: with these budgets the queue cannot be empty at midnight (without drain) or the service hours cannot be covered."""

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
    rates: dict                  # {lane: pax per slot}, priority order
    G: list                      # [(mu, [labels])] lanes grouped by rate
    hours: list
    cells: dict                  # length [h] -> slots
    wb: dict                     # week budget {length: max windows}
    db: dict                     # day budget {length: max windows}
    cover: dict                  # length -> for every slot t, the start slots of the windows that cover t
    idx: list                    # index set of y: (day, group, length, start slot)
    same: list                   # set C of consistency between days: [(length [h], start slot)]
    open_slots: list             # [day n] -> model slots of the service hours (at least one lane open)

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

def _setup(arrivals, server_registry, lengths, week_budget, day_budget, same_windows=None,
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
    rates = {str(lab): rates[str(lab)] for lab in sort_labels_by_priority(server_registry)}   # lanes to optimise, priority order
    if not rates:
        raise ValueError("server_registry has no lane to optimise")
    groups = {}
    for lab, mu in rates.items():
        groups.setdefault(round(float(mu), 9), []).append(lab)
    G = list(groups.items())

    hours = sorted({float(h) for h in lengths})
    cells = {h: int(round(h * 60.0 / dt)) for h in hours}
    if any(abs(cells[h] * dt / 60.0 - h) > 1e-9 for h in hours):
        raise ValueError(f"lengths {hours} h are not a multiple of the slot ({dt:g} min)")
    all_hours = hours
    hours = [h for h in hours if cells[h] <= T]              # a window longer than the horizon cannot be opened: left out
    if not hours:
        raise ValueError("no window length fits between the first arrival (or required service) and midnight")
    cells = {h: cells[h] for h in hours}
    wb = {float(h): v for h, v in (week_budget or {}).items()}
    db = {float(h): v for h, v in (day_budget or {}).items()}
    for name, b in (("length_total", wb), ("length_per_day", db)):
        bad = set(b) - set(all_hours)
        if bad:
            raise ValueError(f"{name} has lengths {sorted(bad)} that are not in lengths={all_hours}")
    wb = {h: v for h, v in wb.items() if h in cells}         # budgets of the left-out lengths do not apply
    db = {h: v for h, v in db.items() if h in cells}

    # drain: pax per slot, and the slots after midnight it needs to clear the largest possible queue at midnight (the whole
    # demand of the busiest day: the windows and the drain can only lower it)
    d, E = None, 0
    if drain_rate is not None:
        if drain_rate <= 0:
            raise ValueError("drain_rate must be > 0 (or None: no drain)")
        d = float(drain_rate) * dt / 60.0
        E = int(np.ceil(float(a.sum(axis=1).max()) / d - 1e-9))

    cover = {h: [list(range(max(0, t - cells[h] + 1), min(t, T - cells[h]) + 1)) for t in range(T)] for h in hours}
    idx = [(n, g, h, s) for n in range(N) for g in range(len(G)) for h in hours for s in range(T - cells[h] + 1)]
    same = _same_pairs(same_windows, hours, cells, tod, T, dt)
    open_slots = [[t - off for t in req_full[day]] for day in A.index]                    # model grid
    return _Setup(A_full, tod_full, dt, off, list(A.index), a, d, E, rates, G, hours, cells, wb, db, cover, idx, same,
                  open_slots)

SAMPLE_SECONDS = 1.0         # progress=True: the bound is recorded at most once per SAMPLE_SECONDS

class _Progress:
    """Incumbents and bounds of HiGHS while it runs: every improving solution (the counts y), and the bound once a second."""

    def __init__(self, m, S: _Setup):
        self.m, self.S = m, S
        self.log = []                # (time [s], objective of the incumbent, bound)
        self.incumbents = []         # (time [s], objective, y as integers in the order of S.idx)

    def attach(self, opt):
        """Subscribe to the callbacks of the HiGHS model that opt will solve (opt.set_instance must have been called)."""
        h = opt._solver_model
        if not hasattr(h, "cbMipImprovingSolution"):
            raise RuntimeError("progress=True needs a highspy with callbacks (cbMipImprovingSolution, cbMipInterrupt)")
        cols = opt._pyomo_var_to_solver_var_map
        self.cols = np.array([cols[id(self.m.y[i])] for i in self.S.idx])
        h.cbMipImprovingSolution.subscribe(self._improving)
        h.cbMipInterrupt.subscribe(self._sample)                     # called often: the bound is sampled once a second

    def _improving(self, e):
        d = e.data_out
        y = np.rint(np.asarray(d.mip_solution)[self.cols]).astype(int)
        self.incumbents.append((float(d.running_time), float(d.mip_primal_bound), y))
        self.log.append((float(d.running_time), float(d.mip_primal_bound), float(d.mip_dual_bound)))

    def _sample(self, e):
        d = e.data_out
        t = float(d.running_time)
        if not self.log or t - self.log[-1][0] >= SAMPLE_SECONDS:
            self.log.append((t, float(d.mip_primal_bound), float(d.mip_dual_bound)))


def _solve(m, time_limit, mip_gap, verbose, progress: Optional[_Progress] = None):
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
    if progress is not None:                     # the HiGHS model is built now, so that the callbacks can be attached to it
        opt.set_instance(m)
        progress.attach(opt)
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

def _windows(S: _Setup, chosen) -> list:
    """[(index of y, count)] -> windows (day, lane, start slot on the day grid, length in slots), lanes by first fit."""
    windows = []
    for n, day in enumerate(S.days):
        for g, (mu, labs) in enumerate(S.G):                                 # windows of a group -> its lanes
            wins = [(s, S.cells[h]) for (nn, gg, h, s), k in chosen if nn == n and gg == g for _ in range(k)]
            for lab, ws in first_fit(wins, labs).items():
                windows += [(day, lab, S.off + s, l) for s, l in ws]       # model slot -> day grid
    return windows


def _result(m, S: _Setup, tc, bound: float, wait_area: float, t0: float,
            progress: Optional[_Progress] = None) -> ScheduleResult:
    """Windows of the solved model -> ScheduleResult. wait_area: total waiting time of the model [pax * min]."""
    chosen = [(i, int(round(pyo.value(m.y[i])))) for i in S.idx if pyo.value(m.y[i]) > 0.5]
    windows = _windows(S, chosen)

    N, T = S.a.shape
    drain = {}
    if S.d is not None:                                  # slots in which the drain served someone: active, with pax to serve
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
                wait_area=wait_area, wait_mean=wait_area / n_pax if n_pax > 0 else float("nan"),
                n_integers=len(S.idx) + (N * T if S.d is not None else 0),
                drain_rate=None if S.d is None else S.d * 60.0 / S.dt)
    if S.d is not None:
        info.update(drain_used=any(v > 0 for v in drain.values()), drain_slots=int(sum(drain.values())),
                    drain_slots_by_day=drain)
    extras = {}
    if progress is not None:
        extras["progress"] = pd.DataFrame(progress.log, columns=["time_s", "objective", "bound"]).sort_values(
            "time_s", kind="stable").reset_index(drop=True)
        extras["incumbents"] = [(t, obj, _windows(S, [(i, int(k)) for i, k in zip(S.idx, y) if k > 0]))
                                for t, obj, y in progress.incumbents]
        extras["arrivals"], extras["n_pax"] = S.A_full, n_pax
    return build_result("milp", S.A_full, S.rates, windows, S.hours, info=info, days=S.days, extras=extras)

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
    # capacity of slot t (pax): open lanes of every group at their rate, and the drain; after midnight only the drain
    def capacity(n, t):
        if t >= T:
            return S.d
        cap = pyo.quicksum(float(mu) * opened[n, g, t] for g, (mu, _) in enumerate(S.G))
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
            if drain and t < T - 1:                      # once active, the drain stays active
                m.drain.add(m.z[n, t] <= m.z[n, t + 1])
        for t in range(TE):
            # queue balance: queue at the end of slot t >= queue before + arrivals - capacity (equality at the optimum)
            a_t = float(S.a[n, t]) if t < T else 0.0
            m.queue.add(m.Q[n, t] >= (m.Q[n, t - 1] if t > 0 else 0.0) + a_t - capacity(n, t))
        # nobody is left in the queue at the end: at midnight without drain, after the slots of the drain with it
        m.empty.add(m.Q[n, TE - 1] <= 0)

    # service hours: at least one lane open in every required slot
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

def solve_weekly_milp(arrivals: pd.DataFrame, server_registry: dict,
                      lengths, length_total: Optional[dict] = None, length_per_day: Optional[dict] = None,
                      time_limit: Optional[float] = None, mip_gap: float = 0.0,
                      verbose: bool = False, same_windows=None, drain_rate: Optional[float] = None,
                      service_hours=None, progress: bool = False) -> ScheduleResult:
    """
    Model A: minimum waiting time
    drain_rate : pax per hour served once all the lanes are closed (see the module docstring); None = queue empty at midnight.
    service_hours : slots in which at least one lane must be open (see the module docstring); None = no service required.
    same_windows : windows (length, start) that must be the same on every day (None, "all" or [(length_h, "HH:MM"), ...]).
    window_cost : tiny cost per window, in the units of the objective (waiting time in pax * hours)
    time_limit : seconds; mip_gap: relative gap.
    progress : record incumbents and bounds while the solver runs (see the module docstring and milp_incumbent).
    """
    window_cost = 1e-6
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, same_windows, drain_rate, service_hours)
    m, wait_area = _build_model(S)

    # objective: waiting time + tiny cost per window
    m.obj = pyo.Objective(expr=wait_area / 60.0 + float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.minimize)

    rec = _Progress(m, S) if progress else None
    t0 = time.time()
    tc, bound = _solve(m, time_limit, mip_gap, verbose, rec)
    return _result(m, S, tc, bound, wait_area=float(pyo.value(wait_area)), t0=t0, progress=rec)


def milp_incumbent(res: ScheduleResult, t: float) -> Optional[ScheduleResult]:
    """
    The best schedule the solver had after t seconds of a run with progress=True: the result a run with time_limit=t would
    have given, up to the timing of the solver. None if it had no solution yet.
    info: status ("optimal" if the run was proved optimal by then, else "time_limit"), solve_seconds = t, objective, bound
    (best bound at t), gap, wait_mean (waiting time of the model [min]: objective without the window cost, per pax).
    """
    if "incumbents" not in res.extras:
        raise ValueError("the result has no progress: solve it with progress=True")
    inc = [x for x in res.extras["incumbents"] if x[0] <= t]
    if not inc:
        return None
    t_inc, obj, windows = inc[-1]
    log = res.extras["progress"]
    log = log[log["time_s"] <= t]
    bound = float(log["bound"].max()) if len(log) else float("nan")       # the bound only grows (minimisation)
    optimal = str(res.info["status"]) == "optimal" and t >= res.info["solve_seconds"]
    if optimal:                                                           # the final bound proves it
        bound = float(res.info["bound"])
    wait = (obj - 1e-6 * len(windows)) * 60.0 / res.extras["n_pax"]          # objective: pax * h + window cost
    info = dict(status="optimal" if optimal else "time_limit", solve_seconds=float(t), objective=obj, bound=bound,
                gap=abs(obj - bound) / abs(obj) if np.isfinite(bound) and obj else float("nan"),
                wait_mean=wait, incumbent_time_s=t_inc, drain_rate=res.info.get("drain_rate"))
    return build_result("milp", res.extras["arrivals"], res.rates, windows, res.lengths, info=info, days=res.days)