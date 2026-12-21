"""
Coverage MILP with carry-over of the uncovered load (model O2-b), experimental.

Same inputs, decisions (y[n,g,l,s]), budgets, service hours and consistency as milp_coverage.py. The only difference: the load that
the open lanes cannot serve in a slot is not lost, it is inherited by the next slots (a backlog, i.e. a fluid queue without drain).

Notation (units of lanes of rate mu_bar, as in milp_coverage.py)
    rho[n,t]  = a[n,t] / mu_bar          load arriving in slot t
    cbar[n,t] = sum_g (mu_g / mu_bar) u[n,g,t]   capacity
    c[n,t]    covered (served) load of slot t, b[n,t] backlog at the end of slot t (b[n,-1] = 0)
    max   sum c - theta sum u - lam sum b - window_cost sum y
    s.t.  c[n,t] <= cbar[n,t]
          b[n,t] = b[n,t-1] + rho[n,t] - c[n,t],   b >= 0      (so c[n,t] <= rho[n,t] + b[n,t-1])
          lanes, service hours, week and day budgets, consistency: as in milp_coverage.py
    The backlog left at the end of the day is lost (no drain), as the load not covered in milp_coverage.py.

    lam = 0: the delay is free (serving a passenger later is worth as much as serving him now), only the passengers never served count.
    lam > 0: every unit of backlog costs lam per slot: the model prefers capacity where the queue is. For theta -> 0, window costs -> 0
    the problem is the queue MILP with the objective "sum of the queues" (rectangle rule, no drain, budgets instead of cost).

Output: ScheduleResult, method "milp_cov_bl". info: status, solve_seconds, gap, bound, objective, covered (served load / demand, in [0, 1]),
open_lane_slots, backlog_slots (sum b, in lane-slots), wait_proxy (min, = mu_bar sum b dt / pax: mean wait if the queue was constant
in the slot), theta, lam, n_integers.
"""
import time
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from app.services.utils import mean_processing_rate
from app.services.results import ScheduleResult, build_result, first_fit
from app.services.milp import _Setup, _setup
from app.services.milp_coverage import _solve_max


def _build_backlog_model(S: _Setup, mu_bar: float, theta: float, lam: float, window_cost: float):
    """Returns (model, served load, open lane-slots, backlog lane-slots) expressions."""
    N, T = S.a.shape
    n_groups = len(S.G)
    m = pyo.ConcreteModel()

    m.I = pyo.Set(initialize=S.idx, dimen=4)
    m.y = pyo.Var(m.I, domain=pyo.NonNegativeIntegers)
    m.c = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.NonNegativeReals)     # served load
    m.b = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.NonNegativeReals)     # backlog, end of slot

    opened = {(n, g, t): pyo.quicksum(m.y[n, g, h, s] for h in S.hours for s in S.cover[h][t])
              for n in range(N) for g in range(n_groups) for t in range(T)}
    capacity = {(n, t): pyo.quicksum(float(mu) / mu_bar * opened[n, g, t] for g, (mu, _) in enumerate(S.G))
                for n in range(N) for t in range(T)}

    m.cover_cap = pyo.ConstraintList()
    m.balance = pyo.ConstraintList()
    m.lanes = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            m.cover_cap.add(m.c[n, t] <= capacity[n, t])                                        # c <= capacity
            prev = m.b[n, t - 1] if t > 0 else 0.0
            m.balance.add(m.b[n, t] == prev + float(S.a[n, t]) / mu_bar - m.c[n, t])            # backlog recursion
            for g, (mu, labs) in enumerate(S.G):
                m.lanes.add(opened[n, g, t] <= len(labs))

    m.service = pyo.ConstraintList()
    for n in range(N):
        for t in S.open_slots[n]:
            m.service.add(pyo.quicksum(opened[n, g, t] for g in range(n_groups)) >= 1)

    m.week = pyo.ConstraintList()
    for h, limit in S.wb.items():
        m.week.add(pyo.quicksum(m.y[i] for i in S.idx if i[2] == h) <= int(limit))
    m.day = pyo.ConstraintList()
    for n in range(N):
        for h, limit in S.db.items():
            m.day.add(pyo.quicksum(m.y[i] for i in S.idx if i[0] == n and i[2] == h) <= int(limit))

    m.same = pyo.ConstraintList()
    for h, s in S.same:
        for n in range(1, N):
            for g in range(n_groups):
                m.same.add(m.y[n, g, h, s] == m.y[0, g, h, s])

    served = pyo.quicksum(m.c[n, t] for n in range(N) for t in range(T))
    open_slots = pyo.quicksum(opened[n, g, t] for n in range(N) for g in range(n_groups) for t in range(T))
    backlog = pyo.quicksum(m.b[n, t] for n in range(N) for t in range(T))
    m.obj = pyo.Objective(expr=served - float(theta) * open_slots - float(lam) * backlog
                          - float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.maximize)
    return m, served, open_slots, backlog


def solve_weekly_coverage_backlog_milp(arrivals: pd.DataFrame, server_registry: dict,
                                       lengths, length_total: Optional[dict] = None, length_per_day: Optional[dict] = None,
                                       theta: float = 0.0, lam: float = 0.0, window_cost: float = 1e-6,
                                       time_limit: Optional[float] = None, mip_gap: float = 0.0, verbose: bool = False,
                                       same_windows=None, service_hours=None) -> ScheduleResult:
    """
    Model O2-b: maximum served load with carry-over of the uncovered load.
    theta : cost of a lane open for a slot, in [0, 1];  lam >= 0 : cost of a unit of backlog per slot (0 = delay is free)
    other arguments: as in milp_coverage.solve_weekly_coverage_milp
    """
    if not 0 <= theta <= 1:
        raise ValueError("theta must be in [0, 1].")
    if lam < 0:
        raise ValueError("lam must be >= 0.")
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, same_windows, None, service_hours)
    mu_bar = mean_processing_rate(server_registry) * S.dt / 60.0
    m, served, open_slots, backlog = _build_backlog_model(S, mu_bar, theta, lam, window_cost)

    t0 = time.time()
    tc, bound = _solve_max(m, time_limit, mip_gap, verbose)

    chosen = [(i, int(round(pyo.value(m.y[i])))) for i in S.idx if pyo.value(m.y[i]) > 0.5]
    windows = []
    for n, day in enumerate(S.days):
        for g, (mu, labs) in enumerate(S.G):
            wins = [(s, S.cells[h]) for (nn, gg, h, s), k in chosen if nn == n and gg == g for _ in range(k)]
            for lab, ws in first_fit(wins, labs).items():
                windows += [(day, lab, S.off + s, l) for s, l in ws]
    obj = float(pyo.value(m.obj))
    demand = float(S.a.sum()) / mu_bar
    pax = float(S.a.sum())
    bl = float(pyo.value(backlog))
    info = dict(status=str(tc), solve_seconds=time.time() - t0,
                gap=abs(bound - obj) / abs(obj) if np.isfinite(bound) and obj else float("nan"), bound=bound, objective=obj,
                covered=float(pyo.value(served)) / demand if demand > 0 else float("nan"),
                open_lane_slots=float(pyo.value(open_slots)), backlog_slots=bl,
                wait_proxy=mu_bar * bl * S.dt / pax if pax > 0 else float("nan"),
                theta=float(theta), lam=float(lam), n_integers=len(S.idx))
    return build_result("milp_cov_bl", S.A_full, S.rates, windows, S.hours, info=info, days=S.days)