"""
Coverage-maximizing weekly MILP (model O2)

Same inputs, same decisions (y[n,g,l,s]), same budgets, service hours and consistency between days as the integrated model of
milp.py (model A); the queue and the drain are replaced by a coverage objective: in every slot the load that the open lanes can
serve is covered, the excess load is lost (not delayed). It is a proxy of the waiting time, much easier to solve.

Inputs
    arrivals, server_registry, lengths, length_total, length_per_day, service_hours, same_windows : as in milp.solve_weekly_milp
    theta           in [0, 1]: cost of a lane open for a slot, in units of covered load (= minimum utilization that justifies opening
                    a lane). 0 = pure coverage maximization.
    window_cost     tiny cost per window (epsilon), it only avoids redundant windows

Notation: c[n,t] = covered load of slot t, in units of lanes of rate mu_bar (mu_bar = weighted mean rate of the lanes,
utils.mean_processing_rate, pax per slot);
    rho[n,t] = a[n,t] / mu_bar                     load
    cbar[n,t] = sum_g (mu_g / mu_bar) u[n,g,t]     capacity (u[n,g,t] = lanes of group g open in slot t)
    max   sum c - theta sum u - window_cost sum y
    s.t.  c <= rho,  c <= cbar,  u[n,g,t] <= K_g,  sum_g u >= 1 on the service slots,  week and day budgets,  consistency.
Horizon: from the first slot with arrivals (or required service) to the end of the day, as in milp.py.

Output: a ScheduleResult (results.py), method "milp_cov". info: status, solve_seconds, gap, bound (best bound of the objective, a
maximum), objective, covered (covered load / demand of the model, in [0, 1]), open_lane_slots, theta, n_integers.
No wait_mean / wait_area: the waiting time of the schedule is not an output of this model (evaluate it with fluid_approx or the
simulator).
"""
import time
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from app.services.utils import mean_processing_rate
from app.services.results import ScheduleResult, build_result, first_fit
from app.services.milp import MILPInfeasible, MILPNoSolution, _Setup, _setup

def _solve_max(m, time_limit, mip_gap, verbose):
    """appsi_highs on a maximization model. Returns (termination condition, best bound of the objective)."""
    import logging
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
        raise MILPInfeasible("coverage MILP infeasible: with these budgets and lanes the service hours cannot be covered")
    if tc not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"MILP failed ({tc})")
    try:
        m.solutions.load_from(res)
    except ValueError as e:
        raise MILPNoSolution(f"no feasible solution within time_limit={time_limit} s") from e
    try:
        bound = float(res.problem.upper_bound)               # maximization: the bound is an upper bound
    except Exception:
        bound = float("nan")
    return tc, bound

def _build_coverage_model(S: _Setup, mu_bar: float, theta: float, window_cost: float):
    """Variables, constraints and objective of the coverage model. Returns (model, covered load expression, open lane-slots expression)."""
    N, T = S.a.shape
    n_groups = len(S.G)
    m = pyo.ConcreteModel()

    # ---- variables
    # y[n,g,l,s]: number of windows of length l starting in slot s, on day n, on lanes of rate group g
    m.I = pyo.Set(initialize=S.idx, dimen=4)
    m.y = pyo.Var(m.I, domain=pyo.NonNegativeIntegers)
    # c[n,t]: covered load of slot t (units of lanes of rate mu_bar)
    m.c = pyo.Var(pyo.RangeSet(0, N - 1), pyo.RangeSet(0, T - 1), domain=pyo.NonNegativeReals)

    # ---- derived quantities (linear in y)
    # lanes of group g open in slot t: windows of any length that start in a slot covering t
    opened = {(n, g, t): pyo.quicksum(m.y[n, g, h, s] for h in S.hours for s in S.cover[h][t])
              for n in range(N) for g in range(n_groups) for t in range(T)}
    capacity = {(n, t): pyo.quicksum(float(mu) / mu_bar * opened[n, g, t] for g, (mu, _) in enumerate(S.G))
                for n in range(N) for t in range(T)}

    # ---- constraints
    m.cover_load = pyo.ConstraintList()
    m.cover_cap = pyo.ConstraintList()
    m.lanes = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            m.cover_load.add(m.c[n, t] <= float(S.a[n, t]) / mu_bar)        # c <= load
            m.cover_cap.add(m.c[n, t] <= capacity[n, t])                    # c <= capacity
            for g, (mu, labs) in enumerate(S.G):                            # a group cannot have more lanes open than it owns
                m.lanes.add(opened[n, g, t] <= len(labs))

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

    # consistency between days
    m.same = pyo.ConstraintList()
    for h, s in S.same:
        for n in range(1, N):
            for g in range(n_groups):
                m.same.add(m.y[n, g, h, s] == m.y[0, g, h, s])

    covered = pyo.quicksum(m.c[n, t] for n in range(N) for t in range(T))
    open_slots = pyo.quicksum(opened[n, g, t] for n in range(N) for g in range(n_groups) for t in range(T))
    m.obj = pyo.Objective(expr=covered - float(theta) * open_slots - float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx),
                          sense=pyo.maximize)
    return m, covered, open_slots

def _result_coverage(m, S: _Setup, tc, bound: float, covered: float, open_slots: float, mu_bar: float, theta: float,
                     t0: float) -> ScheduleResult:
    """Windows of the solved model -> ScheduleResult (windows of a group assigned to its lanes with first fit)."""
    chosen = [(i, int(round(pyo.value(m.y[i])))) for i in S.idx if pyo.value(m.y[i]) > 0.5]
    windows = []
    for n, day in enumerate(S.days):
        for g, (mu, labs) in enumerate(S.G):
            wins = [(s, S.cells[h]) for (nn, gg, h, s), k in chosen if nn == n and gg == g for _ in range(k)]
            for lab, ws in first_fit(wins, labs).items():
                windows += [(day, lab, S.off + s, l) for s, l in ws]
    obj = float(pyo.value(m.obj))
    demand = float(S.a.sum()) / mu_bar                                     # total load, same units as the covered load
    info = dict(status=str(tc), solve_seconds=time.time() - t0,
                gap=abs(bound - obj) / abs(obj) if np.isfinite(bound) and obj else float("nan"), bound=bound,
                objective=obj, covered=covered / demand if demand > 0 else float("nan"), open_lane_slots=open_slots,
                theta=float(theta), n_integers=len(S.idx))
    return build_result("milp_cov", S.A_full, S.rates, windows, S.hours, info=info, days=S.days)

def solve_weekly_coverage_milp(arrivals: pd.DataFrame, server_registry: dict,
                               lengths, length_total: Optional[dict] = None, length_per_day: Optional[dict] = None,
                               theta: float = 0.0, window_cost: float = 1e-6, time_limit: Optional[float] = None,
                               mip_gap: float = 0.0, verbose: bool = False, same_windows=None,
                               service_hours=None) -> ScheduleResult:
    """
    Model O2: maximum covered load.
    theta : cost of a lane open for a slot, in [0, 1] (see the module docstring)
    service_hours, same_windows, window_cost, time_limit, mip_gap : as in milp.solve_weekly_milp (no drain_rate: the model has no queue)
    """
    if not 0 <= theta <= 1:
        raise ValueError("theta must be in [0, 1].")
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, same_windows, None, service_hours)
    mu_bar = mean_processing_rate(server_registry) * S.dt / 60.0                  # pax per slot of a lane of mean rate
    m, covered, open_slots = _build_coverage_model(S, mu_bar, theta, window_cost)

    t0 = time.time()
    tc, bound = _solve_max(m, time_limit, mip_gap, verbose)
    return _result_coverage(m, S, tc, bound, covered=float(pyo.value(covered)), open_slots=float(pyo.value(open_slots)),
                            mu_bar=mu_bar, theta=theta, t0=t0)