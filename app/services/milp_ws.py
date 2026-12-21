"""
Queue MILP with warm start

Same model, same inputs and same output as milp.solve_weekly_milp, plus `start`: a ScheduleResult (e.g. the one of the coverage MILP,
milp_coverage.solve_weekly_coverage_milp) whose windows are given to the solver as the initial solution. The solver starts from it,
so the final solution is never worse than the start (the model is the same, so the start has to satisfy the same constraints).

The windows of `start` give the integer variables y[n,g,l,s]; the drain z and the queue Q are computed from them (z = 0 up to the last
slot with an open lane, 1 afterwards; Q with the queue recursion), so the solver receives a complete solution.

Inputs
    start   ScheduleResult of the same week (same arrivals, grid, lanes, window lengths). Its windows are checked against the budgets,
            the lanes, the service hours and same_windows of this call: if one is violated the start is not used (warning) and
            the model is solved without it. A start that is feasible but not accepted by the solver is also possible: compare
            info["start_wait_mean"] with info["wait_mean"] (the second is never larger if the start was used).
    the others: as in milp.solve_weekly_milp (drain_rate is required here: None = no drain is not supported with a start).

Output: ScheduleResult as in milp.py, method "milp". info: the ones of milp.py plus warm_start (the start was given to the solver),
start_wait_mean (waiting time of the start in the model, pax * min / pax = min), start_windows.
"""
import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from app.services.results import ScheduleResult
from app.services.milp import MILPInfeasible, MILPNoSolution, _Setup, _setup, _build_model, _result

log = logging.getLogger(__name__)

def _start_windows(S: _Setup, start: ScheduleResult) -> dict:
    """{(n, g, l, s): number of windows} of the start, in the variables of the model. ValueError if a window does not fit the model."""
    group_of = {lab: g for g, (mu, labs) in enumerate(S.G) for lab in labs}
    day_pos = {pd.Timestamp(d): n for n, d in enumerate(S.days)}
    hours_of = {c: h for h, c in S.cells.items()}
    N, T = S.a.shape
    y0 = {}
    for w in start.windows.itertuples(index=False):
        n = day_pos.get(pd.Timestamp(w.day))
        if n is None:
            raise ValueError(f"start: day {w.day} is not a day of the model")
        g = group_of.get(str(w.lane))
        if g is None:
            raise ValueError(f"start: lane {w.lane!r} is not a lane of the model")
        h = hours_of.get(int(w.length_slots))
        if h is None:
            raise ValueError(f"start: a window of {int(w.length_slots)} slots is not of an allowed length {sorted(S.cells.values())}")
        s = int(w.start_slot) - S.off                               # day grid -> model grid
        if not 0 <= s <= T - S.cells[h]:
            raise ValueError(f"start: a window starts in slot {int(w.start_slot)} of the day, outside the model horizon")
        y0[(n, g, h, s)] = y0.get((n, g, h, s), 0) + 1
    return y0

def _opened(S: _Setup, y0: dict) -> np.ndarray:
    """(N, G, T) lanes of every group open in every slot."""
    N, T = S.a.shape
    op = np.zeros((N, len(S.G), T))
    for (n, g, h, s), k in y0.items():
        op[n, g, s:s + S.cells[h]] += k
    return op

def _violations(S: _Setup, y0: dict, op: np.ndarray) -> list:
    """Constraints of the model (budgets, lanes, service hours, consistency) that the start does not satisfy."""
    out = []
    for h, limit in S.wb.items():
        used = sum(k for (n, g, hh, s), k in y0.items() if hh == h)
        if used > limit:
            out.append(f"weekly budget of {h:g} h: {used} windows > {limit}")
    for n in range(S.a.shape[0]):
        for h, limit in S.db.items():
            used = sum(k for (nn, g, hh, s), k in y0.items() if nn == n and hh == h)
            if used > limit:
                out.append(f"daily budget of {h:g} h, day {n}: {used} windows > {limit}")
    for g, (mu, labs) in enumerate(S.G):
        if (op[:, g, :] > len(labs) + 1e-9).any():
            out.append(f"group {g}: more lanes open than lanes ({len(labs)})")
    for n in range(S.a.shape[0]):
        bad = [t for t in S.open_slots[n] if op[n, :, t].sum() < 1 - 1e-9]
        if bad:
            out.append(f"service hours, day {n}: {len(bad)} required slots without an open lane")
    for h, s in S.same:
        for n in range(1, S.a.shape[0]):
            for g in range(len(S.G)):
                if y0.get((n, g, h, s), 0) != y0.get((0, g, h, s), 0):
                    out.append(f"same_windows: ({h:g} h, slot {s}) differs between day 0 and day {n}")
                    return out
    return out

def _fill_start(m, S: _Setup, y0: dict, op: np.ndarray, window_cost: float) -> float:
    """Values of y, z and Q of the model from the start. Returns (objective of the start, waiting time of the start [pax * min])."""
    N, T = S.a.shape
    TE = T + S.E
    for i in S.idx:
        m.y[i].set_value(y0.get(i, 0))
    wait_area = 0.0
    for n in range(N):
        lanes_open = op[n].sum(axis=0)
        last = int(np.flatnonzero(lanes_open > 1e-9)[-1]) if (lanes_open > 1e-9).any() else -1
        q = 0.0
        prev = 0.0
        for t in range(TE):
            z = 0.0 if t <= last else 1.0                         # the drain starts after the last open lane
            if t < T:
                m.z[n, t].set_value(z)
                cap = sum(float(mu) * op[n, g, t] for g, (mu, _) in enumerate(S.G)) + S.d * z
                q = max(0.0, q + float(S.a[n, t]) - cap)
            else:
                q = max(0.0, q - S.d)
            m.Q[n, t].set_value(q)
            wait_area += S.dt * 0.5 * (prev + q)
            prev = q
        if q > 1e-6:
            raise ValueError(f"start: day {n} ends with a queue of {q:.1f} pax even with the drain")
    return wait_area / 60.0 + float(window_cost) * sum(y0.values()), wait_area

def _solve_warm(m, time_limit, mip_gap, verbose, warm: bool):
    """milp._solve with the warm start of appsi_highs. Returns (termination condition, best bound, warm start requested)."""
    opt = pyo.SolverFactory("appsi_highs")
    opt.config.stream_solver = bool(verbose)
    opt.config.mip_gap = float(mip_gap)
    opt.highs_options["output_flag"] = bool(verbose)
    used = False
    if warm:
        if hasattr(opt.config, "warmstart"):                   # appsi_highs of recent Pyomo versions
            used = True
        else:
            log.warning("this version of Pyomo/appsi_highs has no warm start: the model is solved without the start")
    if time_limit:
        opt.config.time_limit = float(time_limit)
        opt.highs_options["time_limit"] = float(time_limit)
    if not verbose:
        quiet = logging.getLogger("highs_quiet"); quiet.setLevel(logging.CRITICAL)
        opt.config.solver_output_logger = quiet
    # warmstart must be an argument of solve: opt.config.warmstart = True is overwritten by the default (False) of solve
    res = opt.solve(m, load_solutions=False, tee=bool(verbose), warmstart=used)
    tc = res.solver.termination_condition
    if tc == pyo.TerminationCondition.infeasible:
        raise MILPInfeasible("MILP infeasible: with these budgets and lanes the queue cannot be empty at midnight (without drain) "
                             "or the service hours cannot be covered")
    if tc not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"MILP failed ({tc})")
    try:
        m.solutions.load_from(res)
    except ValueError as e:
        raise MILPNoSolution(f"no feasible solution within time_limit={time_limit} s") from e
    try:
        bound = float(res.problem.lower_bound)
    except Exception:
        bound = float("nan")
    return tc, bound, used

def solve_weekly_milp_warm(arrivals: pd.DataFrame, server_registry: dict,
                           lengths, length_total: Optional[dict] = None, length_per_day: Optional[dict] = None,
                           start: Optional[ScheduleResult] = None,
                           window_cost: float = 1e-6, time_limit: Optional[float] = None, mip_gap: float = 0.0,
                           verbose: bool = False, same_windows=None, drain_rate: Optional[float] = None,
                           service_hours=None) -> ScheduleResult:
    """
    Queue MILP started from the windows of `start`.
    start : ScheduleResult (e.g. of the coverage MILP) given to the solver as the initial solution; None = no start.
    """
    S = _setup(arrivals, server_registry, lengths, length_total, length_per_day, same_windows, drain_rate, service_hours)
    m, wait_area = _build_model(S)
    m.obj = pyo.Objective(expr=wait_area / 60.0 + float(window_cost) * pyo.quicksum(m.y[i] for i in S.idx), sense=pyo.minimize)

    warm, start_wait, n_start = False, float("nan"), 0
    if start is not None:
        if S.d is None:
            raise ValueError("a start needs the drain: pass drain_rate")
        y0 = _start_windows(S, start)
        op = _opened(S, y0)
        problems = _violations(S, y0, op)
        if problems:
            log.warning("the start is not feasible for this model, it is not used: %s", "; ".join(problems[:3]))
        else:
            _, start_area = _fill_start(m, S, y0, op, window_cost)
            start_wait, n_start, warm = start_area / float(S.a.sum()), sum(y0.values()), True

    t0 = time.time()
    tc, bound, used = _solve_warm(m, time_limit, mip_gap, verbose, warm)
    res = _result(m, S, tc, bound, wait_area=float(pyo.value(wait_area)), t0=t0)
    res.info.update(warm_start=bool(warm and used), start_wait_mean=start_wait, start_windows=n_start)
    if warm and used and res.info["wait_mean"] > start_wait * (1 + 1e-6) + 1e-6:
        log.warning("the solution (%.3f min) is worse than the start (%.3f min): the solver did not use the start",
                    res.info["wait_mean"], start_wait)
    return res