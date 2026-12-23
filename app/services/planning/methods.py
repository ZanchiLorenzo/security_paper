"""
The two solution methods. Each takes a planning model (sizing or rostering), 
lets it add its variables and constraints (model.build), and adds only the variables and constraints of its objective.

    res = solve_queue(model, drain_rate=100, time_limit=600, progress=True)
    res = solve_coverage(model, theta=0.0, time_limit=60)
    res_t = incumbent(model, res, 30)            # with progress=True: the best schedule after 30 s
    h = min_hours(model)                         # smallest weekly budget with which the model is feasible

Queue minimization: total waiting time of a fluid FIFO queue (flow balance Q_t >= Q_{t-1} + a_t - c_t), with a drain of
rate d after the last lane of the day closes and E extra slots after midnight in which only the drain works.
Coverage maximization: sum over the slots of min(arrivals, capacity) / mu_bar, minus theta per open lane-slot.
Both add a tiny cost EPS per window (sizing) or shift (rostering), only to break ties between equivalent solutions.

Results: ScheduleResult of the model (method "queue" or "coverage"); in rostering, the open lanes of the result are those
that the staff on duty allow (model.lanes), not the u of the MILP. info: status, solve_seconds, objective, bound, gap,
n_integers; queue: wait_area [pax * min], wait_mean [min] (waiting time of the fluid model), drain_rate; coverage: covered
(covered share of the demand), open_lane_slots, theta. extras: counts, and with progress: progress (DataFrame time_s,
objective, bound) and incumbents.
"""
import math
import time
from typing import Optional

import numpy as np
import pyomo.environ as pyo

from app.services.planning.solver import Progress, relative_gap, solve
from app.services.results import ScheduleResult

EPS = 1e-6

def _counts(m, model) -> np.ndarray:
    """(N, C) counts of the solved model."""
    counts = np.array([[pyo.value(m.x[n, c]) for c in range(model.C)] for n in range(model.inst.N)])
    return np.rint(counts).astype(int)

def _run(m, model, method: str, sense: str, time_limit, mip_gap, verbose, progress: bool, info_of) -> ScheduleResult:
    """Solve m, then build the result; info_of(m) gives the keys of the method."""
    rec = Progress(model.pyomo_variables(m)) if progress else None
    t0 = time.perf_counter()
    tc, bound = solve(m, sense, time_limit, mip_gap, verbose, rec)
    seconds = time.perf_counter() - t0
    objective = float(pyo.value(m.obj))
    counts = _counts(m, model)
    info = dict(status=str(tc), solve_seconds=seconds, objective=objective, bound=bound,
                gap=relative_gap(objective, bound), n_integers=sum(1 for v in m.component_data_objects(pyo.Var)
                                                                    if v.is_integer() or v.is_binary()),
                **info_of(m))
    extras = {}
    if rec is not None:
        extras = dict(progress=rec.table(), incumbents=rec.incumbents, sense=sense)
    return model.result(method, counts, info, extras)

def solve_queue(model, drain_rate: float, time_limit: Optional[float] = None, mip_gap: float = 0.0,
                progress: bool = False, verbose: bool = False) -> ScheduleResult:
    """
    Queue minimization on a planning model.
    drain_rate: pax per hour served once all the lanes of the day are closed (also after midnight).
    """
    if drain_rate is None or drain_rate <= 0:
        raise ValueError("drain_rate must be positive (pax per hour)")
    inst = model.inst
    N, T, G = inst.N, inst.T, inst.G
    d = float(drain_rate) * inst.delta                                      # pax per slot served by the drain
    E = int(math.ceil(float(inst.a.sum(axis=1).max()) / d - 1e-9))          # slots after midnight: the drain clears any queue
    a = np.concatenate([inst.a, np.zeros((N, E))], axis=1)

    m = pyo.ConcreteModel()
    u = model.build(m)
    m.ext = pyo.RangeSet(0, T + E - 1)
    m.Q = pyo.Var(m.days, m.ext, domain=pyo.NonNegativeReals)               # queue at the end of every slot
    m.z = pyo.Var(m.days, pyo.RangeSet(0, T - 1), domain=pyo.Binary)        # 1 if the drain is active in the slot

    def capacity(n, t):
        if t >= T:                                                       # after midnight: only the drain
            return d
        return pyo.quicksum(inst.groups[g].mu * u[n, g, t] for g in range(G)) + d * m.z[n, t]

    m.drain = pyo.ConstraintList()
    m.queue = pyo.ConstraintList()
    for n in range(N):
        for t in range(T):
            for g in range(G):                                           # no lane open while the drain is active
                m.drain.add(u[n, g, t] <= inst.groups[g].K * (1 - m.z[n, t]))
            if t < T - 1:                                                # once active, the drain stays active
                m.drain.add(m.z[n, t] <= m.z[n, t + 1])
        for t in range(T + E):                                           # flow balance (exact at the optimum)
            m.queue.add(m.Q[n, t] >= (m.Q[n, t - 1] if t > 0 else 0.0) + float(a[n, t]) - capacity(n, t))
        m.queue.add(m.Q[n, T + E - 1] <= 0)                              # empty at the end of the extra slots

    # waiting time = area under the queue (trapezoids) [pax * min]
    wait_area = pyo.quicksum(inst.slot_minutes * 0.5 * ((m.Q[n, t - 1] if t > 0 else 0.0) + m.Q[n, t])
                             for n in range(N) for t in range(T + E))
    m.obj = pyo.Objective(expr=wait_area / 60.0 + EPS * pyo.quicksum(m.x.values()), sense=pyo.minimize)

    def info_of(m):
        area = float(pyo.value(wait_area))
        return dict(wait_area=area, wait_mean=area / inst.pax, drain_rate=float(drain_rate))

    return _run(m, model, "queue", "min", time_limit, mip_gap, verbose, progress, info_of)

def solve_coverage(model, theta: float = 0.0, time_limit: Optional[float] = None, mip_gap: float = 0.0,
                   progress: bool = False, verbose: bool = False) -> ScheduleResult:
    """
    Coverage maximization on a planning model.
    theta in [0, 1]: cost of a lane open for a slot, in units of covered load (0 = pure coverage).
    """
    if not 0 <= theta <= 1:
        raise ValueError("theta must be in [0, 1]")
    inst = model.inst
    N, T, G = inst.N, inst.T, inst.G

    m = pyo.ConcreteModel()
    u = model.build(m)
    m.slots_cov = pyo.RangeSet(0, T - 1)
    m.v = pyo.Var(m.days, m.slots_cov, bounds=lambda _, n, t: (0.0, float(inst.a[n, t])))   # covered pax, v <= a
    m.cover = pyo.ConstraintList()                                       # v <= capacity of the open lanes
    for n in range(N):
        for t in range(T):
            m.cover.add(m.v[n, t] <= pyo.quicksum(inst.groups[g].mu * u[n, g, t] for g in range(G)))
    covered = pyo.quicksum(m.v.values()) / inst.mu_bar
    open_slots = pyo.quicksum(u.values())
    m.obj = pyo.Objective(expr=covered - float(theta) * open_slots - EPS * pyo.quicksum(m.x.values()), sense=pyo.maximize)

    def info_of(m):
        return dict(covered=float(pyo.value(covered)) * inst.mu_bar / inst.pax,
                    open_lane_slots=float(pyo.value(open_slots)), theta=float(theta))

    return _run(m, model, "coverage", "max", time_limit, mip_gap, verbose, progress, info_of)

def min_hours(model, full_time_share: float = 0.0, time_limit: Optional[float] = 60.0) -> float:
    """
    Smallest weekly budget [h] (lane-hours in sizing, staff-hours in rostering) with which the model is feasible: its
    constraints without the budgets (service, minimum number of full-time shifts, consistency across days). With
    full_time_share > 0 the minimum number of full-time shifts is replaced by: hours of the full-time shifts >= share of
    all the hours (the budget is what is being sought). Raises MILPInfeasible if no budget is enough.
    """
    m = pyo.ConcreteModel()
    model.build(m)
    m.budget.deactivate()
    paid = {(n, c): float(model.hours[c]) * m.x[n, c] for n in range(model.inst.N) for c in range(model.C)}
    total = pyo.quicksum(paid.values())
    if full_time_share > 0:
        if hasattr(m, "full_time"):
            m.full_time.deactivate()
        m.share = pyo.Constraint(expr=pyo.quicksum(v for (n, c), v in paid.items() if model.full[c])
                                 >= full_time_share * total)
    m.obj = pyo.Objective(expr=total, sense=pyo.minimize)
    solve(m, "min", time_limit)
    return float(pyo.value(m.obj))

def incumbent(model, res: ScheduleResult, t: float) -> Optional[ScheduleResult]:
    """
    The best schedule the solver had after t seconds of a run with progress=True: the result that a run with time_limit=t
    would have given, up to the timing of the solver. None if it had no solution yet.
    info: status ("optimal" if the run was proved optimal by then, else "time_limit"), solve_seconds = t, objective, bound
    (best bound at t), gap, incumbent_time_s (when the solution was found); queue: wait_mean of the fluid model [min].
    """
    if "incumbents" not in res.extras:
        raise ValueError("the result has no progress: solve it with progress=True")
    found = [x for x in res.extras["incumbents"] if x[0] <= t]
    if not found:
        return None
    t_inc, objective, values = found[-1]
    inst = model.inst
    counts = np.rint(values["x"]).astype(int).reshape(inst.N, model.C)

    log = res.extras["progress"]
    bounds = log.loc[log["time_s"] <= t, "bound"].to_numpy()
    bounds = bounds[np.isfinite(bounds)]
    minimize = res.extras["sense"] == "min"
    bound = (bounds.max() if minimize else bounds.min()) if bounds.size else float("nan")   # the bound only improves
    optimal = str(res.info["status"]) == "optimal" and t >= res.info["solve_seconds"]
    if optimal:
        bound = float(res.info["bound"])
    info = dict(status="optimal" if optimal else "time_limit", solve_seconds=float(t), objective=float(objective),
                bound=float(bound), gap=relative_gap(objective, bound), incumbent_time_s=float(t_inc))
    if res.method == "queue":
        info.update(wait_mean=(objective - EPS * counts.sum()) * 60.0 / inst.pax, drain_rate=res.info["drain_rate"])
    return model.result(res.method, counts, info)
