"""
Coverage DP and budget allocation for the lane opening windows.

D is the demand grid (rows, T), row r = r-th lane, values in [0, 1]:

    solve_coverage_batch_multi   value curve V_r(k) of every row (DP, all rows at once)
    allocate_milp                how many windows of each length every row gets (MILP over the curves)
    solve_allocated_multi        where the windows of every row are (DP + backtracking, rows in order)

A window of length l starting in slot s is worth  sum_t (d_t - theta)  over its slots: the demand it covers minus theta for
every slot in which the lane is open (theta = minimum utilization that justifies opening it).
Everything uses lengths in bins.

Required slots (service hours): a row can be given slots that its windows must cover. In the DP the transition "no window ends
at t" leaves slot t uncovered, so it is forbidden when t is required; a state that cannot cover them has value -inf, and the
allocation MILP never chooses it.
"""
import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np
import pyomo.environ as pyo

TIE_EPS = 1e-9

# data classes
@dataclass
class MultiSolution:
    """Windows chosen on one row: starts (sorted), length of each, and the slots they cover."""
    value: float                  # optimal objective of the row: covered - theta * capacity
    starts: np.ndarray            # sorted start slots of the windows
    lengths: np.ndarray           # length of each window, same order as starts
    coverage: np.ndarray          # bool[T]: slots in which the row is open
    inside: float = field(init=False, default=0.0)    # served demand:      sum(d * cov)
    outside: float = field(init=False, default=0.0)   # idle capacity paid: sum((1 - d) * cov)
    missed: float = field(init=False, default=0.0)    # demand uncovered:   sum(d * ~cov)

    @property
    def n_rects(self) -> int:
        return int(len(self.starts))

    @property
    def rects_by_length(self) -> dict:
        return {int(l): int((self.lengths == l).sum()) for l in np.unique(self.lengths)}

    def _fill_stats(self, demand: np.ndarray) -> "MultiSolution":
        d = np.asarray(demand, dtype=np.float64)
        self.inside = float(d[self.coverage].sum())
        self.outside = float((1.0 - d)[self.coverage].sum())
        self.missed = float(d[~self.coverage].sum())
        return self

@dataclass
class MultiAllocation:
    k: np.ndarray                 # int[N, m]: windows of lengths[j] given to row i
    lengths: list                 # length values = columns of k = trailing axes of the curves
    value: float                  # total objective, summed across rows
    per_row_value: np.ndarray     # float[N]

    @property
    def n_total(self) -> int:
        return int(self.k.sum())

    @property
    def by_length(self) -> dict:
        return {l: int(self.k[:, j].sum()) for j, l in enumerate(self.lengths)}

# helpers
def _check_demand_range(d: np.ndarray) -> None:
    """Demand is a load in [0, 1]: 1 = the slot saturates the row, 0 = nobody needs it."""
    if d.size and (d.min() < -TIE_EPS or d.max() > 1.0 + TIE_EPS):
        raise ValueError("demand must lie in [0, 1]")

def _normalize_lengths(lengths: Sequence[int]) -> list:
    ls = sorted({int(l) for l in lengths})
    if not ls:
        raise ValueError("lengths must be non-empty")
    if ls[0] < 1:
        raise ValueError(f"every length must be >= 1, got {ls}")
    return ls

def _theta_rows(theta, n_rows: int) -> np.ndarray:
    """theta (None = 0, a number, or one value per row) -> float array (n_rows,), checked to lie in [0, 1]."""
    th = np.asarray(0.0 if theta is None else theta, dtype=np.float64)
    if th.ndim > 1 or (th.ndim == 1 and th.size != n_rows) or not np.isfinite(th).all() or (th < 0).any() or (th > 1).any():
        raise ValueError("theta must be a number in [0, 1] or one such value per row")
    return np.broadcast_to(th, (n_rows,))

def _check_bounds(bounds, T: int) -> tuple:
    """(start_slot, end_slot) -> validated ints, 0 <= start < end <= T."""
    s0, e0 = int(bounds[0]), int(bounds[1])
    if not 0 <= s0 < e0 <= T:
        raise ValueError(f"bounds {bounds} must satisfy 0 <= start < end <= T={T}")
    return s0, e0

def _prepare(D: np.ndarray, lengths: Sequence[int]):
    """
    Prepare the data for the coverage DP.
    Returns sorted lengths, T, valid starts per length, cap of every length.
    """
    lengths = _normalize_lengths(lengths)
    T = D.shape[1]
    if lengths[-1] > T:
        raise ValueError(f"need every length <= T, got {lengths[-1]} > {T}")

    n_starts = [T - l + 1 for l in lengths]
    caps = [T // l for l in lengths] # how many windows of each length fit in a row
    return D, lengths, T, n_starts, caps

def _window_values(D: np.ndarray, lengths: list, theta_rows: np.ndarray, n_starts: list) -> list:
    """W[i][r, s] = value of a window of lengths[i] starting at s on row r:  sum_t (d - theta_r)  (prefix sums)."""
    score = D - theta_rows[:, None]
    csum = np.concatenate([np.zeros((D.shape[0], 1)), np.cumsum(score, axis=1)], axis=1)
    return [csum[:, l:l + n] - csum[:, :n] for l, n in zip(lengths, n_starts)]

def _axis_slices(m: int, i: int, lead: int = 0):
    """Slices that align k_i (destination) with k_i - 1 (source) along axis i of the state."""
    pre = (slice(None),) * lead
    src = pre + tuple(slice(None, -1) if j == i else slice(None) for j in range(m))
    dst = pre + tuple(slice(1, None) if j == i else slice(None) for j in range(m))
    return src, dst

def _check_state_space(cells: int, what: str, limit: int) -> None:
    if cells > limit:
        raise ValueError(f"{what}: state space is ~{cells:,} cells, over the {limit:,} guard. It grows multiplicatively "
                         f"with the number of lengths: use fewer lengths")

def _solve_with_highs(model, time_limit: Optional[float]) -> None:
    """Solve a Pyomo MILP with HiGHS; stops at time_limit seconds if given."""
    opt = pyo.SolverFactory("appsi_highs")
    opt.config.stream_solver = False
    opt.config.mip_gap = 0.0
    opt.highs_options["output_flag"] = False
    if time_limit:
        opt.config.time_limit = float(time_limit)
        opt.highs_options["time_limit"] = float(time_limit)
    quiet = logging.getLogger("highs_quiet")
    quiet.setLevel(logging.CRITICAL)
    opt.config.solver_output_logger = quiet
    res = opt.solve(model, load_solutions=False)
    tc = res.solver.termination_condition
    if tc == pyo.TerminationCondition.infeasible:
        raise ValueError("allocation MILP infeasible: the budgets cannot cover the required slots (service hours) of every day")
    if tc not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"MILP failed: {tc}")
    model.solutions.load_from(res)

# DP on one row, and on many rows at once
def solve_coverage_multi(
    demand: Sequence[float] | np.ndarray,
    lengths: Sequence[int],
    theta: float,
    max_rects: Optional[dict] = None,
    bounds: Optional[tuple] = None,
    required: Optional[np.ndarray] = None
) -> MultiSolution:
    """
    Exact DP on one row: place disjoint windows of the given lengths, maximizing the sum of their values.

    F[t, k_1..k_m] = best objective using slots [0, t) with at most k_i windows of lengths[i]:

        F[t, k] = max( F[t-1, k],                                      # no window ends at t
                       F[t-l_i, k - e_i] + w_i[t-l_i]  for each i )    # a window of length l_i ends at t

    Ties go to not placing a window, so a window of value <= 0 is never used.
    max_rects : {length: cap} on the windows of each length (default: as many as fit); used by solve_allocated_multi.
    bounds : (start_slot, end_slot): every window must lie inside [start_slot, end_slot). The DP runs on that slice of the
             demand (the demand outside is not modified, it is simply not coverable by this row); starts, coverage and
             stats refer to the full row.
    required : bool[T], slots that the windows must cover (service hours); None = none. Raises ValueError if the budget
               max_rects cannot cover them.
    """
    d = np.asarray(demand, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError("demand must be 1-D; use solve_coverage_batch_multi for many rows")
    req = np.zeros(d.size, dtype=bool) if required is None else np.asarray(required, dtype=bool)
    if bounds is not None:
        s0, e0 = _check_bounds(bounds, d.size)
        if req[:s0].any() or req[e0:].any():
            raise ValueError("required slots outside the bounds")
        sub = solve_coverage_multi(d[s0:e0], lengths, theta, max_rects, required=req[s0:e0])
        cov = np.zeros(d.size, dtype=bool)
        cov[s0:e0] = sub.coverage
        return MultiSolution(sub.value, sub.starts + s0, sub.lengths, cov)._fill_stats(d)
    _check_demand_range(d)
    D, lengths, T, n_starts, caps = _prepare(d[None, :], lengths)

    if max_rects is not None:
        unknown = set(max_rects) - set(lengths)
        if unknown:
            raise ValueError(f"max_rects has lengths {sorted(unknown)} that are not in lengths={lengths}")
        caps = [max(0, min(c, int(max_rects.get(l, c)))) for l, c in zip(lengths, caps)]

    m = len(lengths)
    shape = tuple(c + 1 for c in caps)
    _check_state_space(T * int(np.prod(shape)), "solve_coverage_multi", limit=20_000_000)

    if all(c == 0 for c in caps):
        if req.any():
            raise ValueError("no window allowed but the row has required slots")
        empty = np.empty(0, dtype=int)
        return MultiSolution(0.0, empty, empty, np.zeros(T, dtype=bool))._fill_stats(D[0])

    W = _window_values(D, lengths, _theta_rows(theta, 1), n_starts)
    F = np.zeros((T + 1,) + shape, dtype=np.float64)
    take = np.full((T + 1,) + shape, -1, dtype=np.int8)   # index of the length ending a window at t, -1 = carry F[t-1]
    moves = [(i, l, *_axis_slices(m, i)) for i, l in enumerate(lengths) if caps[i] > 0]

    for t in range(1, T + 1):
        F[t] = F[t - 1] if not req[t - 1] else -np.inf          # a required slot cannot be left uncovered
        for i, l, src, dst in moves:
            if t < l or t - l >= n_starts[i]:
                continue
            cand = F[t - l][src] + W[i][0, t - l]
            cur = F[t][dst]                                   # views: writing into them updates F[t] / take[t]
            better = cand > cur
            if better.any():
                cur[better] = cand[better]
                take[t][dst][better] = i

    if not np.isfinite(F[(T,) + tuple(caps)]):
        raise ValueError(f"the windows {dict(zip(lengths, caps))} cannot cover the required slots of the row")

    # backtrack from the final state (T, caps)
    starts, lens = [], []
    state, t = list(caps), T
    while t > 0:
        i = int(take[(t,) + tuple(state)])
        if i < 0:
            t -= 1
        else:
            starts.append(t - lengths[i])
            lens.append(lengths[i])
            t -= lengths[i]
            state[i] -= 1
    starts.reverse()
    lens.reverse()

    coverage = np.zeros(T, dtype=bool)
    for s, l in zip(starts, lens):
        coverage[s:s + l] = True
    value = float(F[(T,) + tuple(caps)])
    return MultiSolution(value, np.asarray(starts, dtype=int), np.asarray(lens, dtype=int), coverage)._fill_stats(D[0])

def solve_coverage_batch_multi(
    demand: np.ndarray,
    lengths: Sequence[int],
    theta: Union[float, Sequence[float]],
    bounds: Optional[tuple] = None,
    required: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Value curves of many rows at once. demand (N, T); theta: a number or one value per row.
    Returns (N, K_1+1, .., K_m+1), lengths sorted ascending: entry [r, k_1, .., k_m] is the best value of row r using
    at most k_i windows of lengths[i], for every i at once. This is the input of allocate_milp.
    bounds : (start_slot, end_slot): windows only inside [start_slot, end_slot); the DP runs on that slice of the demand.
    required : bool (N, T), slots that the windows of each row must cover (service hours); None = none. The states that cannot
               cover them have value -inf.
    """
    D = np.asarray(demand, dtype=np.float64)
    if D.ndim != 2:
        raise ValueError("demand must be (N, T)")
    req = np.zeros(D.shape, dtype=bool) if required is None else np.asarray(required, dtype=bool)
    if req.shape != D.shape:
        raise ValueError(f"required must have the shape of demand {D.shape}")
    if bounds is not None:
        s0, e0 = _check_bounds(bounds, D.shape[1])
        if req[:, :s0].any() or req[:, e0:].any():
            raise ValueError("required slots outside the bounds")
        D, req = D[:, s0:e0], req[:, s0:e0]
    _check_demand_range(D)
    theta_rows = _theta_rows(theta, D.shape[0])
    D, lengths, T, n_starts, caps = _prepare(D, lengths)
    N, m = D.shape[0], len(lengths)
    shape = tuple(c + 1 for c in caps)
    P = lengths[-1] + 1                                       # ring buffer: only F[t-l], l <= max length, is needed
    _check_state_space(P * N * int(np.prod(shape)), "solve_coverage_batch_multi", limit=50_000_000)

    if all(c == 0 for c in caps):
        return np.where(req.any(axis=1).reshape((N,) + (1,) * m), -np.inf, np.zeros((N,) + shape))

    W = _window_values(D, lengths, theta_rows, n_starts)
    moves = [(i, l, *_axis_slices(m, i, lead=1)) for i, l in enumerate(lengths) if caps[i] > 0]

    buf = np.zeros((P, N) + shape, dtype=np.float64)          # buf[t % P] holds F[t]
    for t in range(1, T + 1):
        cur = buf[t % P]
        cur[...] = buf[(t - 1) % P]
        cur[req[:, t - 1]] = -np.inf                          # rows for which slot t is required: no carry
        for i, l, src, dst in moves:
            if t < l or t - l >= n_starts[i]:
                continue
            wv = W[i][:, t - l].reshape((N,) + (1,) * m)
            view = cur[dst]
            np.maximum(view, buf[(t - l) % P][src] + wv, out=view)
    return buf[T % P].copy()

# budget allocation (MILP over the value curves)
def allocate_milp(
    curves: np.ndarray,
    lengths: Sequence[int],
    n_days: int = 1,
    n_layers: Optional[int] = None,
    length_per_day: Optional[dict] = None,
    length_total: Optional[dict] = None,
    time_limit: Optional[float] = None,
) -> MultiAllocation:
    """
    Decide how many windows of each length every row gets, maximizing the total value of the rows:

        max  sum_{n,r} sum_{k in K*[n,r]} V[n,r,k] z[n,r,k]
        s.t. sum_{k in K*[n,r]} z[n,r,k] = 1                    for every day n, layer r   (one state per row)
             sum_{r,k}   k_j z[n,r,k] <= length_per_day[l_j]    for every day n and length j  (optional)
             sum_{n,r,k} k_j z[n,r,k] <= length_total[l_j]      for every length j, over all the days (optional)

    K*[n,r] = efficient states of the row: V(k) > V(k - e_j) for every j with k_j >= 1 (the budgets are upper bounds, so a
    state that does not improve on a smaller one is never needed).

    curves         : (n_days * n_layers, K_1+1, .., K_m+1) from solve_coverage_batch_multi, rows ordered day by day:
                     row = n * n_layers + r
    n_days         : number of days (default 1: the rows of curves are the layers of a single day)
    n_layers       : layers per day (default curves.shape[0] // n_days)
    length_per_day : {length: max windows of that length on each day}, the same cap for every day
    length_total   : {length: max windows of that length over all the days together}
    The lengths of the two budgets are in bins, like `lengths`.
    Returns MultiAllocation with one row of k per (n, r), in the order of curves.
    """
    curves = np.asarray(curves, dtype=np.float64)
    lengths = _normalize_lengths(lengths)
    m_len = len(lengths)
    if n_layers is None:
        if curves.shape[0] % n_days:
            raise ValueError(f"curves has {curves.shape[0]} rows, not a multiple of n_days={n_days}")
        n_layers = curves.shape[0] // n_days
    if curves.ndim != m_len + 1:
        raise ValueError(f"curves must have {m_len + 1} axes; got {curves.shape}")
    if curves.shape[0] != n_days * n_layers:
        raise ValueError(f"curves has {curves.shape[0]} rows, expected n_days * n_layers = {n_days * n_layers}")
    length_per_day, length_total = length_per_day or {}, length_total or {}
    for name, budget in (("length_per_day", length_per_day), ("length_total", length_total)):
        unknown = set(budget) - set(lengths)
        if unknown:
            raise ValueError(f"{name} has lengths {sorted(unknown)} that are not in lengths={lengths}")

    # efficient states: removing any window of the state must lower the value
    efficient = np.isfinite(curves)                           # -inf: the state cannot cover the required slots of the row
    for j in range(m_len):
        hi = [slice(None)] * curves.ndim; hi[1 + j] = slice(1, None)
        lo = [slice(None)] * curves.ndim; lo[1 + j] = slice(0, -1)
        gain = np.full(curves.shape, np.inf)                  # k_j = 0: nothing to remove
        with np.errstate(invalid="ignore"):
            gain[tuple(hi)] = curves[tuple(hi)] - curves[tuple(lo)]          # finite - (-inf) = inf: the first feasible state
        efficient &= gain > TIE_EPS
    cells = [(n, r) for n in range(n_days) for r in range(n_layers)]
    states = {(n, r): [tuple(int(x) for x in s) for s in np.argwhere(efficient[n * n_layers + r])] for n, r in cells}
    empty = [(n, r) for (n, r) in cells if not states[n, r]]
    if empty:
        raise ValueError(f"rows {empty[:5]} (day, row) cannot cover their required slots with any number of windows")
    value = lambda n, r, state: float(curves[(n * n_layers + r,) + state])

    m = pyo.ConcreteModel()
    m.I = pyo.Set(initialize=[(n, r) + state for (n, r) in cells for state in states[n, r]], dimen=m_len + 2)
    m.z = pyo.Var(m.I, domain=pyo.Binary)                     # z[n, r, k_1, .., k_m]: row (n, r) takes state k
    m.obj = pyo.Objective(expr=sum(value(n, r, st) * m.z[(n, r) + st] for (n, r) in cells for st in states[n, r]),
                          sense=pyo.maximize)

    m.one_state = pyo.ConstraintList()                        # every row takes exactly one state
    for n, r in cells:
        m.one_state.add(sum(m.z[(n, r) + st] for st in states[n, r]) == 1)
    m.per_day = pyo.ConstraintList()                          # windows of length l_j on day n
    for n in range(n_days):
        for j, l in enumerate(lengths):
            if l in length_per_day:
                m.per_day.add(sum(st[j] * m.z[(n, r) + st] for r in range(n_layers) for st in states[n, r])
                              <= max(0, int(length_per_day[l])))
    m.total = pyo.ConstraintList()                            # windows of length l_j over all the days
    for j, l in enumerate(lengths):
        if l in length_total:
            m.total.add(sum(st[j] * m.z[(n, r) + st] for (n, r) in cells for st in states[n, r]) <= max(0, int(length_total[l])))

    _solve_with_highs(m, time_limit)

    k = np.zeros((n_days * n_layers, m_len), dtype=int)
    for n, r in cells:
        k[n * n_layers + r] = max(states[n, r], key=lambda st: pyo.value(m.z[(n, r) + st]))
    per_row_value = np.array([curves[(i,) + tuple(k[i])] for i in range(len(k))])
    return MultiAllocation(k=k, lengths=lengths, value=float(per_row_value.sum()), per_row_value=per_row_value)

# positions of the windows: re-solve every row with its own k
def _inherited_row(rho: np.ndarray, n_open: np.ndarray) -> np.ndarray:
    """Demand a row sees when n_open lower rows are open in each slot: clip(rho - n_open, 0, 1)."""
    return np.clip(rho - n_open, 0.0, 1.0)

def effective_grid(D: np.ndarray, coverages: Sequence) -> np.ndarray:
    """
    Demand each row sees when it inherits what the rows below left uncovered.
    D (n_rows, T): layers, rows sum to rho_t = arrivals / pax per lane-bin. coverages[r] = bool mask of the slots in which
    row r is open (rows beyond len(coverages) have no server). Row r sees clip(rho_t - n_t, 0, 1), n_t = number of rows
    < r open in slot t: if all the lower rows are open it is the usual layer r; if some are closed, their uncovered
    demand falls on row r. Then  sum_r covered demand of row r = sum_t min(a_t, capacity_t): the true coverage.
    """
    D = np.asarray(D, dtype=np.float64)
    T = D.shape[1]
    rho = D.sum(axis=0)
    n_open = np.zeros(T)
    out = np.empty_like(D)
    for r in range(D.shape[0]):
        out[r] = _inherited_row(rho, n_open)
        if r < len(coverages):
            n_open += np.asarray(coverages[r], dtype=bool)[:T]
    return out

def solve_allocated_multi(
    demand: np.ndarray,
    theta: Union[float, Sequence[float]],
    alloc: MultiAllocation,
    inherit: bool = True,
    bounds: Optional[tuple] = None,
    required: Optional[np.ndarray] = None
) -> list:
    """
    Recover the windows of every row, each with its own number of windows per length (alloc.k).
    Fewer windows than alloc.k may be placed (a window with value <= 0 is not opened):
    count them with sol.n_rects / sol.rects_by_length.

    inherit=True: rows are solved in order, row r on the demand rows 0..r-1 left uncovered (see effective_grid), so its
    windows can fill the slots where a lower row is closed. alloc.k comes from the plain layers. For the true coverage, row
    r is never worse than on its plain layer, which is still a feasible choice.

    bounds : (start_slot, end_slot): the windows of the free rows must lie inside [start_slot, end_slot)
    required : bool (N, T), slots that the windows of each row must cover, as in solve_coverage_batch_multi
    """
    D = np.asarray(demand, dtype=np.float64)
    if D.ndim != 2:
        raise ValueError("demand must be (N, T)")
    if alloc.k.shape[0] != D.shape[0]:
        raise ValueError(f"alloc has {alloc.k.shape[0]} rows, demand has {D.shape[0]}")
    theta_rows = _theta_rows(theta, D.shape[0])

    rho = D.sum(axis=0)
    n_open = np.zeros(D.shape[1])
    sols = []
    for r in range(D.shape[0]):
        row = _inherited_row(rho, n_open) if inherit else D[r]
        sol = solve_coverage_multi(row, alloc.lengths, float(theta_rows[r]),
                                    max_rects={l: int(alloc.k[r, j]) for j, l in enumerate(alloc.lengths)},
                                    bounds=bounds, required=None if required is None else required[r])
        sols.append(sol)
        n_open += sol.coverage[:D.shape[1]]
    return sols