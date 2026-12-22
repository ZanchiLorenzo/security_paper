"""
The two planning models (paper, Section "Planning models"). Both describe a schedule as counts of columns:
    sizing     column = window (lane group g, length l, start s); x[n, c] = windows of that kind opened on day n
    rostering  column = shift j;                                    x[n, c] = staff working shift j on day n
and both give u[n, g, t], the open lanes of group g in slot t of day n, from which every method computes the capacity.

    sizing = SizingModel(inst, lengths=[2], hours_week=210)
    rostering = RosteringModel(inst, shifts, hours_week=420, min_full_time=40)

What a model offers to the methods (planning.methods) and to the annealing (planning.annealing):
    build(m)                      pyomo: variables x (and u) and the constraints of the model; returns u[(n, g, t)]
    lanes(counts_day)             (G, T) open lanes of one day for given counts, outside the MILP
    lane_windows(counts_day, u)   {lane: [(start, length)]}: the intervals in which every lane is open (model grid)
    result(method, counts)        ScheduleResult
    counts_of(res)                (N, C) counts of a result of this model
    violations(counts)            constraints of the model violated by counts ([] = feasible)
    gaps(u)                       service slots with no open lane, per day
    budget_ratio                  beta of the paper for the budgets of the model
Columns, as arrays over the C columns: cover (C, T) slots in which a column contributes (sizing: lane open; rostering:
staff at work), hours (paid hours of one unit), start, shape (columns of the same shape differ only by their start),
full (full-time shift), consistent (in the set C of the paper: the same count on every day).
"""
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from app.services.planning.instance import Instance, budget_ratio
from app.services.results import ScheduleResult, build_result, first_fit


class _Model:
    """What the sizing and the rostering model share: budgets, consistency, service, results."""
    kind = ""

    def __init__(self, inst: Instance, hours_week: Optional[float], hours_day: Optional[float], eta: float):
        self.inst = inst
        self.hours_week = None if hours_week is None else float(hours_week)
        self.hours_day = None if hours_day is None else float(hours_day)
        self.eta = eta                                       # unit of the budgets in lane-hours (budget ratio)
        self.min_full_time = 0

    def _set_columns(self, cover, hours, start, shape, full, consistent):
        self.cover = np.asarray(cover, dtype=bool)                          # (C, T)
        self.hours = np.asarray(hours, dtype=float)                         # (C,) paid hours of one unit
        self.start = np.asarray(start, dtype=int)                           # (C,)
        self.shape = np.asarray(shape, dtype=int)                           # (C,)
        self.full = np.asarray(full, dtype=bool)                            # (C,)
        self.consistent = np.asarray(consistent, dtype=bool)                # (C,)
        self.covering = [np.flatnonzero(self.cover[:, t]) for t in range(self.inst.T)]   # columns that cover slot t

    @property
    def C(self) -> int:
        return len(self.hours)

    @property
    def budget_ratio(self) -> float:
        return budget_ratio(self.inst, self.hours_week, self.hours_day, self.eta)

    # -- pyomo
    def build(self, m) -> dict:
        """
        Variables and constraints of the model on the pyomo model m: x[n, c] (m.x), the open lanes u (subclass), the service,
        the budgets of hours, the minimum number of full-time shifts and the consistency across days. Returns
        u[(n, g, t)] (an expression or a variable), the only thing the methods need.
        """
        inst, N = self.inst, self.inst.N
        m.days, m.cols = pyo.RangeSet(0, N - 1), pyo.RangeSet(0, self.C - 1)
        m.x = pyo.Var(m.days, m.cols, domain=pyo.NonNegativeIntegers)
        u = self._build_lanes(m)

        m.service = pyo.ConstraintList()                     # at least one open lane in the service slots
        for n, t in zip(*np.nonzero(inst.service)):
            m.service.add(pyo.quicksum(u[n, g, t] for g in range(inst.G)) >= 1)

        m.budget = pyo.ConstraintList()                      # paid hours on each day and over the week
        day_hours = {n: pyo.quicksum(float(self.hours[c]) * m.x[n, c] for c in range(self.C)) for n in range(N)}
        if self.hours_day is not None:
            for n in range(N):
                m.budget.add(day_hours[n] <= self.hours_day)
        if self.hours_week is not None:
            m.budget.add(pyo.quicksum(day_hours.values()) <= self.hours_week)

        if self.min_full_time > 0:                           # minimum number of full-time shifts over the week
            m.full_time = pyo.Constraint(expr=pyo.quicksum(m.x[n, c] for n in range(N) for c in np.flatnonzero(self.full))
                                         >= self.min_full_time)

        m.same = pyo.ConstraintList()                        # the columns of C have the same count on every day
        for c in np.flatnonzero(self.consistent):
            for n in range(1, N):
                m.same.add(m.x[n, c] == m.x[0, c])
        return u

    def _build_lanes(self, m) -> dict:
        raise NotImplementedError

    def pyomo_variables(self, m) -> dict:
        """{name: [pyomo variables]} whose values describe a solution: x, in the order of counts (days, columns)."""
        return {"x": [m.x[n, c] for n in range(self.inst.N) for c in range(self.C)]}

    # -- outside pyomo
    def lanes(self, counts_day) -> np.ndarray:
        raise NotImplementedError

    def lane_windows(self, counts_day, u_day=None) -> dict:
        raise NotImplementedError

    def shift_table(self, counts) -> Optional[pd.DataFrame]:
        return None

    def gaps(self, u) -> np.ndarray:
        """(N,) service slots with no open lane; u = (N, G, T) open lanes."""
        return (self.inst.service & (np.asarray(u).sum(axis=1) == 0)).sum(axis=1)

    def violations(self, counts) -> list:
        """Constraints of the model violated by counts (N, C); the service is not included (see gaps). [] = feasible."""
        counts = np.asarray(counts)
        out = []
        day_hours = counts @ self.hours
        if self.hours_day is not None:
            out += [f"day budget: {h:g} h on {self.inst.days[n]:%Y-%m-%d} > {self.hours_day:g}"
                    for n, h in enumerate(day_hours) if h > self.hours_day + 1e-9]
        if self.hours_week is not None and day_hours.sum() > self.hours_week + 1e-9:
            out.append(f"week budget: {day_hours.sum():g} h > {self.hours_week:g}")
        if self.min_full_time and counts[:, self.full].sum() < self.min_full_time:
            out.append(f"full time: {counts[:, self.full].sum()} full-time shifts < {self.min_full_time}")
        K = np.array([g.K for g in self.inst.groups])
        for n in range(self.inst.N):
            if (self.lanes(counts[n]) > K[:, None]).any():
                out.append(f"lanes: more lanes open than available on {self.inst.days[n]:%Y-%m-%d}")
        for c in np.flatnonzero(self.consistent):
            if len(set(counts[:, c])) > 1:
                out.append(f"consistency: column {c} has counts {list(counts[:, c])} on the days")
        return out

    def result(self, method: str, counts, info: Optional[dict] = None, extras: Optional[dict] = None) -> ScheduleResult:
        """
        ScheduleResult of counts (N, C), with the open lanes of the model for these counts (self.lanes): in rostering, the
        lanes that give the largest capacity with the staff on duty, whatever the method. extras["counts"] keeps the counts.
        """
        inst = self.inst
        counts = np.asarray(counts, dtype=int)
        windows = []
        for n, day in enumerate(inst.days):
            for lab, ws in self.lane_windows(counts[n]).items():
                windows += [(day, lab, inst.off + s, l) for s, l in ws]          # model grid -> day grid
        return build_result(method, inst.arrivals, inst.rates, windows, self.lengths_h, info=info,
                            extras={"counts": counts.copy(), **(extras or {})}, days=inst.days, model=self.kind,
                            shifts=self.shift_table(counts))

    def counts_of(self, res: ScheduleResult) -> np.ndarray:
        """(N, C) counts of a result of this model (extras["counts"])."""
        counts = res.extras.get("counts")
        if res.model != self.kind or counts is None or np.shape(counts) != (self.inst.N, self.C):
            raise ValueError(f"the result is not a result of this {self.kind} model")
        return np.asarray(counts, dtype=int)


class SizingModel(_Model):
    """
    Lanes opened in windows of admissible lengths (paper, Section "Sizing model").
        lengths       admissible window lengths [h]; a length longer than the model horizon is left out
        hours_week    budget of lane-hours over the week (None = no budget); hours_day: on each day
        same_windows  windows that must be the same on every day: None, "all", or [(length [h], "HH:MM"), ...] ("HH:MM"
                      None = every start of that length)
    Column c = (group, length, start): cover[c] = the slots of the window.
    """
    kind = "sizing"

    def __init__(self, inst: Instance, lengths, hours_week: Optional[float] = None, hours_day: Optional[float] = None,
                 same_windows=None):
        super().__init__(inst, hours_week, hours_day, eta=1.0)
        lens = {}
        for h in sorted({float(h) for h in lengths}):
            l = h * 60.0 / inst.slot_minutes
            if abs(l - round(l)) > 1e-9:
                raise ValueError(f"length {h} h is not a whole number of {inst.slot_minutes:g}-minute slots")
            if round(l) <= inst.T:                                           # longer than the horizon: cannot be opened
                lens[h] = int(round(l))
        if not lens:
            raise ValueError("no window length fits in the model horizon")
        self.lengths_h = tuple(lens)

        rows = [(g, h, l, s) for g in range(inst.G) for h, l in lens.items() for s in range(inst.T - l + 1)]
        self.group = np.array([r[0] for r in rows])
        self.length = np.array([r[2] for r in rows])
        shapes = {key: i for i, key in enumerate(dict.fromkeys((r[0], r[1]) for r in rows))}
        cover = np.zeros((len(rows), inst.T), dtype=bool)
        for c, (_, _, l, s) in enumerate(rows):
            cover[c, s:s + l] = True
        self._column = {(g, l, s): c for c, (g, _, l, s) in enumerate(rows)}
        self._set_columns(cover, self.length * inst.delta, [r[3] for r in rows], [shapes[(r[0], r[1])] for r in rows],
                          np.zeros(len(rows), dtype=bool), self._consistent(same_windows, rows))
        self.cols_of_group = [np.flatnonzero(self.group == g) for g in range(inst.G)]

    def _consistent(self, same_windows, rows) -> np.ndarray:
        if not same_windows:
            return np.zeros(len(rows), dtype=bool)
        if isinstance(same_windows, str):
            if same_windows != "all":
                raise ValueError("same_windows must be None, 'all' or a list of (length, start) pairs")
            return np.ones(len(rows), dtype=bool)
        pairs = set()
        for h, start in same_windows:
            if float(h) not in self.lengths_h:
                raise ValueError(f"same_windows: length {h} h is not in lengths {self.lengths_h}")
            pairs.add((float(h), None if start is None else self.inst.slot(start)))
        return np.array([(h, s) in pairs or (h, None) in pairs for _, h, _, s in rows])

    def _build_lanes(self, m) -> dict:
        inst = self.inst
        u = {(n, g, t): pyo.quicksum(m.x[n, c] for c in self.covering[t] if self.group[c] == g)
             for n in range(inst.N) for g in range(inst.G) for t in range(inst.T)}
        m.lanes = pyo.ConstraintList()                       # a group cannot have more windows open than lanes
        for (n, g, t), expr in u.items():
            m.lanes.add(expr <= inst.groups[g].K)
        return u

    def lanes(self, counts_day) -> np.ndarray:
        counts_day = np.asarray(counts_day)
        return np.stack([counts_day[cols] @ self.cover[cols] for cols in self.cols_of_group]).astype(int)

    def lane_windows(self, counts_day, u_day=None) -> dict:
        """The windows of every group given to its lanes with the first-fit rule (u_day is not used)."""
        out = {}
        for g, cols in enumerate(self.cols_of_group):
            wins = [(int(self.start[c]), int(self.length[c])) for c in cols for _ in range(int(counts_day[c]))]
            out.update(first_fit(wins, list(self.inst.groups[g].labels)))
        return out

    def counts_of(self, res: ScheduleResult) -> np.ndarray:
        """(N, C) counts of a result: extras["counts"], or the windows of any sizing result (e.g. an older one)."""
        try:
            return super().counts_of(res)
        except ValueError:
            pass
        inst = self.inst
        group_of = {lab: g for g, grp in enumerate(inst.groups) for lab in grp.labels}
        day_pos = {d: n for n, d in enumerate(inst.days)}
        counts = np.zeros((inst.N, self.C), dtype=int)
        for w in res.windows.itertuples(index=False):
            key = (group_of[str(w.lane)], int(w.length_slots), int(w.start_slot) - inst.off)
            if key not in self._column or w.day not in day_pos:
                raise ValueError(f"window {w.day:%Y-%m-%d} lane {w.lane} start {w.start_slot} length {w.length_slots} "
                                 f"is not a window of this model")
            counts[day_pos[w.day], self._column[key]] += 1
        return counts


class RosteringModel(_Model):
    """
    Staff shifts from an enumerated set (paper, Section "Rostering model").
        shifts         list of Shift (planning.shifts.enumerate_shifts or make_shift); names must be unique
        hours_week     budget of paid staff-hours over the week (None = no budget); hours_day: on each day
        min_full_time  minimum number of full-time shifts over the week
        same_shifts    shifts that must be the same on every day: None, "all", or a list of shift names
    Column c = shift: cover[c] = slots in which its staff are at work. An open lane of group g needs sigma_g staff on duty.
    In the MILPs the open lanes u are variables bounded by the staff on duty. In the results (and in the annealing) the open
    lanes of a slot are those that give the largest capacity with the staff on duty (self.lanes): the MILPs may keep a lane
    closed when it does not change their objective (e.g. coverage with theta = 0 and capacity above the arrivals), while in
    operation the staff on duty open the lanes they can.
    """
    kind = "rostering"

    def __init__(self, inst: Instance, shifts, hours_week: Optional[float] = None, hours_day: Optional[float] = None,
                 min_full_time: int = 0, same_shifts=None):
        super().__init__(inst, hours_week, hours_day, eta=inst.sigma_bar)
        self.shifts = list(shifts)
        if not self.shifts:
            raise ValueError("no shifts")
        names = [s.name for s in self.shifts]
        if len(set(names)) != len(names):
            raise ValueError("shift names must be unique")
        if any(s.end > inst.T for s in self.shifts):
            raise ValueError("a shift ends after midnight (outside the model horizon)")
        self.min_full_time = int(min_full_time)
        self.lengths_h = tuple(sorted({s.paid * inst.delta for s in self.shifts}))
        keys = [(s.paid, s.full_time, tuple(b - s.start for b in s.breaks)) for s in self.shifts]
        shapes = {k: i for i, k in enumerate(dict.fromkeys(keys))}
        if same_shifts is None or same_shifts == []:
            consistent = np.zeros(len(names), dtype=bool)
        elif same_shifts == "all":
            consistent = np.ones(len(names), dtype=bool)
        else:
            unknown = set(same_shifts) - set(names)
            if unknown:
                raise ValueError(f"same_shifts: unknown shifts {sorted(unknown)}")
            consistent = np.array([n in set(same_shifts) for n in names])
        self._set_columns(np.stack([s.cover(inst.T) for s in self.shifts]), [s.paid * inst.delta for s in self.shifts],
                          [s.start for s in self.shifts], [shapes[k] for k in keys],
                          [s.full_time for s in self.shifts], consistent)
        self._best_u = self._best_lanes()

    def _best_lanes(self) -> np.ndarray:
        """
        (P + 1, G): for every number p of staff on duty (P = staff to open every lane), the open lanes of each group with the
        largest capacity (bounded knapsack over the groups; at equal capacity the groups of higher priority).
        """
        groups = self.inst.groups
        P = sum(g.K * g.sigma for g in groups)
        cap, best = np.zeros(P + 1), np.zeros((P + 1, len(groups)), dtype=int)
        for gi, g in enumerate(groups):
            new_cap, new_best = cap.copy(), best.copy()
            for p in range(P + 1):
                for k in range(1, g.K + 1):
                    q = p - k * g.sigma
                    if q < 0:
                        break
                    if cap[q] + k * g.mu > new_cap[p] + 1e-12:
                        new_cap[p], new_best[p] = cap[q] + k * g.mu, best[q]
                        new_best[p, gi] = k
            cap, best = new_cap, new_best
        return best

    def _build_lanes(self, m) -> dict:
        inst = self.inst
        m.groups, m.slots = pyo.RangeSet(0, inst.G - 1), pyo.RangeSet(0, inst.T - 1)
        m.u = pyo.Var(m.days, m.groups, m.slots, domain=pyo.NonNegativeIntegers,
                      bounds=lambda _, n, g, t: (0, inst.groups[g].K))
        m.staff = pyo.ConstraintList()                       # the staff on duty are enough for the open lanes
        for n in range(inst.N):
            for t in range(inst.T):
                m.staff.add(pyo.quicksum(inst.groups[g].sigma * m.u[n, g, t] for g in range(inst.G))
                            <= pyo.quicksum(m.x[n, c] for c in self.covering[t]))
        return {(n, g, t): m.u[n, g, t] for n in range(inst.N) for g in range(inst.G) for t in range(inst.T)}

    def staff(self, counts_day) -> np.ndarray:
        """(T,) staff at work in every slot of one day."""
        return np.asarray(counts_day) @ self.cover

    def lanes(self, counts_day) -> np.ndarray:
        staff = np.minimum(self.staff(counts_day), len(self._best_u) - 1).astype(int)
        return self._best_u[staff].T                                          # (G, T)

    def lane_windows(self, counts_day, u_day=None) -> dict:
        """In every slot the first u lanes of each group (priority order) are open: their opening intervals."""
        u_day = self.lanes(counts_day) if u_day is None else np.rint(np.asarray(u_day)).astype(int)
        out = {}
        for g, grp in enumerate(self.inst.groups):
            for k, lab in enumerate(grp.labels):
                is_open = np.concatenate([[False], u_day[g] > k, [False]])
                edges = np.flatnonzero(np.diff(is_open.astype(int)))
                out[lab] = [(int(s), int(e - s)) for s, e in zip(edges[::2], edges[1::2])]
        return out

    def shift_table(self, counts) -> pd.DataFrame:
        """One row per (day, shift) worked: day, shift, start, end, breaks [(start, end), ...], paid_h, full_time, staff."""
        inst, counts = self.inst, np.asarray(counts)
        at = lambda day, slot: pd.Timestamp(day) + inst.time(slot)

        def breaks(day, s):                                              # break slots -> [(start, end)] of clock times
            runs, out = sorted(s.breaks), []
            for b in runs:
                if out and out[-1][1] == b:
                    out[-1][1] = b + 1
                else:
                    out.append([b, b + 1])
            return [(at(day, a), at(day, e)) for a, e in out]

        rows = [dict(day=day, shift=s.name, start=at(day, s.start), end=at(day, s.end), breaks=breaks(day, s),
                     paid_h=s.paid * inst.delta, full_time=s.full_time, staff=int(counts[n, c]))
                for n, day in enumerate(inst.days) for c, s in enumerate(self.shifts) if counts[n, c] > 0]
        return pd.DataFrame(rows, columns=["day", "shift", "start", "end", "breaks", "paid_h", "full_time", "staff"])
