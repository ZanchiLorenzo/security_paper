"""
Simulated annealing on a weekly lane schedule, evaluated with the fluid queue.

    res_sa, trace = simulated_annealing(res_cov, arrivals, drain_rate=drain_rate, time_limit=10,
                                        length_per_day=length_per_day, length_total=length_total,
                                        service_hours=service_hours, same_windows=same_windows)
    plot_annealing_trace(trace)

What it does
    Starts from a ScheduleResult of any method (coverage MILP, pipeline, queue MILP) and moves its windows to reduce the
    total fluid waiting time of the horizon, for `time_limit` seconds. Returns the best schedule found (ScheduleResult)
    and the trace of the search (DataFrame).

State
    The schedule is a list of windows (day, rate group, start slot, length in slots), as the variables y of the MILPs.
    Lanes with the same rate are interchangeable, so a window belongs to a group and is given to a lane only at the end,
    with the first-fit rule (which never fails, since a group never has more windows open than lanes).

Constraints (the same as in the MILPs; every move is checked against all of them before it is evaluated)
    lanes            in every slot, the open windows of a group are at most the lanes of the group
    bounds           windows lie between the first slot with arrivals or service (over all the days) and midnight
    length_per_day   {length [h]: max windows of that length on each day}
    length_total     {length [h]: max windows of that length over the horizon}
    same_windows     [(length [h], "HH:MM"), ...]: for each of these windows, every group opens the same number of them
                     on every day (as in the MILP). Entries that do not fit in the bounds are ignored, as in the MILP.
    service_hours    ("HH:MM", "HH:MM"): at least one lane open in every slot of the interval. A move may not uncover a
                     required slot. If the start schedule leaves some uncovered, each costs SERVICE_PENALTY_MIN of mean
                     wait in the energy, so the search covers them first (when the windows it has allow it).
    The start schedule is checked as well: its violations are reported as warnings. The search never creates a
    violation, so a start that satisfies the constraints gives a result that satisfies them (checked again at the end).

Moves (one at a time, chosen at random among those that apply)
    shift     a window moves by 1..MAX_STEP slots within its day
    jump      a window moves to a random start within its day
    transfer  a window moves to a random start on another day                       scope="week" only
    add       a new window, when the budgets of the day and of the horizon allow it    scope="week" only
    common    a window of same_windows moves on all the days at once, to the same new start
    The windows of same_windows move only with "common", and the other moves never land on a start of same_windows,
    so the number of these windows stays equal across the days.

Energy
    Total fluid waiting time of all passengers [pax*min] (fluid_approx.fluid_wait, with the drain), divided by the
    passengers: mean wait [min], plus the penalty of the uncovered service slots. Queues do not carry over from one
    day to the next, so a move recomputes only the days it changes.

Cooling
    Metropolis acceptance. The temperature decreases geometrically with the elapsed time, from T0 to T0 * T_END_RATIO
    at time_limit. T0 is calibrated at the start: a worsening move of typical size is accepted with probability P0.
"""
import dataclasses
import time
import warnings
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd

from app.services.fluid_approx import fluid_wait
from app.services.results import ScheduleResult, build_result, first_fit, service_slots

# ----------------------------------------------------------------------------- settings of the search (not inputs)
MAX_STEP = 6                    # largest shift [slots]
MOVE_WEIGHTS = dict(shift=0.45, jump=0.15, transfer=0.20, add=0.05, common=0.15)   # relative, among the moves that apply
P0 = 0.3                        # acceptance probability of a typical worsening move at T0
T_END_RATIO = 1e-3              # final temperature / T0
N_CALIBRATION = 200             # moves sampled to calibrate T0
SERVICE_PENALTY_MIN = 1000.0    # energy of one uncovered service slot [min of mean wait]
REFINE = 15                     # sub-steps per slot of the fluid queue (as in the fluid evaluation)
MAX_TRIES = 30                  # attempts to draw a feasible move before giving up the iteration


# ----------------------------------------------------------------------------- moves
@dataclasses.dataclass
class _Move:
    kind: str
    old: list        # indices of the windows that move (empty for "add")
    new: list        # their new (day, group, start, length), in the same order; one tuple for "add"


# ----------------------------------------------------------------------------- state
class _Plan:
    """Windows of the horizon, with the quantities derived from them, the constraints and the moves."""

    # -- set up
    def __init__(self, start: ScheduleResult, arrivals, drain_rate, length_per_day, length_total, service_hours,
                 same_windows):
        # grid and demand
        self.days = list(start.days)
        self.tod = pd.TimedeltaIndex(arrivals.columns)
        self.bin_min = float((self.tod[1] - self.tod[0]) / pd.Timedelta(minutes=1))
        if abs(self.bin_min - start.bin_minutes) > 1e-9 or len(self.tod) != len(start.df_curves[self.days[0]]):
            raise ValueError("arrivals and the start result are not on the same slot grid")
        self.N, self.T = len(self.days), len(self.tod)
        self.a = np.array([arrivals.loc[d].to_numpy(float) for d in self.days])
        self.pax = max(float(self.a.sum()), 1.0)
        self.drain_rate = drain_rate

        # lane groups: lanes with the same rate
        self.rates, self.lengths = dict(start.rates), start.lengths
        groups = {}
        for lab, mu in self.rates.items():
            groups.setdefault(round(float(mu), 9), []).append(lab)
        self.mu = np.array(list(groups))                       # rate of each group [pax per slot]
        self.labels_of = list(groups.values())                 # lanes of each group
        self.size = np.array([len(v) for v in self.labels_of])
        group_of = {lab: g for g, labs in enumerate(self.labels_of) for lab in labs}

        # service and bounds (as the MILP: from the first slot with arrivals or service, to midnight)
        self.req = np.zeros((self.N, self.T), dtype=bool)
        req = service_slots(service_hours, self.days, self.tod)
        for n, day in enumerate(self.days):
            self.req[n, req[day]] = True
        first = int(np.flatnonzero(self.a.sum(axis=0) > 0)[0])
        if self.req.any():
            first = min(first, int(np.flatnonzero(self.req.any(axis=0))[0]))
        self.b0, self.b1 = first, self.T

        # budgets and common windows, in slots
        self.per_day = {self._slots(h): int(v) for h, v in (length_per_day or {}).items()}
        self.total = {self._slots(h): int(v) for h, v in (length_total or {}).items()}
        self.common = frozenset((self._slots(h), self._start_slot(t)) for h, t in (same_windows or []))
        self.common = frozenset((l, s) for l, s in self.common if self.b0 <= s <= self.b1 - l)

        # windows of the start schedule
        day_pos = {d: n for n, d in enumerate(self.days)}
        self.W = []
        for w in start.windows.itertuples(index=False):
            n, s, l = day_pos[w.day], int(w.start_slot), int(w.length_slots)
            if l > self.b1 - self.b0:
                raise ValueError(f"{w.day:%Y-%m-%d}, lane {w.lane}: a window of {l} slots does not fit in the day")
            if not self.b0 <= s <= self.b1 - l:
                warnings.warn(f"{w.day:%Y-%m-%d}, lane {w.lane}: window moved inside the bounds [{self.b0}, {self.b1}]")
                s = min(max(s, self.b0), self.b1 - l)
            self.W.append((n, group_of[w.lane], s, l))
        if not self.W:
            raise ValueError("the start schedule has no windows")
        self.pen = SERVICE_PENALTY_MIN * self.pax            # penalty of one uncovered slot [pax * min]
        self.recompute()

    def _slots(self, hours):
        l = hours * 60.0 / self.bin_min
        if abs(l - round(l)) > 1e-9:
            raise ValueError(f"a length of {hours} h is not a whole number of {self.bin_min:g}-minute slots")
        return int(round(l))

    def _start_slot(self, t):
        if isinstance(t, (int, np.integer)):
            return int(t)
        td = pd.Timedelta(f"{t}:00") if isinstance(t, str) and t.count(":") == 1 else pd.Timedelta(t)
        s = (td - self.tod[0]) / (self.tod[1] - self.tod[0])
        if abs(s - round(s)) > 1e-9:
            raise ValueError(f"same_windows: {t} is not the start of a slot")
        return int(round(s))

    def recompute(self):
        """All the quantities derived from the windows W."""
        self.open = np.zeros((self.N, len(self.mu), self.T), dtype=int)   # open windows per (day, group, slot)
        self.count = Counter()                                            # windows per (day, length)
        self.at = Counter()                                               # windows per (day, group, start, length)
        for n, g, s, l in self.W:
            self.open[n, g, s:s + l] += 1
            self.count[n, l] += 1
            self.at[n, g, s, l] += 1
        self.tot = self.open.sum(axis=1)                                  # open lanes per (day, slot)
        self.cap = np.einsum("g,ngt->nt", self.mu, self.open)             # capacity per (day, slot) [pax]
        self.E = np.array([self._wait(n, self.cap[n]) for n in range(self.N)])
        self.gap = np.array([self._gaps(n, self.tot[n]) for n in range(self.N)])

    # -- energy
    def _wait(self, n, cap):
        """Total fluid waiting time of day n [pax * min] with capacity `cap`."""
        w = fluid_wait(self.a[n], cap, self.bin_min, REFINE, self.drain_rate)
        return 0.0 if np.isnan(w) else float(w * self.a[n].sum())

    def _gaps(self, n, tot_row):
        """Required slots of day n with no lane open."""
        return int((self.req[n] & (tot_row == 0)).sum())

    @property
    def mean_wait(self):
        """Mean fluid wait [min], without penalty."""
        return float(self.E.sum() / self.pax)

    @property
    def score(self):
        """Energy [min]: mean wait plus the penalty of the uncovered service slots."""
        return float((self.E.sum() + self.pen * self.gap.sum()) / self.pax)

    # -- constraints
    def violations(self):
        """Constraints violated by the current windows (service excluded: it is in the energy). [] = feasible."""
        out = []
        over = self.open > self.size[None, :, None]
        if over.any():
            n, g, t = np.argwhere(over)[0]
            out.append(f"lanes: group {g} has {self.open[n, g, t]} windows open on {self.days[n]:%Y-%m-%d}, slot {t}")
        for n, g, s, l in self.W:
            if not self.b0 <= s <= self.b1 - l:
                out.append(f"bounds: window ({self.days[n]:%Y-%m-%d}, start {s}, {l} slots) outside [{self.b0}, {self.b1}]")
        for (n, l), c in self.count.items():
            if l in self.per_day and c > self.per_day[l]:
                out.append(f"length_per_day: {c} windows of {l} slots on {self.days[n]:%Y-%m-%d} > {self.per_day[l]}")
        for l, cap in self.total.items():
            c = sum(v for (n, ll), v in self.count.items() if ll == l)
            if c > cap:
                out.append(f"length_total: {c} windows of {l} slots > {cap}")
        for l, s in self.common:
            for g in range(len(self.mu)):
                per_day = [self.at[n, g, s, l] for n in range(self.N)]
                if len(set(per_day)) > 1:
                    out.append(f"same_windows: ({l} slots, start {s}), group {g}: {per_day} windows on the days")
        return out

    def _feasible(self, move, open_new):
        """Lanes, budgets and common windows after `move` (open_new: open windows of the days it changes)."""
        if any((o > self.size[:, None]).any() for o in open_new.values()):
            return False
        d_count, d_at = Counter(), Counter()
        for k in move.old:
            n, g, s, l = self.W[k]
            d_count[n, l] -= 1
            d_at[n, g, s, l] -= 1
        for n, g, s, l in move.new:
            d_count[n, l] += 1
            d_at[n, g, s, l] += 1
        for (n, l), d in d_count.items():
            if d > 0 and l in self.per_day and self.count[n, l] + d > self.per_day[l]:
                return False
        for l in {l for (_, l), d in d_count.items() if d}:
            week = sum(d for (_, ll), d in d_count.items() if ll == l)
            if week > 0 and l in self.total and sum(v for (_, ll), v in self.count.items() if ll == l) + week > self.total[l]:
                return False
        for (n, g, s, l), d in d_at.items():
            if d and (l, s) in self.common:
                if len({self.at[m, g, s, l] + d_at[m, g, s, l] for m in range(self.N)}) > 1:
                    return False
        return True

    # -- moves
    def _random_start(self, rng, l):
        return int(rng.integers(self.b0, self.b1 - l + 1))

    def _kinds(self, scope):
        """Moves that can apply to the current schedule."""
        kinds = ["shift", "jump"]
        if scope == "week" and self.N > 1 and any(len(self._days_with_room(l)) > 1 for l in self._lengths()):
            kinds.append("transfer")
        if scope == "week" and any(self._week_slack(l) > 0 and self._days_with_room(l) for l in self._lengths()):
            kinds.append("add")
        if self.common and any(self.at[0, g, s, l] for l, s in self.common for g in range(len(self.mu))):
            kinds.append("common")
        return kinds

    def _lengths(self):
        return sorted({l for _, _, _, l in self.W} | set(self.total) | set(self.per_day))

    def _days_with_room(self, l):
        """Days that can take one more window of length l (length_per_day)."""
        if l not in self.per_day:
            return list(range(self.N))
        return [n for n in range(self.N) if self.count[n, l] < self.per_day[l]]

    def _week_slack(self, l):
        """Windows of length l that can still be added over the horizon (0 if length_total does not give l)."""
        if l not in self.total:
            return 0
        return self.total[l] - sum(v for (_, ll), v in self.count.items() if ll == l)

    def propose(self, rng, scope):
        """A random move that satisfies all the constraints, or None."""
        kinds = self._kinds(scope)
        w = np.array([MOVE_WEIGHTS[k] for k in kinds])
        free = [k for k, (n, g, s, l) in enumerate(self.W) if (l, s) not in self.common]
        for _ in range(MAX_TRIES):
            kind = kinds[int(rng.choice(len(kinds), p=w / w.sum()))]
            if kind in ("shift", "jump", "transfer"):
                if not free:
                    continue
                k = free[int(rng.integers(len(free)))]
                n, g, s, l = self.W[k]
                n2 = n
                if kind == "shift":
                    s2 = s + int(rng.choice([-1, 1])) * int(rng.integers(1, MAX_STEP + 1))
                else:
                    s2 = self._random_start(rng, l)
                    if kind == "transfer":
                        room = [m for m in self._days_with_room(l) if m != n]
                        if not room:
                            continue
                        n2 = room[int(rng.integers(len(room)))]
                move = _Move(kind, [k], [(n2, g, s2, l)])
            elif kind == "add":
                l = int(rng.choice([l for l in self._lengths() if self._week_slack(l) > 0 and self._days_with_room(l)]))
                room = self._days_with_room(l)
                n, g = room[int(rng.integers(len(room)))], int(rng.integers(len(self.mu)))
                move = _Move(kind, [], [(n, g, self._random_start(rng, l), l)])
            else:                                                       # common: the same window on every day
                keys = [(g, s, l) for l, s in self.common for g in range(len(self.mu)) if self.at[0, g, s, l]]
                g, s, l = keys[int(rng.integers(len(keys)))]
                s2 = (s + int(rng.choice([-1, 1])) * int(rng.integers(1, MAX_STEP + 1))
                      if rng.random() < 0.5 else self._random_start(rng, l))
                old = [next(k for k, w_ in enumerate(self.W) if w_ == (n, g, s, l)) for n in range(self.N)]
                move = _Move(kind, old, [(n, g, s2, l) for n in range(self.N)])

            # the new starts must be inside the bounds; outside "common", never on a start of same_windows
            if any(not self.b0 <= s2 <= self.b1 - l2 for _, _, s2, l2 in move.new):
                continue
            if kind != "common" and any((l2, s2) in self.common for _, _, s2, l2 in move.new):
                continue
            if all(self.W[k] == nw for k, nw in zip(move.old, move.new)) and move.old:
                continue
            return move
        return None

    def evaluate(self, move):
        """(energy change [min], cache for apply), or None if the move breaks a constraint or uncovers the service."""
        days = {self.W[k][0] for k in move.old} | {n for n, _, _, _ in move.new}
        open_new = {n: self.open[n].copy() for n in days}
        for k in move.old:
            n, g, s, l = self.W[k]
            open_new[n][g, s:s + l] -= 1
        for n, g, s, l in move.new:
            open_new[n][g, s:s + l] += 1
        if not self._feasible(move, open_new):
            return None
        tot = {n: o.sum(axis=0) for n, o in open_new.items()}
        gaps = {n: self._gaps(n, t) for n, t in tot.items()}
        if sum(gaps.values()) > sum(self.gap[n] for n in days):          # the move must not uncover service slots
            return None
        cap = {n: self.mu @ o for n, o in open_new.items()}
        wait = {n: self._wait(n, c) for n, c in cap.items()}
        dE = sum(wait[n] - self.E[n] + self.pen * (gaps[n] - self.gap[n]) for n in days) / self.pax
        return dE, (open_new, tot, gaps, cap, wait)

    def apply(self, move, cache):
        open_new, tot, gaps, cap, wait = cache
        for k in move.old:
            n, g, s, l = self.W[k]
            self.count[n, l] -= 1
            self.at[n, g, s, l] -= 1
        for n, g, s, l in move.new:
            self.count[n, l] += 1
            self.at[n, g, s, l] += 1
        for k, nw in zip(move.old, move.new):
            self.W[k] = nw
        if move.kind == "add":
            self.W.append(move.new[0])
        for n in open_new:
            self.open[n], self.tot[n], self.gap[n], self.cap[n], self.E[n] = open_new[n], tot[n], gaps[n], cap[n], wait[n]


# ----------------------------------------------------------------------------- annealing
def simulated_annealing(start: ScheduleResult, arrivals, *, time_limit: float = 10.0, drain_rate: Optional[float] = None,
                        length_per_day: Optional[dict] = None, length_total: Optional[dict] = None,
                        service_hours=None, same_windows=None, scope: str = "week", seed: int = 0,
                        verbose: bool = True):
    """
    Simulated annealing on the fluid waiting time. Returns (ScheduleResult, trace).

    start           ScheduleResult to start from (coverage MILP, pipeline, queue MILP, a previous annealing)
    arrivals        DataFrame days x slots (security_class.arrivals_by_day), on the grid of `start`
    time_limit      seconds of the whole search, calibration included
    drain_rate      pax per hour after the last closure, as in the fluid evaluation and in the simulator
    length_per_day, length_total, service_hours, same_windows: as in the MILPs (see the module docstring)
    scope           "week": windows can change day and be added within the budgets; "day": every day keeps the windows
                    it has, which are only moved within the day
    seed            random seed

    trace: one row per iteration (0 = start): iter, time_s, T, move (kind proposed; None if no move was found),
    accepted, E_cand (energy of the candidate; NaN if the move breaks a constraint), E_cur, E_best (energy [min]).
    """
    if scope not in ("week", "day"):
        raise ValueError("scope must be 'week' or 'day'")
    t_start = time.perf_counter()
    plan = _Plan(start, arrivals, drain_rate, length_per_day, length_total, service_hours, same_windows)
    start_violations = plan.violations()
    for msg in start_violations:
        warnings.warn(f"start schedule: {msg}")
    rng = np.random.default_rng(seed)
    E0, wait0 = plan.score, plan.mean_wait

    T0 = _calibrate(plan, rng, scope)
    T_end = T0 * T_END_RATIO
    if verbose:
        print(f"SA ({scope}): {len(plan.W)} windows, {time_limit:g} s, T0={T0:.4g} -> {T_end:.4g} min, "
              f"start {E0:.4f} min (wait {wait0:.4f}, uncovered service slots {plan.gap.sum()})")

    E, E_best, best_W = E0, E0, list(plan.W)
    rows = [dict(iter=0, time_s=time.perf_counter() - t_start, T=T0, move=None, accepted=True,
                 E_cand=E0, E_cur=E0, E_best=E0)]
    it, n_acc, next_print = 0, 0, 0.2
    while True:
        elapsed = time.perf_counter() - t_start
        progress = elapsed / time_limit
        if progress >= 1.0:
            break
        it += 1
        Tk = T0 * T_END_RATIO ** progress
        rec = dict(iter=it, time_s=elapsed, T=Tk, move=None, accepted=False, E_cand=np.nan)
        mv = plan.propose(rng, scope)
        ev = plan.evaluate(mv) if mv is not None else None
        if mv is not None:
            rec["move"] = mv.kind
        if ev is not None:                                              # feasible move: Metropolis
            dE, cache = ev
            rec["E_cand"] = E + dE
            if dE <= 0 or rng.random() < np.exp(-dE / Tk):
                plan.apply(mv, cache)
                E = plan.score
                rec["accepted"] = True
                n_acc += 1
                if E < E_best - 1e-12:
                    E_best, best_W = E, list(plan.W)
        rec.update(E_cur=E, E_best=E_best)
        rows.append(rec)
        if verbose and progress >= next_print:
            print(f"  {elapsed:5.1f} s, iter {it}: T={Tk:.3g}  current {E:.4f}  best {E_best:.4f}  accepted {n_acc / it:.1%}")
            next_print += 0.2

    plan.W = best_W                                                      # back to the best schedule
    plan.recompute()
    errors = [v for v in plan.violations() if not start_violations]
    if errors:                                                            # cannot happen: every move is checked
        raise RuntimeError("the annealing produced an infeasible schedule: " + "; ".join(errors))
    res = _to_result(plan, arrivals)
    res.info.setdefault("status", "feasible")                           # a heuristic: no optimality proof, no gap
    res.info.setdefault("gap", np.nan)
    res.info.update(solve_seconds=time.perf_counter() - t_start, wait_start=wait0, n_iter=it, n_accepted=n_acc,
                    scope=scope, T0=T0)
    if verbose:
        print(f"SA done: {it} iterations, mean wait {wait0:.4f} -> {res.info['wait_mean']:.4f} min, "
              f"uncovered service slots {res.info['service_gaps']}")
    return res, pd.DataFrame(rows)


def _calibrate(plan: _Plan, rng, scope):
    """T0 such that a worsening move of median size is accepted with probability P0."""
    worse = []
    for _ in range(N_CALIBRATION):
        mv = plan.propose(rng, scope)
        ev = plan.evaluate(mv) if mv is not None else None
        if ev is not None and ev[0] > 1e-9:
            worse.append(ev[0])
    return float(np.median(worse)) / -np.log(P0) if worse else 1.0


# ----------------------------------------------------------------------------- result
def _to_result(plan: _Plan, arrivals) -> ScheduleResult:
    """Windows -> lanes (first fit, per group) -> ScheduleResult, evaluated with the fluid queue."""
    windows = []
    for n, day in enumerate(plan.days):
        for g, labs in enumerate(plan.labels_of):
            wins = sorted((s, l) for d, gg, s, l in plan.W if d == n and gg == g)
            for lab, ws in first_fit(wins, labs).items():
                windows += [(day, lab, s, l) for s, l in ws]
    res = build_result("annealing", arrivals, plan.rates, windows, plan.lengths, days=plan.days)
    total = sum(plan._wait(n, res.df_curves[day]["processing"].to_numpy(float)) for n, day in enumerate(plan.days))
    open_any = np.array([(res.df_curves[day]["servers"].map(len) > 0).to_numpy() for day in plan.days])
    res.info.update(wait_mean=float(total / plan.pax), service_gaps=int((plan.req & ~open_any).sum()))
    return res


# ----------------------------------------------------------------------------- plot
def plot_annealing_trace(trace: pd.DataFrame, window: Optional[int] = None, title: Optional[str] = None):
    """Energy of the current and of the best schedule, temperature (log, right axis), rolling acceptance rate."""
    import matplotlib.pyplot as plt
    window = window or max(10, len(trace) // 50)
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(8, 5), gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(trace["iter"], trace["E_cur"], color="tab:blue", lw=0.6, alpha=0.7, label="current")
    a1.plot(trace["iter"], trace["E_best"], color="tab:red", lw=1.5, label="best")
    a1.set_ylabel("energy (min)")
    a1b = a1.twinx()
    a1b.plot(trace["iter"], trace["T"], color="gray", lw=1, ls="--", label="temperature")
    a1b.set_yscale("log")
    a1b.set_ylabel("T (min)", color="gray")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a1b.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper right", handlelength=1.2, borderpad=0.4, labelspacing=0.3)
    acc = trace["accepted"].astype(float).rolling(window, min_periods=1).mean()
    a2.plot(trace["iter"], acc, color="tab:green", lw=1)
    a2.set_ylim(0, 1)
    a2.set_ylabel(f"accept. rate\n(rolling {window})")
    a2.set_xlabel("iteration")
    a1.set_title(title or f"energy {trace['E_cur'].iloc[0]:.2f} -> best {trace['E_best'].iloc[-1]:.2f} min", fontsize=10)
    fig.tight_layout()
    plt.show()