"""
Simulated annealing on a weekly lane schedule, evaluated with the simulator.

    res_sa, trace = simulated_annealing(res_cov, arrivals, flight_demand, server_registry, drain_rate=drain_rate,
                                        time_limit=60, length_per_day=length_per_day, length_total=length_total,
                                        service_hours=service_hours, same_windows=same_windows)
    plot_annealing_trace(trace)

What it does
    Starts from a ScheduleResult of any method and moves its windows to reduce the mean simulated waiting time of the
    horizon, for `time_limit` seconds. Returns the best schedule found (ScheduleResult) and the trace of the search.

Evaluation
    The waiting time of a schedule is that of the fast simulator (fast_simulator.ScenarioSet) on n_scenarios scenarios,
    drawn once with sim_seed: the same arrivals and service times for every schedule (common random numbers), so the
    energy is deterministic and two schedules differ only because of their windows. Queues do not carry over from one day
    to the next, so a move simulates only the days it changes. Use for the final evaluation a seed different from sim_seed:
    on the scenarios of the search the result looks a little better than it is.

State
    The schedule is a list of windows (day, lane group, start slot, length in slots), as the variables y of the MILPs.
    Lanes with the same rate and the same service-time distribution are interchangeable, so a window belongs to a group
    and is given to a lane with first fit (results.first_fit) whenever the schedule is simulated, and at the end. The
    start schedule is simulated after first fit too, so its energy can differ a little from simulate(start), whose
    windows may sit on other lanes (the lanes are identical, but the choice of the lane depends on their windows).

Constraints (the same as in the MILPs; every move is checked against all of them before it is simulated)
    lanes            in every slot, the open windows of a group are at most the lanes of the group
    bounds           windows lie between the first slot with arrivals or service (over all the days) and midnight
    length_per_day   {length [h]: max windows of that length on each day}
    length_total     {length [h]: max windows of that length over the horizon}
    same_windows     [(length [h], "HH:MM"), ...]: for each of these windows, every group opens the same number of them
                     on every day. Entries that do not fit in the bounds are ignored, as in the MILP.
    service_hours    ("HH:MM", "HH:MM"): at least one lane open in every slot of the interval. A move may not uncover a
                     required slot; if the start schedule leaves some uncovered, each costs SERVICE_PENALTY_MIN of mean
                     wait in the energy, so the search covers them first.
    Violations of the start schedule are reported as warnings; the search never creates one.

Moves (one at a time, among those that apply). They use what the simulation of the current schedule says: the mean queue
at the end of every slot and the idle capacity of every slot (capacity of the open lanes minus the pax who start service)
    shift     a window moves by 1..MAX_STEP slots within its day: fine tuning
    relocate  a window that holds idle capacity moves, within its day, to cover a slot drawn in proportion to the queue
    transfer  the same, to another day with room in its daily budget, drawn in proportion to its queue    scope="week"
    add       a new window on a slot drawn in proportion to the queue, when the budgets allow it          scope="week"
    common    a window of same_windows moves on all the days at once, by a shift or to the queue of the week
    Windows to move are drawn in proportion to the idle capacity they hold (plus a little, so every window can move).
    The windows of same_windows move only with "common", and the other moves never land on a start of same_windows.

Cooling
    Metropolis acceptance. The temperature decreases geometrically with the elapsed time, from T0 to T0 * T_END_RATIO at
    time_limit; T0 is calibrated so that a worsening move of typical size is accepted with probability P0.
"""
import dataclasses
import time
import warnings
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd

from app.services.results import ScheduleResult, build_result, first_fit, service_slots
from app.services.simulator.fast_simulator import ScenarioSet, flights_by_day, law_key

# ----------------------------------------------------------------------------- settings of the search (not inputs)
MAX_STEP = 4                    # largest shift [slots]
MOVE_WEIGHTS = dict(shift=0.35, relocate=0.35, transfer=0.15, add=0.15, common=0.15)   # relative, among those that apply
IDLE_FLOOR = 0.05               # share of the mean idle capacity given to every window, so that every window can move
P0 = 0.3                        # acceptance probability of a typical worsening move at T0
T_END_RATIO = 1e-3              # final temperature / T0
N_CALIBRATION = 100             # moves simulated to calibrate T0
SERVICE_PENALTY_MIN = 1000.0    # energy of one uncovered service slot [min of mean wait]
MAX_TRIES = 30                  # attempts to draw a feasible move before giving up the iteration

@dataclasses.dataclass
class _Move:
    kind: str
    old: list        # indices in W of the windows that move (empty for "add")
    new: list        # their new (day, group, start, length), in the same order; one tuple for "add"

@dataclasses.dataclass
class _DayEval:
    """What the simulation of one day gives: total wait and the profiles the moves use."""
    wait: float          # total waiting time, mean over the scenarios [pax * min]
    queue: np.ndarray    # (T,) mean queue at the end of every slot [pax]
    idle: np.ndarray     # (T,) capacity of the open lanes minus the pax who start service, mean, >= 0 [pax]

# ----------------------------------------------------------------------------- state
class _Plan:
    """Windows of the horizon, the quantities derived from them, the constraints, the simulator and the moves."""

    def __init__(self, start: ScheduleResult, arrivals, flight_demand, server_registry, drain_rate, n_scenarios, sim_seed,
                 length_per_day, length_total, service_hours, same_windows):
        # grid
        self.days = list(start.days)
        self.tod = pd.TimedeltaIndex(arrivals.columns)
        self.bin_min = float((self.tod[1] - self.tod[0]) / pd.Timedelta(minutes=1))
        if abs(self.bin_min - start.bin_minutes) > 1e-9 or len(self.tod) != len(start.df_curves[self.days[0]]):
            raise ValueError("arrivals and the start result are not on the same slot grid")
        self.N, self.T = len(self.days), len(self.tod)
        self.slot_min = np.asarray(self.tod / pd.Timedelta(minutes=1), dtype=float)       # start of every slot [min]
        a = np.array([arrivals.loc[d].to_numpy(float) for d in self.days])

        # lane groups: same rate and same service-time distribution, lanes in priority order
        params_of = {str(p["label"]): p for p in server_registry.values()}
        self.rates, self.lengths = dict(start.rates), start.lengths
        groups = {}
        for lab, mu in self.rates.items():
            groups.setdefault((round(float(mu), 9), law_key(params_of[lab])), []).append(lab)
        self.mu = np.array([k[0] for k in groups])                       # rate of each group [pax per slot]
        self.labels_of = list(groups.values())
        self.size = np.array([len(v) for v in self.labels_of])
        group_of = {lab: g for g, labs in enumerate(self.labels_of) for lab in labs}

        # service and bounds (as the MILP: from the first slot with arrivals or service, to midnight)
        self.req = np.zeros((self.N, self.T), dtype=bool)
        for n, slots in enumerate(service_slots(service_hours, self.days, self.tod).values()):
            self.req[n, slots] = True
        first = int(np.flatnonzero(a.sum(axis=0) > 0)[0])
        if self.req.any():
            first = min(first, int(np.flatnonzero(self.req.any(axis=0))[0]))
        self.b0, self.b1 = first, self.T

        # budgets and common windows, in slots
        self.per_day = {self._slots(h): int(v) for h, v in (length_per_day or {}).items()}
        self.total = {self._slots(h): int(v) for h, v in (length_total or {}).items()}
        common = {(self._slots(h), self._start_slot(t)) for h, t in (same_windows or [])}
        self.common = frozenset((l, s) for l, s in common if self.b0 <= s <= self.b1 - l)

        # simulator: the scenarios are drawn once
        fb = flights_by_day(flight_demand)
        missing = [d for d in self.days if d not in fb]
        if missing:
            raise ValueError(f"no flights on {[d.date() for d in missing]}")
        self.sc = ScenarioSet({d: fb[d] for d in self.days}, list(self.rates), server_registry, drain_rate,
                              n_scenarios, sim_seed)
        self.sc_day = np.array([self.sc.days.index(d) for d in self.days])
        self.lane_pos = {lab: i for i, lab in enumerate(self.sc.labels)}
        self.pax = float(self.sc.n_pax.sum())                              # simulated pax of the horizon, per scenario
        self.pen = SERVICE_PENALTY_MIN * self.pax                           # penalty of one uncovered slot [pax * min]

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
        self.n_sim = 0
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
        """All the quantities derived from the windows W, the simulation of every day included."""
        self.open = np.zeros((self.N, len(self.mu), self.T), dtype=int)   # open windows per (day, group, slot)
        self.count = Counter()                                            # windows per (day, length)
        self.at = Counter()                                               # windows per (day, group, start, length)
        for n, g, s, l in self.W:
            self.open[n, g, s:s + l] += 1
            self.count[n, l] += 1
            self.at[n, g, s, l] += 1
        self.gap = np.array([self._gaps(n, self.open[n].sum(axis=0)) for n in range(self.N)])
        self.ev = self._simulate({n: [w for w in self.W if w[0] == n] for n in range(self.N)})

    # -- evaluation
    def _simulate(self, windows_of: dict) -> dict:
        """{day n: its windows} -> {day n: _DayEval}, all the days in one call of the simulator."""
        days = list(windows_of)
        per_lane = []
        for n in days:
            lanes = [[] for _ in self.sc.labels]
            for g, labs in enumerate(self.labels_of):
                wins = [(s, l) for _, gg, s, l in windows_of[n] if gg == g]
                for lab, ws in first_fit(wins, labs).items():
                    lanes[self.lane_pos[lab]] += [(self.slot_min[s], self.slot_min[s] + l * self.bin_min) for s, l in ws]
            per_lane.append(lanes)
        day_of = self.sc_day[days]
        waits = self.sc.waits(*self.sc.windows(per_lane), day_of)
        self.n_sim += len(days)
        bin_of = lambda x: np.clip(((x - self.slot_min[0]) // self.bin_min).astype(int), 0, self.T).ravel()
        out = {}
        for n, d, w in zip(days, day_of, waits):
            arr = self.sc.arrivals[d, :, :w.shape[1]]
            S = w.shape[0]
            arrived = np.bincount(bin_of(arr), minlength=self.T + 1)[:self.T] / S
            started = np.bincount(bin_of(arr + w), minlength=self.T + 1)[:self.T] / S   # the drain after midnight: dropped
            cap = np.zeros(self.T)
            for _, g, s, l in windows_of[n]:
                cap[s:s + l] += self.mu[g]
            out[n] = _DayEval(wait=float(w.sum() / S) if np.isfinite(w).all() else np.inf,
                              queue=np.cumsum(arrived - started), idle=np.maximum(cap - started, 0.0))
        return out

    def _gaps(self, n, tot_row):
        """Required slots of day n with no lane open."""
        return int((self.req[n] & (tot_row == 0)).sum())

    @property
    def mean_wait(self):
        """Mean simulated wait [min], without penalty."""
        return float(sum(e.wait for e in self.ev.values()) / self.pax)

    @property
    def score(self):
        """Energy [min]: mean wait plus the penalty of the uncovered service slots."""
        return float((sum(e.wait for e in self.ev.values()) + self.pen * self.gap.sum()) / self.pax)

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
            c = self._used(l)
            if c > cap:
                out.append(f"length_total: {c} windows of {l} slots > {cap}")
        for l, s in self.common:
            for g in range(len(self.mu)):
                per_day = [self.at[n, g, s, l] for n in range(self.N)]
                if len(set(per_day)) > 1:
                    out.append(f"same_windows: ({l} slots, start {s}), group {g}: {per_day} windows on the days")
        return out

    def _used(self, l):
        """Windows of length l over the horizon."""
        return sum(v for (_, ll), v in self.count.items() if ll == l)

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
            if week > 0 and l in self.total and self._used(l) + week > self.total[l]:
                return False
        for (n, g, s, l), d in d_at.items():
            if d and (l, s) in self.common:
                if len({self.at[m, g, s, l] + d_at[m, g, s, l] for m in range(self.N)}) > 1:
                    return False
        return True

    # -- what the moves use
    def _days_with_room(self, l):
        """Days that can take one more window of length l (length_per_day)."""
        if l not in self.per_day:
            return list(range(self.N))
        return [n for n in range(self.N) if self.count[n, l] < self.per_day[l]]

    def _week_slack(self, l):
        """Windows of length l that can still be added over the horizon (0 if length_total does not give l)."""
        return self.total[l] - self._used(l) if l in self.total else 0

    def _idle_of(self, k):
        """Idle capacity held by window k [pax]: its share of the idle capacity of the slots it covers."""
        n, g, s, l = self.W[k]
        cap = self.mu @ self.open[n, :, s:s + l]
        return float((self.ev[n].idle[s:s + l] * self.mu[g] / np.maximum(cap, 1e-9)).sum())

    def _pick_window(self, rng, ks):
        """One of the windows ks, drawn in proportion to the idle capacity it holds (plus IDLE_FLOOR of the mean)."""
        idle = np.array([self._idle_of(k) for k in ks])
        w = idle + IDLE_FLOOR * max(idle.mean(), 1e-9)
        return ks[int(rng.choice(len(ks), p=w / w.sum()))]

    def _queue_start(self, rng, queue, l):
        """Start of a window of length l covering a slot drawn in proportion to `queue`; None if there is no queue."""
        q = np.where(np.arange(self.T) >= self.b0, np.maximum(queue, 0.0), 0.0)
        if q.sum() <= 1e-9:
            return None
        t = int(rng.choice(self.T, p=q / q.sum()))
        return int(min(max(t - int(rng.integers(l)), self.b0), self.b1 - l))

    def _kinds(self, scope):
        """Moves that can apply to the current schedule."""
        free = any((l, s) not in self.common for _, _, s, l in self.W)
        kinds = ["shift", "relocate"] if free else []
        if scope == "week" and free and self.N > 1 and any(len(self._days_with_room(l)) > 1 for l in self._lengths()):
            kinds.append("transfer")
        if scope == "week" and any(self._week_slack(l) > 0 and self._days_with_room(l) for l in self._lengths()):
            kinds.append("add")
        if any(self.at[0, g, s, l] for l, s in self.common for g in range(len(self.mu))):
            kinds.append("common")
        return kinds

    def _lengths(self):
        return sorted({l for _, _, _, l in self.W} | set(self.total) | set(self.per_day))

    # -- moves
    def propose(self, rng, scope):
        """A random move that satisfies the bounds and does not touch same_windows outside "common", or None."""
        kinds = self._kinds(scope)
        if not kinds:
            return None
        p = np.array([MOVE_WEIGHTS[k] for k in kinds])
        free = [k for k, (n, g, s, l) in enumerate(self.W) if (l, s) not in self.common]
        for _ in range(MAX_TRIES):
            kind = kinds[int(rng.choice(len(kinds), p=p / p.sum()))]
            if kind == "shift":
                k = free[int(rng.integers(len(free)))]
                n, g, s, l = self.W[k]
                move = _Move(kind, [k], [(n, g, s + int(rng.choice([-1, 1])) * int(rng.integers(1, MAX_STEP + 1)), l)])
            elif kind == "relocate":
                k = self._pick_window(rng, free)
                n, g, s, l = self.W[k]
                s2 = self._queue_start(rng, self.ev[n].queue, l)
                if s2 is None:
                    continue
                move = _Move(kind, [k], [(n, g, s2, l)])
            elif kind == "transfer":
                k = self._pick_window(rng, free)
                n, g, s, l = self.W[k]
                room = [m for m in self._days_with_room(l) if m != n]
                if not room:
                    continue
                n2 = room[int(rng.choice(len(room), p=self._day_weights(room)))]
                s2 = self._queue_start(rng, self.ev[n2].queue, l)
                if s2 is None:
                    continue
                move = _Move(kind, [k], [(n2, g, s2, l)])
            elif kind == "add":
                l = int(rng.choice([l for l in self._lengths() if self._week_slack(l) > 0 and self._days_with_room(l)]))
                room = self._days_with_room(l)
                n = room[int(rng.choice(len(room), p=self._day_weights(room)))]
                s2 = self._queue_start(rng, self.ev[n].queue, l)
                if s2 is None:
                    continue
                move = _Move(kind, [], [(n, int(rng.integers(len(self.mu))), s2, l)])
            else:                                                       # common: the same window on every day
                keys = [(g, s, l) for l, s in self.common for g in range(len(self.mu)) if self.at[0, g, s, l]]
                g, s, l = keys[int(rng.integers(len(keys)))]
                s2 = (s + int(rng.choice([-1, 1])) * int(rng.integers(1, MAX_STEP + 1)) if rng.random() < 0.5
                      else self._queue_start(rng, sum(e.queue for e in self.ev.values()), l))
                if s2 is None:
                    continue
                old = [next(k for k, w in enumerate(self.W) if w == (n, g, s, l)) for n in range(self.N)]
                move = _Move(kind, old, [(n, g, s2, l) for n in range(self.N)])

            if any(not self.b0 <= s2 <= self.b1 - l2 for _, _, s2, l2 in move.new):
                continue
            if kind != "common" and any((l2, s2) in self.common for _, _, s2, l2 in move.new):
                continue
            if move.old and all(self.W[k] == nw for k, nw in zip(move.old, move.new)):
                continue
            return move
        return None

    def _day_weights(self, days):
        """Probabilities of the days, in proportion to their queue (area), uniform if no queue."""
        w = np.array([max(self.ev[n].queue.sum(), 0.0) for n in days]) + 1e-9
        return w / w.sum()

    def evaluate(self, move):
        """(energy change [min], cache for apply), or None if the move breaks a constraint or uncovers the service."""
        days = sorted({self.W[k][0] for k in move.old} | {n for n, _, _, _ in move.new})
        open_new = {n: self.open[n].copy() for n in days}
        for k in move.old:
            n, g, s, l = self.W[k]
            open_new[n][g, s:s + l] -= 1
        for n, g, s, l in move.new:
            open_new[n][g, s:s + l] += 1
        if not self._feasible(move, open_new):
            return None
        gaps = {n: self._gaps(n, open_new[n].sum(axis=0)) for n in days}
        if sum(gaps.values()) > sum(self.gap[n] for n in days):          # the move must not uncover service slots
            return None
        moved = set(move.old)
        windows_of = {n: [w for k, w in enumerate(self.W) if w[0] == n and k not in moved] + [w for w in move.new if w[0] == n]
                      for n in days}
        ev = self._simulate(windows_of)
        dE = sum(ev[n].wait - self.ev[n].wait + self.pen * (gaps[n] - self.gap[n]) for n in days) / self.pax
        return dE, (open_new, gaps, ev)

    def apply(self, move, cache):
        open_new, gaps, ev = cache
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
            self.open[n], self.gap[n], self.ev[n] = open_new[n], gaps[n], ev[n]


# ----------------------------------------------------------------------------- annealing
def simulated_annealing(start: ScheduleResult, arrivals, flight_demand, server_registry, *, drain_rate: float,
                        time_limit: float = 60.0, n_scenarios: int = 20, sim_seed: int = 1000,
                        length_per_day: Optional[dict] = None, length_total: Optional[dict] = None,
                        service_hours=None, same_windows=None, scope: str = "week", seed: int = 0,
                        verbose: bool = True):
    """
    Simulated annealing on the simulated waiting time. Returns (ScheduleResult, trace).

    start           ScheduleResult to start from (coverage MILP, queue MILP, a previous annealing, ...)
    arrivals        DataFrame days x slots on the grid of `start` (expected arrivals: grid, bounds, result)
    flight_demand, server_registry, drain_rate: as in schedule_metrics.simulate. drain_rate is required: without a drain
                    the pax left at the last closure are never served and the wait is not defined
    time_limit      seconds of the whole search, calibration included
    n_scenarios, sim_seed: scenarios of the simulator used by the search (common random numbers, see the module docstring)
    length_per_day, length_total, service_hours, same_windows: as in the MILPs (see the module docstring)
    scope           "week": windows can change day and be added within the budgets; "day": every day keeps the windows
                    it has, which only move within the day
    seed            random seed of the search

    trace: one row per iteration (0 = start): iter, time_s, T, move (kind proposed; None if no move was found),
    accepted, E_cand (energy of the candidate; NaN if not simulated), E_cur, E_best (energy [min]).
    """
    if scope not in ("week", "day"):
        raise ValueError("scope must be 'week' or 'day'")
    if drain_rate is None:
        raise ValueError("drain_rate is required (pax per hour after the last closure)")
    t_start = time.perf_counter()
    plan = _Plan(start, arrivals, flight_demand, server_registry, drain_rate, n_scenarios, sim_seed,
                 length_per_day, length_total, service_hours, same_windows)
    start_violations = plan.violations()
    for msg in start_violations:
        warnings.warn(f"start schedule: {msg}")
    rng = np.random.default_rng(seed)
    E0, wait0 = plan.score, plan.mean_wait

    T0 = _calibrate(plan, rng, scope)
    if verbose:
        print(f"SA ({scope}): {len(plan.W)} windows, {n_scenarios} scenarios, {time_limit:g} s, T0={T0:.4g} min, "
              f"start {E0:.3f} min (wait {wait0:.3f}, uncovered service slots {plan.gap.sum()})")

    E, E_best, best_W = E0, E0, list(plan.W)
    rows = [dict(iter=0, time_s=time.perf_counter() - t_start, T=T0, move=None, accepted=True, E_cand=E0, E_cur=E0,
                 E_best=E0)]
    it, n_acc, next_print = 0, 0, 0.2
    while (progress := (time.perf_counter() - t_start) / time_limit) < 1.0:
        it += 1
        Tk = T0 * T_END_RATIO ** progress
        mv = plan.propose(rng, scope)
        ev = plan.evaluate(mv) if mv is not None else None
        rec = dict(iter=it, time_s=progress * time_limit, T=Tk, move=mv.kind if mv else None, accepted=False,
                   E_cand=np.nan)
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
            print(f"  {progress * time_limit:5.1f} s, iter {it}: T={Tk:.3g}  current {E:.3f}  best {E_best:.3f}  "
                  f"accepted {n_acc / it:.1%}")
            next_print += 0.2

    plan.W = best_W                                                      # back to the best schedule
    plan.recompute()
    errors = plan.violations() if not start_violations else []
    if errors:                                                            # cannot happen: every move is checked
        raise RuntimeError("the annealing produced an infeasible schedule: " + "; ".join(errors))
    res = _to_result(plan, arrivals)
    res.info.update(status="feasible", gap=np.nan, solve_seconds=time.perf_counter() - t_start,
                    wait_start=wait0, n_iter=it, n_accepted=n_acc, n_day_simulations=plan.n_sim,
                    n_scenarios=n_scenarios, sim_seed=sim_seed, scope=scope, T0=T0)
    if verbose:
        print(f"SA done: {it} iterations, mean simulated wait {wait0:.3f} -> {res.info['wait_mean']:.3f} min "
              f"({n_scenarios} scenarios, seed {sim_seed}), uncovered service slots {res.info['service_gaps']}")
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


def _to_result(plan: _Plan, arrivals) -> ScheduleResult:
    """Windows -> lanes (first fit, per group) -> ScheduleResult, with the simulated mean wait of the search."""
    windows = []
    for n, day in enumerate(plan.days):
        for g, labs in enumerate(plan.labels_of):
            wins = sorted((s, l) for d, gg, s, l in plan.W if d == n and gg == g)
            for lab, ws in first_fit(wins, labs).items():
                windows += [(day, lab, s, l) for s, l in ws]
    res = build_result("annealing", arrivals, plan.rates, windows, plan.lengths, days=plan.days)
    res.info.update(wait_mean=plan.mean_wait, service_gaps=int(plan.gap.sum()))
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