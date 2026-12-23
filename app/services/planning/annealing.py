"""
Simulated annealing on a schedule of either planning model, evaluated with the simulator.

    res_sa, trace = simulated_annealing(model, res_cov, flight_demand, drain_rate=100, time_limit=60)
    plot_annealing_trace(trace)

What it does
    Starts from a result of the same model (any method) and changes its columns (windows in sizing, shifts in rostering) to
    reduce the mean simulated waiting time of the horizon, for `time_limit` seconds. Returns the best schedule found
    (ScheduleResult, method "annealing") and the trace of the search.

State
    The counts x[n, c] of the model (planning.models): the same decisions as the MILPs. The open lanes of a day follow from
    its counts with model.lanes: sizing, the windows of every group; rostering, in every slot the lanes that give the
    largest capacity with the staff on duty (as in every rostering result).

Evaluation
    The waiting time of a schedule is that of the fast simulator (ScenarioSet) on n_scenarios scenarios drawn once with
    sim_seed: the same arrivals and service times for every schedule (common random numbers), so the energy is
    deterministic. Queues do not carry over from one day to the next, so a move simulates only the days it changes. Use for
    the final evaluation a seed different from sim_seed: on the scenarios of the search the result looks a little better.

Constraints (those of the model; every move is checked before it is simulated)
    budgets of hours (day, week), minimum number of full-time shifts, lanes of each group (sizing), consistency across days
    (the columns of C move only with the move "common", on all the days at once, and the other moves never touch them),
    service hours (a move may not uncover a service slot; if the start leaves some uncovered, each costs
    SERVICE_PENALTY_MIN of mean wait in the energy, so the search covers them first). Rules on start times, lengths, breaks
    and part-time shifts hold by construction: a move only turns a column into another column of the model.

Moves (one at a time, among those that apply). They use what the simulation of the current schedule says: the mean queue at
the end of every slot and the idle capacity of every slot (capacity of the open lanes minus the pax who start service)
    shift     a column moves by 1..MAX_STEP slots (same shape: same group and length, or same shift type)
    relocate  a column that holds idle capacity moves, within its day, to cover a slot drawn in proportion to the queue
    transfer  the same, to another day, drawn in proportion to its queue                                   scope="week"
    reshape   a column becomes a column of another shape (another length; full-time <-> part-time; another break),
              covering a slot drawn in proportion to the queue                                             scope="week"
    split     at the same hours, one column becomes r columns of a shape r times shorter (e.g. a full-time shift
              becomes two part-time shifts, an 8 h window two 4 h windows), on slots drawn in proportion to the
              queue; or the opposite (merge: r columns of a day become one longer column)               scope="week"
    add       a new column on a slot drawn in proportion to the queue, when the budgets allow it          scope="week"
    common    a column of C moves on all the days at once, by a shift or to the queue of the week
    Columns to move are drawn in proportion to the idle capacity they hold (plus a little, so every column can move),
    leaving out those that keep a service slot open (they often hold idle capacity, but cannot move). In
    rostering a move takes up to `team` = min sigma_g staff of the same shift together: one staff member alone often
    does not change the open lanes when a lane needs several.

Cooling
    Metropolis acceptance. The temperature decreases geometrically with the elapsed time, from T0 to T0 * T_END_RATIO at
    time_limit; T0 is calibrated so that a worsening move of typical size is accepted with probability P0. Every
    RESTART_EVERY of the time limit, if the current schedule is worse than the best found, the search starts again from
    the best: with large moves (rostering) the walk at high temperature can drift far and not come back.
"""
import time
import warnings
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from app.services.results import ScheduleResult
from app.services.simulator.fast_simulator import ScenarioSet, flights_by_day

# ----------------------------------------------------------------------------- settings of the search (not inputs)
MAX_STEP = 4                    # largest shift [slots]
MOVE_WEIGHTS = dict(shift=0.30, relocate=0.30, transfer=0.12, reshape=0.08, split=0.08, add=0.12, common=0.15)
IDLE_FLOOR = 0.05               # share of the mean idle capacity given to every column, so that every column can move
P0 = 0.3                        # acceptance probability of a typical worsening move at T0
T_END_RATIO = 1e-3              # final temperature / T0
N_CALIBRATION = 100             # moves simulated to calibrate T0
SERVICE_PENALTY_MIN = 1000.0    # energy of one uncovered service slot [min of mean wait]
MAX_TRIES = 30                  # attempts to draw a feasible move before giving up the iteration
RESTART_EVERY = 0.2             # share of the time limit after which the search goes back to the best schedule found


class _Plan:
    """Counts of the columns, what follows from them (lanes, hours, simulation of every day), constraints and moves."""

    def __init__(self, model, start: ScheduleResult, flight_demand, drain_rate, n_scenarios, sim_seed):
        self.model = model
        inst = self.inst = model.inst
        self.N, self.T, self.C = inst.N, inst.T, model.C
        self.counts = model.counts_of(start).copy()
        self.K = np.array([g.K for g in inst.groups])
        self.team = 1 if model.kind == "sizing" else min(g.sigma for g in inst.groups)
        self.min_units = self.team                                       # units (windows or staff) that open one lane

        # columns of every shape, and those that cover each slot
        self.shapes = np.unique(model.shape)
        self.cols_of_shape = {h: np.flatnonzero(model.shape == h) for h in self.shapes}
        self.by_start = {(int(model.shape[c]), int(model.start[c])): c for c in range(self.C)}
        self.covering = {(h, t): [c for c in cols if model.cover[c, t]]
                         for h, cols in self.cols_of_shape.items() for t in range(self.T)}
        if model.kind == "sizing":                                       # a window keeps its group when it changes shape
            self.family = {h: [k for k in self.shapes if model.group[self.cols_of_shape[k][0]] ==
                               model.group[self.cols_of_shape[h][0]] and k != h] for h in self.shapes}
        else:
            self.family = {h: [k for k in self.shapes if k != h] for h in self.shapes}
        # split: shapes of the family whose hours divide those of a shape, {h: [(shorter shape, ratio r)]}
        hours_of = {h: float(model.hours[self.cols_of_shape[h][0]]) for h in self.shapes}
        self.split_into = {h: [(k, int(round(hours_of[h] / hours_of[k]))) for k in self.family[h]
                               if hours_of[h] / hours_of[k] > 1.5 and abs(hours_of[h] / hours_of[k] -
                                                                         round(hours_of[h] / hours_of[k])) < 1e-9]
                           for h in self.shapes}

        # simulator: the scenarios are drawn once
        fb = flights_by_day(flight_demand)
        missing = [d for d in inst.days if d not in fb]
        if missing:
            raise ValueError(f"no flights on {[d.date() for d in missing]}")
        self.sc = ScenarioSet({d: fb[d] for d in inst.days}, inst.labels, inst.server_registry, drain_rate,
                              n_scenarios, sim_seed)
        self.sc_day = np.array([self.sc.days.index(d) for d in inst.days])
        self.lane_pos = {lab: i for i, lab in enumerate(self.sc.labels)}
        self.slot_min = np.asarray(inst.tod / pd.Timedelta(minutes=1), dtype=float)   # start of every slot [min]
        self.pax = float(self.sc.n_pax.sum())                            # simulated pax of the horizon, per scenario
        self.pen = SERVICE_PENALTY_MIN * self.pax                         # penalty of one uncovered slot [pax * min]
        self.n_sim = 0
        self.recompute()

    def recompute(self):
        """Everything that follows from the counts, the simulation of every day included."""
        self.u = np.stack([self.model.lanes(self.counts[n]) for n in range(self.N)])
        self.gap = self.model.gaps(self.u)
        self.ev = self._simulate({n: (self.counts[n], self.u[n]) for n in range(self.N)})

    # -- evaluation
    def _simulate(self, days: dict) -> dict:
        """{day n: (counts, u)} -> {day n: dict(wait, queue, idle, units)}, all the days in one call of the simulator."""
        per_lane = []
        for n, (counts, u) in days.items():
            lanes = [[] for _ in self.sc.labels]
            for lab, ws in self.model.lane_windows(counts, u).items():
                lanes[self.lane_pos[lab]] += [(self.slot_min[s], self.slot_min[s] + l * self.inst.slot_minutes)
                                              for s, l in ws]
            per_lane.append(lanes)
        day_of = self.sc_day[list(days)]
        waits = self.sc.waits(*self.sc.windows(per_lane), day_of)
        self.n_sim += len(days)
        bin_of = lambda x: np.clip(((x - self.slot_min[0]) // self.inst.slot_minutes).astype(int), 0, self.T).ravel()
        mu = np.array([g.mu for g in self.inst.groups])
        out = {}
        for (n, (counts, u)), d, w in zip(days.items(), day_of, waits):
            arr = self.sc.arrivals[d, :, :w.shape[1]]
            S = w.shape[0]
            arrived = np.bincount(bin_of(arr), minlength=self.T + 1)[:self.T] / S
            started = np.bincount(bin_of(arr + w), minlength=self.T + 1)[:self.T] / S   # the drain after midnight: dropped
            out[n] = dict(wait=float(w.sum() / S) if np.isfinite(w).all() else np.inf,
                          queue=np.cumsum(arrived - started),                         # mean queue at the end of each slot
                          idle=np.maximum(mu @ u - started, 0.0),                     # unused capacity of each slot
                          units=np.asarray(counts) @ self.model.cover)                # windows open / staff at work
        return out

    @property
    def mean_wait(self):
        """Mean simulated wait [min], without penalty."""
        return float(sum(e["wait"] for e in self.ev.values()) / self.pax)

    @property
    def score(self):
        """Energy [min]: mean wait plus the penalty of the uncovered service slots."""
        return float((sum(e["wait"] for e in self.ev.values()) + self.pen * self.gap.sum()) / self.pax)

    # -- what the moves use
    def _hours_slack(self):
        """(slack of the week, slack of each day) of the budgets [h]; inf without budget."""
        day = self.counts @ self.model.hours
        week = np.inf if self.model.hours_week is None else self.model.hours_week - day.sum()
        days = np.full(self.N, np.inf) if self.model.hours_day is None else self.model.hours_day - day
        return week, days

    def _free(self):
        """(day, column) with a positive count and not in the consistency set C."""
        n, c = np.nonzero(self.counts)
        keep = ~self.model.consistent[c]
        return list(zip(n[keep], c[keep]))

    def _pinned(self, n, c) -> bool:
        """True if moving `team` units of column c away from day n would leave a service slot with no open lane."""
        k = min(self.team, int(self.counts[n, c]))
        slots = self.model.cover[c] & self.inst.service[n]
        return bool(slots.any() and (self.ev[n]["units"][slots] - k < self.min_units).any())

    def _pick(self, rng, items):
        """
        One of the (day, column) items, drawn in proportion to its count times the idle capacity it holds. Items pinned by the
        service hours are left out (when any other is available): they often hold idle capacity, but cannot move.
        """
        movable = [(n, c) for n, c in items if not self._pinned(n, c)]
        items = movable or items
        w = []
        for n, c in items:
            cov = self.model.cover[c]
            idle = float((self.ev[n]["idle"][cov] / np.maximum(self.ev[n]["units"][cov], 1)).sum())
            w.append(idle)
        w = np.array(w)
        w = (w + IDLE_FLOOR * max(w.mean(), 1e-9)) * np.array([self.counts[n, c] for n, c in items])
        return items[int(rng.choice(len(items), p=w / w.sum()))]

    def _queue_slot(self, rng, queue):
        """A slot drawn in proportion to the queue; None if there is no queue."""
        q = np.maximum(queue, 0.0)
        return int(rng.choice(self.T, p=q / q.sum())) if q.sum() > 1e-9 else None

    def _covering(self, rng, shape, t):
        """A column of `shape` that covers slot t (not in C); None if there is none."""
        cols = [c for c in self.covering[(shape, t)] if not self.model.consistent[c]]
        return cols[int(rng.integers(len(cols)))] if cols else None

    def _day_weights(self, days):
        w = np.array([max(self.ev[n]["queue"].sum(), 0.0) for n in days]) + 1e-9
        return w / w.sum()

    def _kinds(self, scope):
        free = bool(self._free())
        kinds = ["shift", "relocate"] if free else []
        if scope == "week":
            if free and self.N > 1:
                kinds.append("transfer")
            if free and any(self.family[h] for h in self.shapes):
                kinds.append("reshape")
            if free and any(self.split_into[h] for h in self.shapes):
                kinds.append("split")
            week, days = self._hours_slack()
            if min(week, days.max()) >= self.model.hours.min() * self.team - 1e-9:
                kinds.append("add")
        if (self.counts[0, self.model.consistent] > 0).any():
            kinds.append("common")
        return kinds

    # -- moves
    def propose(self, rng, scope):
        """A move: (kind, {(day, column): change of the count}), or None."""
        kinds = self._kinds(scope)
        if not kinds:
            return None
        p = np.array([MOVE_WEIGHTS[k] for k in kinds])
        model = self.model
        for _ in range(MAX_TRIES):
            kind = kinds[int(rng.choice(len(kinds), p=p / p.sum()))]
            delta = defaultdict(int)
            if kind in ("shift", "relocate", "transfer", "reshape"):
                items = self._free()
                if kind == "shift":                                     # uniform among the columns that can move
                    items = [(n, c) for n, c in items if not self._pinned(n, c)] or items
                    n, c = items[int(rng.integers(len(items)))]
                else:
                    n, c = self._pick(rng, items)
                k = min(self.team, int(self.counts[n, c]))
                h, n2 = int(model.shape[c]), n
                if kind == "shift":
                    c2 = self.by_start.get((h, int(model.start[c]) + int(rng.choice([-1, 1])) * int(rng.integers(1, MAX_STEP + 1))))
                    if c2 is not None and model.consistent[c2]:
                        c2 = None
                else:
                    if kind == "transfer":
                        others = [m for m in range(self.N) if m != n]
                        n2 = others[int(rng.choice(len(others), p=self._day_weights(others)))]
                    if kind == "reshape":
                        h = self.family[h][int(rng.integers(len(self.family[h])))]
                    t = self._queue_slot(rng, self.ev[n2]["queue"])
                    c2 = None if t is None else self._covering(rng, h, t)
                if c2 is None or (n2, c2) == (n, c):
                    continue
                delta[n, c] -= k
                delta[n2, c2] += k
            elif kind == "split":
                items = self._free()
                n, c = self._pick(rng, items)
                h = int(model.shape[c])
                pairs = [(k, r, "split") for k, r in self.split_into[h]] + \
                        [(k, r, "merge") for k in self.shapes for kk, r in self.split_into[k] if kk == h]
                if not pairs:
                    continue
                k_shape, r, how = pairs[int(rng.integers(len(pairs)))]
                if how == "split":                                     # one column -> r shorter columns
                    delta[n, c] -= 1
                    for _ in range(r):
                        t = self._queue_slot(rng, self.ev[n]["queue"])
                        c2 = None if t is None else self._covering(rng, k_shape, t)
                        if c2 is None:
                            break
                        delta[n, c2] += 1
                    if sum(v for (m, cc), v in delta.items() if cc != c) < r:
                        continue
                else:                                                   # c and r - 1 more of its shape -> one longer
                    pool = [cc for cc in self.cols_of_shape[h] if not model.consistent[cc]
                            for _ in range(int(self.counts[n, cc]) - (cc == c))]
                    if len(pool) < r - 1:
                        continue
                    t = self._queue_slot(rng, self.ev[n]["queue"])
                    c2 = None if t is None else self._covering(rng, k_shape, t)
                    if c2 is None:
                        continue
                    delta[n, c] -= 1
                    for i in rng.choice(len(pool), size=r - 1, replace=False):
                        delta[n, pool[i]] -= 1
                    delta[n, c2] += 1
            elif kind == "add":
                week, days = self._hours_slack()
                ok = [m for m in range(self.N) if days[m] > 0]
                n = ok[int(rng.choice(len(ok), p=self._day_weights(ok)))]
                h = self.shapes[int(rng.integers(len(self.shapes)))]
                t = self._queue_slot(rng, self.ev[n]["queue"])
                c2 = None if t is None else self._covering(rng, h, t)
                if c2 is None:
                    continue
                delta[n, c2] += self.team
            else:                                                       # common: the same move on every day
                cols = np.flatnonzero(model.consistent & (self.counts[0] > 0))
                c = int(cols[int(rng.integers(len(cols)))])
                h = int(model.shape[c])
                if rng.random() < 0.5:
                    c2 = self.by_start.get((h, int(model.start[c]) + int(rng.choice([-1, 1])) * int(rng.integers(1, MAX_STEP + 1))))
                else:
                    t = self._queue_slot(rng, sum(e["queue"] for e in self.ev.values()))
                    c2 = None if t is None or not self.covering[(h, t)] else \
                        self.covering[(h, t)][int(rng.integers(len(self.covering[(h, t)])))]
                if c2 is None or c2 == c:
                    continue
                for m in range(self.N):
                    delta[m, c] -= 1
                    delta[m, c2] += 1
            return kind, dict(delta)
        return None

    def evaluate(self, delta):
        """(energy change [min], cache for apply), or None if the move breaks a constraint or uncovers the service."""
        model = self.model
        days = sorted({n for n, _ in delta})
        counts = {n: self.counts[n].copy() for n in days}
        for (n, c), d in delta.items():
            counts[n][c] += d
        if any((counts[n] < 0).any() for n in days):
            return None
        # budgets of hours and minimum number of full-time shifts (a move may not create or worsen a violation)
        new_hours = {n: float(counts[n] @ model.hours) for n in days}
        old_hours = {n: float(self.counts[n] @ model.hours) for n in days}
        if model.hours_day is not None and any(new_hours[n] > model.hours_day + 1e-9 and new_hours[n] > old_hours[n] + 1e-9
                                               for n in days):
            return None
        change = sum(new_hours.values()) - sum(old_hours.values())
        if model.hours_week is not None and change > 1e-9 and \
                float((self.counts @ model.hours).sum()) + change > model.hours_week + 1e-9:
            return None
        if model.min_full_time:
            old_full = int(self.counts[:, model.full].sum())
            new_full = old_full + sum(int(counts[n][model.full].sum() - self.counts[n][model.full].sum()) for n in days)
            if new_full < model.min_full_time and new_full < old_full:
                return None
        # consistency: the columns of C keep the same count on every day
        touched = {c for _, c in delta if model.consistent[c]}
        if touched:
            full_counts = self.counts.copy()
            for n in days:
                full_counts[n] = counts[n]
            if any(len(set(full_counts[:, c])) > 1 for c in touched):
                return None
        # lanes and service
        u = {n: model.lanes(counts[n]) for n in days}
        if any((u[n] > self.K[:, None]).any() for n in days):
            return None
        gaps = {n: int((self.inst.service[n] & (u[n].sum(axis=0) == 0)).sum()) for n in days}
        if sum(gaps.values()) > sum(self.gap[n] for n in days):              # the move must not uncover service slots
            return None
        ev = self._simulate({n: (counts[n], u[n]) for n in days})
        dE = sum(ev[n]["wait"] - self.ev[n]["wait"] + self.pen * (gaps[n] - self.gap[n]) for n in days) / self.pax
        return dE, (counts, u, gaps, ev)

    def apply(self, cache):
        counts, u, gaps, ev = cache
        for n in counts:
            self.counts[n], self.u[n], self.gap[n], self.ev[n] = counts[n], u[n], gaps[n], ev[n]


# ----------------------------------------------------------------------------- annealing
def simulated_annealing(model, start: ScheduleResult, flight_demand, *, drain_rate: float, time_limit: float = 60.0,
                        n_scenarios: int = 20, sim_seed: int = 1000, scope: str = "week", seed: int = 0,
                        verbose: bool = True):
    """
    Simulated annealing on the simulated waiting time. Returns (ScheduleResult, trace).

    model           the planning model (SizingModel or RosteringModel) of `start`: its constraints are kept
    start           result of the same model to start from (coverage, queue, a previous annealing; for sizing, also an
                    older result whose windows are windows of the model)
    flight_demand, drain_rate: as in schedule_metrics.simulate. drain_rate is required: without a drain the pax left at
                    the last closure are never served and the wait is not defined
    time_limit      seconds of the whole search, calibration included
    n_scenarios, sim_seed: scenarios of the simulator used by the search (common random numbers)
    scope           "week": columns can change day, change shape and be added within the budgets; "day": every day
                    keeps its columns, which only move within the day
    seed            random seed of the search (several runs with different seeds and sim_seed give the spread of the method)

    info of the result: status "feasible", solve_seconds, wait_mean (mean simulated wait of the search), wait_start,
    service_gaps, n_iter, n_accepted, n_restarts, n_day_simulations, n_scenarios, sim_seed, scope, seed, T0.
    trace: one row per iteration (0 = start): iter, time_s, T, move (kind proposed; None if no move was found),
    accepted, E_cand (energy of the candidate; NaN if not simulated), E_cur, E_best (energy [min]).
    """
    if scope not in ("week", "day"):
        raise ValueError("scope must be 'week' or 'day'")
    if drain_rate is None:
        raise ValueError("drain_rate is required (pax per hour after the last closure)")
    t_start = time.perf_counter()
    plan = _Plan(model, start, flight_demand, drain_rate, n_scenarios, sim_seed)
    start_violations = model.violations(plan.counts)
    for msg in start_violations:
        warnings.warn(f"start schedule: {msg}")
    rng = np.random.default_rng(seed)
    E0, wait0 = plan.score, plan.mean_wait

    T0 = _calibrate(plan, rng, scope)
    if verbose:
        print(f"SA ({model.kind}, {scope}): {int(plan.counts.sum())} columns, {n_scenarios} scenarios, {time_limit:g} s, "
              f"T0={T0:.4g} min, start {E0:.3f} min (wait {wait0:.3f}, uncovered service slots {plan.gap.sum()})")

    E, E_best, best = E0, E0, plan.counts.copy()
    rows = [dict(iter=0, time_s=time.perf_counter() - t_start, T=T0, move=None, accepted=True, E_cand=E0, E_cur=E0,
                 E_best=E0)]
    it, n_acc, n_restarts, next_print = 0, 0, 0, RESTART_EVERY
    while (progress := (time.perf_counter() - t_start) / time_limit) < 1.0:
        it += 1
        Tk = T0 * T_END_RATIO ** progress
        mv = plan.propose(rng, scope)
        ev = plan.evaluate(mv[1]) if mv is not None else None
        rec = dict(iter=it, time_s=progress * time_limit, T=Tk, move=mv[0] if mv else None, accepted=False, E_cand=np.nan)
        if ev is not None:                                              # feasible move: Metropolis
            dE, cache = ev
            rec["E_cand"] = E + dE
            if dE <= 0 or rng.random() < np.exp(-dE / Tk):
                plan.apply(cache)
                E = plan.score
                rec["accepted"] = True
                n_acc += 1
                if E < E_best - 1e-12:
                    E_best, best = E, plan.counts.copy()
        rec.update(E_cur=E, E_best=E_best)
        rows.append(rec)
        if progress >= next_print:                                      # every fifth of the time: back to the best
            if verbose:
                print(f"  {progress * time_limit:5.1f} s, iter {it}: T={Tk:.3g}  current {E:.3f}  best {E_best:.3f}  "
                      f"accepted {n_acc / it:.1%}")
            if E > E_best + 1e-12:
                plan.counts = best.copy()
                plan.recompute()
                E = plan.score
                n_restarts += 1
            next_print += RESTART_EVERY

    plan.counts = best                                                  # back to the best schedule
    plan.recompute()
    errors = model.violations(plan.counts) if not start_violations else []
    if errors:                                                          # cannot happen: every move is checked
        raise RuntimeError("the annealing produced an infeasible schedule: " + "; ".join(errors))
    info = dict(status="feasible", gap=np.nan, solve_seconds=time.perf_counter() - t_start, wait_mean=plan.mean_wait,
                wait_start=wait0, service_gaps=int(plan.gap.sum()), n_iter=it, n_accepted=n_acc,
                n_restarts=n_restarts, n_day_simulations=plan.n_sim, n_scenarios=n_scenarios, sim_seed=sim_seed,
                scope=scope, seed=seed, T0=T0)
    res = model.result("annealing", plan.counts, info)
    if verbose:
        print(f"SA done: {it} iterations, mean simulated wait {wait0:.3f} -> {plan.mean_wait:.3f} min "
              f"({n_scenarios} scenarios, seed {sim_seed}), uncovered service slots {info['service_gaps']}")
    return res, pd.DataFrame(rows)


def _calibrate(plan: _Plan, rng, scope):
    """T0 such that a worsening move of median size is accepted with probability P0."""
    worse = []
    for _ in range(N_CALIBRATION):
        mv = plan.propose(rng, scope)
        ev = plan.evaluate(mv[1]) if mv is not None else None
        if ev is not None and ev[0] > 1e-9:
            worse.append(ev[0])
    return float(np.median(worse)) / -np.log(P0) if worse else 1.0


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
