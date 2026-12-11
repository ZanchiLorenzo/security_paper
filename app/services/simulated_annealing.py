"""
Simulated annealing on a weekly schedule (e.g. the one of the DP-MILP-DP pipeline), evaluated with the fluid queue.

    res_sa, trace = simulated_annealing(res_dp, arrivals, drain_rate=drain_rate, length_per_day=length_per_day)
    plot_annealing_trace(trace)

Starts from a ScheduleResult (results.py) of any method and returns one: lanes, rates, fixed lane and allowed lengths are
those of the start result. info: status, solve_seconds, gap (nan), wait_mean (fluid mean wait of the best schedule [min]),
wait_start (the same for the start schedule), n_iter, n_accepted, scope.

bounds: (start slot, end slot); None = from the first slot with arrivals to the end of the day, as the MILP

State and energy
    A schedule is a list of windows (day, rate group, start slot, length in slots), as the variables y of the MILP: lanes with
    the same rate are interchangeable, so a window belongs to a rate group and is assigned to a lane at the end (first fit).
    Feasibility is that of the MILP: in every slot, the windows open of a group are at most the lanes of the group (constraint (1)).
    Energy = total fluid waiting time of all passengers [pax * min] (fluid_approx.fluid_wait with the drain rate, as the fluid
    evaluation), reported as the mean wait [min] = total / pax. Queues do not carry over from one day to the next, so the
    energy is a sum over the days: a move changes the energy of one day (or two, if it changes day), only those are recomputed.

Moves (one window at a time; the number of windows of each length never changes, so the weekly budget is respected)
    shift     move the window by +-1..max_step slots, inside its day
    jump      move the window to a random start, inside its day            (prob. p_jump: escape local minima)
    transfer  move the window to a random start of another day             (prob. p_transfer, scope="week" only)
    length_per_day (daily budget) is respected by the transfers. The fixed lane (start.fixed_label) never moves.

Service hours (service_hours, as in the MILP): at least one lane open in every required slot. A move that leaves more required
slots uncovered than before is not proposed; every uncovered slot costs a penalty in the energy (1000 min of mean wait), so a
start schedule that does not cover the service (e.g. the pipeline) is repaired first, if the windows it has are enough.
info["service_gaps"] = required slots still uncovered at the end (0 = the service is covered).

scope
    "week"  the windows can change day: SA acts on the whole horizon. It corrects what the pipeline decides before knowing the
            queue: how many windows each day gets (the allocation MILP maximises coverage, not waiting time).
    "day"   no transfers: the number of windows of each day is the one of the start schedule, SA only places them better.
"""
import dataclasses
import time
from typing import Optional

import numpy as np
import pandas as pd

from app.services.fluid_approx import fluid_wait
from app.services.results import ScheduleResult, build_result, first_fit, service_slots


# ----------------------------------------------------------------------------- state of the annealing
class _Plan:
    """Windows of the whole horizon, capacity and energy of every day, with the moves that change them."""

    def __init__(self, start: ScheduleResult, arrivals, drain_rate, length_per_day, bounds, refine, service_hours=None):
        self.days = start.days
        self.tod = pd.TimedeltaIndex(arrivals.columns)
        self.step = self.tod[1] - self.tod[0]
        self.bin_min = float(self.step / pd.Timedelta(minutes=1))
        if abs(self.bin_min - start.bin_minutes) > 1e-9 or len(self.tod) != len(start.df_curves[self.days[0]]):
            raise ValueError("arrivals and the start result are not on the same slot grid")
        self.N, self.T = len(self.days), len(self.tod)
        self.a = np.array([arrivals.loc[d].to_numpy(float) for d in self.days])
        self.pax = float(self.a.sum())
        self.rates = dict(start.rates)
        self.lengths = start.lengths
        self.drain_rate, self.refine = drain_rate, refine
        self.fixed_label = start.fixed_label
        self.length_per_day = {round(float(h), 6): int(v) for h, v in (length_per_day or {}).items()}

        # service hours: required slots of every day (at least one lane open), on the day grid
        req = service_slots(service_hours, self.days, self.tod)
        self.req = np.zeros((self.N, self.T), dtype=bool)
        for n, day in enumerate(self.days):
            self.req[n, req[day]] = True
        if bounds is None:                                  # as the MILP: from the first slot with arrivals or service to midnight
            first = int(np.flatnonzero(self.a.sum(axis=0) > 0)[0])
            if self.req.any():
                first = min(first, int(np.flatnonzero(self.req.any(axis=0))[0]))
            bounds = (first, self.T)
        self.b0, self.b1 = max(0, int(bounds[0])), min(self.T, int(bounds[1]))

        # lanes of the same rate = one group; the fixed lane is out of the groups
        free = [lab for lab in self.rates if lab != self.fixed_label]
        groups = {}
        for lab in free:
            groups.setdefault(round(self.rates[lab], 9), []).append(lab)
        self.mu = [mu for mu in groups]
        self.labels_of = [groups[mu] for mu in groups]
        self.size = np.array([len(v) for v in self.labels_of])
        group_of = {lab: g for g, labs in enumerate(self.labels_of) for lab in labs}

        # windows [day, group, start slot, length slots], and the fixed lane as given, from the windows table
        day_pos = {d: n for n, d in enumerate(self.days)}
        wins, self.fixed_windows = [], {n: [] for n in range(self.N)}
        self.fixed_cap = np.zeros((self.N, self.T))
        for w in start.windows.itertuples(index=False):
            n, s0, l = day_pos[w.day], int(w.start_slot), int(w.length_slots)
            if w.fixed:
                self.fixed_windows[n].append((s0, l))
                self.fixed_cap[n, s0:s0 + l] += self.rates[w.lane]
                continue
            if l > self.b1 - self.b0:
                raise ValueError(f"day {w.day}, lane {w.lane!r}: window of {l} slots does not fit in the allowed slots [{self.b0}, {self.b1}]")
            s0 = min(max(s0, self.b0), self.b1 - l)           # a window of the start schedule outside the bounds is moved inside
            wins.append((n, group_of[w.lane], s0, l))

        if not wins:
            raise ValueError("no movable windows")
        self.W = np.array(wins, dtype=int)
        self.K = len(self.W)

        # open lanes per (day, group, slot), capacity and energy of each day, windows per (day, length)
        self.open = np.zeros((self.N, len(self.mu), self.T), dtype=int)
        self.count = {}
        for n, g, s, l in self.W:
            self.open[n, g, s:s + l] += 1
            self.count[n, l] = self.count.get((n, l), 0) + 1
        self.cap = np.array([self._capacity(n) for n in range(self.N)])
        self.E = np.array([self._total(n, self.cap[n]) for n in range(self.N)])
        # lanes open per (day, slot), the fixed lane included, and required slots left uncovered per day
        self.tot = (self.fixed_cap > 0).astype(int) + self.open.sum(axis=1)
        self.gap = np.array([self._gaps(n, self.tot[n]) for n in range(self.N)])
        self.pen = 1000.0 * max(self.pax, 1.0)              # penalty of an uncovered slot [pax * min] = 1000 min of mean wait
        for n in range(self.N):
            if (self.open[n] > self.size[:, None]).any():
                raise ValueError(f"day {self.days[n]}: the start schedule opens more lanes than the registry has")

    # -- capacity and energy
    def _capacity(self, n):
        return self.fixed_cap[n] + sum(mu * self.open[n, g] for g, mu in enumerate(self.mu))

    def _total(self, n, cap):
        """Total waiting time of day n [pax * min] with capacity `cap`."""
        w = fluid_wait(self.a[n], cap, self.bin_min, self.refine, self.drain_rate)
        return 0.0 if np.isnan(w) else float(w * self.a[n].sum())

    def _gaps(self, n, tot_row):
        """Required slots of day n with no lane open, given the open lanes per slot."""
        return int((self.req[n] & (tot_row == 0)).sum())

    def snapshot(self):
        return (self.W.copy(), self.open.copy(), self.cap.copy(), self.E.copy(), dict(self.count), self.tot.copy(),
                self.gap.copy())

    def restore(self, snap):
        self.W, self.open, self.cap, self.E = snap[0].copy(), snap[1].copy(), snap[2].copy(), snap[3].copy()
        self.count, self.tot, self.gap = dict(snap[4]), snap[5].copy(), snap[6].copy()

    @property
    def mean_wait(self):
        """Mean fluid wait [min] (no penalty)."""
        return float(self.E.sum() / self.pax)

    @property
    def score(self):
        """Energy [min]: mean wait plus the penalty of the uncovered service slots."""
        return float((self.E.sum() + self.pen * self.gap.sum()) / self.pax)

    # -- moves
    def propose(self, rng, scope, p_jump, p_transfer, max_step):
        """-> (window k, new day, new start, kind) or None. The proposal is feasible (lanes, daily budget, bounds)."""
        pt = p_transfer if scope == "week" and self.N > 1 else 0.0
        for _ in range(30):
            k = int(rng.integers(self.K))
            n, g, s, l = (int(x) for x in self.W[k])
            hi = self.b1 - l
            u = rng.random()
            n2, kind = n, "shift"
            if u < pt:                                              # transfer to another day
                kind = "transfer"
                n2 = int((n + rng.integers(1, self.N)) % self.N)
                s1 = int(rng.integers(self.b0, hi + 1))
            elif u < pt + p_jump:                                   # jump inside the day
                kind = "jump"
                s1 = int(rng.integers(self.b0, hi + 1))
            else:                                                   # shift
                s1 = s + int(rng.choice([-1, 1])) * int(rng.integers(1, max_step + 1))
            if (n2, s1) == (n, s) or s1 < self.b0 or s1 > hi:
                continue
            row = self.open[n2, g].copy()
            if n2 == n:
                row[s:s + l] -= 1                                   # the window leaves its old place first
            else:
                limit = self.length_per_day.get(round(l * self.bin_min / 60.0, 6))
                if limit is not None and self.count.get((n2, l), 0) >= limit:
                    continue
            if not (row[s1:s1 + l] < self.size[g]).all():
                continue
            if self.req.any():                                      # the move must not uncover service slots
                tot = {n: self.tot[n].copy()}
                tot[n][s:s + l] -= 1
                if n2 != n:
                    tot[n2] = self.tot[n2].copy()
                tot[n2][s1:s1 + l] += 1
                if sum(self._gaps(d, t) for d, t in tot.items()) > sum(self.gap[d] for d in tot):
                    continue
            return k, n2, s1, kind
        return None

    def evaluate(self, move):
        """Change of the energy [min] of the move (mean wait + service penalty), and what is needed to apply it."""
        k, n2, s1, _ = move
        n, g, s, l = (int(x) for x in self.W[k])
        mu = self.mu[g]
        cap, tot = {n: self.cap[n].copy()}, {n: self.tot[n].copy()}
        cap[n][s:s + l] -= mu
        tot[n][s:s + l] -= 1
        if n2 != n:
            cap[n2], tot[n2] = self.cap[n2].copy(), self.tot[n2].copy()
        cap[n2][s1:s1 + l] += mu
        tot[n2][s1:s1 + l] += 1
        total = {d: self._total(d, c) for d, c in cap.items()}
        gaps = {d: self._gaps(d, t) for d, t in tot.items()}
        dE = sum(total[d] - self.E[d] + self.pen * (gaps[d] - self.gap[d]) for d in cap) / self.pax
        return dE, cap, total, tot, gaps

    def apply(self, move, cap, total, tot, gaps):
        k, n2, s1, _ = move
        n, g, s, l = (int(x) for x in self.W[k])
        self.open[n, g, s:s + l] -= 1
        self.open[n2, g, s1:s1 + l] += 1
        self.count[n, l] -= 1
        self.count[n2, l] = self.count.get((n2, l), 0) + 1
        for d in cap:
            self.cap[d], self.E[d], self.tot[d], self.gap[d] = cap[d], total[d], tot[d], gaps[d]
        self.W[k] = (n2, g, s1, l)


# annealing
def simulated_annealing(start: ScheduleResult, arrivals, drain_rate: Optional[float] = None,
                        length_per_day: Optional[dict] = None, scope: str = "week",
                        n_iter: Optional[int] = 20000, n_restarts: int = 1, time_limit: Optional[float] = None, T0: Optional[float] = None, cooling_ratio: float = 1e-3,
                        p0: float = 0.3, max_step: int = 6, p_jump: float = 0.2, p_transfer: float = 0.2,
                        bounds: Optional[tuple] = None, refine: int = 15, seed: int = 0, verbose: bool = True,
                        service_hours=None):
    """
    Simulated annealing on the fluid waiting time of the whole horizon. Returns (ScheduleResult, trace).

    start         ScheduleResult to start from (pipeline, MILP or a previous annealing)
    arrivals      DataFrame days x slots (security_class.arrivals_by_day), the grid of `start`
    drain_rate    pax per hour after the last closure, as in the fluid evaluation and the simulator (None: the lanes of the
                  last open slot keep working, see fluid_approx)
    length_per_day {length [h]: max windows of that length per day}: respected when a window changes day (None = no limit)
    scope         "week": windows can change day; "day": windows only move inside their day (see the module docstring)
    n_iter        iterations of each run; geometric cooling from T0 to T0 * cooling_ratio. None = no cap (needs time_limit)
    time_limit    seconds for the whole annealing (all the restarts, calibration included), None = no limit. Each run gets
                  time_limit / n_restarts; the cooling follows the elapsed time (the temperature reaches T_end when the time of
                  the run is over), so a run that is stopped by the clock has still cooled down. A run ends when the time or
                  n_iter is over, whichever comes first (n_iter=None: only the time)
    n_restarts    independent runs from the start schedule (different seeds); the best schedule is returned. The landscape has
                  local minima (a window has to cross a crowded stretch), so a few restarts are more reliable than one long run
    T0            initial temperature [min of mean wait]; None = a worsening move of typical size (median over 200 random
                  moves) is accepted with probability p0
    max_step      largest shift in slots; p_jump / p_transfer: probability of a jump / of a change of day
    bounds        (start slot, end slot): windows must lie inside (None = from the first slot with arrivals or service to midnight)
    service_hours slots in which at least one lane must be open, as in the MILP (see the module docstring); None = none
    The number of windows of each length is that of the start schedule, so the weekly budget is the same.

    trace: one row per iteration (0 = start) of every run: run, iter, T, kind, accepted, E_cand, E_cur, E_best (energy [min]: mean
    wait, plus 1000 per uncovered service slot), n_accepted.
    """
    if scope not in ("week", "day"):
        raise ValueError("scope must be 'week' or 'day'")
    if n_iter is None and time_limit is None:
        raise ValueError("give n_iter or time_limit")
    run_budget = None if time_limit is None else float(time_limit) / n_restarts

    plan = _Plan(start, arrivals, drain_rate, length_per_day, bounds, refine, service_hours)
    t0 = time.time()
    kw = dict(scope=scope, p_jump=p_jump, p_transfer=p_transfer, max_step=max_step)
    start = plan.snapshot()
    E_start, wait_start = plan.score, plan.mean_wait

    best_W, E_best, rows, n_acc_total = plan.W.copy(), E_start, [], 0
    n_done = 0
    for run in range(n_restarts):
        run_start = time.perf_counter()
        rng = np.random.default_rng(seed + run)
        plan.restore(start)
        E = E_start
        T0_run = T0
        if T0_run is None:                                       # a worsening move of typical size is accepted with prob. p0
            worse = []
            for _ in range(200):
                mv = plan.propose(rng, **kw)
                if mv is not None:
                    dE = plan.evaluate(mv)[0]
                    if dE > 1e-9:
                        worse.append(dE)
            T0_run = float(np.median(worse)) / -np.log(p0) if worse else 1.0
        T_end = T0_run * cooling_ratio
        if verbose:
            print(f"run {run + 1}/{n_restarts} ({scope}): {plan.K} windows, {'no cap on' if n_iter is None else n_iter} iters, {'' if run_budget is None else f'{run_budget:.0f} s, '}T0={T0_run:.4g} -> {T_end:.4g} min, E0={E:.4f} min")

        run_best = E
        rows.append(dict(run=run, iter=0, T=T0_run, kind=None, accepted=True, E_cand=E, E_cur=E, E_best=run_best, n_accepted=0))
        n_acc = 0
        it = 0
        while True:
            progress = 0.0 if n_iter is None else it / n_iter                      # share of the run done: iterations ...
            if run_budget is not None:
                progress = max(progress, (time.perf_counter() - run_start) / run_budget)   # ... or time
            if progress >= 1.0:
                break
            it += 1
            Tk = T0_run * (T_end / T0_run) ** progress
            mv = plan.propose(rng, **kw)
            rec = dict(run=run, iter=it, T=Tk, kind=None, accepted=False, E_cand=np.nan)
            if mv is not None:
                ev = plan.evaluate(mv)
                dE = ev[0]
                rec["E_cand"] = E + dE
                if dE <= 0 or rng.random() < np.exp(-dE / Tk):
                    rec["kind"] = mv[3]
                    plan.apply(mv, *ev[1:])
                    E = plan.score
                    rec["accepted"] = True
                    n_acc += 1
                    if E < run_best - 1e-12:
                        run_best = E
                        if E < E_best - 1e-12:
                            best_W, E_best = plan.W.copy(), E
            rec.update(E_cur=E, E_best=run_best, n_accepted=n_acc)
            rows.append(rec)
            if verbose and it % (max(1, n_iter // 5) if n_iter else 2000) == 0:
                print(f"  iter {it}: T={Tk:.4g} E_cur={E:.4f} E_run_best={run_best:.4f} acc={n_acc / it:.1%}")
        n_acc_total += n_acc
        n_done += it
        if verbose:
            print(f"  run {run + 1}: {it} iters in {time.perf_counter() - run_start:.1f} s, best {run_best:.4f} (overall {E_best:.4f})")

    plan.W = best_W                                                  # back to the best schedule
    res = _to_result(plan, arrivals, t0, n_done, n_acc_total, wait_start, scope)
    return res, pd.DataFrame(rows)

# result
def _to_result(plan: _Plan, arrivals, t0, n_iter, n_acc, E_start, scope) -> ScheduleResult:
    """Best windows -> lanes (first fit) -> ScheduleResult."""
    windows = []
    for n, day in enumerate(plan.days):
        windows += [(day, plan.fixed_label, s, l) for s, l in plan.fixed_windows[n]]
        for g, labs in enumerate(plan.labels_of):
            wins = [(int(s), int(l)) for d, gg, s, l in plan.W if d == n and gg == g]
            for lab, ws in first_fit(wins, labs).items():
                windows += [(day, lab, s, l) for s, l in ws]
    res = build_result("annealing", arrivals, plan.rates, windows, plan.lengths, fixed_label=plan.fixed_label, days=plan.days)
    total = sum(plan._total(n, res.df_curves[day]["processing"].to_numpy(float)) for n, day in enumerate(plan.days))
    tot = np.array([(res.df_curves[day]["servers"].map(len) > 0).to_numpy() for day in plan.days])
    gaps = int((plan.req & ~tot).sum())
    res.info.update(solve_seconds=time.time() - t0, wait_mean=float(total / plan.pax), wait_start=float(E_start),
                    n_iter=n_iter, n_accepted=n_acc, scope=scope, service_gaps=gaps)
    return res

# plot
def plot_annealing_trace(trace: pd.DataFrame, window: Optional[int] = None, title: Optional[str] = None):
    """Mean wait of the current and of the best schedule per iteration, temperature (log, right axis), rolling acceptance rate."""
    import matplotlib.pyplot as plt
    window = window or max(10, len(trace) // 50)
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(8, 5), gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(trace["iter"], trace["E_cur"], color="tab:blue", lw=0.6, alpha=0.7, label="current")
    a1.plot(trace["iter"], trace["E_best"], color="tab:red", lw=1.5, label="best")
    a1.set_ylabel("mean wait (min)")
    a1b = a1.twinx()
    a1b.plot(trace["iter"], trace["T"], color="gray", lw=1, ls="--", label="temperature")
    a1b.set_yscale("log"); a1b.set_ylabel("T (min)", color="gray")
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a1b.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper right", handlelength=1.2, borderpad=0.4, labelspacing=0.3)
    acc = trace["accepted"].astype(float).rolling(window, min_periods=1).mean()
    a2.plot(trace["iter"], acc, color="tab:green", lw=1)
    a2.set_ylim(0, 1); a2.set_ylabel(f"accept. rate\n(rolling {window})"); a2.set_xlabel("iteration")
    a1.set_title(title or f"mean wait {trace['E_cur'].iloc[0]:.2f} -> best {trace['E_best'].iloc[-1]:.2f} min", fontsize=10)
    fig.tight_layout(); plt.show()