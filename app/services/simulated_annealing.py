"""
Simulated annealing on a weekly schedule (e.g. the one of the DP-MILP-DP pipeline), evaluated with the fluid queue.

    res_sa, trace = simulated_annealing(res_planner.server_schedule, arrivals, planner.rate_by_label, drain_rate=drain_rate,
                                        first_server=first_server, length_per_day=length_per_day)
    plot_annealing_trace(trace)

Same result type as the weekly MILP (milp.WeeklyMILPResult: windows, schedules, df_curves, labels, rates, info), so the
evaluation cell (fluid, simulator, plot_day, pooled) is the same as for the MILP and the pipeline.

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
    length_per_day (daily budget) is respected by the transfers. The fixed lane (first_server) never moves.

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
from app.services.milp import WeeklyMILPResult, _first_fit


# ----------------------------------------------------------------------------- state of the annealing
class _Plan:
    """Windows of the whole horizon, capacity and energy of every day, with the moves that change them."""

    def __init__(self, schedules, arrivals, rates, drain_rate, fixed_label, length_per_day, bounds, refine):
        self.days = list(schedules)
        self.tod = pd.TimedeltaIndex(arrivals.columns)
        self.step = self.tod[1] - self.tod[0]
        self.bin_min = float(self.step / pd.Timedelta(minutes=1))
        self.N, self.T = len(self.days), len(self.tod)
        self.a = np.array([arrivals.loc[d].to_numpy(float) for d in self.days])
        self.pax = float(self.a.sum())
        self.rates = {str(k): float(v) for k, v in rates.items()}
        self.drain_rate, self.refine = drain_rate, refine
        self.fixed_label = None if fixed_label is None else str(fixed_label)
        self.length_per_day = {round(float(h), 6): int(v) for h, v in (length_per_day or {}).items()}
        self.b0, self.b1 = (0, self.T) if bounds is None else (max(0, int(bounds[0])), min(self.T, int(bounds[1])))

        # lanes of the same rate = one group; the fixed lane is out of the groups
        free = [lab for lab in self.rates if lab != self.fixed_label]
        groups = {}
        for lab in free:
            groups.setdefault(round(self.rates[lab], 9), []).append(lab)
        self.mu = [mu for mu in groups]
        self.labels_of = [groups[mu] for mu in groups]
        self.size = np.array([len(v) for v in self.labels_of])
        group_of = {lab: g for g, labs in enumerate(self.labels_of) for lab in labs}

        # windows [day, group, start slot, length slots] and the fixed lane as given
        wins, self.fixed_windows = [], {}
        self.fixed_cap = np.zeros((self.N, self.T))
        for n, day in enumerate(self.days):
            t = pd.Timestamp(day) + self.tod
            self.fixed_windows[n] = []
            for lab, ivs in schedules[day].items():
                lab = str(lab)
                for s, e in ivs:
                    if lab == self.fixed_label:
                        self.fixed_windows[n].append((pd.Timestamp(s), pd.Timestamp(e)))
                        self.fixed_cap[n, np.asarray((t >= pd.Timestamp(s)) & (t < pd.Timestamp(e)))] += self.rates[lab]
                    else:
                        s0, l = self._slot(s, day), self._slot(e, day) - self._slot(s, day)
                        if l < 1 or s0 < self.b0 or s0 + l > self.b1:
                            raise ValueError(f"day {day}, lane {lab!r}: window ({s}, {e}) is outside the allowed slots [{self.b0}, {self.b1}]")
                        wins.append((n, group_of[lab], s0, l))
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
        for n in range(self.N):
            if (self.open[n] > self.size[:, None]).any():
                raise ValueError(f"day {self.days[n]}: the start schedule opens more lanes than the registry has")

    # -- conversions
    def _slot(self, t, day):
        x = (pd.Timestamp(t) - pd.Timestamp(day) - self.tod[0]) / self.step
        if abs(x - round(x)) > 1e-6:
            raise ValueError(f"{t} is not aligned with the {self.bin_min:g}-minute slots")
        return int(round(x))

    def _capacity(self, n):
        return self.fixed_cap[n] + sum(mu * self.open[n, g] for g, mu in enumerate(self.mu))

    def _total(self, n, cap):
        """Total waiting time of day n [pax * min] with capacity `cap`."""
        w = fluid_wait(self.a[n], cap, self.bin_min, self.refine, self.drain_rate)
        return 0.0 if np.isnan(w) else float(w * self.a[n].sum())

    def snapshot(self):
        return self.W.copy(), self.open.copy(), self.cap.copy(), self.E.copy(), dict(self.count)

    def restore(self, snap):
        self.W, self.open, self.cap, self.E, self.count = (snap[0].copy(), snap[1].copy(), snap[2].copy(), snap[3].copy(),
                                                          dict(snap[4]))

    @property
    def mean_wait(self):
        return float(self.E.sum() / self.pax)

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
            if (row[s1:s1 + l] < self.size[g]).all():
                return k, n2, s1, kind
        return None

    def evaluate(self, move):
        """Change of the mean wait [min] of the move, and what is needed to apply it."""
        k, n2, s1, _ = move
        n, g, s, l = (int(x) for x in self.W[k])
        mu = self.mu[g]
        cap = {n: self.cap[n].copy()}
        cap[n][s:s + l] -= mu
        if n2 != n:
            cap[n2] = self.cap[n2].copy()
        cap[n2][s1:s1 + l] += mu
        total = {d: self._total(d, c) for d, c in cap.items()}
        dE = sum(total[d] - self.E[d] for d in cap) / self.pax
        return dE, cap, total

    def apply(self, move, cap, total):
        k, n2, s1, _ = move
        n, g, s, l = (int(x) for x in self.W[k])
        self.open[n, g, s:s + l] -= 1
        self.open[n2, g, s1:s1 + l] += 1
        self.count[n, l] -= 1
        self.count[n2, l] = self.count.get((n2, l), 0) + 1
        for d in cap:
            self.cap[d], self.E[d] = cap[d], total[d]
        self.W[k] = (n2, g, s1, l)


# annealing
def simulated_annealing(schedules: dict, arrivals: pd.DataFrame, rates: dict, drain_rate: Optional[float] = None,
                        first_server=None, length_per_day: Optional[dict] = None, scope: str = "week",
                        n_iter: Optional[int] = 20000, n_restarts: int = 1, time_limit: Optional[float] = None, T0: Optional[float] = None, cooling_ratio: float = 1e-3,
                        p0: float = 0.3, max_step: int = 6, p_jump: float = 0.2, p_transfer: float = 0.2,
                        bounds: Optional[tuple] = None, refine: int = 15, seed: int = 0, verbose: bool = True):
    """
    Simulated annealing on the fluid waiting time of the whole horizon. Returns (WeeklyMILPResult, trace).

    schedules     {day: {lane label: [(start, end), ...]}}: start schedule (res_planner.server_schedule, res_milp.schedules)
    arrivals      DataFrame days x slots (security_class.arrivals_by_day)
    rates         {lane label: pax per slot}, in priority order (planner.rate_by_label, res.rates)
    drain_rate    pax per hour after the last closure, as in the fluid evaluation and the simulator (None: no drain)
    first_server  truthy: the first lane of `rates` is the fixed lane and never moves (as in planner.run / the MILP)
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
    bounds        (start slot, end slot): windows must lie inside (None = the whole day)
    The number of windows of each length is that of the start schedule, so the weekly budget is the same.

    trace: one row per iteration (0 = start) of every run: run, iter, T, kind, accepted, E_cand, E_cur, E_best (mean wait [min]),
    n_accepted.
    """
    if scope not in ("week", "day"):
        raise ValueError("scope must be 'week' or 'day'")
    if n_iter is None and time_limit is None:
        raise ValueError("give n_iter or time_limit")
    run_budget = None if time_limit is None else float(time_limit) / n_restarts
    fixed_label = next(iter(rates)) if first_server else None
    plan = _Plan(schedules, arrivals, rates, drain_rate, fixed_label, length_per_day, bounds, refine)
    t0 = time.time()
    kw = dict(scope=scope, p_jump=p_jump, p_transfer=p_transfer, max_step=max_step)
    start = plan.snapshot()
    E_start = plan.mean_wait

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
                dE, cap, total = plan.evaluate(mv)
                rec["E_cand"] = E + dE
                if dE <= 0 or rng.random() < np.exp(-dE / Tk):
                    rec["kind"] = mv[3]
                    plan.apply(mv, cap, total)
                    E = plan.mean_wait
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
    res = _to_result(plan, arrivals, t0, n_done, n_acc_total, E_start, E_best, scope)
    return res, pd.DataFrame(rows)

# result
def _to_result(plan: _Plan, arrivals, t0, n_iter, n_acc, E_start, E_best, scope) -> WeeklyMILPResult:
    """Best windows -> lanes (first fit) -> schedules, windows table and curves, in the format of the weekly MILP."""
    labels = list(plan.rates)
    step, tod, T = plan.step, plan.tod, plan.T
    rows, schedules, curves = [], {}, {}
    totals = np.zeros(plan.N)
    for n, day in enumerate(plan.days):
        day = pd.Timestamp(day)
        sched = {lab: [] for lab in labels}
        cap, servers = plan.fixed_cap[n].copy(), [[] for _ in range(T)]
        for s, e in plan.fixed_windows[n]:                           # fixed lane, as given
            sched[plan.fixed_label].append((s, e))
            rows.append(dict(day=day, lane=plan.fixed_label, length_h=(e - s) / pd.Timedelta(hours=1), start=s, end=e,
                             start_slot=None, length_slots=None, fixed=True))
            for t in np.flatnonzero(np.asarray(((day + tod) >= s) & ((day + tod) < e))):
                servers[t].append(plan.fixed_label)
        for g, labs in enumerate(plan.labels_of):
            wins = [(int(s), int(l)) for d, gg, s, l in plan.W if d == n and gg == g]
            for lab, ws in _first_fit(wins, labs).items():
                for s, l in sorted(ws):
                    start, end = day + tod[s], day + tod[s] + l * step
                    sched[lab].append((start, end))
                    rows.append(dict(day=day, lane=lab, length_h=l * plan.bin_min / 60.0, start=start, end=end,
                                     start_slot=s, length_slots=l, fixed=False))
                    cap[s:s + l] += plan.mu[g]
                    for t in range(s, s + l):
                        servers[t].append(lab)
        schedules[plan.days[n]] = sched
        q, queue = 0.0, np.zeros(T)                                  # queue of the day (no drain)
        for t in range(T):
            q = max(0.0, q + plan.a[n, t] - cap[t])
            queue[t] = q
        curves[plan.days[n]] = pd.DataFrame(dict(time=day + tod, demand=plan.a[n], processing=cap, queue_end=queue,
                                                 servers=[tuple(x) for x in servers]))
        totals[n] = plan._total(n, cap)

    windows = pd.DataFrame(rows, columns=["day", "lane", "length_h", "start", "end", "start_slot", "length_slots", "fixed"])
    free = windows[~windows["fixed"]]
    info = dict(status="annealing", wait_area=float(totals.sum()), wait_mean=float(totals.sum() / plan.pax),
                n_windows=int(len(free)), windows_by_length=free.groupby("length_h").size().to_dict(),
                bound=float("nan"), gap=float("nan"), solve_seconds=time.time() - t0,
                n_iter=n_iter, n_accepted=n_acc, scope=scope, E_start=E_start, E_best=E_best)
    return WeeklyMILPResult(windows=windows, schedules=schedules, df_curves=curves, labels=labels,
                            rates={k: float(v) for k, v in plan.rates.items()}, info=info)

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