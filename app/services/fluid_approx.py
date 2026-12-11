"""
Deterministic fluid approximation of the security queue.

The queue is served at a constant drain rate (pax per hour), so nobody is left unserved and the mean wait counts every passenger. 
Without drain_rate the lanes open in the last open slot stay open until the queue is empty.

    fluid_wait(arrivals, capacity, bin_minutes)    mean wait of all passengers [min]
    fluid_stats(arrivals, capacity, bin_minutes)   total, mean, p50, p95 of the wait (+ idle lane-minutes with lanes=)
    fluid_diagnostics(arrivals, capacity, ...)     DataFrame: arrivals, capacity, queue at the end of each slot

Arrays of one day only: arrivals and capacity in pax per slot, drain_rate in pax per hour. The same functions applied to a
ScheduleResult are in schedule_metrics.
"""
import numpy as np
import pandas as pd

WAIT_QS = (50, 95)

def _drain_per_slot(drain_rate, bin_minutes):
    """drain_rate in pax per hour -> pax per slot (None stays None)."""
    if drain_rate is None:
        return None
    if bin_minutes is None:
        raise ValueError("bin_minutes is needed with drain_rate")
    return float(drain_rate) * bin_minutes / 60.0

def _substeps(arrivals, capacity, refine, drain_rate=None):
    """
    Arrivals and capacity (uniform inside each slot) on `refine` sub-steps per slot, plus the drain after the horizon.
    drain_rate=None: after the last open slot the lanes that were open in it keep working (for the rest of the horizon and
    for as many extra sub-steps as the queue needs to empty).
    drain_rate=rho (pax per SLOT here, internal unit; the public functions take pax per hour and convert): after the last open
    slot the capacity is rho, and what is left in the queue at the end of the horizon is served at rho on extra sub-steps
    (as in the weekly MILP and in the simulator).
    """
    a_slot = np.asarray(arrivals, dtype=np.float64)
    cap = np.asarray(capacity, dtype=np.float64)
    if drain_rate is None:
        open_slots = np.flatnonzero(cap > 1e-12)
        rate_end = float(cap[open_slots[-1]]) if open_slots.size else 0.0
        if open_slots.size:
            cap = cap.copy()
            cap[open_slots[-1] + 1:] = rate_end
    else:                                                      # after the last open slot the drain rate takes over
        rate_end = float(drain_rate)
        open_slots = np.flatnonzero(cap > 1e-12)
        cap = cap.copy()
        cap[(open_slots[-1] + 1 if open_slots.size else 0):] = rate_end
    a = np.repeat(a_slot / refine, refine)
    c = np.repeat(cap / refine, refine)
    if rate_end > 0:
        S = np.concatenate([[0.0], np.cumsum(a - c)])
        q_end = float(S[-1] - S.min())                                   # queue left at the end of the horizon
        n_extra = int(np.ceil(q_end / (rate_end / refine))) + 1
        a = np.concatenate([a, np.zeros(n_extra)])
        c = np.concatenate([c, np.full(n_extra, rate_end / refine)])
    return a, c, cap

def _wait_profile(arrivals, capacity, bin_minutes, refine, drain_rate=None):
    """
    Wait [min] of the mass arriving in each sub-step with arrivals, and its weight [pax]: (wait, weight).
    Lindley recursion in closed form: Q_n = S_n - min_{j<=n} S_j, S = cumsum(arrivals - capacity); cumulative departures
    Dep = A - Q. The wait of the mass arriving in a sub-step is (time at which Dep reaches its cumulative arrivals A) -
    (arrival time): the horizontal distance between the curves A and Dep (FIFO).
    Empty arrays if nobody arrives; wait = inf (weight 1) if there are arrivals and no lane is ever open.
    """
    a, c, _ = _substeps(arrivals, capacity, refine, _drain_per_slot(drain_rate, bin_minutes))
    if a.sum() <= 1e-12:
        return np.array([]), np.array([])
    dt = bin_minutes / refine
    S = np.concatenate([[0.0], np.cumsum(a - c)])
    Q = S - np.minimum.accumulate(S)                                     # queue at the sub-step boundaries
    A = np.concatenate([[0.0], np.cumsum(a)])
    Dep = A - Q                                                          # cumulative departures (nondecreasing)
    if Dep[-1] <= 1e-12:
        return np.array([np.inf]), np.array([1.0])
    tau = np.arange(len(A)) * dt
    ok = a > 0
    x = ((A[:-1] + A[1:]) / 2)[ok]                                       # cumulative level at the middle of each mass
    t_arr = ((np.arange(len(a)) + 0.5) * dt)[ok]
    j = np.clip(np.searchsorted(Dep, x, side="left"), 1, len(Dep) - 1)
    d0, d1 = Dep[j - 1], Dep[j]
    frac = np.where(d1 > d0, (x - d0) / np.where(d1 > d0, d1 - d0, 1.0), 0.0)
    wait = np.maximum(tau[j - 1] + frac * dt - t_arr, 0.0)
    return wait, a[ok]

def _wquantile(x, w, qs):
    """Weighted percentiles (qs in 0-100) of the values x with weights w."""
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(np.asarray(qs) / 100, cw, x)

def fluid_wait(arrivals, capacity, bin_minutes, refine=15, drain_rate=None):
    """
    Mean wait [min] of all passengers in the fluid FIFO queue. arrivals / capacity: pax per slot (e.g. the columns
    "demand" and "processing" of df_curves). Each slot is split in `refine` sub-steps.
    drain_rate: pax per hour served once no lane is open any more (None: the lanes open in the last open slot keep working).
    nan if nobody arrives, inf if there are arrivals and no lane is ever open.
    """
    wait, w = _wait_profile(arrivals, capacity, bin_minutes, refine, drain_rate)
    if w.size == 0:
        return float("nan")
    return float(np.average(wait, weights=w))

def _idle_share(arrivals, capacity, refine, drain_rate=None):
    """
    Per slot: share (0-1) of the capacity of the open lanes that the fluid queue does not use (served = min(capacity, queue +
    arrivals) in every sub-step). 0 in the slots where no lane is open: the lanes that keep working after the last open slot
    (drain, or the last lanes if drain_rate is None) are not part of the schedule.
    """
    cap_slot = np.asarray(capacity, dtype=np.float64)
    a, c, _ = _substeps(arrivals, cap_slot, refine, drain_rate)
    S = np.concatenate([[0.0], np.cumsum(a - c)])
    Q = S - np.minimum.accumulate(S)                                     # queue at the sub-step boundaries
    served = Q[:-1] + a - Q[1:]
    T = len(cap_slot)
    unused = np.clip(c[:T * refine] - served[:T * refine], 0.0, None).reshape(T, refine).sum(axis=1)
    open_ = cap_slot > 1e-12
    return np.where(open_, unused / np.where(open_, cap_slot, 1.0), 0.0)

def _drain_served(arrivals, capacity, refine, drain_rate=None):
    """
    Pax served after the last open slot of the day (by the drain, or by the lanes of the last open slot if drain_rate is None),
    on the day grid and after midnight, and the slots in which someone is served then. drain_rate in pax per slot here.
    """
    cap = np.asarray(capacity, dtype=np.float64)
    a, c, _ = _substeps(arrivals, cap, refine, drain_rate)
    S = np.concatenate([[0.0], np.cumsum(a - c)])
    Q = S - np.minimum.accumulate(S)
    served = Q[:-1] + a - Q[1:]                                          # pax served in each sub-step
    open_slots = np.flatnonzero(cap > 1e-12)
    after = served[(open_slots[-1] + 1) * refine if open_slots.size else 0:]
    per_slot = np.concatenate([after, np.zeros((-len(after)) % refine)]).reshape(-1, refine).sum(axis=1)
    return float(after.sum()), int((per_slot > 1e-6).sum())

def fluid_stats(arrivals, capacity, bin_minutes, refine=15, drain_rate=None, lanes=None, over_min: int = 20):
    """
    Wait [min] of the fluid FIFO queue (passenger-weighted distribution over the arrival times):
        total      sum of the waits of all the passengers [pax * min] (the objective of the weekly MILP)
        mean       total / passengers [min]
        p50, p95   median and 95th percentile of the wait [min]
        drain_pax, drain_slots   pax served after the last lane closes by the drain, and the slots in which this happens
        idle_total lane-minutes of open lanes that the fluid queue leaves unused
    """
    wait, w = _wait_profile(arrivals, capacity, bin_minutes, refine, drain_rate)
    if w.size == 0:
        out = {"total": 0.0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "over_" + f"{over_min:g}": float("nan")}
    else:
        p50, p95 = _wquantile(wait, w, WAIT_QS)
        total = float(np.dot(wait, w))
        out = {"total": total, "mean": total / float(w.sum()), "p50": float(p50), "p95": float(p95),
               "over_" + f"{over_min:g}": float(100.0 * w[wait > over_min].sum() / w.sum())
               }
    out["drain_pax"], out["drain_slots"] = _drain_served(arrivals, capacity, refine, _drain_per_slot(drain_rate, bin_minutes))
    if lanes is not None:
        share = _idle_share(arrivals, capacity, refine, _drain_per_slot(drain_rate, bin_minutes))
        out["idle_total"] = float(np.sum(np.asarray(lanes, dtype=np.float64) * bin_minutes * share))
    return out

def fluid_diagnostics(arrivals, capacity, bin_minutes=None, refine=15, drain_rate=None):
    """
    Per slot: arrivals, capacity and queue [pax] at the end of the slot, including the extra slots after the horizon
    in which the queue is served (at drain_rate pax per hour, or by the lanes that were open in the last slot if drain_rate is
    None) until it is empty (in_horizon=False there). bin_minutes is needed only with drain_rate.
    """
    a_slot = np.asarray(arrivals, dtype=np.float64)
    a, c, _ = _substeps(a_slot, capacity, refine, _drain_per_slot(drain_rate, bin_minutes))
    pad = (-len(a)) % refine                                      # complete the last (drain) slot
    if pad:
        a = np.concatenate([a, np.zeros(pad)])
        c = np.concatenate([c, np.full(pad, c[-1])])

    # S is the cumulative difference between arrivals and capacity, Q is the queue at the sub-step boundaries
    S = np.concatenate([[0.0], np.cumsum(a - c)])
    Q = S - np.minimum.accumulate(S)
    n_slots = len(a) // refine
    T = len(a_slot)
    return pd.DataFrame(dict(
        arrivals=a.reshape(n_slots, refine).sum(axis=1),
        capacity=c.reshape(n_slots, refine).sum(axis=1),          # pax the open lanes could process in the slot
        queue_end=Q[refine::refine],
        in_horizon=np.arange(n_slots) < T,
    ))