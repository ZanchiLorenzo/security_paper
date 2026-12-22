"""
Fast simulator of the security queue over a whole week.

- one FIFO queue per day, served by the lanes open in that day's intervals ([start, end));
- a lane that closes while it is serving finishes that passenger, then stays closed until its next opening;
- with a drain_rate, after the last lane of the day closes a drain serves the rest of the queue, one passenger at a time, in
  60 / drain_rate minutes each;
- the days do not affect each other.

It also uses the same random numbers and the same choice of lane as SecurityWeekSimulator, so for the same base_seed the two
give the same queue times:
  - arrivals: scenario i (from 0) of a day uses default_rng([base_seed + i, 0]), drawn flight by flight
    (as ArrivalGenerator.generate_scenarios);
  - service times: passenger j (in arrival order) of scenario i has the uniform u_j of default_rng(base_seed + i).
    On a lane with service-time distribution F it takes F^-1(u_j) (as QueueSimulationSinglequeue._build_service_times);
  - lane: among the free ones, the one free for the longest time (see queue_starts).

How it works. FIFO means that passenger k starts at the earliest instant >= their arrival at which some lane is free and open,
which depends only on the lanes' state after passenger k-1: the simulation is a single pass over the passengers. The random
part (arrivals and service times of every passenger of every scenario) does not depend on the schedule, so ScenarioSet draws
it once and then evaluates any number of schedules (the simulated annealing uses it this way).

    out = FastWeekSimulator(flight_demand, intervals_of_week(res.schedules), server_registry, drain_rate).run(100, 42)
    out.kpis[day], out.kpis_week          # total, mean, p50, p95, over_<m>, drain_pax, drain_slots (as metrics.wait_metrics)
    out.waits[day]                        # (n_scenarios, n_pax) queue time of every passenger [min]
    out.timeline(day)                     # queue bin by bin
"""
import dataclasses
from collections import defaultdict
from typing import Callable, Optional

import numpy as np
import pandas as pd
import numba

from app.services.entities import Flight, Interval
from app.services.utils import label_sort_key, validate_intervals

ARRIVAL_STREAM = 0          # stream of the arrivals, as in samplers.ArrivalGenerator
U_EPS = 1e-12               # uniforms are clipped to [U_EPS, 1 - U_EPS], as in QueueSimulationSinglequeue

ServiceLaw = Callable[[np.ndarray], np.ndarray]     # uniforms -> service times [min]
Windows = list[list[tuple[float, float]]]           # [lane] -> [(start, end)] in minutes from the day's midnight


# results
@dataclasses.dataclass(frozen=True)
class FastSimResults:
    days: list[pd.Timestamp]
    arrivals: dict[pd.Timestamp, np.ndarray]        # day -> (n_scenarios, n_pax of the day), arrival minutes from midnight
    waits: dict[pd.Timestamp, np.ndarray]           # day -> (n_scenarios, n_pax of the day), queue time [min]
    kpis: dict[pd.Timestamp, dict]                  # day -> wait_kpis and drain_kpis of the day
    kpis_week: dict                                 # wait_kpis of all the pax of the week, drain_pax / drain_slots summed

    def timeline(self, day: Optional[pd.Timestamp] = None, bin_minutes: float = 5.0) -> pd.DataFrame:
        """
        Queue bin by bin, of one day or (day=None) of all the days together, from the first midnight to the end of the
        last day or to the last service start if later (the drain may go past midnight). With several days, the queue of
        a scenario is the sum of the queues of its days (a drain past midnight overlaps the next day).
            time                         start of the bin
            arrivals, served             pax arriving / starting service in the bin, mean over the scenarios
            queue_mean, queue_p5, queue_p95
                                         pax in the queue at the end of the bin, mean and percentiles over the scenarios
            wait_mean                    mean queue time of the pax arriving in the bin [min] (nan if nobody arrives)
        """
        days = list(self.days) if day is None else [pd.Timestamp(day)]
        offset = [(d - days[0]) / pd.Timedelta(minutes=1) for d in days]
        arr = np.concatenate([self.arrivals[d] + o for d, o in zip(days, offset)], axis=1)
        wait = np.concatenate([self.waits[d] for d in days], axis=1)
        start = arr + wait
        S = arr.shape[0]
        n_bins = int(np.ceil(max(start.max(initial=0.0), offset[-1] + 1440.0) / bin_minutes))
        ends = bin_minutes * np.arange(1, n_bins + 1)
        a_sorted, s_sorted = np.sort(arr, axis=1), np.sort(start, axis=1)
        queue = np.stack([np.searchsorted(a, ends, side="right") - np.searchsorted(s, ends, side="right")
                          for a, s in zip(a_sorted, s_sorted)])                  # (S, bins)
        bin_of = lambda x: np.minimum((x // bin_minutes).astype(int).ravel(), n_bins - 1)
        b = bin_of(arr)
        count = np.bincount(b, minlength=n_bins)
        wait_sum = np.bincount(b, weights=wait.ravel(), minlength=n_bins)
        p5, p95 = np.percentile(queue, [5, 95], axis=0)
        return pd.DataFrame({
            "time": days[0] + pd.to_timedelta(ends - bin_minutes, unit="min"),
            "arrivals": count / S, "served": np.bincount(bin_of(start), minlength=n_bins) / S,
            "queue_mean": queue.mean(axis=0), "queue_p5": p5, "queue_p95": p95,
            "wait_mean": np.divide(wait_sum, count, out=np.full(n_bins, np.nan), where=count > 0)})

def wait_kpis(waits: np.ndarray, over_min=20.0) -> dict:
    """
    Waiting-time KPIs of a (n_scenarios, n_pax) matrix of queue times, with the same definitions as metrics.wait_metrics:
        total     sum of the queue times, averaged over the scenarios [pax * min]
        mean      mean queue time of all the passengers of all the scenarios [min]
        p50, p95  percentiles of the queue time of all the passengers of all the scenarios together [min]
        over_<m>  % of passengers waiting more than m minutes, one key for every m of over_min (a number or a list)
    """
    over = np.atleast_1d(over_min).astype(float)
    q = waits.ravel()
    if not np.isfinite(q).all():
        raise ValueError(f"{int((~np.isfinite(q)).sum())} passengers never served: run the simulation with a drain_rate")
    if q.size == 0:
        return {"total": 0.0, "mean": np.nan, "p50": np.nan, "p95": np.nan, **{f"over_{m:g}": np.nan for m in over}}
    p50, p95 = np.percentile(q, [50, 95])
    return {"total": float(q.sum() / waits.shape[0]), "mean": float(q.mean()), "p50": float(p50), "p95": float(p95),
            **{f"over_{m:g}": float(100.0 * (q > m).mean()) for m in over}}

def drain_kpis(starts: np.ndarray, last_close: float, drain_time: float, slot_minutes: float = 15.0) -> dict:
    """
    Use of the drain on one day, with the same definitions as metrics._drain_metrics:
        drain_pax    pax whose service starts at or after last_close (served by the drain), averaged over the scenarios
        drain_slots  slots of slot_minutes (on the grid of the day, from its midnight) in which the drain completes the
                     service of someone, averaged over the scenarios
    starts: (n_scenarios, n_pax) service starts [min from the day's midnight], +inf = never served.
    last_close: last closure of a lane on the day [min], -inf if no lane is ever open. drain_time: 60 / drain_rate [min].
    """
    S = starts.shape[0]
    drained = np.isfinite(starts) & (starts >= last_close)
    # Ends rounded to the microsecond, as the datetimes of the simpy simulator: the drain serves in steps of drain_time from
    # last_close, so an end can fall exactly on a slot boundary, and without rounding the float sum may be just below it.
    end_slot = lambda s: np.floor(np.round((starts[s, drained[s]] + drain_time) * 6e7) / 6e7 / slot_minutes)
    n_slots = sum(np.unique(end_slot(s)).size for s in range(S))
    return {"drain_pax": float(drained.sum() / S), "drain_slots": float(n_slots / S)}

# the random part, drawn once
class ScenarioSet:
    """
    Arrivals and service times of every passenger of every scenario of every day, which do not depend on the schedule.
        flights_by_day  {day: [Flight]}
        labels          lanes that may be opened, in the order of label_sort_key (the order of the simulator's store)
        n_scenarios, base_seed
    Then any schedule is evaluated with windows() and starts() (or waits()).
    """

    def __init__(self, flights_by_day: dict, labels: list[str], server_registry: dict, drain_rate: Optional[float],
                 n_scenarios: int, base_seed: int):
        if drain_rate is not None and drain_rate <= 0:
            raise ValueError("drain_rate must be positive (pax per hour) or None.")
        self.days = sorted(flights_by_day)
        self.labels = sorted((str(l) for l in labels), key=label_sort_key)
        self.with_drain = drain_rate is not None
        self.n_scenarios = n_scenarios
        laws, self.law_of_lane = _service_laws(self.labels, server_registry, drain_rate)

        per_day = [_sample_day_arrivals(flights_by_day[d], d, n_scenarios, base_seed) for d in self.days]
        self.n_pax = np.array([a.shape[1] for a in per_day])
        self.arrivals = np.full((len(self.days), n_scenarios, max(self.n_pax)), np.inf)    # (D, S, N), padded with +inf
        for d, a in enumerate(per_day):
            self.arrivals[d, :, :a.shape[1]] = a
        u = _service_uniforms(n_scenarios, self.arrivals.shape[-1], base_seed)            # (S, N), the same every day
        self.service = np.stack([law(u) for law in laws])                                 # (n_laws, S, N) [min]

    def windows(self, per_lane: list[Windows]) -> tuple[np.ndarray, np.ndarray]:
        """
        Opening windows of K schedules of one day each: per_lane[k][lane] = [(start, end)] in minutes, lanes in the order of
        self.labels. Returns win_start, win_end (K, L + 1, W): touching windows merged, padded with +inf, the drain last
        (open from the last closure of the day onwards).
        """
        rows = []
        for lanes in per_lane:
            merged = [_merge(w) for w in lanes]
            ends = [e for w in merged for _, e in w]
            rows.append(merged + [[(max(ends), np.inf)] if self.with_drain and ends else []])
        width = max(1, max(len(w) for r in rows for w in r))
        ws = np.full((len(rows), len(self.labels) + 1, width), np.inf)
        we = np.full_like(ws, np.inf)
        for k, r in enumerate(rows):
            for lane, wins in enumerate(r):
                for w, (s, e) in enumerate(wins):
                    ws[k, lane, w], we[k, lane, w] = s, e
        return ws, we

    def starts(self, win_start: np.ndarray, win_end: np.ndarray, day_of: np.ndarray) -> np.ndarray:
        """(K, S, N) service starts of K schedules, schedule k on day day_of[k] (index of self.days); +inf = never served."""
        return queue_starts(self.arrivals, self.service, self.law_of_lane, win_start, win_end, np.asarray(day_of, np.int64))

    def waits(self, win_start, win_end, day_of) -> list[np.ndarray]:
        """[k] -> (S, n_pax of its day) queue times [min]."""
        start = self.starts(win_start, win_end, day_of)
        return [start[k, :, :n] - self.arrivals[d, :, :n] for k, (d, n) in enumerate(zip(day_of, self.n_pax[day_of]))]

# simulator of a given week
class FastWeekSimulator:
    """
    flight_demand   : list of Flight of all the days (each with its arrival_sampler); a flight belongs to the day of its departure.
    intervals       : list of Interval of all the days (see utils.intervals_of_week); an interval belongs to the day of its
                      start. The days of the flights and of the intervals must be the same.
    server_registry : as in SecuritySimulator (service-time distribution of every lane).
    drain_rate      : pax per hour served after the last closure of the day; None = no drain (then the KPIs are not defined
                      if someone is left in the queue).
    """

    def __init__(self, flight_demand: list[Flight], intervals: list[Interval], server_registry: dict[str, dict],
                 drain_rate: Optional[float] = None):
        if not intervals:
            raise ValueError("Intervals must be a non-empty list.")
        self.flights_by_day = flights_by_day(flight_demand)
        intervals_by_day = defaultdict(list)
        for iv in intervals:
            intervals_by_day[pd.Timestamp(iv.start).normalize()].append(iv)
        if set(self.flights_by_day) != set(intervals_by_day):
            only_f = sorted(d.date() for d in set(self.flights_by_day) - set(intervals_by_day))
            only_i = sorted(d.date() for d in set(intervals_by_day) - set(self.flights_by_day))
            raise ValueError(f"days with flights but no intervals: {only_f}; days with intervals but no flights: {only_i}")
        self.days = sorted(self.flights_by_day)
        self.intervals_by_day = {d: validate_intervals(intervals_by_day[d], require_contiguous=True) for d in self.days}
        self.labels = sorted({str(lab) for ivs in self.intervals_by_day.values() for iv in ivs for lab in iv.server_labels},
                             key=label_sort_key)                                  # every lane open at least once
        self.server_registry, self.drain_rate = server_registry, drain_rate

    def run(self, n_scenarios: int, base_seed: int, over_min=20.0, slot_minutes: float = 15.0) -> FastSimResults:
        """
        over_min: a threshold [min] or a list of thresholds, one over_<m> KPI each.
        slot_minutes: slot of drain_slots (see drain_kpis).
        The KPIs of a day are wait_kpis and drain_kpis; those of the week are wait_kpis of all the passengers of the week,
        drain_pax and drain_slots summed over the days.
        """
        sc = ScenarioSet(self.flights_by_day, self.labels, self.server_registry, self.drain_rate, n_scenarios, base_seed)
        minutes = lambda x, day: (pd.Timestamp(x) - day) / pd.Timedelta(minutes=1)
        per_lane = [[[(minutes(iv.start, day), minutes(iv.end, day)) for iv in self.intervals_by_day[day]
                      if lab in iv.server_labels] for lab in sc.labels] for day in self.days]
        start = sc.starts(*sc.windows(per_lane), np.arange(len(self.days)))
        starts = {day: start[d, :, :n] for d, (day, n) in enumerate(zip(self.days, sc.n_pax))}
        arr = {day: sc.arrivals[d, :, :n] for d, (day, n) in enumerate(zip(self.days, sc.n_pax))}
        waits = {day: starts[day] - arr[day] for day in self.days}

        drain_time = 60.0 / self.drain_rate if self.drain_rate is not None else np.inf
        last_close = {day: max((e for wins in lanes for _, e in wins), default=-np.inf)
                      for day, lanes in zip(self.days, per_lane)}
        kpis = {day: {**wait_kpis(waits[day], over_min),
                      **drain_kpis(starts[day], last_close[day], drain_time, slot_minutes)} for day in self.days}
        kpis_week = {**wait_kpis(np.concatenate(list(waits.values()), axis=1), over_min),
                     **{k: float(sum(kpis[day][k] for day in self.days)) for k in ("drain_pax", "drain_slots")}}
        return FastSimResults(days=self.days, arrivals=arr, waits=waits, kpis=kpis, kpis_week=kpis_week)

def flights_by_day(flight_demand: list[Flight]) -> dict:
    """{day: [Flight]}: a flight belongs to the day of its departure."""
    if not flight_demand:
        raise ValueError("Flight demand must be a non-empty list.")
    missing = [f.flight_key for f in flight_demand if f.arrival_sampler is None]
    if missing:
        raise ValueError(f"Flights missing arrival_sampler: {missing[:5]}")
    out = defaultdict(list)
    for f in flight_demand:
        out[pd.Timestamp(f.departure_dt).normalize()].append(f)
    return dict(out)

# the queue
def queue_starts(arrivals: np.ndarray, service: np.ndarray, law_of_lane: np.ndarray, win_start: np.ndarray,
                 win_end: np.ndarray, day_of: np.ndarray) -> np.ndarray:
    """
    Service start of every passenger of K x S independent FIFO queues (K schedules, S scenarios).
        arrivals           (D, S, N)       arrival minutes of every day, sorted along N; +inf = no passenger (padding)
        service            (n_laws, S, N)  service time of passenger j of scenario s under every law [min]
        law_of_lane        (L,)            law of every lane
        win_start, win_end (K, L, W)       opening windows [start, end) of every lane, sorted, disjoint, padded with +inf
        day_of             (K,)            day of schedule k
    Returns (K, S, N) service starts; +inf = never served (or padding).

    Passenger j starts at the earliest instant >= their arrival at which a lane is free and open: lane l can start them
    at the start of the first window that ends after max(free_at_l, arrival_j), or at that instant if the window is already
    open. Among the lanes that can start at that instant, the passenger takes the one that has been free and open for the
    longest time, i.e. since max(end of its last service, start of its current window); ties go to the first lane. This is
    the order of the lanes in simpy's store, so the choice of the lane is the same as in QueueSimulationSinglequeue. The
    choice matters even when the lanes are identical: taking a lane that is about to close leaves free one that stays open.
    """
    args = (np.ascontiguousarray(arrivals, dtype=np.float64), np.ascontiguousarray(service, dtype=np.float64),
            np.ascontiguousarray(law_of_lane, dtype=np.int64), np.ascontiguousarray(win_start, dtype=np.float64),
            np.ascontiguousarray(win_end, dtype=np.float64), np.ascontiguousarray(day_of, dtype=np.int64))
    return _queue_starts_numba(*args)

@numba.njit(parallel=True, cache=True)
def _queue_starts_numba(arrivals, service, law_of_lane, win_start, win_end, day_of):
    """queue_starts compiled: one queue per thread. Windows are sorted and the time of a lane never goes back, so the
    first window that can serve it is found by moving a pointer forward."""
    K, L, W = win_start.shape
    S, N = arrivals.shape[1], arrivals.shape[2]
    out = np.empty((K, S, N))
    for q in numba.prange(K * S):
        k, s = q // S, q % S
        d = day_of[k]
        free_at = np.full(L, -np.inf)
        ptr = np.zeros(L, np.int64)
        opens = np.empty(L)
        for j in range(N):
            a = arrivals[d, s, j]
            t = np.inf
            for l in range(L):
                ready = max(free_at[l], a)
                p = ptr[l]
                while p < W and not ready < win_end[k, l, p]:
                    p += 1
                ptr[l] = p
                opens[l] = max(ready, win_start[k, l, p]) if p < W else np.inf
                t = min(t, opens[l])
            if t == np.inf:                                                   # nobody after j is served either
                out[k, s, j:] = np.inf
                break
            best, lane = np.inf, -1
            for l in range(L):
                if opens[l] == t:
                    since = max(free_at[l], win_start[k, l, ptr[l]])
                    if since < best:
                        best, lane = since, l
            free_at[lane] = t + service[law_of_lane[lane], s, j]
            out[k, s, j] = t
    return out

# random numbers
def _sample_day_arrivals(flights: list[Flight], day: pd.Timestamp, n_scenarios: int, base_seed: int) -> np.ndarray:
    """
    (n_scenarios, n_pax) sorted arrival minutes from the day's midnight. Scenario i draws from default_rng([base_seed + i, 0]),
    one uniform per passenger, flight by flight and segment by segment, as samplers.sample_passengers does.
    """
    n_of = [sum(int(n) for n in f.pax_segments.values() if n > 0) for f in flights]
    u = np.stack([np.random.default_rng([base_seed + i, ARRIVAL_STREAM]).random(sum(n_of)) for i in range(n_scenarios)])
    out = np.empty_like(u)
    first = 0
    for f, n in zip(flights, n_of):
        departure = (pd.Timestamp(f.departure_dt) - day) / pd.Timedelta(minutes=1)
        block = slice(first, first + n)
        out[:, block] = departure - np.interp(u[:, block], f.arrival_sampler.cdf, f.arrival_sampler.x)
        first += n
    return np.sort(out, axis=1)

def _service_uniforms(n_scenarios: int, n_pax: int, base_seed: int) -> np.ndarray:
    """(n_scenarios, n_pax) service uniforms: scenario i uses default_rng(base_seed + i), as QueueSimulationSinglequeue."""
    u = np.stack([np.random.default_rng(base_seed + i).random(n_pax) for i in range(n_scenarios)])
    return np.clip(u, U_EPS, 1.0 - U_EPS)

# the lanes
def law_key(params: dict) -> tuple:
    """Parameters of the service-time distribution of a lane: two lanes with the same key are interchangeable."""
    return tuple(sorted((k, v) for k, v in params.items() if k in ("dist", "shape", "scale", "mean", "sigma", "shift")))

def _service_laws(labels: list[str], server_registry: dict, drain_rate: Optional[float]) -> tuple[list[ServiceLaw], np.ndarray]:
    """The distinct service laws, and the law of every lane (labels, then the drain)."""
    params_of = {str(p["label"]): p for p in server_registry.values()}
    unknown = [lab for lab in labels if lab not in params_of]
    if unknown:
        raise ValueError(f"Servers not found in registry: {unknown}")
    keys = [law_key(params_of[lab]) for lab in labels]
    distinct = list(dict.fromkeys(keys))
    laws = [_quantile_law(params_of[labels[keys.index(key)]]) for key in distinct]
    drain_time = 60.0 / drain_rate if drain_rate is not None else np.inf
    laws.append(lambda u: np.full(u.shape, drain_time))
    return laws, np.array([distinct.index(key) for key in keys] + [len(distinct)])

def _quantile_law(params: dict) -> ServiceLaw:
    """
    u -> F^-1(p0 + (1 - p0) u) + shift, F conditioned to give positive times (p0 = F(-shift)),
    as QueueSimulationSinglequeue._build_service_times. The exponential needs numpy only; gamma and gaussian use scipy.special.
    """
    dist, shift = str(params["dist"]).lower(), float(params.get("shift", 0.0))
    if dist == "exponential":
        scale = float(params["scale"])
        cdf = lambda x: -np.expm1(-x / scale) if x > 0 else 0.0
        ppf = lambda p: -scale * np.log1p(-p)
    elif dist == "gamma":
        from scipy.special import gammainc, gammaincinv
        a, scale = float(params["shape"]), float(params["scale"])
        cdf = lambda x: gammainc(a, x / scale) if x > 0 else 0.0
        ppf = lambda p: scale * gammaincinv(a, p)
    elif dist == "gaussian":
        from scipy.special import ndtr, ndtri
        mean, sigma = float(params["mean"]), float(params["sigma"])
        cdf = lambda x: ndtr((x - mean) / sigma)
        ppf = lambda p: mean + sigma * ndtri(p)
    else:
        raise ValueError(f"Unsupported distribution for server {params.get('label')}: {dist}")

    p0 = float(cdf(-shift))                                                      # mass of the times <= 0, excluded
    if p0 >= 1.0 - 1e-12:
        raise RuntimeError(f"Unable to sample a positive processing time for server {params.get('label')}.")
    return lambda u: np.maximum(ppf(p0 + (1.0 - p0) * u) + shift, 1e-9)

def _merge(windows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sorted windows with the touching ones joined."""
    merged = []
    for s, e in sorted(windows):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged