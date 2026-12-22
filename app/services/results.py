"""
Result of every solution method (planning.methods: queue minimization and coverage maximization; planning.annealing) on
either planning model (planning.models: sizing and rostering). All of them return a ScheduleResult made by build_result, so
fields and columns are the same whatever the model and the method. The metrics of a result (coverage, fluid queue, curves
and grids for the plots, table of days) are in schedule_metrics.

A method only produces the opening windows of the lanes, (day, lane, start slot, length in slots); build_result derives the
rest from them and from the arrivals. In the sizing model the windows are those of the model; in the rostering model they
are the intervals in which each lane is open, derived from the open lanes of every slot.

    method       "queue", "coverage", "annealing" (older results: "pipeline", "milp", "milp_cov")
    model        "sizing" or "rostering"
    windows      DataFrame, one row per window (rostering: per opening interval of a lane)
                 slots on the day grid of the arrivals
    schedules    {day: {lane: [(start, end), ...]}}, every lane of `labels`, empty list if never open
                 (the format of utils.server_schedule_to_intervals and of the simulator)
    df_curves    {day: DataFrame} on the day grid: time, demand (pax per slot), processing (pax per slot the open lanes can
                 serve), servers (open lanes, in priority order). No queue: the queue depends on the drain assumption and
                 is computed by schedule_metrics.fluid_curves
    labels       lane labels in priority order
    rates        {lane: pax per slot}, same order as labels
    lengths      allowed window lengths [h] (rostering: the durations of the shifts)
    bin_minutes  slot length [min]
    info         what the method reports about its own run. Always: status, solve_seconds, gap (nan if it does not apply);
                 then the keys of the method (see its docstring)
    extras       objects of one method only; planning methods: "counts" = (days, columns) decisions of the model
    shifts       rostering only: DataFrame, one row per (day, shift) worked: day, shift, start, end, breaks ([(start,
                 end)] of the breaks), paid_h, full_time, staff (number of staff on that shift); None for sizing
"""
import dataclasses
import datetime as dt
from typing import Iterable, Optional

import numpy as np
import pandas as pd

WINDOW_COLUMNS = ["day", "lane", "length_h", "start", "end", "start_slot", "length_slots"]

@dataclasses.dataclass(eq=False)
class ScheduleResult:
    """Opening windows of the lanes over the horizon, whatever the method that made them (see the module docstring)."""
    method: str
    windows: pd.DataFrame
    schedules: dict
    df_curves: dict
    labels: list
    rates: dict
    lengths: tuple
    bin_minutes: float
    info: dict
    extras: dict = dataclasses.field(default_factory=dict)
    model: str = "sizing"
    shifts: Optional[pd.DataFrame] = None

    @property
    def days(self) -> list:
        return list(self.df_curves)

    @property
    def windows_by_day(self) -> dict:
        """day -> {length [h]: windows opened that day}"""
        lengths = np.array(self.lengths, dtype=float)
        out = {day: {h: 0 for h in self.lengths} for day in self.days}
        for w in self.windows.itertuples(index=False):
            out[w.day][self.lengths[int(np.argmin(np.abs(lengths - w.length_h)))]] += 1
        return out

    @property
    def windows_by_length(self) -> dict:
        """{length [h]: windows opened over all the days}: what length_total limits."""
        by_day = self.windows_by_day
        return {h: sum(d[h] for d in by_day.values()) for h in self.lengths}

    @property
    def windows_total(self) -> int:
        """Windows opened over all the days and lengths"""
        return int(len(self.windows))

# -- shared by the methods
def first_fit(windows, labels) -> dict:
    """
    Windows [(start, length)] of interchangeable lanes -> {lane: windows}. `labels` are in priority order, best first.
    The windows are scanned by start slot and, at the same start, the longest first; each one goes to the first lane
    (in priority order) that is free at its start. It fails only if more windows are open in a slot than there are lanes,
    so the choice among the free lanes (here: the priority) does not affect feasibility.
    """
    free_at, out = {r: 0 for r in labels}, {r: [] for r in labels}
    for s, l in sorted(windows, key=lambda w: (w[0], -w[1])):
        r = next((r for r in labels if free_at[r] <= s), None)
        if r is None:
            raise ValueError(f"more windows open at slot {s} than lanes {list(labels)}")
        out[r].append((s, l))
        free_at[r] = s + l
    return out

def _time_of_day(x, day) -> pd.Timedelta:
    """'HH:MM', datetime.time, Timedelta (time of day) or Timestamp (absolute, on `day` or after) -> time from the midnight of day."""
    if isinstance(x, str):
        h, m = x.split(":")[:2]
        return pd.Timedelta(hours=int(h), minutes=int(m))
    if isinstance(x, pd.Timedelta):
        return x
    if hasattr(x, "hour") and not isinstance(x, (pd.Timestamp, dt.datetime)):   # datetime.time
        return pd.Timedelta(hours=x.hour, minutes=x.minute, seconds=x.second)
    return pd.Timestamp(x) - pd.Timestamp(day).normalize()

def service_slots(service_hours, days, tod: pd.TimedeltaIndex) -> dict:
    """
    Slots of the day grid `tod` in which at least one lane must be open (the service hours), for every day of `days`.
        service_hours  None (no service required), (start, end) for every day, or {day: (start, end)} (days missing = none)
                       start / end: "HH:MM", datetime.time, Timedelta (time of day) or Timestamp (absolute)
    A slot is required if it overlaps [start, end); the interval is clipped to the day grid (e.g. an end after midnight).
    Returns {day: sorted list of slots of the day grid}.
    """
    if service_hours is None:
        return {day: [] for day in days}
    step = tod[1] - tod[0]
    per_day = service_hours if isinstance(service_hours, dict) else {day: service_hours for day in days}
    per_day = {pd.Timestamp(d).normalize(): v for d, v in per_day.items()}
    out = {}
    for day in days:
        hours = per_day.get(pd.Timestamp(day).normalize())
        if hours is None:
            out[day] = []
            continue
        lo, hi = _time_of_day(hours[0], day), _time_of_day(hours[1], day)
        if hi <= lo:
            raise ValueError(f"service hours of {pd.Timestamp(day).date()}: end {hours[1]} is not after start {hours[0]}")
        out[day] = [t for t in range(len(tod)) if tod[t] < hi and tod[t] + step > lo]      # slots that overlap [lo, hi)
    return out

def service_gaps(res: "ScheduleResult", service_hours) -> dict:
    """{day: slots of the service hours in which no lane is open}: 0 everywhere = the service is covered."""
    req = service_slots(service_hours, res.days, pd.TimedeltaIndex(res.df_curves[res.days[0]]["time"] - res.days[0]))
    return {day: int(sum(1 for t in req[day] if not res.df_curves[day]["servers"].iloc[t])) for day in res.days}

def build_result(method: str, arrivals: pd.DataFrame, rates: dict, windows: Iterable, lengths,
                 info: Optional[dict] = None, extras: Optional[dict] = None,
                 days: Optional[list] = None, model: str = "sizing",
                 shifts: Optional[pd.DataFrame] = None) -> ScheduleResult:
    """
    The only constructor of ScheduleResult.

    arrivals    DataFrame days x slots on the day grid
    rates       {lane: pax per slot}, priority order
    windows     iterable of (day, lane, start_slot, length_slots), slots on the day grid
    lengths     allowed window lengths [h]
    info        additional information about the result
    extras      additional data about the result
    days        days of the result, in order (default: every day of the arrivals)
    model       "sizing" or "rostering"
    shifts      rostering only: the shifts worked (see the module docstring)
    Checks that every window lies inside the day grid and that the windows of a lane do not overlap.
    """
    tod = pd.TimedeltaIndex(arrivals.columns)
    step = tod[1] - tod[0]
    bin_minutes = float(step / pd.Timedelta(minutes=1))
    T = len(tod)
    days = list(arrivals.index) if days is None else list(days)
    day_pos = {d: n for n, d in enumerate(days)}
    rates = {str(k): float(v) for k, v in rates.items()}
    labels = list(rates)
    lane_pos = {lab: i for i, lab in enumerate(labels)}

    # windows table, sorted by day, lane (priority order) and start
    rows = []
    for day, lane, s, l in windows:
        lane, s, l = str(lane), int(s), int(l)
        if day not in day_pos:
            raise ValueError(f"window on {day}, which is not a day of the result")
        if lane not in lane_pos:
            raise ValueError(f"window on lane {lane!r}, which is not in rates")
        if l < 1 or s < 0 or s + l > T:
            raise ValueError(f"day {day}, lane {lane!r}: window [{s}, {s + l}) is outside the day grid (T={T})")
        start = pd.Timestamp(day) + tod[s]
        rows.append(dict(day=day, lane=lane, length_h=l * bin_minutes / 60.0, start=start, end=start + l * step,
                         start_slot=s, length_slots=l, _d=day_pos[day], _r=lane_pos[lane]))
    win = pd.DataFrame(rows, columns=WINDOW_COLUMNS + ["_d", "_r"])
    win = win.sort_values(["_d", "_r", "start_slot"]).drop(columns=["_d", "_r"]).reset_index(drop=True)

    # schedule and curves of every day
    schedules, curves = {}, {}
    rate_vec = np.array([rates[lab] for lab in labels])
    for day in days:
        is_open = np.zeros((len(labels), T), dtype=bool)
        sched = {lab: [] for lab in labels}
        for w in win[win["day"] == day].itertuples(index=False):
            r, s, l = lane_pos[w.lane], int(w.start_slot), int(w.length_slots)
            if is_open[r, s:s + l].any():
                raise ValueError(f"day {day}, lane {w.lane!r}: overlapping windows")
            is_open[r, s:s + l] = True
            sched[w.lane].append((w.start, w.end))
        schedules[day] = sched
        curves[day] = pd.DataFrame(dict(
            time=pd.Timestamp(day) + tod,
            demand=arrivals.loc[day].to_numpy(float),
            processing=rate_vec @ is_open,
            servers=[tuple(labels[r] for r in np.flatnonzero(is_open[:, t])) for t in range(T)]))

    info = {"status": "ok", "solve_seconds": float("nan"), "gap": float("nan"), **(info or {})}
    return ScheduleResult(method=method, windows=win, schedules=schedules, df_curves=curves, labels=labels, rates=rates,
                          lengths=tuple(sorted(float(h) for h in lengths)), bin_minutes=bin_minutes,
                          info=info, extras=dict(extras or {}), model=model, shifts=shifts)