"""
Result of every scheduler: the DP-MILP-DP pipeline (security_class.SecurityPlanner.run), the integrated weekly MILP
(milp.solve_weekly_milp) and the simulated annealing (simulated_annealing.simulated_annealing). All of them return a
ScheduleResult made by build_result, so fields and columns are the same whatever the method. The metrics of a result
(coverage, fluid queue, curves and grids for the plots, table of days) are in schedule_metrics.

A method only produces its windows, (day, lane, start slot, length in slots); build_result derives the rest from them and
from the arrivals.

    method       "pipeline", "milp", "annealing"
    windows      DataFrame, one row per window, the fixed lane included:
                 day, lane, length_h, start, end, start_slot, length_slots, fixed
                 slots on the day grid of the arrivals (security_class.arrivals_by_day: slot 0 = midnight)
    schedules    {day: {lane: [(start, end), ...]}}, every lane of `labels`, empty list if never open
                 (the format of utils.server_schedule_to_intervals and of the simulator)
    df_curves    {day: DataFrame} on the day grid: time, demand (pax per slot), processing (pax per slot the open lanes can
                 serve), servers (open lanes, in priority order). No queue: the queue depends on the drain assumption and
                 is computed by schedule_metrics.fluid_curves
    labels       lane labels in priority order, the fixed lane first
    rates        {lane: pax per slot}, same order as labels
    lengths      allowed window lengths [h]
    bin_minutes  slot length [min]
    fixed_label  label of the fixed lane, None if there is none
    info         what the method reports about its own run. Always: status, solve_seconds, gap (nan if it does not apply);
                 then the keys of the method (see its docstring)
    extras       objects of one method only (pipeline: demand grids and allocation)
"""
import dataclasses
import datetime as dt
from typing import Iterable, Optional

import numpy as np
import pandas as pd

WINDOW_COLUMNS = ["day", "lane", "length_h", "start", "end", "start_slot", "length_slots", "fixed"]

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
    fixed_label: Optional[str]
    info: dict
    extras: dict = dataclasses.field(default_factory=dict)

    @property
    def days(self) -> list:
        return list(self.df_curves)

    @property
    def windows_by_day(self) -> dict:
        """day -> {length [h]: windows opened that day}, the fixed lane left out (it does not use the budgets)."""
        lengths = np.array(self.lengths, dtype=float)
        out = {day: {h: 0 for h in self.lengths} for day in self.days}
        for w in self.windows[~self.windows["fixed"]].itertuples(index=False):
            out[w.day][self.lengths[int(np.argmin(np.abs(lengths - w.length_h)))]] += 1
        return out

    @property
    def windows_by_length(self) -> dict:
        """{length [h]: windows opened over all the days}: what length_total limits."""
        by_day = self.windows_by_day
        return {h: sum(d[h] for d in by_day.values()) for h in self.lengths}

    @property
    def windows_total(self) -> int:
        """Windows opened over all the days and lengths, the fixed lane left out."""
        return int((~self.windows["fixed"]).sum())

# -- shared by the methods
def first_fit(windows, labels) -> dict:
    """Windows [(start, length)] of interchangeable lanes -> {lane: windows}; first fit by start time is exact on intervals."""
    free_at, out = {r: -1 for r in labels}, {r: [] for r in labels}
    for s, l in sorted(windows, key=lambda w: (w[0], -w[1])):
        r = next((r for r in labels if free_at[r] <= s), None)
        if r is None:
            raise ValueError(f"more windows open at slot {s} than lanes {list(labels)}")
        out[r].append((s, l))
        free_at[r] = s + l
    return out

def slots_between(tod: pd.TimedeltaIndex, lo, hi) -> tuple:
    """
    (start_slot, length_slots) of the slots of the day grid `tod` that start in [lo, hi): how every method puts the fixed
    lane on the grid.
    """
    on = np.flatnonzero(np.asarray((tod >= lo) & (tod < hi)))
    if not on.size:
        raise ValueError(f"operating hours [{lo}, {hi}) contain no slot of the day grid")
    return int(on[0]), int(on[-1] - on[0] + 1)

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
    """{day: slots of the service hours in which no lane (fixed lane included) is open}: 0 everywhere = the service is covered."""
    req = service_slots(service_hours, res.days, pd.TimedeltaIndex(res.df_curves[res.days[0]]["time"] - res.days[0]))
    return {day: int(sum(1 for t in req[day] if not res.df_curves[day]["servers"].iloc[t])) for day in res.days}

def build_result(method: str, arrivals: pd.DataFrame, rates: dict, windows: Iterable, lengths,
                 fixed_label: Optional[str] = None, info: Optional[dict] = None, extras: Optional[dict] = None,
                 days: Optional[list] = None) -> ScheduleResult:
    """
    The only constructor of ScheduleResult.

    arrivals    DataFrame days x slots on the day grid (security_class.arrivals_by_day)
    rates       {lane: pax per slot}, priority order, the fixed lane first
    windows     iterable of (day, lane, start_slot, length_slots), slots on the day grid, the fixed lane included
    lengths     allowed window lengths [h]
    days        days of the result, in order (default: every day of the arrivals)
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
    fixed_label = None if fixed_label is None else str(fixed_label)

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
                         start_slot=s, length_slots=l, fixed=lane == fixed_label, _d=day_pos[day], _r=lane_pos[lane]))
    win = pd.DataFrame(rows, columns=WINDOW_COLUMNS + ["_d", "_r"])
    win = win.sort_values(["_d", "_r", "start_slot"]).drop(columns=["_d", "_r"]).reset_index(drop=True)
    win["fixed"] = win["fixed"].astype(bool)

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
                          fixed_label=fixed_label, info=info, extras=dict(extras or {}))