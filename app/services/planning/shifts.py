"""
Shifts of the rostering model (paper, set J): start and end slot, full-time or part-time, optional break.

    shifts = enumerate_shifts(inst, durations={8: True, 4: False}, step_minutes=30,
                              part_time_starts=("05:00", "10:00"), breaks={8: (30, [3.5, 4.0])})
    shift = make_shift(inst, "06:00", "14:00", full_time=True, breaks=[("10:00", "10:30")])

All the rules on the shifts (start times, durations, breaks, when part-time shifts can be worked) are encoded in the
enumeration: a shift that violates them is simply not in the list. Slots are on the model grid of the instance.
"""
import dataclasses
from typing import Optional

import numpy as np
import pandas as pd

from app.services.planning.instance import Instance


@dataclasses.dataclass(frozen=True)
class Shift:
    """
    A shift type: the staff working it are at work in the slots [start, end) except those of `breaks`.
        start, end   first slot and slot after the last one (model grid)
        full_time    counts for the minimum number of full-time shifts
        breaks       slots in [start, end) in which the staff are not at work (they are paid)
        name         e.g. "06:00-14:00 FT b10:00"
    """
    start: int
    end: int
    full_time: bool
    breaks: tuple = ()
    name: str = ""

    def __post_init__(self):
        if not 0 <= self.start < self.end:
            raise ValueError(f"shift {self.name}: start {self.start} and end {self.end} are not a valid interval")
        if any(not self.start <= b < self.end for b in self.breaks):
            raise ValueError(f"shift {self.name}: the breaks must be inside the shift")

    @property
    def paid(self) -> int:
        """Paid length in slots, from the start to the end (breaks included)."""
        return self.end - self.start

    def cover(self, T: int) -> np.ndarray:
        """(T,) True in the slots in which the staff of the shift are at work (alpha_{j,t} of the paper)."""
        c = np.zeros(T, dtype=bool)
        c[self.start:self.end] = True
        c[list(self.breaks)] = False
        return c


def _hhmm(inst: Instance, slot: int) -> str:
    minutes = int(round(inst.time(slot) / pd.Timedelta(minutes=1)))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _name(inst: Instance, start: int, end: int, full_time: bool, breaks) -> str:
    name = f"{_hhmm(inst, start)}-{_hhmm(inst, end)} {'FT' if full_time else 'PT'}"
    return name + (f" b{_hhmm(inst, min(breaks))}" if breaks else "")


def make_shift(inst: Instance, start: str, end: str, full_time: bool, breaks=(), name: Optional[str] = None) -> Shift:
    """One shift from clock times ("HH:MM"; end may be "24:00"); breaks = [(start, end), ...] of clock times."""
    s, e = inst.slot(start), inst.slot(end)
    if s < 0 or e > inst.T:
        raise ValueError(f"shift {start}-{end} is outside the model horizon ({_hhmm(inst, 0)}-24:00)")
    b = tuple(t for bs, be in breaks for t in range(inst.slot(bs), inst.slot(be)))
    return Shift(s, e, bool(full_time), b, name or _name(inst, s, e, full_time, b))


def enumerate_shifts(inst: Instance, durations: dict, step_minutes: float = 30, starts: Optional[tuple] = None,
                     part_time_starts: Optional[tuple] = None, breaks: Optional[dict] = None) -> list:
    """
    Every shift that the rules allow.
        durations         {hours: full_time}, e.g. {8: True, 4: False}
        step_minutes      minutes between two consecutive start times (a multiple of the slot)
        starts            ("HH:MM", "HH:MM"): first and last allowed start; None = any start in the model horizon
        part_time_starts  ("HH:MM", "HH:MM"): allowed starts of the part-time shifts (e.g. only in the morning); None = as
                          the full-time ones
        breaks            {hours: (break_minutes, [offsets in hours from the start])}: the shifts of that duration have one
                          break; each offset gives a separate shift type. None = no breaks
    A shift must end by midnight. Returns a list of Shift, ordered by duration, start and break.
    """
    step = step_minutes / inst.slot_minutes
    if abs(step - round(step)) > 1e-9 or step < 1:
        raise ValueError(f"step_minutes must be a multiple of the {inst.slot_minutes:g}-minute slot")
    step = int(round(step))

    def slots(hours):
        x = hours * 60.0 / inst.slot_minutes
        if abs(x - round(x)) > 1e-9:
            raise ValueError(f"{hours} h is not a whole number of {inst.slot_minutes:g}-minute slots")
        return int(round(x))

    def window(w):
        return (0, inst.T) if w is None else (max(0, inst.slot(w[0])), min(inst.T, inst.slot(w[1])))

    out = []
    for hours, full_time in sorted(durations.items()):
        length = slots(hours)
        lo, hi = window(starts if full_time or part_time_starts is None else part_time_starts)
        if not full_time and part_time_starts is not None and starts is not None:
            lo, hi = max(lo, window(starts)[0]), min(hi, window(starts)[1])
        variants = [()]
        if breaks and hours in breaks:
            minutes, offsets = breaks[hours]
            b_len = slots(minutes / 60.0)
            variants = [tuple(range(slots(o), slots(o) + b_len)) for o in offsets]
            if any(b and b[-1] >= length for b in variants):
                raise ValueError(f"a break of the {hours} h shifts ends after the end of the shift")
        first = lo + (-(inst.off + lo)) % step                           # first start on the clock grid (e.g. :00, :30)
        for s in range(first, hi + 1, step):
            if s + length > inst.T:
                break
            for v in variants:
                b = tuple(s + k for k in v)
                out.append(Shift(s, s + length, bool(full_time), b, _name(inst, s, s + length, full_time, b)))
    if not out:
        raise ValueError("no shift fits the rules and the model horizon")
    return out
