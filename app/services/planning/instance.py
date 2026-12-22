"""
Planning instance: the data shared by the sizing and the rostering model.

    inst = Instance(arrivals, server_registry, service_hours=("04:00", "21:40"))
    budget_ratio(inst, hours_week)          beta of the paper, before any solver
    hours_for_ratio(inst, 1.05)             the weekly budget of hours that gives a budget ratio

Grid. arrivals is the DataFrame days x slots of preprocessing.get_flights (index = days, columns = slot start as time of
day). The model horizon goes from the first slot with arrivals or with required service (over all the days) to midnight:
the earlier slots are dropped. `off` is the first slot of the model on the day grid; every slot index of the planning
package (inst.a, inst.service, the columns of the models) is on the model grid, slot 0 = slot `off` of the day.

Lanes. The lanes of the registry, in priority order, grouped by rate, service-time distribution and staff per lane: the
lanes of a group are interchangeable (LaneGroup).
"""
import dataclasses
from typing import Optional

import numpy as np
import pandas as pd

from app.services.results import service_slots
from app.services.simulator.fast_simulator import law_key
from app.services.utils import (get_processing_rate_by_label, mean_processing_rate, mean_staff_per_lane,
                                sort_labels_by_priority, staff_per_lane)


@dataclasses.dataclass(frozen=True)
class LaneGroup:
    """Interchangeable lanes: same rate, same service-time distribution, same staff per lane."""
    labels: tuple        # lanes of the group, priority order
    mu: float            # pax per slot of each lane (mu_g)
    sigma: int           # staff on duty needed by an open lane (sigma_g)

    @property
    def K(self) -> int:
        return len(self.labels)

class Instance:
    """
    Days, slots, arrivals, lanes and service hours (see the module docstring).
        days, N          days of the horizon
        T, off           slots of the model, first slot of the model on the day grid
        delta            slot length [h]; slot_minutes = the same in minutes
        tod              start of every slot of the model, as time of day
        a                (N, T) expected arrivals per slot
        service          (N, T) True in the slots in which at least one lane must be open
        labels, rates    lanes in priority order, {lane: pax per slot}
        groups           [LaneGroup], ordered by the priority of their first lane
        mu_bar           mean rate of a lane [pax per slot], weighted by priority (paper, Equation mubar)
        sigma_bar        mean staff per lane, weighted in the same way
    """

    def __init__(self, arrivals: pd.DataFrame, server_registry: dict, service_hours=None):
        if not isinstance(arrivals, pd.DataFrame) or not isinstance(arrivals.columns, pd.TimedeltaIndex):
            raise TypeError("arrivals must be a DataFrame days x time of day (preprocessing.arrivals_by_day)")
        a_full = arrivals.to_numpy(float)
        if (a_full < 0).any():
            raise ValueError("arrivals must be non-negative")
        if not (a_full > 0).any():
            raise ValueError("no arrivals")
        self.arrivals = arrivals.astype(float)
        self.days = list(arrivals.index)
        self.server_registry = server_registry
        self.service_hours = service_hours

        # grid: from the first slot with arrivals or required service (over all the days) to midnight
        tod_full = pd.TimedeltaIndex(arrivals.columns)
        self.slot_minutes = float((tod_full[1] - tod_full[0]) / pd.Timedelta(minutes=1))
        self.delta = self.slot_minutes / 60.0
        required = service_slots(service_hours, self.days, tod_full)
        off = int(np.flatnonzero(a_full.sum(axis=0) > 0)[0])
        if any(required.values()):
            off = min(off, min(min(v) for v in required.values() if v))
        self.off = off
        self.tod = tod_full[off:]
        self.a = a_full[:, off:]
        self.N, self.T = self.a.shape
        self.service = np.zeros((self.N, self.T), dtype=bool)
        for n, day in enumerate(self.days):
            self.service[n, [t - off for t in required[day]]] = True

        # lanes, grouped
        params_of = {str(p.get("label", k)): p for k, p in server_registry.items()}
        rates, _ = get_processing_rate_by_label(server_registry, self.slot_minutes)
        self.labels = [str(lab) for lab in sort_labels_by_priority(server_registry)]
        self.rates = {lab: float(rates[lab]) for lab in self.labels}
        groups = {}
        for lab in self.labels:
            p = params_of[lab]
            groups.setdefault((round(self.rates[lab], 9), law_key(p), staff_per_lane(p)), []).append(lab)
        self.groups = [LaneGroup(tuple(labs), float(mu), int(sigma)) for (mu, _, sigma), labs in groups.items()]
        self.mu_bar = mean_processing_rate(server_registry) * self.delta
        self.sigma_bar = mean_staff_per_lane(server_registry)

    @property
    def G(self) -> int:
        return len(self.groups)

    @property
    def M(self) -> int:
        """Number of lanes."""
        return len(self.labels)

    @property
    def pax(self) -> float:
        """Expected passengers of the horizon."""
        return float(self.a.sum())

    def slot(self, time) -> int:
        """Slot of the model grid that starts at `time` ("HH:MM", "24:00" or Timedelta of the day). Error if not on the grid."""
        td = pd.Timedelta(hours=24) if time == "24:00" else (
            pd.Timedelta(f"{time}:00") if isinstance(time, str) else pd.Timedelta(time))
        s = (td - self.tod[0]) / pd.Timedelta(minutes=self.slot_minutes)
        if abs(s - round(s)) > 1e-9:
            raise ValueError(f"{time} is not the start of a {self.slot_minutes:g}-minute slot")
        return int(round(s))

    def time(self, slot: int) -> pd.Timedelta:
        """Time of day at which slot `slot` of the model grid starts (slot T = midnight)."""
        return self.tod[0] + slot * pd.Timedelta(minutes=self.slot_minutes)


# -- budget ratio
def budget_ratio(inst: Instance, hours_week: Optional[float] = None, hours_day: Optional[float] = None,
                 eta: float = 1.0) -> float:
    """
    beta of the paper: capacity that the budgets can provide / total demand. A budget that is not given is infinite.
        U_bar = min{H_week, N min{H_day, delta eta M T}} / (delta eta)      lane-slots the budgets allow
        beta  = mu_bar U_bar / sum(a)
    eta = 1 for the sizing model (budgets in lane-hours), sigma_bar for the rostering model (budgets in staff-hours).
    The models have it as model.budget_ratio.
    """
    lanes_day = inst.delta * eta * inst.M * inst.T                        # hours of all the lanes open all day
    h_day = lanes_day if hours_day is None else min(float(hours_day), lanes_day)
    h_week = inst.N * h_day if hours_week is None else min(float(hours_week), inst.N * h_day)
    return inst.mu_bar * h_week / (inst.delta * eta) / inst.pax


def hours_for_ratio(inst: Instance, ratio: float, eta: float = 1.0) -> float:
    """
    Weekly budget of hours whose budget ratio is `ratio`, without daily budget: the inverse of budget_ratio.
    eta as in budget_ratio (1 = lane-hours, inst.sigma_bar = staff-hours).
    """
    hours = ratio * inst.pax * inst.delta * eta / inst.mu_bar
    if hours > inst.N * inst.delta * eta * inst.M * inst.T + 1e-9:
        raise ValueError(f"ratio {ratio} needs more hours than all the lanes open all the time")
    return float(hours)
