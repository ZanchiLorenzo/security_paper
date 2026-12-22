"""
Simulator of a whole horizon (several days) in one parallel run. Copy of SecuritySimulator:
it reuses its worker (single_scenario_worker), its task (SimulationTask) and its result (SimulatorResults).

What changes with respect to SecuritySimulator:
  - flight_demand and intervals are those of all the days. The intervals of different days are not contiguous with each other,
    so they are grouped by day: validation and simulation start are per day, as in the single-day runs;
  - run() generates the scenarios of every day (same rule as the single-day run: generate_scenarios(flights of the day, n, base_seed)),
    builds one list of tasks (day, scenario) and runs all of them in one process pool;
  - the results are returned per day, {day: SimulatorResults}, each equal to what SecuritySimulator returns for that day.

    sim = SecurityWeekSimulator(flight_demand, intervals_of_week(schedules), server_registry, drain_rate=drain_rate)
    out = sim.run(n_scenarios=n_scenarios, n_workers=6, timebin=5, base_seed=base_seed)     # {day: SimulatorResults}
    out[day].df_timeline, out[day].kpis_dict
"""
import concurrent.futures
import dataclasses
import logging
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

import app.services.simulator.metrics as metrics
from app.services.entities import Flight, Interval
from app.services.arrival_processing.samplers import ArrivalGenerator
from app.services.security_class import SimulationTask, SimulatorResults, single_scenario_worker
from app.services.utils import server_schedule_to_intervals, validate_intervals

logger = logging.getLogger(__name__)

def intervals_of_week(schedules: dict) -> list[Interval]:
    """{day: {lane: [(start, end), ...]}} (schedules of a planner or of the MILP) -> flat list of Interval of all the days."""
    return [iv for sched in schedules.values()
            for iv in server_schedule_to_intervals({lab: ivs for lab, ivs in sched.items() if ivs})]

@dataclasses.dataclass(frozen=True)
class DaySimulationTask(SimulationTask):
    """A SimulationTask that knows its day: one task = one scenario of one day."""
    day: pd.Timestamp

class SecurityWeekSimulator:
    """
    flight_demand : list of Flight of all the days (each with its arrival_sampler); a flight belongs to the day of its departure.
    intervals     : list of Interval of all the days (see intervals_of_week); an interval belongs to the day of its start.
                    The days of the flights and of the intervals must be the same.
    server_registry, drain_rate : as in SecuritySimulator.
    """

    def __init__(self, flight_demand: list[Flight], intervals: list[Interval], server_registry: dict[str, dict],
                 drain_rate: Optional[float] = None):
        if not isinstance(flight_demand, list) or not flight_demand:
            raise ValueError("Flight demand must be a non-empty list.")
        missing_sampler = [f.flight_key for f in flight_demand if f.arrival_sampler is None]
        if missing_sampler:
            raise ValueError(f"Flights missing arrival_sampler: {missing_sampler[:5]}")
        if not isinstance(intervals, list) or not intervals:
            raise ValueError("Intervals must be a non-empty list.")
        if not isinstance(server_registry, dict) or not server_registry:
            raise ValueError("Server registry must be a non-empty dictionary.")

        flights_by_day, intervals_by_day = defaultdict(list), defaultdict(list)
        for f in flight_demand:
            flights_by_day[pd.Timestamp(f.departure_dt).normalize()].append(f)
        for iv in intervals:
            intervals_by_day[pd.Timestamp(iv.start).normalize()].append(iv)
        if set(flights_by_day) != set(intervals_by_day):
            only_f = sorted(d.date() for d in set(flights_by_day) - set(intervals_by_day))
            only_i = sorted(d.date() for d in set(intervals_by_day) - set(flights_by_day))
            raise ValueError(f"days with flights but no intervals: {only_f}; days with intervals but no flights: {only_i}")

        self.days = sorted(flights_by_day)
        self.flights_by_day = dict(flights_by_day)
        self.intervals_by_day = {d: validate_intervals(intervals_by_day[d], require_contiguous=True) for d in self.days}
        self.server_registry = server_registry
        self.drain_rate = drain_rate

    def run(self, n_scenarios: int, n_workers: int, timebin: int, base_seed: int) -> dict[pd.Timestamp, SimulatorResults]:
        tasks = self._build_tasks(n_scenarios, timebin, base_seed)
        logger.info(f"[SecurityWeekSimulator] {len(tasks)} tasks ({len(self.days)} days x {n_scenarios} scenarios), {n_workers} workers")

        chunk = max(1, len(tasks) // (4 * n_workers))                      # a few tasks per message to the workers
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(single_scenario_worker, tasks, chunksize=chunk))
        if len(results) != len(tasks):
            raise RuntimeError("Number of simulation results does not match number of tasks.")

        results_by_day = defaultdict(list)                                 # executor.map keeps the order of the tasks
        for task, res in zip(tasks, results):
            results_by_day[task.day].append(res)
        return {day: self._day_results(day, results_by_day[day], n_scenarios, base_seed) for day in self.days}

    def _build_tasks(self, n_scenarios: int, timebin: int, base_seed: int) -> list[DaySimulationTask]:
        """One task per (day, scenario). The scenarios of a day are those of the single-day run (same flights, same seed)."""
        tasks = []
        for day in self.days:
            scenarios = ArrivalGenerator().generate_scenarios(
                flight_demand=self.flights_by_day[day], n_scenarios=n_scenarios, base_seed=base_seed)
            intervals = self.intervals_by_day[day]
            start_dt = self._start_dt(scenarios, intervals, timebin)
            tasks += [DaySimulationTask(scenario_id=sid, arrival_scenario=sc, intervals=intervals,
                                        server_registry=self.server_registry, timebin=timebin, start_dt=start_dt,
                                        drain_rate=self.drain_rate, day=day)
                      for sid, sc in scenarios.items()]
        return tasks

    @staticmethod
    def _start_dt(scenarios: dict, intervals: list[Interval], timebin: int):
        """Simulation start of a day: first arrival or first opening, floored to the time bin."""
        first = min(iv.start for iv in intervals)
        arrivals = [p.arrival_dt for sc in scenarios.values() for p in sc.passengers]
        if arrivals:
            first = min(min(arrivals), first)
        return pd.Timestamp(first).floor(f"{timebin}min").to_pydatetime()

    def _day_results(self, day, results: list[dict], n_scenarios: int, base_seed: int) -> SimulatorResults:
        """Timeline (percentiles over the scenarios) and KPIs of one day."""
        meta = dict(date=pd.Timestamp(day), base_seed=base_seed, n_scenarios=n_scenarios)
        timeline = _with_metadata(_aggregate_timelines(results).sort_values("time_bin").reset_index(drop=True), meta)
        pax = [r["df_pax"] for r in results if not r["df_pax"].empty]
        if not pax:
            return SimulatorResults(df_timeline=timeline, kpis_dict={})
        df_pax = _with_metadata(pd.concat(pax, ignore_index=True).sort_values(["scenario_id", "arrival_dt"]).reset_index(drop=True), meta)
        return SimulatorResults(df_timeline=timeline, kpis_dict=metrics.wait_metrics(df_pax, self.intervals_by_day[day]))

def _with_metadata(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Adds the columns of the run (date, base_seed, n_scenarios) in front."""
    df = df.assign(**meta)
    return df[list(meta) + [c for c in df.columns if c not in meta]]

def _aggregate_timelines(results: list[dict]) -> pd.DataFrame:
    """Timelines of the scenarios of a day -> one row per time bin with mean / median / percentiles over the scenarios."""
    all_timelines = pd.concat([r["df_timeline"] for r in results], ignore_index=True)
    pct = lambda q: (lambda x: np.percentile(x, q))
    stats = [("mean", "mean"), ("median", "median"), ("p5", pct(5)), ("p25", pct(25)), ("p75", pct(75)), ("p95", pct(95))]

    agg = {col: [(f"{col}_{suffix}", fn) for suffix, fn in stats]
           for col in ["arrival_rate", "processing_rate", "queue_length", "occupied_servers", "expected_qtime_min"]}
    agg["utilization_avg_pct"] = [("utilization_median_pct", "median"), ("utilization_p5_pct", pct(5)),
                                  ("utilization_p25_pct", pct(25)), ("utilization_p75_pct", pct(75)),
                                  ("utilization_p95_pct", pct(95))]
    for col in ("capacity", "service_rate", "theoretical_processing_rate"):
        agg[col] = [(col, "first")]

    named = {name: pd.NamedAgg(column=col, aggfunc=fn) for col, funcs in agg.items() for name, fn in funcs}
    return all_timelines.groupby("time_bin", as_index=False).agg(**named)