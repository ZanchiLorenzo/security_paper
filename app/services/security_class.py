import dataclasses
import datetime as dt
import logging
import math
import time
from typing import Optional, Sequence, Union
import pandas as pd
import numpy as np
import concurrent.futures

from app.services.utils import (sort_labels_by_priority, get_processing_rate_by_label, mean_processing_rate,
                                validate_intervals, _fixed_lane)
from app.services.coverage_dp import (
    MultiAllocation, solve_coverage_batch_multi, allocate_milp, solve_allocated_multi, 
    effective_grid
)
from app.services.results import ScheduleResult, build_result, slots_between, service_slots

from app.services.entities import  Interval, Flight, Passenger
from app.services.simulator.simulation import QueueSimulationSinglequeue
from app.services.samplers import ArrivalScenario, ArrivalGenerator
import app.services.simulator.metrics as metrics

logger = logging.getLogger(__name__)

# Arrivals and demand grids
def arrivals_by_day(arrivals: pd.Series) -> pd.DataFrame:
    """
    Expected pax per slot over several days (Series with a regular DatetimeIndex, e.g. what preprocessing.get_flights returns)
    -> DataFrame days x slots on a full-day grid: index = day, columns = slot start as time of day (TimedeltaIndex),
    missing slots = 0.
    """
    step = arrivals.index[1] - arrivals.index[0]
    day = arrivals.index.normalize()
    df = pd.DataFrame({"day": day, "tod": arrivals.index - day, "pax": arrivals.to_numpy(float)})
    out = df.pivot_table(index="day", columns="tod", values="pax", aggfunc="sum")
    slots = pd.to_timedelta(np.arange(int(pd.Timedelta(days=1) / step)) * (step / pd.Timedelta(minutes=1)), unit="min")
    return out.reindex(columns=slots).fillna(0.0)

def arrivals_to_demand_grid(arrivals, mean_processing_rate: float, bin_minutes: float = 15.0, n_rows: Optional[int] = None) -> np.ndarray:
    """
    Demand grid for the coverage DP of one day: arrivals split in unit-capacity layers, D[r, t] in [0, 1] = share of the r-th
    counter-bin needed in slot t, with every counter processing the mean rate.

    arrivals             : (T,) pax arriving in each bin
    mean_processing_rate : pax per hour processed by one counter
    n_rows               : number of rows R of the grid (default: the rows the day needs); extra rows are empty, demand beyond
                           R rows is dropped
    returns D            : (R, T), D[r, t] = clip(a_t / pax_per_counter_bin - r, 0, 1)
    """
    a = np.asarray(arrivals, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("arrivals must be (T,)")
    if mean_processing_rate <= 0 or bin_minutes <= 0:
        raise ValueError("mean_processing_rate and bin_minutes must be > 0")
    rho = a / (mean_processing_rate * (bin_minutes / 60.0))
    if n_rows is None:
        n_rows = int(np.ceil(rho.max() - 1e-9)) if a.size else 0
    if n_rows == 0:
        raise ValueError("no arrivals: the demand grid would be empty")
    return np.clip(rho[None, :] - np.arange(n_rows)[:, None], 0.0, 1.0)

def slotwise_coverage(demand, processing) -> float:
    """
    "True" coverage of a schedule: sum_t min(arrivals_t, capacity_t) / sum_t arrivals_t, capacity of the open lanes pooled
    (any lane serves any passenger). demand / processing: pax per bin, the columns of df_curves.
    """
    d = np.asarray(demand, dtype=np.float64)
    p = np.asarray(processing, dtype=np.float64)
    total = float(d.sum())
    return float(np.minimum(d, p).sum() / total) if total > 0 else float("nan")

class SecurityPlanner:
    """
    arrivals        : DataFrame days x slots (arrivals_by_day): expected pax per slot, index = days, columns = slot start as time
                      of day. A Series with a DatetimeIndex is converted with arrivals_by_day. One row = one day, so a single
                      day works the same as several.
    server_registry : {key: {"label", "priority", "dist", ...}}; processing times in minutes
    """
    def __init__(self, arrivals: Union[pd.DataFrame, pd.Series], server_registry: dict[str, dict]):

        # check formats
        if isinstance(arrivals, pd.Series):
            arrivals = arrivals_by_day(arrivals)
        if not isinstance(arrivals, pd.DataFrame) or not isinstance(arrivals.columns, pd.TimedeltaIndex):
            raise TypeError("arrivals must be a DataFrame days x time of day (see arrivals_by_day) or a Series with a DatetimeIndex")
        if (arrivals < 0).any().any():
            raise ValueError("arrivals must be >= 0")
        if not server_registry:
            raise ValueError("server_registry cannot be empty.")

        # days and slots
        self.arrivals = arrivals.astype(float)
        self.days = list(arrivals.index)
        self.tod = arrivals.columns                                 # slot start, as time of day
        self.bin_duration = self._regular_step(self.tod)
        self.bin_minutes = self.bin_duration.total_seconds() / 60.0

        # lanes to optimise (registry), by priority; the fixed lane is separate and enters in run()
        self.server_labels = [str(lab) for lab in sort_labels_by_priority(server_registry)]
        rates, _ = get_processing_rate_by_label(server_registry, self.bin_minutes)
        rates = {str(k): float(v) for k, v in rates.items()}
        self.registry_rates = {lab: rates[lab] for lab in self.server_labels}     # pax per slot, priority order
        self.mean_rate = mean_processing_rate(server_registry)           # pax per hour of an average lane to optimise
        self.rates = dict(self.registry_rates)                   # run() adds the fixed lane in front
        self.demand_grid = {}
        self.results: Optional[ScheduleResult] = None

    def run(self,
            lengths: Sequence[float],
            theta: float,
            length_per_day: Optional[dict] = None,
            length_total: Optional[dict] = None,
            inherit: bool = True,
            fixed_server: Optional[dict] = None,
            time_limit: Optional[float] = None,
            same_windows=None,
            service_hours=None
            ) -> ScheduleResult:
        """
        lengths        : allowed shift lengths in hours, e.g. [2, 3]
        theta          : minimum utilization to open a window, in [0, 1]
        length_per_day : {hours: max shifts of that length on each day}; None = no limit
        length_total   : {hours: max shifts of that length over all the days}; None = no limit
        inherit        : each row is solved on the demand the lower rows left uncovered (see coverage_dp.effective_grid). False: rows independent (plain layers).
        fixed_server   : None = no fixed lane; else the dict of solve_weekly_milp (label, processing_rate, processing_unit,
                         start_time, end_time). Separate from the registry; not part of the allocation (the budgets do not count
                         it): its capacity is taken out of the demand before the layers, and it is added to the schedule.
        same_windows   : WIP
        service_hours  : slots in which at least one lane must be open, as in solve_weekly_milp ((start, end) for every day or
                         {day: (start, end)}, see results.service_slots); None = none. The service is given to the first lane
                         (row 1 of every day): its windows must cover the required slots in which the fixed lane is closed, and
                         they use the budgets like any other window.

        Three steps: (1) value curves of the rows, one DP per day, (2) one MILP for all the days that decides how many
        windows of each length every row of every day gets, (3) positions of the windows, one backtracking per day.
        Row r of a day is lane server_labels[r].

        Returns a ScheduleResult (results.py). info: value (covered demand - theta * open slots of the recovered schedule, in
        lane-slots: the sum of the values of the rows of the backtracking), planned_value (value planned by the allocation
        MILP; value >= planned_value with inherit), theta, inherit. extras: demand_grid and demand_grid_eff
        ({day: (n_rows, T)}), allocation ({day: (n_rows, n_lengths) windows of each length per row}).
        """

        t0 = time.perf_counter()

        # checks formats
        lengths_h = sorted({float(l) for l in lengths})
        if not lengths_h or lengths_h[0] <= 0:
            raise ValueError("lengths must be a non-empty list of positive durations (hours).")
        if not 0 <= theta <= 1:
            raise ValueError("theta must be in [0, 1].")

        # convert lengths and budgets from hours to bins
        bin_hours = self.bin_minutes / 60.0
        cells_of = {h: max(1, math.floor(h / bin_hours + 0.5)) for h in lengths_h}
        lengths_cells = [cells_of[h] for h in lengths_h]
        if len(set(lengths_cells)) < len(lengths_cells):
            raise ValueError(f"lengths {lengths_h} h collapse onto the same number of bins ({lengths_cells}) with {self.bin_minutes:g}-minute bins.")
        per_day_cells = self._budget_in_cells(length_per_day, cells_of, "length_per_day")
        total_cells = self._budget_in_cells(length_total, cells_of, "length_total")

        if same_windows:
            raise NotImplementedError("same_windows is not available in the pipeline yet")

        # fixed lane: capacity per slot, taken out of the demand
        T = len(self.tod)
        fixed_label, fixed_cap = None, np.zeros(T)
        if fixed_server is not None:
            fixed_label, mu_f, lo, hi = _fixed_lane(fixed_server, self.bin_minutes, set(self.server_labels))
            fixed_label = str(fixed_label)
            fixed_slots = slots_between(self.tod, lo, hi)
            fixed_cap[fixed_slots[0]:fixed_slots[0] + fixed_slots[1]] = mu_f
        self.rates = {**({fixed_label: mu_f} if fixed_label else {}), **self.registry_rates}   # priority order

        self.demand_grid, n_rows = self._demand_grids(fixed_cap)
        labels = self.server_labels[:n_rows]
        n_days = len(self.days)
        theta_rows = np.full(n_rows, float(theta))

        # service hours: required slots of row 1 (the first lane) of every day, where the fixed lane is closed
        req_slots = service_slots(service_hours, self.days, self.tod)
        required = {}
        for day in self.days:
            r = np.zeros((n_rows, T), dtype=bool)
            r[0, req_slots[day]] = True
            r[0] &= fixed_cap <= 0
            required[day] = r

        logger.info(f"[SecurityPlanner] running on {n_days} day(s)")

        # (1) value curves of the rows, one DP per day
        curves = [solve_coverage_batch_multi(self.demand_grid[day], lengths_cells, theta_rows, required=required[day])
                  for day in self.days]
        # (2) one MILP for all the days: windows of each length per (day, row), with the two budgets
        alloc = allocate_milp(np.concatenate(curves, axis=0), lengths_cells, n_days=n_days, n_layers=n_rows,
                              length_per_day=per_day_cells, length_total=total_cells, time_limit=time_limit)
        k = alloc.k.reshape(n_days, n_rows, len(lengths_cells))

        # (3) positions of the windows, one backtracking per day, and the outputs of every day
        demand_grid_eff, windows, value = {}, [], 0.0
        for n, day in enumerate(self.days):
            alloc_day = MultiAllocation(k=k[n], lengths=lengths_cells, value=0.0, per_row_value=np.zeros(n_rows))
            sols = solve_allocated_multi(self.demand_grid[day], theta_rows, alloc_day, inherit=inherit, required=required[day])
            demand_grid_eff[day] = effective_grid(self.demand_grid[day], [s.coverage for s in sols]) if inherit else self.demand_grid[day]
            if fixed_label is not None:
                windows.append((day, fixed_label) + fixed_slots)
            for label, sol in zip(labels, sols):
                windows += [(day, label, int(s), int(l)) for s, l in zip(sol.starts, sol.lengths)]
            value += sum(sol.value for sol in sols)

        self.results = build_result(
            "pipeline", self.arrivals, self.rates, windows, lengths_h, fixed_label=fixed_label,
            info=dict(solve_seconds=time.perf_counter() - t0, value=float(value), planned_value=float(alloc.value),
                      theta=float(theta), inherit=bool(inherit), service=service_hours is not None),
            extras=dict(demand_grid=self.demand_grid, demand_grid_eff=demand_grid_eff,
                        allocation={day: k[n] for n, day in enumerate(self.days)}))
        return self.results

    @staticmethod
    def _budget_in_cells(budget: Optional[dict], cells_of: dict, name: str) -> Optional[dict]:
        """{hours: max shifts} -> {bins: max shifts}."""
        if budget is None:
            return None
        unknown = {float(h) for h in budget} - set(cells_of)
        if unknown:
            raise ValueError(f"{name} has lengths {sorted(unknown)} not in lengths={sorted(cells_of)}")
        return {cells_of[float(h)]: int(v) for h, v in budget.items()}

    def _demand_grids(self, fixed_cap: np.ndarray):
        """
        Layers of the load left to the lanes to optimise: rho = (a - capacity of the fixed lane)^+ / mean rate, split in unit
        layers (arrivals_to_demand_grid). Returns ({day: (n_rows, T)}, n_rows), n_rows <= lanes of the registry.
        """
        slot_cap = self.mean_rate * self.bin_minutes / 60.0
        left = np.clip(self.arrivals.to_numpy() - fixed_cap[None, :], 0.0, None)          # (N, T) pax left to the other lanes
        rows_needed = int(np.ceil(left.max() / slot_cap - 1e-9))
        if rows_needed == 0:
            raise ValueError("the fixed lane covers all the demand: there is nothing to optimise")
        n_rows = min(rows_needed, len(self.server_labels))
        if n_rows < rows_needed:
            logger.warning(f"[SecurityPlanner] demand needs up to {rows_needed} lanes but the registry has {n_rows}")
        grids = {day: arrivals_to_demand_grid(left[i], self.mean_rate, self.bin_minutes, n_rows)
                 for i, day in enumerate(self.days)}
        return grids, n_rows

    @staticmethod
    def _regular_step(index: pd.TimedeltaIndex) -> pd.Timedelta:
        if len(index) < 2:
            raise ValueError("arrivals needs at least 2 bins to infer the bin length.")
        steps = np.diff(index.values)
        if not (steps == steps[0]).all():
            raise ValueError("the slots of arrivals must be regular (constant bin length).")
        return pd.Timedelta(steps[0])
    
# -- Simulator over one day --
@dataclasses.dataclass
class SimulatorResults:
    df_timeline: pd.DataFrame
    kpis_dict: dict

@dataclasses.dataclass(frozen=True)
class SimulationTask:
    """
    Represents a single simulation scenario to be run in parallel.
    """
    scenario_id: int                        # unique identifier for the scenario
    arrival_scenario: ArrivalScenario       # arrivals for the task
    intervals: list[Interval]               # intervals for the task
    server_registry: dict                   # server registry containing server processing parameters
    timebin: int                            # used for timeline aggregation
    start_dt: dt.datetime                   # simulation start datetime, used to convert passenger arrival times to relative minutes 
    drain_rate: Optional[float]             # pax per hour served by the drain after the last closure, None = no drain

class SecuritySimulator:
    """
    flight_demand: list of Flight objects representing the flight demand for the simulation.
    intervals: list of Interval objects representing the time intervals for the simulation.
    server_registry: dictionary containing server processing parameters. 
    drain_rate: pax per hour. From the closure of the last server the queue is served at this constant rate (see
                QueueSimulationSinglequeue), whatever the servers that were open. None = no drain: the passengers still
                waiting at the closure are unserved.
    """
    def __init__(
            self, 
            flight_demand: list[Flight],
            intervals: list[Interval], 
            server_registry: dict[str, dict],
            drain_rate: Optional[float] = None
        ):

        # check formats
        if not isinstance(flight_demand, list) or not flight_demand:
            raise ValueError("Flight demand must be a non-empty list.")
        missing_sampler = [f.flight_key for f in flight_demand if f.arrival_sampler is None]
        if missing_sampler:
            raise ValueError(f"Flights missing arrival_sampler: {missing_sampler[:5]}")

        if not isinstance(intervals, list) or not intervals:
            raise ValueError("Intervals must be a non-empty list.")

        if not isinstance(server_registry, dict) or not server_registry:
            raise ValueError("Server registry must be a non-empty dictionary.")
        
        self.flight_demand = flight_demand
        self.intervals = validate_intervals(intervals, require_contiguous=True)
        self.server_registry = server_registry
        self.drain_rate = drain_rate

        operational_days = [pd.Timestamp(flight.departure_dt).normalize() for flight in self.flight_demand]
        self.day = pd.Series(operational_days).mode().iloc[0]

    def run(self, n_scenarios: int, n_workers: int, timebin: int, base_seed: int):

        # generate arrivals for each scenario
        self.arrival_scenarios = ArrivalGenerator().generate_scenarios(
            flight_demand=self.flight_demand,
            n_scenarios=n_scenarios,
            base_seed=base_seed
        )

        self.n_workers = n_workers
        self.timebin = timebin
        self.base_seed = base_seed

        all_arrival_dts = [
            pax.arrival_dt
            for scenario in self.arrival_scenarios.values()
            for pax in scenario.passengers
        ]

        interval_start = min(
            interval.start
            for interval in self.intervals
        )

        if all_arrival_dts:
            simulation_start_dt = min(min(all_arrival_dts), interval_start)
        else:
            simulation_start_dt = interval_start

        simulation_start_dt = (
            pd.Timestamp(simulation_start_dt)
            .floor(f"{self.timebin}min")
            .to_pydatetime()
        )

        # prepare simulation tasks for each scenario
        tasks_list = []

        for scenario_id, arrival_scenario in self.arrival_scenarios.items():
            tasks_list.append(
                SimulationTask(
                    scenario_id=scenario_id,
                    arrival_scenario=arrival_scenario,
                    intervals=self.intervals,
                    server_registry=self.server_registry,
                    timebin=self.timebin,
                    start_dt=simulation_start_dt,
                    drain_rate=self.drain_rate
                )
            )

        self.tasks = tasks_list

        # run the simulations for all scenarios
        self._run_simulations()

        kpis_dict = metrics.wait_metrics(self.df_pax, self.intervals) if not self.df_pax.empty else {}

        return SimulatorResults(
            df_timeline=self.df_timeline,
            kpis_dict=kpis_dict
        )
    
    def _run_simulations(self):

        if not self.tasks:
            empty = self.add_run_metadata(pd.DataFrame())

            self.df_timeline = empty.copy()
            self.df_pax = empty.copy()
            return

        # launch parallel processing for the simulation tasks
        logger.info(f"[SecuritySimulator] {len(self.tasks)} total tasks, {self.n_workers} workers")
        with concurrent.futures.ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            all_results = list(executor.map(single_scenario_worker, self.tasks))
        
        if len(self.tasks) != len(all_results):
            raise RuntimeError("Number of simulation results does not match number of tasks.")

        # Aggregate and format timeline
        self.df_timeline = (
            self.add_run_metadata(
                self._aggregate_timelines(all_results)
            )
            .sort_values("time_bin")
            .reset_index(drop=True)
        )

        # Aggregate and format passenger data
        pax_list = [r["df_pax"] for r in all_results if not r["df_pax"].empty]

        if pax_list:
            df_pax = (
                pd.concat(pax_list, ignore_index=True)
                .sort_values(["scenario_id", "arrival_dt"])
                .reset_index(drop=True)
            )

            self.df_pax = self.add_run_metadata(df_pax)
        else:
            self.df_pax = self.add_run_metadata(pd.DataFrame())

    def add_run_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.assign(
            date=pd.Timestamp(self.day),
            base_seed=self.base_seed,
            n_scenarios=len(self.tasks),
        )

        metadata_cols = [
            "date",
            "base_seed",
            "n_scenarios",
        ]

        return df[
            metadata_cols
            + [
                col
                for col in df.columns
                if col not in metadata_cols
            ]
        ]

    def _aggregate_timelines(self, results: list[dict]) -> pd.DataFrame:
        """
        Aggregate timelines from multiple scenarios by calculating median and percentiles for each time bin.
        """
        all_timelines = pd.concat([res['df_timeline'] for res in results], ignore_index=True)

        def percentile(q):
            return lambda x: np.percentile(x, q)
        
        p5 = percentile(5)
        p25 = percentile(25)
        p75 = percentile(75)
        p95 = percentile(95)

        stats = [
            ("mean", "mean"),
            ("median", "median"),
            ("p5", p5),
            ("p25", p25),
            ("p75", p75),
            ("p95", p95),
        ]
            
        agg_dict = {}

        for column in [
            "arrival_rate",
            "processing_rate",
            "queue_length",
            "occupied_servers",
            "expected_qtime_min"
        ]:
            agg_dict[column] = [
                (f"{column}_{suffix}", func)
                for suffix, func in stats
            ]

        agg_dict["utilization_avg_pct"] = [
            ("utilization_median_pct", "median"),
            ("utilization_p5_pct", p5),
            ("utilization_p25_pct", p25),
            ("utilization_p75_pct", p75),
            ("utilization_p95_pct", p95),
        ]

        agg_dict["capacity"] = [("capacity", "first")]

        agg_dict["service_rate"] = [("service_rate", "first")]

        agg_dict["theoretical_processing_rate"] = [("theoretical_processing_rate", "first")]

        named_agg = {
            new_name: pd.NamedAgg(
                column=column,
                aggfunc=func,
            )
            for column, funcs in agg_dict.items()
            for new_name, func in funcs
        }

        return (
            all_timelines
            .groupby("time_bin", as_index=False)
            .agg(**named_agg)
            .sort_values("time_bin")
            .reset_index(drop=True)
        )

def single_scenario_worker(task: SimulationTask) -> dict:

    arrivals = task.arrival_scenario.passengers
    intervals = task.intervals
    server_registry = task.server_registry
    timebin = task.timebin
    seed = task.arrival_scenario.seed
    simulation_start_dt = task.start_dt

    if not arrivals:
        return metrics.build_empty_simulation_result(seed=seed, intervals=intervals, timebin=timebin)
    
    # convert pax datetimes to minutes relative to simulation start, for easier processing in the simulation
    all_pax = [
        dataclasses.replace(
            p,
            arrival_min=(p.arrival_dt - simulation_start_dt).total_seconds() / 60,
            flight_departure_min=(
                p.flight_departure_dt - simulation_start_dt
            ).total_seconds() / 60,
        )
        for p in arrivals
    ]

    validate_simulation_inputs(
        passengers=all_pax,
        intervals=intervals,
        server_registry=server_registry,
    )

    # create and run the simulation for the scenario
    sim = QueueSimulationSinglequeue(
        all_pax=all_pax, 
        intervals=intervals, 
        server_registry=server_registry, 
        start_dt=simulation_start_dt, 
        seed=seed,
        drain_rate=task.drain_rate
    )
    
    result = sim.run()

    df_timeline = metrics.get_df_timeline(result, timebin=timebin, server_registry=server_registry)
    df_timeline["scenario_id"] = task.scenario_id

    df_pax = metrics.get_df_pax(result.pax_data, simulation_start_dt=simulation_start_dt)
    df_pax["simulation_start_dt"] = simulation_start_dt
    df_pax["scenario_id"] = task.scenario_id

    first_cols = ["scenario_id", "simulation_start_dt",]
    df_pax = df_pax[first_cols + [c for c in df_pax.columns if c not in first_cols]]

    return {
        'df_timeline': df_timeline,
        'df_pax': df_pax,
    }

def validate_simulation_inputs(passengers: list[Passenger], intervals: list[Interval],server_registry: dict) -> None:

    if not intervals:
        raise ValueError("Intervals cannot be empty.")

    if not server_registry:
        raise ValueError("Server registry cannot be empty.")
    
    # Passenger times
    missing_arrival_min = [
        pax.id
        for pax in passengers
        if pax.arrival_min is None
    ]

    if missing_arrival_min:
        raise ValueError(f"Passengers without arrival_min: {missing_arrival_min[:5]}")

    # Intervals
    invalid_intervals = [
        interval
        for interval in intervals
        if interval.end <= interval.start
    ]

    if invalid_intervals:
        raise ValueError("Found intervals with end <= start.")

    # Registry labels

    registry_labels = [
        str(server["label"])
        for server in server_registry.values()
    ]

    if len(registry_labels) != len(set(registry_labels)):
        raise ValueError("Duplicate server labels found in server_registry.")

    registry_labels = set(registry_labels)

    interval_labels = {
        str(label)
        for interval in intervals
        for label in interval.server_labels
    }

    missing_labels = interval_labels - registry_labels

    if missing_labels:
        raise ValueError(f"Missing registry entries for servers: {sorted(missing_labels)}")