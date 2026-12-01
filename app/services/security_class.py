import dataclasses
import datetime as dt
import logging
import math
from typing import Optional, Sequence, Union
import pandas as pd
import numpy as np
import concurrent.futures

from app.services.utils import sort_labels_by_priority, get_processing_rate_by_label, mean_processing_rate, validate_intervals
from app.services.coverage_dp import (
    MultiAllocation, solve_coverage_batch_multi, allocate_milp, solve_allocated_multi, 
    effective_grid, fixed_window_solution
)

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

# -- Planner --
@dataclasses.dataclass(frozen=True, eq=False)
class PlannerResults:
    """Everything that varies by day is a dict {day: ...}, days as in the index of the arrivals."""
    # parameters of the run
    lengths: tuple                              # allowed shift lengths, hours
    lengths_cells: tuple                        # same, in bins
    theta: float                                # minimum utilization to open a window
    length_per_day: Optional[dict]              # {hours: max shifts of that length on each day}
    length_total: Optional[dict]                # {hours: max shifts of that length over all the days}
    bin_minutes: float
    # outputs
    demand_grid: dict                           # day -> (n_counters, T) demand in [0, 1]
    demand_grid_eff: dict                       # day -> same shape: what each row sees after inheriting the uncovered demand of the lower rows (effective_grid); equal to demand_grid if inherit=False
    server_labels: tuple                        # ordered by priority (first opened first)
    server_schedule: dict                       # day -> {label: [(start, end), ...]}
    df_curves: dict                             # day -> DataFrame per bin: time, demand, processing, servers
    coverage: float                             # demand / processing, over all the days
    coverage_by_day: dict                       # day -> demand / processing
    windows_by_length: dict                     # {hours: windows opened over all the days} (the fixed first server is not counted)
    first_server_window: Optional[tuple] = None # (start_slot, length_slots) of the fixed first server, None if first_server=False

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

        # format the server registry
        self.server_labels = sort_labels_by_priority(server_registry)
        self.rate_by_label, _ = get_processing_rate_by_label(server_registry, self.bin_minutes)

        # demand grids {day: (R, T)}: layers of unit capacity, each layer is a row in the DP. The same R for all the days
        # (days that need fewer rows get empty ones), at most one row per server
        mean_rate = mean_processing_rate(server_registry)
        rows_needed = int(np.ceil(self.arrivals.to_numpy().max() / (mean_rate * self.bin_minutes / 60.0) - 1e-9))
        if rows_needed == 0:
            raise ValueError("no arrivals: the demand grid would be empty")
        n_rows = min(rows_needed, len(self.server_labels))
        if n_rows < rows_needed:
            logger.warning(f"[SecurityPlanner] demand needs up to {rows_needed} servers but the registry has {n_rows}")
        self.server_labels = self.server_labels[:n_rows]
        self.demand_grid = {day: arrivals_to_demand_grid(self.arrivals.loc[day], mean_rate, self.bin_minutes, n_rows)
                            for day in self.days}

        self.results: Optional[PlannerResults] = None

    def run(self,
            lengths: Sequence[float],
            theta: float,
            length_per_day: Optional[dict] = None,
            length_total: Optional[dict] = None,
            inherit: bool = False,
            first_server: Union[bool, tuple, None] = None,
            time_limit: Optional[float] = None
            ) -> PlannerResults:
        """
        lengths        : allowed shift lengths in hours, e.g. [2, 3]
        theta          : minimum utilization to open a window, in [0, 1]
        length_per_day : {hours: max shifts of that length on each day}; None = no limit
        length_total   : {hours: max shifts of that length over all the days}; None = no limit
        inherit        : each row is solved on the demand the lower rows left uncovered (see coverage_dp.effective_grid). False: rows independent (plain layers).
        first_server   : None/False = no fixed server; True = the first server is open for the whole day;
                         (start, end) = open only in that window of every day (e.g. ("04:30", "24:00")).
                         It is fixed: not part of the allocation (the budgets do not count it), but it counts as an
                         open lane for the rows above it. The other windows lie inside its operating hours.
        time_limit     : seconds for the allocation MILP

        Three steps: (1) value curves of the rows, one DP per day, (2) one MILP for all the days that decides how many
        windows of each length every row of every day gets, (3) positions of the windows, one backtracking per day.
        """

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

        labels = self.server_labels
        n_rows, n_days = len(labels), len(self.days)
        theta_rows = np.full(n_rows, float(theta))

        # first server fixed for the operating day: it is not allocated, the other rows are planned around it
        first_window = self._window_slots(None if first_server is True else first_server) if first_server else None
        n_fixed = 1 if first_server else 0
        fixed_of = lambda day: {0: fixed_window_solution(self.demand_grid[day][0], theta_rows[0], *first_window)} if first_server else None

        logger.info(f"[SecurityPlanner] running on {n_days} day(s)")

        # (1) value curves of the free rows, one DP per day
        n_free = n_rows - n_fixed
        if n_free > 0:
            curves = [solve_coverage_batch_multi(self.demand_grid[day][n_fixed:], lengths_cells, theta_rows[n_fixed:])
                      for day in self.days]
            # (2) one MILP for all the days: windows of each length per (day, row), with the two budgets
            alloc_free = allocate_milp(np.concatenate(curves, axis=0), lengths_cells, n_days=n_days, n_layers=n_free,
                                       length_per_day=per_day_cells, length_total=total_cells, time_limit=time_limit)
            k_free = alloc_free.k.reshape(n_days, n_free, len(lengths_cells))
        else:
            k_free = np.zeros((n_days, 0, len(lengths_cells)), dtype=int)

        # (3) positions of the windows, one backtracking per day, and the outputs of every day
        sols, demand_grid_eff, schedule, df_curves = {}, {}, {}, {}
        for n, day in enumerate(self.days):
            alloc_day = MultiAllocation(
                k=np.vstack([np.zeros((n_fixed, len(lengths_cells)), dtype=int), k_free[n]]),
                lengths=lengths_cells, value=0.0, per_row_value=np.zeros(n_rows))
            sols[day] = solve_allocated_multi(self.demand_grid[day], theta_rows, alloc_day, inherit=inherit,
                                              fixed=fixed_of(day))
            # effective demand grid post-inheritance: what each row sees after the lower rows have covered their share of the demand
            demand_grid_eff[day] = effective_grid(self.demand_grid[day], [s.coverage for s in sols[day]]) if inherit else self.demand_grid[day]
            schedule[day], df_curves[day] = self._schedule_and_curves(day, sols[day], labels)

        # coverage of the schedules (demand / processing)
        coverage_by_day = {day: slotwise_coverage(c["demand"], c["processing"]) for day, c in df_curves.items()}
        all_curves = pd.concat(df_curves.values())
        windows_by_length = {h: int(sum((s.lengths == cells_of[h]).sum() for day in self.days for s in sols[day][n_fixed:]))
                             for h in lengths_h}

        self.results = PlannerResults(
            lengths=tuple(lengths_h),
            lengths_cells=tuple(lengths_cells),
            theta=float(theta),
            length_per_day=length_per_day,
            length_total=length_total,
            bin_minutes=self.bin_minutes,
            demand_grid=self.demand_grid,
            demand_grid_eff=demand_grid_eff,
            server_labels=tuple(labels),
            server_schedule=schedule,
            df_curves=df_curves,
            coverage=slotwise_coverage(all_curves["demand"], all_curves["processing"]),
            coverage_by_day=coverage_by_day,
            windows_by_length=windows_by_length,
            first_server_window=first_window,
        )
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

    def _window_slots(self, hours: Optional[tuple]) -> tuple:
        """Operating hours (start, end) -> (start_slot, length_slots) on the day grid; default: the whole day grid."""
        T = len(self.tod)
        if hours is None:
            return 0, T

        def to_timedelta(x):
            if isinstance(x, str):
                h, m = x.split(":")[:2]
                return pd.Timedelta(hours=int(h), minutes=int(m))               # "24:00" = midnight, end of the day
            if isinstance(x, dt.time):
                return pd.Timedelta(hours=x.hour, minutes=x.minute, seconds=x.second)
            raise TypeError(f"operating hours must be 'HH:MM' strings or datetime.time, got {x!r}")

        s = int(round((to_timedelta(hours[0]) - self.tod[0]) / self.bin_duration))
        e = int(round((to_timedelta(hours[1]) - self.tod[0]) / self.bin_duration))
        if s < 0 or e > T:
            logger.warning(f"[SecurityPlanner] operating_hours {hours} go outside the day grid: clipped")
        s, e = max(s, 0), min(e, T)
        if e - s < 1:
            raise ValueError(f"operating_hours {hours} do not overlap the day grid")
        return s, e - s

    def _schedule_and_curves(self, day, sols, labels):
        """Schedule {label: [(start, end), ...]} and df_curves of one day from the solutions of its rows."""
        time = day + self.tod
        schedule = {
            label: [(time[int(s)].to_pydatetime(), (time[int(s)] + int(l) * self.bin_duration).to_pydatetime())
                    for s, l in zip(sol.starts, sol.lengths)]                    # starts are sorted
            for label, sol in zip(labels, sols) if sol.n_rects
        }
        active = np.vstack([s.coverage for s in sols])
        rates = np.array([self.rate_by_label[label] for label in labels])
        df_curves = pd.DataFrame({
            "time": time,
            "demand": self.arrivals.loc[day].to_numpy(),
            "processing": rates @ active,
            "servers": pd.Series([tuple(labels[c] for c in np.flatnonzero(active[:, t])) for t in range(active.shape[1])],
                                 dtype=object),
        })
        return schedule, df_curves

    @staticmethod
    def _regular_step(index: pd.TimedeltaIndex) -> pd.Timedelta:
        if len(index) < 2:
            raise ValueError("arrivals needs at least 2 bins to infer the bin length.")
        steps = np.diff(index.values)
        if not (steps == steps[0]).all():
            raise ValueError("the slots of arrivals must be regular (constant bin length).")
        return pd.Timedelta(steps[0])

# -- Simulator --
@dataclasses.dataclass
class SimulatorResults:
    df_timeline: pd.DataFrame
    df_kpis: pd.DataFrame
    df_pax: pd.DataFrame
    df_queue_cdf: pd.DataFrame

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

        return SimulatorResults(
            df_timeline=self.df_timeline,
            df_kpis=self.df_kpis,
            df_pax=self.df_pax,
            df_queue_cdf=self.df_queue_cdf
        )
    
    def _run_simulations(self):

        if not self.tasks:
            empty = self.add_run_metadata(pd.DataFrame())

            self.df_timeline = empty.copy()
            self.df_kpis = empty.copy()
            self.df_pax = empty.copy()
            self.df_queue_cdf = metrics.get_queue_cdf(pd.DataFrame())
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

        # Aggregate and format KPIs
        df_kpis_scen = pd.DataFrame([r["kpis"].to_dict() for r in all_results])
        self.df_kpis = (
            self.add_run_metadata(
                self._aggregate_kpis(df_kpis_scen)
            )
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

        self.df_queue_cdf = metrics.get_queue_cdf(self.df_pax)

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

    def _aggregate_kpis(self, df_kpis_scenarios: pd.DataFrame) -> pd.DataFrame:

        numeric_cols = [
            column
            for column in df_kpis_scenarios.select_dtypes(
                include="number"
            ).columns
            if column not in {
                "scenario_id",
                "seed",
            }
        ]

        return (
            df_kpis_scenarios[numeric_cols]
            .mean()
            .to_frame()
            .T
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

    kpis = metrics.get_kpis(result, df_timeline=df_timeline)

    df_pax = metrics.get_df_pax(result.pax_data, simulation_start_dt=simulation_start_dt)
    df_pax["simulation_start_dt"] = simulation_start_dt
    df_pax["scenario_id"] = task.scenario_id

    first_cols = ["scenario_id", "simulation_start_dt",]
    df_pax = df_pax[first_cols + [c for c in df_pax.columns if c not in first_cols]]

    return {
        'df_timeline': df_timeline,
        'kpis': kpis,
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