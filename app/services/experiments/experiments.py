"""
Experiments of the paper: plan the runs, run them (one after the other or in parallel), one pickle per run, read them back.

    cfg = Config(schedule_file="data/schedule_sameday.xlsx", arrival_model="data/arrival_flow.pt",
                 server_registry=registry, service_hours=("04:00", "22:00"), drain_rate=100)
    weeks = find_weeks(cfg)                         # the complete weeks of the schedule
    settings = [Setting("L2", "sizing", lengths=(2,))]
    min_ratios(cfg, settings)                       # smallest feasible budget ratio of every setting and week
    ratios = ratio_levels(cfg, settings[0], start=1.0, step=0.05, n=10)
    jobs = plan_jobs("A1", settings, weeks=range(len(weeks)), ratios=ratios, queue_time=3600, sa_times=[60, 300],
                     sa_runs=5)
    run_jobs(jobs, cfg, workers=4)                  # runs already saved are skipped: a stopped run goes on where it was
    runs, checkpoints = load_results("A1", cfg.root)
    res = load_result(runs["path"].iloc[0])         # the ScheduleResult of a run (to plot it)

Runs
    A run (Job) is: experiment, setting (model and rules), week, budget ratio, method (coverage, queue, annealing), time
    limit and seed. The budget of a setting is always a multiple of its unit (sizing: the greatest common divisor of the
    window lengths; rostering: of the shift lengths, times the staff per lane), so that the ratio of the model is that of
    hours it can all use; ratio_levels gives ratios of such budgets. Coverage runs go first: the annealing starts from
    them (one coverage run per setting, week and ratio; the annealing runs differ by time limit and seed).

Files: <root>/<experiment>/<setting>/w<week>_r<ratio>_<method>[_t<time limit>_s<seed>]
    .pkl         small dict, all that the analysis needs:
                 job          the Job, as a dict
                 status       "done"; "infeasible" (the budget cannot cover the service); "no_solution" (queue: no
                              solution within the time limit); "no_start" (annealing without a coverage run to start from)
                 ratio, hours_week, min_full_time   the budget of the model
                 time_s       nominal solve time: coverage, its solve time; queue, its time limit; annealing, the solve
                              time of its coverage run plus its time limit
                 info         info of the result
                 metrics      schedule_metrics.evaluate on cfg.n_scenarios scenarios (without the schedule)
                 checkpoints  queue: its incumbent at every time of cfg.check_times within the time limit, simulated in
                              the same way, with status, objective, bound, gap and the fluid wait (DataFrame)
    .result.pkl  the ScheduleResult. The .pkl is written last: a run counts as saved only when it is there.
"""
import math
import multiprocessing
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from functools import reduce
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

import app.services.preprocessing as preprocessing
from app.services.planning import (Instance, MILPInfeasible, MILPNoSolution, RosteringModel, SizingModel,
                                   budget_ratio, enumerate_shifts, hours_for_ratio, incumbent, min_hours,
                                   solve_coverage, solve_queue)
from app.services.planning.annealing import simulated_annealing
from app.services.schedule_metrics import evaluate, simulate

METHODS = ("coverage", "queue", "annealing")

# what is run
@dataclass
class Setting:
    """
    A model with its rules; name is also the folder of its runs.
    model             "sizing" or "rostering"
    lengths           sizing: window lengths [h]
    durations         rostering: {paid hours: full time} of the shift types (enumerate_shifts)
    breaks            rostering: {paid hours: (minutes, [offsets from the start, h])} (enumerate_shifts); None: no breaks
    part_time_starts  rostering: ("HH:MM", "HH:MM") range of the starts of part-time shifts; None: any start
    full_time_share   rostering: minimum share of the budget in full-time shifts; the minimum number of full-time shifts
                      of the model is ceil(share * budget / hours of a full-time shift)
    step_minutes      rostering: grid of the shift starts
    """
    name: str
    model: str
    lengths: tuple = ()
    durations: Optional[dict] = None
    breaks: Optional[dict] = None
    part_time_starts: Optional[tuple] = None
    full_time_share: float = 0.0
    step_minutes: float = 15

    def __post_init__(self):
        if self.model not in ("sizing", "rostering"):
            raise ValueError("model must be 'sizing' or 'rostering'")
        if self.model == "sizing" and not self.lengths:
            raise ValueError(f"{self.name}: a sizing setting needs lengths")
        if self.model == "rostering" and not self.durations:
            raise ValueError(f"{self.name}: a rostering setting needs durations")

@dataclass
class Config:
    """
    Everything that is the same for the runs of the experiments.
    schedule_file, arrival_model   flights of the weeks (preprocessing.get_flights)
    server_registry, service_hours, drain_rate   the checkpoint (as in the single runs)
    n_scenarios, base_seed         evaluation with the simulator (all the runs on the same scenarios)
    check_times                    times [s] at which the queue MILP is read (its incumbent), within its time limit
    coverage_time, coverage_gap    time limit [s] and relative gap of the coverage MILP
    sa_scenarios, sa_seed          scenarios of the search of the annealing; run with seed k: sim_seed + k * sa_scenarios
    root                           folder of the results
    loader                         (cfg, week) -> (arrivals, flight_demand), instead of the schedule file (tests)
    """
    schedule_file: str
    arrival_model: str
    server_registry: dict
    service_hours: tuple
    drain_rate: float
    n_scenarios: int = 1000
    base_seed: int = 42
    check_times: tuple = (5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600)
    coverage_time: float = 600.0
    coverage_gap: float = 0.01
    sa_scenarios: int = 100
    sa_seed: int = 100_000
    root: str = "results"
    loader: Optional[Callable] = None

@dataclass
class Job:
    """One run. ratio: budget ratio of the level (ratio_levels); the model rounds its budget to the unit of the setting."""
    experiment: str
    setting: Setting
    week: int
    ratio: float
    method: str
    time_limit: float = 0.0
    seed: int = 0

    @property
    def name(self) -> str:
        name = f"w{self.week}_r{self.ratio:.4f}_{self.method}"
        return name + (f"_t{self.time_limit:g}_s{self.seed}" if self.method == "annealing" else "")

    @property
    def label(self) -> str:
        tail = f" {self.time_limit:g} s" if self.method != "coverage" else ""
        tail += f" seed {self.seed}" if self.method == "annealing" else ""
        return f"{self.experiment} {self.setting.name} week {self.week} ratio {self.ratio:.3f} {self.method}{tail}"

    def path(self, root) -> Path:
        return Path(root) / self.experiment / self.setting.name / f"{self.name}.pkl"


# ----------------------------------------------------------------------------- data of the weeks
_SCHEDULES, _WEEKS = {}, {}             # per process: schedule file -> DataFrame; (file, model, week) -> flights


def _schedule(cfg: Config) -> pd.DataFrame:
    if cfg.schedule_file not in _SCHEDULES:
        df = pd.read_excel(cfg.schedule_file)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        _SCHEDULES[cfg.schedule_file] = df
    return _SCHEDULES[cfg.schedule_file]


def find_weeks(cfg: Config) -> list:
    """The complete weeks of the schedule: blocks of 7 consecutive days from its first date (list of DatetimeIndex)."""
    dates = pd.DatetimeIndex(sorted(_schedule(cfg)["date"].unique()))
    blocks = [pd.date_range(dates[0] + pd.Timedelta(days=7 * k), periods=7)
              for k in range((dates[-1] - dates[0]).days // 7 + 1)]
    return [w for w in blocks if w.isin(dates).all()]


def week_data(cfg: Config, week: int) -> tuple:
    """(arrivals, flight_demand) of a week (index in find_weeks), read once per process."""
    if cfg.loader is not None:
        return cfg.loader(cfg, week)
    key = (cfg.schedule_file, cfg.arrival_model, week)
    if key not in _WEEKS:
        df = _schedule(cfg)
        days = find_weeks(cfg)[week]
        _WEEKS[key] = preprocessing.get_flights(schedule=df[df["date"].isin(days)].copy(),
                                                arrival_model=cfg.arrival_model)
    return _WEEKS[key]


def instance(cfg: Config, week: int) -> Instance:
    arrivals, _ = week_data(cfg, week)
    return Instance(arrivals, cfg.server_registry, service_hours=cfg.service_hours)


# ----------------------------------------------------------------------------- models and budgets
def _hours_of_slots(inst: Instance, slots) -> float:
    return reduce(math.gcd, [int(s) for s in slots]) * inst.delta


def budget_unit(setting: Setting, inst: Instance) -> tuple:
    """(unit of the budget [h], eta of the budget ratio, shifts or None) of a setting on an instance."""
    if setting.model == "sizing":
        return _hours_of_slots(inst, [round(h * 60 / inst.slot_minutes) for h in setting.lengths]), 1.0, None
    shifts = enumerate_shifts(inst, durations=setting.durations, step_minutes=setting.step_minutes,
                              part_time_starts=setting.part_time_starts, breaks=setting.breaks)
    sigma = reduce(math.gcd, [int(g.sigma) for g in inst.groups])
    return sigma * _hours_of_slots(inst, [s.paid for s in shifts]), inst.sigma_bar, shifts


def build_model(setting: Setting, inst: Instance, ratio: float):
    """The model of a setting, with the weekly budget of the given ratio rounded to the nearest multiple of the unit."""
    unit, eta, shifts = budget_unit(setting, inst)
    hours = unit * round(hours_for_ratio(inst, ratio, eta) / unit)
    if setting.model == "sizing":
        return SizingModel(inst, lengths=list(setting.lengths), hours_week=hours)
    full = 0
    if setting.full_time_share > 0:
        ft_hours = max(h for h, is_full in setting.durations.items() if is_full)
        full = math.ceil(setting.full_time_share * hours / ft_hours - 1e-9)
    return RosteringModel(inst, shifts, hours_week=hours, min_full_time=full)


def min_ratios(cfg: Config, settings: list, weeks: Optional[list] = None) -> pd.DataFrame:
    """Smallest feasible budget of every setting and week (min_hours, rounded up to the unit) and its budget ratio."""
    rows = []
    for w in (weeks if weeks is not None else range(len(find_weeks(cfg)))):
        inst = instance(cfg, w)
        for s in settings:
            unit, eta, _ = budget_unit(s, inst)
            model = build_model(s, inst, 1.0)
            h = unit * math.ceil(min_hours(model, s.full_time_share) / unit - 1e-9)
            rows.append(dict(setting=s.name, week=w, unit_h=unit, min_hours=h,
                             min_ratio=budget_ratio(inst, hours_week=h, eta=eta)))
    return pd.DataFrame(rows)


def ratio_levels(cfg: Config, setting: Setting, start: float, step: float, n: int, week: int = 0) -> list:
    """
    n budget ratios from start by step, moved to the nearest budget that is a multiple of the unit of the setting (on
    the given week): the ratio of every level is that of hours the model can all use. Fewer than n if two targets fall
    on the same budget (step smaller than the unit).
    """
    inst = instance(cfg, week)
    unit, eta, _ = budget_unit(setting, inst)
    hours = sorted({unit * round(hours_for_ratio(inst, start + k * step, eta) / unit) for k in range(n)})
    if len(hours) < n:
        print(f"{setting.name}: {len(hours)} levels instead of {n} (one unit of budget = "
              f"{budget_ratio(inst, hours_week=unit, eta=eta):.3f} of ratio)")
    return [round(budget_ratio(inst, hours_week=h, eta=eta), 4) for h in hours]


def plan_jobs(experiment: str, settings: list, weeks, ratios, queue_time: float, sa_times, sa_runs: int,
              methods=METHODS) -> list:
    """Every run of an experiment. ratios: a list for all the settings or {setting name: list}."""
    jobs = []
    for s in settings:
        for w in weeks:
            for r in (ratios[s.name] if isinstance(ratios, dict) else ratios):
                if "coverage" in methods:
                    jobs.append(Job(experiment, s, w, r, "coverage"))
                if "queue" in methods:
                    jobs.append(Job(experiment, s, w, r, "queue", time_limit=queue_time))
                if "annealing" in methods:
                    jobs += [Job(experiment, s, w, r, "annealing", time_limit=t, seed=k)
                             for t in sa_times for k in range(sa_runs)]
    return jobs


# ----------------------------------------------------------------------------- one run
def _save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _result_path(path) -> Path:
    path = Path(path)
    return path.with_name(path.name.replace(".pkl", ".result.pkl"))


def load_result(path):
    """The ScheduleResult of a run (path of its .pkl, e.g. runs['path'])."""
    return _load(_result_path(path))


def _metrics(res, model, cfg: Config, flights, label: str) -> dict:
    sim = simulate(res, flights, cfg.server_registry, cfg.drain_rate, n_scenarios=cfg.n_scenarios,
                   base_seed=cfg.base_seed)
    _, row = evaluate(res, label, sim=sim, drain_rate=cfg.drain_rate, service_hours=cfg.service_hours,
                      budget_ratio=model.budget_ratio)
    out = row.iloc[0].to_dict()
    out.pop("schedule", None)
    return out


def _checkpoints(model, res, cfg: Config, flights, time_limit: float) -> pd.DataFrame:
    """The incumbent of the queue MILP at every check time, simulated (the same schedule only once)."""
    rows, sims = [], {}
    for t in [t for t in cfg.check_times if t <= time_limit]:
        inc = incumbent(model, res, t)
        if inc is None:                                         # no solution yet
            continue
        key = inc.info["incumbent_time_s"]
        if key not in sims:
            k = simulate(inc, flights, cfg.server_registry, cfg.drain_rate, n_scenarios=cfg.n_scenarios,
                         base_seed=cfg.base_seed).kpis_week
            sims[key] = {f"sim_{c}": v for c, v in k.items()}
        rows.append(dict(time_s=float(t), status=inc.info["status"], objective=inc.info["objective"],
                         bound=inc.info["bound"], gap=inc.info["gap"], milp_wait=inc.info["wait_mean"],
                         incumbent_time_s=key, **sims[key]))
    return pd.DataFrame(rows)


def run_job(job: Job, cfg: Config) -> dict:
    """Runs one job and saves it (.result.pkl, then .pkl). Returns the saved dict."""
    arrivals, flights = week_data(cfg, job.week)
    inst = Instance(arrivals, cfg.server_registry, service_hours=cfg.service_hours)
    model = build_model(job.setting, inst, job.ratio)
    out = dict(job=asdict(job), status="done", ratio=model.budget_ratio, hours_week=model.hours_week,
               min_full_time=model.min_full_time, time_s=np.nan, info=None, metrics=None, checkpoints=None)
    res = None
    try:
        if job.method == "coverage":
            res = solve_coverage(model, theta=0.0, time_limit=cfg.coverage_time, mip_gap=cfg.coverage_gap)
            out["time_s"] = res.info["solve_seconds"]
        elif job.method == "queue":
            res = solve_queue(model, cfg.drain_rate, time_limit=job.time_limit, progress=True)
            out["time_s"] = float(job.time_limit)
            out["checkpoints"] = _checkpoints(model, res, cfg, flights, job.time_limit)
        elif job.method == "annealing":
            start = replace(job, method="coverage", time_limit=0.0, seed=0).path(cfg.root)
            cov = _load(start) if start.exists() else None
            if cov is None or cov["status"] != "done":
                out["status"] = "no_start"
            else:
                res, _ = simulated_annealing(model, load_result(start), flights, drain_rate=cfg.drain_rate,
                                             time_limit=job.time_limit, n_scenarios=cfg.sa_scenarios,
                                             sim_seed=cfg.sa_seed + job.seed * cfg.sa_scenarios, seed=job.seed,
                                             verbose=False)
                out["time_s"] = cov["time_s"] + job.time_limit
        else:
            raise ValueError(f"unknown method {job.method}")
    except MILPInfeasible:
        out["status"] = "infeasible"
    except MILPNoSolution:
        out["status"] = "no_solution"
    path = job.path(cfg.root)
    if res is not None:
        out["info"] = dict(res.info)
        out["metrics"] = _metrics(res, model, cfg, flights, job.label)
        _save(res, _result_path(path))
    _save(out, path)
    return out


def _run_safe(job: Job, cfg: Config) -> dict:
    """run_job for the pool: never raises (an error is reported, nothing is saved, the run is tried again next time)."""
    t0 = time.perf_counter()
    try:
        out = run_job(job, cfg)
        mean = (out["metrics"] or {}).get("sim_mean")
        return dict(label=job.label, status=out["status"], sim_mean=mean, wall_s=time.perf_counter() - t0)
    except Exception:
        return dict(label=job.label, status="error", error=traceback.format_exc(), wall_s=time.perf_counter() - t0)


def _expected_seconds(job: Job, cfg: Config) -> float:
    """Rough duration of a run (solver or search, plus the simulations)."""
    if job.method == "coverage":
        return 20.0
    if job.method == "queue":
        return job.time_limit + 10.0 * sum(t <= job.time_limit for t in cfg.check_times)
    return job.time_limit + 10.0


def run_jobs(jobs: list, cfg: Config, workers: int = 1, overwrite: bool = False) -> pd.DataFrame:
    """
    Runs the jobs not saved yet (all with overwrite): first the coverage runs, then the others, the longest first.
    workers > 1: in parallel processes, started fresh ("spawn", as on Windows: a copy of this process could hang in the
    threads of the solver); keep it below the number of cores, or the time limits buy less search.
    Returns one row per run done now (label, status, sim_mean, wall_s; error with its traceback).
    """
    todo = [j for j in jobs if overwrite or not j.path(cfg.root).exists()]
    hours = sum(_expected_seconds(j, cfg) for j in todo) / 3600 / max(workers, 1)
    print(f"{len(jobs)} runs: {len(jobs) - len(todo)} already saved, {len(todo)} to run "
          f"(about {hours:.1f} h with {workers} worker{'s' if workers > 1 else ''})")
    phases = [[j for j in todo if j.method == "coverage"],
              sorted([j for j in todo if j.method != "coverage"], key=lambda j: -_expected_seconds(j, cfg))]
    done = []
    for phase in phases:
        if not phase:
            continue
        if workers <= 1:
            for j in phase:
                done.append(_run_safe(j, cfg))
                _report(done[-1], len(done), len(todo))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(_run_safe, j, cfg) for j in phase]
                for f in as_completed(futures):
                    done.append(f.result())
                    _report(done[-1], len(done), len(todo))
    out = pd.DataFrame(done)
    if len(out):
        print("status:", out["status"].value_counts().to_dict())
    return out


def _report(d: dict, i: int, n: int):
    wait = f", mean wait {d['sim_mean']:.2f} min" if d.get("sim_mean") is not None else ""
    print(f"[{i}/{n}] {d['label']}: {d['status']}{wait} ({d['wall_s']:.0f} s)", flush=True)
    if d["status"] == "error":
        print(d["error"])


# ----------------------------------------------------------------------------- reading the results
def load_results(experiment: str, root: str = "results") -> tuple:
    """
    (runs, checkpoints) of an experiment.
    runs         one row per run: setting, model, week, level (ratio of the level), method, time_limit, seed, status,
                 ratio, hours_week, min_full_time, time_s, path, and the metrics of evaluate (sim_mean, sim_p95, ...)
    checkpoints  queue runs: one row per check time (time_s, status, objective, bound, gap, milp_wait, sim_mean, ...)
                 with setting, week, level and ratio
    """
    rows, checks = [], []
    for p in sorted((Path(root) / experiment).rglob("*.pkl")):
        if p.name.endswith(".result.pkl"):
            continue
        d = _load(p)
        j = d["job"]
        row = dict(setting=j["setting"]["name"], model=j["setting"]["model"], week=j["week"], level=j["ratio"],
                   method=j["method"], time_limit=j["time_limit"], seed=j["seed"], status=d["status"],
                   ratio=d["ratio"], hours_week=d["hours_week"], min_full_time=d["min_full_time"], time_s=d["time_s"],
                   path=str(p))
        row.update({k: v for k, v in (d["metrics"] or {}).items() if k not in row and k != "date_end"})
        rows.append(row)
        if d.get("checkpoints") is not None and len(d["checkpoints"]):
            checks.append(d["checkpoints"].assign(setting=row["setting"], week=row["week"], level=row["level"],
                                                  ratio=row["ratio"]))
    runs = pd.DataFrame(rows)
    checkpoints = pd.concat(checks, ignore_index=True) if checks else pd.DataFrame()
    return runs, checkpoints


def status_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Number of runs by setting, method and status."""
    if runs.empty:
        return runs
    return runs.pivot_table(index=["setting", "method"], columns="status", values="path", aggfunc="count",
                            fill_value=0)
