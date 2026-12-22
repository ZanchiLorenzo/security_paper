"""
HiGHS (through pyomo appsi) for the planning MILPs, with the progress of the solver.

    tc, bound = solve(m, "min", time_limit=60, mip_gap=0.0, verbose=False, progress=rec)

progress = Progress(variables) records, while the solver runs (HiGHS callbacks), every improving solution (the values of
`variables`) and the best bound at most once per SAMPLE_SECONDS: one long run tells where a shorter time limit would have
stopped. It needs a highspy with callbacks and uses two private attributes of pyomo's appsi interface (_solver_model,
_pyomo_var_to_solver_var_map).
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo

SAMPLE_SECONDS = 1.0         # the bound is recorded at most once per SAMPLE_SECONDS


class MILPInfeasible(RuntimeError):
    """Proved infeasible: the budgets cannot cover the service hours (or the other constraints of the model)."""


class MILPNoSolution(RuntimeError):
    """Time limit reached without any feasible solution: unknown, not proved infeasible."""


class Progress:
    """Incumbents and bounds of HiGHS while it runs. variables = {name: [pyomo variables]} to record at every incumbent."""

    def __init__(self, variables: dict):
        self.variables = variables
        self.log = []                # (time [s], objective of the incumbent, bound)
        self.incumbents = []         # (time [s], objective, {name: values})

    def attach(self, opt):
        """Subscribe to the callbacks of the HiGHS model that opt will solve (opt.set_instance must have been called)."""
        h = opt._solver_model
        if not hasattr(h, "cbMipImprovingSolution"):
            raise RuntimeError("progress needs a highspy with callbacks (cbMipImprovingSolution, cbMipInterrupt)")
        col = opt._pyomo_var_to_solver_var_map
        self.cols = {name: np.array([col[id(v)] for v in vs]) for name, vs in self.variables.items()}
        h.cbMipImprovingSolution.subscribe(self._improving)
        h.cbMipInterrupt.subscribe(self._sample)                         # called often: sampled once per SAMPLE_SECONDS

    def _improving(self, e):
        d = e.data_out
        sol = np.asarray(d.mip_solution)
        self.incumbents.append((float(d.running_time), float(d.mip_primal_bound),
                                {name: sol[cols].copy() for name, cols in self.cols.items()}))
        self.log.append((float(d.running_time), float(d.mip_primal_bound), float(d.mip_dual_bound)))

    def _sample(self, e):
        d = e.data_out
        t = float(d.running_time)
        if not self.log or t - self.log[-1][0] >= SAMPLE_SECONDS:
            self.log.append((t, float(d.mip_primal_bound), float(d.mip_dual_bound)))

    def table(self) -> pd.DataFrame:
        """time_s, objective (incumbent), bound."""
        return pd.DataFrame(self.log, columns=["time_s", "objective", "bound"]).sort_values(
            "time_s", kind="stable").reset_index(drop=True)


def solve(m, sense: str, time_limit: Optional[float] = None, mip_gap: float = 0.0, verbose: bool = False,
          progress: Optional[Progress] = None):
    """
    Solve the pyomo model m (objective m.obj, sense "min" or "max") with HiGHS and load the best solution.
    Returns (termination condition, best bound). Raises MILPInfeasible, MILPNoSolution, RuntimeError.
    """
    opt = pyo.SolverFactory("appsi_highs")
    opt.config.stream_solver = bool(verbose)
    opt.config.mip_gap = float(mip_gap)
    opt.highs_options["output_flag"] = bool(verbose)
    if time_limit:
        opt.config.time_limit = float(time_limit)
        opt.highs_options["time_limit"] = float(time_limit)
    if not verbose:
        quiet = logging.getLogger("highs_quiet")
        quiet.setLevel(logging.CRITICAL)
        opt.config.solver_output_logger = quiet
    if progress is not None:                     # the HiGHS model is built now, so that the callbacks can be attached to it
        opt.set_instance(m)
        progress.attach(opt)
    res = opt.solve(m, load_solutions=False, tee=bool(verbose))
    tc = res.solver.termination_condition
    if tc == pyo.TerminationCondition.infeasible:
        raise MILPInfeasible("infeasible: the budgets cannot cover the service hours or the other constraints")
    if tc not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"MILP failed ({tc})")
    try:
        m.solutions.load_from(res)
    except ValueError as e:                      # time limit reached with no solution: nothing to load
        raise MILPNoSolution(f"no feasible solution within time_limit={time_limit} s") from e
    try:
        bound = float(res.problem.lower_bound if sense == "min" else res.problem.upper_bound)
    except Exception:
        bound = float("nan")
    return tc, bound


def relative_gap(objective: float, bound: float) -> float:
    """|objective - bound| / |objective|, nan if it is not defined."""
    return abs(objective - bound) / abs(objective) if np.isfinite(bound) and objective else float("nan")
