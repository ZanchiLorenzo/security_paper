"""
Planning of the security lanes over a week (paper, Sections "Planning models" and "Solution methods").

    instance    Instance (days, slots, arrivals, lane groups, service hours), budget_ratio, hours_for_ratio
    shifts      Shift, make_shift, enumerate_shifts (the set of shifts of the rostering model)
    models      SizingModel, RosteringModel
    methods     solve_queue, solve_coverage, incumbent
    annealing   simulated_annealing (refines a schedule of either model, evaluated with the simulator)
    solver      HiGHS wrapper, MILPInfeasible, MILPNoSolution
"""
# flake8: noqa: F401  (re-exported names)
from app.services.planning.instance import Instance, budget_ratio, hours_for_ratio
from app.services.planning.shifts import Shift, make_shift, enumerate_shifts
from app.services.planning.models import SizingModel, RosteringModel
from app.services.planning.methods import solve_queue, solve_coverage, incumbent, min_hours
from app.services.planning.solver import MILPInfeasible, MILPNoSolution