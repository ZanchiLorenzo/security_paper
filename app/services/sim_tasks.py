"""
Queue of simulations: runs many SecuritySimulator (one per schedule to evaluate) with a bounded amount of parallelism,
without touching the simulator class.

    sims = {("MILP", 8): SecuritySimulator(...), ("DP-MILP-DP", 8): SecuritySimulator(...), ...}     # any hashable key
    out, errors = run_simulation_queue(sims, n_scenarios=20, timebin=5, base_seed=base_seed, n_parallel=3, workers_each=2)
    out[("MILP", 8)].df_kpis

Each simulator keeps its own process pool for its scenarios (workers_each processes); n_parallel simulators run at the same time, so
about n_parallel * workers_each processes are busy. Simulators built on the same flights and the same base_seed see the same
passengers (the arrivals are generated from the seed), whatever the schedule.
"""
import concurrent.futures
import logging
import time

logger = logging.getLogger(__name__)

def run_simulation_queue(simulators: dict, n_scenarios: int, timebin: int, base_seed: int,
                         n_parallel: int = 3, workers_each: int = 2, verbose: bool = True):
    """
    simulators : {key: SecuritySimulator}
    returns    : (results {key: SimulatorResults}, errors {key: exception}, times {key: seconds}); a failed simulation does not stop the queue.
    """
    results, errors, times = {}, {}, {}
    t0, total = time.time(), len(simulators)

    def one(key):
        t = time.time()
        res = simulators[key].run(n_scenarios=n_scenarios, n_workers=workers_each, timebin=timebin, base_seed=base_seed)
        return res, time.time() - t

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel) as pool:
        futures = {pool.submit(one, key): key for key in simulators}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            key = futures[fut]
            try:
                results[key], times[key] = fut.result()
            except Exception as e:                                   # keep going, report at the end
                errors[key] = e
                logger.error(f"[simulation_queue] {key} failed: {e!r}")
            if verbose:
                print(f"\r[simulation_queue] {i}/{total} done, {time.time() - t0:.0f} s", end="", flush=True)
    if verbose:
        print()
    results = {key: results[key] for key in simulators if key in results}          # order of the queue
    times = {key: times[key] for key in results}
    return results, errors, times