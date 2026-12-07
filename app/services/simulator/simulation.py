import datetime as dt
import simpy
from dataclasses import dataclass, replace
from bisect import bisect_right
import numpy as np
from scipy import stats

DRAIN_LABEL = "drain"

class SimulationState:
    def __init__(self, start_dt):
        self.start_dt = start_dt

        self.active_server_labels: set[str] = set()

        self.queue_length = 0
        self.occupied_servers = 0

        self.pax_data = []
        self.queue_var = []
        self.server_var = []

    def record_queue(self, sim_minute, variation):
        self.queue_length += variation
        self.queue_var.append({"sim_minute": sim_minute, "queue_length": self.queue_length})

    def record_server(self, sim_minute, variation):
        self.occupied_servers += variation
        self.server_var.append({"sim_minute": sim_minute, "occupied_servers": self.occupied_servers})        

@dataclass
class SimulationResult:
    start_dt: dt.datetime
    intervals: list
    pax_data: list
    queue_var: list
    server_var: list

class QueueSimulationSinglequeue:
    """
    Single FIFO queue served by a time-varying set of labelled servers.
 
    Assumptions:
    - intervals are already validated and non-overlapping;
    - every interval contains server_labels;
    - every server label exists in server_registry;
    - passengers already contain arrival_min and flight_departure_min.
 
    drain_rate (pax per hour), None = no drain:
    - given: when the last server closes (end of the last interval with servers) a drain server opens. It serves one passenger
      at a time, in FIFO order, with a deterministic service time of 60 / drain_rate minutes, so the queue is served at a
      constant rate whatever the servers that were open. It serves the passengers still waiting and the ones arriving later,
      so every passenger is eventually served. The drain is not a lane: it is not in the server registry, it does not count
      in the capacity of the results, and its passengers have server_id == DRAIN_LABEL.
    - None: closure is final, the passengers still waiting are the unserved ones.
    """

    def __init__(self, all_pax, intervals, server_registry, start_dt, seed, drain_rate=None):
        self.all_pax = sorted(all_pax, key=lambda x: x.arrival_min)
        self.intervals = sorted(intervals, key=lambda interval: interval.start)
        self.server_registry = server_registry
        self.start_dt = start_dt
        self.seed = seed
 
        self.rng = np.random.default_rng(seed)
 
        self.server_registry_by_label = {
            str(server["label"]): server
            for server in server_registry.values()
        }
 
        self.last_interval_end_min = (
            self.intervals[-1].end - self.start_dt
        ).total_seconds() / 60
 
        # Used to determine which servers are scheduled at any simulation time.
        self._interval_starts = [
            interval.start
            for interval in self.intervals
        ]
 
        self._interval_label_sets = [
            frozenset(
                str(label)
                for label in interval.server_labels
            )
            for interval in self.intervals
        ]
 
        if drain_rate is not None and drain_rate <= 0:
            raise ValueError("drain_rate must be positive (pax per hour) or None.")
        self.drain_rate = drain_rate
        self._capacity_schedule = self._build_capacity_schedule()

        # One uniform per passenger, fixed by the seed (not by the order of the events): see _build_service_times.
        self._u = np.clip(self.rng.random(len(self.all_pax)), 1e-12, 1 - 1e-12)
        self._service_times = self._build_service_times()
    
    def run(self):
        state = SimulationState(start_dt=self.start_dt)

        env = simpy.Environment()
        available_servers = simpy.FilterStore(env)

        env.process(
            self.capacity_manager(
                env=env,
                servers=available_servers,
                state=state,
            )
        )

        for pax_index, passenger in enumerate(self.all_pax):
            env.process(
                self.pax_process(
                    env=env,
                    pax=passenger,
                    state=state,
                    servers=available_servers,
                    pax_index=pax_index,
                )
            )

        # Runs until all arrivals, services and final timeouts are resolved.
        env.run()

        return SimulationResult(
            start_dt=self.start_dt,
            intervals=self.intervals,
            pax_data=state.pax_data,
            queue_var=state.queue_var,
            server_var=state.server_var,
        )
    
    def _build_capacity_schedule(self) -> list[tuple[dt.datetime, frozenset[str]]]:
        """
        Build the sequence of capacity changes.
 
        This also handles gaps between intervals: at the end of an interval,
        capacity becomes zero unless another interval starts at the same time.
        With a drain rate, from the end of the last interval with servers the only server is the drain.
        """
        changes = {}
 
        for interval, labels in zip(self.intervals, self._interval_label_sets):
            changes[interval.start] = labels
            changes[interval.end] = frozenset()

        if self.drain_rate is not None:
            with_servers = [iv for iv, labels in zip(self.intervals, self._interval_label_sets) if labels]
            if with_servers:
                drain_start = max(iv.end for iv in with_servers)
                changes = {t: labels for t, labels in changes.items() if t < drain_start}
                changes[drain_start] = frozenset({DRAIN_LABEL})
 
        schedule = []
 
        for change_dt, target_labels in sorted(changes.items()):
            # Skip consecutive changes that do not alter the target set.
            if schedule and schedule[-1][1] == target_labels:
                continue
 
            schedule.append(
                (change_dt, target_labels)
            )
 
        return schedule

    def capacity_manager(self, env, servers, state):
        """
        Manage the capacity changes over time.
        This process runs in the background and updates the set of active servers
        according to the capacity schedule.
        """

        for change_dt, target_labels in self._capacity_schedule:
            change_min = (
                change_dt - self.start_dt
            ).total_seconds() / 60

            if env.now < change_min:
                yield env.timeout(change_min - env.now)

            yield from self._apply_target_servers(
                env=env,
                servers=servers,
                state=state,
                target_labels=target_labels,
            )

    def _apply_target_servers(self, env, servers, state, target_labels):
        """
        Apply the target server set at the current simulation time.

        Idle servers are removed immediately.
        Busy servers finish their current passenger and are retired afterward.
        """
        target_labels = set(target_labels)

        # First remove servers no longer scheduled, when currently idle.
        servers_to_remove = (
            state.active_server_labels - target_labels
        )

        for server_label in sorted(servers_to_remove):
            if server_label not in servers.items:
                # The server is busy. It will be retired when service ends.
                continue

            yield servers.get(
                lambda item, expected=server_label: item == expected
            )

            state.active_server_labels.discard(server_label)

        # Then activate newly scheduled servers.
        servers_to_add = (
            target_labels - state.active_server_labels
        )

        for server_label in sorted(servers_to_add):
            yield servers.put(server_label)
            state.active_server_labels.add(server_label)

    def pax_process(self, env, pax, state, servers, pax_index):
        """
        Process a single passenger through the queue and service.
        """
 
        if env.now < pax.arrival_min:
            yield env.timeout(pax.arrival_min - env.now)
 
        state.record_queue(sim_minute=env.now, variation=1)
 
        # Passenger arriving at or after final closure (with a drain rate the drain server is there).
        if self.drain_rate is None and env.now >= self.last_interval_end_min:
            state.pax_data.append(pax)
            return
 
        server_label = yield from self._acquire_server(
            env=env,
            servers=servers,
            state=state,
        )
 
        # No server obtained before final closure.
        # The passenger remains represented in the residual queue.
        if server_label is None:
            state.pax_data.append(pax)
            return
 
        processing_time = self._service_time(server_label=server_label, pax_index=pax_index)
 
        state.record_queue( sim_minute=env.now, variation=-1)
        state.record_server(sim_minute=env.now, variation=1,)
 
        service_start = env.now
 
        yield env.timeout(processing_time)
 
        service_end = env.now
 
        state.record_server(sim_minute=service_end, variation=-1)
 
        completed_pax = replace(
            pax,
            start_min=service_start,
            end_min=service_end,
            server_id=server_label,
            processing_time=processing_time,
        )
 
        state.pax_data.append(completed_pax)
 
        # The server may have been closed or changed during the service.
        if self._server_is_scheduled(server_label=server_label, sim_minute=service_end):
            state.active_server_labels.add(server_label)
 
            yield servers.put(server_label)
 
        else:
            self._retire_server(server_label=server_label, state=state)

    def _acquire_server(self, env, servers, state):
        """
        Wait for an available server until final closure.
 
        A loop is used to handle the rare boundary case where a server token
        becomes available exactly when that server is no longer scheduled.
 
        With a drain rate there is no closure: wait for a server (the drain, at the latest) for as long as it takes.
        """
        if self.drain_rate is not None:
            while True:
                server_label = str((yield servers.get()))
                if self._server_is_scheduled(server_label=server_label, sim_minute=env.now):
                    return server_label
                self._retire_server(server_label=server_label, state=state)
 
        while env.now < self.last_interval_end_min:
            remaining_time = (self.last_interval_end_min - env.now)
 
            server_request = servers.get()
            closure_timeout = env.timeout(remaining_time)
 
            outcome = yield server_request | closure_timeout
 
            # Final closure has priority over starting a new service.
            if env.now >= self.last_interval_end_min:
                if server_request in outcome:
                    acquired_label = str(outcome[server_request])
 
                    self._retire_server(server_label=acquired_label, state=state)
                else:
                    server_request.cancel()
 
                return None
 
            if server_request not in outcome:
                server_request.cancel()
                return None
 
            server_label = str(outcome[server_request])
 
            # Protect against simultaneous capacity-change/service events.
            if self._server_is_scheduled(server_label=server_label, sim_minute=env.now):
                return server_label
 
            # Stale token belonging to a server just closed.
            self._retire_server(server_label=server_label, state=state)
 
        return None
    
    def _server_is_scheduled(self, server_label: str, sim_minute: float) -> bool:
        """
        Return whether a server is scheduled at a given simulation minute.
 
        Intervals are interpreted as [start, end).
        """

        if server_label == DRAIN_LABEL:
            return True
    
        current_dt = (
            self.start_dt
            + dt.timedelta(minutes=float(sim_minute))
        )
 
        interval_index = (
            bisect_right(
                self._interval_starts,
                current_dt,
            )
            - 1
        )
 
        if interval_index < 0:
            return False
 
        interval = self.intervals[interval_index]
 
        if current_dt >= interval.end:
            return False
 
        return (
            str(server_label)
            in self._interval_label_sets[interval_index]
        )

    def _retire_server(self, server_label: str, state) -> None:
        state.active_server_labels.discard(
            str(server_label)
        )

    def _build_service_times(self) -> dict:
        """
        Service time of every passenger on every server that appears in the intervals: {label: array over all_pax}.

        Passenger i (position in all_pax, sorted by arrival) has one uniform u_i, fixed by the seed. On a server whose service
        time has distribution F (plus shift) the passenger takes the quantile F^-1(u_i) + shift, with F conditioned to give a
        positive time. So the service time depends on the seed, the passenger and the server, and not on the order of the
        events: two schedules simulated with the same seed see the same arrivals and the same service times (common random
        numbers), and their difference is not blurred by the sampling noise of the service times.
        """
        used = {label for labels in self._interval_label_sets for label in labels}
        out = {}
        for label in sorted(used):
            params = self.server_registry_by_label.get(label)
            if params is None:
                raise ValueError(f"Server {label} not found in registry.")
            distribution = str(params["dist"]).lower()
            shift = float(params.get("shift", 0.0))
            if distribution == "gamma":
                law = stats.gamma(a=float(params["shape"]), scale=float(params["scale"]))
            elif distribution == "gaussian":
                law = stats.norm(loc=float(params["mean"]), scale=float(params["sigma"]))
            elif distribution == "exponential":
                law = stats.expon(scale=float(params["scale"]))
            else:
                raise ValueError(f"Unsupported distribution for server {label}: {distribution}")
            p_nonpositive = float(law.cdf(-shift))                         # mass of the times <= 0, excluded
            if p_nonpositive >= 1.0 - 1e-12:
                raise RuntimeError(f"Unable to sample a positive processing time for server {label}.")
            times = law.ppf(p_nonpositive + (1.0 - p_nonpositive) * self._u) + shift
            out[label] = np.maximum(times, 1e-9)
        return out

    def _service_time(self, server_label: str, pax_index: int) -> float:
        if server_label == DRAIN_LABEL:                                    # constant drain rate: deterministic service
            return 60.0 / self.drain_rate
        return float(self._service_times[str(server_label)][pax_index])