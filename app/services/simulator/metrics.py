import pandas as pd
import numpy as np
import datetime as dt
from app.services.utils import get_processing_rate_by_label
import dataclasses
from collections import defaultdict

def _empty_flow_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "minute",
            "arrival_count",
            "arrival_rate",
            "complete_count",
            "processing_rate",
        ]
    )

def _compute_flow_metrics(pax_data: list, bin_minutes: float) -> pd.DataFrame:
    if not pax_data:
        return _empty_flow_df()

    arrival_min = np.array([p.arrival_min for p in pax_data], dtype=float)

    end_min = np.array(
        [p.end_min if p.end_min is not None else np.nan for p in pax_data],
        dtype=float,
    )

    arrival_bin = np.floor(arrival_min / bin_minutes) * bin_minutes

    df_arrivals = (
        pd.DataFrame({"minute": arrival_bin})
        .groupby("minute")
        .size()
        .reset_index(name="arrival_count")
    )

    valid_end = ~np.isnan(end_min)

    if valid_end.any():
        complete_bin = np.floor(end_min[valid_end] / bin_minutes) * bin_minutes

        df_completed = (
            pd.DataFrame({"minute": complete_bin})
            .groupby("minute")
            .size()
            .reset_index(name="complete_count")
        )
    else:
        df_completed = pd.DataFrame(columns=["minute", "complete_count"])

    out = df_arrivals.merge(df_completed, on="minute", how="outer")

    out[["arrival_count", "complete_count"]] = out[
        ["arrival_count", "complete_count"]
    ].fillna(0)

    out["arrival_rate"] = out["arrival_count"]
    out["processing_rate"] = out["complete_count"]

    return out

def _interval_to_min(interval, start_dt: dt.datetime) -> tuple[float, float]:
    start_min = (interval.start - start_dt).total_seconds() / 60
    end_min = (interval.end - start_dt).total_seconds() / 60
    return start_min, end_min

def _compute_capacity(df_bins: pd.DataFrame, intervals: list, start_dt: dt.datetime,) -> pd.DataFrame:
    out = df_bins[["minute"]].copy()
    out["capacity"] = 0.0

    for iv in intervals:
        start_min, end_min = _interval_to_min(iv, start_dt)

        mask = (out["minute"] >= start_min) & (out["minute"] < end_min)
        out.loc[mask, "capacity"] = iv.n_servers

    return out

def _compute_service_rate(df_bins: pd.DataFrame, intervals: list, start_dt: dt.datetime, rate_by_label: dict, duration: float) -> pd.DataFrame:
    """
    Per-bin aggregate service rate (pax/minute), built from the specific server labels actually scheduled in that bin
    """
    out = df_bins[["minute"]].copy()
    out["service_rate"] = 0.0

    rate_per_minute = {
        label: rate / duration
        for label, rate in rate_by_label.items()
    }

    for iv in intervals:
        start_min, end_min = _interval_to_min(iv, start_dt)

        mask = (out["minute"] >= start_min) & (out["minute"] < end_min)

        labels = [str(label) for label in iv.server_labels]

        missing = [label for label in labels if label not in rate_per_minute]
        if missing:
            raise ValueError(
                f"Missing processing rate for server labels: {sorted(set(missing))}"
            )

        rate = sum(rate_per_minute[label] for label in labels)
        out.loc[mask, "service_rate"] = rate

    return out

def _time_weighted_cumulative(events: list, state_col: str, query_times: np.ndarray) -> np.ndarray:
    """
    Cumulative integral of a piecewise constant function defined by events.
    """
    df_events = (
        pd.DataFrame(events)[["sim_minute", state_col]]
        .sort_values("sim_minute", kind="stable")
        .groupby("sim_minute", as_index=False)
        .last()
    )

    t = df_events["sim_minute"].to_numpy(dtype=float)
    v = df_events[state_col].to_numpy(dtype=float)

    segment_areas = v[:-1] * np.diff(t)
    cum_area_at_breakpoint = np.concatenate([[0.0], np.cumsum(segment_areas)])

    idx = np.searchsorted(t, query_times, side="right") - 1
    safe_idx = np.clip(idx, 0, len(t) - 1)

    cum_integral = cum_area_at_breakpoint[safe_idx] + v[safe_idx] * (query_times - t[safe_idx])

    return np.where(idx < 0, 0.0, cum_integral)

def _compute_state(events: list, df_bins: pd.DataFrame, state_col: str, output_col: str) -> pd.DataFrame:
    """
    Compute the weighted average of a piecewise constant state variable over time bins.
    """
    out = df_bins[["minute", "minute_end"]].copy()

    if not events:
        out[output_col] = 0.0
        return out[["minute", output_col]]

    starts = out["minute"].to_numpy(dtype=float)
    ends = out["minute_end"].to_numpy(dtype=float)

    cum_start = _time_weighted_cumulative(events, state_col, starts)
    cum_end = _time_weighted_cumulative(events, state_col, ends)

    bin_duration = ends - starts

    out[output_col] = np.where(
        bin_duration > 0,
        (cum_end - cum_start) / bin_duration,
        0.0,
    )

    return out[["minute", output_col]]

def get_df_timeline(result, timebin, server_registry: dict) -> pd.DataFrame:
    pax_data = result.pax_data
    intervals = result.intervals
    start_dt = result.start_dt

    bin_minutes = float(timebin)

    candidate_end_minutes = []

    candidate_end_minutes.extend(x["sim_minute"] for x in result.queue_var)
    candidate_end_minutes.extend(x["sim_minute"] for x in result.server_var)

    candidate_end_minutes.extend(
        p.arrival_min
        for p in pax_data
        if p.arrival_min is not None
    )

    candidate_end_minutes.extend(
        p.end_min
        for p in pax_data
        if p.end_min is not None
    )

    candidate_end_minutes.extend(
        _interval_to_min(iv, start_dt)[1]
        for iv in intervals
    )

    if candidate_end_minutes:
        end_min = np.ceil(max(candidate_end_minutes) / bin_minutes) * bin_minutes
        end_min += bin_minutes
    else:
        end_min = bin_minutes

    minutes = np.arange(0, end_min, bin_minutes)

    df = pd.DataFrame({"minute": minutes})
    df["minute_end"] = df["minute"] + bin_minutes

    df_flow = _compute_flow_metrics(pax_data, bin_minutes)
    df_capacity = _compute_capacity(df, intervals, start_dt)

    rate_by_label, duration = get_processing_rate_by_label(server_registry)
    df_rate = _compute_service_rate(df, intervals, start_dt, rate_by_label, duration=duration)

    df_queue = _compute_state(
        result.queue_var,
        df,
        state_col="queue_length",
        output_col="queue_length",
    )

    df_servers = _compute_state(
        result.server_var,
        df,
        state_col="occupied_servers",
        output_col="occupied_servers",
    )

    df = (
        df
        .merge(df_flow, on="minute", how="left")
        .merge(df_capacity, on="minute", how="left")
        .merge(df_rate, on="minute", how="left")
        .merge(df_queue, on="minute", how="left")
        .merge(df_servers, on="minute", how="left")
    )

    fill_cols = [
        "arrival_count",
        "arrival_rate",
        "complete_count",
        "processing_rate",
        "queue_length",
        "occupied_servers",
        "capacity",
    ]

    df[fill_cols] = df[fill_cols].fillna(0)

    df["theoretical_processing_rate"] = bin_minutes * df["service_rate"]

    df["expected_qtime_min"] = np.where(
        df["service_rate"] > 0,
        df["queue_length"] / df["service_rate"],
        np.nan,
    )

    df["utilization_avg_pct"] = np.where(
        df["capacity"] > 0,
        (df["occupied_servers"] / df["capacity"]).clip(upper=1) * 100,
        0,
    )

    df["time_bin"] = [
        start_dt + dt.timedelta(minutes=float(m))
        for m in df["minute"]
    ]

    return df[
        [
            "time_bin",
            "minute",
            "arrival_count",
            "arrival_rate",
            "complete_count",
            "processing_rate",
            "queue_length",
            "occupied_servers",
            "capacity",
            "service_rate",
            "theoretical_processing_rate",
            "expected_qtime_min",
            "utilization_avg_pct",
        ]
    ]

def get_df_pax(pax_data: list, simulation_start_dt: dt.datetime) -> pd.DataFrame:

    if not pax_data:
        return pd.DataFrame()

    df = pd.DataFrame({
        "id": [p.id for p in pax_data],
        "segment": [p.segment for p in pax_data],
        "flight_number": [p.flight_number for p in pax_data],
        "flight_departure_dt": [p.flight_departure_dt for p in pax_data],
        "arrival_dt": [p.arrival_dt for p in pax_data],
        "processing_time": [p.processing_time for p in pax_data],
        "server_id": [p.server_id for p in pax_data],
        "arrival_min": [p.arrival_min for p in pax_data],
        "start_min": [p.start_min for p in pax_data],
        "end_min": [p.end_min for p in pax_data],
    })

    for col in ["start_min", "end_min"]:
        df[col.replace("_min", "_dt")] = df[col].apply(
            lambda x: simulation_start_dt + dt.timedelta(minutes=x)
            if pd.notna(x) else pd.NaT
        )

    df["queue_time"] = df["start_min"] - df["arrival_min"]
    df["time_to_departure"] = (
        df["flight_departure_dt"] - df["end_dt"]
    ).dt.total_seconds() / 60

    df["served"] = df["end_dt"].notna()

    return df.drop(columns=["arrival_min", "start_min", "end_min"])

def build_empty_simulation_result(seed, intervals, timebin) -> dict:
    # timebin arriva come intero in minuti (single_scenario_worker passa
    # task.timebin invariato): serve l'unità "min" perché pandas accetti la
    # stringa come frequenza (bare "5" non è una freq valida).
    freq = f"{timebin}min"

    start = pd.Timestamp(min(iv.start for iv in intervals)).floor(freq)
    end = pd.Timestamp(max(iv.end for iv in intervals)).ceil(freq)

    bins = pd.date_range(start=start, end=end, freq=freq)

    df_timeline = pd.DataFrame({"time_bin": bins[:-1]})
    bin_minutes = float(timebin)
    df_timeline["minute"] = np.arange(len(df_timeline)) * bin_minutes

    cols_zero = [
        "arrival_count",
        "arrival_rate",
        "complete_count",
        "processing_rate",
        "queue_length",
        "occupied_servers",
        "capacity",
        "theoretical_processing_rate",
        "utilization_avg_pct",
    ]

    for col in cols_zero:
        df_timeline[col] = 0.0

    for iv in intervals:
        mask = (
            (df_timeline["time_bin"] >= iv.start) &
            (df_timeline["time_bin"] < iv.end)
        )
        df_timeline.loc[mask, "capacity"] = iv.n_servers

    df_timeline["seed"] = seed

    kpis = _empty_kpis()
    kpis = dataclasses.replace(
        kpis,
        seed=seed,
    )

    return {
        "df_timeline": df_timeline,
        "kpis": kpis,
        "df_pax": pd.DataFrame(),
        "df_queue_cdf": pd.DataFrame(),
    }

def wait_metrics(df_pax: pd.DataFrame, intervals: list = None, slot_minutes: float = 15.0, over_min: int = 20) -> dict:
    """
    Compute waiting time metrics for the passengers of the simulation.
    Same metrics as fluid_approx.fluid_stats, from the passengers of the simulation (df_pax of SimulatorResults):
        total      sum of the queue times, averaged over the scenarios [pax * min]
        mean       total queue time of all the scenarios / passengers of all the scenarios [min]
        p50, p95   median and 95th percentile of the queue time of all the passengers of all the scenarios together [min]
    queue_time = service start - arrival. Every passenger must be served (use a drain_rate), otherwise the wait is not defined.
    With `intervals` (the schedule that was simulated) also the idle time of the servers and the use of the drain:
        idle_total  open lane-minutes in which the lane is not serving, averaged over the scenarios [lane * min]
        drain_pax   pax whose service starts after the last server closes (served by the drain), averaged over the scenarios
        drain_slots slots of slot_minutes (on the grid of the day, as the fluid slots) in which the drain completes the service
                    of someone, averaged over the scenarios
    The same definitions as fluid_approx.fluid_stats, so fluid and simulator can be compared.
    """
    q = df_pax["queue_time"].to_numpy(dtype=float)
    if np.isnan(q).any():
        raise ValueError(f"{int(np.isnan(q).sum())} passengers never served: run the simulation with a drain_rate")
    n_scen = int(df_pax["n_scenarios"].iloc[0])
    p50, p95 = np.percentile(q, [50, 95])
    out = {"total": q.sum() / n_scen, "mean": q.mean(), "p50": float(p50), "p95": float(p95),
           "over_" + f"{over_min:g}": float(100.0 * (q > over_min).mean())}
    
    if intervals is not None:
        out.update(_idle_metrics(df_pax, intervals, n_scen))
        out.update(_drain_metrics(df_pax, intervals, n_scen, slot_minutes))
    return out

def _drain_metrics(df_pax: pd.DataFrame, intervals: list, n_scen: int, slot_minutes: float) -> dict:
    """Use of the drain (see wait_metrics): pax served after the closure of the last server, and the slots in which they finish."""
    open_ends = [pd.Timestamp(iv.end) for iv in intervals if len(iv.server_labels)]
    if not open_ends:                                              # no server ever open: everybody is served by the drain
        last_close = pd.Timestamp.min
    else:
        last_close = max(open_ends)
    served = df_pax[df_pax["start_dt"].notna()]
    drained = served[served["start_dt"] >= last_close]
    slots = drained["end_dt"].dt.floor(f"{slot_minutes:g}min")
    n_slots = drained.assign(slot=slots).groupby("scenario_id")["slot"].nunique().sum()
    return {"drain_pax": len(drained) / n_scen, "drain_slots": float(n_slots) / n_scen}

def _idle_metrics(df_pax: pd.DataFrame, intervals: list, n_scen: int) -> dict:
    """Idle time of the servers: open lane-minutes minus the minutes in which they serve (see wait_metrics)."""
    t0 = pd.Timestamp(df_pax["simulation_start_dt"].iloc[0])
    minutes = lambda x: (pd.Timestamp(x) - t0).total_seconds() / 60
    open_of = defaultdict(list)                                    # lane label -> [(start, end)] in minutes from the start
    for iv in intervals:
        for label in iv.server_labels:
            open_of[str(label)].append((minutes(iv.start), minutes(iv.end)))
    open_minutes = sum(e - s for ivs in open_of.values() for s, e in ivs)

    served = df_pax[df_pax["end_dt"].notna()]
    start = ((served["start_dt"] - t0).dt.total_seconds() / 60).to_numpy(float)
    end = ((served["end_dt"] - t0).dt.total_seconds() / 60).to_numpy(float)
    lane = served["server_id"].astype(str).to_numpy()
    busy = 0.0                                                     # over all the scenarios, inside the opening hours
    for label, ivs in open_of.items():
        on = lane == label
        for s, e in ivs:
            busy += float(np.clip(np.minimum(end[on], e) - np.maximum(start[on], s), 0.0, None).sum())

    return {"idle_total": open_minutes - busy / n_scen}