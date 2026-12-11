import pandas as pd
import numpy as np
import datetime as dt
from pathlib import Path
import joblib
from typing import Any, Union, Optional
import os
from app.services.utils import parse_schedule_time, assign_profile
from app.services.entities import Flight
from app.services.arrival_flow import get_arrival_sampler, load_arrival_flow
from app.services.samplers import expected_arrivals

import logging
logger = logging.getLogger(__name__)

# schedule preprocessing

def preprocess_schedule_FLR(dflt: pd.DataFrame, profile_specs: dict = None) -> pd.DataFrame:

    # Clean column names: remove newlines, trim whitespace, and replace multiple spaces with a single space
    dflt.columns = (dflt.columns
        .str.replace('\n', ' ', regex=False)
        .str.strip()
        .str.replace(r'\s+', ' ', regex=True))
    
    # Select and rename columns
    required_columns_map = {
        'Data': 'date',
        'Orario': 'schtime',
        'Numero Volo': 'nflt_num',
        'Codice IATA': 'car',
        'Scalo': 'apt',
        'Modello aerom.': 'ac',
        'Posti offerti': 'seats',
        'Mov.': 'dir',
    }

    # check on required columns
    for col in required_columns_map.keys():
        if col not in dflt.columns:
            raise KeyError(f"Missing required column '{col}' in schedule data.")
    
    dflt = dflt[list(required_columns_map.keys())].copy().rename(columns=required_columns_map)

    # Ensure types: date -> datetime
    dflt['date'] = pd.to_datetime(dflt['date'], format='%d/%m/%Y', errors='coerce')
    if dflt['date'].isnull().any():
        raise ValueError("Some dates in 'date' column could not be parsed.")
    # Ensure types: seats -> int
    dflt['seats'] = pd.to_numeric(dflt['seats'], errors='coerce').fillna(0).astype(int)

    # Extract date part for reference
    dflt['fdate'] = dflt['date'].dt.date

    # Ensure 'schtime' is string and zero-padded to 4 characters, then parse hours and minutes robustly
    dflt["schtime"], dflt["schh"], dflt["schm"] = parse_schedule_time(dflt["schtime"])

    # Compose full datetime
    dflt["fdatetime"] = dflt["date"] + pd.to_timedelta(dflt["schh"], unit="h") + pd.to_timedelta(dflt["schm"], unit="m")
    
    if dflt['fdatetime'].isnull().any():
        raise ValueError("Some scheduled datetimes could not be parsed from date and schtime.")

    # departing flights only
    dflt['dir'] = dflt['dir'].map({"A": "in", "P": "out"})
    dflt = dflt[dflt['dir']=='out'].copy()

    # Fill missing carrier codes
    missing_car = dflt['car'].isna().sum()
    if missing_car > 0:
        logger.info(f"Missing 'car' values: {missing_car} -> replaced with '_'")
    dflt['car'] = (dflt['car'].fillna('_')
        .astype('string')
        .str.strip()
        .str.upper()
        .replace('', '_')
    )

    dflt["apt"] = (
        dflt["apt"]
        .fillna("_")
        .astype("string")
        .str.strip()
        .str.upper()
        .replace("", "_")
    )

    dflt["nflt"] = (
        dflt["car"].fillna("_").astype("string").str.strip()
        + " "
        + dflt["nflt_num"].fillna("").astype("string").str.strip()
            .str.replace(r"^0+(?=.)", "", regex=True)
    )
    dflt.drop(columns=["nflt_num"], inplace=True)

    # Fill missing aircraft IATA codes
    missing_ac = dflt["ac"].isna().sum()
    if missing_ac > 0:
        logger.info(f"Missing 'ac' values: {missing_ac} -> replaced with '_'")
    dflt["ac"] = (dflt["ac"].fillna("_")
        .astype("string")
        .str.strip()
        .str.upper()
        .replace('', '_')
    )

    if profile_specs is None:
        profile_specs = {}
    dflt["flight_type"] = dflt.apply(assign_profile, axis=1, profile_specs=profile_specs)

    return dflt

def get_flights(
    schedule: pd.DataFrame,
    pax_model_path: Optional[Union[str, os.PathLike]] = None,
    arrival_model: Union[str, os.PathLike, Any] = None,
    ) -> tuple[pd.Series, list[Flight]]:
    """
    Returns expected arrivals and flights list.

    pax_model_path: path to the prediction model for passngers, not used if the schedule already has the column 'pax_standard'.
    arrival_model: path to the arrival flow (.pt) or the flow already loaded with load_arrival_flow.
    """
    empty = (pd.Series(dtype=float, index=pd.DatetimeIndex([])), [])

    if schedule.empty:
        logger.warning("Schedule DataFrame is empty")
        return empty
    if arrival_model is None:
        raise ValueError("arrival_model is required")

    if isinstance(arrival_model, (str, os.PathLike)):
        arrival_model = load_arrival_flow(arrival_model)

    if 'pax_standard' in schedule.columns:
        schedule_pred = schedule.copy()
    else:
        if pax_model_path is None:
            raise ValueError("pax_model_path is required if schedule does not have 'pax_standard' column")
        logging.info("Predicting pax")
        schedule_pred = predict_pax(df=schedule.copy(), path=pax_model_path)

    flight_demand = build_flight_demand(schedule_pred, arrival_model=arrival_model)

    if not flight_demand:
        logger.warning("No flights left after build_flight_demand: no expected arrivals")
        return empty

    arrivals = expected_arrivals(flight_demand)
    return arrivals, flight_demand

def predict_pax(df: pd.DataFrame, path: str) -> pd.DataFrame:

    df = df.copy()

    if df.empty:
        df["pax_standard"] = pd.Series(dtype="int64")
        return df

    required_source_columns = {
        "fdatetime",
        "car",
        "seats",
        "apt",
        "ac",
    }

    missing_columns = (required_source_columns - set(df.columns))

    if missing_columns:
        raise KeyError(f"Missing prediction columns: {sorted(missing_columns)}")

    df["fdatetime"] = pd.to_datetime(df["fdatetime"], errors="coerce")

    if df["fdatetime"].isna().any():
        raise ValueError("Some values in 'fdatetime' are invalid.")

    invalid_seats = (df["seats"].isna() | (df["seats"] <= 0))

    if invalid_seats.any():
        invalid_flights = df.loc[invalid_seats, "nflt"].tolist()
        raise ValueError(f"Missing or invalid aircraft capacity for flights: {invalid_flights}")

    # Load trained model + preprocessing objects
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    try:
        bundle = joblib.load(path)
    except Exception as e:
        raise RuntimeError(f"Unable to load model bundle from {path}") from e

    required_keys = {
        "model",
        "apt_encoder",
        "other_encoder",
        "features",
        "apt_column",
        "other_categorical_columns",
        "numeric_columns",
    }

    missing_keys = required_keys - bundle.keys()

    if missing_keys:
        raise KeyError(f"Invalid model bundle. Missing keys: {sorted(missing_keys)}")

    model = bundle["model"]
    apt_encoder = bundle["apt_encoder"]
    other_encoder = bundle["other_encoder"]
    features = bundle["features"]
    apt_column = bundle["apt_column"]
    other_categorical_columns = bundle["other_categorical_columns"]
    numeric_columns = bundle["numeric_columns"]

    # Temporal features
    df["month"] = df["fdatetime"].dt.month_name(locale="en_US")
    df["week_day"] = df["fdatetime"].dt.day_name(locale="en_US")

    hour_decimal = (df["fdatetime"].dt.hour + df["fdatetime"].dt.minute / 60)

    df["sin_hour"] = np.sin(
        2 * np.pi * hour_decimal / 24
    )

    df["cos_hour"] = np.cos(
        2 * np.pi * hour_decimal / 24
    )

    # Prepare model input
    X_pred = df[features].copy()

    # Airport encoding
    X_pred_apt = apt_encoder.transform(X_pred[apt_column])
    apt_names = apt_encoder.get_feature_names_out(apt_column)

    # Other categorical encoding
    X_pred_other = other_encoder.transform(X_pred[other_categorical_columns])
    other_names = other_encoder.get_feature_names_out(other_categorical_columns)

    # Assemble final matrix
    X_pred_model = pd.concat(
        [
            X_pred[numeric_columns].reset_index(drop=True),

            pd.DataFrame(
                X_pred_apt,
                columns=apt_names,
            ),

            pd.DataFrame(
                X_pred_other,
                columns=other_names,
            ),
        ],
        axis=1,
    )

    # Same column order used during training
    X_pred_model = X_pred_model[model.feature_names_in_]

    # Predict pax
    pax_pred = model.predict(X_pred_model)
    pax_pred = np.rint(pax_pred).astype(int)

    df["pax_standard"] = pax_pred
    df["flight_type"] = "standard"

    cols_to_drop = [
        "country",
        "schh",
        "schm",
        "month",
        "week_day",
        "sin_hour",
        "cos_hour",
    ]

    df = df.drop(columns=cols_to_drop, errors="ignore")

    return df

# registry preprocessing

def _validate_processing_params(server_label: str, params: dict) -> None:
    """
    Validate processing distribution parameters for a server.
    """
    dist_name = params.get("dist")

    if dist_name == "gamma":
        required = {"shape", "scale"}
    elif dist_name == "gaussian":
        required = {"mean", "sigma"}
    elif dist_name == "exponential":
        required = {"scale"}
    else:
        raise ValueError(f"Unsupported processing distribution for server {server_label}: {dist_name}")

    missing = required - set(params)

    if missing:
        raise ValueError(f"Missing processing parameters for server {server_label}: {sorted(missing)}")

    if float(params.get("shift", 0)) < 0:
        raise ValueError(f"Shift for server {server_label} cannot be negative.")

    for parameter in required:
        if float(params[parameter]) <= 0:
            raise ValueError(f"{parameter} for server {server_label} must be positive.")

def _processing_unit_to_minutes(processing_unit: int) -> float:
    """Validate and return a processing window expressed in minutes."""

    if isinstance(processing_unit, bool) or not isinstance(processing_unit, int):
        raise TypeError("processing_unit must be an integer expressed in minutes.")

    if processing_unit <= 0:
        raise ValueError("processing_unit must be positive.")

    return float(processing_unit)

def build_processing_params_by_server(
    registry: dict,
    default_dist: str = "exponential",
    default_shape: float = 1.6,
    default_shift: float = 0.07,
    ) -> dict[int, dict]:
    """
    Build processing distribution parameters for each server.

    If a server does not explicitly define a distribution (`dist`),
    processing parameters are derived from:

        processing_rate
        processing_unit (in minutes)
    """

    if not isinstance(registry, dict) or not registry:
        raise ValueError("Registry must be a non-empty dictionary.")

    processing_params_by_server = {}
    labels = set()

    for server_id, server in registry.items():

        if not isinstance(server, dict):
            raise TypeError(f"Invalid registry entry {server_id}: expected dict.")

        # validate label
        label = str(server.get("label", "")).strip()

        if not label:
            raise ValueError(f"Missing server label for registry entry {server_id}.")
        if label in labels:
            raise ValueError(f"Duplicate server label in registry: {label}")
        labels.add(label)

        # validate priority
        priority = server.get("priority", 10**9)

        try:
            priority = int(priority)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Priority for server {label} must be an integer.") from exc

        if priority < 0:
            raise ValueError(f"Priority for server {label} must be non-negative.")

        params = server.copy()
        params["priority"] = priority

        dist_name = params.get("dist")

        # If no explicit distribution is supplied, derive Exponential
        # parameters from the average processing rate.

        if dist_name is None:
            processing_rate = params.get("processing_rate")
            processing_unit = params.get("processing_unit")

            if processing_rate is None:
                raise ValueError(f"Server {label} must contain either 'dist' or 'processing_rate'.")

            if processing_unit is None:
                raise ValueError(f"Server {label} with 'processing_rate' must also contain 'processing_unit'.")

            try:
                processing_rate = float(processing_rate)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"processing_rate for server {label} must be numeric.") from exc

            if processing_rate <= 0:
                raise ValueError(f"processing_rate for server {label} must be positive.")

            # Convert the rate window to minutes
            rate_window_minutes = _processing_unit_to_minutes(processing_unit)

            # Mean processing time per job, expressed in minutes
            mean_processing_time = (rate_window_minutes / processing_rate)

            if default_dist == "gamma":
                params.update(
                    {
                        "dist": "gamma",
                        "shape": float(default_shape),
                        "scale": (mean_processing_time - default_shift) / default_shape,
                        "shift": float(default_shift),
                    }
                )
            else:  # exponential
                params.update(
                    {
                        "dist": "exponential",
                        "scale": mean_processing_time - default_shift,
                        "shift": float(default_shift),
                    }
                )

            if params["scale"] <= 0:
                raise ValueError(f"Invalid Gamma parameters for server {label}: shift must be lower than the mean processing time.")

        _validate_processing_params(server_label=label, params=params)

        processing_params_by_server[server_id] = params

    return processing_params_by_server

def add_fixed_server(server_registry: dict, fixed_server: Optional[dict], **dist_kwargs) -> dict:
    """
    Registry for the simulator: the (already built) registry of the lanes to optimise plus the fixed lane.

    The fixed lane is kept out of the registry of the planners (MILP, pipeline, SA), but its schedule contains its label, so the
    simulator needs it. It is built with the same builder, from the same keys as fixed_server (processing_rate pax every
    processing_unit minutes), with the highest priority (0).
    fixed_server : dict of solve_weekly_milp or None (the registry is returned as it is)
    dist_kwargs  : the arguments given to build_processing_params_by_server for the registry (default_dist, default_shape,
                   default_shift), so that the fixed lane has the same kind of service time
    Use it only for the simulation: the result must not be passed to the planners, where the fixed lane would be a lane to optimise.
    """
    if not isinstance(fixed_server, dict) or not fixed_server:
        return server_registry
    label = str(fixed_server["label"])
    if label in {str(s["label"]) for s in server_registry.values()}:
        raise ValueError(f"fixed_server label {label!r} is already in the registry")
    keys = list(server_registry)
    key = max(keys) + 1 if all(isinstance(k, int) for k in keys) else label
    entry = {"label": label, "processing_rate": fixed_server["processing_rate"],
             "processing_unit": fixed_server["processing_unit"], "priority": 0}
    built = build_processing_params_by_server({key: entry}, **dist_kwargs)[key]
    return {key: built, **server_registry}

# flight demand preprocessing

def _falls_back_to_unk(arrival_model: dict, car, month, time_band, apt) -> bool:
    lookup = arrival_model["code_lookup"]
    values = [car, month, time_band, apt]
    return any(val not in lookup[col] for col, val in zip(arrival_model["cat_cols"], values))

def build_flight_demand(schedule: pd.DataFrame, arrival_model: dict) -> list[Flight]:

    df = schedule.copy()
    df["fdatetime"] = pd.to_datetime(df["fdatetime"], errors="coerce")

    # construct regressors for arrival model
    df["month"] = df["fdatetime"].dt.month_name(locale="en_US")
    df["time_band"] = pd.cut(
        df["fdatetime"].dt.hour,
        bins=[-1, 5, 9, 13, 17, 21, 23],
        labels=["00-05", "06-09", "10-13", "14-17", "18-21", "22-23"],
    ).astype(str)

    pax_cols = [c for c in df.columns if c.startswith("pax_")]

    out = []
    unk_count = 0

    for row in df.itertuples(index=False):

        if pd.isna(row.fdatetime):
            continue

        pax_segments = {
            col.removeprefix("pax_"): int(0 if pd.isna(getattr(row, col)) else getattr(row, col))
            for col in pax_cols
        }

        flight_number = str(row.nflt).strip()
        departure_dt = pd.Timestamp(row.fdatetime).to_pydatetime()

        normalized_flight_number = "".join(flight_number.split())
        flight_key = f"{normalized_flight_number}_{departure_dt:%Y%m%d%H%M}"

        car = str(getattr(row, "car", ""))
        apt = str(getattr(row, "apt", ""))
        month = str(row.month)
        time_band = str(row.time_band)

        sampler = get_arrival_sampler(arrival_model, car, month, time_band, apt)

        if _falls_back_to_unk(arrival_model, car, month, time_band, apt):
            unk_count += 1

        out.append(
            Flight(
                flight_key=flight_key,
                flight_number=flight_number,
                departure_dt=departure_dt,
                pax_segments=pax_segments,
                flight_type=str(getattr(row, "flight_type", "standard")),
                carrier=str(getattr(row, "car", "")),
                destination=str(getattr(row, "apt", "")),
                aircraft=str(getattr(row, "ac", "")),
                arrival_sampler=sampler
            )
        )

    if out and unk_count / len(out) > 0.10:
        logger.warning(f"More than 10% of flights ({unk_count}/{len(out)}) fall back to the unknown arrival sampler.")

    return out

