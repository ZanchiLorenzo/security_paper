import pandas as pd
import numpy as np

PROFILES = {
    "bimodal": [(8.0, 1.6, 0.5), (17.0, 2.0, 0.5)],
    "morning": [(7.0, 1.2, 0.45), (12.5, 1.4, 0.30), (18.0, 1.6, 0.25)],
    "midday":  [(7.5, 1.2, 0.30), (13.0, 1.4, 0.45), (18.5, 1.6, 0.25)],
    "evening": [(7.0, 1.2, 0.30), (12.5, 1.4, 0.35), (18.0, 1.8, 0.35)],
    "late":    [(8.0, 1.3, 0.35), (14.0, 1.4, 0.35), (19.0, 1.8, 0.30)],
}
BACKGROUND = 0.25             # default share of the flights spread uniformly 06:00-22:00: no empty hours between the peaks
PEAK_JITTER_H = 0.3
FIRST_H, LAST_H = 5, 22

CATALOG_COLS = ["car", "apt", "ac", "seats", "flight_type"]

def _departure_minutes(profile, n: int, rng, background: float = BACKGROUND) -> np.ndarray:
    """
    n departure times (minutes from midnight, multiples of 5) drawn from the profile. background = share of the flights
    spread evenly over 06:00-22:00 instead of in the peaks (one flight in each of equal sub-intervals, so that a flat day is
    really flat and not a random uniform with its own clusters): 0 = only peaks, 1 = flat day.
    """
    if profile is None:
        hours = rng.uniform(6.0, 22.0, n)
    else:
        mean, sd, weight = (np.array(x, dtype=float) for x in zip(*profile))
        # fixed share of flights per peak (not random): every day keeps all its peaks, whatever the number of flights
        share = weight / weight.sum() * n
        cnt = np.maximum(np.floor(share).astype(int), min(2, n // len(profile)))
        while cnt.sum() < n:
            cnt[np.argmax(share - cnt)] += 1
        while cnt.sum() > n:
            cnt[np.argmax(cnt - share)] -= 1
        comp = rng.permutation(np.repeat(np.arange(len(profile)), cnt))
        mean = mean + rng.normal(0, PEAK_JITTER_H, len(mean))      # the peaks of this day
        hours = rng.normal(mean[comp], sd[comp])
        n_bg = int(round(background * n))
        if n_bg:                                              # evenly spread: one flight in each of n_bg equal sub-intervals
            hours[rng.permutation(n)[:n_bg]] = 6.0 + 16.0 * (rng.permutation(n_bg) + rng.uniform(0, 1, n_bg)) / n_bg
    hours = np.clip(hours, FIRST_H, LAST_H)
    return (np.round(hours * 60 / 5) * 5).astype(int)

def make_fake_schedule(n_weeks: int = 5, start: str = "2026-06-01", flights_per_day: int = 42,
                       catalog: pd.DataFrame = None, profiles: dict = PROFILES, seed: int = 0, pax_col: str = "pax_standard",
                       background=BACKGROUND) -> pd.DataFrame:
    """
    n_weeks weeks from `start` (a Monday; 2026-06-01 is one), only departures (dir = "out").
    Every day has the same flights (flights_per_day of them, daily flights with the same number), hence the same number of
    flights and the same pax on every day of every week; what changes from day to day is only when they depart (the profile
    of the week, the jitter of its peaks and the background share of the day).
    flights_per_day : number of flights of every day
    pax of a flight  = its seats (full flights): deterministic, the same flight has the same pax on every day.
    catalog         : DataFrame with car, apt, ac, seats, flight_type (e.g. the real schedule_std: its "out" flights are used); the flights
                      take these combinations, so that the arrival model sees values it knows.
    profiles        : {name: profile} instead of PROFILES; week w uses the profile number w modulo their count.
    background      : share of the flights of a day spread uniformly 06:00-22:00 instead of in the peaks (0 = only peaks,
                      1 = flat day). A number: the same on every day (the default 0.25 gives the schedules made so far). A pair
                      (lo, hi): every day draws its own share in U(lo, hi), so the horizon mixes peaked and flat days.
    Returns a DataFrame with the columns of schedule_std plus `pax_col` (float).
    """
    start = pd.Timestamp(start).normalize()
    if start.weekday() != 0:
        raise ValueError(f"start must be a Monday, {start.date()} is a {start.day_name()}")
    n_flights = int(flights_per_day)
    if n_flights < 1:
        raise ValueError("flights_per_day must be >= 1")
    if not np.isscalar(background) and not (len(background) == 2 and 0 <= background[0] <= background[1] <= 1):
        raise ValueError("background must be a number in [0, 1] or a pair (lo, hi) with 0 <= lo <= hi <= 1")
    if catalog is None or not isinstance(catalog, pd.DataFrame):
        raise ValueError("catalog must be a DataFrame")

    if "dir" in catalog.columns:
        catalog = catalog[catalog["dir"] == "out"].copy()
    cat = catalog[CATALOG_COLS].drop_duplicates().reset_index(drop=True)
    if cat.empty:
        raise ValueError("the catalog has no flight")
    names = list(profiles)

    # the flights of a day: the same on every day
    rng = np.random.default_rng(seed)
    pool = cat.iloc[rng.integers(0, len(cat), n_flights)].reset_index(drop=True)
    numbers = rng.choice(np.arange(1000, 10000), size=n_flights, replace=False)
    pool = pool.assign(nflt=[f"{c} {k}" for c, k in zip(pool["car"], numbers)])
    pool[pax_col] = pool["seats"].astype(float)

    parts = []
    for w in range(int(n_weeks)):
        profile = profiles[names[w % len(names)]]
        for d in range(7):
            day = start + pd.Timedelta(days=7 * w + d)
            flights = pool.copy()
            if np.isscalar(background):
                bg = float(background)
            else:                                             # own stream: the draws of the peaks do not change
                lo, hi = background
                bg = float(np.random.default_rng([seed, w, d, 1]).uniform(lo, hi))
            minutes = _departure_minutes(profile, len(flights), np.random.default_rng([seed, w, d]), bg)
            flights["date"] = day
            flights["schh"], flights["schm"] = minutes // 60, minutes % 60
            parts.append(flights)
    df = pd.concat(parts, ignore_index=True)

    df["schtime"] = df["schh"].map("{:02d}".format) + df["schm"].map("{:02d}".format)
    df["fdatetime"] = df["date"] + pd.to_timedelta(df["schh"] * 60 + df["schm"], unit="min")
    df["fdate"] = df["date"].dt.date
    df["dir"] = "out"
    df = df.sort_values(["fdatetime", "nflt"], kind="stable").reset_index(drop=True)
    df = df.astype({"car": "string", "apt": "string", "ac": "string", "nflt": "string", "seats": "int32",
                    "schh": "int32", "schm": "int32", "schtime": object, "dir": object, "flight_type": object,
                    "date": "datetime64[ns]", "fdatetime": "datetime64[ns]", pax_col: "float64"})
    return df[["date", "schtime", "car", "apt", "ac", "seats", "dir", "fdate", "schh", "schm", "fdatetime", "nflt", "flight_type", pax_col]]