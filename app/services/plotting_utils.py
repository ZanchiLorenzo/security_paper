from matplotlib import pyplot as plt
import numpy as np
import datetime as dt
import pandas as pd
import matplotlib.dates as mdates
from app.services import utils
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle, Patch
from scipy.stats import gaussian_kde
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from app.services.coverage_dp import effective_grid
import json

GREY, ORANGE, RED, WHITE = "#9e9e9e", "#00b70f", "#ff0000", "#ffffff"

def _shifts_label(schedule):
    lens = pd.Series([(pd.Timestamp(e) - pd.Timestamp(s)) / pd.Timedelta(hours=1) for v in schedule.values() for s, e in v]).round(2)
    counts = lens.value_counts().sort_index()
    return " + ".join(f"{n}×{h:g}h" for h, n in counts.items()) or "no shifts"

def plot_day(server_schedule, 
             curves, 
             demand_grid=None, 
             labels=None, 
             demand_grid_eff=None, 
             sim_timeline=None, sim_metrics=None, metrics=None,
             title_prefix="", queue_max=None):
    
    col = dict(covered=GREY, idle=RED, uncovered=ORANGE)
    for c in ("time", "demand", "processing"):
        if c not in curves:
            raise ValueError(f"curves needs a column {c!r}")
    tv = pd.to_datetime(curves["time"]).reset_index(drop=True)
    bm = (tv.iloc[1] - tv.iloc[0]) / pd.Timedelta(minutes=1)
    x0 = mdates.date2num(tv)
    width = bm / 1440
    x_edges = np.append(x0, x0[-1] + width)
    sched = {str(k): v for k, v in server_schedule.items()}
 
    # ---- grid
    D = D_ref = None
    if demand_grid is not None or demand_grid_eff is not None:
        D_ref = None if demand_grid is None else np.asarray(demand_grid, dtype=float)
        D = np.asarray(demand_grid_eff if demand_grid_eff is not None else demand_grid, dtype=float)   # grid that is coloured
        if D_ref is not None and D_ref.shape != D.shape:
            raise ValueError("demand_grid and demand_grid_eff must have the same shape")
        if labels is None:
            raise ValueError("labels is required with a demand grid")
        rows = [str(l) for l in labels]
        if D.shape[0] != len(rows):
            raise ValueError(f"the grid has {D.shape[0]} rows, labels {len(rows)}")
        if D.shape[1] > len(tv):
            raise ValueError(f"the grid has {D.shape[1]} columns, curves only {len(tv)} rows")
        if D_ref is not None and demand_grid_eff is None:
            D_ref = None
    else:
        rows = [str(l) for l in sched]
    unknown = set(sched) - set(rows)
    if unknown:
        raise ValueError(f"lanes {sorted(unknown)} of server_schedule are not in labels")
    n_rows = max(len(rows), 1)
    has_q, has_sim = "queue_end" in curves, sim_timeline is not None and len(sim_timeline) > 0
 
    fig, (ax, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(10, 0.25 * n_rows + 4.5),
                                       gridspec_kw={"height_ratios": [2, 2, 2]})
    # ---- panel 1: grid (if any) and blocks
    if D is not None:
        T = D.shape[1]
        cov = np.zeros(D.shape, bool)
        for c, lab in enumerate(rows):
            for s, e in sched.get(lab, []):
                cov[c] |= ((tv.iloc[:T] >= pd.Timestamp(s)) & (tv.iloc[:T] < pd.Timestamp(e))).to_numpy()
        xg, edge = x0[:T], dict(edgecolor="lightgray", linewidth=0.3)
        for c in range(n_rows):
            d, k = D[c], cov[c]
            ax.bar(xg, np.where(k, d, 0), width=width, bottom=c, align="edge", color=col["covered"], **edge)
            ax.bar(xg, np.where(k, 1 - d, 0), width=width, bottom=c + np.where(k, d, 0), align="edge", color=col["idle"], **edge)
            ax.bar(xg, np.where(~k, d, 0), width=width, bottom=c, align="edge", color=col["uncovered"], **edge)
            ax.bar(xg, np.where(~k, 1 - d, 0), width=width, bottom=c + np.where(~k, d, 0), align="edge", color=WHITE, **edge)
        if D_ref is not None:                                  # original (not inherited) demand of each row, outlined
            xe_g = np.append(xg, xg[-1] + width)
            segs = []
            for c in range(n_rows):
                v = np.where(D_ref[c] > 1e-9, D_ref[c], 0.0)
                above = D_ref[c + 1] > 1e-9 if c + 1 < n_rows else np.zeros(T, dtype=bool)
                for k in range(T):
                    if v[k] <= 0 or (v[k] >= 1 - 1e-9 and above[k]):
                        continue
                    segs.append([(xe_g[k], c + v[k]), (xe_g[k + 1], c + v[k])])
                vv = np.concatenate([[0.0], v, [0.0]])
                for k in range(T + 1):
                    if vv[k] != vv[k + 1]:
                        segs.append([(xe_g[k], c + vv[k]), (xe_g[k], c + vv[k + 1])])
            ax.add_collection(LineCollection(segs, colors="black", linewidths=0.8, zorder=4))
    multi_length = len({round((pd.Timestamp(e) - pd.Timestamp(s)) / pd.Timedelta(hours=1), 3) for v in sched.values() for s, e in v}) > 1
    for r, lab in enumerate(rows):
        for s, e in sched.get(lab, []):
            a, b = mdates.date2num(pd.Timestamp(s)), mdates.date2num(pd.Timestamp(e))
            if D is None:
                ax.add_patch(Rectangle((a, r + 0.1), b - a, 0.8, fc=GREY, ec="black", lw=1.2, alpha=0.85))
                ax.text((a + b) / 2, r + 0.5, f"{(b - a) * 24:g}h", ha="center", va="center", fontsize=8, color="white")
            else:
                ax.add_patch(Rectangle((a, r), b - a, 1, fill=False, edgecolor="black", linewidth=1.6))
                if multi_length:
                    ax.text((a + b) / 2, r + 0.5, f"{(b - a) * 24:g}h", ha="center", va="center", fontsize=8)
    ax.set_ylim(0, n_rows); ax.set_yticks(np.arange(n_rows) + 0.5)                # row 0 (highest priority) at the bottom
    ax.set_yticklabels([f"server {l}" for l in rows])
    if D is not None:
        handles = [Patch(color=col["covered"], label="demand covered"), Patch(color=col["idle"], label="idle capacity"),
                   Patch(color=col["uncovered"], label="demand uncovered")]
        if D_ref is not None:
            handles.append(Line2D([0], [0], color="black", lw=0.8, label="original layer demand"))
        ax.legend(handles=handles, loc="upper right", fontsize=6.5, handlelength=1.2, borderpad=0.4, labelspacing=0.3)
 
    # ---- panel 2: demand and processing (pax per slot)
    dem, proc = curves["demand"].to_numpy(float), curves["processing"].to_numpy(float)
    within = np.minimum(dem, proc)
    pct = within.sum() / dem.sum() if dem.sum() > 0 else float("nan")
    ax2.stairs(within, x_edges, baseline=0, fill=True, color="royalblue", alpha=0.35, linewidth=0,
               label=f"demand within capacity ({pct:.1%})")
    ax2.stairs(dem, x_edges, label="arrivals", color="royalblue", linewidth=1.5)
    ax2.stairs(proc, x_edges, label="capacity (scheduled servers)", color="tab:green", linewidth=1.5)
    ax2.set_ylabel(f"passengers / {bm:g} min"); ax2.legend(fontsize=6.5, loc="upper right", handlelength=1.2, borderpad=0.4, labelspacing=0.3)
 
    # ---- panel 3: queue (left axis) and processing rate (right axis), rate in pax per slot of the curves (bm minutes)
    ax3b = ax3.twinx()
    handles = []
    fl_q = curves["queue_end"].to_numpy(float) if has_q else None
    rate_fl = proc + (curves["drain"].to_numpy(float) if "drain" in curves else 0.0)     # fluid capacity, drain included
    drain_txt = " (with drain)" if "drain" in curves else ""
    if has_sim:
        tl = sim_timeline.copy(); tl["time_bin"] = pd.to_datetime(tl["time_bin"])
        tl = tl[tl["time_bin"].dt.date == tv.iloc[0].date()].sort_values("time_bin")
        tb = mdates.date2num(tl["time_bin"])
        sim_bin = float((tl["time_bin"].iloc[1] - tl["time_bin"].iloc[0]) / pd.Timedelta(minutes=1)) if len(tl) > 1 else bm
        k = bm / sim_bin                                                          # sim rate [pax / sim_bin] -> [pax / bm]
        pick = lambda base: f"{base}_median" if f"{base}_median" in tl else f"{base}_mean"
        stat = "median" if "queue_length_median" in tl else "mean"
        if "queue_length_p5" in tl and "queue_length_p95" in tl:
            ax3.fill_between(tb, tl["queue_length_p5"], tl["queue_length_p95"], step="post", color="tab:red", alpha=0.12, linewidth=0)
        l1, = ax3.step(tb, tl[pick("queue_length")], where="post", color="tab:red", linewidth=1.5, label=f"queue sim ({stat}, p5&p95)")
        handles.append(l1)
        if has_q:
            l1b, = ax3.step(x_edges[:-1], fl_q, where="post", color="black", linewidth=1.1, linestyle="--", label="queue fluid")
            handles.append(l1b)
        p_col = pick("processing_rate")
        if p_col in tl:
            if "processing_rate_p5" in tl and "processing_rate_p95" in tl:
                ax3b.fill_between(tb, k * tl["processing_rate_p5"], k * tl["processing_rate_p95"], step="post",
                                  color="tab:green", alpha=0.2, linewidth=0)
            l2, = ax3b.step(tb, k * tl[p_col], where="post", color="tab:green", linewidth=1.5,
                            label=f"processing rate sim ({stat}, p5&p95)")
            handles.append(l2)
        if "theoretical_processing_rate" in tl:
            l3, = ax3b.step(tb, k * tl["theoretical_processing_rate"], where="post", color="tab:green", linewidth=1,
                            linestyle="--", label="theoretical processing rate")
            handles.append(l3)
    else:
        if has_q:
            ax3.stairs(fl_q, x_edges, color="tab:red", linewidth=1.5)
            handles.append(Line2D([0], [0], color="tab:red", lw=1.5, label="queue (fluid)"))
        ax3b.stairs(rate_fl, x_edges, color="tab:green", linewidth=1.5)
        handles.append(Line2D([0], [0], color="tab:green", lw=1.5, label=f"processing rate{drain_txt}"))
    ax3b.set_ylabel(f"processing rate (pax / {bm:g} min)")
    ax3.set_ylabel("queue (pax)"); ax3.set_ylim(0, queue_max); ax3b.set_ylim(bottom=0)
    ax3b.legend(handles=handles, fontsize=6.5, loc="upper right", handlelength=1.2, borderpad=0.4, labelspacing=0.3)
 
    for a_ in (ax, ax2, ax3):
        a_.xaxis.set_major_locator(mdates.HourLocator())
        a_.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        a_.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=range(0, 60, 15)))
        a_.set_axisbelow(True); a_.grid(axis="x", which="major", alpha=0.4)
    day_start = tv.iloc[0].normalize()                                           # always the whole day (00:00 - 24:00) at least
    ax.set_xlim(day_start, max(day_start + pd.Timedelta(days=1), tv.iloc[-1] + (tv.iloc[1] - tv.iloc[0])))
 
    sim_txt = ""
    if sim_metrics:
        sim_txt = f" | wait = {sim_metrics['mean']:.2f} min (p95 {sim_metrics['p95']:.1f}, over 20' {sim_metrics.get('over_20', float('nan')):.1f}%)"
    if metrics:                                       # dict from schedule_metrics.coverage_metrics (+ budget_ratio), values already computed
        cov_txt = (f"covered demand = {metrics['coverage']:.1f}% | excess capacity = {metrics['excess_capacity']:.1f}%"
                   + (f" | budget ratio = {metrics['budget_ratio']:.2f}" if metrics.get("budget_ratio") is not None else ""))
    else:
        cov_txt = f"coverage = {pct:.1%}"             # fallback: previous behaviour
    title = f"L: {_shifts_label(sched)} | {cov_txt}\n{sim_txt}"
    fig.suptitle(f"{title_prefix} {title}" if title_prefix else title, fontsize=10)

    fig.autofmt_xdate(rotation=90)
    fig.tight_layout()
    plt.show()












def coverage_mask(blocks, labels, shape):
    """Boolean (n_rows, T) mask of covered cells."""
    row_of = {l: c for c, l in enumerate(labels)}
    cov = np.zeros(shape, dtype=bool)
    for label, bl in blocks.items():
        if label not in row_of:
            raise ValueError(f"label {label!r} not in labels")
        for s, l in bl:
            if s < 0 or s + l > shape[1]:
                raise ValueError(f"block ({s},{l}) of {label!r} exceeds the grid (T={shape[1]})")
            cov[row_of[label], s:s + l] = True
    return cov

def coverage_from_arrays(D, blocks, labels, theta):
    """-> cov mask, objective = covered - theta * capacity (theta: number or one value per row), coverage = covered/total."""
    D = np.asarray(D, dtype=np.float64)
    cov = coverage_mask(blocks, labels, D.shape)
    theta_rows = np.asarray(theta, dtype=np.float64)
    if theta_rows.ndim == 0:
        theta_rows = np.full(D.shape[0], float(theta_rows))
    elif theta_rows.size < D.shape[0]:                           # rows without a server never have blocks
        theta_rows = np.pad(theta_rows, (0, D.shape[0] - theta_rows.size))
    total = float(D.sum())
    C = float(D[cov].sum())
    capacity = float((theta_rows[:, None] * cov).sum())          # sum over covered slots of theta_row
    return cov, C - capacity, (C / total if total > 0 else 1.0)

def processing_from_blocks(blocks, rate_by_label, T):
    """Capacity per bin (pax/bin) = sum of the rates of the open lanes."""
    out = np.zeros(T)
    for label, bl in blocks.items():
        for s, l in bl:
            out[s:s + l] += rate_by_label[label]
    return out

def schedule_to_slot_blocks(server_schedule, time_values):
    """{label: [(start_dt, end_dt)]} -> {label: [(start_slot, length_slots)]} on time_values."""
    tv = pd.DatetimeIndex(pd.to_datetime(time_values))
    out = {}
    for label, ivs in server_schedule.items():
        bl = []
        for s, e in ivs:
            i = int(tv.searchsorted(pd.Timestamp(s), side="left"))
            j = int(tv.searchsorted(pd.Timestamp(e), side="left"))
            bl.append((i, j - i))
        out[label] = sorted(bl)
    return out

def parse_blocks(x):
    """JSON string or dict -> {label: [(start, length)]}"""
    d = json.loads(x) if isinstance(x, str) else x
    return {k: [tuple(int(v) for v in b) for b in bl] for k, bl in d.items()}

def theta_label(theta):
    """'0.6' if the same everywhere; '0.6 (row 1: 0)' if only the first row differs; else 'min-max'."""
    th = np.atleast_1d(np.asarray(theta, dtype=float))
    if len(np.unique(th)) == 1:
        return f"{th[0]:g}"
    if len(th) > 1 and len(np.unique(th[1:])) == 1:
        return f"{th[1]:g} (row 1: {th[0]:g})"
    return f"{th.min():g}-{th.max():g}"

def shifts_label(blocks, bin_minutes):
    lens = pd.Series([l * bin_minutes / 60 for bl in blocks.values() for _, l in bl]).round(2)
    counts = lens.value_counts().sort_index()
    return " + ".join(f"{n}×{h:g}h" for h, n in counts.items()) or "no shifts"

def plot_blocks(D, blocks, labels, time_values, theta, bin_minutes,
                metrics=None, demand_curve=None, processing_curve=None,
                show_second=True, df_timeline=None, queue_cdf=None, title_prefix="", queue_max=None, D_ref=None,
                arrivals=None, rate_by_label=None, curves_unit="lanes"):
    D = np.asarray(D, dtype=np.float64)
    labels = list(labels)
    time_values = pd.to_datetime(pd.Series(list(time_values))).reset_index(drop=True)
    n_rows, T = D.shape
    if len(time_values) != T:
        raise ValueError(f"time_values has {len(time_values)} entries, D has {T} bins")

    if arrivals is not None and rate_by_label is not None:
        demand_curve = np.asarray(arrivals, dtype=float)[:T]
        processing_curve = processing_from_blocks(blocks, rate_by_label, T)
        curves_unit = "pax"

    cov, _, _ = coverage_from_arrays(D, blocks, labels, theta)
    # D = griglia su cui sono disegnate le barre; il totale è sempre la domanda reale
    total = float((D_ref if D_ref is not None else D).sum())
    coverage = float((D * cov).sum() / total) if total > 0 else float("nan")

    coverage = None
    if demand_curve is not None and processing_curve is not None:
        dem_, proc_ = np.asarray(demand_curve, float), np.asarray(processing_curve, float)
        coverage = float(np.minimum(dem_, proc_).sum() / dem_.sum()) if dem_.sum() > 0 else float("nan")
    if metrics is not None:                                   # stored values win (title consistent with the df)
        coverage = metrics.get("coverage", coverage)

    flat = [(labels.index(l), s, ln) for l, bl in blocks.items() for s, ln in bl]
    multi_length = len({ln for _, _, ln in flat}) > 1
    show_second = show_second and demand_curve is not None and processing_curve is not None

    x0 = mdates.date2num(time_values)
    width = bin_minutes / (24 * 60)
    x_edges = np.append(x0, x0[-1] + width)
    edge = dict(edgecolor="lightgray", linewidth=0.3)

    show_queue = df_timeline is not None and len(df_timeline) > 0
    panels = ["blocks"] + (["curves"] if show_second else []) + (["queue"] if show_queue else [])
    ratios = {"blocks": 2, "curves": 2, "queue": 2}
    if len(panels) == 1:
        fig, ax = plt.subplots(figsize=(10, 0.25 * n_rows + 2)); axs = [ax]
    else:
        fig, axs = plt.subplots(len(panels), 1, sharex=True, figsize=(10, 0.25 * n_rows + 1 * len(panels) + 1),
                                gridspec_kw={"height_ratios": [ratios[p] for p in panels]})
    axd = dict(zip(panels, axs))
    ax, ax2, ax3 = axd["blocks"], axd.get("curves"), axd.get("queue")

    for c in range(n_rows):
        d, k = D[c], cov[c]
        ax.bar(x0, np.where(k, d, 0), width=width, bottom=c, align="edge", color=GREY, **edge)
        ax.bar(x0, np.where(k, 1 - d, 0), width=width, bottom=c + np.where(k, d, 0), align="edge", color=RED, **edge)
        ax.bar(x0, np.where(~k, d, 0), width=width, bottom=c, align="edge", color=ORANGE, **edge)
        ax.bar(x0, np.where(~k, 1 - d, 0), width=width, bottom=c + np.where(~k, d, 0), align="edge", color=WHITE, **edge)

    if D_ref is not None:                                   # layer originali, non ereditati
        D_ref = np.asarray(D_ref, dtype=np.float64)
        segs = []
        for c in range(n_rows):
            v = np.where(D_ref[c] > 1e-9, D_ref[c], 0.0)    # 0 = il layer non ha domanda
            above = D_ref[c + 1] > 1e-9 if c + 1 < n_rows else np.zeros(T, dtype=bool)
            for k in range(T):                              # tratti orizzontali
                if v[k] <= 0:
                    continue
                if v[k] >= 1 - 1e-9 and above[k]:           # sul bordo con la riga sopra, che ha domanda: omesso
                    continue
                segs.append([(x_edges[k], c + v[k]), (x_edges[k + 1], c + v[k])])
            vv = np.concatenate([[0.0], v, [0.0]])
            for k in range(T + 1):                          # tratti verticali tra bin adiacenti e agli estremi
                if vv[k] != vv[k + 1]:
                    segs.append([(x_edges[k], c + vv[k]), (x_edges[k], c + vv[k + 1])])
        ax.add_collection(LineCollection(segs, colors="black", linewidths=0.8, zorder=4))

    for c, s, ln in flat:
        ax.add_patch(Rectangle((x_edges[s], c), x_edges[s + ln] - x_edges[s], 1,
                               fill=False, edgecolor="black", linewidth=1.6))
        if multi_length:
            ax.text((x_edges[s] + x_edges[s + ln]) / 2, c + 0.5, f"{ln * bin_minutes / 60:g}h",
                    ha="center", va="center", fontsize=8)
    ax.set_ylim(0, n_rows); ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels([f"server {labels[c]}" if c < len(labels) else "no server" for c in range(n_rows)])
    handles = [Patch(color=GREY, label="demand covered"), Patch(color=RED, label="idle capacity"),
               Patch(color=ORANGE, label="demand uncovered")]
    if D_ref is not None:
        handles.append(Line2D([0], [0], color="black", lw=0.8, label="original layer demand"))
    ax.legend(handles=handles, loc="upper right", fontsize=6.5, handlelength=1.2, borderpad=0.4, labelspacing=0.3)

    if ax2 is not None:
        dem = np.asarray(demand_curve)
        proc = np.asarray(processing_curve)
        within = np.minimum(dem, proc)
        pct = within.sum() / dem.sum() if dem.sum() > 0 else float("nan")

        ax2.stairs(within, x_edges, baseline=0, fill=True, color='royalblue', alpha=0.35,
           linewidth=0, label=f"demand within capacity ({pct:.1%})")
        pax = curves_unit == "pax"
        ax2.stairs(dem, x_edges, label="arrivals" if pax else "demand", color="royalblue", linewidth=1.5)
        ax2.stairs(proc, x_edges, label="capacity (scheduled servers)" if pax else "processing", color="tab:green", linewidth=1.5)
        ax2.set_ylabel(f"passengers / {bin_minutes:g} min" if pax else "lanes (demand in\nserver-equivalents)")

    if ax3 is not None:
        tl = df_timeline.sort_values("time_bin")
        tb = mdates.date2num(pd.to_datetime(tl["time_bin"]))
        pick = lambda base: f"{base}_median" if f"{base}_median" in tl else f"{base}_mean"

        # left axis: queue
        if "queue_length_p5" in tl and "queue_length_p95" in tl:
            ax3.fill_between(tb, tl["queue_length_p5"], tl["queue_length_p95"], step="post",
                             color="tab:red", alpha=0.12, linewidth=0)
        q_col = pick("queue_length")
        l1, = ax3.step(tb, tl[q_col], where="post", color="tab:red", linewidth=1.5,
                       label="queue (median, p5&p95)")
        ax3.set_ylabel("queue (pax)")
        ax3.tick_params(axis="y")
        ax3.set_ylim(0, queue_max)

        # right axis: processing rate
        ax3b = ax3.twinx()
        handles = [l1]
        p_col = pick("processing_rate")
        if p_col in tl:
            if "processing_rate_p5" in tl and "processing_rate_p95" in tl:
                ax3b.fill_between(tb, tl["processing_rate_p5"], tl["processing_rate_p95"], step="post",
                                  color="tab:green", alpha=0.2, linewidth=0)
            l2, = ax3b.step(tb, tl[p_col], where="post", color="tab:green", linewidth=1.5,
                            label="processing rate (median, p5&p95)")
            handles.append(l2)
        if "theoretical_processing_rate" in tl:
            l3, = ax3b.step(tb, tl["theoretical_processing_rate"], where="post", color="tab:green",
                            linewidth=1, linestyle="--", label="theoretical processing rate")
            handles.append(l3)
        ax3b.set_ylabel("processing rate (pax/bin)")
        ax3b.tick_params(axis="y")
        ax3b.set_ylim(bottom=0)
        ax3b.legend(handles=handles, fontsize=6.5, loc="upper right", handlelength=1.2, borderpad=0.4, labelspacing=0.3)

    axes = list(axs)
    for a in axes:
        a.xaxis.set_major_locator(mdates.HourLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        a.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=range(0, 60, 15)))
        a.set_axisbelow(True) 
        a.grid(axis="x", which="major", alpha=0.4)
    slot_txt = f"{coverage:.1%}" if coverage is not None else "n/a"
    sim = {}
    if queue_cdf is not None and len(queue_cdf) > 0:
        ws = wait_stats(queue_cdf)
        sim_txt = f" | qtime = {ws['mean']:.2f} min (p50 {ws['p50']:.1f}, p95 {ws['p95']:.1f})"
    else:
        sim_txt = ""

    title = (f"L: {shifts_label(blocks, bin_minutes)} | theta = {theta_label(theta)} | "
             f"coverage = {slot_txt}{sim_txt}")

    fig.suptitle(f"{title_prefix} {title}" if title_prefix else title, fontsize=10)
    fig.autofmt_xdate(rotation=90)
    fig.tight_layout()
    plt.show()

def plot_allocation(res, show_second=True, df_timeline=None, queue_cdf=None, queue_max=None):
    tv = pd.to_datetime(res.df_curves["time"]).reset_index(drop=True)
    D_plain = np.asarray(res.demand_grid, dtype=np.float64)
    D_eff = np.asarray(getattr(res, "demand_grid_eff", res.demand_grid), dtype=np.float64)
    T = D_eff.shape[1]
    tv = tv.iloc[:T]
    blocks = schedule_to_slot_blocks(res.server_schedule, tv)
    D_ref = None if np.allclose(D_eff, D_plain) else D_plain      # linea sottile solo se c'è differenza
    plot_blocks(D_eff, blocks, res.server_labels, tv, res.theta, res.bin_minutes,
                demand_curve=res.df_curves["demand"].to_numpy()[:T],
                processing_curve=res.df_curves["processing"].to_numpy()[:T],
                df_timeline=df_timeline, queue_cdf=queue_cdf, show_second=show_second,
                queue_max=queue_max, D_ref=D_ref, curves_unit="pax")

def plot_run_from_row(row, D, labels, time_values, bin_minutes, queue_max, demand_curve=None,
                      rate_by_label=None, show_second=True, check=False, show_queue=True,
                      D_eff=None, inherit=True):
    """
    D     : griglia reale (layer semplici).
    D_eff : griglia con i riporti; se None e inherit=True viene ricostruita dai blocchi della riga
            (effective_grid); inherit=False: righe indipendenti.
    """
    blocks = parse_blocks(row["blocks"])
    D = np.asarray(D, dtype=np.float64)
    cov = coverage_mask(blocks, labels, D.shape)
    if D_eff is None:
        D_eff = effective_grid(D, list(cov)) if inherit else D
    D_eff = np.asarray(D_eff, dtype=np.float64)

    if check:
        covered = float(D_eff[cov].sum())
        if not (np.isclose(covered / float(D.sum()), row["coverage"], atol=1e-9)
                and np.isclose(covered, row["covered_demand"], atol=1e-6)):
            print("WARNING: demand grid differs from the one used for this run.")

    theta = np.full(D.shape[0], float(row["theta"]))              # per-row theta, as in the experiment

    proc = (processing_from_blocks(blocks, rate_by_label, D.shape[1])
            if rate_by_label is not None else None)
    keys = ["coverage", "qtime_mean"]
    metrics = {k: row[k] for k in keys if k in row.index and pd.notna(row[k])}

    df_timeline = None
    tl = row.get("timeline", None)
    if show_queue and isinstance(tl, str):
        df_timeline = sb.timeline_to_df(tl)

    D_ref = None if np.allclose(D_eff, D) else D
    plot_blocks(D_eff, blocks, labels, time_values, theta, bin_minutes, metrics=metrics,
                demand_curve=demand_curve, processing_curve=proc, show_second=show_second,
                df_timeline=df_timeline, title_prefix=f"rep {row['rep']}", queue_max=queue_max, D_ref=D_ref)

def save_context(planner, path):
    """
    Save what is needed to plot any df_pert row later: demand grid, labels, time axis, bin length,
    arrivals and processing rate of each server. Call it once, when the experiment is run.
    """
    np.savez(path,
             D=np.asarray(planner.demand_grid, dtype=np.float64),
             labels=np.array([str(l) for l in planner.server_labels]),
             time_values=np.array([pd.Timestamp(t).isoformat() for t in planner.time_values]),
             bin_minutes=float(planner.bin_minutes),
             arrivals=planner.arrivals.to_numpy(dtype=np.float64),
             rate_labels=np.array([str(k) for k in planner.rate_by_label]),
             rate_values=np.array([float(v) for v in planner.rate_by_label.values()]))

def load_context(path):
    z = np.load(path, allow_pickle=False)
    labels_all = [str(l) for l in z["labels"]]
    return dict(
        D=z["D"], labels=labels_all, time_values=pd.to_datetime(pd.Series(z["time_values"])),
        bin_minutes=float(z["bin_minutes"]), arrivals=z["arrivals"],
        rate_by_label=dict(zip([str(k) for k in z["rate_labels"]], z["rate_values"].tolist())))

def plot_row(row, ctx, queue_max=None, show_second=True, check=True, show_queue=True):
    """Plot a df_pert row (Series) using the context saved by save_context: no planner needed."""
    labels = [l for l in ctx["labels"]][:ctx["D"].shape[0]]
    return plot_run_from_row(row=row, D=ctx["D"], labels=labels, time_values=ctx["time_values"], bin_minutes=ctx["bin_minutes"],
                             queue_max=queue_max, demand_curve=ctx["arrivals"], rate_by_label=ctx["rate_by_label"],
                             show_second=show_second, check=check, show_queue=show_queue)


# simulation results plotting
def _step(ax, x, y, **kw):
    return ax.step(x, y, where="post", **kw)

def plot_simulation(df, df_kpis=None, date=None):

    # filter dataframes by date
    if date is not None:
        date_norm = pd.to_datetime(date, dayfirst=True).normalize()
        df_timeline = df[df['date'].dt.normalize() == date_norm].copy()
        if df_kpis is None:
            df_kpis = pd.DataFrame([{
                'date': pd.to_datetime(date).normalize() if date is not None else pd.NaT,
                'qtime_p50': np.nan,
                'qtime_above_15_pct': np.nan,
                'qtime_above_30_pct': np.nan,
                'qtime_above_60_pct': np.nan,
            }])
        df_kpis = df_kpis[df_kpis['date'].dt.normalize() == date_norm].copy()
    else:
        # raise ValueError("Date is required for plotting")
        df_timeline = df.copy()
        if df_kpis is None:
            df_kpis = pd.DataFrame([{
                'date': pd.to_datetime(date).normalize() if date is not None else pd.NaT,
                'qtime_p50': np.nan,
                'qtime_above_15_pct': np.nan,
                'qtime_above_30_pct': np.nan,
                'qtime_above_60_pct': np.nan,
            }])
        df_kpis = df_kpis.copy()
    
    if df_timeline.empty:
        print(f"No data available for the date: {date}")
        return plt.figure()
    
    x = df_timeline['time_bin']

    # arrival rates
    if 'arrival_rate_median' in df_timeline.columns:
        arrival_rate_median = df_timeline['arrival_rate_median']
    else:
        arrival_rate_median = df_timeline['arrival_count']

    if 'arrival_rate_p5' in df_timeline.columns and 'arrival_rate_p95' in df_timeline.columns:
        arrival_rate_q5 = df_timeline['arrival_rate_p5']
        arrival_rate_q95 = df_timeline['arrival_rate_p95']
    else:
        arrival_rate_q5 = None
        arrival_rate_q95 = None

    theo_processing_rate = df_timeline['theoretical_processing_rate']

    # processing rates
    if 'processing_rate_median' in df_timeline.columns:
        processing_rate_median = df_timeline['processing_rate_median']
    else:
        processing_rate_median = df_timeline['processing_rate']

    if 'processing_rate_p5' in df_timeline.columns and 'processing_rate_p95' in df_timeline.columns:
        processing_rate_q5 = df_timeline['processing_rate_p5']
        processing_rate_q95 = df_timeline['processing_rate_p95']
    else:
        processing_rate_q5 = None
        processing_rate_q95 = None

    # queue lengths
    if 'queue_length_median' in df_timeline.columns:
        queue_median = df_timeline['queue_length_median']
    else:
        queue_median = df_timeline['queue_length']

    if 'queue_length_p5' in df_timeline.columns and 'queue_length_p95' in df_timeline.columns:
        queue_q5 = df_timeline['queue_length_p5']
        queue_q95 = df_timeline['queue_length_p95']
    else:
        queue_q5 = None
        queue_q95 = None

    # server occupation
    if 'occupied_servers_median' in df_timeline.columns:
        server_median = df_timeline['occupied_servers_median']
    else:
        server_median = df_timeline['occupied_servers']

    if 'occupied_servers_p5' in df_timeline.columns and 'occupied_servers_p95' in df_timeline.columns:
        server_q5 = df_timeline['occupied_servers_p5']
        server_q95 = df_timeline['occupied_servers_p95']
    else:
        server_q5 = None
        server_q95 = None

    # capacity
    capacity = df_timeline['capacity']

    # expected queue time
    if 'expected_qtime_min_median' in df_timeline.columns:
        expected_qtime_median = df_timeline['expected_qtime_min_median']
        expected_qtime_p5 = df_timeline['expected_qtime_min_p5']
        expected_qtime_p95 = df_timeline['expected_qtime_min_p95']
    else:
        expected_qtime_median = df_timeline['expected_qtime_min']
        expected_qtime_p5 = None
        expected_qtime_p95 = None

    # Plotting
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios':[1,1,1,1]})

    add_kpi_cells(fig, df_kpis)

    # plot rates
    line1, = _step(ax1, x, arrival_rate_median.values, color='blue', alpha=0.5, linestyle='-', label='Arrival Rate')

    if arrival_rate_q5 is not None and arrival_rate_q95 is not None:
        ax1.fill_between(x, arrival_rate_q5, arrival_rate_q95, step="post",
                          color='blue', alpha=0.2)
        
    line2, = _step(ax1, x, theo_processing_rate.values, color='green', alpha=0.7, linestyle='-', label='Theoretical average processing Rate')
    ax1.set_ylabel('pax')
    ax1.grid(axis='x', linestyle='-', alpha=0.5, zorder=1)
    ax1.set_ylim(bottom=0)
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
    lines = [line1, line2]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc='upper left')

    # plot queue
    line1, = _step(ax2, x, queue_median.values, color='royalblue', label='Queue Length')

    if queue_q5 is not None and queue_q95 is not None:
        ax2.fill_between(x, queue_q5, queue_q95, step="post",
                         color='royalblue', alpha=0.2)
    ax2.set_ylabel('# of pax')
    ax2b = ax2.twinx()
    line2,= _step(ax2b, x, processing_rate_median.values, color='orange', label='Processing Rate')
    
    if processing_rate_q5 is not None and processing_rate_q95 is not None:
        ax2b.fill_between(x, processing_rate_q5, processing_rate_q95, step="post",
                        color='orange', alpha=0.2)
    ax2b.set_ylabel('Processing rate')
    
    ax2.grid(axis='x', linestyle='-', alpha=0.5, zorder=1)
    ax2.set_ylim(bottom=0)
    ax2b.set_ylim(bottom=0)
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    lines = [line1, line2]
    labels = [line.get_label() for line in lines]
    ax2.legend(lines, labels, loc='upper left')

    # plot servers
    line1,= _step(ax3, x, server_median.values, color='salmon', alpha=0.7, linestyle='-', label='Busy Servers')
    if server_q5 is not None and server_q95 is not None:
        ax3.fill_between(x, server_q5, server_q95, step="post",
                         color='salmon', alpha=0.2)
    line2,= _step(ax3, x, capacity.values, color='red', alpha=0.7, linestyle='-', label='Capacity')
    ax3.set_ylabel('# servers')
    ax3.grid(axis='x', linestyle='-', alpha=0.5, zorder=1)
    ax3.tick_params(axis='y')
    ax3.set_ylim(bottom=0)
    ax3.yaxis.set_major_locator(MaxNLocator(integer=True))
    lines = [line1, line2]
    labels = [line.get_label() for line in lines]
    ax3.legend(lines, labels, loc='upper left')

    # plot expected queue time
    line1,= _step(ax4, x, expected_qtime_median.values, color='salmon', alpha=0.7, linestyle='-', label='Expected Queue Time')
    if expected_qtime_p5 is not None and expected_qtime_p95 is not None:
        ax4.fill_between(x, expected_qtime_p5, expected_qtime_p95, step="post",
                         color='salmon', alpha=0.2)

    ax4.set_ylabel('Minutes')
    ax4.grid(axis='x', linestyle='-', alpha=0.5, zorder=1)
    ax4.tick_params(axis='y')
    ax4.set_ylim(bottom=0)
    ax4.yaxis.set_major_locator(MaxNLocator(integer=True))
    lines = [line1]
    labels = [line.get_label() for line in lines]
    ax4.legend(lines, labels, loc='upper left')

    # time axis: same style as plot_allocation (sharex -> set it once, on the bottom panel)
    step = x.diff().dropna().median() if len(x) > 1 else pd.Timedelta(minutes=15)

    ax4.set_xlim(x.min(), x.max() + step)
    ax4.xaxis_date()
    ax4.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax4.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=[0, 15, 30, 45]))

    fig.autofmt_xdate(rotation=90)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

def add_kpi_cells(fig, df_kpis):

    labels = ['qtime_p50', 'qtime_above_15_pct', 'qtime_above_30_pct', 'qtime_above_60_pct']
    values = [df_kpis[label].iloc[0] for label in labels]
    n = len(labels)

    left, right = 0.02, 0.98
    y = 0.98 
    gap = 0.008
    total_w = right - left
    w = (total_w - gap*(n-1)) / n

    for i, (lab, val) in enumerate(zip(labels, values)):
        x0 = left + i*(w + gap)
        if isinstance(val, (int, float)):
            if lab.endswith("pct"):
                txt_val = f"{val:.2f}%"
            else:
                txt_val = f"{val:.2f}"
        else:
            txt_val = f"{val}"

        txt = f"{lab}\n{txt_val}"
        fig.text(
            x0 + w/2, y,
            txt,
            ha="center", va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.7")
        )

def plot_queue_cdf(df_queue_cdf: pd.DataFrame) -> plt.Figure:
    """
    Plot the queue time CDF as inverse (x = % pax, y = time in minutes):
    per ogni frazione di passeggeri, il tempo massimo atteso.
    """
    x = np.concatenate([[0.0], df_queue_cdf["cum_pct"].to_numpy()])
    y = np.concatenate([[0.0], df_queue_cdf["queue_time_bin_end"].to_numpy()])

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.step(x, y, where="post", color="tab:red", linewidth=1.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("% pax")
    ax.set_ylabel("queue time (min)")
    ax.set_title("Queue time CDF")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    plt.show()
    
def plot_time_cdf(df_pax: pd.DataFrame, date=None) -> None:
    df = df_pax.copy()

    if df.empty:
        print("No passenger data available")
        return

    if date is not None:
        date_norm = pd.to_datetime(date, dayfirst=True).normalize()
        df = df[df['date'].dt.normalize() == date_norm].copy()

    if df.empty:
        print(f"No passenger data available for the date: {date}")
        return

    df = df[df['start_dt'].notna()].copy()

    plt.figure(figsize=(5, 4))

    medians = []

    for key, g in df.groupby('scenario_id'):
        waits = np.sort(g["queue_time"].to_numpy(dtype=float))

        if len(waits) == 0:
            continue

        p = np.arange(1, len(waits) + 1) / len(waits)

        plt.plot(waits, p, lw=1, alpha=0.7)
        medians.append(np.median(waits))

    if medians:
        mean_p50 = np.mean(medians)

        plt.axhline(
            0.5,
            color="red",
            linestyle="-",
            linewidth=0.5,
        )

        plt.scatter(
            [mean_p50],
            [0.5],
            s=25,
            zorder=10,
            color="red",
            label=f"Mean across scenarios: {mean_p50:.1f} min",
        )

    plt.xlabel("Waiting time [min]")
    plt.ylabel("Cumulative probability")
    plt.title("Waiting time CDF")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()