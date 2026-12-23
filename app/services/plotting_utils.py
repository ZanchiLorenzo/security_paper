"""
Plot of a ScheduleResult (results.py) over the whole horizon or one day, for every model and method:

    plot_result(res, server_registry, sim=None, day=None, drain_rate=None, budget_ratio=None)

Panels sharing the time axis:
    lanes       sizing: load of every lane row (layer grid, with what each row inherits from the rows below) and the windows
                the schedule opens: grey = demand covered, red = idle capacity, green = demand uncovered; black step =
                original layer demand, when inheriting changes it
    shifts      rostering: the shifts worked (full time / part time, break hatched), with their staff; packed in rows: in
                order of start, a shift goes to the lowest row that is free, so the panel stays low
    staff       rostering only: staff at work, staff working in the open lanes (the others cannot open one more lane,
                e.g. one person when a lane needs two) and open lanes (right axis). In rostering the lanes are not tied
                to shifts: in every slot the staff at work open the lanes that give the most capacity
    demand      arrivals and capacity of the open lanes [pax per slot], shaded = arrivals within capacity
    queue       if sim is given, the simulated queue (red: mean, band p5-p95), and with show_fluid the fluid queue (black),
                on the left axis;
                capacity (green), drain when in use (dark green) and simulated throughput (green dashed) on the right axis
Title: model | method | date | windows or shifts | budget ratio, and the simulated waiting time (mean, p50, p95, share
over the thresholds). Time labels on the first and the last panel (one day: every 2 hours).
"""
from typing import Optional

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from app.services.simulator.fast_simulator import FastSimResults
from app.services.results import ScheduleResult
from app.services.schedule_metrics import demand_grids, fluid_curves
from app.services.utils import mean_processing_rate, staff_per_lane

GREY, GREEN, RED, WHITE = "#9e9e9e", "#00b70f", "#ff0000", "#ffffff"
DRAIN = "#14601a"                                                     # dark variant of tab:green
FULL_TIME, PART_TIME = "#a8c8e8", "#f6c28b"                           # shifts of the rostering model (black text)
SHIFT_FONT = dict(day=7, week=6)                                      # font size of the shift labels
LEGEND = dict(fontsize=6.5, loc="upper right", handlelength=1.2, borderpad=0.4, labelspacing=0.3)


def plot_result(res: ScheduleResult, server_registry: dict, sim: Optional[FastSimResults] = None, day=None,
                drain_rate: Optional[float] = None, budget_ratio: Optional[float] = None, sim_bin: float = 5.0,
                queue_max: Optional[float] = None, title_prefix: str = "", show_fluid: bool = False, show: bool = True):
    """
    res              ScheduleResult of any model and method
    server_registry  for the mean rate of a lane (layer grid of sizing) and the staff per lane (rostering)
    sim              schedule_metrics.simulate(res, ...) or None (no simulated queue)
    day              a day of res (Timestamp or anything pd.Timestamp reads) or None = all the days of res
    drain_rate       as in fluid_curves (fluid queue after the last closure)
    budget_ratio     shown in the title if given
    sim_bin          bin of the simulated timeline [min]
    show_fluid       also draw the fluid queue (black) in the queue panel
    show             True: plt.show() and return None; False: return the figure
    """
    days = sorted(res.df_curves) if day is None else [pd.Timestamp(day)]
    one_day = len(days) == 1
    labels = [str(l) for l in res.labels]
    bm = float(res.bin_minutes)
    roster = res.model == "rostering" and res.shifts is not None

    fig_w = 10 if one_day else 18
    if roster:                                                       # rows of the shift panel: packed, the busiest day
        rows_of = {d: _shift_rows(res.shifts[res.shifts["day"] == d], one_day, 24.0 * len(days) + 2.0, fig_w)
                   for d in days}
        n_rows = max([1] + [max(r.values()) + 1 for r in rows_of.values() if r])
        fig, (ax, ax_s, ax2, ax3) = plt.subplots(
            4, 1, sharex=True, figsize=(fig_w, 0.3 * n_rows + 6),
            gridspec_kw={"height_ratios": [max(1.5, 0.3 * n_rows), 1.5, 2, 2]})
        ax_sb = ax_s.twinx()
        sigma = {str(p.get("label", k)): staff_per_lane(p) for k, p in server_registry.items()}
        panels = (ax, ax_s, ax2, ax3)
    else:
        n_rows = max(len(labels), 1)
        fig, (ax, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(fig_w, 0.25 * n_rows + 4.5),
                                           gridspec_kw={"height_ratios": [2, 2, 2]})
        mean_rate = mean_processing_rate(server_registry) * bm / 60.0
        panels = (ax, ax2, ax3)
    ax3b = ax3.twinx()
    multi_length = inherited = drain_drawn = False
    x_end = days[-1] + pd.Timedelta(days=1)
    tl = sim.timeline(days[0] if one_day else None, sim_bin) if sim is not None else None

    for d in days:
        curves = fluid_curves(res, d, drain_rate)
        tv = pd.to_datetime(curves["time"]).reset_index(drop=True)
        edges = mdates.date2num(pd.DatetimeIndex(tv).append(pd.DatetimeIndex([tv.iloc[-1] + pd.Timedelta(minutes=bm)])))
        x_end = max(x_end, tv.iloc[-1] + pd.Timedelta(minutes=bm))

        if roster:                                                   # shifts, staff and open lanes
            shifts = res.shifts[res.shifts["day"] == d]
            _draw_shifts(ax, shifts, rows_of[d], one_day)
            _draw_staff(ax_s, ax_sb, shifts, curves, tv, edges, sigma)
        else:                                                        # lane rows and windows
            ml, inh = _draw_lanes(ax, res, d, tv, edges, labels, mean_rate, one_day)
            multi_length, inherited = multi_length or ml, inherited or inh

        # arrivals and capacity
        dem, proc = curves["demand"].to_numpy(float), curves["processing"].to_numpy(float)
        ax2.stairs(np.minimum(dem, proc), edges, fill=True, color="royalblue", alpha=0.35, linewidth=0)
        ax2.stairs(dem, edges, color="royalblue", linewidth=1.2)
        ax2.stairs(proc, edges, color="tab:green", linewidth=1.2)

        # fluid queue (on request), capacity and drain
        if show_fluid:
            ax3.stairs(curves["queue_end"].to_numpy(float), edges, color="black", linewidth=1.1)
        ax3b.stairs(proc, edges, color="tab:green", linewidth=1.2)
        drain = np.where(_drain_used(curves, tv, bm, tl), curves["drain"].to_numpy(float), 0.0)
        if (drain > 0).any():                                        # drain: dark green, only where it serves someone
            drain_drawn = True
            ax3b.stairs(np.where(drain > 0, proc + drain, np.nan), edges, color=DRAIN, linewidth=1.2)

    if one_day and multi_length:                                     # sizing: window lengths written in the windows
        sched = {str(k): v for k, v in res.schedules[days[0]].items()}
        for r, lab in enumerate(labels):
            for s, end in sched.get(lab, []):
                a, b = mdates.date2num(pd.Timestamp(s)), mdates.date2num(pd.Timestamp(end))
                ax.text((a + b) / 2, r + 0.5, f"{(b - a) * 24:g}h", ha="center", va="center", fontsize=8)

    # simulated queue and throughput
    handles = [Line2D([0], [0], color="black", lw=1.1, label="queue fluid")] if show_fluid else []
    if sim is not None:
        edges = mdates.date2num(pd.DatetimeIndex(tl["time"]).append(
            pd.DatetimeIndex([tl["time"].iloc[-1] + pd.Timedelta(minutes=sim_bin)])))
        x_end = max(x_end, tl["time"].iloc[-1] + pd.Timedelta(minutes=sim_bin))
        ax3.stairs(tl["queue_p95"], edges, baseline=tl["queue_p5"].to_numpy(), fill=True, color="tab:red", alpha=0.15,
                   linewidth=0)
        ax3.stairs(tl["queue_mean"], edges, color="tab:red", linewidth=1.3)
        ax3b.stairs(tl["served"] * bm / sim_bin, edges, color="tab:green", linewidth=0.9, linestyle="--")
        handles += [Line2D([0], [0], color="tab:red", lw=1.3, label="queue sim mean, p5-p95"),
                    Line2D([0], [0], color="tab:green", lw=0.9, ls="--", label="throughput sim")]
    handles.append(Line2D([0], [0], color="tab:green", lw=1.2, label="capacity"))
    if drain_drawn:
        handles.append(Line2D([0], [0], color=DRAIN, lw=1.2, label="drain"))

    # axes, legends
    ax.set_ylim(0, n_rows)
    if roster:
        ax.set_yticks([]); ax.set_ylabel("shifts")
        ax.legend(handles=[Patch(facecolor=FULL_TIME, edgecolor="black", linewidth=0.6, label="full time"),
                           Patch(facecolor=PART_TIME, edgecolor="black", linewidth=0.6, label="part time"),
                           Patch(facecolor="white", edgecolor="black", hatch="////", label="break")],
                  **{**LEGEND, "loc": "lower right"}, bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False)  # above the panel
        ax_s.set_ylabel("staff"); ax_s.set_ylim(bottom=0)
        ax_s.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        top = max(ax_s.get_ylim()[1], 1.0)                           # lanes on the scale of the staff they use
        ax_s.set_ylim(0, top)
        ax_sb.set_ylabel("open lanes"); ax_sb.set_ylim(0, top / float(np.mean([sigma.get(l, 1) for l in labels])))
        ax_sb.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax_sb.legend(handles=[Line2D([0], [0], color="black", lw=1.2, label="staff at work"),
                              Patch(color=GREY, alpha=0.6, label="staff in open lanes"),
                              Line2D([0], [0], color="tab:green", lw=1.2, label="open lanes (right)")], **LEGEND)
    else:
        ax.set_yticks(np.arange(n_rows) + 0.5)                       # row 0 (highest priority) at the bottom
        ax.set_yticklabels([f"server {l}" for l in labels], fontsize=7 if n_rows > 12 else None)
        lane_handles = [Patch(color=GREY, label="demand covered"), Patch(color=RED, label="idle capacity"),
                        Patch(color=GREEN, label="demand uncovered")]
        if inherited:
            lane_handles.append(Line2D([0], [0], color="black", lw=0.8, label="original layer demand"))
        ax.legend(handles=lane_handles, **LEGEND)
    ax2.set_ylabel(f"pax / {bm:g} min")
    ax2.legend(handles=[Line2D([0], [0], color="royalblue", lw=1.2, label="arrivals"),
                        Line2D([0], [0], color="tab:green", lw=1.2, label="capacity"),
                        Patch(color="royalblue", alpha=0.35, label="arrivals within capacity")], **LEGEND)
    ax3.set_ylabel("queue (pax)"); ax3.set_ylim(0, queue_max)
    ax3b.set_ylabel(f"pax / {bm:g} min"); ax3b.set_ylim(bottom=0)
    ax3b.legend(handles=handles, **LEGEND)

    for a_ in panels:
        if one_day:                                                  # labels every 2 hours; minor: 15 min (lane cells) or 1 h
            a_.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2)))
            a_.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            a_.xaxis.set_minor_locator(mdates.HourLocator() if roster else mdates.MinuteLocator(byminute=range(0, 60, 15)))
            if roster:
                a_.grid(axis="x", which="minor", alpha=0.15)
        else:
            a_.xaxis.set_major_locator(mdates.DayLocator())
            a_.xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m"))
            a_.xaxis.set_minor_locator(mdates.HourLocator(byhour=(6, 12, 18)))
            a_.xaxis.set_minor_formatter(mdates.DateFormatter("%H"))
            a_.tick_params(axis="x", which="minor", labelsize=6, colors="0.35")
            a_.tick_params(axis="x", which="major", pad=9)              # day below the hours
            a_.grid(axis="x", which="minor", alpha=0.15)
        a_.set_axisbelow(True); a_.grid(axis="x", which="major", alpha=0.5 if not one_day else 0.4)
    if one_day and not roster:                                       # cells of the lane rows: 15-min grid on top of the fills
        ax.set_axisbelow(False)
        ax.grid(axis="x", which="minor", color="lightgray", linewidth=0.3)
        ax.hlines(np.arange(1, n_rows), 0, 1, transform=ax.get_yaxis_transform(), color="lightgray", linewidth=0.3,
                  zorder=2.5)
    ax.set_xlim(days[0], x_end)
    for a_ in panels:                                                # time labels on the first and the last panel
        a_.tick_params(axis="x", which="both", labelbottom=a_ in (panels[0], panels[-1]), labelrotation=0)
        if one_day:
            a_.tick_params(axis="x", which="major", labelsize=8)

    # title: model | method | date | windows or shifts | budget ratio, and the simulated waiting time
    when = f"{days[0]:%d/%m}" if one_day else f"{days[0]:%d/%m}-{days[-1]:%d/%m}"
    parts = [title_prefix, f"{res.model} | {res.method}", when]
    if roster:
        sh = res.shifts[res.shifts["day"].isin(days)]
        counts = sh.groupby("paid_h")["staff"].sum().sort_index()
        parts.append(f"shifts: {' + '.join(f'{n}×{h:g}h' for h, n in counts.items()) or 'none'} "
                     f"({(sh['staff'] * sh['paid_h']).sum():g} staff-h)")
    else:
        windows = [(pd.Timestamp(e) - pd.Timestamp(s)) / pd.Timedelta(hours=1) for d in days
                   for v in res.schedules[d].values() for s, e in v]
        counts = pd.Series(windows, dtype=float).round(2).value_counts().sort_index()
        parts.append(f"windows: {' + '.join(f'{n}×{h:g}h' for h, n in counts.items()) or 'none'}")
    if budget_ratio is not None:
        parts.append(f"budget ratio = {budget_ratio:.2f}")
    title = " | ".join(p for p in parts if p)
    if sim is not None:
        k = sim.kpis[days[0]] if one_day else sim.kpis_week
        over = ", ".join(f">{c[5:]}' = {v:.1f}%" for c, v in k.items() if c.startswith("over_"))
        title += (f"\nwait mean = {k['mean']:.2f} min, p50 = {k['p50']:.1f}, p95 = {k['p95']:.1f}"
                  + (f", {over}" if over else ""))
    fig.suptitle(title, fontsize=10)

    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def _draw_lanes(ax, res, d, tv, edges, labels, mean_rate, one_day) -> tuple:
    """Sizing, one day: layer grid of every lane row and the windows. Returns (several window lengths, inherited grid)."""
    sched = {str(k): v for k, v in res.schedules[d].items()}
    grid, grid_eff, _ = demand_grids(res, d, mean_rate=mean_rate)
    n_rows = len(labels)
    T = grid_eff.shape[1]
    e = edges[:T + 1]
    for r, lab in enumerate(labels):
        k = np.zeros(T, bool)
        for s, end in sched.get(lab, []):
            k |= ((tv.iloc[:T] >= pd.Timestamp(s)) & (tv.iloc[:T] < pd.Timestamp(end))).to_numpy()
        v = grid_eff[r]
        ax.stairs(r + np.where(k, v, 0), e, baseline=r, fill=True, color=GREY, linewidth=0)
        ax.stairs(r + np.where(k, 1, v), e, baseline=r + v, fill=True, color=RED, linewidth=0)
        ax.stairs(r + np.where(k, 0, v), e, baseline=r, fill=True, color=GREEN, linewidth=0)
    inherited = not np.allclose(grid, grid_eff)
    if inherited:                                                    # original layer demand, where inheriting changes it
        for r in range(n_rows):
            top = r + np.minimum(grid[r], 1.0)
            hide = (grid[r] <= 1e-9) | ((grid[r] >= 1 - 1e-9) & (grid[r + 1] > 1e-9 if r + 1 < n_rows else False))
            ax.stairs(np.where(hide, np.nan, top), e, baseline=None, color="black", linewidth=0.8, zorder=4)
    lengths = set()
    for r, lab in enumerate(labels):
        for s, end in sched.get(lab, []):
            a, b = mdates.date2num(pd.Timestamp(s)), mdates.date2num(pd.Timestamp(end))
            ax.add_patch(Rectangle((a, r), b - a, 1, fill=False, edgecolor="black", linewidth=1.6 if one_day else 1.0,
                                   zorder=3))
            lengths.add(round((b - a) * 24, 3))
    return len(lengths) > 1, inherited


def _shift_label(s, one_day: bool) -> str:
    return f"{s.start:%H:%M}-{s.end:%H:%M} × {s.staff}" if one_day else f"×{s.staff}"


def _shift_rows(shifts: pd.DataFrame, one_day: bool, span_h: float, fig_w: float) -> dict:
    """
    {index of shifts: row}: in order of start, every shift goes to the lowest row that is free at its start. A shift takes
    its bar, or its label when the label is wider (width estimated from the number of characters and the figure width).
    """
    font = SHIFT_FONT["day" if one_day else "week"]
    hours_per_pt = span_h / (0.8 * fig_w * 72.0)                     # the axes take about 80% of the figure width
    ends, rows = [], {}
    for s in shifts.sort_values(["start", "end"]).itertuples():
        half = pd.Timedelta(hours=0.31 * font * len(_shift_label(s, one_day)) * hours_per_pt)
        mid = s.start + (s.end - s.start) / 2
        lo, hi = min(s.start, mid - half), max(s.end, mid + half)
        r = next((k for k, e in enumerate(ends) if e <= lo), len(ends))
        ends[r:r + 1] = [hi]
        rows[s.Index] = r
    return rows


def _draw_shifts(ax, shifts: pd.DataFrame, rows: dict, one_day: bool):
    """Rostering, one day: the shifts worked in their rows (_shift_rows), break hatched, the staff written in the bar."""
    for s in shifts.itertuples():
        r, color = rows[s.Index], FULL_TIME if s.full_time else PART_TIME
        a, b = mdates.date2num(s.start), mdates.date2num(s.end)
        ax.add_patch(Rectangle((a, r + 0.12), b - a, 0.76, facecolor=color, edgecolor="black", linewidth=0.6, zorder=3))
        for bs, be in s.breaks:
            ax.add_patch(Rectangle((mdates.date2num(bs), r + 0.12), mdates.date2num(be) - mdates.date2num(bs), 0.76,
                                   facecolor="white", edgecolor="black", hatch="////", linewidth=0.4, zorder=4))
        box = dict(boxstyle="square,pad=0.1", facecolor=color, edgecolor="none") if len(s.breaks) else None
        ax.text((a + b) / 2, r + 0.5, _shift_label(s, one_day), ha="center", va="center",
                fontsize=SHIFT_FONT["day" if one_day else "week"], color="black", zorder=5, bbox=box)


def _draw_staff(ax, ax_lanes, shifts: pd.DataFrame, curves: pd.DataFrame, tv, edges, sigma: dict):
    """Rostering, one day: staff at work, staff working in the open lanes (grey) and open lanes (right axis)."""
    t = pd.DatetimeIndex(tv)
    at_work = np.zeros(len(t))
    for s in shifts.itertuples(index=False):
        on = (t >= s.start) & (t < s.end)
        for bs, be in s.breaks:
            on &= ~((t >= bs) & (t < be))
        at_work += s.staff * on
    lanes = curves["servers"].map(len).to_numpy(float)
    in_lanes = curves["servers"].map(lambda servers: sum(sigma.get(str(lab), 1) for lab in servers)).to_numpy(float)
    ax.stairs(in_lanes, edges, fill=True, color=GREY, alpha=0.6, linewidth=0)
    ax.stairs(at_work, edges, color="black", linewidth=1.2)
    ax_lanes.stairs(lanes, edges, color="tab:green", linewidth=1.2)


def _drain_used(curves: pd.DataFrame, tv: pd.Series, bm: float, tl: Optional[pd.DataFrame]) -> np.ndarray:
    """
    Slots of the day in which the drain serves someone (drawn only there):
        fluid      the fluid queue is not empty at the start or at the end of the slot, or someone arrives in it
        simulator  someone starts service in the slot while no lane is open (tl = sim.timeline, None = no simulator)
    """
    q = curves["queue_end"].to_numpy(float)
    used = (q > 1e-9) | (np.r_[0.0, q[:-1]] > 1e-9) | (curves["demand"].to_numpy(float) > 0)
    if tl is not None:
        no_lane = (curves["processing"].to_numpy(float) <= 0)
        served = tl.loc[tl["served"] > 0, "time"]
        slot = np.floor((served - tv.iloc[0]) / pd.Timedelta(minutes=bm)).to_numpy()
        slot = slot[(slot >= 0) & (slot < len(curves))].astype(int)
        sim_used = np.zeros(len(curves), bool)
        sim_used[slot] = True
        used |= sim_used & no_lane
    return used