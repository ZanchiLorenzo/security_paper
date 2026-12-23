"""
Plots and tables of the experiments A1 and A2 (results read with experiments.load_results).

    runs, checkpoints = load_results("A1")
    wait_summary(runs, checkpoints, "L2", times=[60, 300, 3600])        # mean wait by budget ratio and method
    plot_wait_vs_time(runs, checkpoints, "L2", levels=[1.05, 1.20])     # one panel per budget ratio
    plot_wait_vs_ratio(runs, checkpoints, "L2", times=[60, 300, 3600])  # one column per time limit, gap below

Methods: queue MILP (its incumbent at the check times: one run gives every time limit), coverage MILP (one point: it
stops at its optimum), coverage MILP + annealing (one point per time limit, the time of the coverage MILP included;
several runs with different seeds). Every value is the mean simulated wait over the weeks; for the annealing, the mean
over the runs of their mean over the weeks, with the band min-max of the runs.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

LABELS = {"queue": "queue MILP", "coverage": "coverage MILP", "annealing": "coverage MILP + SA"}
COLORS = {"queue": "#257de0", "coverage": "#f47230", "annealing": "#00b894"}     # categorical slots 1-3


def wait_table(runs: pd.DataFrame, checkpoints: pd.DataFrame, setting: str) -> pd.DataFrame:
    """
    One row per (method, level, week, seed, step) of a setting: step = check time (queue), 0 (coverage) or time limit
    (annealing); time_s = solve time (annealing: coverage + time limit); ratio and sim_mean of the run.
    """
    cols = ["method", "level", "ratio", "week", "seed", "step", "time_s", "sim_mean"]
    done = runs[(runs["setting"] == setting) & (runs["status"] == "done")]
    parts = []
    if len(checkpoints):
        q = checkpoints[checkpoints["setting"] == setting]
        parts.append(q.assign(method="queue", seed=0, step=q["time_s"])[cols])
    cov = done[done["method"] == "coverage"]
    parts.append(cov.assign(step=0.0)[cols])
    sa = done[done["method"] == "annealing"]
    parts.append(sa.assign(step=sa["time_limit"])[cols])
    return pd.concat(parts, ignore_index=True)


def _aggregate(w: pd.DataFrame) -> pd.DataFrame:
    """
    Mean over the weeks of every (method, level, seed, step), then over the seeds: mean, lo, hi (band of the runs).
    A mean over fewer weeks than the results have (e.g. the queue MILP had no solution yet in some week) is left out:
    it would compare different weeks.
    """
    n_weeks = w["week"].nunique()
    per_run = (w.groupby(["method", "level", "seed", "step"])
                .agg(sim_mean=("sim_mean", "mean"), time_s=("time_s", "mean"), ratio=("ratio", "mean"),
                     weeks=("week", "nunique")).reset_index())
    per_run = per_run[per_run["weeks"] == n_weeks]
    return (per_run.groupby(["method", "level", "step"])
                   .agg(mean=("sim_mean", "mean"), lo=("sim_mean", "min"), hi=("sim_mean", "max"),
                        time_s=("time_s", "mean"), ratio=("ratio", "mean"), runs=("seed", "nunique"),
                        weeks=("weeks", "min")).reset_index())


def _pick(values, wanted) -> list:
    """The values (levels of the results) closest to the wanted ones, each once."""
    values = np.sort(np.unique(values))
    if wanted is None:
        return values.tolist()
    return list(dict.fromkeys(float(values[np.abs(values - x).argmin()]) for x in wanted))


def _seconds_axis(ax):
    """Log axis of seconds with plain numbers (10, 100, 1000)."""
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def wait_summary(runs: pd.DataFrame, checkpoints: pd.DataFrame, setting: str, times) -> pd.DataFrame:
    """Mean simulated wait [min] by budget ratio (rows) and method at every time (columns); annealing: mean (min-max)."""
    agg = _aggregate(wait_table(runs, checkpoints, setting))
    out = agg.groupby("level")["ratio"].mean().rename("ratio").to_frame()
    out["coverage MILP"] = agg[agg["method"] == "coverage"].set_index("level")["mean"]
    for t in times:
        q = agg[(agg["method"] == "queue") & np.isclose(agg["step"], t)].set_index("level")
        out[f"queue MILP {t:g} s"] = q["mean"]
        a = agg[(agg["method"] == "annealing") & np.isclose(agg["step"], t)].set_index("level")
        if len(a):
            out[f"cov + SA {t:g} s"] = [f"{m:.2f} ({lo:.2f}-{hi:.2f})" if not np.isnan(m) else "" for m, lo, hi in
                                        zip(a["mean"].reindex(out.index), a["lo"].reindex(out.index),
                                            a["hi"].reindex(out.index))]
    return out.round(3)


def plot_wait_vs_time(runs: pd.DataFrame, checkpoints: pd.DataFrame, setting: str, levels=None, show: bool = True):
    """One panel per budget ratio (levels: the closest levels of the results; None = all): mean wait vs solve time."""
    agg = _aggregate(wait_table(runs, checkpoints, setting))
    levels = _pick(agg["level"], levels)
    fig, axes = plt.subplots(1, len(levels), figsize=(3.6 * len(levels) + 0.8, 3.4), sharey=True, squeeze=False)
    for ax, lev in zip(axes[0], levels):
        g = agg[np.isclose(agg["level"], lev)]
        q = g[g["method"] == "queue"].sort_values("time_s")
        if len(q):
            ax.step(q["time_s"], q["mean"], where="post", color=COLORS["queue"], lw=1.8, label=LABELS["queue"])
            ax.plot(q["time_s"], q["mean"], "o", color=COLORS["queue"], ms=4)
        c = g[g["method"] == "coverage"]
        if len(c):
            ax.plot(c["time_s"], c["mean"], "o", color=COLORS["coverage"], ms=6, label=LABELS["coverage"])
        a = g[g["method"] == "annealing"].sort_values("time_s")
        if len(a):
            runs_txt = f" ({int(a['runs'].max())} runs, band min-max)" if a["runs"].max() > 1 else ""
            ax.plot(a["time_s"], a["mean"], "o-", color=COLORS["annealing"], lw=1.8, ms=5,
                    label=LABELS["annealing"] + runs_txt)
            if a["runs"].max() > 1:
                ax.fill_between(a["time_s"], a["lo"], a["hi"], color=COLORS["annealing"], alpha=0.2, linewidth=0)
        _seconds_axis(ax)
        ax.set_title(f"budget ratio {g['ratio'].mean():.2f}", fontsize=10)
        ax.set_xlabel("solve time [s]")
        ax.grid(alpha=0.3, which="both")
    axes[0][0].set_ylabel("mean simulated wait [min]")
    axes[0][0].legend(fontsize=7)
    weeks = int(agg["weeks"].min()) if len(agg) else 0
    fig.suptitle(f"{setting}: waiting time vs solve time (mean over {weeks} weeks)", fontsize=10)
    fig.tight_layout()
    return _finish(fig, show)


def plot_wait_vs_ratio(runs: pd.DataFrame, checkpoints: pd.DataFrame, setting: str, times, show: bool = True):
    """
    One column per time limit t. Top: mean wait vs budget ratio (queue MILP: its incumbent at t; coverage MILP: the
    same in every column; coverage + SA: the runs with time limit t, band min-max of the runs). Bottom: optimality gap of
    the queue MILP at t, one box per budget ratio over the weeks.
    """
    agg = _aggregate(wait_table(runs, checkpoints, setting))
    fig, axes = plt.subplots(2, len(times), figsize=(3.8 * len(times) + 0.8, 5.6), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    ratios = np.sort(agg["ratio"].unique())
    width = 0.6 * (np.diff(ratios).min() if len(ratios) > 1 else 0.05)
    cp = checkpoints[checkpoints["setting"] == setting] if len(checkpoints) else checkpoints
    for k, t in enumerate(times):
        ax, axg = axes[0][k], axes[1][k]
        for method in ("queue", "coverage", "annealing"):
            g = agg[agg["method"] == method]
            g = g if method == "coverage" else g[np.isclose(g["step"], t)]
            g = g.sort_values("ratio")
            if g.empty:
                continue
            ax.plot(g["ratio"], g["mean"], "o-", color=COLORS[method], lw=1.8, ms=5, label=LABELS[method])
            if method == "annealing" and g["runs"].max() > 1:
                ax.fill_between(g["ratio"], g["lo"], g["hi"], color=COLORS[method], alpha=0.2, linewidth=0)
        ax.set_title(f"time limit {t:g} s", fontsize=10)
        ax.grid(alpha=0.3)
        if len(cp):
            at_t = cp[np.isclose(cp["time_s"], t)]
            boxes = [(r, 100 * grp["gap"].to_numpy()) for r, grp in at_t.groupby("ratio")]
            if boxes:
                axg.boxplot([b for _, b in boxes], positions=[r for r, _ in boxes], widths=width, manage_ticks=False,
                            patch_artist=True, boxprops=dict(facecolor=COLORS["queue"], alpha=0.35),
                            medianprops=dict(color="black"))
        axg.set_xlabel("budget ratio")
        axg.grid(alpha=0.3)
    axes[0][0].set_ylabel("mean simulated wait [min]")
    axes[1][0].set_ylabel("queue MILP gap [%]")
    axes[0][0].legend(fontsize=7)
    weeks = int(agg["weeks"].min()) if len(agg) else 0
    fig.suptitle(f"{setting}: waiting time vs budget ratio (mean over {weeks} weeks)", fontsize=10)
    fig.tight_layout()
    return _finish(fig, show)


def _finish(fig, show: bool):
    if show:
        plt.show()
        return None
    return fig
