"""Figures for the D4 final report from out/d4final/*.csv.

    .venv/bin/python scripts/d4_plots.py out/d4final
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reference categorical palette (light), fixed order; text never wears series color.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
POL = {"static": "Static (full detector)", "backpressure": "Backpressure (latency)",
       "backpressure_review": "Backpressure (latency or reviewer wait)",
       "backpressure_priority": "Backpressure + priority review queue",
       "backpressure_auto": "Backpressure + auto-action (D3 rule)"}
POL_COLOR = {p: C[i] for i, p in enumerate(POL)}
BACKEND = {"thread": "Thread pool (4 threads)", "process": "Process pool (4 processes)"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "axes.axisbelow": True,
})


def mean_ci(df, by, col):
    g = df.groupby(by, sort=False)[col]
    m, s, n = g.mean(), g.std(ddof=1), g.count()
    from scipy import stats
    half = stats.t.ppf(0.975, (n - 1).clip(lower=1)) * s / np.sqrt(n)
    return m, half.fillna(0)


def fig_latency_recall(steady, out):
    """Per backend: p99 vs load; recall within 1 s and actioned recall vs load."""
    pols = ["static", "backpressure"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for j, backend in enumerate(["thread", "process"]):
        d = steady[steady["backend"] == backend]
        for p in pols:
            dd = d[d["policy"] == p]
            for i, (col, ylabel) in enumerate([("p99_ms", "p99 scorer latency (ms, log)"),
                                               ("recall_1000ms", "Bot recall within 1 s")]):
                m, h = mean_ci(dd, "load", col)
                ax = axes[i, j]
                ax.errorbar(m.index, m.values, yerr=h.values, color=POL_COLOR[p], marker="o",
                            capsize=3, label=POL[p])
                ax.set_ylabel(ylabel)
        axes[0, j].set_title(BACKEND[backend])
        axes[0, j].set_yscale("log")
        axes[0, j].axhline(1000, color=INK2, lw=1, ls="--")
        axes[0, j].text(0.01, 1000, " 1 s", va="bottom", color=INK2, fontsize=9,
                        transform=axes[0, j].get_yaxis_transform())
        axes[1, j].set_ylim(0, 1.02)
        axes[1, j].set_xlabel("Offered load (× thread-pool capacity)")
        axes[1, j].set_xscale("log", base=2)
        axes[1, j].set_xticks([0.5, 1, 1.5, 3, 6], ["0.5", "1", "1.5", "3", "6"])
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("D4: static serving collapses past capacity; backpressure bounds latency at a recall cost",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_d4_latency_recall.png", dpi=180)
    plt.close(fig)


def fig_spike(lines, meta, out):
    """Spike timelines: p99 latency and reviewer backlog per second, per backend."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    s0, s1 = meta["spike_start_s"], meta["spike_start_s"] + meta["spike_length_s"]
    for j, backend in enumerate(["thread", "process"]):
        d = lines[lines["backend"] == backend]
        for p in POL:
            dd = d[d["policy"] == p]
            if dd.empty:
                continue
            g = dd.groupby("t")
            p99 = g["p99_ms"].median()
            bl = g["review_backlog"].mean()
            axes[0, j].plot(p99.index, p99.values, color=POL_COLOR[p], label=POL[p])
            axes[1, j].plot(bl.index, bl.values, color=POL_COLOR[p], label=POL[p])
        for ax in axes[:, j]:
            ax.axvspan(s0, s1, color=GRID, alpha=0.7, lw=0)
        axes[0, j].text((s0 + s1) / 2, 1.0, f"{meta['spike_peak']:g}× burst", ha="center",
                        va="top", transform=axes[0, j].get_xaxis_transform(), color=INK2, fontsize=9)
        axes[0, j].set_yscale("log")
        axes[0, j].set_title(BACKEND[backend])
        axes[0, j].set_ylabel("p99 latency of requests sent that second (ms, log)")
        axes[1, j].set_ylabel("Cases waiting for a reviewer")
        axes[1, j].set_xlabel("Time (s)")
        axes[1, j].set_xlim(0, 40)
    axes[1, 0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle(f"D4 load spike ({meta['spike_base']:g}× → {meta['spike_peak']:g}× → "
                 f"{meta['spike_base']:g}× thread capacity): median of runs", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_d4_spike.png", dpi=180)
    plt.close(fig)


def fig_spike_bars(spike, out):
    """Spike outcome per policy: recall within 1 s vs actioned recall (scored, on time, reviewed)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    pols = [p for p in POL if p in set(spike["policy"])]
    metrics = [("recall_1000ms", "Flagged within 1 s", C[0]),
               ("actioned_recall", "Flagged within 1 s and actioned within 5 s", C[1])]
    for j, backend in enumerate(["thread", "process"]):
        d = spike[spike["backend"] == backend]
        x = np.arange(len(pols))
        w = 0.38
        for k, (col, lab, color) in enumerate(metrics):
            m, h = mean_ci(d, "policy", col)
            m, h = m.reindex(pols), h.reindex(pols)
            bars = axes[j].bar(x + (k - 0.5) * w, m.values, w - 0.02, yerr=h.values, color=color,
                               capsize=2, label=lab, error_kw={"ecolor": INK2, "lw": 1})
            for b, v in zip(bars, m.values):
                axes[j].text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center",
                             fontsize=8, color=INK)
        axes[j].set_xticks(x, ["Static", "BP latency", "BP + reviewer\nwait", "BP +\npriority queue",
                               "BP +\nauto-action"], fontsize=8.5)
        axes[j].set_title(BACKEND[backend])
        axes[j].set_ylim(0, 1.1)
        axes[j].grid(axis="x", visible=False)
    axes[0].set_ylabel("Bot recall during the spike run")
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Once the scorer keeps up, the reviewers become the bottleneck", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_d4_spike_recall.png", dpi=180)
    plt.close(fig)


def fig_pareto(steady, trig, out, load=3.0):
    """p99 vs recall within 1 s at one load: every backend x policy x trigger setting."""
    runs = pd.concat([steady, trig], ignore_index=True)
    runs = runs[(runs["load"] == load) & runs["policy"].isin(["static", "backpressure"])]
    m = runs.groupby(["backend", "policy", "high_ms"])[["p99_ms", "recall_1000ms",
                                                        "review_wait_p95_s"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k, backend in enumerate(["thread", "process"]):
        d = m[m["backend"] == backend]
        st = d[d["policy"] == "static"]
        bp = d[d["policy"] == "backpressure"].sort_values("high_ms")
        ax.plot(bp["p99_ms"], bp["recall_1000ms"], color=C[k], marker="o", label=f"{BACKEND[backend]}: backpressure")
        ax.scatter(st["p99_ms"], st["recall_1000ms"], color=C[k], marker="s", s=60,
                   edgecolor=SURF, linewidth=2, zorder=3, label=f"{BACKEND[backend]}: static")
        for n, (_, r) in enumerate(bp.iterrows()):
            ax.annotate(f"{r['high_ms']:g} ms", (r["p99_ms"], r["recall_1000ms"]),
                        textcoords="offset points", xytext=(-8, -14 if n % 2 == 0 else 8),
                        fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("p99 scorer latency (ms, log) — lower is better")
    ax.set_ylabel("Bot recall within 1 s — higher is better")
    ax.set_title(f"Latency–recall frontier at {load:g}× load (labels: backpressure trigger)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig_d4_pareto.png", dpi=180)
    plt.close(fig)


def fig_bound(bound, out):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for k, backend in enumerate(["thread", "process"]):
        d = bound[bound["backend"] == backend]
        ax.scatter(d["expected_recall_offline"], d["recall"], s=18, color=C[k], alpha=0.75,
                   label=BACKEND[backend], edgecolor=SURF, linewidth=0.5)
    lo = min(bound["recall"].min(), bound["expected_recall_offline"].min()) - 0.02
    ax.plot([lo, 1], [lo, 1], color=INK2, lw=1, ls="--")
    ax.text(lo + 0.02, 0.97, "dashed line: measured = predicted", color=INK2, fontsize=8)
    ax.set_xlabel("Predicted recall  f·R_full + (1−f)·R_cheap")
    ax.set_ylabel("Measured recall in the run")
    ax.set_title("Recall under fallback follows the full-scorer share")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_d4_bound.png", dpi=180)
    plt.close(fig)


def main(d):
    d = Path(d)
    out = d / "figures"
    out.mkdir(exist_ok=True)
    steady = pd.read_csv(d / "steady_runs.csv")
    trig = pd.read_csv(d / "trigger_runs.csv")
    spike = pd.read_csv(d / "spike_runs.csv")
    lines = pd.read_csv(d / "spike_timeline.csv")
    bound = pd.read_csv(d / "bound.csv")
    meta = json.loads((d / "meta.json").read_text())
    fig_latency_recall(steady, out)
    fig_spike(lines, meta, out)
    fig_spike_bars(spike, out)
    fig_pareto(steady, trig, out)
    fig_bound(bound, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/d4final")
