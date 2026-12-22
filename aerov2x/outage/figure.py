"""Figures from the tables of a finished run.   python -m aerov2x.outage.figure <result directory> <new output directory>"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aerov2x.outage.scoring import load_track

NAMES = ["Patrol", "Hold 25 m", "Hold 55 m"]
COLORS = ["#647a90", "#1575b1", "#008672"]
INK, INK2 = "#112b42", "#476176"


def _rows(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _clean(ax, axis):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=INK, pad=6)
    ax.grid(axis=axis, color="#dbe4eb")
    ax.set_axisbelow(True)


def one_failure(d, c, scores, out):
    f, r = c["fail_s"], c["repair_s"]
    n = len({x["seed"] for x in scores})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), width_ratios=[1.25, 1])
    ax.axvspan(f, r, color="#fceee4")
    for i, (name, file) in enumerate(zip(NAMES, ["patrol", f"hold25_fail{f:g}", f"hold55_fail{f:g}"])):
        tr = load_track(d / "tracks" / f"{file}.csv")
        ax.plot([x[1] for x in tr], [x[4] for x in tr], color=COLORS[i], lw=2.4 if i else 1.6, ls="-" if i else "--", zorder=4 - i, label=name)
        v = [float(x["coverage_pct"]) for x in scores if float(x["fail_s"]) == f and x["policy"] == name]
        mu = sum(v) / len(v)
        bx.barh(2 - i, mu, color=COLORS[i], height=0.5)
        bx.scatter(v, [2 - i + (k - (len(v) - 1) / 2) * 0.32 / max(len(v), 1) for k in range(len(v))], s=18, color=INK, edgecolors="white", linewidths=0.7, zorder=3)
        bx.text(max(v) + 3, 2 - i, f"{mu:.1f}%", va="center", color=INK, weight="bold")
    ax.text((f + r) / 2, 60, f"camera B offline, {f:g}-{r:g} s", color="#985730", ha="center", fontsize=9)
    ax.set(xlim=(0, c["end_s"]), ylim=(15, 66), yticks=[25, 35, 45, 55])
    ax.set_xlabel("simulation time (s)", color=INK2)
    ax.set_title("UAV altitude (m)", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncols=3)
    bx.set(yticks=[2, 1, 0], yticklabels=NAMES, xlim=(0, 118), xticks=[0, 25, 50, 75, 100], ylim=(-0.5, 2.5))
    bx.set_xlabel(f"% of vehicle-time samples, one dot per seed (n = {n})", color=INK2)
    bx.set_title("Coverage at B during the outage", loc="left", color=INK, fontsize=12)
    _clean(ax, "y"); _clean(bx, "x")
    fig.text(0.01, 0.01, f"Geometric footprint, simulator ids, simplified link. Report counts if at most {c['report_ttl_s']:g} s old and within {c['roi_m']:g} m of B. "
             "No image inference, no resolution loss with height.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out / f"coverage_fail{f:g}.png", dpi=140)
    plt.close(fig)


def sensitivity(summary, times, n, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, name in enumerate(NAMES):
        s = [x for x in summary if x["policy"] == name]
        X = [float(x["fail_s"]) for x in s]
        ax.fill_between(X, [float(x["min_pct"]) for x in s], [float(x["max_pct"]) for x in s], color=COLORS[i], alpha=0.15, lw=0)
        ax.plot(X, [float(x["mean_coverage_pct"]) for x in s], color=COLORS[i], marker="o", lw=2, label=name)
        if i:
            t = [x for x in times if x["policy"] == name]
            bx.plot(X, [float(x["stopped_s"]) - float(x["fail_s"]) for x in t], color=COLORS[i], marker="o", lw=2, label=name)
    ax.set_ylim(0, 105); bx.set_ylim(0, None)
    ax.set_title(f"Coverage: mean and seed range (n = {n} seeds)", loc="left", color=INK, fontsize=12)
    ax.set_ylabel("% of vehicle-time samples", color=INK2)
    bx.set_title("Delay from failure to standstill above B", loc="left", color=INK, fontsize=12)
    bx.set_ylabel("s", color=INK2)
    for a in (ax, bx):
        a.set_xlabel("failure time (s)", color=INK2)
        _clean(a, "y")
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncols=3)
    fig.tight_layout()
    fig.savefig(out / "sensitivity_failure_time.png", dpi=140)
    plt.close(fig)


def make_figures(d, out=None):
    d, out = Path(d), Path(out or Path(d) / "figures")
    out.mkdir()
    c = json.loads((d / "config.json").read_text(encoding="utf-8"))
    scores = _rows(d / "by_seed.csv")
    for x in c["configs"]:
        one_failure(d, x, scores, out)
    if len(c["configs"]) > 1:
        sensitivity(_rows(d / "summary.csv"), _rows(d / "timeline.csv"), len(c["seeds"]), out)


if __name__ == "__main__":
    make_figures(sys.argv[1], sys.argv[2])
