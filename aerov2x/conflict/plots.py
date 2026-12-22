"""Charts for a complete V1 batch (called by batch.py).

Can also be re-run alone:  python -m aerov2x.conflict.plots <result directory>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aerov2x.config as C

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GRAY = "#8c8c8c"
BLUES = ["#0b4f9c", "#257de0", "#5f9fe8", "#9cc3f2"]   # Ideal -> Poor (sequential: better = darker)
RED = "#ec4647"
NAMES = [c.name for c in C.CONDITIONS]
COLORS = dict(zip(NAMES, [GRAY] + BLUES))
LABELS = {c.name: (c.name if not c.use_uav else
                   f"{c.name}\n{c.channel.latency_ms:.0f} ms / {c.channel.loss:.0%}") for c in C.CONDITIONS}


def _v(x, scale=1.0):
    return float("nan") if x is None else x * scale


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=160)
    plt.close(fig)


def fig_lead(agg, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = range(len(NAMES))
    m = [_v(agg[n]["lead_mean_s"]) for n in NAMES]
    ci = [_v(agg[n]["lead_ci95_s"]) for n in NAMES]
    ax.bar(xs, m, yerr=ci, color=[COLORS[n] for n in NAMES], width=0.6, capsize=4,
           error_kw={"ecolor": INK2, "lw": 1}, edgecolor="white", linewidth=2)
    for x, v in zip(xs, m):
        if v != v:
            ax.text(x, 0.1, "undefined", ha="center", color=INK2, fontsize=9)
            continue
        ax.text(x, v + 0.25, f"{v:.1f} s", ha="center", color=INK, fontsize=10)
    ax.axhline(C.EvalConfig().timely_lead_s, color=INK2, lw=1, ls="--")
    ax.text(-0.45, C.EvalConfig().timely_lead_s + 0.08, "3 s reference for a timely warning",
            ha="left", va="bottom", color=INK2, fontsize=8)
    ax.set_xticks(list(xs), [LABELS[n] for n in NAMES])
    ax.set_ylim(0, max([4.0] + [v for v in m if v == v]) * 1.25)
    _style(ax, "Lead time of detected crossing conflicts (mean, normal 95% CI)", "seconds")
    _save(fig, out, "fig1_lead_time.png")


def fig_box(agg, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [agg[n]["lead_times"] or [0] for n in NAMES]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, medianprops={"color": INK, "lw": 1.5},
                    flierprops={"marker": "o", "markersize": 4, "markerfacecolor": GRAY, "markeredgecolor": "white"})
    for patch, n in zip(bp["boxes"], NAMES):
        patch.set_facecolor(COLORS[n]); patch.set_edgecolor("white")
    ax.set_xticks(range(1, len(NAMES) + 1), [LABELS[n] for n in NAMES])
    _style(ax, "Lead times of detected crossing conflicts, all seeds", "seconds")
    _save(fig, out, "fig2_lead_time_distribution.png")


def fig_sweep(agg, out, prefix, values, fmt, xlabel, name, title):
    if f"{prefix}{fmt(values[0])}" not in agg:
        return
    keys = [f"{prefix}{fmt(v)}" for v in values]
    xs = [v * 100 if prefix == "loss_" else v for v in values]
    b = agg["Baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(xs, [_v(agg[k]["lead_mean_s"]) for k in keys], color=BLUES[1], lw=2, marker="o", ms=8,
            markeredgecolor="white", markeredgewidth=2, label="UAV-assisted")
    ax.axhline(_v(b["lead_mean_s"]), color=GRAY, lw=2, ls="--", label="Baseline (no UAV)")
    ax.set_ylim(0, None)
    ax.set_xlabel(xlabel, color=INK2)
    ax.legend(frameon=False, fontsize=9)
    _style(ax, "Mean lead time of detected conflicts", "seconds")
    ax = axes[1]
    ax.plot(xs, [_v(agg[k]["timely_rate"], 100) for k in keys], color=BLUES[1], lw=2, marker="o", ms=8,
            markeredgecolor="white", markeredgewidth=2, label="UAV-assisted")
    ax.axhline(_v(b["timely_rate"], 100), color=GRAY, lw=2, ls="--", label="Baseline (no UAV)")
    ax.set_ylim(0, 105)
    ax.set_xlabel(xlabel, color=INK2)
    ax.legend(frameon=False, fontsize=9)
    _style(ax, "Conflicts warned >= 3 s ahead", "% of conflicts")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    _save(fig, out, name)


def fig_safety(agg, out, policy):
    if "collisions_per_h" not in agg.get("Baseline", {}):
        return
    names = ["No system"] + NAMES
    cols = [RED] + [COLORS[n] for n in NAMES]
    labels = ["No warning\n(reference)"] + [LABELS[n] for n in NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, key, title in ((axes[0], "collisions_total", "Crossing collisions (30-150 deg, within 60 m)"),
                           (axes[1], "all_direction_collisions", "Collisions in any direction, whole network")):
        v = [agg[n][key] for n in names]
        ax.bar(range(len(names)), v, color=cols, width=0.6, edgecolor="white", linewidth=2)
        for x, y in enumerate(v):
            ax.text(x, y + max(v) * 0.02 + 0.05, f"{y:d}", ha="center", color=INK, fontsize=9)
        ax.set_ylim(0, max(max(v), 1) * 1.15)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.set_xticks(range(len(names)), labels, fontsize=8)
        _style(ax, title, f"events in {agg['No system']['exposure_h']:.2f} simulated hours")
    fig.suptitle(f"Closed loop, injected violators, warned drivers brake after 1 s  ({policy})", x=0.01, ha="left",
                 fontsize=13, color=INK)
    _save(fig, out, "fig5_safety_closed_loop.png")


def fig_alarms(agg, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    xs = range(len(NAMES))
    ax = axes[0]
    t = [_v(agg[n]["timely_rate"], 100) for n in NAMES]
    ax.bar(xs, t, color=[COLORS[n] for n in NAMES], width=0.6, edgecolor="white", linewidth=2)
    for x, y in zip(xs, t):
        ax.text(x, y + 2, f"{y:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(list(xs), NAMES, fontsize=9)
    ax.set_ylim(0, 110)
    _style(ax, "Conflicts warned >= 3 s ahead", "% of conflicts")
    ax = axes[1]
    fa = [agg[n]["false_alarms_per_h"] for n in NAMES]
    nu = [agg[n]["nuisance_per_h"] for n in NAMES]
    w = 0.36
    ax.bar([x - w / 2 for x in xs], fa, w, color=[COLORS[n] for n in NAMES], edgecolor="white", linewidth=2,
           label="all false alarms (pair never < 5 m)")
    ax.bar([x + w / 2 for x in xs], nu, w, color=[COLORS[n] for n in NAMES], edgecolor="white", linewidth=2,
           hatch="///", alpha=0.6, label="nuisance (pair never < 10 m)")
    ax.set_xticks(list(xs), NAMES, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Falsely warned pairs per simulated hour", "pairs / hour")
    _save(fig, out, "fig6_detection_quality.png")


def fig_policy_loss(agg, out, losses):
    """Loss sweep of both policies on identical traffic, noise and packets."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    xs = [int(x * 100) for x in losses]
    for p, col in (("legacy_cycles", GRAY), ("fresh_observations", BLUES[1])):
        for ax, key, k in ((axes[0], "lead_mean_s", 1), (axes[1], "timely_rate", 100)):
            ax.plot(xs, [_v(agg[p][f"loss_{x}"][key], k) for x in xs], color=col, lw=2, marker="o", ms=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=p)
    b = agg["legacy_cycles"]["Baseline"]
    for ax, y, title, unit in ((axes[0], _v(b["lead_mean_s"]), "Mean lead time of detected conflicts", "seconds"),
                               (axes[1], _v(b["timely_rate"], 100), "Conflicts warned >= 3 s ahead", "% of conflicts")):
        ax.axhline(y, color=INK, lw=1.2, ls="--", label="Baseline (no UAV)")
        ax.set_ylim(0, None)
        ax.set_xlabel("packet loss (%), 50 ms latency", color=INK2)
        _style(ax, title, unit)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Packet loss: effect of what counts as a confirmation", x=0.01, ha="left", fontsize=13, color=INK)
    _save(fig, out, "fig_policy_comparison_loss.png")


def make_all(agg, out):
    from aerov2x.conflict.batch import SWEEP_LAT, SWEEP_LOSS
    policies = [p for p in agg if p != "No system"]
    for p in policies:
        d = os.path.join(out, "figures", p)
        os.makedirs(d, exist_ok=True)
        a = {**agg[p], "No system": agg["No system"]}
        fig_lead(a, d)
        fig_box(a, d)
        fig_sweep(a, d, "lat_", SWEEP_LAT, lambda v: str(v), "V2X latency (ms), 5% loss",
                  "fig3_sweep_latency.png", f"Latency sweep  ({p})")
        fig_sweep(a, d, "loss_", SWEEP_LOSS, lambda v: str(int(v * 100)), "packet loss (%), 50 ms latency",
                  "fig4_sweep_loss.png", f"Packet-loss sweep  ({p})")
        fig_safety(a, d, p)
        fig_alarms(a, d)
    if len(policies) == 2 and "loss_0" in agg[policies[0]]:
        fig_policy_loss(agg, os.path.join(out, "figures"), SWEEP_LOSS)


if __name__ == "__main__":
    with open(os.path.join(sys.argv[1], "results.json"), encoding="utf-8") as f:
        make_all(json.load(f)["agg"], sys.argv[1])
