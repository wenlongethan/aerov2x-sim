"""V2: the roadside camera at junction B fails; what does one drone still see there?

    python -m aerov2x.outage.experiment --seeds 10                                  # failure at 12 s, 180 s runs
    python -m aerov2x.outage.experiment --seeds 10 --starts 12 24 36 48 60 --end 210

For every failure time the hold flights are simulated again: the stop command is
given at the failure, so arrival and departure change. The ground traffic of a
seed is shared by all policies and all failure times. The patrol does not react
to the failure and is simulated once.
"""
import argparse
import datetime as dt
import json
import os
import statistics
import sys
from pathlib import Path

from aerov2x.outage import scoring
from aerov2x.outage.config import HOLD_ALTITUDE, POLICIES, OutageConfig
from aerov2x.outage.validation import check_ground, check_scores, timeline
from aerov2x.runs import IncompleteBatch, guarded_run, write_csv, write_json


def summarise(rows, starts):
    out = []
    for f in starts:
        for p in POLICIES:
            v = [r["coverage_pct"] for r in rows if r["fail_s"] == f and r["policy"] == p]
            veh = [100 * r["vehicles_seen"] / r["vehicles_present"] for r in rows if r["fail_s"] == f and r["policy"] == p]
            out.append({"fail_s": f, "policy": p, "seeds": len(v), "mean_coverage_pct": statistics.mean(v), "sd_pct_population": statistics.pstdev(v),
                        "min_pct": min(v), "max_pct": max(v), "mean_vehicle_recall_pct": statistics.mean(veh)})
    return out


def across_starts(summary, rows, starts):
    """Spread between failure times, spread between seeds, and how often the ranking of the policies changes."""
    out = {}
    for p in POLICIES[2:]:
        m = [s["mean_coverage_pct"] for s in summary if s["policy"] == p]
        out[p] = {"lowest_mean_pct": min(m), "lowest_at_s": starts[m.index(min(m))], "highest_mean_pct": max(m), "highest_at_s": starts[m.index(max(m))],
                  "sd_of_means_across_starts": statistics.pstdev(m), "mean_sd_across_seeds": statistics.mean(s["sd_pct_population"] for s in summary if s["policy"] == p)}
    cov = {(r["fail_s"], r["seed"], r["policy"]): r["coverage_pct"] for r in rows}
    cells = sorted({k[:2] for k in cov})
    rev = [k for k in cells if not cov[(*k, "Hold 55 m")] > cov[(*k, "Hold 25 m")] > cov[(*k, "Patrol")]]
    return {"policies": out, "expected_order": "Hold 55 m > Hold 25 m > Patrol", "start_seed_cells": len(cells), "order_differs_in": rev}


def replay_data(cfg, n, tracks, ground, series, stats):
    """Input of view.html for seed 1."""
    return {"policies": POLICIES, "dt": cfg.dt_s, "fail": cfg.fail_s, "repair": cfg.repair_s, "end": cfg.end_s, "roi": cfg.roi_m, "b": cfg.b_x, "n": n,
            "arrival": [timeline(tr, k, cfg)["arrival_s"] for k, tr in enumerate(tracks, 2)],
            "air": [[[round(x, 2) for x in v[2:]] for v in tr] for tr in tracks],
            "ground": [[[i, round(v.x, 1), round(v.y, 1), round(v.heading, 2)] for i, v in fr[2].items()] for fr in ground],
            "scores": series, "stats": [[s["policy"], s["mean_coverage_pct"], s["sd_pct_population"], s["min_pct"], s["max_pct"]] for s in stats]}


def write_summary(work, cfgs, n, summary, spread, times):
    c = cfgs[0]
    L = ["# Camera-outage results (auto-generated)", "",
         f"{n} traffic seeds, {c.end_s:g} s per run, outage of {c.outage_s:g} s, target radius {c.roi_m:g} m around junction B.", "",
         f"Coverage is the share of vehicle-time samples in the target area with a report at most {c.report_ttl_s:g} s old. It is not the share of vehicles seen. "
         "Every seed has equal weight. 'Camera online' (100 %) and 'No backup' (0 %) are bounds by definition, not results.", "",
         "| Failure at (s) | Patrol | Hold 25 m | Hold 55 m | Hold 55 m stops after (s) |", "|---|---|---|---|---|"]
    by = {(s["fail_s"], s["policy"]): s for s in summary}
    for k in cfgs:
        stop = next(t["stopped_s"] for t in times if t["fail_s"] == k.fail_s and t["policy"] == "Hold 55 m") - k.fail_s
        L.append(f"| {k.fail_s:g} | " + " | ".join(f"{by[k.fail_s, p]['mean_coverage_pct']:.1f} % ({by[k.fail_s, p]['min_pct']:.1f}-{by[k.fail_s, p]['max_pct']:.1f})" for p in POLICIES[2:]) + f" | {stop:.1f} |")
    L += ["", "In brackets: lowest and highest seed.", "",
          "55 m scores higher than 25 m because its geometric footprint (46 m radius) covers the 35 m target area and the 25 m footprint (21 m) does not. "
          "The model has no loss of image resolution with height, so this is not an optimal altitude."]
    if len(cfgs) > 1:
        h = spread["policies"]["Hold 55 m"]
        L += ["", f"Across failure times the Hold 55 m mean ranges from {h['lowest_mean_pct']:.1f} % (failure at {h['lowest_at_s']:g} s) to {h['highest_mean_pct']:.1f} % "
              f"({h['highest_at_s']:g} s): the result depends on how far the drone is from B when the camera fails.",
              f"The order Hold 55 m > Hold 25 m > Patrol holds in {spread['start_seed_cells'] - len(spread['order_differs_in'])} of {spread['start_seed_cells']} start/seed combinations."]
    (work / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def run(work, meta, starts, n, end_s):
    from aerov2x.outage.network import build
    from aerov2x.outage.simulate import simulate
    from aerov2x.outage.figure import make_figures
    cfgs = [OutageConfig(fail_s=f, end_s=end_s) for f in starts]
    problems = [f"failure at {c.fail_s} s: {p}" for c in cfgs for p in c.problems()]
    if len(set(starts)) != len(starts) or not starts or n < 1:
        problems.append("the failure times must be unique and at least one seed is needed")
    if problems:
        raise IncompleteBatch(problems)
    seeds = list(range(1, n + 1))
    write_json(work / "config.json", {"configs": [c.to_dict() for c in cfgs], "seeds": seeds, "policies": POLICIES, "hold_altitude_m": HOLD_ALTITUDE})
    net = work / "network"
    for d in (net, work / "ground", work / "tracks"):
        d.mkdir()
    for h in (25, 55):
        build(net, h, cfgs[0])
    ground = {}
    for s in seeds:
        track, ground[s], _ = simulate(net, cfgs[0], s, 55, False)
        bad = check_ground(f"seed {s} ground", ground[s], cfgs[0])
        if bad:
            raise IncompleteBatch(bad)
        scoring.save_ground(work / "ground" / f"seed_{s:02d}.csv.gz", ground[s])
        if s == 1:
            patrol = track
        elif track != patrol:
            raise IncompleteBatch([f"the patrol track of seed {s} differs from seed 1"])
    scoring.save_track(work / "tracks" / "patrol.csv", patrol)
    rows, times, commands, problems = [], [], [], []
    stats_series = {}
    for c in cfgs:
        tracks = [patrol]
        for k, z in HOLD_ALTITUDE.items():
            tr, _, cmd = simulate(net, c, 1, int(z), True, ground=False)
            scoring.save_track(work / "tracks" / f"hold{int(z)}_fail{c.fail_s:g}.csv", tr)
            commands.append({"fail_s": c.fail_s, "policy": POLICIES[k], **cmd})
            tracks.append(tr)
        for k, tr in enumerate(tracks, 2):
            times.append({"fail_s": c.fail_s, "repair_s": c.repair_s, "policy": POLICIES[k], **timeline(tr, k, c)})
        series1 = []
        for s in seeds:
            for k in range(len(POLICIES)):
                tr = patrol if k < 2 else tracks[k - 2]
                try:
                    row, ser = scoring.assess(f"failure {c.fail_s:g} s, seed {s}, {POLICIES[k]}", s, tr, ground[s], k, c)
                except IncompleteBatch as e:
                    problems += e.problems
                    continue
                rows.append(row)
                if s == 1:
                    series1.append(ser)
        stats_series[c.fail_s] = (tracks, series1)
        print(f"  failure at {c.fail_s:g} s scored", flush=True)
    write_csv(work / "timeline.csv", times)
    write_csv(work / "hold_commands.csv", commands)
    write_csv(work / "by_seed.csv", rows)
    problems += check_scores(rows, starts, seeds)
    meta.update(expected_scores=len(starts) * n * len(POLICIES), returned_scores=len(rows))
    write_json(work / "validation.json", {"problems": problems, "scores_expected": meta["expected_scores"], "scores_found": len(rows)})
    if problems:
        raise IncompleteBatch(problems)
    summary = summarise(rows, starts)
    spread = across_starts(summary, rows, starts)
    write_csv(work / "summary.csv", summary)
    write_json(work / "across_starts.json", spread)
    template = (Path(__file__).parent / "view.html").read_text(encoding="utf-8")
    for c in cfgs:
        tracks, series1 = stats_series[c.fail_s]
        data = replay_data(c, n, tracks, ground[1], series1, [s for s in summary if s["fail_s"] == c.fail_s])
        (work / f"replay_fail{c.fail_s:g}.html").write_text(template.replace("/*DATA*/", json.dumps(data, separators=(",", ":"))), encoding="utf-8", newline="\n")
    make_figures(work)
    write_summary(work, cfgs, n, summary, spread, times)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--starts", type=float, nargs="+", default=[12.0], help="failure times in s")
    ap.add_argument("--end", type=float, default=180.0, help="simulated time in s")
    ap.add_argument("--out", default=None, help="new directory for the report (default: runs/outage-<time>)")
    a = ap.parse_args(argv)
    out = a.out or os.path.join("runs", "outage-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    return guarded_run(out, lambda work, meta: run(work, meta, a.starts, a.seeds, a.end), vars(a) | {"out": str(out)})


if __name__ == "__main__":
    sys.exit(main())
