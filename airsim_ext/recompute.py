"""Offline recomputation of a recorded run. AirSim is not started and nothing is simulated again.

    python recompute.py --run-dir <recorded run> --speed-dir <recorded speed test> --out <new directory>

Copies the raw tables, images and point clouds to <out>/work, runs the two analysis scripts there and
compares the six tables column by column with those stored in the recorded run (tolerance 1e-9 relative
or absolute). Then: synchronisation table, LiDAR metrics with and without badly paired frames, and the
speed check with invalid time steps rejected. The recorded run is only read.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

import sync_table
from speed_math import median_speed, step_speeds

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = ["analysis/per_frame_metrics.csv", "analysis/per_altitude_summary.csv", "task2/object_properties.csv",
          "task2/lidar_per_object.csv", "task2/lidar_summary.csv", "task2/property_summary.csv"]
TOL = 1e-9


def compare(old, new, name):
    rows = []
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        return [{"table": name, "column": "(shape)", "rows": len(old), "max_abs_difference": None, "status": "DIFFERENT",
                 "note": f"{old.shape} vs {new.shape}"}]
    for c in old.columns:
        a, b = old[c], new[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and a.dtype != bool:
            x, y = a.to_numpy(float), b.to_numpy(float)
            nan_ok = (np.isnan(x) == np.isnan(y)).all()
            d = np.abs(x - y)[~np.isnan(x)]
            ok = nan_ok and np.allclose(x, y, rtol=TOL, atol=TOL, equal_nan=True)
            rows.append({"table": name, "column": c, "rows": len(a), "max_abs_difference": float(d.max()) if len(d) else 0.0,
                         "status": "WITHIN_TOLERANCE" if ok else "DIFFERENT", "note": ""})
        else:
            n = int((a.fillna("").astype(str) != b.fillna("").astype(str)).sum())
            rows.append({"table": name, "column": c, "rows": len(a), "max_abs_difference": None, "status": "IDENTICAL_TEXT" if n == 0 else "DIFFERENT",
                         "note": "" if n == 0 else f"{n} cells differ"})
    return rows


def count_files(rd):
    n = {"rgb": 0, "seg": 0, "lidar": 0, "depth_npy": 0, "depth_vis": 0}
    for _, _, fs in os.walk(os.path.join(rd, "images")):
        for f in fs:
            for k, (p, e) in {"rgb": ("rgb_", ".png"), "seg": ("seg_", ".png"), "lidar": ("lidar_", ".npz"),
                              "depth_npy": ("depth_", ".npy"), "depth_vis": ("depth_vis_", ".png")}.items():
                n[k] += f.startswith(p) and f.endswith(e)
    return n


def speed_report(d):
    car, uav = pd.read_csv(os.path.join(d, "car_speed.csv")), pd.read_csv(os.path.join(d, "uav_speed.csv"))
    out, bad_rows = {"car_rows": len(car), "uav_rows": len(uav)}, []
    for name, cols in (("car_ground_truth", ["gt_x", "gt_y"]), ("car_detection_api", ["api_rel_x", "api_rel_y", "api_rel_z"])):
        v, bad = step_speeds(car.t_s, car[cols])
        out[name] = {"intervals": len(v), "valid": int(np.isfinite(v).sum()), "median_m_s": median_speed(v)}
        bad_rows += [{"series": name, "csv_line": b["row"] + 2, **b} for b in bad]
    v, bad = step_speeds(uav.t_s, uav[["x", "y"]])
    bad_rows += [{"series": "uav", "csv_line": b["row"] + 2, **b} for b in bad]
    cruise = uav[(uav.x > -8) & (uav.x < 8)]
    out["uav"] = {"intervals": len(v), "valid": int(np.isfinite(v).sum()), "cruise_samples": len(cruise), "cruise_mean_state_speed_m_s": float(cruise.v_state.mean())}
    return out, bad_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--speed-dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out)
    work = os.path.join(a.out, "work")
    shutil.copytree(a.run_dir, work, ignore=shutil.ignore_patterns("analysis", "task2"), copy_function=shutil.copyfile)
    log = open(os.path.join(a.out, "analysis.log"), "w", encoding="utf-8")
    for script in ("analyze_results.py", "task2_properties.py"):
        rc = subprocess.call([sys.executable, os.path.join(HERE, script), "--run-dir", work], stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if rc:
            sys.exit(f"{script} failed with exit code {rc}, see analysis.log")
    log.close()
    diff = []
    for t in TABLES:
        diff += compare(pd.read_csv(os.path.join(a.run_dir, t)), pd.read_csv(os.path.join(work, t)), t)
    pd.DataFrame(diff).to_csv(os.path.join(a.out, "table_comparison.csv"), index=False)

    rows = sync_table.table(work)
    sync_table.write(os.path.join(a.out, "sync_table.csv"), rows, sync_table.FIELDS)
    sync_table.write(os.path.join(a.out, "sync_anomalies.csv"), [r for r in rows if r["sync_valid"] is not True], sync_table.FIELDS)
    ok = {(r["altitude_target_m"], r["frame_idx"]) for r in rows if r["sync_valid"] is True}
    lo = pd.read_csv(os.path.join(work, "task2/lidar_per_object.csv"))
    keep = np.array([k in ok for k in zip(lo.altitude_target_m, lo.frame_idx)])
    eff = []
    for alt, g in lo.groupby("altitude_target_m"):
        k = g[keep[g.index]]
        eff.append({"altitude_m": alt, "frames_all": g.frame_idx.nunique(), "frames_kept": k.frame_idx.nunique(), "vehicle_hits_all": len(g), "vehicle_hits_kept": len(k),
                    "points_per_hit_median_all": g.lidar_n_points.median(), "points_per_hit_median_kept": k.lidar_n_points.median(),
                    "centre_error_median_all_m": g.centroid_err_m.median(), "centre_error_median_kept_m": k.centroid_err_m.median()})
    pd.DataFrame(eff).to_csv(os.path.join(a.out, "sync_filter_effect.csv"), index=False)
    api = pd.read_csv(os.path.join(work, "airsim_detections.csv"))
    side = np.maximum(api.api_w_px, api.api_h_px)
    report = {"kind": "offline recomputation of recorded data; the simulation was not run again", "files": count_files(work), "tables_compared": len(TABLES),
              "columns_compared": len(diff), "columns_different": sum(r["status"] == "DIFFERENT" for r in diff),
              "max_abs_difference": max((r["max_abs_difference"] or 0) for r in diff), "api_boxes": len(api),
              "api_long_side_median_px": {f"{k:g}": round(float(v), 4) for k, v in side.groupby(api.altitude_target_m).median().items()},
              "synchronisation": {"threshold_s": sync_table.SYNC_THRESHOLD_S, **sync_table.summary(rows)}}
    if a.speed_dir:
        report["speed"], bad = speed_report(a.speed_dir)
        pd.DataFrame(bad).to_csv(os.path.join(a.out, "speed_rejected_intervals.csv"), index=False)
    with open(os.path.join(a.out, "recompute_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    print(pd.DataFrame(eff).to_string(index=False))
    sys.exit(1 if report["columns_different"] else 0)


if __name__ == "__main__":
    main()
