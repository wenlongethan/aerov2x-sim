"""How far apart in time are RGB, LiDAR and depth in a recorded run?

    python sync_table.py --run-dir runs/<run id> --out <new directory>

Reads frames.csv and lidar_frames.csv, matches by altitude and frame index, and then checks
the recorded time stamps. Works for old runs too; what an old run did not record is written
as "unknown" and never reconstructed.

Threshold. A LiDAR sweep is paired with an RGB image if their time stamps differ by at most
0.25 s. This is below half the shortest spacing of RGB frames in the recorded run (0.63 s), so
a sweep cannot belong to a neighbouring image. It is a pairing rule for a hovering drone above
parked cars, not a claim of synchronised sensors: one LiDAR revolution alone takes 0.1 s.
"""
import argparse
import csv
import json
import os

SYNC_THRESHOLD_S = 0.25
FIELDS = ["altitude_target_m", "frame_idx", "rgb_timestamp_ns", "lidar_timestamp_ns", "rgb_lidar_dt_s", "sync_valid",
          "depth_timestamp_ns", "depth_source_frame", "depth_reused"]


def sync_fields(rgb_ns, lidar_ns, threshold_s=SYNC_THRESHOLD_S):
    if rgb_ns is None or lidar_ns is None:
        return {"lidar_timestamp_ns": "" if lidar_ns is None else lidar_ns, "rgb_lidar_dt_s": "", "sync_valid": "unknown"}
    dt = (lidar_ns - rgb_ns) / 1e9
    return {"lidar_timestamp_ns": lidar_ns, "rgb_lidar_dt_s": dt, "sync_valid": abs(dt) <= threshold_s}


def _read(p):
    if not os.path.isfile(p):
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(run_dir, threshold_s=SYNC_THRESHOLD_S):
    key = lambda r: (float(r["altitude_target_m"]), int(r["frame_idx"]))
    lidar = {key(r): r for r in _read(os.path.join(run_dir, "lidar_frames.csv"))}
    rows, source = [], {}
    for r in _read(os.path.join(run_dir, "frames.csv")):
        k = key(r)
        ns = lambda x: int(x) if x not in (None, "") else None
        own_depth = bool(r.get("depth_path"))
        if own_depth:
            source[k[0]] = k[1]
        has_depth = r.get("altitude_agl_depth_m") not in (None, "")
        rows.append({"altitude_target_m": k[0], "frame_idx": k[1], "rgb_timestamp_ns": ns(r["timestamp_ns"]) or "",
                     **sync_fields(ns(r["timestamp_ns"]), ns(lidar.get(k, {}).get("timestamp_ns")), threshold_s),
                     "depth_timestamp_ns": r.get("depth_timestamp_ns") or "unknown",
                     # A frame without its own depth file that still has a depth value used the last captured depth of its altitude.
                     "depth_source_frame": source.get(k[0], "unknown") if has_depth else "",
                     "depth_reused": (not own_depth) if has_depth else ""})
    return rows


def summary(rows, thresholds=(0.05, 0.1, 0.15, 0.2, SYNC_THRESHOLD_S, 0.5)):
    dt = sorted(abs(r["rgb_lidar_dt_s"]) for r in rows if r["rgb_lidar_dt_s"] != "")
    q = lambda p: dt[min(len(dt) - 1, int(p * len(dt)))] if dt else None
    return {"frames": len(rows), "with_both_timestamps": len(dt), "abs_dt_s": {"min": q(0), "median": q(0.5), "p90": q(0.9), "max": dt[-1] if dt else None},
            "pairs_within_threshold": {str(t): sum(x <= t for x in dt) for t in thresholds},
            "own_depth_frames": sum(r["depth_reused"] is False for r in rows), "reused_depth_frames": sum(r["depth_reused"] is True for r in rows),
            "depth_timestamps_recorded": sum(r["depth_timestamp_ns"] != "unknown" for r in rows)}


def write(path, rows, fields=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=SYNC_THRESHOLD_S)
    a = ap.parse_args()
    rows = table(a.run_dir, a.threshold)
    if not rows:
        ap.error("no frames.csv in " + a.run_dir)
    os.makedirs(a.out)
    write(os.path.join(a.out, "sync_table.csv"), rows, FIELDS)
    write(os.path.join(a.out, "sync_anomalies.csv"), [r for r in rows if r["sync_valid"] is not True], FIELDS)
    s = {"threshold_s": a.threshold, **summary(rows)}
    with open(os.path.join(a.out, "sync_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
