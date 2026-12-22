"""Coverage of the target area by reports that reach junction B. No SUMO needed: works on stored tracks and traffic."""
import csv
import gzip
import io
import math
import random

from aerov2x.common import VehicleState
from aerov2x.config import ChannelConfig, UAVConfig
from aerov2x.outage.config import POLICIES
from aerov2x.outage.validation import check_ground, check_pair, check_track
from aerov2x.runs import IncompleteBatch
from aerov2x.uav_perception import UAVPerception
from aerov2x.v2x_communication import ObjectTable, V2XChannel


def assess(label, seed, track, ground, policy, cfg):
    """Returns (row, series). Refuses tracks that are cut, shifted or do not do what the policy says.

    row["coverage_pct"] is a share of vehicle-time samples: one car that stays 10 s inside the
    target area weighs ten times as much as one that stays 1 s. row["vehicles_seen"] and
    row["vehicles_present"] count each car once.
    """
    problems = cfg.problems() + check_ground(f"{label} ground", ground, cfg) + check_pair(label, track, ground)
    if policy >= 2:
        problems += check_track(label, track, policy, cfg)
    if problems:
        raise IncompleteBatch(problems)
    cam = UAVPerception(UAVConfig(rate_hz=1 / cfg.dt_s), random.Random(seed + 2000))
    link = V2XChannel(ChannelConfig(latency_ms=150, loss=0.05, jitter=0.2, track_timeout_s=cfg.report_ttl_s), random.Random(seed + 4000))
    table = ObjectTable(cfg.report_ttl_s + 1e-8)
    hits = total = 0
    first, series, present, reported = None, [], set(), set()
    in_roi = lambda v: math.hypot(v.x - cfg.b_x, v.y) <= cfg.roi_m
    for (step, t, x, y, z, _), (_, _, states) in zip(track, ground, strict=True):
        truth = {i for i, v in states.items() if in_roi(v)}
        outage = cfg.fail_step <= step < cfg.repair_step
        if policy >= 2:
            cam.cfg.x, cam.cfg.y, cam.cfg.altitude_m = x, y, z
            link.broadcast(t, cam.detect(t, states), ["B"])
            for _, payload in link.deliver(t):
                table.update(payload)
        reports = {v.vid for v in table.fresh(t) if in_roi(v)}
        seen = truth & reports if outage and policy != 0 else truth
        if outage:
            hits += len(seen)
            total += len(truth)
            present |= truth
            reported |= seen
            if seen and first is None:
                first = t - cfg.fail_s
        series.append([len(seen), len(truth), sorted(seen)])
    if total == 0:
        raise IncompleteBatch([f"{label}: no vehicle inside the target area during the outage, coverage is undefined"])
    return {"fail_s": cfg.fail_s, "seed": seed, "policy": POLICIES[policy], "seen_samples": hits, "target_samples": total,
            "coverage_pct": 100 * hits / total, "first_report_delay_s": None if first is None else round(first, 2),
            "vehicles_seen": len(reported), "vehicles_present": len(present)}, series


# ---- lossless storage ----------------------------------------------------
GROUND_COLS = ["step", "t_s", "id", "center_x_m", "center_y_m", "speed_mps", "heading_rad_ccw_from_east"]
TRACK_COLS = ["step", "t_s", "x_m", "y_m", "z_m", "speed_mps"]


def save_ground(path, ground):
    """Gzipped CSV with full float precision. A frame without vehicles keeps one row with an empty id."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(GROUND_COLS)
    for step, t, states in ground:
        w.writerows([[step, t, v.vid, v.x, v.y, v.speed, v.heading] for v in states.values()] or [[step, t, "", "", "", "", ""]])
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
        g.write(buf.getvalue().encode())


def load_ground(path):
    frames = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            step, t = int(r["step"]), float(r["t_s"])
            if not frames or frames[-1][0] != step:
                frames.append((step, t, {}))
            if r["id"]:
                frames[-1][2][r["id"]] = VehicleState(r["id"], float(r["center_x_m"]), float(r["center_y_m"]),
                                                      float(r["heading_rad_ccw_from_east"]), float(r["speed_mps"]), t=t)
    return frames


def save_track(path, track):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(TRACK_COLS)
        w.writerows(track)


def load_track(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [(int(r["step"]), *(float(r[c]) for c in TRACK_COLS[1:])) for r in csv.DictReader(f)]
