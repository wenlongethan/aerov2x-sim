"""Checks that run before any scoring. Each returns a list of problems; nothing here uses assert."""
import math

from aerov2x.outage.config import HOLD_ALTITUDE, POLICIES

ARRIVE_M = 1.0         # closer than this to the hold point counts as arrived
STOP_MPS = 0.01
STOP_WITHIN_S = 5.0    # arrival to standstill


def check_clock(label, steps_and_times, cfg):
    """Complete, consecutive, strictly increasing and on the common step grid."""
    rows, out = list(steps_and_times), []
    if len(rows) != cfg.steps:
        out.append(f"{label}: {len(rows)} steps, expected {cfg.steps}")
    for i, (step, t) in enumerate(rows, 1):
        if step != i:
            out.append(f"{label}: step {step} at position {i} (missing, repeated or shifted step)")
            break
        if not (isinstance(t, (int, float)) and math.isfinite(t)) or abs(t - cfg.time(i)) > 1e-6:
            out.append(f"{label}: step {i} has time {t!r}, expected {cfg.time(i)}")
            break
    return out


def check_ground(label, ground, cfg):
    out = check_clock(label, ((step, t) for step, t, _ in ground), cfg)
    for step, t, states in ground:
        if any(abs(s.t - t) > 1e-6 for s in states.values()):
            out.append(f"{label}: vehicle time stamps differ from the frame time at step {step}")
            break
    return out


def check_pair(label, track, ground):
    """The two series must match step by step. A plain zip() would silently cut the longer one."""
    if len(track) != len(ground):
        return [f"{label}: UAV track has {len(track)} steps, ground traffic has {len(ground)}"]
    for a, b in zip(track, ground):
        if a[0] != b[0] or abs(a[1] - b[1]) > 1e-6:
            return [f"{label}: UAV step {a[0]} at {a[1]} s is paired with ground step {b[0]} at {b[1]} s"]
    return []


def timeline(track, policy, cfg):
    """When did the drone arrive, stop, leave? Times are simulation seconds, None if it never happened.

    first_overflight_s is the first moment above B after the failure. arrival_s is the start of the
    approach that ends in the stop. They differ if the drone is too close to B to brake when the
    camera fails: it then flies one more loop before it can hold.
    """
    w = [r for r in track if cfg.fail_step <= r[0]]
    z = HOLD_ALTITUDE.get(policy)
    out = dict.fromkeys(("first_overflight_s", "arrival_s", "stopped_s", "last_stopped_s", "stop_x_m", "stop_y_m", "stop_z_m", "moving_again_s"))
    near = [r for r in w if math.hypot(r[2] - cfg.b_x, r[3]) < ARRIVE_M and r[0] < cfg.repair_step]
    if near:
        out["first_overflight_s"] = out["arrival_s"] = near[0][1]
    stopped = [r for r in w if r[5] < STOP_MPS]
    if z is not None and stopped:
        s = stopped[0]
        steps = {r[0]: r[1] for r in near}
        i = s[0]
        while i - 1 in steps:
            i -= 1
        out["arrival_s"] = steps.get(i)
        out.update(stopped_s=s[1], last_stopped_s=stopped[-1][1], stop_x_m=s[2], stop_y_m=s[3], stop_z_m=s[4])
        out["moving_again_s"] = next((r[1] for r in w if r[0] > stopped[-1][0] and r[5] > 1.0), None)
    return out


def check_track(label, track, policy, cfg):
    out = check_clock(label, ((r[0], r[1]) for r in track), cfg)
    if any(not math.isfinite(x) for r in track for x in r[2:]):
        out.append(f"{label}: non-finite position or speed")
    if out:
        return out
    tl = timeline(track, policy, cfg)
    if tl["first_overflight_s"] is None:
        return [f"{label}: never reaches B during the outage"]
    if policy not in HOLD_ALTITUDE:
        if any(r[5] < STOP_MPS for r in track):
            out.append(f"{label}: the patrol stops")
        return out
    held = [r for r in track if cfg.fail_step <= r[0] and r[5] < STOP_MPS]
    if not held:
        return [f"{label}: reaches B but never stops"]
    if tl["arrival_s"] is None:
        return [f"{label}: stops away from the hold point ({tl['stop_x_m']:.1f}, {tl['stop_y_m']:.1f}) m"]
    if tl["stopped_s"] - tl["arrival_s"] > STOP_WITHIN_S:
        out.append(f"{label}: stops {tl['stopped_s'] - tl['arrival_s']:.1f} s after arrival")
    if held[-1][0] - held[0][0] + 1 != len(held):
        out.append(f"{label}: the hold is interrupted")
    goal = (cfg.b_x, 0.0, HOLD_ALTITUDE[policy])
    worst = max(math.dist(r[2:5], goal) for r in held)
    if worst > 0.1:
        out.append(f"{label}: holds {worst:.2f} m away from {goal}")
    if held[-1][0] < cfg.repair_step - 1:
        out.append(f"{label}: leaves at {tl['last_stopped_s']} s, before the repair at {cfg.repair_s} s")
    if held[-1][0] > cfg.repair_step + round(1.0 / cfg.dt_s):
        out.append(f"{label}: still stopped {tl['last_stopped_s'] - cfg.repair_s:.1f} s after the repair")
    if tl["moving_again_s"] is None:
        out.append(f"{label}: does not resume its flight before the simulation ends")
    return out


def check_scores(rows, starts, seeds):
    """rows: dicts of by_seed.csv. Every start x seed x policy once, common denominators, exact percentages."""
    out, seen = [], {}
    for r in rows:
        k = (r["fail_s"], r["seed"], r["policy"])
        if k in seen:
            out.append(f"duplicate score {k}")
        seen[k] = r
    want = {(f, s, p) for f in starts for s in seeds for p in POLICIES}
    out += [f"missing score {k}" for k in sorted(want - seen.keys())] + [f"unexpected score {k}" for k in sorted(seen.keys() - want)]
    for f in starts:
        for s in seeds:
            tot = {seen[f, s, p]["target_samples"] for p in POLICIES if (f, s, p) in seen}
            if len(tot) > 1 or not all(x > 0 for x in tot):
                out.append(f"failure {f} s, seed {s}: denominators {sorted(tot)}")
    for k, r in seen.items():
        if not 0 <= r["seen_samples"] <= r["target_samples"]:
            out.append(f"{k}: {r['seen_samples']} of {r['target_samples']} samples")
        elif r["target_samples"] and not math.isclose(r["coverage_pct"], 100 * r["seen_samples"] / r["target_samples"], abs_tol=1e-9):
            out.append(f"{k}: coverage does not equal the ratio of its counts")
        elif (r["policy"] == "Camera online" and r["coverage_pct"] != 100) or (r["policy"] == "No backup" and r["coverage_pct"] != 0):
            out.append(f"{k}: reference bound is {r['coverage_pct']}")
    return out
