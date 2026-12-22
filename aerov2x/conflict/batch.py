"""V1 batch: occluded junction, conflict warning, several V2X channel conditions.

    python -m aerov2x.conflict.batch --quick                     # 2 seeds x 300 s, about 1-2 min
    python -m aerov2x.conflict.batch --seeds 10 --jobs 4         # 60 simulations, fresh_observations
    python -m aerov2x.conflict.batch --seeds 10 --jobs 4 --policies legacy_cycles fresh_observations

The complete task list is fixed before anything runs. A report is written only
if every expected task returned exactly one valid result. Otherwise the raw
material is kept in <out>.INCOMPLETE-<run id> and the exit code is 2. An
existing output directory is never overwritten.
"""
import argparse
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
import traceback

import aerov2x.config as C
from aerov2x.conflict.evaluation import detection_metrics, safety_metrics, warning_table
from aerov2x.conflict.persistence import DEFAULT_POLICY, POLICIES
from aerov2x.runs import IncompleteBatch, guarded_run, write_csv, write_json

SWEEP_LAT = [0, 100, 200, 300, 500, 750, 1000, 1500, 2000]   # ms, loss fixed at 5 %
SWEEP_LOSS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]               # latency fixed at 50 ms
NAMES = [c.name for c in C.CONDITIONS]
MAX_ATTEMPTS = 3


def sweep_conditions():
    out = []
    for lat in SWEEP_LAT:
        out.append(C.Condition(f"lat_{lat}", True, C.ChannelConfig(latency_ms=lat, loss=0.05)))
    for loss in SWEEP_LOSS:
        out.append(C.Condition(f"loss_{int(loss * 100)}", True, C.ChannelConfig(latency_ms=50, loss=loss)))
    return out


# --------------------------------------------------------------------------
# Plan: what must come back
# --------------------------------------------------------------------------
def build_plan(seeds, duration, sweep=True, closed_loop=True, policies=(DEFAULT_POLICY,)):
    """Full list of tasks. One open-loop task evaluates all its conditions and policies on the same traffic."""
    inner = NAMES + ([c.name for c in sweep_conditions()] if sweep else [])
    S = range(1, seeds + 1)
    plan = [{"mode": "open", "seed": s, "conditions": inner, "policies": list(policies), "duration": duration} for s in S]
    if closed_loop:
        plan += [{"mode": "closed", "seed": s, "conditions": [n], "policies": [p], "duration": duration}
                 for p in policies for s in S for n in NAMES]
    return plan


def task_key(t):
    """Identity of a task. Open-loop tasks are one per seed."""
    return (t["mode"], t["seed"]) if t["mode"] == "open" else (t["mode"], t["seed"], t["conditions"][0], t["policies"][0])


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def simulate(tk):
    """One attempt. Returns the result payload or raises."""
    from aerov2x.conflict import sim_sumo   # imported in the worker (spawn-safe on Windows)
    byname = {c.name: c for c in C.CONDITIONS + sweep_conditions()}
    closed = tk["mode"] == "closed"
    r = sim_sumo.run(tk["seed"], [byname[n] for n in tk["conditions"]], duration=tk["duration"],
                     closed_loop=closed, policies=tk["policies"])
    ec, det, tables = C.EvalConfig(), {}, {}
    for (p, n), log in r["logs"].items():
        det.setdefault(p, {})[n] = detection_metrics(r["gt"], log, ec, tk["duration"])
        tables.setdefault(p, {})[n] = warning_table(r["gt"], log, ec, r["violators"])
    det = {p: {n: {k: None if v != v else v for k, v in d.items()} for n, d in x.items()} for p, x in det.items()}   # NaN -> null
    return {"steps": r["steps"], "end_time": r["end_time"], "det": det, "tables": tables,
            "crossing": safety_metrics(r["gt"]), "all_direction": r["collisions"].summary(),
            "collision_events": r["collisions"].to_rows(), "brake_events": r["brake_events"],
            "n_violators": len(r["violators"]),
            "input_digests": {f"{p}/{n}": d for (p, n), d in r["input_digests"].items()}, "state_crc": r["state_crc"]}


def task(tk):
    """Run one task with retries. Always returns a record; every attempt is listed in it."""
    attempts = []
    for attempt in range(MAX_ATTEMPTS):
        t0, start = time.time(), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        try:
            res = simulate(tk)
            attempts.append({"start_utc": start, "elapsed_s": round(time.time() - t0, 2), "status": "ok"})
            return {"task": tk, "status": "ok", "attempts": attempts, "result": res}
        except Exception:
            attempts.append({"start_utc": start, "elapsed_s": round(time.time() - t0, 2), "status": "error",
                             "error": traceback.format_exc()})
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(1 + attempt)
    return {"task": tk, "status": "error", "attempts": attempts, "result": None}


def execute(plan, jobs, progress=print):
    records = []
    if jobs > 1:
        with mp.get_context("spawn").Pool(jobs) as pool:
            for i, r in enumerate(pool.imap_unordered(task, plan), 1):
                records.append(r)
                progress(f"  [{i}/{len(plan)}] {' '.join(map(str, task_key(r['task'])))} {r['status']}")
    else:
        for i, tk in enumerate(plan, 1):
            r = task(tk)
            records.append(r)
            progress(f"  [{i}/{len(plan)}] {' '.join(map(str, task_key(tk)))} {r['status']}")
    return records


# --------------------------------------------------------------------------
# Validation: runs before any aggregation
# --------------------------------------------------------------------------
def _is_count(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _check_detection(label, d, conflicts):
    bad = []
    for k in ("conflicts", "detected", "missed", "false_alarms", "nuisance_alarms", "warned_pairs"):
        if not _is_count(d.get(k)):
            bad.append(f"{label}: {k} is {d.get(k)!r}")
    leads = d.get("lead_times")
    if not isinstance(leads, list) or not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in leads):
        bad.append(f"{label}: lead_times invalid")
    if bad:
        return bad
    if d["detected"] + d["missed"] != d["conflicts"] or len(leads) != d["detected"]:
        bad.append(f"{label}: detected + missed does not equal conflicts")
    if d["conflicts"] != conflicts:
        bad.append(f"{label}: {d['conflicts']} conflicts but the shared traffic has {conflicts}")
    if d["nuisance_alarms"] > d["false_alarms"]:
        bad.append(f"{label}: more nuisance than false alarms")
    return bad


def validate(plan, records):
    """List of problems. Empty means every expected task is there exactly once and is internally complete."""
    if not plan:
        return ["empty batch: no task expected"]
    problems, expected, seen = [], {}, {}
    for tk in plan:
        if task_key(tk) in expected:
            problems.append(f"plan lists {task_key(tk)} twice")
        expected[task_key(tk)] = tk
        if not (isinstance(tk["duration"], (int, float)) and math.isfinite(tk["duration"]) and tk["duration"] > 0):
            problems.append(f"{task_key(tk)}: invalid exposure {tk['duration']!r}")
    for r in records:
        k = task_key(r["task"])
        seen.setdefault(k, []).append(r)
        if k not in expected:
            problems.append(f"unexpected task {k}")
    for k, tk in expected.items():
        rs = seen.get(k, [])
        if not rs:
            problems.append(f"missing task {k}")
            continue
        if len(rs) > 1:
            problems.append(f"duplicate results for {k}: {len(rs)}")
            continue
        r, res = rs[0], rs[0].get("result")
        if r["status"] != "ok" or not res:
            last = (r["attempts"][-1].get("error") or "").strip().splitlines()[-1:] if r.get("attempts") else []
            problems.append(f"failed task {k} after {len(r.get('attempts', []))} attempt(s): {last[0] if last else 'empty result'}")
            continue
        if r["task"] != tk:
            problems.append(f"{k}: executed parameters differ from the plan")
        want = round(tk["duration"] / C.SIM_STEP)
        if res.get("steps") != want or len(res.get("state_crc", ())) != want:
            problems.append(f"{k}: {res.get('steps')} steps instead of {want}")
        conflicts = (res.get("crossing") or {}).get("conflicts")
        if not _is_count(conflicts) or not _is_count((res.get("all_direction") or {}).get("events")):
            problems.append(f"{k}: collision counts missing")
            continue
        for p in tk["policies"]:
            got = set((res.get("det") or {}).get(p, {}))
            if got != set(tk["conditions"]):
                problems.append(f"{k} {p}: conditions missing {sorted(set(tk['conditions']) - got)}, extra {sorted(got - set(tk['conditions']))}")
                continue
            for n in tk["conditions"]:
                problems += _check_detection(f"{k} {p}/{n}", res["det"][p][n], conflicts)
        extra = set(res.get("det") or {}) - set(tk["policies"])
        if extra:
            problems.append(f"{k}: unexpected policies {sorted(extra)}")
        if tk["mode"] == "open" and len(tk["policies"]) > 1:
            for n in tk["conditions"]:
                if len({res["input_digests"].get(f"{p}/{n}") for p in tk["policies"]}) != 1:
                    problems.append(f"{k} {n}: the policies did not see the same detections and packets")
    seeds = {m: {tk["seed"] for tk in plan if tk["mode"] == m} for m in ("open", "closed")}
    if seeds["closed"] and seeds["open"] != seeds["closed"]:
        problems.append("open-loop and closed-loop seeds are not paired")
    return problems


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def _ratio(num, den):
    return num / den if den else None


def aggregate(plan, records):
    """{policy: {condition: metrics}}. Undefined values are None with the reason in `undefined`."""
    problems = validate(plan, records)
    if problems:
        raise IncompleteBatch(problems)
    by = {task_key(r["task"]): r["result"] for r in records}
    policies = list(dict.fromkeys(p for tk in plan for p in tk["policies"]))
    seeds = sorted({tk["seed"] for tk in plan})
    inner = next(tk["conditions"] for tk in plan if tk["mode"] == "open")
    hours = plan[0]["duration"] / 3600.0 * len(seeds)
    timely_s, agg = C.EvalConfig().timely_lead_s, {}
    for p in policies:
        agg[p] = {}
        for n in inner:
            dets = [by["open", s]["det"][p][n] for s in seeds]
            leads = [x for d in dets for x in d["lead_times"]]
            conf, fa, nui, warned = (sum(d[k] for d in dets) for k in ("conflicts", "false_alarms", "nuisance_alarms", "warned_pairs"))
            tab = [r for s in seeds for r in by["open", s]["tables"][p][n]]
            act = [r["lead_actionable_s"] for r in tab if r["lead_actionable_s"] is not None]
            timely = sum(x >= timely_s for x in leads)
            sd = statistics.stdev(leads) if len(leads) > 1 else (0.0 if leads else None)
            a = {"seeds": len(seeds), "exposure_h": hours, "conflicts": conf, "detected": len(leads), "missed": conf - len(leads),
                 "lead_mean_s": statistics.mean(leads) if leads else None, "lead_sd_s": sd,
                 # normal approximation over conflicts, as in the hackathon version; ignores clustering by seed
                 "lead_ci95_s": 1.96 * sd / math.sqrt(len(leads)) if len(leads) > 1 else (0.0 if leads else None),
                 "lead_median_s": statistics.median(leads) if leads else None,
                 "miss_rate": _ratio(conf - len(leads), conf), "recall": _ratio(len(leads), conf),
                 "timely": timely, "timely_rate": _ratio(timely, conf),
                 "actionable": len(act), "actionable_rate": _ratio(len(act), conf),
                 "actionable_timely_rate": _ratio(sum(x >= timely_s for x in act), conf),
                 "actionable_lead_mean_s": statistics.mean(act) if act else None,
                 "false_alarms": fa, "false_alarms_per_h": fa / hours, "nuisance_per_h": nui / hours,
                 "precision": _ratio(len(leads), len(leads) + fa), "precision_all_warned": _ratio(len(leads), warned),
                 "warned_pairs": warned, "lead_times": leads}
            a["undefined"] = {k: ("no conflict in the batch" if not conf else "no warning in the batch") for k, v in a.items() if v is None}
            if ("closed", seeds[0], n, p) in by:
                cl = [by["closed", s, n, p] for s in seeds]
                col, near = (sum(c["crossing"][k] for c in cl) for k in ("collisions", "near_misses"))
                every = [e for c in cl for e in c["collision_events"]]
                br = [e for c in cl for e in c["brake_events"]]
                a.update(collisions_total=col, collisions_per_h=col / hours, near_misses_per_h=near / hours,
                         all_direction_collisions=len(every), all_direction_per_h=len(every) / hours,
                         rear_or_side_same_direction=sum(e["direction"] == "same_direction" for e in every),
                         opposing=sum(e["direction"] == "opposing" for e in every),
                         collisions_involving_violator=sum(e["involves_violator"] for e in every),
                         brake_interventions=len(br))
            agg[p][n] = a
    ref = [by["open", s] for s in seeds]
    col, near = (sum(r["crossing"][k] for r in ref) for k in ("collisions", "near_misses"))
    every = [e for r in ref for e in r["collision_events"]]
    agg["No system"] = {"seeds": len(seeds), "exposure_h": hours, "collisions_total": col, "collisions_per_h": col / hours,
                        "near_misses_per_h": near / hours, "all_direction_collisions": len(every),
                        "all_direction_per_h": len(every) / hours,
                        "rear_or_side_same_direction": sum(e["direction"] == "same_direction" for e in every),
                        "opposing": sum(e["direction"] == "opposing" for e in every),
                        "collisions_involving_violator": sum(e["involves_violator"] for e in every)}
    return agg


def per_seed_rows(plan, records):
    by = {task_key(r["task"]): r["result"] for r in records}
    timely_s, rows = C.EvalConfig().timely_lead_s, []
    for tk in (t for t in plan if t["mode"] == "open"):
        s, res, hours = tk["seed"], by[task_key(tk)], tk["duration"] / 3600.0
        for p in tk["policies"]:
            for n in tk["conditions"]:
                d, cl = res["det"][p][n], by.get(("closed", s, n, p))
                act = [r["lead_actionable_s"] for r in res["tables"][p][n] if r["lead_actionable_s"] is not None]
                L = d["lead_times"]
                rows.append({"policy": p, "condition": n, "seed": s, "exposure_h": hours, "conflicts": d["conflicts"],
                             "detected": d["detected"], "missed": d["missed"], "lead_mean_s": statistics.mean(L) if L else None,
                             "lead_median_s": statistics.median(L) if L else None, "timely": sum(x >= timely_s for x in L),
                             "actionable": len(act), "actionable_timely": sum(x >= timely_s for x in act),
                             "false_alarm_pairs": d["false_alarms"], "nuisance_pairs": d["nuisance_alarms"], "warned_pairs": d["warned_pairs"],
                             "recall": _ratio(d["detected"], d["conflicts"]),
                             "precision": _ratio(d["detected"], d["detected"] + d["false_alarms"]),
                             "closed_crossing_collisions": cl and cl["crossing"]["collisions"],
                             "closed_all_direction_collisions": cl and cl["all_direction"]["events"],
                             "closed_same_direction": cl and cl["all_direction"]["same_direction"],
                             "closed_opposing": cl and cl["all_direction"]["opposing"],
                             "closed_involving_violator": cl and cl["all_direction"]["involving_violator"],
                             "closed_brake_interventions": cl and len(cl["brake_events"]),
                             "no_system_crossing_collisions": res["crossing"]["collisions"],
                             "no_system_all_direction_collisions": res["all_direction"]["events"]})
    return rows


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def fmt(v, spec):
    return "undefined" if v is None else format(v, spec)


SUMMARY_COLS = ["conflicts", "detected", "missed", "lead_mean_s", "lead_ci95_s", "lead_median_s", "miss_rate", "timely_rate",
                "actionable_rate", "actionable_timely_rate", "false_alarms_per_h", "nuisance_per_h", "precision",
                "precision_all_warned", "collisions_per_h", "near_misses_per_h", "collisions_total", "all_direction_collisions",
                "rear_or_side_same_direction", "opposing", "brake_interventions", "exposure_h"]


def write_outputs(agg, plan, records, out, args, elapsed):
    policies = [p for p in agg if p != "No system"]
    write_json(out / "results.json", {"args": args, "elapsed_s": elapsed, "agg": agg})
    write_csv(out / "summary.csv", [
        {"policy": p, "condition": n, **{c: a.get(c) for c in SUMMARY_COLS}}
        for p, conds in ([(None, {"No system": agg["No system"]})] + [(p, agg[p]) for p in policies]) for n, a in conds.items()])
    write_csv(out / "per_seed.csv", per_seed_rows(plan, records))
    ref, T = agg["No system"], C.EvalConfig().timely_lead_s
    lines = ["# Conflict-warning results (auto-generated)", "",
             f"{ref['seeds']} seeds, {ref['exposure_h']:.2f} simulated hours per condition. Open loop: all conditions and policies share the same traffic. "
             "Closed loop: warned drivers brake, one simulation per seed, condition and policy.", "",
             "A distracted driver who ignores the yield sign is injected every 15 s, so the counts are for a stress test and are not real-world rates. "
             "Lead time covers detected conflicts only. The timely share uses all conflicts as denominator."]
    for p in policies:
        lines += ["", f"## Persistence policy: `{p}`", "",
                  "| Condition | Detected | Mean lead (s) | >= 3 s | Reaches a driver who can react, >= 3 s | False-alarm pairs / h | Crossing collisions | Collisions, any direction |",
                  "|---|---|---|---|---|---|---|---|",
                  f"| No system | - | - | - | - | - | {ref['collisions_total']} | {ref['all_direction_collisions']} |"]
        for n in NAMES:
            a = agg[p][n]
            lines.append(f"| {n} | {a['detected']}/{a['conflicts']} | {fmt(a['lead_mean_s'], '.2f')} | {fmt(a['timely_rate'], '.0%')} | "
                         f"{fmt(a['actionable_timely_rate'], '.0%')} | {a['false_alarms_per_h']:.1f} | "
                         f"{a.get('collisions_total', 'not run')} | {a.get('all_direction_collisions', 'not run')} |")
        if "lat_0" in agg[p]:
            for prefix, vals, unit, label in (("lat_", SWEEP_LAT, "ms", "Latency sweep, 5 % loss"),
                                              ("loss_", [int(x * 100) for x in SWEEP_LOSS], "%", "Loss sweep, 50 ms")):
                lines += ["", f"{label}: " + ", ".join(
                    f"{v} {unit}: {fmt(agg[p][f'{prefix}{v}']['lead_mean_s'], '.2f')} s / {fmt(agg[p][f'{prefix}{v}']['timely_rate'], '.0%')}"
                    for v in vals) + f" (mean lead / share warned >= {T:.0f} s ahead)."]
    if "legacy_cycles" in policies:
        lines += ["", "`legacy_cycles` lets one received packet confirm itself through extrapolation. Do not read its flat loss curve as "
                  "robustness to packet loss; compare with `fresh_observations`."]
    with open(out / "summary.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def write_raw(out, plan, records):
    """Every record, one JSON line per task in plan order; readable without this package."""
    order = {task_key(tk): i for i, tk in enumerate(plan)}
    recs = sorted(records, key=lambda r: order.get(task_key(r["task"]), len(order)))
    write_json(out / "task_plan.json", plan)
    write_csv(out / "task_status.csv", [
        {"mode": r["task"]["mode"], "seed": r["task"]["seed"], "conditions": " ".join(r["task"]["conditions"]),
         "policies": " ".join(r["task"]["policies"]), "duration_s": r["task"]["duration"], "status": r["status"],
         "attempts": len(r["attempts"]), "elapsed_s": r["attempts"][-1]["elapsed_s"] if r["attempts"] else None,
         "last_error": (r["attempts"][-1].get("error") or "").strip().splitlines()[-1:] if r["attempts"] else ""} for r in recs])
    with open(out / "raw_records.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def make_plots(agg, out):
    from aerov2x.conflict import plots
    plots.make_all(agg, str(out))


def run_batch(plan, out, jobs, args):
    """Returns the exit code. `out` appears only for a complete batch."""
    def body(work, meta):
        t0 = time.time()
        records = execute(plan, jobs)
        meta.update(returned_records=len(records), ok_records=sum(r["status"] == "ok" for r in records))
        write_raw(work, plan, records)
        agg = aggregate(plan, records)                 # validates first
        write_outputs(agg, plan, records, work, args, time.time() - t0)
        make_plots(agg, work)
    return guarded_run(out, body, args, expected_tasks=len(plan), jobs=jobs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--quick", action="store_true", help="2 seeds x 300 s")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-closed-loop", action="store_true")
    ap.add_argument("--policies", nargs="+", choices=POLICIES, default=[DEFAULT_POLICY])
    ap.add_argument("--out", default=None, help="new directory for the report (default: runs/conflict-<time>)")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.duration = 2, 300.0
    if len(set(a.policies)) != len(a.policies):
        ap.error("a policy is listed twice")
    out = a.out or os.path.join("runs", "conflict-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    plan = build_plan(a.seeds, a.duration, not a.no_sweep, not a.no_closed_loop, a.policies)
    print(f"{len(plan)} simulations expected, {a.jobs} worker(s)")
    return run_batch(plan, out, a.jobs, vars(a) | {"out": str(out)})


if __name__ == "__main__":
    sys.exit(main())
