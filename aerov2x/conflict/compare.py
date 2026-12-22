"""Paired statistics for a complete batch, computed from its raw records only.

    python -m aerov2x.conflict.compare <result directory> [--draws 10000]

Writes into <result directory>/comparison (must not exist yet):
  paired_differences.csv   A minus B for every seed-paired metric, with intervals
  common_detected.csv      lead times on conflicts that both sides detected
  collision_rates.csv      counts, exposure and exact Poisson intervals
  closed_loop_pairs.csv    first step at which the two policies' closed-loop runs diverge, first braking
  detected_by_one.csv      conflicts that only one policy detected

Method. The seed is the unit of replication: conflicts inside one seed share the
traffic. Intervals are 95 % percentile bootstrap intervals over seeds (seeds are
resampled with replacement, both sides together, metrics recomputed from the
pooled conflicts of the drawn seeds). p_signflip is the two-sided exact
sign-flip test on the per-seed differences (2^n sign patterns). With 10 seeds
both are coarse. Nothing is corrected for the number of comparisons.
"""
import argparse
import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path

from aerov2x.config import EvalConfig
from aerov2x.conflict.batch import NAMES, task_key, validate
from aerov2x.runs import write_csv, write_json

BOOT_SEED = 20261222


def load(d):
    plan = json.loads((d / "task_plan.json").read_text(encoding="utf-8"))
    with open(d / "raw_records.jsonl", encoding="utf-8") as f:
        recs = [json.loads(x) for x in f]
    problems = validate(plan, recs)
    if problems:
        sys.exit("incomplete batch: " + "; ".join(problems[:5]))
    return plan, {task_key(r["task"]): r["result"] for r in recs}


def boot(seeds, stat, draws):
    """95 % percentile interval of stat(list of seeds); None results are dropped and counted."""
    rng, v = random.Random(BOOT_SEED), []
    for _ in range(draws):
        x = stat([rng.choice(seeds) for _ in seeds])
        if x is not None:
            v.append(x)
    v.sort()
    return (v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))], len(v)) if v else (None, None, 0)


def sign_flip_p(d):
    d = [x for x in d if x is not None]
    if not d:
        return None
    obs = abs(sum(d))
    n = sum(abs(sum(s * x for s, x in zip(sg, d))) >= obs - 1e-12 for sg in itertools.product((1, -1), repeat=len(d)))
    return n / 2 ** len(d)


def poisson_ci(k, conf=0.95):
    """Exact (Garwood) interval for a Poisson mean, by bisection."""
    a = (1 - conf) / 2

    def cdf(n, mu):
        return sum(math.exp(i * math.log(mu) - mu - math.lgamma(i + 1)) for i in range(n + 1)) if mu > 0 else 1.0

    def solve(f):
        lo, hi = 0.0, 10.0 * (k + 5)
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return lo
    return (0.0 if k == 0 else solve(lambda m: 1 - cdf(k - 1, m) < a)), solve(lambda m: cdf(k, m) > a)


def pooled(cells, metric, timely):
    """cells: one {'leads','conflicts','fa','hours','cross','all'} per drawn seed."""
    if any(c is None or c.get(metric, 0) is None for c in cells):
        return None
    if metric == "lead_mean_s":
        L = [x for c in cells for x in c["leads"]]
        return statistics.fmean(L) if L else None
    n = sum(c["conflicts"] for c in cells)
    h = sum(c["hours"] for c in cells)
    if metric == "timely_rate":
        return sum(x >= timely for c in cells for x in c["leads"]) / n if n else None
    if metric == "recall":
        return sum(len(c["leads"]) for c in cells) / n if n else None
    return sum(c[metric] for c in cells) / h      # false_alarm_pairs, crossing_collisions, all_direction_collisions per hour


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args(argv)
    plan, by = load(a.dir)
    out = a.dir / "comparison"
    out.mkdir()
    seeds = sorted({t["seed"] for t in plan})
    policies = plan[0]["policies"]
    inner = plan[0]["conditions"]
    hours, T = plan[0]["duration"] / 3600.0, EvalConfig().timely_lead_s

    def cell(p, n, s):
        d, cl = by["open", s]["det"][p][n], by.get(("closed", s, n, p))
        return {"leads": d["lead_times"], "conflicts": d["conflicts"], "hours": hours, "false_alarm_pairs": d["false_alarms"],
                "crossing_collisions": cl["crossing"]["collisions"] if cl else None,
                "all_direction_collisions": cl["all_direction"]["events"] if cl else None}
    cells = {(p, n, s): cell(p, n, s) for p in policies for n in inner for s in seeds}
    pairs = [("fresh minus legacy", ("fresh_observations", n), ("legacy_cycles", n)) for n in inner] if len(policies) == 2 else []
    pairs += [("condition minus Baseline", (p, n), (p, "Baseline")) for p in policies for n in inner if n != "Baseline"]
    rows, common, only = [], [], []
    for kind, A, B in pairs:
        for m in ("lead_mean_s", "timely_rate", "recall", "false_alarm_pairs", "crossing_collisions", "all_direction_collisions"):
            f = lambda K, S: pooled([cells[(*K, s)] for s in S], m, T)
            va, vb = f(A, seeds), f(B, seeds)
            if va is None or vb is None:
                continue

            def diff(S):
                x, y = f(A, S), f(B, S)
                return None if x is None or y is None else x - y
            lo, hi, used = boot(seeds, diff, a.draws)
            per = [diff([s]) for s in seeds]
            rows.append({"comparison": kind, "a": "/".join(A), "b": "/".join(B), "metric": m + ("" if m in ("lead_mean_s", "timely_rate", "recall") else "_per_h"),
                         "value_a": va, "value_b": vb, "difference": va - vb, "ci95_low": lo, "ci95_high": hi, "bootstrap_draws_used": used,
                         "p_signflip": sign_flip_p(per), "seeds": len(seeds), "conflicts": sum(cells[(*A, s)]["conflicts"] for s in seeds)})
        lead = {}
        for K in (A, B):
            lead[K] = {(s, r["a"], r["b"]): r["lead_either_s"] for s in seeds for r in by["open", s]["tables"][K[0]][K[1]] if r["lead_either_s"] is not None}
        both = sorted(lead[A].keys() & lead[B].keys())
        dd = {s: [lead[A][k] - lead[B][k] for k in both if k[0] == s] for s in seeds}
        allv = [x for v in dd.values() for x in v]

        def md(S):
            x = [y for s in S for y in dd[s]]
            return statistics.fmean(x) if x else None
        lo, hi, _ = boot(seeds, md, a.draws)
        common.append({"comparison": kind, "a": "/".join(A), "b": "/".join(B), "detected_by_both": len(both), "only_a": len(lead[A].keys() - lead[B].keys()),
                       "only_b": len(lead[B].keys() - lead[A].keys()), "mean_lead_a_s": statistics.fmean(lead[A][k] for k in both) if both else None,
                       "mean_lead_b_s": statistics.fmean(lead[B][k] for k in both) if both else None, "mean_difference_s": md(seeds),
                       "ci95_low": lo, "ci95_high": hi, "median_difference_s": statistics.median(allv) if allv else None,
                       "a_earlier": sum(x > 1e-9 for x in allv), "equal": sum(abs(x) <= 1e-9 for x in allv), "a_later": sum(x < -1e-9 for x in allv)})
        if kind == "fresh minus legacy":
            for side, X, Y in ((A, A, B), (B, B, A)):
                only += [{"detected_only_by": "/".join(side), "seed": k[0], "a": k[1], "b": k[2], "lead_s": lead[X][k]} for k in sorted(lead[X].keys() - lead[Y].keys())]
    write_csv(out / "paired_differences.csv", rows)
    write_csv(out / "common_detected.csv", common)
    write_csv(out / "detected_by_one.csv", only)

    rates = []
    for p, n, key in [(None, "No system", None)] + [(p, n, "closed") for p in policies for n in NAMES if ("closed", seeds[0], n, p) in by]:
        rs = [by["open", s] if key is None else by["closed", s, n, p] for s in seeds]
        for scope, k in (("crossing, 30-150 deg, within 60 m", sum(r["crossing"]["collisions"] for r in rs)),
                         ("any direction, whole network", sum(r["all_direction"]["events"] for r in rs)),
                         ("same direction", sum(r["all_direction"]["same_direction"] for r in rs)),
                         ("opposing", sum(r["all_direction"]["opposing"] for r in rs)),
                         ("any direction, violator involved", sum(r["all_direction"]["involving_violator"] for r in rs))):
            lo, hi = poisson_ci(k)
            h = hours * len(seeds)
            rates.append({"policy": p, "condition": n, "scope": scope, "events": k, "exposure_h": h, "per_h": k / h, "poisson95_low_per_h": lo / h, "poisson95_high_per_h": hi / h,
                          "brake_interventions": sum(len(r["brake_events"]) for r in rs) if key else 0})
    write_csv(out / "collision_rates.csv", rates)

    if len(policies) == 2:
        rows = []
        for n in NAMES:
            for s in seeds:
                x, y = by.get(("closed", s, n, "legacy_cycles")), by.get(("closed", s, n, "fresh_observations"))
                if not x or not y:
                    continue
                i = next((i for i, (u, v) in enumerate(zip(x["state_crc"], y["state_crc"])) if u != v), None)
                first = [min((e["t_brake"] for e in r["brake_events"]), default=None) for r in (x, y)]
                rows.append({"condition": n, "seed": s, "same_first_step": x["state_crc"][0] == y["state_crc"][0], "first_divergence_s": None if i is None else round((i + 1) * 0.1, 1),
                             "first_brake_legacy_s": first[0], "first_brake_fresh_s": first[1], "brakes_legacy": len(x["brake_events"]), "brakes_fresh": len(y["brake_events"]),
                             "crossing_legacy": x["crossing"]["collisions"], "crossing_fresh": y["crossing"]["collisions"],
                             "any_direction_legacy": x["all_direction"]["events"], "any_direction_fresh": y["all_direction"]["events"]})
        write_csv(out / "closed_loop_pairs.csv", rows)
        same = all(by["open", s]["input_digests"][f"legacy_cycles/{n}"] == by["open", s]["input_digests"][f"fresh_observations/{n}"] for s in seeds for n in inner)
        write_csv(out / "input_digests.csv", [{"seed": s, "condition": n, "legacy_cycles": by["open", s]["input_digests"][f"legacy_cycles/{n}"],
                                               "fresh_observations": by["open", s]["input_digests"][f"fresh_observations/{n}"]} for s in seeds for n in inner])
        print("identical detections, losses and latencies for both policies in open loop:", same)
    write_json(out / "method.json", {"bootstrap": "percentile over seeds", "draws": a.draws, "bootstrap_seed": BOOT_SEED, "seeds": seeds, "sign_flip_test": "exact, two-sided",
                                     "collision_interval": "Garwood exact Poisson", "multiple_comparison_correction": None})
    print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
