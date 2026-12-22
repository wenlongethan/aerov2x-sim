"""Re-score a finished result directory from its stored tracks and traffic. No SUMO needed.

    python -m aerov2x.outage.verify <result directory>

Checks file hashes, then recomputes every score, the summary and the timeline and
compares them with the stored tables. This shows that the directory is complete
and self-consistent. It does not show that the simulation model is right.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

from aerov2x.outage import scoring
from aerov2x.outage.config import HOLD_ALTITUDE, POLICIES, OutageConfig
from aerov2x.outage.experiment import summarise
from aerov2x.outage.validation import check_scores, timeline
from aerov2x.runs import IncompleteBatch


def same(stored, value):
    if value is None:
        return stored == ""
    return stored == value if isinstance(value, str) else abs(float(stored) - value) <= 1e-9


def compare(name, stored, computed):
    if len(stored) != len(computed):
        return [f"{name}: {len(stored)} rows stored, {len(computed)} computed"]
    return [f"{name} row {i}: {k} is {a[k]!r}, recomputed {v!r}" for i, (a, b) in enumerate(zip(stored, computed), 1) for k, v in b.items() if not same(a[k], v)]


def verify(d):
    if not (d / "sha256.json").exists():
        return [f"{d}: not a finished result directory"], 0
    problems = []
    for rel, h in json.loads((d / "sha256.json").read_text(encoding="utf-8")).items():
        p = d / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            problems.append(f"{rel}: missing or changed since the run")
    c = json.loads((d / "config.json").read_text(encoding="utf-8"))
    keys = ("fail_s", "outage_s", "end_s", "dt_s", "b_x", "roi_m", "report_ttl_s", "min_recovery_s")
    cfgs = [OutageConfig(**{k: x[k] for k in keys}) for x in c["configs"]]
    ground = {s: scoring.load_ground(d / "ground" / f"seed_{s:02d}.csv.gz") for s in c["seeds"]}
    patrol = scoring.load_track(d / "tracks" / "patrol.csv")
    rows, times = [], []
    for cfg in cfgs:
        tracks = {k: scoring.load_track(d / "tracks" / f"hold{int(z)}_fail{cfg.fail_s:g}.csv") for k, z in HOLD_ALTITUDE.items()} | {2: patrol}
        times += [{"fail_s": cfg.fail_s, "repair_s": cfg.repair_s, "policy": POLICIES[k], **timeline(tracks[k], k, cfg)} for k in (2, 3, 4)]
        for s in c["seeds"]:
            for k in range(len(POLICIES)):
                try:
                    rows.append(scoring.assess(f"failure {cfg.fail_s:g} s, seed {s}, {POLICIES[k]}", s, tracks.get(k, patrol), ground[s], k, cfg)[0])
                except IncompleteBatch as e:
                    problems += e.problems

    def stored(name):
        with open(d / name, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    starts = [x.fail_s for x in cfgs]
    problems += check_scores(rows, starts, c["seeds"])
    if not problems:
        problems += compare("by_seed.csv", stored("by_seed.csv"), rows) + compare("timeline.csv", stored("timeline.csv"), times)
        problems += compare("summary.csv", stored("summary.csv"), summarise(rows, starts))
    return problems, len(rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    problems, n = verify(Path(argv[0]))
    for p in problems:
        print("PROBLEM:", p)
    print(f"{'FAILED' if problems else 'PASS'}: {n} scores recomputed from stored tracks and traffic, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
