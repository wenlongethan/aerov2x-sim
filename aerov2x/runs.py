"""Shared run bookkeeping: complete results or a clearly marked INCOMPLETE directory, never something in between."""
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import uuid
from pathlib import Path

EXIT_INCOMPLETE = 2


class IncompleteBatch(Exception):
    """The batch cannot support a report. `problems` lists every reason."""

    def __init__(self, problems):
        problems = list(problems)
        super().__init__("; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))
        self.problems = problems


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, allow_nan=False)


def source_hashes():
    root = Path(__file__).resolve().parent
    return {p.relative_to(root.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def environment():
    from importlib import metadata as md
    vers = {}
    for n in ("eclipse-sumo", "sumo-data", "traci", "sumolib", "numpy", "matplotlib"):
        try:
            vers[n] = md.version(n)
        except md.PackageNotFoundError:
            vers[n] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": vers}


def guarded_run(out, body, args, **info):
    """Call body(work dir, meta) and publish the directory as `out` only if it returns normally.

    On any problem the directory is renamed to <out>.INCOMPLETE-<run id> and the
    exit code is EXIT_INCOMPLETE. An existing `out` is refused.
    """
    out = Path(out).resolve()
    if out.exists():
        print(f"ERROR: {out} exists. Choose another --out; finished results are never overwritten.")
        return EXIT_INCOMPLETE
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    work = out.with_name(f"{out.name}.partial-{run_id}")
    work.mkdir(parents=True)
    meta = {"run_id": run_id, "argv": sys.argv, "cwd": os.getcwd(), "args": args, **info,
            "environment": environment(), "source_sha256": source_hashes()}
    write_json(work / "run_info.json", meta)
    t0, problems = time.time(), []
    try:
        body(work, meta)
    except IncompleteBatch as e:
        problems = e.problems
    except Exception:
        problems = ["run failed: " + traceback.format_exc()]
    meta.update(elapsed_s=round(time.time() - t0, 1), complete=not problems, problems=problems, exit_code=EXIT_INCOMPLETE if problems else 0)
    write_json(work / "run_info.json", meta)
    if problems:
        dest = out.with_name(f"{out.name}.INCOMPLETE-{run_id}")
        os.replace(work, dest)
        print(f"INCOMPLETE batch, no report written. {len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        print("Diagnostics:", dest)
        return EXIT_INCOMPLETE
    write_json(work / "sha256.json", {p.relative_to(work).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(work.rglob("*")) if p.is_file()})
    os.replace(work, out)
    print((out / "summary.md").read_text(encoding="utf-8"))
    print("Results:", out)
    return 0
