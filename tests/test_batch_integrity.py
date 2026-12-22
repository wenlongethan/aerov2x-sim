"""An incomplete batch must never produce a report (no SUMO needed)."""
import copy
import hashlib
import json
import random

import pytest

from aerov2x.conflict import batch
from aerov2x.conflict.persistence import DEFAULT_POLICY
from aerov2x.runs import EXIT_INCOMPLETE
from conftest import fake_result


def records(plan, **kw):
    return [{"task": tk, "status": "ok", "attempts": [{"status": "ok", "elapsed_s": 0.0}], "result": fake_result(tk, **kw)} for tk in plan]


def spy_outputs(monkeypatch):
    n = {"write_outputs": 0, "plots": 0}
    monkeypatch.setattr(batch, "write_outputs", lambda *a: n.__setitem__("write_outputs", n["write_outputs"] + 1) or (a[3] / "summary.md").write_text("x"))
    monkeypatch.setattr(batch, "make_plots", lambda *a: n.__setitem__("plots", n["plots"] + 1))
    return n


def tree_hash(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob("*") if p.is_file()}


def test_default_rule_counts_new_observations_only():
    assert DEFAULT_POLICY == "fresh_observations"
    assert {p for tk in batch.build_plan(1, 60.0) for p in tk["policies"]} == {"fresh_observations"}


# ---- expected sets -------------------------------------------------------
@pytest.mark.parametrize("argv, n_open, n_closed, n_inner", [
    (dict(seeds=10, duration=600.0), 10, 50, 21),
    (dict(seeds=2, duration=300.0), 2, 10, 21),                                    # --quick
    (dict(seeds=2, duration=600.0, sweep=False), 2, 10, 5),
    (dict(seeds=3, duration=600.0, closed_loop=False), 3, 0, 21),
    (dict(seeds=10, duration=600.0, policies=("legacy_cycles", "fresh_observations")), 10, 100, 21)])
def test_plan(argv, n_open, n_closed, n_inner):
    plan = batch.build_plan(**argv)
    assert [t["mode"] for t in plan].count("open") == n_open
    assert [t["mode"] for t in plan].count("closed") == n_closed
    assert all(len(t["conditions"]) == n_inner for t in plan if t["mode"] == "open")
    assert batch.validate(plan, records(plan)) == []


# ---- the reported defect -------------------------------------------------
def test_one_failed_closed_loop_run_blocks_every_output(fake_sim, monkeypatch, tmp_path, capsys):
    n = spy_outputs(monkeypatch)
    old = tmp_path / "earlier"
    old.mkdir()
    (old / "summary.csv").write_text("historical")
    before = tree_hash(old)
    fake_sim.fail.add(("closed", 2, "Normal", DEFAULT_POLICY))
    rc = batch.main(["--seeds", "2", "--jobs", "1", "--no-sweep", "--out", str(tmp_path / "new")])
    assert rc != 0 and n == {"write_outputs": 0, "plots": 0}
    assert not (tmp_path / "new").exists() and tree_hash(old) == before
    d, = tmp_path.glob("new.INCOMPLETE-*")
    info = json.loads((d / "run_info.json").read_text())
    assert (info["expected_tasks"], info["ok_records"], info["complete"], info["exit_code"]) == (12, 11, False, rc)
    assert not (d / "summary.md").exists() and not (d / "summary.csv").exists()
    rec = [json.loads(x) for x in (d / "raw_records.jsonl").read_text().splitlines()]
    assert [len(r["attempts"]) for r in rec if r["status"] == "error"] == [batch.MAX_ATTEMPTS]
    assert "INCOMPLETE" in capsys.readouterr().out


def test_retry_that_succeeds_gives_one_result_and_keeps_the_attempts(monkeypatch):
    left = [1]

    def flaky(tk):
        if left:
            left.pop()
            raise OSError("first try fails")
        return fake_result(tk)
    monkeypatch.setattr(batch, "simulate", flaky)
    monkeypatch.setattr(batch.time, "sleep", lambda s: None)
    plan = batch.build_plan(1, 60.0, sweep=False)
    recs = batch.execute(plan, 1, progress=lambda s: None)
    assert [a["status"] for a in recs[0]["attempts"]] == ["error", "ok"]
    assert batch.validate(plan, recs) == []


# ---- each kind of damage -------------------------------------------------
def drop_sweep(r):
    del r["result"]["det"][DEFAULT_POLICY]["loss_90"]


PLAN = batch.build_plan(3, 60.0)
DAMAGE = {
    "missing seed": lambda R: [r for r in R if r["task"]["seed"] != 2],
    "missing single task": lambda R: R[:-1],
    "first open loop lacks a sweep condition": lambda R: drop_sweep(R[0]) or R,
    "later open loop lacks a sweep condition": lambda R: drop_sweep(R[2]) or R,
    "duplicate": lambda R: R + [copy.deepcopy(R[4])],
    "extra seed": lambda R: R + records(batch.build_plan(4, 60.0))[3:4],
    "empty": lambda R: [],
    "empty result": lambda R: R[3].update(result={}) or R,
    "error status": lambda R: R[3].update(status="error", result=None) or R,
    "short run": lambda R: R[3]["result"].update(steps=599) or R,
    "wrong denominator": lambda R: R[0]["result"]["det"][DEFAULT_POLICY]["Normal"].update(conflicts=3) or R,
    "lead list too short": lambda R: R[0]["result"]["det"][DEFAULT_POLICY]["Normal"]["lead_times"].pop() and R,
    "metric missing": lambda R: R[0]["result"]["det"][DEFAULT_POLICY]["Normal"].pop("false_alarms") and R,
    "NaN lead": lambda R: R[0]["result"]["det"][DEFAULT_POLICY]["Normal"].update(lead_times=[1.0, float("nan")]) or R,
    "other duration": lambda R: R[3].update(task=dict(R[3]["task"], duration=30.0)) or R,
}


@pytest.mark.parametrize("name", DAMAGE)
def test_damage_is_found_and_blocks_the_report(name, monkeypatch, tmp_path):
    recs = DAMAGE[name](records(PLAN))
    assert batch.validate(PLAN, recs)
    with pytest.raises(batch.IncompleteBatch):
        batch.aggregate(PLAN, recs)
    n = spy_outputs(monkeypatch)
    monkeypatch.setattr(batch, "execute", lambda *a: recs)
    assert batch.run_batch(PLAN, tmp_path / "r", 1, {}) == EXIT_INCOMPLETE
    assert n == {"write_outputs": 0, "plots": 0} and not (tmp_path / "r").exists()


def test_empty_plan_and_zero_exposure_are_rejected(tmp_path):
    assert batch.validate([], []) and batch.run_batch([], tmp_path / "r", 1, {}) != 0
    bad = batch.build_plan(1, 0.0)
    assert any("exposure" in p for p in batch.validate(bad, records(bad)))


def test_policies_with_different_inputs_are_rejected():
    plan = batch.build_plan(1, 60.0, policies=("legacy_cycles", "fresh_observations"))
    recs = records(plan)
    recs[0]["result"]["input_digests"]["fresh_observations/Normal"] = "other"
    assert any("same detections" in p for p in batch.validate(plan, recs))


# ---- valid batches -------------------------------------------------------
def test_order_of_completion_does_not_matter():
    recs = records(PLAN)
    a = batch.aggregate(PLAN, recs)
    random.Random(0).shuffle(recs)
    assert batch.aggregate(PLAN, recs) == a


def test_zero_conflicts_is_valid_and_ratios_are_undefined_not_zero():
    plan = batch.build_plan(2, 60.0, sweep=False)
    a = batch.aggregate(plan, records(plan, conflicts=0))[DEFAULT_POLICY]["Normal"]
    assert a["conflicts"] == 0 and a["miss_rate"] is None and a["lead_mean_s"] is None
    assert a["undefined"]["miss_rate"] == "no conflict in the batch"


@pytest.mark.parametrize("argv", [["--quick"], ["--seeds", "2", "--no-closed-loop"], ["--seeds", "2", "--no-sweep"],
                                  ["--seeds", "2", "--policies", "legacy_cycles", "fresh_observations"]])
def test_complete_batches_write_one_report(argv, fake_sim, tmp_path):
    out = tmp_path / "r"
    assert batch.main(argv + ["--jobs", "1", "--out", str(out)]) == 0
    assert (out / "summary.md").exists() and list(out.glob("figures/*/fig1_lead_time.png"))
    assert [p.name for p in tmp_path.iterdir()] == ["r"]
    before = tree_hash(out)
    assert batch.main(argv + ["--jobs", "1", "--out", str(out)]) != 0      # never overwrites
    assert tree_hash(out) == before


def test_failed_plot_leaves_no_official_report(fake_sim, monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "make_plots", lambda *a: 1 / 0)
    assert batch.main(["--seeds", "1", "--no-sweep", "--jobs", "1", "--out", str(tmp_path / "r")]) != 0
    assert not (tmp_path / "r").exists()
