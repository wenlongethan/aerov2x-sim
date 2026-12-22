"""Short runs with the real simulator through the public command lines."""
import csv
import json

import pytest

from aerov2x.conflict import batch, compare
from aerov2x.outage import experiment, verify

pytestmark = pytest.mark.sumo


def test_conflict_batch_end_to_end(tmp_path):
    out = tmp_path / "r"
    argv = ["--seeds", "2", "--duration", "60", "--no-sweep", "--jobs", "2", "--policies", "legacy_cycles", "fresh_observations", "--out", str(out)]
    assert batch.main(argv) == 0
    assert len(json.loads((out / "task_plan.json").read_text())) == 22 and json.loads((out / "run_info.json").read_text())["complete"]
    assert compare.main([str(out), "--draws", "50"]) == 0
    with open(out / "comparison" / "input_digests.csv", encoding="utf-8") as f:
        assert all(r["legacy_cycles"] == r["fresh_observations"] for r in csv.DictReader(f))


def test_outage_experiment_reproduces_the_hackathon_seed_and_can_be_rescored(tmp_path):
    out = tmp_path / "r"
    assert experiment.main(["--seeds", "1", "--out", str(out)]) == 0
    with open(out / "by_seed.csv", encoding="utf-8") as f:
        got = {r["policy"]: (int(r["seen_samples"]), int(r["target_samples"])) for r in csv.DictReader(f)}
    assert got == {"Camera online": (4857, 4857), "No backup": (0, 4857), "Patrol": (1231, 4857), "Hold 25 m": (2805, 4857), "Hold 55 m": (4666, 4857)}
    assert verify.verify(out) == ([], 5)
    (out / "tracks" / "patrol.csv").write_text("step,t_s,x_m,y_m,z_m,speed_mps\n")
    assert verify.main([str(out)]) == 1


def test_outage_without_time_for_recovery_is_refused(tmp_path):
    assert experiment.main(["--seeds", "1", "--starts", "60", "--out", str(tmp_path / "r")]) != 0
    assert not (tmp_path / "r").exists()
