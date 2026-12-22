import math

import pytest

from aerov2x.common import VehicleState
from aerov2x.conflict import batch


@pytest.fixture
def car():
    def make(vid, x, y, heading_deg=0.0, speed=10.0, t=0.0, **kw):
        return VehicleState(vid, x, y, math.radians(heading_deg), speed, t=t, **kw)
    return make


def fake_result(tk, conflicts=2):
    """A complete, internally consistent payload without running SUMO."""
    det = {"conflicts": conflicts, "collisions_ref": 0, "detected": conflicts, "missed": 0,
           "miss_rate": 0.0 if conflicts else None, "timely_rate": 1.0 if conflicts else None,
           "lead_times": [4.0 + i for i in range(conflicts)], "mean_lead_s": None, "false_alarms": 1,
           "false_alarms_per_h": 1.0, "nuisance_alarms": 0, "nuisance_per_h": 0.0, "precision": None,
           "warned_pairs": conflicts + 1}
    steps = round(tk["duration"] / 0.1)
    return {"steps": steps, "end_time": tk["duration"],
            "det": {p: {n: dict(det, lead_times=list(det["lead_times"])) for n in tk["conditions"]} for p in tk["policies"]},
            "tables": {p: {n: [] for n in tk["conditions"]} for p in tk["policies"]},
            "crossing": {"collisions": 0, "near_misses": conflicts, "conflicts": conflicts},
            "all_direction": {"events": 0, "pairs": 0, "same_direction": 0, "crossing": 0, "opposing": 0, "involving_violator": 0},
            "collision_events": [], "brake_events": [], "n_violators": 1,
            "input_digests": {f"{p}/{n}": n for p in tk["policies"] for n in tk["conditions"]}, "state_crc": [0] * steps}


@pytest.fixture
def fake_sim(monkeypatch):
    """Replace the simulator. Returns the list of simulated task keys; `fail` holds keys that must raise."""
    calls, fail = [], set()

    def simulate(tk):
        calls.append(batch.task_key(tk))
        if batch.task_key(tk) in fail:
            raise RuntimeError("injected failure")
        return fake_result(tk)
    monkeypatch.setattr(batch, "simulate", simulate)
    monkeypatch.setattr(batch.time, "sleep", lambda s: None)
    simulate.calls, simulate.fail = calls, fail
    return simulate
