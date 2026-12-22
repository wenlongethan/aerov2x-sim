"""V2: damaged tracks must be refused, good ones scored exactly (no SUMO needed)."""
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from aerov2x.common import VehicleState
from aerov2x.outage import scoring
from aerov2x.outage.config import POLICIES, OutageConfig
from aerov2x.outage.validation import check_scores, check_track, timeline
from aerov2x.runs import IncompleteBatch

CFG = OutageConfig(fail_s=2.0, outage_s=20.0, end_s=40.0)


def track(cfg=CFG, arrive=6.0, stop=7.0, leave=None, z=55.0, stop_x=200.0, resume=True):
    """Idealised hold flight."""
    leave = cfg.repair_s if leave is None else leave
    out = []
    for i in range(1, cfg.steps + 1):
        t = cfg.time(i)
        if t < arrive:
            x, v = 100 + 99.5 * t / arrive, 10.0
        elif t < stop:
            x, v = stop_x - 0.5, 2.0
        elif t <= leave or not resume:
            x, v = stop_x, 0.0
        else:
            x, v = stop_x + 5 * (t - leave), 5.0
        out.append((i, t, x, 0.0, z, v))
    return out


def ground(cfg=CFG, cars=2):
    return [(i, cfg.time(i), {f"c{k}": VehicleState(f"c{k}", 195.0 + 5 * k, 2.0, 0.0, 0.0, t=cfg.time(i)) for k in range(cars)})
            for i in range(1, cfg.steps + 1)]


def score(tr, gr, policy=4, cfg=CFG):
    return scoring.assess("test", 1, tr, gr, policy, cfg)[0]


def test_good_run_is_scored():
    r = score(track(), ground())
    assert r["target_samples"] == 2 * 100 and 0 < r["seen_samples"] < 200
    assert score(track(), ground(), 0)["coverage_pct"] == 100 and score(track(), ground(), 1)["coverage_pct"] == 0


def shifted(rows, k):
    return [(i, CFG.time(i + k), *r[2:]) for i, r in enumerate(rows, 1)]


GOOD_T, GOOD_G = track(), ground()
DAMAGE = {
    "short track": (GOOD_T[:-1], GOOD_G, "expected 200"),
    "short ground": (GOOD_T, GOOD_G[:-1], "expected 200"),
    "both short": (GOOD_T[:150], GOOD_G[:150], "expected 200"),
    "same length, shifted by one step": (shifted(GOOD_T, 1), GOOD_G, "has time"),
    "repeated step": (GOOD_T[:50] + [GOOD_T[49]] + GOOD_T[51:], GOOD_G, "missing, repeated or shifted"),
    "missing step in ground": (GOOD_T, GOOD_G[:60] + GOOD_G[61:] + [GOOD_G[-1]], "missing, repeated or shifted"),
    "NaN position": (GOOD_T[:9] + [(10, 2.0, float("nan"), 0.0, 55.0, 1.0)] + GOOD_T[10:], GOOD_G, "non-finite"),
    "no vehicle in the area": (GOOD_T, ground(cars=0), "coverage is undefined"),
    "never reaches B": (track(stop_x=150.0, arrive=50.0), GOOD_G, "never reaches B"),
    "arrives but does not stop": (track(stop=50.0), GOOD_G, "never stops"),
    "stops late": (track(stop=15.0), GOOD_G, "after arrival"),
    "stops beside the target": (track(stop_x=200.6), GOOD_G, "away from"),
    "wrong altitude": (track(z=25.0), GOOD_G, "away from"),
    "leaves early": (track(leave=15.0), GOOD_G, "before the repair"),
    "does not leave": (track(resume=False), GOOD_G, "does not resume"),
}


@pytest.mark.parametrize("name", DAMAGE)
def test_damaged_input_is_refused(name):
    tr, gr, why = DAMAGE[name]
    with pytest.raises(IncompleteBatch) as e:
        score(tr, gr)
    assert why in " ".join(e.value.problems)


def test_checks_survive_python_O():
    code = ("import sys; sys.path[:0] = [%r, %r]\nfrom test_outage import *\ntry: score(GOOD_T[:-1], GOOD_G)\nexcept IncompleteBatch: sys.exit(7)"
            % (str(Path(__file__).parents[1]), str(Path(__file__).parent)))
    assert subprocess.run([sys.executable, "-O", "-c", code]).returncode == 7


def test_ground_time_stamps_are_checked():
    g = ground()
    g[20][2]["c0"].t += 0.2
    with pytest.raises(IncompleteBatch):
        score(track(), g)


@pytest.mark.parametrize("cfg, ok", [
    (OutageConfig(), True), (OutageConfig(fail_s=66.0, end_s=210.0), True),
    (OutageConfig(fail_s=60.0), False),                     # repair at 180 s, nothing left to see the drone leave
    (OutageConfig(fail_s=12.1), False),                     # not a whole step
    (OutageConfig(fail_s=0.0), False), (OutageConfig(outage_s=0.0), False)])
def test_configuration(cfg, ok):
    assert (cfg.problems() == []) is ok


def test_timeline():
    t = timeline(track(), 4, CFG)
    assert (t["arrival_s"], t["stopped_s"], t["last_stopped_s"], t["moving_again_s"]) == (6.0, 7.0, 22.0, 22.2)
    assert check_track("x", track(), 4, CFG) == []


def test_overflight_just_after_the_failure_is_not_the_arrival():
    """The drone is too close to B to brake, flies a loop and holds on the next pass (seen at failure 24 s)."""
    tr = [(i, t, 200.0 + 0.5 * (i - 11), 0.0, 55.0, 10.0) if i < 20 else (i, t, 100.0, 0.0, 55.0, 10.0) if i < 35 else r
          for r in track(arrive=7.0, stop=8.0) for i, t in [r[:2]]]
    tl = timeline(tr, 4, CFG)
    assert (tl["first_overflight_s"], tl["arrival_s"], tl["stopped_s"]) == (2.0, 7.0, 8.0) and check_track("x", tr, 4, CFG) == []


def test_patrol_must_pass_b_and_keep_moving():
    p = [(i, CFG.time(i), 150 + i, 0.0, 40.0, 10.0) for i in range(1, CFG.steps + 1)]
    assert check_track("p", p, 2, CFG) == []
    assert "stops" in check_track("p", track(), 2, CFG)[0]


def test_storage_is_lossless(tmp_path):
    g = ground()
    g[5] = (6, CFG.time(6), {})                             # an empty frame must survive
    g[7][2]["c0"].x = 0.1 + 0.2
    scoring.save_ground(tmp_path / "g.csv.gz", g)
    scoring.save_track(tmp_path / "t.csv", track())
    assert scoring.load_ground(tmp_path / "g.csv.gz") == g and scoring.load_track(tmp_path / "t.csv") == track()


def test_score_table_checks():
    cov = {"Camera online": 10, "No backup": 0, "Patrol": 3, "Hold 25 m": 6, "Hold 55 m": 9}
    rows = [{"fail_s": 12.0, "seed": s, "policy": p, "seen_samples": cov[p], "target_samples": 10, "coverage_pct": 10.0 * cov[p]} for s in (1, 2) for p in POLICIES]
    assert check_scores(rows, [12.0], [1, 2]) == []
    assert check_scores(rows[:-1], [12.0], [1, 2]) and check_scores(rows + rows[:1], [12.0], [1, 2]) and check_scores(rows, [12.0], [1])
    assert check_scores([dict(rows[0], coverage_pct=99.0)] + rows[1:], [12.0], [1, 2])
    assert check_scores([dict(rows[0], target_samples=11, coverage_pct=1000 / 11)] + rows[1:], [12.0], [1, 2])


def test_config_is_immutable_and_recorded():
    assert replace(CFG, fail_s=4.0).to_dict()["repair_s"] == 24.0
