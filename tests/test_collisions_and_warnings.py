"""Collision geometry, counting rules and warning windows (no SUMO needed)."""
import pytest

from aerov2x.config import EvalConfig
from aerov2x.conflict.collisions import CollisionMonitor
from aerov2x.conflict.evaluation import (GroundTruthTracker, PairRecord, WarningLog, detection_metrics, first_in_window,
                                         obb_overlap, safety_metrics, warning_table)


def observe(frames):
    m, g = CollisionMonitor(), GroundTruthTracker(EvalConfig())
    for i, f in enumerate(frames):
        st = {s.vid: s for s in f}
        m.update(i * 0.1, st)
        g.update(i * 0.1, st)
    return m, safety_metrics(g)["collisions"]


# name: (second car x, y, heading), overlap?, direction, counted by the historical crossing metric?
CASES = {
    "same direction, centres 3 m apart": ((3, 0, 0), True, "same_direction", 0),
    "rear-end, 4.4 m apart": ((4.4, 0, 0), True, "same_direction", 0),
    "bumper gap of 0.1 m": ((4.6, 0, 0), False, None, 0),
    "head-on": ((4, 0.5, 180), True, "opposing", 0),
    "crossing": ((1, 1, 90), True, "crossing", 1),
    "neighbouring lane": ((0, 3.2, 180), False, None, 0),
    "heading difference 29.9": ((2, 0, 29.9), True, "same_direction", 0),
    "heading difference 30.1": ((2, 0, 30.1), True, "crossing", 1),
    "heading difference 149.9": ((2, 0, 149.9), True, "crossing", 1),
    "heading difference 150.1": ((2, 0, 150.1), True, "opposing", 0),
}


@pytest.mark.parametrize("name", CASES)
def test_geometry(name, car):
    (x, y, h), hit, direction, historical = CASES[name]
    a, b = car("a", 0, 0), car("b", x, y, h)
    m, old = observe([[a, b]])
    assert obb_overlap(a, b) is hit and len(m.events) == hit and old == historical
    if hit:
        assert m.events[0].direction == direction


def test_long_overlap_is_one_event_and_a_later_one_is_new(car):
    hit, apart = [car("b", 0, 0), car("a", 3, 0)], [car("a", 0, 0), car("b", 30, 0)]
    m, _ = observe([hit] * 5 + [apart] * 5 + [hit] * 2 + [apart] * 15 + [hit])
    assert [(e.frames, e.a, e.b) for e in m.events] == [(7, "a", "b"), (1, "a", "b")]     # 0.6 s gap merged, 1.6 s gap not
    assert m.summary()["pairs"] == 1


def test_scope_covers_the_whole_network_and_marks_the_historical_one(car):
    m, old = observe([[car("a", 150, 0), car("b", 151, 1, 90, distracted=True)]])
    assert len(m.events) == 1 and not m.events[0].within_60m and m.events[0].involves_violator and old == 0


# ---- warning windows -----------------------------------------------------
class W:
    def __init__(self, ego, other):
        self.ego, self.other = ego, other


TC = 20.0


def table(warnings, dmin=2.0, conflict=True):
    g, log, cfg = GroundTruthTracker(EvalConfig()), WarningLog(), EvalConfig()
    g.pairs["car", "viol"] = PairRecord(dmin=dmin, t_min=TC, t_collision=TC if conflict else None)
    for t, ego in warnings:
        log.add(t, [W(ego, "viol" if ego == "car" else "car")])
    return warning_table(g, log, cfg, {"viol"}), detection_metrics(g, log, cfg, 3600.0)


def test_window_is_closed_at_the_start_and_open_at_the_conflict():
    assert first_in_window([4.999, 5.0, 19.9], TC, 15.0) == 5.0
    assert first_in_window([20.0, 21.0], TC, 15.0) is None


@pytest.mark.parametrize("warnings, outcome, either, actionable, detected", [
    ([(15.0, "car"), (14.0, "viol")], "detected", 6.0, 5.0, 1),
    ([(15.0, "viol")], "detected", 5.0, None, 1),                       # only the violator is warned: nobody can react
    ([(19.9, "car")], "detected", pytest.approx(0.1), pytest.approx(0.1), 1),
    ([(20.0, "car")], "missed_warned_after_conflict", None, None, 0),
    ([(4.9, "car")], "missed_warned_outside_window", None, None, 0),
    ([], "missed_no_warning", None, None, 0)])
def test_outcomes(warnings, outcome, either, actionable, detected):
    (row,), m = table(warnings)
    assert (row["outcome"], row["lead_either_s"], row["lead_actionable_s"], m["detected"]) == (outcome, either, actionable, detected)


def test_historical_precision_skips_conflict_pairs_warned_too_late():
    _, m = table([(20.5, "car")])
    assert m["missed"] == 1 and m["false_alarms"] == 0 and m["warned_pairs"] == 1


@pytest.mark.parametrize("dmin, outcome, nuisance", [(7.0, "false_alarm", 0), (12.0, "false_alarm_over_10m", 1)])
def test_false_alarms(dmin, outcome, nuisance):
    (row,), m = table([(15.0, "car")], dmin=dmin, conflict=False)
    assert row["outcome"] == outcome and m["false_alarms"] == 1 and m["nuisance_alarms"] == nuisance
