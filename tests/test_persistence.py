"""What counts as a confirmation? (no SUMO needed)"""
import copy

import pytest

from aerov2x import config as C
from aerov2x.conflict.persistence import FreshObservations, LegacyCycles, Observation
from aerov2x.conflict.pipeline import SkyGuardPipeline

K = ("ego", "x")


class W:                       # stands for a predicted conflict of ego with x
    ego, other = K


def feed(f, seq, present=frozenset(K)):
    """seq of (measurement time or None if the object is not tracked, source, predicted?). Returns the counts."""
    out = []
    for i, (tm, src, risk) in enumerate(seq):
        obs = {} if tm is None else {K: Observation(tm, src)}
        warned = f.update(i * 0.1, [W] if risk and tm is not None else [], obs, set(present))
        out.append((f.count.get(K, 0), bool(warned)))
    return out


def counts(seq, n=3, **kw):
    return [c for c, _ in feed(FreshObservations(n), seq, **kw)]


def test_cached_object_does_not_confirm_itself():
    seq = [(0.0, "uav", True)] * 4
    assert counts(seq) == [1, 1, 1, 1]
    assert feed(LegacyCycles(3), seq)[-1] == (4, True)      # the historical behaviour, kept on purpose


def test_new_measurements_count_and_the_count_is_capped():
    assert feed(FreshObservations(3), [(i / 10, "uav", True) for i in range(5)]) == [(1, False), (2, False), (3, True), (3, True), (3, True)]


def test_same_frame_from_two_sources_counts_once():
    assert counts([(0.1, "uav", True), (0.1, "onboard", True), (0.2, "onboard", True)]) == [1, 1, 2]


def test_source_switch_back_to_older_uav_data_holds():
    assert counts([(0.5, "onboard", True), (0.4, "uav", True), (0.6, "uav", True)]) == [1, 1, 2]


def test_older_and_duplicate_packets_hold():
    assert counts([(0.3, "uav", True), (0.2, "uav", True), (0.3, "uav", True), (0.4, "uav", True)]) == [1, 1, 1, 2]


def test_active_warning_is_held_without_new_data():
    f = feed(FreshObservations(2), [(0.0, "uav", True), (0.1, "uav", True), (0.1, "uav", True)])
    assert f[-1] == (2, True)


def test_risk_interruption_resets_and_cached_data_cannot_restart():
    assert counts([(0.0, "uav", True), (0.1, "uav", True), (0.1, "uav", False), (0.1, "uav", True), (0.2, "uav", True)]) == [1, 2, 0, 0, 1]


def test_timeout_resets_and_a_late_old_packet_does_not_count():
    assert counts([(0.3, "uav", True), (0.4, "uav", True), (None, "", False), (0.35, "uav", True), (0.9, "uav", True)]) == [1, 2, 0, 0, 1]


def test_departed_target_resets_and_reused_id_starts_from_one():
    f = FreshObservations(3)
    f.update(0.0, [W], {K: Observation(0.0, "uav")}, {"ego", "x"})
    assert f.count[K] == 1
    f.update(0.1, [W], {K: Observation(0.0, "uav")}, {"ego"})           # x left, its cached object is still in the table
    assert K not in f.count and K not in f.last_used
    f.update(5.0, [W], {K: Observation(5.0, "uav")}, {"ego", "x"})
    assert f.count[K] == 1


def test_directions_are_independent():
    class V:
        ego, other = "x", "ego"
    f = FreshObservations(2)
    f.update(0, [W, V], {K: Observation(0.0, "uav"), ("x", "ego"): Observation(0.0, "uav")}, {"ego", "x"})
    f.update(1, [W, V], {K: Observation(0.0, "uav"), ("x", "ego"): Observation(0.1, "uav")}, {"ego", "x"})
    assert f.count == {K: 1, ("x", "ego"): 2}


# ---- three-link test through the whole pipeline --------------------------
def three_link(policy, mode, car):
    """A from (-40, 0) east, B from (0, -40) north, 10 m/s, no on-board view. Returns first warning of A, B's measurement times."""
    rows = []
    p = SkyGuardPipeline(C.CONDITION_BY_NAME["normal"], 1, policy=policy, trace=rows.append)
    send, n = p.channel.broadcast, [0]

    def broadcast(t, objs, receivers):
        n[0] += 1
        ok = mode == "all" or (mode == "first" and n[0] == 1)
        p.channel.cfg = copy.copy(p.channel.cfg)
        p.channel.cfg.loss = 0.0 if ok else 1.1
        send(t, objs, receivers)
    p.channel.broadcast = broadcast
    first = None
    for i in range(7):
        t = round(i * 0.1, 3)
        st = {"A": car("A", -40 + 10 * t, 0, 0, t=t), "B": car("B", 0, -40 + 10 * t, 90, t=t)}
        if any(w.ego == "A" for w in p.step(t, st, {})) and first is None:
            first = t
    used = sorted({r["t_meas"] for r in rows if r["ego"] == "A" and (first is None or r["t"] <= first)})
    return first, len(used), rows


@pytest.mark.parametrize("policy, mode, first, n_used", [
    ("legacy_cycles", "none", None, 0), ("legacy_cycles", "first", 0.5, 1), ("legacy_cycles", "all", 0.5, 5),
    ("fresh_observations", "none", None, 0), ("fresh_observations", "first", None, 1), ("fresh_observations", "all", 0.5, 5)])
def test_three_links(policy, mode, first, n_used, car):
    assert three_link(policy, mode, car)[:2] == (first, n_used)


def test_policy_does_not_change_the_random_inputs(car):
    d = []
    for policy in ("legacy_cycles", "fresh_observations"):
        p = SkyGuardPipeline(C.CONDITION_BY_NAME["poor"], 3, policy=policy)
        for i in range(30):
            t = i * 0.1
            p.step(t, {"A": car("A", -40 + t, 0, 0, t=t), "B": car("B", 0, -40 + t, 90, t=t)}, {})
        d.append(p.input_digest())
    assert d[0] == d[1]


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError):
        SkyGuardPipeline(C.CONDITIONS[0], 1, policy="typo")
