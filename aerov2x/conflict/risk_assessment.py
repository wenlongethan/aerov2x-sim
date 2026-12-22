"""Conflict prediction and warning logic (plain Python + numpy).

For every (ego, object) pair on crossing paths we predict both trajectories
with a constant-acceleration model along the current heading (speed clipped
at 0, so a vehicle braking for a STOP line is predicted to stop), over a
horizon of `horizon_s`. Remote objects are first propagated over their
message age (latency compensation). A pair is a predicted conflict if the
minimum centre distance falls below `warn_dist_m`; the time of that minimum
is the predicted time-to-conflict (TTC).

Rule-aware prior (optional `yield_lines`): a minor-road vehicle that is still
before its yield/stop line and is either standing or visibly braking is
predicted to stop at the line. A vehicle that keeps its speed towards the
line (a potential violator) is extrapolated into the junction. A vehicle that
has slowed down below `yield_presume_speed` and is not accelerating is also
presumed to yield (intent inference).

No simulator dependency: works with VehicleState from SUMO or CARLA.
"""
import math
from dataclasses import dataclass, replace
from typing import List, Sequence, Tuple

import numpy as np

from aerov2x.common import VehicleState, angle_diff_deg
from aerov2x.config import RiskConfig


@dataclass
class ConflictWarning:
    ego: str
    other: str
    ttc: float          # predicted time until closest approach (s)
    min_dist: float     # predicted closest centre distance (m)


def _travel(speed, accel, tau):
    """Distance travelled after tau seconds with constant accel, speed >= 0.
    speed, accel: (P,1); tau: (P,T) -> (P,T)."""
    a = accel
    braking = a < -1e-6
    t_stop = np.where(braking, speed / np.where(braking, -a, 1.0), np.inf)
    tt = np.minimum(tau, t_stop)
    s = speed * tt + 0.5 * a * tt * tt
    return np.maximum(s, 0.0)


def predict_xy(states: Sequence[VehicleState], t_now: float, taus: np.ndarray):
    """Positions of each state at times t_now + taus. Returns (P,T,2)."""
    x = np.array([[s.x] for s in states])
    y = np.array([[s.y] for s in states])
    h = np.array([[s.heading] for s in states])
    v = np.array([[s.speed] for s in states])
    a = np.array([[s.accel] for s in states])
    age = np.array([[max(0.0, t_now - s.t)] for s in states])
    tau = taus[None, :] + age
    d = _travel(v, a, tau)
    return np.stack([x + np.cos(h) * d, y + np.sin(h) * d], axis=-1)


class RiskAssessor:
    def __init__(self, cfg: RiskConfig, yield_lines: Sequence[Tuple[float, float, float]] = ()):
        self.cfg = cfg
        self.taus = np.arange(0.0, cfg.horizon_s + 1e-9, cfg.dt_s)
        self.yield_lines = [(x, y, math.radians(h)) for x, y, h in yield_lines]

    def apply_rules(self, s: VehicleState) -> VehicleState:
        for lx, ly, lh in self.yield_lines:
            if angle_diff_deg(s.heading, lh) > 20.0:
                continue
            # distance from the front bumper to the line along the travel direction
            d = (lx - s.x) * math.cos(lh) + (ly - s.y) * math.sin(lh) - s.length / 2
            if d < -0.5 or d > 80.0:
                continue
            if s.speed < 0.5 and s.accel < 0.5:
                return replace(s, speed=0.0, accel=0.0)          # waiting at the line
            slow_yielding = s.speed < self.cfg.yield_presume_speed and s.accel < 0.5
            if s.accel <= self.cfg.brake_thresh_mps2 or slow_yielding:
                a_req = s.speed ** 2 / (2 * max(d, 0.5))
                if a_req <= 6.0:
                    return replace(s, accel=-max(a_req, 0.1))    # will stop at the line
        return s

    def is_crossing(self, a: VehicleState, b: VehicleState) -> bool:
        d = angle_diff_deg(a.heading, b.heading)
        return self.cfg.min_cross_deg <= d <= self.cfg.max_cross_deg

    def assess(self, t: float, pairs: List[Tuple[VehicleState, VehicleState]]) -> List[ConflictWarning]:
        """pairs: (ego_state at t, object state measured at obj.t <= t)."""
        if not pairs:
            return []
        egos = [self.apply_rules(p[0]) for p in pairs]
        objs = [self.apply_rules(p[1]) for p in pairs]
        pe = predict_xy(egos, t, self.taus)
        po = predict_xy(objs, t, self.taus)
        dist = np.linalg.norm(pe - po, axis=-1)          # (P,T)
        k = np.argmin(dist, axis=1)
        dmin = dist[np.arange(len(pairs)), k]
        out = []
        for i in np.nonzero(dmin < self.cfg.warn_dist_m)[0]:
            out.append(ConflictWarning(egos[i].vid, objs[i].vid, float(self.taus[k[i]]), float(dmin[i])))
        return out
