"""Line-of-sight model: axis-aligned building footprints block sensor rays.

Plain Python + numpy, no SUMO dependency. The same model is applied to the
baseline and to every UAV condition, so the comparison is fair.
"""
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from aerov2x.common import VehicleState, angle_diff_deg

Rect = Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax


class OcclusionMap:
    def __init__(self, buildings: Sequence[Rect]):
        self.rects = np.asarray(buildings, dtype=float).reshape(-1, 4)

    def blocked(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Vectorised segment-vs-rectangle test (slab method).

        p0, p1: arrays of shape (N, 2). Returns bool array (N,) that is True
        if the segment p0->p1 intersects any building.
        """
        p0 = np.atleast_2d(p0)
        p1 = np.atleast_2d(p1)
        if len(p0) == 0 or len(self.rects) == 0:
            return np.zeros(len(p0), dtype=bool)
        d = (p1 - p0)[:, None, :]                     # (N,1,2)
        o = p0[:, None, :]
        lo = self.rects[None, :, :2]                  # (1,R,2)
        hi = self.rects[None, :, 2:]
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / d
            t1 = (lo - o) * inv
            t2 = (hi - o) * inv
        tmin = np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2))
        tmax = np.where(np.isnan(t1), np.inf, np.maximum(t1, t2))
        # parallel to slab and outside it -> never inside
        par_out = (d == 0) & ((o < lo) | (o > hi))
        tmin = np.where(par_out, np.inf, tmin)
        t_enter = np.max(tmin, axis=2)
        t_exit = np.min(tmax, axis=2)
        hit = (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter <= 1.0)
        return hit.any(axis=1)


class OnboardSensor:
    """360-degree on-board sensing with limited range and building occlusion."""

    def __init__(self, occ: OcclusionMap, range_m: float = 100.0,
                 min_cross_deg: float = 30.0, max_cross_deg: float = 150.0):
        self.occ = occ
        self.range_m = range_m
        self.min_cross = min_cross_deg
        self.max_cross = max_cross_deg

    def visible(self, states: Dict[str, VehicleState]) -> Dict[str, Set[str]]:
        """ego id -> set of ids it can see (only crossing-path vehicles are
        evaluated, since only those matter for intersection conflicts)."""
        ids = list(states)
        out: Dict[str, Set[str]] = {i: set() for i in ids}
        pairs: List[Tuple[str, str]] = []
        for a_i, a in enumerate(ids):
            sa = states[a]
            for b in ids[a_i + 1:]:
                sb = states[b]
                if (sa.x - sb.x) ** 2 + (sa.y - sb.y) ** 2 > self.range_m ** 2:
                    continue
                ad = angle_diff_deg(sa.heading, sb.heading)
                if not (self.min_cross <= ad <= self.max_cross):
                    continue
                pairs.append((a, b))
        if not pairs:
            return out
        p0 = np.array([[states[a].x, states[a].y] for a, _ in pairs])
        p1 = np.array([[states[b].x, states[b].y] for _, b in pairs])
        blk = self.occ.blocked(p0, p1)
        for (a, b), bl in zip(pairs, blk):
            if not bl:
                out[a].add(b)
                out[b].add(a)
        return out
