"""All-direction collision monitor, independent of the crossing-only metric.

The hackathon metric in evaluation.py looks only at pairs whose headings differ
by 30 to 150 degrees and only within 60 m of the junction. It cannot see a
rear-end or head-on collision. This monitor tests every pair of vehicles in the
whole network, whatever their headings.

Counting rules
  * A pair is undirected: (a, b) and (b, a) are the same pair.
  * An event is one contiguous overlap of the two oriented rectangles at the
    simulation step (0.1 s). Overlap frames that are at most `merge_gap_s` apart
    belong to one event; a later overlap of the same pair is a new event.
  * Direction class at the first overlap frame, from the heading difference d:
    same_direction d < 30, crossing 30 <= d <= 150, opposing d > 150 degrees.
Touching without overlap is not a collision. Contacts shorter than one step can
be missed. Vehicle shape is the 4.5 m x 1.8 m rectangle used everywhere else.
"""
import math
from dataclasses import asdict, dataclass
from typing import Dict, List

from aerov2x.common import VehicleState, angle_diff_deg
from aerov2x.conflict.evaluation import Pair, obb_overlap, pair_key


def direction_class(heading_diff_deg: float) -> str:
    if heading_diff_deg < 30.0:
        return "same_direction"
    return "crossing" if heading_diff_deg <= 150.0 else "opposing"


@dataclass
class CollisionEvent:
    a: str
    b: str
    t_start: float
    t_end: float
    frames: int
    heading_diff_deg: float
    direction: str
    x: float
    y: float
    within_60m: bool            # both centres inside the scope of the historical metric
    involves_violator: bool


class CollisionMonitor:
    def __init__(self, merge_gap_s: float = 1.0):
        self.merge_gap_s = merge_gap_s
        self.events: List[CollisionEvent] = []
        self._open: Dict[Pair, CollisionEvent] = {}

    def update(self, t: float, states: Dict[str, VehicleState]) -> None:
        order = sorted(states.values(), key=lambda s: s.x)
        reach = max((math.hypot(s.length, s.width) for s in order), default=0.0)
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                if b.x - a.x > reach:
                    break
                if abs(a.y - b.y) > reach or not obb_overlap(a, b):
                    continue
                k = pair_key(a.vid, b.vid)
                ev = self._open.get(k)
                if ev is not None and t - ev.t_end <= self.merge_gap_s + 1e-9:
                    ev.t_end = t
                    ev.frames += 1
                    continue
                d = angle_diff_deg(a.heading, b.heading)
                ev = CollisionEvent(k[0], k[1], t, t, 1, d, direction_class(d), (a.x + b.x) / 2, (a.y + b.y) / 2,
                                    max(math.hypot(a.x, a.y), math.hypot(b.x, b.y)) < 60.0,
                                    a.distracted or b.distracted)
                self._open[k] = ev
                self.events.append(ev)

    def summary(self) -> dict:
        n = lambda f: sum(1 for e in self.events if f(e))
        return {"events": len(self.events), "pairs": len({(e.a, e.b) for e in self.events}),
                "same_direction": n(lambda e: e.direction == "same_direction"),
                "crossing": n(lambda e: e.direction == "crossing"),
                "opposing": n(lambda e: e.direction == "opposing"),
                "involving_violator": n(lambda e: e.involves_violator)}

    def to_rows(self) -> List[dict]:
        return [asdict(e) for e in self.events]
