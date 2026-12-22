"""Ground-truth conflict tracking and metrics (plain Python, no SUMO).

Everything in GroundTruthTracker, detection_metrics and safety_metrics covers
CROSSING pairs only (heading difference 30 to 150 degrees, both vehicles within
60 m of the junction). Collisions of any other kind are counted separately in
collisions.py. Never read a zero here as "no collision".

Ground truth uses true vehicle states:
  * collision  : oriented bounding boxes of a crossing pair overlap
  * near-miss  : closest centre distance of a crossing pair < near_miss_m
  * conflict   = collision or near-miss; conflict time t_c = first overlap
                 (collision) or time of closest approach (near-miss).

Detection metrics (from open-loop runs, where nobody reacts so every
condition sees the identical traffic):
  * lead time  : t_c - first warning (by either vehicle of the pair) within
                 the window before t_c
  * miss       : conflict with no warning before t_c
  * timely     : lead time >= timely_lead_s
  * false alarm: warned pair that never became a conflict (dmin >= near_miss_m)
  * nuisance   : false alarm whose pair never came closer than 10 m
Safety metrics (closed-loop runs, warned drivers brake): collisions and
near-misses actually occurring.
"""
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from aerov2x.common import VehicleState, angle_diff_deg
from aerov2x.config import EvalConfig

Pair = Tuple[str, str]


def pair_key(a: str, b: str) -> Pair:
    return (a, b) if a < b else (b, a)


def _corners(s: VehicleState):
    c, si = math.cos(s.heading), math.sin(s.heading)
    hl, hw = s.length / 2, s.width / 2
    return [(s.x + c * dx - si * dy, s.y + si * dx + c * dy)
            for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]


def obb_overlap(a: VehicleState, b: VehicleState) -> bool:
    """Separating-axis test for two oriented rectangles."""
    ca, cb = _corners(a), _corners(b)
    for h in (a.heading, a.heading + math.pi / 2, b.heading, b.heading + math.pi / 2):
        ax, ay = math.cos(h), math.sin(h)
        pa = [x * ax + y * ay for x, y in ca]
        pb = [x * ax + y * ay for x, y in cb]
        if max(pa) < min(pb) or max(pb) < min(pa):
            return False
    return True


@dataclass
class PairRecord:
    dmin: float = float("inf")
    t_min: float = 0.0
    t_collision: Optional[float] = None


class GroundTruthTracker:
    def __init__(self, cfg: EvalConfig, track_radius: float = 60.0):
        self.cfg = cfg
        self.r2 = track_radius ** 2
        self.pairs: Dict[Pair, PairRecord] = defaultdict(PairRecord)

    def update(self, t: float, states: Dict[str, VehicleState]) -> None:
        near = [s for s in states.values() if s.x * s.x + s.y * s.y < self.r2]
        for i, a in enumerate(near):
            for b in near[i + 1:]:
                ad = angle_diff_deg(a.heading, b.heading)
                if not 30.0 <= ad <= 150.0:
                    continue
                d = math.hypot(a.x - b.x, a.y - b.y)
                rec = self.pairs[pair_key(a.vid, b.vid)]
                if d < rec.dmin:
                    rec.dmin, rec.t_min = d, t
                if rec.t_collision is None and d < 5.0 and obb_overlap(a, b):
                    rec.t_collision = t

    def conflicts(self) -> Dict[Pair, Tuple[float, bool]]:
        """pair -> (conflict time, is_collision)"""
        out = {}
        for k, r in self.pairs.items():
            if r.t_collision is not None:
                out[k] = (r.t_collision, True)
            elif r.dmin < self.cfg.near_miss_m:
                out[k] = (r.t_min, False)
        return out


class WarningLog:
    def __init__(self):
        self.times: Dict[Pair, List[float]] = defaultdict(list)          # undirected pair
        self.directed: Dict[Pair, List[float]] = defaultdict(list)       # (ego that was warned, other)
        self.n_warning_steps = 0

    def add(self, t: float, warnings: Iterable) -> None:
        seen = set()
        for w in warnings:
            self.directed[w.ego, w.other].append(t)
            k = pair_key(w.ego, w.other)
            if k not in seen:
                self.times[k].append(t)
                seen.add(k)
        self.n_warning_steps += len(seen)


def first_in_window(times: Iterable[float], tc: float, window_s: float) -> Optional[float]:
    """Earliest warning in [tc - window_s, tc). A warning at tc itself is too late."""
    return min((t for t in times if tc - window_s <= t < tc), default=None)


def warning_table(gt: "GroundTruthTracker", log: WarningLog, cfg: EvalConfig, unresponsive) -> List[dict]:
    """One row per ground-truth conflict and one per warned pair that never became a conflict.

    `unresponsive` holds the vehicles that ignore warnings (injected violators). A warning is
    actionable if it reaches a vehicle that can respond, inside the evaluation window.
    """
    conf, rows = gt.conflicts(), []
    for (a, b), (tc, collided) in conf.items():
        fa = first_in_window(log.directed.get((a, b), ()), tc, cfg.max_lead_window_s)
        fb = first_in_window(log.directed.get((b, a), ()), tc, cfg.max_lead_window_s)
        either = min((x for x in (fa, fb) if x is not None), default=None)
        act = min((x for v, x in ((a, fa), (b, fb)) if x is not None and v not in unresponsive), default=None)
        ts = log.times.get((a, b), [])
        if either is not None:
            outcome = "detected"
        elif not ts:
            outcome = "missed_no_warning"
        elif min(ts) >= tc:
            outcome = "missed_warned_after_conflict"
        else:
            outcome = "missed_warned_outside_window"
        rows.append({"a": a, "b": b, "t_conflict": tc, "kind": "collision" if collided else "near_miss",
                     "dmin_m": gt.pairs[a, b].dmin, "first_a": fa, "first_b": fb, "first_either": either,
                     "first_actionable": act, "lead_either_s": None if either is None else tc - either,
                     "lead_actionable_s": None if act is None else tc - act,
                     "involves_violator": a in unresponsive or b in unresponsive, "outcome": outcome})
    for (a, b), ts in log.times.items():
        if (a, b) in conf:
            continue
        d = gt.pairs[a, b].dmin if (a, b) in gt.pairs else None
        rows.append({"a": a, "b": b, "t_conflict": None, "kind": "no_conflict", "dmin_m": d,
                     "first_a": min(log.directed.get((a, b), ()), default=None),
                     "first_b": min(log.directed.get((b, a), ()), default=None),
                     "first_either": min(ts), "first_actionable": None, "lead_either_s": None, "lead_actionable_s": None,
                     "involves_violator": a in unresponsive or b in unresponsive,
                     "outcome": "false_alarm_over_10m" if d is None or d > 10.0 else "false_alarm"})
    return rows


def detection_metrics(gt: GroundTruthTracker, log: WarningLog, cfg: EvalConfig,
                      duration_s: float) -> dict:
    conf = gt.conflicts()
    leads, missed = [], 0
    for k, (tc, _) in conf.items():
        ts = [t for t in log.times.get(k, []) if tc - cfg.max_lead_window_s <= t < tc]
        if ts:
            leads.append(tc - min(ts))
        else:
            missed += 1
    n = len(conf)
    fa = [k for k in log.times if k not in conf]
    tp = len(leads)
    fa_d = [gt.pairs[k].dmin if k in gt.pairs else float("inf") for k in fa]
    nuisance = sum(1 for d in fa_d if d > 10.0)
    timely = sum(1 for l in leads if l >= cfg.timely_lead_s)
    return {
        "conflicts": n,
        "collisions_ref": sum(1 for v in conf.values() if v[1]),
        "detected": tp,
        "missed": missed,
        "miss_rate": missed / n if n else float("nan"),
        "timely_rate": timely / n if n else float("nan"),
        "lead_times": leads,
        "mean_lead_s": sum(leads) / tp if tp else float("nan"),
        "false_alarms": len(fa),
        "false_alarms_per_h": len(fa) / (duration_s / 3600.0),
        # warned pairs that never came closer than 10 m (clear nuisance alarms)
        "nuisance_alarms": nuisance,
        "nuisance_per_h": nuisance / (duration_s / 3600.0),
        # Historical definition: a conflict pair that was warned only outside the window is a miss
        # but not a false alarm, so it is absent from this denominator.
        "precision": tp / (tp + len(fa)) if (tp + len(fa)) else float("nan"),
        # Stricter reading: share of all warned pairs that were warned in time.
        "warned_pairs": len(log.times),
    }


def safety_metrics(gt: GroundTruthTracker) -> dict:
    conf = gt.conflicts()
    col = sum(1 for v in conf.values() if v[1])
    return {"collisions": col, "near_misses": len(conf) - col, "conflicts": len(conf)}
