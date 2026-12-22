"""Persistence filters: when does a predicted conflict become a warning?

legacy_cycles
    The hackathon behaviour. A directed pair (ego, other) must be predicted to
    conflict in N consecutive decision cycles. A cached object that is only
    extrapolated counts again in every cycle, so one received packet can
    confirm itself. Kept unchanged for comparison with the historical results.

fresh_observations
    A directed pair needs N *independent observations* of the target. Rules:
      count   +1 only if the conflict is predicted in this cycle AND the used
              observation has a measurement time later than every measurement
              already used for this pair. The deduplication key is the
              measurement time, so an on-board and a UAV measurement of the
              same frame count once, whatever their source.
      hold    predicted conflict without a newer observation (ego moved, cached
              object extrapolated, duplicate or older packet): count unchanged,
              an active warning stays active.
      reset   to zero if the conflict is not predicted in a cycle, if the object
              left the ego's world model (track timeout), or if ego or target
              left the simulation. The last used measurement time survives a
              risk interruption or a dropped track, so neither a cached object
              nor a late packet can restart the count with old data.
      cap     the count stops at N.
    Two counted observations are at most one track timeout apart, because an
    older track is dropped and the count reset.

Observation keys are measurement times, not packet ids: receivers get no packet
id in this model. Vehicle ids are perfect (taken from SUMO).
"""
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

POLICIES = ("legacy_cycles", "fresh_observations")
DEFAULT_POLICY = "fresh_observations"
EPS = 1e-9

Pair = Tuple[str, str]


@dataclass(frozen=True)
class Observation:
    """What the ego used for one target in one cycle."""
    t_meas: float
    source: str         # "onboard" or "uav"


class LegacyCycles:
    name = "legacy_cycles"

    def __init__(self, n: int):
        self.n = n
        self.count: Dict[Pair, int] = {}

    def update(self, t, raw, observations, present) -> List:
        new, out = {}, []
        for w in raw:
            k = (w.ego, w.other)
            c = self.count.get(k, 0) + 1
            new[k] = c
            if c >= self.n:
                out.append(w)
        self.count = new
        return out


class FreshObservations:
    name = "fresh_observations"

    def __init__(self, n: int):
        self.n = n
        self.count: Dict[Pair, int] = {}
        self.last_used: Dict[Pair, float] = {}

    def update(self, t, raw, observations: Dict[Pair, Observation], present: Set[str]) -> List:
        new, out = {}, []
        for w in raw:
            k = (w.ego, w.other)
            if w.other not in present:
                continue
            c = self.count.get(k, 0)
            if observations[k].t_meas > self.last_used.get(k, float("-inf")) + EPS:
                c = min(self.n, c + 1)
                self.last_used[k] = observations[k].t_meas
            new[k] = c
            if c >= self.n:
                out.append(w)
        self.count = new
        # Kept while both vehicles exist, so a late packet older than an already used one never counts.
        for k in [k for k in self.last_used if not (k[0] in present and k[1] in present)]:
            del self.last_used[k]
        return out


def make_filter(policy: str, n: int):
    for cls in (LegacyCycles, FreshObservations):
        if cls.name == policy:
            return cls(n)
    raise ValueError(f"unknown persistence policy {policy!r}, expected one of {POLICIES}")
