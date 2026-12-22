"""SkyGuard per-vehicle cooperative-perception pipeline (simulator independent).

Each step:
  1. every vehicle knows itself and what its on-board sensor sees (occluded);
  2. if enabled, the UAV detects vehicles in its footprint and broadcasts a
     collective-perception message over the V2X channel (loss + latency);
  3. each vehicle fuses on-board detections (fresh) with received UAV objects
     (stale, propagated by the risk model) -> local world model;
  4. each vehicle runs the conflict predictor; a persistence filter (see
     persistence.py) turns repeated predictions into warnings.

The baseline is the same pipeline with the UAV switched off.
"""
import hashlib
import random
import struct
from typing import Callable, Dict, List, Optional, Set, Tuple

from aerov2x.common import VehicleState
from aerov2x.config import YIELD_LINES, Condition, RiskConfig, UAVConfig
from aerov2x.conflict.persistence import DEFAULT_POLICY, Observation, make_filter
from aerov2x.conflict.risk_assessment import ConflictWarning, RiskAssessor
from aerov2x.uav_perception import UAVPerception
from aerov2x.v2x_communication import ObjectTable, V2XChannel


class SkyGuardPipeline:
    def __init__(self, condition: Condition, seed: int = 0,
                 uav_cfg: Optional[UAVConfig] = None,
                 risk_cfg: Optional[RiskConfig] = None,
                 policy: str = DEFAULT_POLICY,
                 trace: Optional[Callable[[dict], None]] = None):
        self.condition = condition
        self.risk = RiskAssessor(risk_cfg or RiskConfig(), YIELD_LINES)
        self.filter = make_filter(policy, self.risk.cfg.persistence)
        self.trace = trace
        # The random stream depends on seed and channel condition only. The policy must never
        # enter it: both policies have to see the same noise, losses and latencies.
        rng = random.Random(f"{seed}-{condition.name}-{condition.channel.latency_ms}-{condition.channel.loss}")
        self.uav = UAVPerception(uav_cfg or UAVConfig(), random.Random(rng.random())) if condition.use_uav else None
        self.channel = V2XChannel(condition.channel, random.Random(rng.random())) if condition.use_uav else None
        self.tables: Dict[str, ObjectTable] = {}
        self.last_uav_objects: List[VehicleState] = []
        self._inputs = hashlib.sha256()
        if self.channel is not None:
            self.channel.on_packet = self._hash_packet

    def _hash_packet(self, t: float, receiver: str, arrival: Optional[float]) -> None:
        self._inputs.update(f"{t!r}|{receiver}|{arrival!r};".encode())

    def input_digest(self) -> str:
        """SHA-256 over every UAV detection (with noise) and every packet fate so far."""
        return self._inputs.hexdigest()

    def step(self, t: float, states: Dict[str, VehicleState],
             visible: Dict[str, Set[str]]) -> List[ConflictWarning]:
        # drop tables of vehicles that left
        for vid in list(self.tables):
            if vid not in states:
                del self.tables[vid]

        if self.uav is not None:
            if self.uav.due(t):
                objs = self.uav.detect(t, states)
                self.last_uav_objects = objs
                for o in objs:
                    self._inputs.update(o.vid.encode() + struct.pack("<6d", o.t, o.x, o.y, o.heading, o.speed, o.accel))
                self.channel.broadcast(t, objs, list(states))
            for rx, payload in self.channel.deliver(t):
                if rx in states:
                    self.tables.setdefault(rx, ObjectTable(self.condition.channel.track_timeout_s)).update(payload)

        pairs: List[Tuple[VehicleState, VehicleState]] = []
        observations: Dict[Tuple[str, str], Observation] = {}
        for ego_id, ego in states.items():
            world: Dict[str, VehicleState] = {}
            tab = self.tables.get(ego_id)
            if tab is not None:
                for o in tab.fresh(t):
                    if o.vid != ego_id:
                        world[o.vid] = o
            onboard = visible.get(ego_id, ())
            for oid in onboard:  # on-board data is fresher -> overrides
                world[oid] = states[oid]
            for o in world.values():
                if self.risk.is_crossing(ego, o):
                    pairs.append((ego, o))
                    observations[ego_id, o.vid] = Observation(o.t, "onboard" if o.vid in onboard else "uav")
        raw = self.risk.assess(t, pairs)
        out = self.filter.update(t, raw, observations, set(states))
        if self.trace is not None:
            self._emit(t, raw, out, observations)
        return out

    def _emit(self, t, raw, out, observations) -> None:
        risk = {(w.ego, w.other): w for w in raw}
        warned = {(w.ego, w.other) for w in out}
        for k, ob in observations.items():
            w = risk.get(k)
            self.trace({"t": t, "ego": k[0], "other": k[1], "source": ob.source, "t_meas": ob.t_meas,
                        "dedup_key": f"{k[1]}@{ob.t_meas:.3f}", "conflict_predicted": w is not None,
                        "min_dist_m": w.min_dist if w else None, "ttc_s": w.ttc if w else None,
                        "count": self.filter.count.get(k, 0), "warning": k in warned})
