"""UAV perception: a hovering drone with a downward camera (geometric model).

No ML: a vehicle is detected if its centre lies inside the camera's ground
footprint (circle of radius altitude * tan(half_fov)), with a per-frame
detection probability and Gaussian measurement noise. From nadir view the
roads are not occluded by the corner buildings.
"""
import math
import random
from typing import Dict, List, Optional

from aerov2x.common import VehicleState
from aerov2x.config import UAVConfig


class UAVPerception:
    def __init__(self, cfg: UAVConfig, rng: Optional[random.Random] = None):
        self.cfg = cfg
        self.rng = rng or random.Random(0)
        self.period = 1.0 / cfg.rate_hz
        self._next_t = 0.0

    @property
    def footprint_radius(self) -> float:
        return self.cfg.altitude_m * math.tan(math.radians(self.cfg.half_fov_deg))

    def in_fov(self, s: VehicleState) -> bool:
        return (s.x - self.cfg.x) ** 2 + (s.y - self.cfg.y) ** 2 <= self.footprint_radius ** 2

    def due(self, t: float) -> bool:
        if t + 1e-9 >= self._next_t:
            self._next_t += self.period
            while self._next_t <= t + 1e-9:
                self._next_t += self.period
            return True
        return False

    def detect(self, t: float, states: Dict[str, VehicleState]) -> List[VehicleState]:
        """Return noisy detections (a Collective Perception Message payload)."""
        c, g = self.cfg, self.rng.gauss
        objs = []
        for s in states.values():
            if not self.in_fov(s) or self.rng.random() > c.p_detect:
                continue
            objs.append(VehicleState(
                vid=s.vid,
                x=s.x + g(0, c.pos_noise_m), y=s.y + g(0, c.pos_noise_m),
                heading=s.heading,
                speed=max(0.0, s.speed + g(0, c.vel_noise_mps)),
                accel=s.accel + g(0, c.acc_noise_mps2),
                length=s.length, width=s.width, t=t))
        return objs
