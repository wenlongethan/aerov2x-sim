"""Simulator-independent data types (shared by SUMO and CARLA adapters).

Conventions: metres, seconds, x east / y north, heading in radians measured
counter-clockwise from +x (math convention).
"""
from dataclasses import dataclass
import math


@dataclass
class VehicleState:
    vid: str
    x: float            # centre of the vehicle
    y: float
    heading: float      # rad, CCW from +x
    speed: float        # m/s (>= 0)
    accel: float = 0.0  # longitudinal acceleration, m/s^2
    length: float = 4.5
    width: float = 1.8
    distracted: bool = False   # e.g. STOP-sign violator; does not react to warnings
    t: float = 0.0             # timestamp of this state (measurement time)

    @property
    def vx(self):
        return self.speed * math.cos(self.heading)

    @property
    def vy(self):
        return self.speed * math.sin(self.heading)


def angle_diff_deg(h1, h2):
    """Absolute difference between two headings, in [0, 180] degrees."""
    d = math.degrees(abs((h1 - h2 + math.pi) % (2 * math.pi) - math.pi))
    return d
