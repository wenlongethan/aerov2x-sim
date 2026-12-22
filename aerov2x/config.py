"""Central configuration for the SkyGuard scenario and experiments.

Every number that matters for the experiment lives here so that the
README / slides can cite one place.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# --------------------------------------------------------------------------
# Scenario geometry (metres, SUMO network coordinates, intersection at 0,0)
# --------------------------------------------------------------------------
ARM_LENGTH = 200.0          # length of each approach
MAIN_SPEED = 13.89          # 50 km/h, east-west priority road
SIDE_SPEED = 11.11          # 40 km/h, north-south road with YIELD sign
SLOW_ZONE = 50.0            # last 50 m before the yield line: blind junction,
SLOW_ZONE_SPEED = 5.56      # law-abiding drivers slow to 20 km/h

# Building blocks at the four corners: (xmin, ymin, xmax, ymax).
# The inner corners sit 12 m from the road axes -> a dense urban junction with
# almost no sight triangle. ALL vehicles (baseline included) suffer this.
BLOCK_INNER = 12.0
BLOCK_OUTER = 180.0
BUILDINGS: List[Tuple[float, float, float, float]] = [
    (BLOCK_INNER, BLOCK_INNER, BLOCK_OUTER, BLOCK_OUTER),        # NE
    (-BLOCK_OUTER, BLOCK_INNER, -BLOCK_INNER, BLOCK_OUTER),      # NW
    (-BLOCK_OUTER, -BLOCK_OUTER, -BLOCK_INNER, -BLOCK_INNER),    # SW
    (BLOCK_INNER, -BLOCK_OUTER, BLOCK_OUTER, -BLOCK_INNER),      # SE
]

# Background traffic (vehicles / hour / direction), all law-abiding
MAIN_FLOW = 400
SIDE_FLOW = 150

# Critical encounters (scenario injection): every ENCOUNTER_PERIOD seconds a
# distracted driver on the minor road ignores the YIELD sign and is timed to
# reach the junction centre at the same moment as a main-road car, shifted by a
# random offset in [-ENCOUNTER_OFFSET, +ENCOUNTER_OFFSET] s. Small offsets give
# collisions / near-misses, larger ones harmless crossings (tests false alarms).
ENCOUNTER_PERIOD = 15.0
ENCOUNTER_OFFSET = 1.0

# Yield lines of the minor approaches: (x, y, travel heading in deg, CCW from +x).
# Used by the rule-aware predictor: a minor-road vehicle that is visibly braking
# is predicted to stop at its line instead of being extrapolated into the junction.
YIELD_LINES = [(-1.6, 7.2, -90.0), (1.6, -7.2, 90.0)]

VEH_LENGTH = 4.5
VEH_WIDTH = 1.8

SIM_STEP = 0.1              # s, also the vehicles' decision loop (10 Hz)


@dataclass
class SensorConfig:
    """On-board sensor of every vehicle (camera/radar), blocked by buildings."""
    range_m: float = 100.0


@dataclass
class UAVConfig:
    """UAV hovering above the intersection with a downward-looking camera."""
    x: float = 0.0
    y: float = 0.0
    altitude_m: float = 80.0
    half_fov_deg: float = 40.0      # footprint radius = h * tan(half_fov) ~ 67 m
    rate_hz: float = 10.0           # perception / CPM broadcast rate
    p_detect: float = 0.98          # per-frame detection probability
    pos_noise_m: float = 0.3
    vel_noise_mps: float = 0.2
    acc_noise_mps2: float = 0.3


@dataclass
class ChannelConfig:
    """UAV -> vehicle V2X link (e.g. PC5 sidelink or V2N via the UAV)."""
    latency_ms: float = 50.0
    loss: float = 0.05
    jitter: float = 0.2             # +-20 % uniform jitter on latency
    track_timeout_s: float = 1.0    # receiver drops objects older than this


@dataclass
class RiskConfig:
    horizon_s: float = 6.0          # look-ahead of the conflict predictor
    dt_s: float = 0.1               # prediction time grid
    warn_dist_m: float = 5.0        # predicted centre distance that triggers a warning
    min_cross_deg: float = 30.0     # only crossing paths (30..150 deg) are conflicts
    max_cross_deg: float = 150.0
    persistence: int = 5            # conflict must be predicted in N consecutive cycles
    brake_thresh_mps2: float = -0.8 # 'visibly braking' threshold for the yield-line rule
    yield_presume_speed: float = 7.0  # minor-road vehicle slower than this before its line
                                      # (and not accelerating) is presumed to yield


@dataclass
class ReactionConfig:
    """How a warned (non-distracted) driver reacts in closed-loop runs."""
    reaction_time_s: float = 1.0
    release_after_s: float = 1.5    # resume once no warning for this long


@dataclass
class EvalConfig:
    near_miss_m: float = 5.0        # centre distance below which a crossing pair is a conflict
    timely_lead_s: float = 3.0      # warning counts as 'timely' if lead >= this
    max_lead_window_s: float = 15.0


@dataclass
class Condition:
    name: str
    use_uav: bool
    channel: ChannelConfig = field(default_factory=ChannelConfig)


CONDITIONS: List[Condition] = [
    Condition("Baseline", False),
    Condition("Ideal", True, ChannelConfig(latency_ms=0, loss=0.0)),
    Condition("Normal", True, ChannelConfig(latency_ms=50, loss=0.05)),
    Condition("Congested", True, ChannelConfig(latency_ms=200, loss=0.15)),
    Condition("Poor", True, ChannelConfig(latency_ms=500, loss=0.30)),
]

CONDITION_BY_NAME: Dict[str, Condition] = {c.name.lower(): c for c in CONDITIONS}
