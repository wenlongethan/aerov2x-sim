"""SUMO / TraCI adapter: runs the scenario and feeds the SkyGuard pipeline.

open loop  : all conditions are evaluated on the *same* traffic (nobody
             reacts) -> fair detection metrics (lead time, miss, false alarm).
closed loop: one condition; warned, non-distracted drivers brake after a
             reaction time -> safety metrics (collisions, near-misses).
"""
import math
import os
import random
import zlib
from typing import Dict, List, Optional, Sequence

import traci

import aerov2x.config as C
from aerov2x.common import VehicleState
from aerov2x.conflict.collisions import CollisionMonitor
from aerov2x.conflict.evaluation import GroundTruthTracker, WarningLog
from aerov2x.conflict.occlusion import OcclusionMap, OnboardSensor
from aerov2x.conflict.persistence import DEFAULT_POLICY
from aerov2x.conflict.pipeline import SkyGuardPipeline
from aerov2x.sumo_env import binary

HERE = os.path.dirname(os.path.abspath(__file__))
SUMOCFG = os.path.join(HERE, "scenario", "skyguard.sumocfg")

SUBS = [traci.constants.VAR_POSITION, traci.constants.VAR_ANGLE,
        traci.constants.VAR_SPEED, traci.constants.VAR_ACCELERATION,
        traci.constants.VAR_ROUTE_ID]
SPEED_MODE_IGNORE_JUNCTION = 55   # keep safe following/decel limits, ignore right of way

COL_VIOLATOR = (255, 0, 255, 255)
COL_WARNED = (255, 160, 0, 255)
COL_BRAKING = (255, 30, 30, 255)


def encounter_schedule(seed: int, duration: float):
    """List of (time, vehicle id, route, type) to insert via TraCI."""
    rng = random.Random(f"enc-{seed}")
    d = C.ARM_LENGTH - C.VEH_LENGTH / 2   # depart centre -> junction centre
    t_main, t_side = d / C.MAIN_SPEED, d / C.SIDE_SPEED
    out, k, t = [], 0, 5.0
    while t + t_side < duration - 5:
        off = rng.uniform(-C.ENCOUNTER_OFFSET, C.ENCOUNTER_OFFSET)
        out.append((t, f"viol.{k}", rng.choice(["NS", "SN"]), "crit_viol"))
        out.append((t + (t_side - t_main) + off, f"crit.{k}", rng.choice(["WE", "EW"]), "crit_main"))
        k += 1
        t += C.ENCOUNTER_PERIOD
    return sorted(out)


def _side(ego, other):
    """Signed lateral offset of `other` relative to ego's path line."""
    return math.cos(ego.heading) * (other.y - ego.y) - math.sin(ego.heading) * (other.x - ego.x)


class ReactionController:
    """Warned drivers brake (setSpeed 0) after a reaction time.

    A braking driver resumes only when every threat it was warned about has
    crossed its path (or left), and no warning was raised for release_after_s.
    The "threat has crossed" test reads the simulator's true states, not the
    driver's own world model. This idealisation is the same for every condition.
    """

    def __init__(self, cfg: C.ReactionConfig):
        self.cfg = cfg
        self.first: Dict[str, float] = {}
        self.last: Dict[str, float] = {}
        self.threats: Dict[str, Dict[str, float]] = {}   # ego -> {threat: initial side}
        self.braking = set()
        self.brake_events: List[dict] = []
        self._open: Dict[str, dict] = {}

    def _cleared(self, v, states):
        ego = states[v]
        for o, side0 in list(self.threats.get(v, {}).items()):
            if o not in states:
                continue
            side = _side(ego, states[o])
            if side * side0 < 0 and abs(side) > 3.0:
                continue
            return False
        return True

    def update(self, t, warnings, states):
        for w in warnings:
            v = w.ego
            self.first.setdefault(v, t)
            self.last[v] = t
            th = self.threats.setdefault(v, {})
            if w.other not in th and w.other in states:
                th[w.other] = _side(states[v], states[w.other]) or 1e-3
        for v in list(self.first):
            if v not in states:
                self.first.pop(v, None); self.last.pop(v, None)
                self.threats.pop(v, None); self.braking.discard(v)
                self._open.pop(v, None)
                continue
            quiet = t - self.last[v] >= self.cfg.release_after_s
            if v not in self.braking:
                if t - self.first[v] >= self.cfg.reaction_time_s - 1e-9 and not quiet:
                    traci.vehicle.setSpeed(v, 0.0)
                    self.braking.add(v)
                    self._open[v] = {"vehicle": v, "t_first_warning": self.first[v], "t_brake": t,
                                     "speed_at_brake": states[v].speed, "threats": sorted(self.threats[v]), "t_release": None}
                    self.brake_events.append(self._open[v])
                elif quiet:
                    self.first.pop(v); self.last.pop(v); self.threats.pop(v, None)
            elif quiet and self._cleared(v, states):
                traci.vehicle.setSpeed(v, -1)
                self.braking.discard(v)
                self._open.pop(v)["t_release"] = t
                self.first.pop(v); self.last.pop(v); self.threats.pop(v, None)


class GuiOverlay:
    """Draws UAV footprint, warning links and vehicle colours (works headless too)."""

    def __init__(self, uav: Optional[C.UAVConfig], gui: bool = True):
        if uav is not None:
            r = uav.altitude_m * math.tan(math.radians(uav.half_fov_deg))
            shape = [(uav.x + r * math.cos(a), uav.y + r * math.sin(a))
                     for a in [2 * math.pi * i / 48 for i in range(49)]]
            traci.polygon.add("uav_fov", shape, (0, 120, 255, 90), fill=True, layer=-1)
            traci.poi.add("UAV", uav.x, uav.y, (0, 80, 255, 255), poiType="UAV", layer=10,
                          width=4, height=4)
        if gui:
            try:
                traci.gui.setZoom("View #0", 220)
                traci.gui.setOffset("View #0", 0, 0)
            except traci.TraCIException:
                pass
        self.lines = set()

    def update(self, warnings, states, controller, violators):
        want = set()
        for w in warnings:
            if w.ego in states and w.other in states:
                k = "warn_" + "_".join(sorted((w.ego, w.other)))
                a, b = states[w.ego], states[w.other]
                if k in self.lines:
                    traci.polygon.setShape(k, [(a.x, a.y), (b.x, b.y)])
                else:
                    traci.polygon.add(k, [(a.x, a.y), (b.x, b.y)], (255, 40, 40, 255),
                                      fill=False, layer=12, lineWidth=0.6)
                want.add(k)
        for k in self.lines - want:
            traci.polygon.remove(k)
        self.lines = want
        warned = {w.ego for w in warnings}
        for v in states:
            if controller is not None and v in controller.braking:
                traci.vehicle.setColor(v, COL_BRAKING)
            elif v in warned:
                traci.vehicle.setColor(v, COL_WARNED)
            elif v in violators:
                traci.vehicle.setColor(v, COL_VIOLATOR)


def _start(seed: int, gui: bool, label: str):
    cmd = [binary("sumo-gui" if gui else "sumo"), "-c", SUMOCFG, "--seed", str(seed),
           "--random", "false"]
    if gui:
        cmd += ["--window-size", "1400,1000", "--start", "--delay", "0" if os.environ.get("SKYGUARD_FAST") else "80", "--quit-on-end"]
    traci.start(cmd, label=label)
    return traci.getConnection(label)


def run(seed: int, conditions: List[C.Condition], duration: float = 600.0,
        closed_loop: bool = False, policies: Sequence[str] = (DEFAULT_POLICY,), gui: bool = False,
        uav_cfg: Optional[C.UAVConfig] = None, verbose: bool = False,
        overlay_headless: bool = False) -> dict:
    """Run one SUMO simulation.

    Returns gt (GroundTruthTracker), logs {(policy, condition): WarningLog}, collisions
    (CollisionMonitor), violators, brake_events, steps, input digests and one CRC-32 of all
    vehicle states per step (used to prove identical traffic and to find where runs diverge).
    In closed-loop mode exactly one condition and one policy must be given.
    """
    if closed_loop and (len(conditions) != 1 or len(policies) != 1):
        raise ValueError("a closed-loop run needs exactly one condition and one policy")
    uav_cfg = uav_cfg or C.UAVConfig()
    label = f"sg-{seed}-{os.getpid()}-{'cl' if closed_loop else 'ol'}-{conditions[0].name}-{policies[0]}"
    _start(seed, gui, label)
    traci.switch(label)
    try:
        occ = OcclusionMap(C.BUILDINGS)
        sensor = OnboardSensor(occ, C.SensorConfig().range_m)
        pipes = {(p, c.name): SkyGuardPipeline(c, seed, uav_cfg, policy=p) for p in policies for c in conditions}
        logs = {k: WarningLog() for k in pipes}
        monitor = CollisionMonitor()
        all_violators, crcs = set(), []
        gt = GroundTruthTracker(C.EvalConfig())
        ctrl = ReactionController(C.ReactionConfig()) if closed_loop else None
        overlay = GuiOverlay(uav_cfg if conditions[0].use_uav else None, gui) if (gui or overlay_headless) else None
        violators = set()
        printed = set()
        schedule = encounter_schedule(seed, duration)
        t = 0.0
        while t < duration:
            while schedule and schedule[0][0] <= t + 1e-6:
                _, vid, route, vtype = schedule.pop(0)
                traci.vehicle.add(vid, route, typeID=vtype, depart="now", departSpeed="max")
            traci.simulationStep()
            t = traci.simulation.getTime()
            for v in traci.simulation.getDepartedIDList():
                traci.vehicle.subscribe(v, SUBS)
                route = traci.vehicle.getRouteID(v)
                if v.startswith("viol."):
                    violators.add(v)
                    all_violators.add(v)
                    traci.vehicle.setSpeedMode(v, SPEED_MODE_IGNORE_JUNCTION)
                elif route in ("WE", "EW"):
                    # main-road drivers get no omniscient help from SUMO:
                    # they only brake because of a SkyGuard/on-board warning
                    traci.vehicle.setSpeedMode(v, SPEED_MODE_IGNORE_JUNCTION)
            for v in traci.simulation.getArrivedIDList():
                violators.discard(v)
            states: Dict[str, VehicleState] = {}
            for v, d in traci.vehicle.getAllSubscriptionResults().items():
                if not d:
                    continue
                fx, fy = d[traci.constants.VAR_POSITION]
                ang = d[traci.constants.VAR_ANGLE]            # SUMO: 0 = north, clockwise
                h = math.radians(90.0 - ang)
                states[v] = VehicleState(
                    vid=v, x=fx - math.cos(h) * C.VEH_LENGTH / 2,
                    y=fy - math.sin(h) * C.VEH_LENGTH / 2, heading=h,
                    speed=d[traci.constants.VAR_SPEED],
                    accel=d[traci.constants.VAR_ACCELERATION],
                    length=C.VEH_LENGTH, width=C.VEH_WIDTH,
                    distracted=v in violators, t=t)
            visible = sensor.visible(states)
            last_w = []
            for name, p in pipes.items():
                w = p.step(t, states, visible)
                logs[name].add(t, w)
                last_w = w
            if ctrl is not None:
                ctrl.update(t, [w for w in last_w if not states[w.ego].distracted], states)
            if overlay is not None:
                overlay.update(last_w, states, ctrl, violators)
            if verbose:
                for w in last_w:
                    key = (w.ego, w.other)
                    if key not in printed:
                        printed.add(key)
                        print(f"t={t:7.1f}s  WARNING to {w.ego:>9}: conflict with {w.other:>9} "
                              f"in {w.ttc:.1f} s (predicted gap {w.min_dist:.1f} m)")
            gt.update(t, states)
            monitor.update(t, states)
            crcs.append(zlib.crc32(repr([(s.vid, s.x, s.y, s.heading, s.speed, s.accel)
                                         for s in sorted(states.values(), key=lambda s: s.vid)]).encode()))
        return {"gt": gt, "logs": logs, "collisions": monitor, "violators": all_violators,
                "brake_events": ctrl.brake_events if ctrl else [], "steps": len(crcs), "end_time": t,
                "input_digests": {k: p.input_digest() for k, p in pipes.items()}, "state_crc": crcs}
    finally:
        traci.switch(label)
        traci.close()
