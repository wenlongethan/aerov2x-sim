"""TraCI runs: the drone track and the ground traffic, both on the same step grid."""
import math
import xml.etree.ElementTree as ET

import traci

from aerov2x.common import VehicleState
from aerov2x.runs import IncompleteBatch
from aerov2x.sumo_env import binary


def hold_position(net_file, lane_pos, speed, cfg, decel=3.0):
    """Lane position of the next outward pass over B that the drone can still stop at.

    The hackathon version required "more than 25 m ahead". The requirement is the braking
    distance v^2 / 2a plus the distance flown in two steps (20.7 m at 10 m/s). Both choices
    are returned so that a run where they differ can be seen in the records.
    """
    lane = ET.parse(net_file).find(".//lane[@id='air_0']")
    shape = [tuple(map(float, q.split(","))) for q in lane.get("shape").split()]
    scale = float(lane.get("length")) / sum(math.dist(a, b) for a, b in zip(shape, shape[1:]))
    need = speed * speed / (2 * decel) + 2 * cfg.dt_s * speed
    s, passes = 0.0, []
    for a, b in zip(shape, shape[1:]):
        s += math.dist(a, b)
        if a[1] == b[1] == 0 and a[0] < cfg.b_x <= b[0]:
            passes.append(s * scale)
    chosen = next((p for p in passes if p > lane_pos + need), None)
    return chosen, {"lane_pos_m": lane_pos, "speed_mps": speed, "stop_distance_needed_m": need, "stop_lane_pos_m": chosen,
                    "same_as_25m_rule": chosen == next((p for p in passes if p > lane_pos + 25), None)}


def simulate(net, cfg, seed, high, hold, ground=True):
    """Returns (track, ground, command).

    track:   (step, t, x, y, z, speed) of the drone
    ground:  (step, t, {vehicle id: VehicleState}) or [] if not requested
    command: how the hold was ordered, None for a patrol
    """
    cmd = [binary("sumo"), "-c", str(net / f"h{high}.sumocfg"), "--seed", str(seed), "--no-step-log", "--no-duration-log"]
    with open(net / "sumo.log", "a") as log:
        traci.start(cmd, stdout=log)
    track, frames, command = [], [], None
    tc = traci.constants
    try:
        for step in range(1, cfg.steps + 1):
            traci.simulationStep()
            t = round(traci.simulation.getTime(), 3)
            x, y, z = traci.vehicle.getPosition3D("U")
            track.append((step, t, x, y, z, traci.vehicle.getSpeed("U")))
            if hold and step == cfg.fail_step:
                pos, command = hold_position(net / f"h{high}.net.xml", traci.vehicle.getLanePosition("U"), traci.vehicle.getSpeed("U"), cfg)
                if pos is None:
                    raise IncompleteBatch([f"failure at {cfg.fail_s} s: the drone has no further pass over B"])
                command = {"t_command_s": t, "x_m": x, "y_m": y, "z_m": z, **command}
                traci.vehicle.setStop("U", "air", pos, duration=0, until=cfg.repair_s)
            if not ground:
                continue
            for vid in traci.simulation.getDepartedIDList():
                if vid != "U":
                    traci.vehicle.subscribe(vid, [tc.VAR_POSITION3D, tc.VAR_ANGLE, tc.VAR_SPEED])
            states = {}
            for vid, attrs in sorted(traci.vehicle.getAllSubscriptionResults().items()):
                if vid == "U":
                    continue
                fx, fy, fz = attrs[tc.VAR_POSITION3D]
                if abs(fz) >= 1e-4:
                    raise IncompleteBatch([f"car {vid} is {fz} m above the ground at {t} s"])
                a = math.radians(90 - attrs[tc.VAR_ANGLE])
                states[vid] = VehicleState(vid, fx - 2.25 * math.cos(a), fy - 2.25 * math.sin(a), a, attrs[tc.VAR_SPEED], t=t)
            frames.append((step, t, states))
    finally:
        traci.close()
    return track, frames, command
