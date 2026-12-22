"""Stage 1 - check that the deployed AirSim is reachable and report what it offers.

Read-only: does NOT arm, take off or move anything.

Usage (Windows, from this folder):
    python check_connection.py
    python check_connection.py --config my_config.json --out runs\\check

Writes <out>/connection_report.json and prints a summary. Exit code 0 = usable
for capture_experiment.py, 1 = reachable but something important is missing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys

import common as C

DEFAULT_CAMERAS = ["front_center", "front_right", "front_left", "bottom_center", "back_center",
                   "0", "1", "2", "3", "4"]
SENSOR_TYPE_NAMES = {1: "Barometer", 2: "Imu", 3: "Gps", 4: "Magnetometer", 5: "Distance",
                     6: "Lidar"}
REQUIRED_METHODS = [  # every client method used by capture_experiment.py
    "ping", "getServerVersion", "getClientVersion", "getMinRequiredClientVersion",
    "getMinRequiredServerVersion", "listVehicles", "getSettingsString",
    "enableApiControl", "armDisarm", "takeoffAsync", "moveToPositionAsync", "moveToZAsync",
    "hoverAsync", "landAsync", "getMultirotorState", "simGetVehiclePose", "simSetVehiclePose",
    "simGetCameraInfo", "simSetCameraPose", "simGetImages",
    "simAddDetectionFilterMeshName", "simSetDetectionFilterRadius",
    "simClearDetectionMeshNames", "simGetDetections",
    "simListSceneObjects", "simGetObjectPose",
]


def pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="output folder (default <output_dir>/check)")
    ap.add_argument("--list-objects", metavar="REGEX", default=None,
                    help="only list scene object names matching REGEX (e.g. \".*Car.*\") and exit")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    if args.list_objects:
        _, client = C.connect(cfg)
        names, e = C.safe_call(client.simListSceneObjects, args.list_objects, default=[])
        for n in names or []:
            print(n)
        print(f"\n{len(names or [])} objects match '{args.list_objects}'" + (f" (error: {e})" if e else ""))
        sys.exit(0)
    out = args.out or os.path.join(cfg.get("output_dir", "runs"), "check")
    os.makedirs(out, exist_ok=True)

    report = {"problems": [], "warnings": []}
    P, W = report["problems"], report["warnings"]

    # ---------------------------------------------------------- python side
    py = sys.version_info
    report["python"] = {
        "version": platform.python_version(), "platform": platform.platform(),
        "packages": {p: pkg_version(p) for p in ["airsim", "msgpack-rpc-python", "msgpack-python",
                                                  "tornado", "numpy", "opencv-python",
                                                  "opencv-contrib-python", "matplotlib", "pandas"]},
    }
    if py >= (3, 12):
        P.append("Python >= 3.12: msgpack-rpc-python/tornado 4.x will not import. Use 3.8-3.11.")
    if (report["python"]["packages"].get("opencv-python") and
            report["python"]["packages"].get("opencv-contrib-python")):
        W.append("Both opencv-python and opencv-contrib-python are installed; they share the cv2 "
                 "module and can conflict. Keep only opencv-contrib-python (airsim depends on it).")

    airsim, client = C.connect(cfg, timeout_s=min(15, cfg.get("connection", {}).get("rpc_timeout_s", 15)))
    report["airsim_client_package"] = getattr(airsim, "__version__", "unknown")
    missing = [m for m in REQUIRED_METHODS if not hasattr(client, m)]
    report["python_api_missing_methods"] = missing
    if missing:
        P.append(f"Installed airsim client lacks methods: {missing} (upgrade to airsim 1.8.1).")

    # ---------------------------------------------------------- versions
    sv, e1 = C.safe_call(client.getServerVersion, label="getServerVersion")
    cmin, e2 = C.safe_call(client.getMinRequiredClientVersion, label="getMinRequiredClientVersion")
    cv = client.getClientVersion()
    smin = client.getMinRequiredServerVersion()
    report["rpc_versions"] = {"server": sv, "client": cv, "server_min_required_by_client": smin,
                              "client_min_required_by_server": cmin}
    if sv is not None and sv < smin:
        P.append(f"AirSim server version {sv} < {smin} required by this client.")
    if cmin is not None and cv < cmin:
        P.append(f"Python client version {cv} < {cmin} required by the server.")

    # ---------------------------------------------------------- settings
    settings_txt, e = C.safe_call(client.getSettingsString, label="getSettingsString")
    settings = {}
    if settings_txt:
        try:
            settings = json.loads(settings_txt)
        except Exception:
            W.append("getSettingsString did not return valid JSON.")
    report["settings_json"] = settings
    sim_mode = settings.get("SimMode", "(not set: AirSim asks at start-up / default)")
    report["sim_mode"] = sim_mode
    if settings and settings.get("SimMode") not in ("Multirotor", None, ""):
        P.append(f"SimMode is '{settings.get('SimMode')}'. capture_experiment.py needs 'Multirotor' "
                 "(or set flight.mode='teleport' for ComputerVision mode).")

    # ---------------------------------------------------------- vehicles
    vehicles, e = C.safe_call(client.listVehicles, label="listVehicles", default=[])
    report["vehicles"] = vehicles
    if not vehicles:
        W.append("listVehicles returned nothing; the default vehicle name '' will be used.")
    vname = cfg.get("vehicle_name", "")
    if vname and vehicles and vname not in vehicles:
        P.append(f"config vehicle_name '{vname}' not in listVehicles {vehicles}.")

    vstate = {}
    for v in (vehicles or [vname]):
        st, e = C.safe_call(client.getMultirotorState, vehicle_name=v, label=f"getMultirotorState({v})")
        pose, _ = C.safe_call(client.simGetVehiclePose, vehicle_name=v, label=f"simGetVehiclePose({v})")
        api_on, _ = C.safe_call(client.isApiControlEnabled, vehicle_name=v, quiet=True)
        d = {"api_control_enabled": api_on, "pose": C.obj_to_dict(pose)}
        if st is not None:
            k = st.kinematics_estimated
            d.update({"landed_state": "Flying" if st.landed_state == 1 else "Landed",
                      "position_ned": [k.position.x_val, k.position.y_val, k.position.z_val],
                      "gps": C.obj_to_dict(st.gps_location), "ready": getattr(st, "ready", None),
                      "ready_message": getattr(st, "ready_message", None),
                      "can_arm": getattr(st, "can_arm", None)})
        else:
            d["error"] = e
            W.append(f"getMultirotorState failed for '{v}' (is SimMode Multirotor?)")
        vstate[v or "(default)"] = d
    report["vehicle_state"] = vstate

    # ---------------------------------------------------------- cameras
    cams_in_settings = []
    for vn, vs in (settings.get("Vehicles") or {}).items():
        cams_in_settings += list((vs.get("Cameras") or {}).keys())
    cam_names = list(dict.fromkeys([cfg.get("camera_name", "bottom_center")] + cams_in_settings + DEFAULT_CAMERAS))
    cams = {}
    for cn in cam_names:
        ci, e = C.safe_call(client.simGetCameraInfo, cn, vehicle_name=vname, quiet=True)
        if ci is None:
            continue
        q = ci.pose.orientation
        pitch, roll, yaw = airsim.to_eularian_angles(q)
        cams[cn] = {"fov_deg": ci.fov, "position": [ci.pose.position.x_val, ci.pose.position.y_val,
                                                    ci.pose.position.z_val],
                    "pitch_deg": math.degrees(pitch), "roll_deg": math.degrees(roll),
                    "yaw_deg": math.degrees(yaw)}
    report["cameras"] = cams
    target = cfg.get("camera_name", "bottom_center")
    if target not in cams:
        P.append(f"Configured camera '{target}' not found. Available: {list(cams)}")
    else:
        # pitch here is world-frame (includes vehicle attitude); near -90 means looking down
        if cams[target]["pitch_deg"] > -80 and cfg.get("force_camera_pitch_deg") is None:
            W.append(f"Camera '{target}' pitch is {cams[target]['pitch_deg']:.1f} deg (not nadir). "
                     "Set force_camera_pitch_deg: -90 in config.json or use 'bottom_center'.")

    # ---------------------------------------------------------- test image
    if target in cams:
        reqs = [airsim.ImageRequest(target, airsim.ImageType.Scene, False, False),
                airsim.ImageRequest(target, airsim.ImageType.DepthPlanar, True, False)]
        resp, e = C.safe_call(client.simGetImages, reqs, vehicle_name=vname, label="simGetImages")
        if resp:
            r0, r1 = resp[0], resp[1]
            n = len(r0.image_data_uint8) if r0.image_data_uint8 is not None else 0
            report["test_image"] = {"rgb_w": r0.width, "rgb_h": r0.height,
                                    "rgb_channels": (n // max(1, r0.width * r0.height)),
                                    "depth_w": r1.width, "depth_h": r1.height,
                                    "depth_values": len(r1.image_data_float or [])}
            if r0.width == 0:
                P.append("simGetImages returned an empty RGB image (camera disabled / CaptureSettings?).")
            if not r1.image_data_float:
                W.append("Depth (DepthPlanar float) image empty.")
            else:
                import numpy as np
                d = np.array(r1.image_data_float, dtype=np.float32)
                report["test_image"]["depth_center_m"] = float(d.reshape(r1.height, r1.width)[r1.height // 2, r1.width // 2])
        else:
            P.append(f"simGetImages failed: {e}")

    # ---------------------------------------------------------- detection API
    det_cfg = cfg.get("detection", {})
    if target in cams and det_cfg.get("enabled", True):
        it = C.image_type_id(airsim, det_cfg.get("image_type", "Scene"))
        _, e = C.safe_call(client.simClearDetectionMeshNames, target, it, vehicle_name=vname,
                           label="simClearDetectionMeshNames")
        for m in det_cfg.get("filter_mesh_names", []):
            C.safe_call(client.simAddDetectionFilterMeshName, target, it, m, vehicle_name=vname,
                        label="simAddDetectionFilterMeshName")
        C.safe_call(client.simSetDetectionFilterRadius, target, it,
                    int(det_cfg.get("filter_radius_m", 200) * 100), vehicle_name=vname,
                    label="simSetDetectionFilterRadius")
        dets, e = C.safe_call(client.simGetDetections, target, it, vehicle_name=vname, label="simGetDetections")
        report["detection_api"] = {"supported": e is None, "error": e,
                                   "n_detections_now": len(dets or []),
                                   "sample_names": [d.name for d in (dets or [])[:10]],
                                   "source_label": C.SRC_API, "note": C.SOURCE_NOTES[C.SRC_API]}
        if e is not None:
            P.append("simGetDetections not supported by this server (AirSim < 1.6?). "
                     "Set detection.enabled=false; ground truth still works.")
        elif not dets:
            W.append("simGetDetections returned 0 boxes from the current pose. Normal if on the ground; "
                     "otherwise check detection.filter_mesh_names against the names listed below.")

    # ---------------------------------------------------------- scene objects
    gt = cfg.get("ground_truth", {})
    found = {}
    for rx in gt.get("object_regex", []):
        names, e = C.safe_call(client.simListSceneObjects, rx, label=f"simListSceneObjects({rx})", default=[])
        found[rx] = {"count": len(names or []), "sample": (names or [])[:15], "error": e}
    report["scene_objects"] = found
    if found and all(v["count"] == 0 for v in found.values()):
        W.append("No scene objects match ground_truth.object_regex. Discover the map's vehicle actor "
                 "names with: python check_connection.py --list-objects \".*\"  then edit "
                 "ground_truth.object_regex and detection.filter_mesh_names in config.json.")
        allnames, _ = C.safe_call(client.simListSceneObjects, ".*", quiet=True, default=[])
        report["scene_objects_all_sample"] = (allnames or [])[:200]
        report["scene_objects_all_count"] = len(allnames or [])

    # ---------------------------------------------------------- sensors
    sensors = {}
    for vn, vs in (settings.get("Vehicles") or {}).items():
        for sn, sd in (vs.get("Sensors") or {}).items():
            sensors[f"{vn}/{sn}"] = {"type": SENSOR_TYPE_NAMES.get(sd.get("SensorType"), sd.get("SensorType")),
                                     "enabled": sd.get("Enabled", True)}
    probes = {"Imu": client.getImuData, "Gps": client.getGpsData,
              "Barometer": client.getBarometerData, "Magnetometer": client.getMagnetometerData}
    live = {}
    for k, fn in probes.items():
        val, e = C.safe_call(fn, vehicle_name=vname, quiet=True)
        live[k] = "ok" if e is None else e
    report["sensors_in_settings"] = sensors
    report["default_sensor_probe"] = live

    # ---------------------------------------------------------- write
    path = os.path.join(out, "connection_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n================ AirSim connection summary ================")
    print(f"Python {report['python']['version']}  airsim pkg {report['airsim_client_package']}")
    print(f"RPC versions: {report['rpc_versions']}")
    print(f"SimMode: {sim_mode}")
    print(f"Vehicles: {vehicles}")
    for cn, c in cams.items():
        print(f"  camera {cn:>14}: fov {c['fov_deg']:.1f} deg, pitch {c['pitch_deg']:.1f} deg")
    if "test_image" in report:
        print(f"Test image: {report['test_image']}")
    if "detection_api" in report:
        print(f"Detection API: supported={report['detection_api']['supported']}, "
              f"boxes now={report['detection_api']['n_detections_now']}")
    for rx, v in found.items():
        print(f"Scene objects '{rx}': {v['count']}  e.g. {v['sample'][:5]}")
    print(f"Sensors (settings.json): {sensors or 'none declared (defaults apply)'}")
    for w in W:
        print(f"[WARN] {w}")
    for p in P:
        print(f"[PROBLEM] {p}")
    print(f"\nFull report: {os.path.abspath(path)}")
    print("RESULT:", "OK - ready for capture_experiment.py" if not P else "FIX THE PROBLEMS ABOVE")
    sys.exit(0 if not P else 1)


if __name__ == "__main__":
    main()
