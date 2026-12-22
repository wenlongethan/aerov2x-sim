"""Stage 2 - capture nadir RGB + depth + detections + ground truth at several altitudes.

Simulation only. Nothing connects or flies on import; the script has to be started explicitly.
The synchronisation fields were added after the hackathon and have been tested with a fake
client only, not against a running AirSim.

Usage (Windows, from this folder, AirSim running):
    python check_connection.py            # first, once
    python capture_experiment.py
    python capture_experiment.py --altitudes 25 40 55 80 --frames 12 --config config.json

Output: <output_dir>/<run_id>/
    run_info.json          versions, settings, camera info, config
    config_used.json       exact config of this run
    frames.csv             one row per captured frame (pose, altitude, counts)
    gt_objects.csv         source = SIM_GROUND_TRUTH      (simGetObjectPose + projection)
    airsim_detections.csv  source = AIRSIM_DETECTION_API  (simGetDetections; NOT a CV model)
    cv_detections.csv      source = CV_MODEL_INFERENCE    (only if cv_model.enabled)
    images/alt_XXX/        rgb_*.png, depth_*.npy (float32 metres), depth_vis_*.png

Depth is captured once per altitude and reused for the later frames (see frames.csv: depth_reused,
depth_source_frame, depth_timestamp_ns). sync_valid tells whether RGB and LiDAR are close enough in
time to be paired; it does not mean that the sensors are strictly synchronised.

The UAV flies (flight.mode = "fly") or is teleported (flight.mode = "teleport",
also works in ComputerVision SimMode). Altitude is measured both from the vehicle
pose (relative to ground_z_ned_m) and from the depth image centre.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import numpy as np

import common as C
from sync_table import SYNC_THRESHOLD_S, sync_fields
from cv_hook import CV_FIELDS, CVModel, rows_from_predictions

FRAME_FIELDS = ["run_id", "altitude_target_m", "frame_idx", "timestamp_ns",
                "vehicle_x_ned", "vehicle_y_ned", "vehicle_z_ned", "altitude_agl_pose_m",
                "altitude_agl_depth_m", "cam_x_ned", "cam_y_ned", "cam_z_ned",
                "cam_pitch_deg", "cam_roll_deg", "cam_yaw_deg", "cam_hfov_deg", "img_w", "img_h",
                "rgb_path", "depth_path", "seg_path",
                "n_gt_listed", "n_gt_in_fov", "n_gt_in_fov_unoccluded",
                "n_api_detections", "api_error", "cv_enabled", "n_cv_detections",
                "lidar_timestamp_ns", "rgb_lidar_dt_s", "sync_valid", "depth_timestamp_ns", "depth_source_frame", "depth_reused"]
GT_FIELDS = ["source", "run_id", "altitude_target_m", "frame_idx", "object_name",
             "gt_x_ned", "gt_y_ned", "gt_z_ned", "gt_rel_forward_m", "gt_rel_right_m", "gt_rel_down_m",
             "gt_horizontal_dist_m", "gt_u_px", "gt_v_px", "gt_in_fov", "gt_depth_at_pixel_m",
             "gt_unoccluded_depth_check", "gt_expected_len_px", "gt_expected_wid_px",
             "gt_expected_area_px"]
API_FIELDS = ["source", "run_id", "altitude_target_m", "frame_idx", "object_name",
              "api_xmin", "api_ymin", "api_xmax", "api_ymax", "api_w_px", "api_h_px", "api_area_px",
              "api_cx_px", "api_cy_px", "api_rel_x_m", "api_rel_y_m", "api_rel_z_m", "api_rel_dist_m",
              "api_box3d_min", "api_box3d_max", "api_lat", "api_lon", "api_alt"]


class CsvSink:
    def __init__(self, path, fields):
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        self.w.writeheader()

    def write(self, rows):
        if isinstance(rows, dict):
            rows = [rows]
        self.w.writerows(rows)
        self.f.flush()

    def close(self):
        self.f.close()


def decode_rgb(resp):
    if resp is None or resp.width == 0:
        return None
    buf = np.frombuffer(resp.image_data_uint8, dtype=np.uint8)
    ch = buf.size // (resp.width * resp.height)
    img = buf.reshape(resp.height, resp.width, ch)
    return img[:, :, :3].copy() if ch >= 3 else img


def decode_depth(resp):
    if resp is None or resp.width == 0 or not resp.image_data_float:
        return None
    return np.asarray(resp.image_data_float, dtype=np.float32).reshape(resp.height, resp.width)


def depth_vis(depth, max_m=150.0):
    d = np.clip(np.nan_to_num(depth, nan=max_m, posinf=max_m), 0, max_m)
    return (255 - d / max_m * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--altitudes", type=float, nargs="+", default=None, help="override altitudes_m")
    ap.add_argument("--frames", type=int, default=None, help="override capture.frames_per_altitude")
    ap.add_argument("--vehicle", default=None, help="override vehicle_name")
    ap.add_argument("--camera", default=None, help="override camera_name")
    ap.add_argument("--teleport", action="store_true", help="set pose directly instead of flying")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    cfg = C.load_config(args.config)
    if args.altitudes:
        cfg["altitudes_m"] = args.altitudes
    if args.frames:
        cfg.setdefault("capture", {})["frames_per_altitude"] = args.frames
    if args.vehicle is not None:
        cfg["vehicle_name"] = args.vehicle
    if args.camera:
        cfg["camera_name"] = args.camera
    if args.teleport:
        cfg.setdefault("flight", {})["mode"] = "teleport"

    vname = cfg.get("vehicle_name", "")
    cam = cfg.get("camera_name", "bottom_center")
    cap = cfg.get("capture", {})
    fl = cfg.get("flight", {})
    det = cfg.get("detection", {})
    gtc = cfg.get("ground_truth", {})
    an = cfg.get("analysis", {})
    ground_z = float(cfg.get("ground_z_ned_m", 0.0))
    ref_L = float(an.get("reference_object_length_m", 4.5))
    ref_W = float(an.get("reference_object_width_m", 1.8))
    occl_tol = float(gtc.get("occlusion_depth_tolerance_m", 3.0))

    airsim, client = C.connect(cfg)

    # -------------------------------------------------------- run folder
    run_id = args.run_id or f"airsim_{C.now_tag()}"
    out = os.path.join(cfg.get("output_dir", "runs"), run_id)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    with open(os.path.join(out, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in cfg.items() if not k.startswith("_config")}, f, indent=2)

    ci, e = C.safe_call(client.simGetCameraInfo, cam, vehicle_name=vname, label="simGetCameraInfo")
    if ci is None:
        C.die(f"Camera '{cam}' not available on vehicle '{vname}'. Run check_connection.py.")
    settings_txt, _ = C.safe_call(client.getSettingsString, quiet=True, default="")
    sv, _ = C.safe_call(client.getServerVersion, quiet=True)
    run_info = {
        "run_id": run_id, "synthetic": False, "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "airsim_client_package": getattr(airsim, "__version__", None), "rpc_server_version": sv,
        "vehicle_name": vname, "camera_name": cam, "camera_info_at_start": C.obj_to_dict(ci),
        "settings_json": settings_txt, "sources": C.SOURCE_NOTES,
        "notes": "Altitudes are AGL relative to ground_z_ned_m unless altitude_agl_depth_m is used.",
    }

    # -------------------------------------------------------- camera / detection setup
    if cfg.get("force_camera_pitch_deg") is not None:
        p = math.radians(float(cfg["force_camera_pitch_deg"]))
        C.safe_call(client.simSetCameraPose, cam,
                    airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(p, 0, 0)),
                    vehicle_name=vname, label="simSetCameraPose")
        C.info(f"Camera '{cam}' pitch forced to {cfg['force_camera_pitch_deg']} deg (relative to vehicle).")

    api_ok = bool(det.get("enabled", True))
    det_it = C.image_type_id(airsim, det.get("image_type", "Scene"))
    if api_ok:
        _, e = C.safe_call(client.simClearDetectionMeshNames, cam, det_it, vehicle_name=vname,
                           label="simClearDetectionMeshNames")
        if e is not None:
            C.warn("Detection API unavailable on this server -> airsim_detections.csv will be empty.")
            api_ok = False
        else:
            for m in det.get("filter_mesh_names", []):
                C.safe_call(client.simAddDetectionFilterMeshName, cam, det_it, m, vehicle_name=vname)
            C.safe_call(client.simSetDetectionFilterRadius, cam, det_it,
                        int(float(det.get("filter_radius_m", 200)) * 100), vehicle_name=vname)
            r = float(det.get("filter_radius_m", 200))
            if r < max(cfg["altitudes_m"]) * 1.5:
                C.warn(f"detection.filter_radius_m={r} is small for altitude {max(cfg['altitudes_m'])} m; "
                       "objects at the image edge may be filtered out by distance, not visibility.")

    # -------------------------------------------------------- ground-truth object list
    gt_names = []
    for rx in gtc.get("object_regex", []):
        names, _ = C.safe_call(client.simListSceneObjects, rx, label=f"simListSceneObjects({rx})", default=[])
        gt_names += names or []
    gt_names = list(dict.fromkeys(gt_names))[: int(gtc.get("max_objects", 300))]
    C.info(f"{len(gt_names)} ground-truth objects matched {gtc.get('object_regex')}")
    if not gt_names:
        C.warn("No ground-truth objects found: gt_objects.csv will be empty. "
               "Use check_connection.py --list-objects \".*\" to find actor names.")
    run_info["gt_object_names"] = gt_names

    # ---- Task 2 extension: label vehicles in segmentation (camera + LiDAR) and log LiDAR
    VEH_SEG_ID = 200
    lidar_name = cfg.get("lidar_name", "")
    C.safe_call(client.simSetSegmentationObjectID, ".*", 0, True, label="seg reset", quiet=True)
    n_seg = 0
    for rx in gtc.get("object_regex", []):
        ok, _ = C.safe_call(client.simSetSegmentationObjectID, rx, VEH_SEG_ID, True, quiet=True)
        n_seg += int(bool(ok))
    C.info(f"Segmentation: vehicles ({gtc.get('object_regex')}) -> ID {VEH_SEG_ID}, everything else -> 0")
    cv = CVModel(cfg)
    run_info["cv_model"] = {"enabled": cv.enabled, "name": cv.name if cv.enabled else None}
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, default=str)

    sinks = {"frames": CsvSink(os.path.join(out, "frames.csv"), FRAME_FIELDS),
             "gt": CsvSink(os.path.join(out, "gt_objects.csv"), GT_FIELDS),
             "api": CsvSink(os.path.join(out, "airsim_detections.csv"), API_FIELDS)}
    if cv.enabled:
        sinks["cv"] = CsvSink(os.path.join(out, "cv_detections.csv"), CV_FIELDS)
    LIDAR_FIELDS = ["run_id", "altitude_target_m", "frame_idx", "timestamp_ns", "lidar_name", "n_points",
                    "n_points_vehicle", "n_vehicle_objects_hit", "points_path", "pose_x_ned", "pose_y_ned", "pose_z_ned"]
    if lidar_name:
        sinks["lidar"] = CsvSink(os.path.join(out, "lidar_frames.csv"), LIDAR_FIELDS)

    # -------------------------------------------------------- flight helpers
    mode = fl.get("mode", "fly")
    vel = float(fl.get("velocity_m_s", 5.0))
    tmo = float(fl.get("move_timeout_s", 60))
    start_pose, _ = C.safe_call(client.simGetVehiclePose, vehicle_name=vname, label="simGetVehiclePose")
    hx, hy = (cfg["hover_xy_ned_m"] if cfg.get("hover_xy_ned_m") else
              (start_pose.position.x_val, start_pose.position.y_val) if start_pose else (0.0, 0.0))

    def goto_altitude(alt):
        z = ground_z - float(alt)
        if mode == "teleport":
            pose = airsim.Pose(airsim.Vector3r(hx, hy, z), airsim.to_quaternion(0, 0, 0))
            C.safe_call(client.simSetVehiclePose, pose, True, vehicle_name=vname, label="simSetVehiclePose")
        else:
            C.info(f"Flying to {alt} m AGL (z_ned={z:.1f}) at {vel} m/s ...")
            fut, e = C.safe_call(client.moveToPositionAsync, hx, hy, z, vel, tmo, vehicle_name=vname,
                                 label="moveToPositionAsync")
            if fut is not None:
                C.safe_call(fut.join, label="moveToPositionAsync.join")
            h, _ = C.safe_call(client.hoverAsync, vehicle_name=vname, quiet=True)
            if h is not None:
                C.safe_call(h.join, quiet=True)
        time.sleep(float(fl.get("settle_time_s", 3.0)))

    if mode == "fly":
        C.safe_call(client.enableApiControl, True, vehicle_name=vname, label="enableApiControl")
        C.safe_call(client.armDisarm, True, vehicle_name=vname, label="armDisarm")
        st, _ = C.safe_call(client.getMultirotorState, vehicle_name=vname, quiet=True)
        if st is None or st.landed_state == airsim.LandedState.Landed:
            C.info("Taking off ...")
            fut, _ = C.safe_call(client.takeoffAsync, vehicle_name=vname, label="takeoffAsync")
            if fut is not None:
                C.safe_call(fut.join)

    # Scene (+ Segmentation) every frame; float depth only on frame 0 of each altitude, because decoding a
    # float image through msgpack-python takes ~20 s per request on this machine. The drone hovers over a
    # static scene, so frame-0 depth is reused for the occlusion check of frames 1..N (depth_reused in frames.csv).
    # LiDAR is read directly after the RGB image and before the slow depth request. The hackathon version read it
    # after depth, which put 10 to 18 s between RGB and LiDAR in the first frame of every altitude.
    reqs = [airsim.ImageRequest(cam, airsim.ImageType.Scene, False, False)]
    if cap.get("save_segmentation", False):
        reqs.append(airsim.ImageRequest(cam, airsim.ImageType.Segmentation, False, False))
    depth_req = airsim.ImageRequest(cam, C.image_type_id(airsim, cap.get("depth_image_type", "DepthPlanar")), True, False)

    depth0, depth_ts, depth_src = None, "", ""
    n_frames = int(cap.get("frames_per_altitude", 10))
    interval = float(cap.get("frame_interval_s", 0.5))
    import cv2

    try:
        for alt in cfg["altitudes_m"]:
            goto_altitude(alt)
            ci, _ = C.safe_call(client.simGetCameraInfo, cam, vehicle_name=vname, quiet=True)
            hfov = float(ci.fov) if ci is not None else 90.0
            adir = os.path.join(out, "images", f"alt_{int(round(alt)):03d}")
            os.makedirs(adir, exist_ok=True)
            for k in range(n_frames):
                resp, e = C.safe_call(client.simGetImages, reqs, vehicle_name=vname, label="simGetImages")
                if not resp:
                    C.warn(f"No images at {alt} m frame {k}; skipping frame.")
                    time.sleep(interval)
                    continue
                rgb = decode_rgb(resp[0])
                ld = None
                if lidar_name:
                    ld, _ = C.safe_call(client.getLidarData, lidar_name, vehicle_name=vname, quiet=True)
                if k == 0 and cap.get("save_depth", True):
                    dr, _ = C.safe_call(client.simGetImages, [depth_req], vehicle_name=vname, label="depth")
                    depth0 = decode_depth(dr[0]) if dr else None
                    depth_ts, depth_src = (int(dr[0].time_stamp), k) if depth0 is not None else ("", "")
                    depth_fresh = depth0 is not None
                else:
                    depth_fresh = False
                depth = depth0 if cap.get("save_depth", True) else None
                W_, H_ = resp[0].width, resp[0].height
                cp, cq = resp[0].camera_position, resp[0].camera_orientation
                pitch, roll, yaw = airsim.to_eularian_angles(cq)
                vp, _ = C.safe_call(client.simGetVehiclePose, vehicle_name=vname, quiet=True)

                rel = lambda p: os.path.relpath(p, out).replace("\\", "/")
                rgb_p = depth_p = seg_p = ""
                if rgb is not None and cap.get("save_rgb", True):
                    rgb_p = os.path.join(adir, f"rgb_{k:03d}.png")
                    cv2.imwrite(rgb_p, rgb)  # AirSim uint8 Scene is BGR-ordered, as cv2 expects
                if depth is not None and depth_fresh:
                    depth_p = os.path.join(adir, f"depth_{k:03d}.npy")
                    np.save(depth_p, depth)
                    cv2.imwrite(os.path.join(adir, f"depth_vis_{k:03d}.png"), depth_vis(depth))
                if cap.get("save_segmentation", False) and len(resp) > 1:
                    seg = decode_rgb(resp[-1])
                    if seg is not None:
                        seg_p = os.path.join(adir, f"seg_{k:03d}.png")
                        cv2.imwrite(seg_p, seg)

                agl_depth = ""
                if depth is not None:
                    h, w = depth.shape
                    patch = depth[h // 2 - 5:h // 2 + 5, w // 2 - 5:w // 2 + 5]
                    agl_depth = float(np.nanmedian(patch))

                # ---------------- SOURCE 1: simulator ground truth
                f_px = (W_ / 2.0) / math.tan(math.radians(hfov) / 2.0)
                gt_rows, n_fov, n_vis = [], 0, 0
                for name in gt_names:
                    op, _ = C.safe_call(client.simGetObjectPose, name, quiet=True)
                    if op is None or op.containsNan():
                        continue
                    pw = [op.position.x_val, op.position.y_val, op.position.z_val]
                    u, v, xf, relc = C.project_world_point(
                        pw, [cp.x_val, cp.y_val, cp.z_val], [cq.w_val, cq.x_val, cq.y_val, cq.z_val], W_, H_, hfov)
                    in_fov = u is not None and 0 <= u < W_ and 0 <= v < H_
                    d_pix, unocc = "", ""
                    if in_fov and depth is not None:
                        dh, dw = depth.shape
                        d_pix = float(depth[min(dh - 1, int(v * dh / H_)), min(dw - 1, int(u * dw / W_))])
                        unocc = bool(d_pix >= xf - occl_tol)
                        n_vis += int(unocc)
                    n_fov += int(in_fov)
                    exp_L = ref_L * f_px / xf if xf > 0 else ""
                    exp_W = ref_W * f_px / xf if xf > 0 else ""
                    gt_rows.append({"source": C.SRC_GT, "run_id": run_id, "altitude_target_m": alt,
                                    "frame_idx": k, "object_name": name,
                                    "gt_x_ned": pw[0], "gt_y_ned": pw[1], "gt_z_ned": pw[2],
                                    "gt_rel_forward_m": relc[0], "gt_rel_right_m": relc[1],
                                    "gt_rel_down_m": relc[2],
                                    "gt_horizontal_dist_m": math.hypot(pw[0] - cp.x_val, pw[1] - cp.y_val),
                                    "gt_u_px": u, "gt_v_px": v, "gt_in_fov": in_fov,
                                    "gt_depth_at_pixel_m": d_pix, "gt_unoccluded_depth_check": unocc,
                                    "gt_expected_len_px": exp_L, "gt_expected_wid_px": exp_W,
                                    "gt_expected_area_px": exp_L * exp_W if exp_L != "" else ""})
                sinks["gt"].write(gt_rows)

                # ---------------- SOURCE 2: AirSim built-in detection API (not a CV model)
                api_rows, api_err = [], ""
                if api_ok:
                    dets, e = C.safe_call(client.simGetDetections, cam, det_it, vehicle_name=vname, quiet=True)
                    api_err = e or ""
                    for d in dets or []:
                        x0, y0, x1, y1 = d.box2D.min.x_val, d.box2D.min.y_val, d.box2D.max.x_val, d.box2D.max.y_val
                        rp = d.relative_pose.position
                        api_rows.append({"source": C.SRC_API, "run_id": run_id, "altitude_target_m": alt,
                                         "frame_idx": k, "object_name": d.name,
                                         "api_xmin": x0, "api_ymin": y0, "api_xmax": x1, "api_ymax": y1,
                                         "api_w_px": x1 - x0, "api_h_px": y1 - y0,
                                         "api_area_px": (x1 - x0) * (y1 - y0),
                                         "api_cx_px": (x0 + x1) / 2, "api_cy_px": (y0 + y1) / 2,
                                         "api_rel_x_m": rp.x_val, "api_rel_y_m": rp.y_val, "api_rel_z_m": rp.z_val,
                                         "api_rel_dist_m": math.sqrt(rp.x_val ** 2 + rp.y_val ** 2 + rp.z_val ** 2),
                                         "api_box3d_min": [d.box3D.min.x_val, d.box3D.min.y_val, d.box3D.min.z_val],
                                         "api_box3d_max": [d.box3D.max.x_val, d.box3D.max.y_val, d.box3D.max.z_val],
                                         "api_lat": d.geo_point.latitude, "api_lon": d.geo_point.longitude,
                                         "api_alt": d.geo_point.altitude})
                    sinks["api"].write(api_rows)

                # ---------------- SOURCE 3: real CV model (optional)
                n_cv = ""
                if cv.enabled:
                    cv_rows = rows_from_predictions(cv.predict(rgb), run_id, alt, k, cv.name)
                    sinks["cv"].write(cv_rows)
                    n_cv = len(cv_rows)

                if lidar_name:
                    if ld is not None and len(ld.point_cloud) >= 3:
                        pts = np.array(ld.point_cloud, dtype=np.float32).reshape(-1, 3)
                        segl = np.array(ld.segmentation, dtype=np.int32) if len(ld.segmentation) == len(pts) else np.zeros(len(pts), np.int32)
                        lp = os.path.join(adir, f"lidar_{k:03d}.npz")
                        np.savez_compressed(lp, xyz=pts, seg=segl)
                        vm = segl == VEH_SEG_ID
                        sinks["lidar"].write({"run_id": run_id, "altitude_target_m": alt, "frame_idx": k,
                                              "timestamp_ns": int(ld.time_stamp), "lidar_name": lidar_name,
                                              "n_points": len(pts), "n_points_vehicle": int(vm.sum()),
                                              "n_vehicle_objects_hit": "",
                                              "points_path": rel(lp), "pose_x_ned": ld.pose.position.x_val,
                                              "pose_y_ned": ld.pose.position.y_val, "pose_z_ned": ld.pose.position.z_val})
                vx = vp.position if vp is not None else None
                lidar_ts = int(ld.time_stamp) if ld is not None and len(ld.point_cloud) >= 3 else None
                sync = sync_fields(int(resp[0].time_stamp), lidar_ts, float(cap.get("sync_threshold_s", SYNC_THRESHOLD_S)))
                sinks["frames"].write({
                    "run_id": run_id, "altitude_target_m": alt, "frame_idx": k,
                    "timestamp_ns": int(resp[0].time_stamp),
                    "vehicle_x_ned": vx.x_val if vx else "", "vehicle_y_ned": vx.y_val if vx else "",
                    "vehicle_z_ned": vx.z_val if vx else "",
                    "altitude_agl_pose_m": (ground_z - vx.z_val) if vx else "",
                    "altitude_agl_depth_m": agl_depth,
                    "cam_x_ned": cp.x_val, "cam_y_ned": cp.y_val, "cam_z_ned": cp.z_val,
                    "cam_pitch_deg": math.degrees(pitch), "cam_roll_deg": math.degrees(roll),
                    "cam_yaw_deg": math.degrees(yaw), "cam_hfov_deg": hfov, "img_w": W_, "img_h": H_,
                    "rgb_path": rel(rgb_p) if rgb_p else "", "depth_path": rel(depth_p) if depth_p else "",
                    "seg_path": rel(seg_p) if seg_p else "",
                    "n_gt_listed": len(gt_names), "n_gt_in_fov": n_fov,
                    "n_gt_in_fov_unoccluded": n_vis if depth is not None else "",
                    "n_api_detections": len(api_rows) if api_ok else "", "api_error": api_err,
                    "cv_enabled": cv.enabled, "n_cv_detections": n_cv, **sync,
                    "depth_timestamp_ns": depth_ts if depth is not None else "", "depth_source_frame": depth_src if depth is not None else "",
                    "depth_reused": (not depth_fresh) if depth is not None else ""})
                print(f"  alt {alt:>5.1f} m  frame {k + 1}/{n_frames}  pitch {math.degrees(pitch):6.1f}  "
                      f"AGL(depth) {agl_depth if agl_depth == '' else round(agl_depth, 1)}  "
                      f"GT in FOV {n_fov}  API det {len(api_rows)}" + (f"  CV {n_cv}" if cv.enabled else ""))
                if abs(math.degrees(pitch) + 90) > 10 and k == 0:
                    C.warn("Camera is not looking straight down (pitch far from -90). Footprint / GSD "
                           "formulas assume nadir; set force_camera_pitch_deg: -90.")
                time.sleep(interval)
    except KeyboardInterrupt:
        C.warn("Interrupted by user; data captured so far is kept.")
    finally:
        for s in sinks.values():
            s.close()
        if mode == "fly" and fl.get("land_at_end", True):
            C.info("Landing ...")
            fut, _ = C.safe_call(client.landAsync, vehicle_name=vname, quiet=True)
            if fut is not None:
                C.safe_call(fut.join, quiet=True)
            C.safe_call(client.armDisarm, False, vehicle_name=vname, quiet=True)
            C.safe_call(client.enableApiControl, False, vehicle_name=vname, quiet=True)

    C.info(f"Done. Run folder: {os.path.abspath(out)}")
    C.info(f"Next: python analyze_results.py --run-dir {out}")


if __name__ == "__main__":
    main()
