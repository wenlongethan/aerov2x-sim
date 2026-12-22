"""Task 2 (b): which properties of detected entities can be extracted via the AirSim Python API?

Reads a run captured by capture_experiment.py (real AirSim data, nothing synthetic) and writes
<run-dir>/task2/:
    object_properties.csv        one row per (altitude, frame, API-detected vehicle): position, 3D size,
                                 distance, geo position, colour, speed, LiDAR hits; every column prefixed
                                 by its source
    lidar_per_object.csv         LiDAR points per vehicle (labelled by segmentation ID) per altitude
    lidar_summary.csv            LiDAR points on vehicles per altitude
    property_summary.csv         per altitude summary
    figT1_annotated_<alt>m.png   real RGB frame with simGetDetections boxes + extracted properties
    figT2_lidar_topdown.png      real LiDAR point clouds, vehicle points highlighted, per altitude
    figT3_lidar_points_per_vehicle.png
    figT4_bbox_vs_altitude.png   API 2D box size vs altitude with pinhole prediction

Sources (kept apart):
    SIM_GROUND_TRUTH        simGetObjectPose / segmentation IDs (exact simulator state)
    AIRSIM_DETECTION_API    simGetDetections (mesh-name filter on ground truth, NOT a CV model)
    SENSOR_MEASUREMENT      values computed from the simulated sensor output (RGB pixels, LiDAR points)
    THEORY                  pinhole-camera formula
"""
import argparse
import json
import math
import os

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VEH_SEG_ID = 200
BASIC_COLOURS = {  # name: RGB
    "white": (235, 235, 235), "silver/grey": (150, 150, 150), "black": (30, 30, 30), "red": (180, 30, 30),
    "blue": (40, 70, 170), "green": (40, 130, 60), "yellow": (220, 200, 40), "orange": (220, 120, 30),
    "brown/beige": (150, 110, 70),
}


def colour_name(rgb):
    """HSV rule: low saturation -> white / grey / black by brightness, else hue bucket."""
    import colorsys
    r, g, b = [float(x) / 255 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.28 or v < 0.15:
        return "white" if v > 0.75 else ("black" if v < 0.22 else "silver/grey")
    h *= 360
    for lim, name in [(15, "red"), (40, "orange"), (70, "yellow"), (170, "green"), (260, "blue"), (330, "purple"), (361, "red")]:
        if h < lim:
            return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    rd = a.run_dir
    out = os.path.join(rd, "task2")
    os.makedirs(out, exist_ok=True)
    frames = pd.read_csv(os.path.join(rd, "frames.csv"))
    api = pd.read_csv(os.path.join(rd, "airsim_detections.csv"))
    gt = pd.read_csv(os.path.join(rd, "gt_objects.csv"))
    lid = pd.read_csv(os.path.join(rd, "lidar_frames.csv")) if os.path.exists(os.path.join(rd, "lidar_frames.csv")) else None

    gt_names = set(gt.object_name.unique())
    # API filter "Car_*" also matches props such as Car_Porch_01: keep only GT-listed vehicles
    api = api[api.object_name.isin(gt_names)].copy()

    # ---------------- speed from ground-truth poses across frames (timestamps from frames.csv)
    ts = frames.set_index(["altitude_target_m", "frame_idx"]).timestamp_ns
    gt = gt.join(ts, on=["altitude_target_m", "frame_idx"])
    gt = gt.sort_values(["object_name", "timestamp_ns"])
    rows = []
    for name, g in gt.groupby("object_name"):
        p = g[["gt_x_ned", "gt_y_ned", "gt_z_ned"]].to_numpy()
        t = g.timestamp_ns.to_numpy() / 1e9
        v = np.full(len(g), np.nan)
        if len(g) > 1:
            d = np.linalg.norm(np.diff(p, axis=0), axis=1)
            dt = np.diff(t)
            vv = np.where(dt > 0, d / np.where(dt > 0, dt, 1), np.nan)
            v[1:] = vv
        rows.append(pd.Series(v, index=g.index))
    gt["gt_speed_m_s"] = pd.concat(rows)

    # ---------------- per detection properties
    recs = []
    lidar_cache = {}
    for (alt, k), dets in api.groupby(["altitude_target_m", "frame_idx"]):
        fr = frames[(frames.altitude_target_m == alt) & (frames.frame_idx == k)].iloc[0]
        rgb = cv2.imread(os.path.join(rd, fr.rgb_path)) if isinstance(fr.rgb_path, str) else None
        seg = cv2.imread(os.path.join(rd, fr.seg_path)) if isinstance(fr.seg_path, str) else None
        seg_bg = None
        if seg is not None:
            flat = seg.reshape(-1, 3)
            vals, cnt = np.unique(flat, axis=0, return_counts=True)
            seg_bg = vals[cnt.argmax()]
        for _, d in dets.iterrows():
            g = gt[(gt.altitude_target_m == alt) & (gt.frame_idx == k) & (gt.object_name == d.object_name)]
            g = g.iloc[0] if len(g) else None
            x0, y0, x1, y1 = [int(round(v)) for v in (d.api_xmin, d.api_ymin, d.api_xmax, d.api_ymax)]
            col = (np.nan, np.nan, np.nan)
            npx_mask = 0
            if rgb is not None:
                H, W = rgb.shape[:2]
                x0c, x1c, y0c, y1c = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
                if x1c > x0c and y1c > y0c:
                    crop = rgb[y0c:y1c, x0c:x1c]
                    if seg is not None:
                        m = np.any(seg[y0c:y1c, x0c:x1c] != seg_bg, axis=2)
                        npx_mask = int(m.sum())
                        pix = crop[m] if m.sum() >= 4 else crop.reshape(-1, 3)
                    else:
                        pix = crop.reshape(-1, 3)
                                    # apparent (rendered) colour: median of segmentation-masked vehicle pixels; cast shadows darken it
                    b, gg, r = np.median(pix, axis=0)
                    col = (r, gg, b)
            b3min = json.loads(d.api_box3d_min) if isinstance(d.api_box3d_min, str) else None
            b3max = json.loads(d.api_box3d_max) if isinstance(d.api_box3d_max, str) else None
            size = np.abs(np.array(b3max) - np.array(b3min)) if b3min and b3max else [np.nan] * 3
            recs.append({
                "altitude_target_m": alt, "frame_idx": k, "object_name": d.object_name,
                # SIM_GROUND_TRUTH
                "gt_x_ned_m": g.gt_x_ned if g is not None else np.nan,
                "gt_y_ned_m": g.gt_y_ned if g is not None else np.nan,
                "gt_z_ned_m": g.gt_z_ned if g is not None else np.nan,
                "gt_speed_m_s": g.gt_speed_m_s if g is not None else np.nan,
                "gt_horizontal_dist_m": g.gt_horizontal_dist_m if g is not None else np.nan,
                # AIRSIM_DETECTION_API
                "api_box2d_w_px": d.api_w_px, "api_box2d_h_px": d.api_h_px, "api_box2d_area_px": d.api_area_px,
                "api_rel_x_m": d.api_rel_x_m, "api_rel_y_m": d.api_rel_y_m, "api_rel_z_m": d.api_rel_z_m,
                "api_rel_dist_m": d.api_rel_dist_m,
                "api_box3d_dx_m": size[0], "api_box3d_dy_m": size[1], "api_box3d_dz_m": size[2],
                "api_lat": d.api_lat, "api_lon": d.api_lon, "api_alt_m": d.api_alt,
                # SENSOR_MEASUREMENT (from simulated RGB + segmentation pixels)
                "sensor_vehicle_pixels_seg": npx_mask,
                "sensor_colour_r": col[0], "sensor_colour_g": col[1], "sensor_colour_b": col[2],
                "sensor_colour_name": colour_name(col) if not np.isnan(col[0]) else "",
            })
    props = pd.DataFrame(recs)
    props.to_csv(os.path.join(out, "object_properties.csv"), index=False)

    # ---------------- LiDAR: points on vehicles (segmentation-labelled), assign to nearest GT vehicle
    lid_obj, lid_sum = [], []
    if lid is not None and len(lid):
        for _, L in lid.iterrows():
            z = np.load(os.path.join(rd, L.points_path))
            xyz, sg = z["xyz"], z["seg"]
            # SensorLocalFrame; drone hovers level with yaw ~0 -> world ~= sensor pose + point (documented approx.)
            w = xyz + np.array([L.pose_x_ned, L.pose_y_ned, L.pose_z_ned])
            vm = sg == VEH_SEG_ID
            g = gt[(gt.altitude_target_m == L.altitude_target_m) & (gt.frame_idx == L.frame_idx)]
            gp = g[["gt_x_ned", "gt_y_ned"]].to_numpy()
            hit = {}
            if vm.any() and len(gp):
                dd = np.linalg.norm(w[vm][:, None, :2] - gp[None, :, :], axis=2)
                idx = dd.argmin(axis=1)
                for j in np.unique(idx):
                    sel = idx == j
                    if dd[sel, j].min() > 6:
                        continue
                    pts = w[vm][sel]
                    nm = g.iloc[j].object_name
                    hit[nm] = len(pts)
                    lid_obj.append({"altitude_target_m": L.altitude_target_m, "frame_idx": L.frame_idx,
                                    "object_name": nm, "lidar_n_points": len(pts),
                                    "lidar_centroid_x_m": pts[:, 0].mean(), "lidar_centroid_y_m": pts[:, 1].mean(),
                                    "lidar_top_z_m": pts[:, 2].min(),
                                    "lidar_extent_x_m": np.ptp(pts[:, 0]), "lidar_extent_y_m": np.ptp(pts[:, 1]),
                                    "gt_x_ned_m": g.iloc[j].gt_x_ned, "gt_y_ned_m": g.iloc[j].gt_y_ned,
                                    "centroid_err_m": float(np.hypot(pts[:, 0].mean() - g.iloc[j].gt_x_ned,
                                                                     pts[:, 1].mean() - g.iloc[j].gt_y_ned))})
            lid_sum.append({"altitude_target_m": L.altitude_target_m, "frame_idx": L.frame_idx,
                            "lidar_n_points": int(L.n_points), "lidar_n_points_vehicle": int(vm.sum()),
                            "lidar_n_vehicles_hit": len(hit)})
            lidar_cache.setdefault(L.altitude_target_m, (w, vm))
    lo = pd.DataFrame(lid_obj)
    ls = pd.DataFrame(lid_sum)
    lo.to_csv(os.path.join(out, "lidar_per_object.csv"), index=False)
    ls.to_csv(os.path.join(out, "lidar_summary.csv"), index=False)

    # ---------------- per altitude summary
    S = []
    for alt, p in props.groupby("altitude_target_m"):
        fr = frames[frames.altitude_target_m == alt]
        s = {"altitude_target_m": alt, "n_frames": len(fr),
             "agl_depth_m_mean": fr.altitude_agl_depth_m.mean(),
             "gt_vehicles_in_fov_mean": fr.n_gt_in_fov.mean(),
             "gt_vehicles_in_fov_unoccluded_mean": pd.to_numeric(fr.n_gt_in_fov_unoccluded, errors="coerce").mean(),
             "api_vehicle_boxes_per_frame_mean": p.groupby("frame_idx").size().reindex(fr.frame_idx, fill_value=0).mean(),
             "api_box_area_px_median": p.api_box2d_area_px.median(),
             "api_box_long_side_px_median": np.maximum(p.api_box2d_w_px, p.api_box2d_h_px).median(),
             "api_box3d_length_m_median": np.maximum(p.api_box3d_dx_m, p.api_box3d_dy_m).median(),
             "sensor_vehicle_pixels_seg_median": p.sensor_vehicle_pixels_seg.median(),
             "gt_speed_m_s_max": p.gt_speed_m_s.max(),
             "colour_extracted_share": (p.sensor_colour_name != "").mean()}
        if len(ls):
            l = ls[ls.altitude_target_m == alt]
            s.update({"lidar_points_total_mean": l.lidar_n_points.mean(),
                      "lidar_points_on_vehicles_mean": l.lidar_n_points_vehicle.mean(),
                      "lidar_vehicles_hit_mean": l.lidar_n_vehicles_hit.mean()})
        if len(lo):
            o = lo[lo.altitude_target_m == alt]
            s.update({"lidar_points_per_hit_vehicle_median": o.lidar_n_points.median(),
                      "lidar_centroid_err_m_median": o.centroid_err_m.median()})
        S.append(s)
    summ = pd.DataFrame(S)
    summ.to_csv(os.path.join(out, "property_summary.csv"), index=False)
    print(summ.T.to_string())

    # ---------------- figures
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    for alt in sorted(props.altitude_target_m.unique()):
        fr = frames[(frames.altitude_target_m == alt) & (frames.frame_idx == 0)].iloc[0]
        img = cv2.imread(os.path.join(rd, fr.rgb_path))
        p = props[(props.altitude_target_m == alt) & (props.frame_idx == 0)]
        for _, d in api[(api.altitude_target_m == alt) & (api.frame_idx == 0)].iterrows():
            q = p[p.object_name == d.object_name].iloc[0]
            cv2.rectangle(img, (int(d.api_xmin), int(d.api_ymin)), (int(d.api_xmax), int(d.api_ymax)), (0, 140, 255), 2)
            txt = f"{d.object_name} {q.sensor_colour_name} d={q.api_rel_dist_m:.0f}m"
            cv2.putText(img, txt, (int(d.api_xmin), max(12, int(d.api_ymin) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (int(d.api_xmin), max(12, int(d.api_ymin) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"AirSimNH, real capture, {alt:.0f} m AGL, bottom camera {img.shape[1]}x{img.shape[0]} | "
                         f"orange boxes = simGetDetections (sim annotation, not a CV model)",
                    (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, f"figT1_annotated_{int(alt):03d}m.png"), img)

    if lidar_cache:
        alts = sorted(lidar_cache)
        fig, axs = plt.subplots(1, len(alts), figsize=(4 * len(alts), 4.2))
        axs = np.atleast_1d(axs)
        for ax, alt in zip(axs, alts):
            w, vm = lidar_cache[alt]
            ax.scatter(w[~vm, 1], w[~vm, 0], s=0.3, c="#9aa0a6", label="other points")
            ax.scatter(w[vm, 1], w[vm, 0], s=2, c="#f47230", label="vehicle points (seg ID)")
            ax.set_title(f"{alt:.0f} m: {int(vm.sum())} of {len(vm)} pts on vehicles")
            ax.set_xlabel("East / y_NED (m)")
            ax.set_aspect("equal")
            ax.set_xlim(-80, 80); ax.set_ylim(-80, 80)
        axs[0].set_ylabel("North / x_NED (m)")
        axs[0].legend(loc="lower left", fontsize=8, markerscale=4)
        fig.suptitle("Simulated 32-channel LiDAR (AirSim getLidarData), one sweep per altitude, top view")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figT2_lidar_topdown.png"), bbox_inches="tight")
        plt.close(fig)

    if len(lo):
        fig, ax = plt.subplots(figsize=(6, 4))
        g = lo.groupby("altitude_target_m").lidar_n_points
        ax.plot(g.median().index, g.median().values, "o-", c="#f47230", label="median points per hit vehicle")
        ax2 = ax.twinx()
        ls_g = ls.groupby("altitude_target_m").lidar_n_vehicles_hit.mean()
        ax2.plot(ls_g.index, ls_g.values, "s--", c="#257de0", label="vehicles hit per sweep")
        ax.set_xlabel("UAV altitude AGL (m)"); ax.set_ylabel("LiDAR points per vehicle")
        ax2.set_ylabel("vehicles hit per sweep")
        ax.set_title("Simulated LiDAR returns on vehicles vs altitude")
        fig.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figT3_lidar_points_per_vehicle.png"), bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ls_ = np.maximum(props.api_box2d_w_px, props.api_box2d_h_px)
    ax.scatter(props.altitude_target_m + np.random.default_rng(0).uniform(-1, 1, len(props)), ls_, s=8, alpha=0.4, c="#f47230",
               label="simGetDetections box long side (sim annotation)")
    W = frames.img_w.iloc[0]
    hf = frames.cam_hfov_deg.iloc[0]
    hs = np.linspace(20, 85, 100)
    f = (W / 2) / math.tan(math.radians(hf) / 2)
    ax.plot(hs, 4.5 * f / hs, c="#666666", label="theory: 4.5 m car, pinhole, nadir")
    ax.set_xlabel("UAV altitude AGL (m)"); ax.set_ylabel("pixels")
    ax.set_title(f"Vehicle size in image vs altitude ({W} px wide, HFOV {hf:.0f} deg)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figT4_bbox_vs_altitude.png"), bbox_inches="tight")
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    main()
