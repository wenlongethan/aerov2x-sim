"""Task 2 follow-up: can SPEED be extracted in AirSim? (simulation only, AirSimNH)

Nothing connects or flies on import; start it explicitly with  python speed_experiment.py

AirSimNH's parked cars are static props (simSetObjectPose returns False on them), so:
 Part A: spawn a movable car mesh (asset 'Car_01', simSpawnObject) and move it with simSetObjectPose at a
         scripted constant speed while the UAV hovers at 40 m. Estimate its speed three ways:
           GT   - difference of simGetObjectPose over sim time
           API  - difference of simGetDetections relative_pose over sim time
           IMG  - difference of the simGetDetections 2D box centre (px) x GSD over sim time
         The motion is scripted by us (teleport per step): the point is whether speed is recoverable.
 Part B: the UAV flies horizontally at a commanded 3 m/s; its speed from getMultirotorState() kinematics
         vs from pose differences.
Outputs: runs/speed_test/{car_speed.csv, uav_speed.csv, speed_summary.csv, figS1_speed.png, rgb_*.png}
"""
import math
import os
import time

import numpy as np
import pandas as pd

from speed_math import step_speeds

OUT = "runs/speed_test"
CAM = "bottom_center"
V_CMD = 5.0       # scripted car speed, m/s
ALT = 40.0

def main():
    import airsim
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)

    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    c.enableApiControl(True)
    c.armDisarm(True)
    c.moveToPositionAsync(0, 0, -ALT, 5, timeout_sec=40).join()
    c.hoverAsync().join()
    time.sleep(2)


    def simt():
        return c.getMultirotorState().timestamp / 1e9


    # ---------------- Part A: moving car
    name = c.simSpawnObject("MovingCar_T2", "Car_01",
                            airsim.Pose(airsim.Vector3r(-18, 4, 0.2), airsim.to_quaternion(0, 0, 0)),
                            airsim.Vector3r(1, 1, 1), False)
    print("spawned", name)
    c.simClearDetectionMeshNames(CAM, 0)
    c.simAddDetectionFilterMeshName(CAM, 0, "MovingCar*")
    c.simSetDetectionFilterRadius(CAM, 0, 20000)
    ci = c.simGetCameraInfo(CAM)
    img0 = c.simGetImages([airsim.ImageRequest(CAM, 0, False, False)])[0]
    W, H = img0.width, img0.height
    f_px = (W / 2) / math.tan(math.radians(ci.fov) / 2)
    cam_z = ci.pose.position.z_val

    rows = []
    t0 = simt()
    x0, y0 = -18.0, 4.0
    k = 0
    while True:
        t = simt() - t0
        x = x0 + V_CMD * t
        if x > 18:
            break
        c.simSetObjectPose(name, airsim.Pose(airsim.Vector3r(x, y0, 0.2), airsim.to_quaternion(0, 0, 0)), True)
        ts = simt()
        gp = c.simGetObjectPose(name).position
        dets = c.simGetDetections(CAM, 0)
        d = dets[0] if dets else None
        r = {"t_s": ts - t0, "cmd_x": x, "gt_x": gp.x_val, "gt_y": gp.y_val, "gt_z": gp.z_val}
        if d is not None:
            r.update({"api_rel_x": d.relative_pose.position.x_val, "api_rel_y": d.relative_pose.position.y_val,
                      "api_rel_z": d.relative_pose.position.z_val,
                      "api_cx": (d.box2D.min.x_val + d.box2D.max.x_val) / 2,
                      "api_cy": (d.box2D.min.y_val + d.box2D.max.y_val) / 2})
        if k % 6 == 0:
            im = c.simGetImages([airsim.ImageRequest(CAM, 0, False, False)])[0]
            a = np.frombuffer(im.image_data_uint8, np.uint8).reshape(im.height, im.width, 3).copy()
            if d is not None:
                cv2.rectangle(a, (int(d.box2D.min.x_val), int(d.box2D.min.y_val)),
                              (int(d.box2D.max.x_val), int(d.box2D.max.y_val)), (0, 140, 255), 2)
            cv2.imwrite(os.path.join(OUT, f"rgb_{k:03d}.png"), a)
        rows.append(r)
        k += 1
    c.simDestroyObject(name)
    car = pd.DataFrame(rows)
    H_cam_to_car = float(np.nanmedian(-(cam_z - car.gt_z))) if len(car) else ALT
    gsd = H_cam_to_car / f_px  # m per px at the car's height (nadir pinhole)


    def speed(df, cols):
        v, bad = step_speeds(df.t_s, df[cols])      # rejected intervals are NaN
        for b in bad:
            print("rejected interval", cols, b)
        return v


    car_ok = car.dropna()
    v_gt = speed(car, ["gt_x", "gt_y"])
    v_api = speed(car_ok, ["api_rel_x", "api_rel_y", "api_rel_z"])
    v_img = speed(car_ok, ["api_cx", "api_cy"]) * gsd
    # regression over whole track (robust to per-step jitter)
    fit = lambda tt, xx: np.polyfit(tt, xx, 1)[0]
    car.to_csv(os.path.join(OUT, "car_speed.csv"), index=False)

    # ---------------- Part B: UAV own speed
    c.moveToPositionAsync(-15, 0, -ALT, 3, timeout_sec=30).join()
    c.hoverAsync().join()
    time.sleep(1)
    fut = c.moveToPositionAsync(15, 0, -ALT, 3.0, timeout_sec=30)
    ur = []
    for i in range(60):
        s = c.getMultirotorState()
        ur.append({"t_s": s.timestamp / 1e9, "x": s.kinematics_estimated.position.x_val,
                   "y": s.kinematics_estimated.position.y_val,
                   "vx": s.kinematics_estimated.linear_velocity.x_val,
                   "vy": s.kinematics_estimated.linear_velocity.y_val,
                   "vz": s.kinematics_estimated.linear_velocity.z_val})
        time.sleep(0.15)
    fut.join()
    c.moveToPositionAsync(0, 0, -ALT, 3, timeout_sec=30).join()
    c.hoverAsync().join()
    uav = pd.DataFrame(ur)
    uav["v_state"] = np.hypot(uav.vx, uav.vy)
    uav["v_posediff"] = np.r_[np.nan, speed(uav, ["x", "y"])]
    uav.to_csv(os.path.join(OUT, "uav_speed.csv"), index=False)
    cruise = uav[(uav.x > -8) & (uav.x < 8)]

    summ = pd.DataFrame([
        {"object": "spawned car (scripted motion)", "source": "commanded (script)", "speed_m_s": V_CMD, "n": len(car)},
        {"object": "spawned car", "source": "SIM_GROUND_TRUTH simGetObjectPose diff (fit)", "speed_m_s": fit(car.t_s, car.gt_x), "n": len(car)},
        {"object": "spawned car", "source": "SIM_GROUND_TRUTH simGetObjectPose diff (per-step median)", "speed_m_s": np.nanmedian(v_gt), "n": int(np.isfinite(v_gt).sum())},
        {"object": "spawned car", "source": "AIRSIM_DETECTION_API relative_pose diff (per-step median)", "speed_m_s": np.nanmedian(v_api), "n": int(np.isfinite(v_api).sum())},
        {"object": "spawned car", "source": "AIRSIM_DETECTION_API 2D box centre px x GSD (per-step median)", "speed_m_s": np.nanmedian(v_img), "n": int(np.isfinite(v_img).sum())},
        {"object": "UAV", "source": "commanded moveToPositionAsync", "speed_m_s": 3.0, "n": len(cruise)},
        {"object": "UAV", "source": "getMultirotorState kinematics (cruise, mean)", "speed_m_s": cruise.v_state.mean(), "n": len(cruise)},
        {"object": "UAV", "source": "pose difference (cruise, median)", "speed_m_s": cruise.v_posediff.median(), "n": len(cruise)},
    ])
    summ.to_csv(os.path.join(OUT, "speed_summary.csv"), index=False)
    print(summ.to_string())
    print("GSD m/px", gsd, "detections in", len(car_ok), "of", len(car))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(car.t_s[1:], v_gt, ".-", label="GT pose diff")
    ax[0].plot(car_ok.t_s[1:], v_api, ".", label="simGetDetections relative pose diff")
    ax[0].plot(car_ok.t_s[1:], v_img, "x", label="2D box centre (px) x GSD")
    ax[0].axhline(V_CMD, c="k", ls="--", lw=1, label=f"scripted {V_CMD} m/s")
    ax[0].set_ylim(0, 2.5 * V_CMD); ax[0].set_xlabel("sim time (s)"); ax[0].set_ylabel("speed (m/s)")
    ax[0].set_title("Spawned car moved by script, UAV hovering at 40 m"); ax[0].legend(fontsize=7)
    ax[1].plot(uav.t_s - uav.t_s.iloc[0], uav.v_state, label="getMultirotorState velocity")
    ax[1].plot(uav.t_s - uav.t_s.iloc[0], uav.v_posediff, ".", label="pose difference")
    ax[1].axhline(3.0, c="k", ls="--", lw=1, label="commanded 3 m/s")
    ax[1].set_xlabel("sim time (s)"); ax[1].set_ylabel("speed (m/s)"); ax[1].set_title("UAV own speed"); ax[1].legend(fontsize=7)
    for a in ax:
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figS1_speed.png"), dpi=150)
    print("done")


if __name__ == "__main__":
    main()
