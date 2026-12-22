"""Stage 3 - analyse a captured run: pixel size, bbox area, coverage, counts, availability.

Usage:
    python analyze_results.py --run-dir runs\\airsim_YYYYMMDD_HHMMSS
    python analyze_results.py --analytical-only --hfov 90 --width 1280 --height 720

Outputs to <run-dir>/analysis/:
    per_frame_metrics.csv     one row per frame, columns prefixed by source:
                              gt_* (SIM_GROUND_TRUTH), api_* (AIRSIM_DETECTION_API),
                              cv_* (CV_MODEL_INFERENCE), geom_* (camera geometry)
    per_altitude_summary.csv  one row per target altitude
    fig1_tradeoff_coverage_vs_pixels.png/.pdf   coverage and object pixel size vs altitude
    fig2_bbox_area_by_altitude.png/.pdf          AirSim API bbox area distribution
    fig3_object_counts.png/.pdf                  objects per frame by source
    fig4_detection_availability.png/.pdf         share of frames / GT objects with a box
    fig5_measured_vs_expected_pixels.png/.pdf    API box length vs pinhole prediction
    analysis_notes.md         what each number is and is NOT

Interpretation rule enforced in labels: AIRSIM_DETECTION_API boxes come from
the simulator's mesh filter (ground truth), so their "availability" is an upper
bound set by geometry + filter settings, not the accuracy of any detector.
Detector accuracy is only reported if CV_MODEL_INFERENCE rows exist.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import common as C

# validated categorical palette (fixed order): blue, orange, aqua
COL = {"gt": "#257de0", "api": "#f47230", "cv": "#00b894", "geom": "#666666"}
LBL = {"gt": "Simulation ground truth (in FOV)",
       "gt_vis": "Simulation ground truth (in FOV, depth-unoccluded)",
       "api": "AirSim detection API (sim annotation, not a CV model)",
       "cv": "CV model inference"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 8.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666", "font.family": "DejaVu Sans",
    })
    return plt


def _save(fig, out, name, synthetic):
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC TEST DATA - NOT RESULTS", ha="center", va="center",
                 fontsize=22, color="#ec4647", alpha=0.35, rotation=20, weight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")


def _read(path):
    if not os.path.isfile(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _bool(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def analyse(run_dir: str, roi_r: float | None = None):
    cfg_p = os.path.join(run_dir, "config_used.json")
    cfg = json.load(open(cfg_p, encoding="utf-8")) if os.path.isfile(cfg_p) else {}
    info_p = os.path.join(run_dir, "run_info.json")
    rinfo = json.load(open(info_p, encoding="utf-8")) if os.path.isfile(info_p) else {}
    synthetic = bool(rinfo.get("synthetic", False))
    an = cfg.get("analysis", {})
    roi_r = float(roi_r if roi_r is not None else an.get("roi_radius_m", 35.0))
    L = float(an.get("reference_object_length_m", 4.5))
    small_px = float(an.get("small_object_area_px", 1024))

    frames = _read(os.path.join(run_dir, "frames.csv"))
    if frames.empty:
        C.die(f"No frames.csv (or it is empty) in {run_dir}. Did capture_experiment.py capture anything?")
    gt = _read(os.path.join(run_dir, "gt_objects.csv"))
    api = _read(os.path.join(run_dir, "airsim_detections.csv"))
    cvd = _read(os.path.join(run_dir, "cv_detections.csv"))
    has_gt, has_api, has_cv = not gt.empty, not api.empty, not cvd.empty
    if not has_api:
        C.warn("airsim_detections.csv is empty: no AirSim API boxes. Check detection.filter_mesh_names / "
               "filter_radius_m. Pixel-size metrics will use the geometric prediction only.")
    if not has_cv:
        C.info("No CV model detections (hook disabled) -> CV metrics reported as 'not run'.")

    out = os.path.join(run_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    key = ["altitude_target_m", "frame_idx"]

    # ------------------------------------------------------------ per frame
    pf = frames.copy()
    agl = pd.to_numeric(pf.get("altitude_agl_depth_m"), errors="coerce")
    agl_pose = pd.to_numeric(pf.get("altitude_agl_pose_m"), errors="coerce")
    pf["geom_altitude_used_m"] = agl.where(agl.notna() & (agl > 0), agl_pose).fillna(pf["altitude_target_m"])
    pf["geom_altitude_source"] = np.where(agl.notna() & (agl > 0), "depth_centre",
                                          np.where(agl_pose.notna(), "vehicle_pose", "target"))
    fp = [C.footprint(a, h, w, hh) for a, h, w, hh in
          zip(pf["geom_altitude_used_m"], pf["cam_hfov_deg"], pf["img_w"], pf["img_h"])]
    pf["geom_footprint_w_m"] = [x[0] for x in fp]
    pf["geom_footprint_h_m"] = [x[1] for x in fp]
    pf["geom_footprint_area_m2"] = pf["geom_footprint_w_m"] * pf["geom_footprint_h_m"]
    pf["geom_gsd_m_per_px"] = [x[2] for x in fp]
    pf["geom_roi_coverage"] = [C.roi_coverage(w, h, roi_r) for w, h, _ in fp]
    pf["geom_ref_object_len_px"] = L / pf["geom_gsd_m_per_px"]

    pf["gt_in_fov_count"] = pd.to_numeric(pf["n_gt_in_fov"], errors="coerce")
    pf["gt_in_fov_unoccluded_count"] = pd.to_numeric(pf.get("n_gt_in_fov_unoccluded"), errors="coerce")
    if has_api:
        api = api.copy()
        api["api_long_side_px"] = np.maximum(api["api_w_px"], api["api_h_px"])
        g = api.groupby(key)
        agg = pd.DataFrame({
            "api_count": g.size(),
            "api_bbox_area_median_px": g["api_area_px"].median(),
            "api_bbox_long_side_median_px": g["api_long_side_px"].median(),
            "api_small_share": g["api_area_px"].apply(lambda s: float((s < small_px).mean())),
        }).reset_index()
        pf = pf.merge(agg, on=key, how="left")
        pf["api_count"] = pf["api_count"].fillna(0)
    else:
        pf["api_count"] = pd.to_numeric(pf.get("n_api_detections"), errors="coerce").fillna(0)
    pf["api_any"] = pf["api_count"] > 0
    pf["api_per_gt_in_fov"] = np.where(pf["gt_in_fov_count"] > 0,
                                       pf["api_count"] / pf["gt_in_fov_count"], np.nan)
    if has_gt:
        gin = gt[_bool(gt["gt_in_fov"])]
        ge = gin.groupby(key)["gt_expected_len_px"].median().rename("gt_expected_len_median_px").reset_index()
        pf = pf.merge(ge, on=key, how="left")

    # CV metrics vs AirSim API boxes as the (simulation-derived) reference, IoU >= 0.5
    if has_cv:
        cvc = cvd.groupby(key).size().rename("cv_count").reset_index()
        pf = pf.merge(cvc, on=key, how="left")
        pf["cv_count"] = pf["cv_count"].fillna(0)
        if has_api:
            rec, prec = [], []
            for (a, fi), _ in pf.groupby(key):
                A = api[(api.altitude_target_m == a) & (api.frame_idx == fi)][
                    ["api_xmin", "api_ymin", "api_xmax", "api_ymax"]].values.tolist()
                B = cvd[(cvd.altitude_target_m == a) & (cvd.frame_idx == fi)][
                    ["cv_x1", "cv_y1", "cv_x2", "cv_y2"]].values.tolist()
                used, tp = set(), 0
                for b in B:
                    best, bj = 0, -1
                    for j, r in enumerate(A):
                        if j not in used:
                            v = iou(b, r)
                            if v > best:
                                best, bj = v, j
                    if best >= 0.5:
                        used.add(bj)
                        tp += 1
                rec.append((a, fi, tp / len(A) if A else np.nan, tp / len(B) if B else np.nan))
            m = pd.DataFrame(rec, columns=key + ["cv_recall_vs_api_iou50", "cv_precision_vs_api_iou50"])
            pf = pf.merge(m, on=key, how="left")
    pf.to_csv(os.path.join(out, "per_frame_metrics.csv"), index=False)

    # ------------------------------------------------------------ per altitude
    rows = []
    for a, d in pf.groupby("altitude_target_m"):
        r = {"altitude_target_m": a, "n_frames": len(d),
             "geom_altitude_used_mean_m": d["geom_altitude_used_m"].mean(),
             "geom_altitude_source": d["geom_altitude_source"].mode().iat[0],
             "geom_hfov_deg": d["cam_hfov_deg"].median(),
             "geom_footprint_w_m": d["geom_footprint_w_m"].mean(),
             "geom_footprint_h_m": d["geom_footprint_h_m"].mean(),
             "geom_footprint_area_m2": d["geom_footprint_area_m2"].mean(),
             "geom_gsd_cm_per_px": 100 * d["geom_gsd_m_per_px"].mean(),
             f"geom_roi_coverage_r{roi_r:g}m": d["geom_roi_coverage"].mean(),
             "geom_ref_object_len_px": d["geom_ref_object_len_px"].mean(),
             "gt_in_fov_mean": d["gt_in_fov_count"].mean(),
             "gt_in_fov_unoccluded_mean": d["gt_in_fov_unoccluded_count"].mean(),
             "api_detections_mean": d["api_count"].mean(),
             "api_frame_availability": d["api_any"].mean(),
             "api_per_gt_in_fov_mean": d["api_per_gt_in_fov"].mean()}
        if "gt_expected_len_median_px" in d:
            r["gt_expected_len_median_px"] = d["gt_expected_len_median_px"].median()
        if has_api:
            s = api[api.altitude_target_m == a]
            r.update({"api_n_boxes": len(s),
                      "api_bbox_area_median_px": s["api_area_px"].median() if len(s) else np.nan,
                      "api_bbox_area_p25_px": s["api_area_px"].quantile(.25) if len(s) else np.nan,
                      "api_bbox_area_p75_px": s["api_area_px"].quantile(.75) if len(s) else np.nan,
                      "api_bbox_long_side_median_px": np.median(np.maximum(s["api_w_px"], s["api_h_px"])) if len(s) else np.nan,
                      f"api_small_share_area_lt_{small_px:g}px": (s["api_area_px"] < small_px).mean() if len(s) else np.nan})
        if has_cv:
            r["cv_detections_mean"] = d["cv_count"].mean()
            r["cv_frame_availability"] = (d["cv_count"] > 0).mean()
            if "cv_recall_vs_api_iou50" in d:
                r["cv_recall_vs_api_iou50"] = d["cv_recall_vs_api_iou50"].mean()
                r["cv_precision_vs_api_iou50"] = d["cv_precision_vs_api_iou50"].mean()
        else:
            r["cv_status"] = "not run (hook disabled)"
        rows.append(r)
    summ = pd.DataFrame(rows).sort_values("altitude_target_m")
    summ.insert(0, "data_type", "SYNTHETIC_TEST_DATA" if synthetic else "AIRSIM_CAPTURE")
    summ.to_csv(os.path.join(out, "per_altitude_summary.csv"), index=False)

    plot_all(pf, summ, api, cvd, out, roi_r, small_px, synthetic, has_api, has_cv)
    write_notes(out, roi_r, small_px, synthetic, has_api, has_cv, rinfo)
    C.info(f"Analysis written to {os.path.abspath(out)}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summ.T.to_string(header=False))
    return summ


def plot_all(pf, summ, api, cvd, out, roi_r, small_px, synthetic, has_api, has_cv):
    plt = _style()
    alts = summ["altitude_target_m"].values
    tag = " [SYNTHETIC]" if synthetic else ""

    # fig1 - the trade-off: two aligned panels (no dual axis)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    cov = summ[f"geom_roi_coverage_r{roi_r:g}m"] * 100
    ax[0].plot(alts, cov, "-o", color=COL["gt"], lw=2, ms=7)
    for x, y in zip(alts, cov):
        ax[0].annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax[0].set_ylim(0, 110)
    ax[0].set_ylabel(f"ROI coverage (r = {roi_r:g} m) [%]")
    ax[0].set_title("Ground coverage rises with altitude")
    ax[1].plot(alts, summ["geom_ref_object_len_px"], "--", color=COL["geom"], lw=2, marker="s", ms=6,
               label="Pinhole prediction (reference car)")
    if has_api and "api_bbox_long_side_median_px" in summ:
        ax[1].plot(alts, summ["api_bbox_long_side_median_px"], "-o", color=COL["api"], lw=2, ms=7,
                   label="AirSim detection API box (median)")
    ax[1].set_ylabel("Object long side [px]")
    ax[1].set_title("Object pixel size falls with altitude")
    ax[1].legend(frameon=False)
    for a in ax:
        a.set_xlabel("UAV altitude AGL [m]")
        a.set_xticks(alts)
    fig.suptitle("Altitude trade-off: coverage vs. object resolution" + tag, fontsize=11.5)
    _save(fig, out, "fig1_tradeoff_coverage_vs_pixels", synthetic)
    plt.close(fig)

    # fig2 - bbox area distribution
    fig, a = plt.subplots(figsize=(5.5, 3.8))
    if has_api:
        data = [api[api.altitude_target_m == x]["api_area_px"].dropna().values for x in alts]
        ok = [i for i, d in enumerate(data) if len(d)]
        bp = a.boxplot([data[i] for i in ok], positions=[alts[i] for i in ok],
                       widths=[max(2.0, 0.12 * (alts.max() - alts.min())) for _ in ok],
                       patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor=COL["api"], alpha=0.55, edgecolor=COL["api"])
        for k in ("medians", "whiskers", "caps"):
            for l in bp[k]:
                l.set(color="#191919", lw=1)
        a.axhline(small_px, color="#666666", ls=":", lw=1.2)
        a.text(alts.min(), small_px * 1.08, f"COCO 'small' threshold ({small_px:g} px$^2$)", fontsize=8, color="#666666")
        a.set_yscale("log")
    else:
        a.text(0.5, 0.5, "No AirSim detection API boxes captured", ha="center", va="center", transform=a.transAxes)
    a.set_xticks(alts)
    a.set_xlabel("UAV altitude AGL [m]")
    a.set_ylabel("Bounding-box area [px$^2$] (log)")
    a.set_title("AirSim detection API box area by altitude" + tag)
    _save(fig, out, "fig2_bbox_area_by_altitude", synthetic)
    plt.close(fig)

    # fig3 - counts per frame
    fig, a = plt.subplots(figsize=(6.2, 3.8))
    series = [("gt", summ["gt_in_fov_mean"], LBL["gt"]),
              ("api", summ["api_detections_mean"], LBL["api"])]
    if summ["gt_in_fov_unoccluded_mean"].notna().any():
        series.insert(1, ("gt_vis", summ["gt_in_fov_unoccluded_mean"], LBL["gt_vis"]))
    if has_cv:
        series.append(("cv", summ["cv_detections_mean"], LBL["cv"]))
    n = len(series)
    step = np.diff(alts).min() if len(alts) > 1 else 10
    w = step * 0.8 / n
    for i, (k, y, lab) in enumerate(series):
        c = COL.get(k, COL["gt"])
        a.bar(alts + (i - (n - 1) / 2) * w, y, width=w * 0.92, color=c,
              alpha=0.5 if k == "gt_vis" else 1.0, hatch="//" if k == "gt_vis" else None,
              edgecolor="white", linewidth=1, label=lab)
    a.set_xticks(alts)
    a.set_xlabel("UAV altitude AGL [m]")
    a.set_ylabel("Objects per frame (mean)")
    a.set_title("Visible object count by data source" + tag)
    a.legend(frameon=False, loc="upper left")
    _save(fig, out, "fig3_object_counts", synthetic)
    plt.close(fig)

    # fig4 - availability
    fig, a = plt.subplots(figsize=(5.8, 3.6))
    a.plot(alts, summ["api_frame_availability"] * 100, "-o", color=COL["api"], lw=2, ms=7,
           label="Frames with >= 1 API box")
    if summ["api_per_gt_in_fov_mean"].notna().any():
        a.plot(alts, summ["api_per_gt_in_fov_mean"] * 100, "--s", color=COL["gt"], lw=2, ms=6,
               label="API boxes / GT objects in FOV")
    if has_cv:
        a.plot(alts, summ["cv_frame_availability"] * 100, "-^", color=COL["cv"], lw=2, ms=7,
               label="Frames with >= 1 CV-model box")
    a.set_xticks(alts)
    a.set_ylim(0, 110)
    a.set_xlabel("UAV altitude AGL [m]")
    a.set_ylabel("[%]")
    a.set_title("Detection availability" + tag)
    a.legend(frameon=False, loc="lower left")
    fig.text(0.01, -0.02, "AirSim API availability is a simulator-annotation upper bound, not detector accuracy.",
             fontsize=7.5, color="#666666")
    _save(fig, out, "fig4_detection_availability", synthetic)
    plt.close(fig)

    # fig5 - measured API size vs geometric expectation
    fig, a = plt.subplots(figsize=(4.8, 4.2))
    if has_api and "gt_expected_len_median_px" in summ and summ["gt_expected_len_median_px"].notna().any():
        x, y = summ["gt_expected_len_median_px"], summ["api_bbox_long_side_median_px"]
        a.plot(x, y, "o", color=COL["api"], ms=8)
        for xi, yi, al in zip(x, y, alts):
            a.annotate(f"{al:g} m", (xi, yi), textcoords="offset points", xytext=(6, -3), fontsize=8)
        lim = [0, np.nanmax([x.max(), y.max()]) * 1.15]
        a.plot(lim, lim, ":", color="#666666", lw=1)
        a.set_xlim(lim)
        a.set_ylim(lim)
        a.set_xlabel("Predicted long side from GT pose [px]")
        a.set_ylabel("AirSim API box long side [px]")
    else:
        a.text(0.5, 0.5, "Needs both GT objects and API boxes", ha="center", va="center", transform=a.transAxes)
    a.set_title("Box size vs. pinhole prediction" + tag)
    _save(fig, out, "fig5_measured_vs_expected_pixels", synthetic)
    plt.close(fig)


def write_notes(out, roi_r, small_px, synthetic, has_api, has_cv, rinfo):
    txt = f"""# Analysis notes {'(SYNTHETIC TEST DATA - NOT RESULTS)' if synthetic else ''}

Run: {rinfo.get('run_id', '?')}  |  AirSim client {rinfo.get('airsim_client_package', '?')}  |  camera {rinfo.get('camera_name', '?')}

## Data sources (never mix them)
| Prefix | Source | What it is | What it is NOT |
|---|---|---|---|
| `gt_` | SIM_GROUND_TRUTH | object poses from simGetObjectPose, projected with the pinhole model; occlusion approximated by a depth-image check | not perception |
| `api_` | AIRSIM_DETECTION_API | simGetDetections(): meshes matching the name filter within the radius, boxes from the renderer | **not a CV model**; availability is an upper bound set by geometry and filter settings |
| `cv_` | CV_MODEL_INFERENCE | real detector on the RGB image | {'present' if has_cv else '**not run** (hook disabled) - no detector accuracy can be claimed'} |
| `geom_` | camera geometry | footprint = 2 h tan(HFOV/2); GSD = footprint / width; ROI coverage = share of a disc r = {roi_r:g} m under the UAV inside the footprint | assumes nadir camera, flat ground |

## Metrics
- Object pixel size: AirSim API box long side (median) vs. pinhole prediction for a reference car.
- Bounding-box area: API box area; share below {small_px:g} px^2 (COCO 'small' object definition, 32x32 px).
- Ground coverage: footprint area and ROI coverage (comparable to SkyGuard V2's 35 m ROI).
- Visible object count: GT in FOV, GT in FOV and depth-unoccluded, API boxes, CV boxes.
- Detection availability: share of frames with >= 1 box; API boxes per GT object in FOV.
- CV precision/recall (if run) are measured against API boxes at IoU >= 0.5, i.e. against a simulator-derived reference.

API boxes present: {has_api}. CV inference present: {has_cv}.
"""
    open(os.path.join(out, "analysis_notes.md"), "w", encoding="utf-8").write(txt)


def analytical_only(hfov, width, height, alts, roi_r, L, out):
    """Pure pinhole geometry - no simulation. Labelled as analytical in file and figure."""
    os.makedirs(out, exist_ok=True)
    rows = []
    for a in alts:
        w, h, g = C.footprint(a, hfov, width, height)
        rows.append({"data_type": "ANALYTICAL_PINHOLE_MODEL", "altitude_m": a, "hfov_deg": hfov,
                     "footprint_w_m": w, "footprint_h_m": h, "gsd_cm_per_px": 100 * g,
                     f"roi_coverage_r{roi_r:g}m": C.roi_coverage(w, h, roi_r),
                     "ref_object_len_px": L / g, "ref_object_area_px_approx": (L / g) * (1.8 / g)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "analytical_geometry.csv"), index=False)
    plt = _style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    ax[0].plot(df.altitude_m, df[f"roi_coverage_r{roi_r:g}m"] * 100, "-o", color=COL["gt"], lw=2, ms=7)
    ax[0].set_ylabel(f"ROI coverage (r = {roi_r:g} m) [%]")
    ax[0].set_ylim(0, 110)
    ax[1].plot(df.altitude_m, df.ref_object_len_px, "--s", color=COL["geom"], lw=2, ms=6)
    ax[1].set_ylabel(f"{L:g} m car long side [px]")
    for a in ax:
        a.set_xlabel("UAV altitude AGL [m]")
        a.set_xticks(df.altitude_m)
    fig.suptitle(f"Analytical pinhole model (HFOV {hfov:g} deg, {width}x{height}) - not a measurement", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"analytical_tradeoff.{ext}"), bbox_inches="tight")
    print(df.to_string(index=False))
    C.info(f"Analytical outputs in {os.path.abspath(out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", help="folder written by capture_experiment.py")
    ap.add_argument("--roi-radius", type=float, default=None)
    ap.add_argument("--analytical-only", action="store_true", help="pinhole geometry only, no AirSim data")
    ap.add_argument("--hfov", type=float, default=90.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--altitudes", type=float, nargs="+", default=[25, 40, 55, 80])
    ap.add_argument("--out", default="runs/analytical")
    a = ap.parse_args()
    if a.analytical_only:
        analytical_only(a.hfov, a.width, a.height, a.altitudes, a.roi_radius or 35.0, 4.5, a.out)
    elif a.run_dir:
        analyse(a.run_dir, a.roi_radius)
    else:
        ap.error("give --run-dir or --analytical-only")


if __name__ == "__main__":
    main()
