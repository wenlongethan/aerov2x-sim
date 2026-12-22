"""Unit tests on geometry + analysis pipeline. Uses SYNTHETIC data only.

Run:  python -m pytest tests -q     (or:  python tests/test_analysis.py)
"""
import math, os, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402
import analyze_results as A  # noqa: E402
from make_synthetic_run import make  # noqa: E402


def test_footprint_and_gsd():
    w, h, g = C.footprint(25, 90, 1280, 720)
    assert abs(w - 50.0) < 1e-9 and abs(h - 28.125) < 1e-9 and abs(g - 50 / 1280) < 1e-12


def test_roi_coverage_limits():
    assert C.roi_coverage(1000, 1000, 35) > 0.999
    assert C.roi_coverage(1, 1, 35) < 0.01
    full = C.roi_coverage(70, 70, 35)  # square circumscribing the disc
    assert full > 0.995


def test_projection_nadir():
    # quaternion for pitch -90 deg (same formula as airsim.utils.to_quaternion(pitch, 0, 0))
    p = -math.pi / 2
    q = (math.cos(p / 2), 0.0, math.sin(p / 2), 0.0)
    u, v, depth, rel = C.project_world_point([5, 0, 0], [0, 0, -25], q, 1280, 720, 90)
    f = 640.0
    assert abs(depth - 25) < 1e-6
    assert abs(u - 640) < 1e-6
    assert abs(abs(v - 360) - f * 5 / 25) < 1e-6


def test_projection_matches_airsim_quaternion():
    try:
        import airsim
    except Exception:
        return  # airsim not installed in this env; formula test above still runs
    q = airsim.to_quaternion(-math.pi / 2, 0, 0)
    u, v, d, _ = C.project_world_point([0, 3, 0], [0, 0, -40], [q.w_val, q.x_val, q.y_val, q.z_val], 1280, 720, 90)
    assert abs(d - 40) < 1e-6 and abs(v - 360) < 1e-6 and abs(abs(u - 640) - 640 * 3 / 40) < 1e-6


def test_iou():
    assert A.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert A.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_pipeline_on_synthetic():
    d = tempfile.mkdtemp(prefix="SYNTHETIC_")
    try:
        make(d)
        s = A.analyse(d)
        assert (s["data_type"] == "SYNTHETIC_TEST_DATA").all()
        assert list(s["altitude_target_m"]) == [25, 40, 55, 80]
        cov = s["geom_roi_coverage_r35m"].values
        px = s["api_bbox_long_side_median_px"].values
        assert np.all(np.diff(cov) >= -1e-9), "coverage should not fall with altitude"
        assert np.all(np.diff(px) < 0), "pixel size should fall with altitude"
        assert (s["cv_status"] == "not run (hook disabled)").all()
        for f in ["per_frame_metrics.csv", "per_altitude_summary.csv", "analysis_notes.md"] + \
                 [f"fig{i}_{n}.png" for i, n in [(1, "tradeoff_coverage_vs_pixels"), (2, "bbox_area_by_altitude"),
                                                 (3, "object_counts"), (4, "detection_availability"),
                                                 (5, "measured_vs_expected_pixels")]]:
            assert os.path.isfile(os.path.join(d, "analysis", f)), f
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_empty_api_file_handled():
    d = tempfile.mkdtemp(prefix="SYNTHETIC_")
    try:
        make(d)
        open(os.path.join(d, "airsim_detections.csv"), "w").close()
        s = A.analyse(d)
        assert "api_bbox_long_side_median_px" not in s
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("PASS", n)
