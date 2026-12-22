"""Speed differencing, sensor timing and the capture order. No AirSim: the simulator is a fake with its own clock."""
import csv
import json
import math
import os
import subprocess
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sync_table  # noqa: E402
from speed_math import median_speed, step_speeds  # noqa: E402


# ---- speed ---------------------------------------------------------------
def test_repeated_time_stamp_is_rejected_and_listed():
    v, bad = step_speeds([0, 1, 1, 2], [[0, 0], [5, 0], [6, 0], [11, 0]])
    assert v[0] == 5 and math.isnan(v[1]) and v[2] == 5 and median_speed(v) == 5
    assert [(b["row"], b["reason"], b["moved_m"]) for b in bad] == [(2, "repeated time stamp", 1.0)]


def test_negative_interval_and_non_finite_values():
    v, bad = step_speeds([0, 1, 0.5, 2, 3], [0, 1, 2, float("nan"), 4])
    assert np.isfinite(v).sum() == 1
    assert [b["reason"] for b in bad] == ["time runs backwards", "non-finite value", "non-finite value"]


@pytest.mark.parametrize("t", [[], [1.0], [1.0, 1.0]])
def test_no_valid_sample_gives_none(t):
    assert median_speed(step_speeds(t, [0.0] * len(t))[0]) is None


def test_length_mismatch():
    with pytest.raises(ValueError):
        step_speeds([0, 1], [0])


# ---- timing --------------------------------------------------------------
def test_sync_fields():
    s = 10 ** 9
    assert sync_table.sync_fields(0, s // 10)["sync_valid"] is True
    assert sync_table.sync_fields(0, 17 * s)["sync_valid"] is False
    assert sync_table.sync_fields(s, 0)["sync_valid"] is False                 # LiDAR before RGB
    assert sync_table.sync_fields(0, None) == {"lidar_timestamp_ns": "", "rgb_lidar_dt_s": "", "sync_valid": "unknown"}


def test_old_run_gets_unknown_not_invented_depth_times(tmp_path):
    sync_table.write(tmp_path / "frames.csv", [
        {"altitude_target_m": 25.0, "frame_idx": k, "timestamp_ns": k * 10 ** 9, "depth_path": "d.npy" if k == 0 else "", "altitude_agl_depth_m": 25.1} for k in range(3)])
    sync_table.write(tmp_path / "lidar_frames.csv", [{"altitude_target_m": 25.0, "frame_idx": 0, "timestamp_ns": 17 * 10 ** 9},
                                                     {"altitude_target_m": 25.0, "frame_idx": 1, "timestamp_ns": 1_100_000_000}])
    a = sync_table.table(tmp_path)
    assert [r["sync_valid"] for r in a] == [False, True, "unknown"]
    assert [r["depth_reused"] for r in a] == [False, True, True] and {r["depth_source_frame"] for r in a} == {0}
    assert {r["depth_timestamp_ns"] for r in a} == {"unknown"}


# ---- no side effects on import -------------------------------------------
@pytest.mark.parametrize("mod", ["speed_experiment", "capture_experiment", "check_connection", "task2_properties", "recompute"])
def test_import_neither_connects_nor_writes(mod, tmp_path):
    code = ("import sys, types; m = types.ModuleType('airsim')\n"
            "def bad(*a, **k): raise SystemExit(9)\n"
            "m.MultirotorClient = bad; sys.modules['airsim'] = m; sys.path.insert(0, %r); import %s" % (os.path.join(HERE, ".."), mod))
    assert subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path).returncode == 0
    assert list(tmp_path.iterdir()) == []


# ---- capture with a fake simulator ---------------------------------------
class NS(types.SimpleNamespace):
    def containsNan(self):
        return False


def vec(x=0.0, y=0.0, z=0.0):
    return NS(x_val=x, y_val=y, z_val=z)


class FakeClient:
    """Clock in ns. An RGB request takes 0.05 s, a LiDAR read 0.05 s, a float depth image 17 s."""
    def __init__(self, *a, **k):
        self.t, self.z, self.log = 10 ** 9, 0.0, []

    def tick(self, s, what):
        self.t += int(s * 1e9)
        self.log.append(what)
        return self.t

    def simGetImages(self, reqs, vehicle_name=""):
        depth = reqs[0].pixels_as_float
        t = self.tick(17 if depth else 0.05, "depth" if depth else "rgb")
        q = NS(w_val=math.cos(-math.pi / 4), x_val=0.0, y_val=math.sin(-math.pi / 4), z_val=0.0)
        return [NS(width=16, height=8, time_stamp=t, camera_position=vec(z=self.z), camera_orientation=q, image_data_uint8=bytes(16 * 8 * 3),
                   image_data_float=[-self.z] * 128 if depth else []) for _ in reqs]

    def getLidarData(self, name, vehicle_name=""):
        return NS(point_cloud=[1.0, 2.0, 3.0], segmentation=[200], time_stamp=self.tick(0.05, "lidar"), pose=NS(position=vec(z=self.z)))

    def moveToPositionAsync(self, x, y, z, *a, **k):
        self.z = z
        return NS(join=lambda: None)

    def getMultirotorState(self, **k):
        return NS(landed_state=1)

    def simGetCameraInfo(self, *a, **k):
        return NS(fov=90.0, pose=NS(position=vec(), orientation=None))

    def simGetVehiclePose(self, *a, **k):
        return NS(position=vec(z=self.z))

    def simListSceneObjects(self, rx):
        return ["Car_1"]

    def simGetObjectPose(self, n):
        return NS(position=vec())

    def __getattr__(self, name):
        return lambda *a, **k: [] if name == "simGetDetections" else NS(join=lambda: None)


def test_capture_reads_lidar_before_depth_and_records_reuse(tmp_path, monkeypatch):
    import capture_experiment as cap
    fake = types.ModuleType("airsim")
    fake.ImageRequest = lambda cam, kind, as_float, compress: NS(pixels_as_float=as_float)
    fake.ImageType = NS(Scene=0, DepthPlanar=1, Segmentation=5)
    fake.LandedState = NS(Landed=0)
    fake.to_eularian_angles = lambda q: (-math.pi / 2, 0.0, 0.0)
    client = FakeClient()
    monkeypatch.setattr(cap.C, "connect", lambda cfg: (fake, client))
    monkeypatch.setattr(cap.C, "image_type_id", lambda a, n: 1)
    monkeypatch.setattr(cap.time, "sleep", lambda s: None)
    cfg = json.load(open(os.path.join(HERE, "..", "config.json"), encoding="utf-8"))
    assert cfg["capture"]["frames_per_altitude"] == 12
    cfg["output_dir"] = str(tmp_path)
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["capture", "--config", str(tmp_path / "c.json"), "--altitudes", "25", "40", "--frames", "3", "--run-id", "fake"])
    cap.main()
    rows = list(csv.DictReader(open(tmp_path / "fake" / "frames.csv", encoding="utf-8")))
    assert [r["depth_reused"] for r in rows] == ["False", "True", "True"] * 2 and {r["depth_source_frame"] for r in rows} == {"0"}
    assert all(r["sync_valid"] == "True" and float(r["rgb_lidar_dt_s"]) == pytest.approx(0.05) for r in rows)
    assert len({r["depth_timestamp_ns"] for r in rows}) == 2                   # one real depth image per altitude
    assert client.log[:3] == ["rgb", "lidar", "depth"]
