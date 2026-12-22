"""Shared helpers for the AirSim altitude-perception experiment.

Only API names that exist in the official `airsim` Python client (v1.8.1,
https://github.com/microsoft/AirSim/tree/main/PythonClient/airsim) are used.

DATA-SOURCE LABELS (used in every CSV this package writes):
  SIM_GROUND_TRUTH   - object poses read from the simulator (simListSceneObjects /
                       simGetObjectPose) and projected with the camera model.
                       Perfect knowledge, no perception involved.
  AIRSIM_DETECTION_API - boxes from simGetDetections(). This is AirSim's
                       built-in annotation: it returns meshes whose names match
                       a filter (simAddDetectionFilterMeshName) within a radius.
                       It is derived from simulator ground truth, NOT from a
                       computer-vision model, and says nothing about detector
                       accuracy.
  CV_MODEL_INFERENCE - boxes produced by a real CV model run on the RGB image
                       (optional hook in cv_hook.py, off by default).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Callable, Optional

SRC_GT = "SIM_GROUND_TRUTH"
SRC_API = "AIRSIM_DETECTION_API"
SRC_CV = "CV_MODEL_INFERENCE"

SOURCE_NOTES = {
    SRC_GT: "Simulator ground truth (object poses + pinhole projection). No perception.",
    SRC_API: ("AirSim built-in simGetDetections(): mesh-name filter on simulator ground truth. "
              "NOT a computer-vision model; must not be reported as detection accuracy."),
    SRC_CV: "Real computer-vision model inference on the captured RGB image (optional hook).",
}

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------- config
def load_config(path: Optional[str]) -> dict:
    path = path or os.path.join(HERE, "config.json")
    if not os.path.isfile(path):
        die(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        try:
            cfg = json.load(f)
        except json.JSONDecodeError as e:
            die(f"Config file {path} is not valid JSON: {e}")
    cfg["_config_path"] = os.path.abspath(path)
    return cfg


def die(msg: str, code: int = 2) -> None:
    print(f"\n[ERROR] {msg}\n", file=sys.stderr)
    sys.exit(code)


def info(msg: str) -> None:
    print(f"[INFO] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


# ------------------------------------------------------------------- airsim
def import_airsim():
    """Import the airsim package with a clear message on the usual failures."""
    try:
        import airsim  # noqa: F401
        return airsim
    except ModuleNotFoundError as e:
        if "backports" in str(e) or "tornado" in str(e):
            die("The 'airsim' client depends on msgpack-rpc-python -> tornado 4.x, which does not "
                "import on Python >= 3.12. Use Python 3.8-3.11 (3.10 tested). See README.")
        die(f"Python package missing ({e}). Install with the commands in README.md "
            "(pip install -r requirements.txt, then pip install airsim --no-build-isolation).")
    except Exception as e:  # pragma: no cover - environment specific
        die(f"Importing 'airsim' failed: {type(e).__name__}: {e}")


def connect(cfg: dict, timeout_s: Optional[float] = None):
    """Create a MultirotorClient and ping it. Exits with a clear message on failure."""
    airsim = import_airsim()
    conn = cfg.get("connection", {})
    ip = conn.get("ip", "127.0.0.1")
    port = int(conn.get("port", 41451))
    timeout = float(timeout_s or conn.get("rpc_timeout_s", 60))
    info(f"Connecting to AirSim RPC server at {ip}:{port} (timeout {timeout:.0f} s) ...")
    try:
        client = airsim.MultirotorClient(ip=ip, port=port, timeout_value=timeout)
        ok = client.ping()
    except Exception as e:
        die(f"Could not reach AirSim at {ip}:{port}: {type(e).__name__}: {e}\n"
            "  - Is the Unreal/AirSim environment running and past the 'Press Play' stage?\n"
            "  - Is settings.json SimMode 'Multirotor' (or ComputerVision)?\n"
            "  - Is ApiServerPort different from 41451 in settings.json? Then edit config.json.\n"
            "  - Windows firewall may block the port for a non-local IP.")
    if not ok:
        die("AirSim ping returned False.")
    info("Connected.")
    return airsim, client


def safe_call(fn: Callable, *args, label: str = "", default: Any = None, quiet: bool = False, **kw):
    """Call an RPC; on failure return (default, error_string) instead of raising.

    'rpc method not found' errors mean the running AirSim server is older than
    the client (API version mismatch) and are reported as such.
    """
    try:
        return fn(*args, **kw), None
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if "method" in str(e).lower() and "not found" in str(e).lower():
            msg = f"API not supported by this AirSim server (version mismatch?): {msg}"
        if not quiet:
            warn(f"{label or getattr(fn, '__name__', 'call')} failed -> {msg}")
        return default, msg


def image_type_id(airsim, name_or_id) -> int:
    if isinstance(name_or_id, int):
        return name_or_id
    try:
        return int(getattr(airsim.ImageType, str(name_or_id)))
    except AttributeError:
        die(f"Unknown ImageType '{name_or_id}'. Valid: Scene, DepthPlanar, DepthPerspective, "
            "DepthVis, DisparityNormalized, Segmentation, SurfaceNormals, Infrared.")


def obj_to_dict(o) -> Any:
    """Convert airsim msgpack objects (Vector3r, Pose, ...) to plain dicts for JSON."""
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    if isinstance(o, (list, tuple)):
        return [obj_to_dict(x) for x in o]
    if isinstance(o, dict):
        return {k: obj_to_dict(v) for k, v in o.items()}
    if hasattr(o, "__dict__"):
        return {k: obj_to_dict(v) for k, v in vars(o).items() if not k.startswith("_")}
    try:
        return float(o)
    except Exception:
        return str(o)


# ------------------------------------------------------------------ geometry
def quat_to_rot(w: float, x: float, y: float, z: float):
    """Rotation matrix (body -> world) for a unit quaternion (AirSim NED convention)."""
    import numpy as np
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def project_world_point(p_world, cam_pos, cam_quat_wxyz, width: int, height: int, hfov_deg: float):
    """Project a world NED point into the AirSim camera image (pinhole, no distortion).

    AirSim camera frame: +x forward (optical axis), +y right, +z down.
    Returns (u, v, depth_along_axis_m, rel_cam_xyz) ; u, v are None if behind camera.
    """
    import numpy as np
    R = quat_to_rot(*cam_quat_wxyz)
    rel = R.T @ (np.asarray(p_world, float) - np.asarray(cam_pos, float))
    xf, yr, zd = rel
    if xf <= 1e-6:
        return None, None, float(xf), rel
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    u = width / 2.0 + f * yr / xf
    v = height / 2.0 + f * zd / xf
    return float(u), float(v), float(xf), rel


def footprint(alt_m: float, hfov_deg: float, width: int, height: int):
    """Nadir footprint (w, h) in metres and ground sample distance (m/px)."""
    w = 2.0 * alt_m * math.tan(math.radians(hfov_deg) / 2.0)
    h = w * height / float(width)
    return w, h, w / float(width)


def roi_coverage(fp_w: float, fp_h: float, r: float, n: int = 400) -> float:
    """Fraction of a disc of radius r (centred under the UAV) inside the w x h footprint."""
    if r <= 0:
        return float("nan")
    import numpy as np
    xs = np.linspace(-r, r, n)
    X, Y = np.meshgrid(xs, xs)
    disc = X ** 2 + Y ** 2 <= r * r
    inside = (np.abs(X) <= fp_w / 2) & (np.abs(Y) <= fp_h / 2)
    return float((disc & inside).sum() / disc.sum())


def now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S")
