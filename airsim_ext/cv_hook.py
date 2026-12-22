"""OPTIONAL hook for REAL computer-vision model inference (source = CV_MODEL_INFERENCE).

Disabled by default (config.json -> cv_model.enabled = false). Nothing in this
package needs torch or any detector. When disabled, no CV rows are written and
the analysis reports CV metrics as "not run" - it never substitutes AirSim's
built-in detections for model detections.

To enable with Ultralytics YOLO (example; install it yourself):
    pip install ultralytics
    config.json:  "cv_model": {"enabled": true, "backend": "ultralytics",
                               "weights": "yolov8n.pt", "confidence_threshold": 0.25,
                               "classes": ["car", "truck", "bus", "motorcycle"]}

To plug in any other model, add a backend in CVModel._load / CVModel.predict.
predict() must return a list of dicts with keys:
    x1, y1, x2, y2 (pixels in the saved RGB image), score (0-1), label (str)

Inference can also be run offline later on the saved RGB images:
    python cv_hook.py --run-dir runs\\<run_id>
"""
from __future__ import annotations

import argparse
import csv
import os

import common as C


class CVModel:
    def __init__(self, cfg: dict):
        self.cfg = cfg.get("cv_model", {}) or {}
        self.enabled = bool(self.cfg.get("enabled", False))
        self.backend = self.cfg.get("backend", "none")
        self.model = None
        self.name = f"{self.backend}:{os.path.basename(self.cfg.get('weights', '') or '-')}"
        if self.enabled:
            self._load()

    def _load(self):
        if self.backend == "ultralytics":
            try:
                from ultralytics import YOLO  # optional dependency
            except ImportError:
                C.warn("cv_model.backend='ultralytics' but the package is not installed "
                       "(pip install ultralytics). CV inference disabled.")
                self.enabled = False
                return
            self.model = YOLO(self.cfg.get("weights") or "yolov8n.pt")
        else:
            C.warn(f"cv_model.enabled=true but backend '{self.backend}' is not implemented. "
                   "CV inference disabled.")
            self.enabled = False

    def predict(self, bgr_image):
        """Run the model on one BGR uint8 image; return list of box dicts."""
        if not self.enabled or bgr_image is None:
            return []
        if self.backend == "ultralytics":
            conf = float(self.cfg.get("confidence_threshold", 0.25))
            keep = set(self.cfg.get("classes") or [])
            res = self.model(bgr_image, conf=conf, verbose=False)[0]
            names = res.names
            out = []
            for xyxy, sc, cl in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
                label = names.get(int(cl), str(int(cl))) if isinstance(names, dict) else str(int(cl))
                if keep and label not in keep:
                    continue
                out.append({"x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3],
                            "score": float(sc), "label": label})
            return out
        return []


CV_FIELDS = ["source", "run_id", "altitude_target_m", "frame_idx", "model", "label", "score",
             "cv_x1", "cv_y1", "cv_x2", "cv_y2", "cv_w_px", "cv_h_px", "cv_area_px"]


def rows_from_predictions(preds, run_id, alt, idx, model_name):
    rows = []
    for p in preds:
        w, h = p["x2"] - p["x1"], p["y2"] - p["y1"]
        rows.append({"source": C.SRC_CV, "run_id": run_id, "altitude_target_m": alt, "frame_idx": idx,
                     "model": model_name, "label": p.get("label", ""), "score": p.get("score", ""),
                     "cv_x1": p["x1"], "cv_y1": p["y1"], "cv_x2": p["x2"], "cv_y2": p["y2"],
                     "cv_w_px": w, "cv_h_px": h, "cv_area_px": w * h})
    return rows


def offline(run_dir: str, cfg_path: str | None):
    import cv2
    import pandas as pd
    cfg = C.load_config(cfg_path or os.path.join(run_dir, "config_used.json"))
    cfg.setdefault("cv_model", {})["enabled"] = True
    m = CVModel(cfg)
    if not m.enabled:
        C.die("CV model could not be enabled; see warnings above.")
    frames = pd.read_csv(os.path.join(run_dir, "frames.csv"))
    rows = []
    for _, fr in frames.iterrows():
        if not isinstance(fr.get("rgb_path"), str):
            continue
        img = cv2.imread(os.path.join(run_dir, fr["rgb_path"]))
        rows += rows_from_predictions(m.predict(img), fr["run_id"], fr["altitude_target_m"], fr["frame_idx"], m.name)
    path = os.path.join(run_dir, "cv_detections.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    C.info(f"Wrote {len(rows)} CV detections to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the optional CV model offline on a captured run.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    offline(a.run_dir, a.config)
