"""Detector output in one fixed shape, and the camera geometry it is mapped through.

The detector runs on the RAW camera frame (that is what it was trained on). Its box
centres are then mapped into the corrected frame (lens distortion removed, turned by
rotate_deg), where the board locator and everything after it work. Mapping points
instead of images keeps the detector's input identical to its training data.

    cam = CameraModel.from_station("configs/stations/lab_rig.yaml")
    det = YoloDetector("models/koel_det_model_v2.pt")
    dets = cam.map_detections(det(raw_frame))          # centres now in corrected px
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# model class name -> procedure component name, where they differ
DEFAULT_ALIASES = {"smallbolt": "small_bolt"}


@dataclass(frozen=True)
class Detection:
    cls: str                                  # after aliasing, e.g. "bolt", "corner", "p1c2"
    conf: float
    box: tuple[float, float, float, float]    # x1, y1, x2, y2 in the RAW frame
    xy: tuple[float, float]                   # centre; raw px, or corrected px after map_detections
    cbox: tuple[float, float, float, float] | None = None   # box in corrected px (bounds of its mapped corners)

    @property
    def spot_target(self) -> str | None:
        """'p2c3' (position 2, component 3) -> template target id 'C3P2'; None otherwise."""
        n = self.cls
        if len(n) == 4 and n[0] == "p" and n[2] == "c" and n[1].isdigit() and n[3].isdigit():
            return f"C{n[3]}P{n[1]}"
        return None


class YoloDetector:
    """Ultralytics model -> list[Detection]. Needs the `ultralytics` package.

    Takes a .pt, or an export of it (.onnx, .engine for TensorRT; see scripts/export_model.py).
    Exports have a fixed input size; with imgsz=None it is read from the export's metadata
    (.pt: 640). The frame is letterboxed the same way either way, so detections match.
    """

    # CHANGED 2026-12-11: default conf 0.25 -> 0.4, fewer false detections (see CHANGELOG.md)
    def __init__(self, weights, imgsz=None, conf: float = 0.4, aliases: dict | None = None,
                 device=None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="detect")
        if imgsz is None:
            imgsz = 640
            if Path(str(weights)).suffix in (".onnx", ".engine"):
                from ultralytics.nn.autobackend import AutoBackend
                import torch
                dev = torch.device("cpu") if Path(str(weights)).suffix == ".onnx" else torch.device(device or 0)
                imgsz = list(AutoBackend(str(weights), device=dev).imgsz)
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.aliases = DEFAULT_ALIASES if aliases is None else aliases
        self.names = {i: self.aliases.get(n, n) for i, n in self.model.names.items()}

    def __call__(self, frame) -> list[Detection]:
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), k, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            out.append(Detection(self.names[int(k)], float(c), (x1, y1, x2, y2), ((x1 + x2) / 2, (y1 + y2) / 2)))
        return out


_ROT = (0, 90, 180, 270)


class CameraModel:
    """Raw frame -> corrected frame: undistort with the calibration, then turn by rotate_deg."""

    def __init__(self, size: tuple[int, int], K=None, dist=None, rotate_deg: int = 0):
        self.w, self.h = size
        self.K = None if K is None else np.asarray(K, float)
        self.dist = None if dist is None else np.asarray(dist, float)
        self.rotate_deg = int(rotate_deg) % 360
        if self.rotate_deg not in _ROT:
            raise ValueError(f"rotate_deg must be one of {_ROT}")

    @classmethod
    def from_station(cls, station_yaml, camera_id: str | None = None) -> "CameraModel":
        import yaml
        station_yaml = Path(station_yaml)
        cams = yaml.safe_load(station_yaml.read_text())["cameras"]
        cam = next(c for c in cams if camera_id in (None, c["id"]))
        if not cam.get("calibration"):
            raise ValueError(f"camera {cam['id']} has no calibration; frame size unknown")
        cal = yaml.safe_load((station_yaml.parent / cam["calibration"]).read_text())
        return cls(tuple(cal["image_size"]), cal["camera_matrix"], cal["dist_coeffs"], cam.get("rotate_deg", 0))

    def correct_image(self, raw):
        import cv2
        if raw.shape[1] != self.w or raw.shape[0] != self.h:
            raise ValueError(f"frame {raw.shape[1]}x{raw.shape[0]} differs from calibration {self.w}x{self.h}")
        img = raw if self.K is None else cv2.undistort(raw, self.K, self.dist)
        code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        return img if self.rotate_deg == 0 else cv2.rotate(img, code[self.rotate_deg])

    def correct_points(self, pts) -> np.ndarray:
        """Raw px -> corrected px, matching correct_image exactly."""
        import cv2
        p = np.asarray(pts, float).reshape(-1, 2)
        if self.K is not None and len(p):
            p = cv2.undistortPoints(p.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
        x, y = p[:, 0], p[:, 1]
        w1, h1 = self.w - 1, self.h - 1
        if self.rotate_deg == 90:
            x, y = h1 - y, x
        elif self.rotate_deg == 180:
            x, y = w1 - x, h1 - y
        elif self.rotate_deg == 270:
            x, y = y, w1 - x
        return np.stack([x, y], axis=1)

    def map_detections(self, dets: list[Detection]) -> list[Detection]:
        if not dets:
            return []
        pts = self.correct_points([d.xy for d in dets])
        corners = self.correct_points([(x, y) for d in dets for x, y in
                                       ((d.box[0], d.box[1]), (d.box[2], d.box[1]), (d.box[2], d.box[3]),
                                        (d.box[0], d.box[3]))]).reshape(-1, 4, 2)
        return [replace(d, xy=(float(x), float(y)),
                        cbox=(float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())))
                for d, (x, y), c in zip(dets, pts, corners)]
