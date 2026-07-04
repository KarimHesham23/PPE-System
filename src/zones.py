"""Danger-zone polygons + point-in-polygon checks.

Zones are authored with the embedded zone editor (app/pages) and saved as
JSON. A worker triggers a zone violation only when their reference point
(foot or centroid) falls inside a zone AND they are PPE non-compliant.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.detector import Detection
from src.settings import get_settings, resolve_path

ZONE_FILL_COLOR = (0, 0, 200)


@dataclass
class Zone:
    name: str
    points: list[tuple[int, int]]

    def contains(self, point: tuple[float, float]) -> bool:
        contour = [[int(x), int(y)] for x, y in self.points]
        result = cv2.pointPolygonTest(
            _as_contour(contour), (float(point[0]), float(point[1])), False
        )
        return result >= 0


def _as_contour(points: list[list[int]]):
    return np.array(points, dtype=np.int32).reshape((-1, 1, 2))


def load_zones(path: str | None = None) -> list[Zone]:
    settings = get_settings()
    zones_path = resolve_path(path or settings.zones.zones_file)
    if not zones_path.exists():
        return []
    with open(zones_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Zone(name=z["name"], points=[tuple(p) for p in z["points"]]) for z in raw]


def save_zones(zones: list[Zone], path: str | None = None):
    settings = get_settings()
    zones_path = resolve_path(path or settings.zones.zones_file)
    zones_path.parent.mkdir(parents=True, exist_ok=True)
    raw = [{"name": z.name, "points": [list(p) for p in z.points]} for z in zones]
    with open(zones_path, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2)


def grab_frame(source: str, frame_index: int = 0) -> np.ndarray:
    """Grab a single reference frame from an image, video, or webcam index.

    Moved here from the old standalone tools/draw_zones.py so both the
    embedded zone editor and any future tooling share one implementation.
    """
    if source.isdigit() and not Path(source).exists():
        cap = cv2.VideoCapture(int(source))
    else:
        suffix = Path(source).suffix.lower()
        if suffix in (".jpg", ".jpeg", ".png", ".bmp"):
            frame = cv2.imread(source)
            if frame is None:
                raise FileNotFoundError(f"Could not read image: {source}")
            return frame
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    frame = None
    try:
        for i in range(frame_index + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {frame_index} from source: {source}")
    finally:
        cap.release()
    return frame


def draw_zones_overlay(frame: np.ndarray, zones: list[Zone]) -> np.ndarray:
    """Draw filled+outlined zone polygons on a copy of frame. Shared by the
    live pipeline overlay (src/pipeline.py) and the zone editor preview."""
    if not zones:
        return frame.copy()
    overlay = frame.copy()
    for zone in zones:
        pts = np.array(zone.points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [pts], ZONE_FILL_COLOR)
    out = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
    for zone in zones:
        pts = np.array(zone.points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], True, ZONE_FILL_COLOR, 2)
        x, y = zone.points[0]
        cv2.putText(out, zone.name, (int(x), int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ZONE_FILL_COLOR, 2, cv2.LINE_AA)
    return out


def reference_point(detection: Detection, mode: str = "foot") -> tuple[float, float]:
    return detection.foot_point if mode == "foot" else detection.centroid


def zone_for_point(point: tuple[float, float], zones: list[Zone]) -> str | None:
    for zone in zones:
        if zone.contains(point):
            return zone.name
    return None


def check_zone_violation(
    detection: Detection, zones: list[Zone], compliant: bool, point_mode: str = "foot"
) -> tuple[bool, str | None]:
    """A zone violation requires: inside a danger zone AND non-compliant."""
    point = reference_point(detection, point_mode)
    zone_name = zone_for_point(point, zones)
    is_violation = bool(zone_name) and not compliant
    return is_violation, zone_name
