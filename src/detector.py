"""YOLO load + inference wrapper. Loads the existing fine-tuned checkpoint
once and exposes structured detections for the rest of the pipeline."""

from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from src.settings import Settings, get_settings, resolve_path


@dataclass
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    cls_id: int
    cls_name: str

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def foot_point(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, y2


class Detector:
    """Loads the fine-tuned checkpoint once; runs inference per frame."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        model_cfg = self.settings.model
        checkpoint_path = resolve_path(model_cfg.checkpoint)
        self.model = YOLO(str(checkpoint_path))
        self.class_names: dict[int, str] = self.model.names
        self.confidence_threshold = model_cfg.confidence_threshold
        self.iou_threshold = model_cfg.iou_threshold
        self.device = model_cfg.device

    def predict(self, frame: np.ndarray, conf: float | None = None) -> list[Detection]:
        conf = conf if conf is not None else self.confidence_threshold
        results = self.model.predict(
            frame,
            conf=conf,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            detections.append(
                Detection(
                    xyxy=tuple(box.xyxy[0].tolist()),
                    confidence=float(box.conf[0]),
                    cls_id=cls_id,
                    cls_name=self.class_names[cls_id],
                )
            )
        return detections


_BOX_COLORS = {
    "helmet": (46, 204, 113),
    "vest": (46, 204, 113),
    "no_helmet": (231, 76, 60),
    "no_vest": (231, 76, 60),
    "person": (52, 152, 219),
}


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw raw detections on a copy of the frame. Useful for standalone
    verification of the detector before tracker/logic layers are added."""
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.xyxy)
        color = _BOX_COLORS.get(det.cls_name, (200, 200, 200))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.cls_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            annotated, label, (x1 + 2, max(0, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
    return annotated
