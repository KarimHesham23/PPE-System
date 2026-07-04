"""Standalone smoke test for the detector wrapper (Step 1).

Run: python -m tests.test_detector   (from ppe_system/)

Uses ultralytics' bundled sample image (zidane.jpg, contains people) since no
PPE-labeled sample media ships with this repo. This only verifies the
detector's plumbing (load once, run inference, return structured boxes,
draw annotations) -- not PPE-specific accuracy.
"""

from collections import Counter
from pathlib import Path

import cv2
from ultralytics.utils import ASSETS

from src.detector import Detector, draw_detections

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def test_image():
    detector = Detector()
    img_path = ASSETS / "zidane.jpg"
    frame = cv2.imread(str(img_path))

    detections = detector.predict(frame)
    counts = Counter(d.cls_name for d in detections)
    print(f"[image] {img_path.name}: {len(detections)} detections -> {dict(counts)}")

    annotated = draw_detections(frame, detections)
    out_path = OUTPUT_DIR / "detector_image.jpg"
    cv2.imwrite(str(out_path), annotated)
    print(f"[image] saved annotated frame to {out_path}")


def test_video(n_frames: int = 15):
    detector = Detector()
    img_path = ASSETS / "zidane.jpg"
    frame = cv2.imread(str(img_path))
    h, w = frame.shape[:2]

    out_path = OUTPUT_DIR / "detector_video.mp4"
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (w, h)
    )

    total_detections = 0
    for _ in range(n_frames):
        detections = detector.predict(frame)
        total_detections += len(detections)
        annotated = draw_detections(frame, detections)
        writer.write(annotated)
    writer.release()

    print(f"[video] wrote {n_frames} frames, {total_detections} total detections -> {out_path}")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test_image()
    test_video()
