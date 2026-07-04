"""Standalone smoke test for PPE association/compliance logic (Step 2).

Run: python -m tests.test_ppe_logic   (from ppe_system/)
"""

from pathlib import Path

import cv2
from ultralytics.utils import ASSETS

from src.detector import Detector
from src.ppe_logic import evaluate_compliance

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def test_compliance_on_sample_image():
    detector = Detector()
    img_path = ASSETS / "zidane.jpg"
    frame = cv2.imread(str(img_path))

    detections = detector.predict(frame)
    records = evaluate_compliance(detections, frame.shape[:2])

    print(f"{len(records)} person(s) found")
    for r in records:
        print(
            f"  person #{r.person_index}: compliant={r.compliant} "
            f"status={r.item_status} missing={r.missing_ppe}"
        )

    assert len(records) == 2, "expected 2 people in zidane.jpg"
    for r in records:
        assert r.compliant is False, "both people are bare-headed with no vest -> non-compliant"
        assert set(r.missing_ppe) == {"helmet", "vest"}

    print("OK: compliance logic matches expected non-compliant state")


if __name__ == "__main__":
    test_compliance_on_sample_image()
