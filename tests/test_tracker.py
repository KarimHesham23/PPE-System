"""Standalone smoke test for the tracker + worker-state manager (Step 3).

Run: python -m tests.test_tracker   (from ppe_system/)

Feeds the same sample frame repeatedly (a stand-in "video") to confirm:
  - track IDs stay stable across frames (BoT-SORT persistence works)
  - per-worker compliance + violation duration accumulate correctly
"""

import cv2
from ultralytics.utils import ASSETS

from src.detector import Detector
from src.ppe_logic import evaluate_compliance
from src.tracker import Tracker, WorkerStateManager


def test_track_id_stability_and_worker_state(n_frames: int = 10, dt: float = 0.2):
    detector = Detector()
    tracker = Tracker(detector)
    tracker.reset()
    manager = WorkerStateManager()

    frame = cv2.imread(str(ASSETS / "zidane.jpg"))

    seen_id_sets = []
    for frame_idx in range(n_frames):
        tracked = tracker.track(frame)
        records = evaluate_compliance(tracked, frame.shape[:2])

        frame_ids = set()
        for r in records:
            track_id = r.person.track_id
            frame_ids.add(track_id)
            manager.update(track_id, r.compliant, r.missing_ppe, dt=dt, frame_index=frame_idx)
        seen_id_sets.append(frame_ids)
        print(f"frame {frame_idx}: track_ids={sorted(frame_ids)}")

    # IDs should stabilize: the set of IDs seen in the final frames should be identical.
    assert seen_id_sets[-1] == seen_id_sets[-2], "track IDs should be stable once confirmed"

    print("\nFinal worker states:")
    for track_id, state in manager.all_workers().items():
        print(
            f"  worker #{track_id}: compliant={state.compliant} "
            f"missing={state.missing_ppe} "
            f"current_violation_s={state.current_violation_seconds:.1f} "
            f"total_violation_s={state.total_violation_seconds:.1f}"
        )
        assert state.compliant is False
        expected_total = round(n_frames * dt, 4)
        assert abs(state.total_violation_seconds - expected_total) < 1e-6, (
            f"expected {expected_total}s of accumulated violation, got {state.total_violation_seconds}"
        )

    print("OK: track IDs stable and violation duration accumulates correctly")


if __name__ == "__main__":
    test_track_id_stability_and_worker_state()
