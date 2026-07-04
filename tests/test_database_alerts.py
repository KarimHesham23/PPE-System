"""Standalone smoke test for database.py + alerts.py (Step 5).

Run: python -m tests.test_database_alerts   (from ppe_system/)

Uses an isolated test DB + snapshot dir (absolute paths under tests/output)
so it never touches the real data/ directory.
"""

import shutil
import time
from pathlib import Path

from src.alerts import AlertManager
from src.database import Database
from src.detector import Detection
from src.settings import AlertSettings, DatabaseSettings, Settings
from src.tracker import WorkerState

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TEST_DB_PATH = OUTPUT_DIR / "test_ppe_system.db"
TEST_SNAPSHOT_DIR = OUTPUT_DIR / "test_snapshots"


def _test_settings() -> Settings:
    return Settings(
        database=DatabaseSettings(path=str(TEST_DB_PATH)),
        alerts=AlertSettings(snapshot_dir=str(TEST_SNAPSHOT_DIR), debounce_seconds=100),
    )


def test_debounced_violation_episodes():
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    if TEST_SNAPSHOT_DIR.exists():
        shutil.rmtree(TEST_SNAPSHOT_DIR)

    settings = _test_settings()
    db = Database(settings)
    alerts = AlertManager(db, settings)

    import numpy as np
    frame = np.zeros((200, 200, 3), dtype="uint8")
    detection = Detection(xyxy=(50, 50, 150, 150), confidence=0.9, cls_id=3, cls_name="person")

    track_id = 42
    # Frame 1: worker goes non-compliant -> should open a new episode (1 row).
    state = WorkerState(track_id=track_id, compliant=False, missing_ppe=["helmet"])
    vid1 = alerts.process(frame, state, detection, zone_name="loading_dock")
    assert vid1 is not None, "first non-compliant frame should log a new violation"

    time.sleep(0.05)
    # Frame 2: still non-compliant -> same episode, duration updates, no new row.
    vid2 = alerts.process(frame, state, detection, zone_name="loading_dock")
    assert vid2 is None, "ongoing violation should not create a second row"

    time.sleep(0.05)
    # Frame 3: worker becomes compliant -> episode closes.
    compliant_state = WorkerState(track_id=track_id, compliant=True, missing_ppe=[])
    vid3 = alerts.process(frame, compliant_state, detection, zone_name="loading_dock")
    assert vid3 is None

    # Frame 4: non-compliant again -> a fresh, second episode/row.
    vid4 = alerts.process(frame, state, detection, zone_name="loading_dock")
    assert vid4 is not None and vid4 != vid1, "a new violation episode after compliance should log a new row"

    violations = db.get_violations()
    assert len(violations) == 2, f"expected 2 violation rows, got {len(violations)}"
    first_row = next(v for v in violations if v["id"] == vid1)
    assert first_row["duration"] > 0, "first episode's duration should have been updated before it closed"
    print(f"OK: {len(violations)} violation rows logged, first episode duration={first_row['duration']:.3f}s")

    snapshots = list(TEST_SNAPSHOT_DIR.glob("*.jpg"))
    assert len(snapshots) == 2, f"expected 2 snapshots (one per episode), got {len(snapshots)}"
    print(f"OK: {len(snapshots)} snapshot files saved to {TEST_SNAPSHOT_DIR}")

    stats = db.compliance_stats()
    assert stats["total_workers"] == 1
    assert stats["workers_with_violations"] == 1
    assert stats["compliance_rate"] == 0.0
    print(f"OK: compliance_stats -> {stats}")


if __name__ == "__main__":
    test_debounced_violation_episodes()
