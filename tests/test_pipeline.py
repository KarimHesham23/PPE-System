"""Standalone headless test for the full pipeline (Step 6).

Run: python -m tests.test_pipeline   (from ppe_system/)

Builds a synthetic "video" (the sample zidane.jpg frame repeated) with a
danger zone covering the bottom of the frame -- both detected people stand
there and are non-compliant, so this exercises detector -> tracker ->
ppe_logic -> zones -> alerts -> database end to end, and writes an
annotated output video for visual review.
"""

import json
import shutil
from pathlib import Path

import cv2
from ultralytics.utils import ASSETS

from src.pipeline import Pipeline
from src.settings import AlertSettings, DatabaseSettings, Settings, ZoneSettings

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
INPUT_VIDEO = OUTPUT_DIR / "pipeline_input.mp4"
OUTPUT_VIDEO = OUTPUT_DIR / "pipeline_output.mp4"
TEST_ZONES_PATH = OUTPUT_DIR / "pipeline_test_zones.json"
TEST_DB_PATH = OUTPUT_DIR / "pipeline_test.db"
TEST_SNAPSHOT_DIR = OUTPUT_DIR / "pipeline_test_snapshots"


def _build_input_video(n_frames: int = 20, path: Path = INPUT_VIDEO, fps: int = 10):
    frame = cv2.imread(str(ASSETS / "zidane.jpg"))
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()
    return w, h


def _write_danger_zone(w: int, h: int):
    zone = [{"name": "floor_zone", "points": [[0, int(h * 0.7)], [w, int(h * 0.7)], [w, h], [0, h]]}]
    TEST_ZONES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_ZONES_PATH, "w") as f:
        json.dump(zone, f)


def _test_settings(db_path: Path = TEST_DB_PATH, snapshot_dir: Path = TEST_SNAPSHOT_DIR) -> Settings:
    return Settings(
        zones=ZoneSettings(zones_file=str(TEST_ZONES_PATH)),
        database=DatabaseSettings(path=str(db_path)),
        alerts=AlertSettings(snapshot_dir=str(snapshot_dir), debounce_seconds=100),
    )


def test_full_pipeline_headless():
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    if TEST_SNAPSHOT_DIR.exists():
        shutil.rmtree(TEST_SNAPSHOT_DIR)

    w, h = _build_input_video()
    _write_danger_zone(w, h)
    settings = _test_settings()

    pipeline = Pipeline(settings)
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))

    last_stats = None
    frame_count = 0
    for annotated, stats in pipeline.run(str(INPUT_VIDEO)):
        writer.write(annotated)
        last_stats = stats
        frame_count += 1
    writer.release()

    print(f"Processed {frame_count} frames -> {OUTPUT_VIDEO}")
    print(f"Final frame stats: {last_stats}")

    assert frame_count == 20
    assert last_stats.active_workers == 2, "expected 2 tracked people"
    assert last_stats.compliant_workers == 0, "both people are bare-headed/no vest"
    assert last_stats.zone_violations == 2, "both people's foot points sit in the floor_zone"
    assert last_stats.compliance_rate == 0.0

    violations = pipeline.db.get_violations()
    assert len(violations) == 2, f"expected 1 logged episode per worker, got {len(violations)}"
    for v in violations:
        assert v["zone"] == "floor_zone"
        assert "helmet" in v["missing_ppe"] and "vest" in v["missing_ppe"]

    snapshots = list(TEST_SNAPSHOT_DIR.glob("*.jpg"))
    assert len(snapshots) == 2

    stats_summary = pipeline.db.compliance_stats()
    print(f"DB compliance_stats: {stats_summary}")
    assert stats_summary["total_workers"] == 2
    assert stats_summary["compliance_rate"] == 0.0

    print("OK: full pipeline (detector->tracker->ppe_logic->zones->alerts->db) works end to end")


def test_frame_sampling_processes_fewer_frames():
    sampled_video = OUTPUT_DIR / "pipeline_sampling_input.mp4"
    sampled_db = OUTPUT_DIR / "pipeline_sampling.db"
    sampled_snapshots = OUTPUT_DIR / "pipeline_sampling_snapshots"
    if sampled_db.exists():
        sampled_db.unlink()
    if sampled_snapshots.exists():
        shutil.rmtree(sampled_snapshots)

    w, h = _build_input_video(n_frames=30, path=sampled_video, fps=10)
    _write_danger_zone(w, h)
    settings = _test_settings(db_path=sampled_db, snapshot_dir=sampled_snapshots)

    pipeline_every_frame = Pipeline(settings)
    every_frame_count = sum(1 for _ in pipeline_every_frame.run(str(sampled_video)))

    pipeline_sampled = Pipeline(settings)
    sampled_count = sum(
        1 for _ in pipeline_sampled.run(str(sampled_video), sample_interval_frames=10)
    )

    print(f"every-frame count={every_frame_count}, sampled (every 10 frames) count={sampled_count}")
    assert every_frame_count == 30
    assert sampled_count < every_frame_count, "sampling should process fewer frames than every-frame mode"
    assert sampled_count == 3, "30 frames sampled every 10 frames should yield 3 processed frames"

    print("OK: frame sampling reduces the number of frames processed")


if __name__ == "__main__":
    test_full_pipeline_headless()
    test_frame_sampling_processes_fewer_frames()
