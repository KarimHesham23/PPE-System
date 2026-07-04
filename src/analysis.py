"""Video-analysis session helpers: unique IDs, metadata probing, persisted
uploads, session finalization, and deletion -- shared by every source (Local
Path, RTSP, Webcam, Upload Video), all of which run through Pipeline.run()'s
live frame-by-frame loop and land in the same `analyses` table.
"""

import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2

from src.database import Database
from src.settings import Settings, get_settings, resolve_path


@dataclass
class VideoMetadata:
    fps: float
    width: int
    height: int
    total_frames: int
    duration_seconds: float


def new_analysis_id() -> str:
    return uuid.uuid4().hex[:12]


def probe_video(video_path: str | Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps if fps else 0.0
        return VideoMetadata(fps=fps, width=width, height=height,
                              total_frames=total_frames, duration_seconds=duration_seconds)
    finally:
        cap.release()


def persist_upload(uploaded_bytes: bytes, filename: str, analysis_id: str, settings: Settings) -> Path:
    """Save an uploaded video permanently under data/uploads/{analysis_id}/."""
    upload_dir = resolve_path("data/uploads") / analysis_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / filename
    dest.write_bytes(uploaded_bytes)
    return dest


def finalize_session(
    db: Database,
    analysis_id: str,
    compliance_rate: float,
    processed_frames: int,
    elapsed_seconds: float,
) -> int:
    """Mark a monitoring session completed and save its final tallies.

    The single place every source (upload / local path / webcam / RTSP)
    reports a finished session, so Video History reflects all of them
    identically. Returns the violation count for convenience.
    """
    violation_count = len(db.get_violations(analysis_id=analysis_id))
    db.update_analysis(
        analysis_id,
        status="completed",
        violation_count=violation_count,
        compliance_rate=compliance_rate,
        processed_frames=processed_frames,
        duration_seconds=elapsed_seconds,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    return violation_count


def delete_analysis(db: Database, analysis_id: str):
    """Delete an analysis' DB rows, stored video, and screenshots together."""
    analysis = db.get_analysis(analysis_id)
    if analysis is None:
        return

    upload_dir = resolve_path("data/uploads") / analysis_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)

    snapshot_dir = resolve_path(get_settings().alerts.snapshot_dir) / analysis_id
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir, ignore_errors=True)

    db.delete_analysis(analysis_id)
