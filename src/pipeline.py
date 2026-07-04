"""Ties detector -> tracker -> PPE logic -> zone check -> alerts together.

Single reusable entry point: accepts a source (video file path, webcam
index, or RTSP URL) and yields annotated frames + live stats. Streamlit
(or anything else) only needs to consume Pipeline.run(source). An optional
sample_interval_frames skips frames between detector runs (e.g. 5 = only
process every 5th frame, to cut processing time on long videos); defaults
to 1 to process every frame.
"""

import time
from dataclasses import dataclass, field
from typing import Generator

import cv2
import numpy as np

from src.alerts import AlertManager
from src.database import Database
from src.detector import Detector
from src.ppe_logic import evaluate_compliance
from src.settings import Settings, get_settings
from src.tracker import Tracker, WorkerStateManager
from src.zones import Zone, check_zone_violation, draw_zones_overlay, load_zones

COMPLIANT_COLOR = (46, 204, 113)     # green
NON_COMPLIANT_COLOR = (60, 76, 231)  # red (BGR)
ZONE_VIOLATION_COLOR = (0, 140, 255)  # orange


@dataclass
class WorkerFrameInfo:
    track_id: int
    compliant: bool
    missing_ppe: list[str]
    zone: str | None
    zone_violation: bool
    current_violation_seconds: float
    total_violation_seconds: float


@dataclass
class FrameStats:
    frame_index: int
    timestamp: float
    active_workers: int
    compliant_workers: int
    non_compliant_workers: int
    zone_violations: int
    compliance_rate: float
    workers: list[WorkerFrameInfo] = field(default_factory=list)


class Pipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

        self.detector = Detector(self.settings)
        self.tracker = Tracker(self.detector, self.settings)
        self.zones: list[Zone] = load_zones(self.settings.zones.zones_file)
        self.db = Database(self.settings)
        self.alerts = AlertManager(self.db, self.settings)
        self.worker_manager = WorkerStateManager()

        self.zone_point_mode = self.settings.zones.point
        # Mutable at runtime (like detector.confidence_threshold) so the
        # dashboard's Lost Track Timeout slider takes effect immediately.
        self.lost_track_timeout_frames = self.settings.tracker.lost_track_timeout_frames

        self._frame_index = 0
        self._last_time: float | None = None

    def reset(self):
        """Clear all per-run state; call before starting a new source."""
        self.tracker.reset()
        self.worker_manager = WorkerStateManager()
        self.reload_zones()
        self._frame_index = 0
        self._last_time = None

    def reload_zones(self):
        """Re-read the zones file from disk (e.g. after editing zones in the dashboard)."""
        self.zones = load_zones(self.settings.zones.zones_file)

    @staticmethod
    def _open_source(source) -> cv2.VideoCapture:
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")
        return cap

    def process_frame(
        self, frame: np.ndarray, analysis_id: str | None = None
    ) -> tuple[np.ndarray, FrameStats]:
        now = time.time()
        dt = (now - self._last_time) if self._last_time is not None else 0.0
        self._last_time = now

        self.tracker.set_lost_track_timeout(self.lost_track_timeout_frames)
        tracked = self.tracker.track(frame)
        records = evaluate_compliance(tracked, frame.shape[:2], self.settings)

        annotated = draw_zones_overlay(frame, self.zones)

        active_ids = set()
        compliant_count = 0
        zone_violation_count = 0
        worker_infos = []

        for record in records:
            det = record.person  # TrackedDetection
            track_id = det.track_id
            active_ids.add(track_id)

            state = self.worker_manager.update(
                track_id, record.compliant, record.missing_ppe, dt, self._frame_index
            )
            is_violation, zone_name = check_zone_violation(
                det, self.zones, record.compliant, self.zone_point_mode
            )

            if record.compliant:
                compliant_count += 1
            if is_violation:
                zone_violation_count += 1

            self.alerts.process(frame, state, det, zone_name, analysis_id=analysis_id)
            self._draw_worker(annotated, det, record, zone_name, is_violation)

            worker_infos.append(
                WorkerFrameInfo(
                    track_id=track_id,
                    compliant=record.compliant,
                    missing_ppe=record.missing_ppe,
                    zone=zone_name,
                    zone_violation=is_violation,
                    current_violation_seconds=state.current_violation_seconds,
                    total_violation_seconds=state.total_violation_seconds,
                )
            )

        removed = self.worker_manager.prune_stale(active_ids, self._frame_index, self.lost_track_timeout_frames)
        for track_id in removed:
            self.alerts.handle_worker_removed(track_id)

        total = len(records)
        stats = FrameStats(
            frame_index=self._frame_index,
            timestamp=now,
            active_workers=total,
            compliant_workers=compliant_count,
            non_compliant_workers=total - compliant_count,
            zone_violations=zone_violation_count,
            compliance_rate=(compliant_count / total) if total else 1.0,
            workers=worker_infos,
        )
        self._frame_index += 1
        return annotated, stats

    def run(
        self,
        source,
        sample_interval_frames: int = 1,
        analysis_id: str | None = None,
    ) -> Generator[tuple[np.ndarray, FrameStats], None, None]:
        """Process a source frame by frame.

        sample_interval_frames > 1 skips frames between detector runs (e.g.
        5 = process every 5th frame). Skipped frames are never fed to the
        detector, so this is a real reduction in processing time, not just a
        display throttle. Defaults to 1 (process every frame).
        """
        self.reset()
        cap = self._open_source(source)
        stride = max(1, int(sample_interval_frames))
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    yield self.process_frame(frame, analysis_id=analysis_id)
                idx += 1
        finally:
            cap.release()

    @staticmethod
    def _draw_worker(frame: np.ndarray, det, record, zone_name, is_violation):
        x1, y1, x2, y2 = (int(v) for v in det.xyxy)
        color = ZONE_VIOLATION_COLOR if is_violation else (
            COMPLIANT_COLOR if record.compliant else NON_COMPLIANT_COLOR
        )
        thickness = 3 if is_violation else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = f"#{det.track_id}"
        if not record.compliant:
            label += f" missing: {','.join(record.missing_ppe)}"
        if is_violation:
            label += f" [ZONE: {zone_name}]"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return frame
