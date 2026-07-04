"""Snapshot capture + debounced violation logging.

One violation "episode" per worker is logged as a single DB row: it opens
when a tracked worker first goes non-compliant, its duration is updated
each frame while the violation continues, and it closes (clearing state so
a future violation logs a fresh row) once the worker becomes compliant or
is no longer tracked.
"""

import time
from pathlib import Path

import cv2

from src.database import Database
from src.detector import Detection
from src.settings import Settings, get_settings, resolve_path
from src.tracker import WorkerState


class AlertManager:
    def __init__(self, db: Database, settings: Settings | None = None):
        self.db = db
        self.settings = settings or get_settings()
        alerts_cfg = self.settings.alerts

        self.snapshot_dir = resolve_path(alerts_cfg.snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.debounce_seconds = alerts_cfg.debounce_seconds

        # track_id -> {"since": float, "violation_id": int, "last_alert": float}
        self._active: dict[int, dict] = {}

    def process(
        self,
        frame,
        worker_state: WorkerState,
        detection: Detection,
        zone_name: str | None,
        analysis_id: str | None = None,
    ) -> int | None:
        """Call once per tracked worker per frame. Returns a new violation
        id if a fresh episode was logged this call, else None."""
        track_id = worker_state.track_id
        self.db.upsert_worker(track_id)

        if worker_state.compliant:
            self._active.pop(track_id, None)
            return None

        now = time.time()
        episode = self._active.get(track_id)

        if episode is None:
            snapshot_path = self._save_snapshot(frame, detection, worker_state, track_id, analysis_id)
            violation_id = self.db.log_violation(
                worker_id=track_id,
                missing_ppe=worker_state.missing_ppe,
                zone=zone_name,
                snapshot_path=str(snapshot_path) if snapshot_path else None,
                duration=0.0,
                analysis_id=analysis_id,
            )
            self._active[track_id] = {"since": now, "violation_id": violation_id, "last_alert": now}
            return violation_id

        self.db.update_violation_duration(episode["violation_id"], now - episode["since"])
        return None

    def handle_worker_removed(self, track_id: int):
        """Call when a worker's track is dropped (left frame / lost)."""
        self._active.pop(track_id, None)

    def _save_snapshot(
        self,
        frame,
        detection: Detection,
        worker_state: WorkerState,
        track_id: int,
        analysis_id: str | None = None,
    ) -> Path | None:
        if frame is None:
            return None
        x1, y1, x2, y2 = (int(v) for v in detection.xyxy)
        h, w = frame.shape[:2]
        pad = 15
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            crop = frame.copy()

        label = f"worker #{track_id} missing: {', '.join(worker_state.missing_ppe)}"
        cv2.putText(crop, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

        timestamp = time.strftime("%Y%m%d_%H%M%S") + f"{int(time.time() * 1000) % 1000:03d}"
        filename = f"worker{track_id}_{timestamp}.jpg"
        out_dir = self.snapshot_dir / analysis_id if analysis_id else self.snapshot_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        cv2.imwrite(str(out_path), crop)
        return out_path
