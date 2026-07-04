"""BoT-SORT integration (built into Ultralytics via model.track(persist=True))
plus per-worker state: current compliance and cumulative violation duration.

The tracker backend is modular: `TrackerSettings.tracker_type` picks a config
file by name from `_TRACKER_CONFIGS` (or an arbitrary yaml path), so swapping
BoT-SORT for ByteTrack or a custom tracker is a settings change, not a code
change.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

from src.detector import Detection, Detector
from src.settings import Settings, get_settings

_TRACKER_CONFIGS_DIR = Path(__file__).resolve().parent / "tracker_configs"
_TRACKER_CONFIGS: dict[str, Path] = {
    "botsort": _TRACKER_CONFIGS_DIR / "botsort.yaml",
    "bytetrack": _TRACKER_CONFIGS_DIR / "bytetrack.yaml",
}


def resolve_tracker_config(tracker_type: str) -> str:
    """Resolve a tracker_type setting to a yaml path understood by Ultralytics.

    Accepts a known key ("botsort", "bytetrack") or an arbitrary path to a
    custom tracker yaml, so new trackers can be added without code changes.
    """
    known = _TRACKER_CONFIGS.get(tracker_type.lower())
    if known is not None:
        return str(known)
    return tracker_type


@dataclass
class TrackedDetection(Detection):
    track_id: int = -1


class Tracker:
    """Wraps a Detector's underlying YOLO model and calls .track() instead
    of .predict(), so detector and tracker share one loaded model."""

    def __init__(self, detector: Detector, settings: Settings | None = None):
        self.detector = detector
        self.settings = settings or get_settings()
        tracker_cfg = self.settings.tracker
        self.tracker_yaml = resolve_tracker_config(tracker_cfg.tracker_type)
        self.persist = tracker_cfg.persist

    def track(self, frame) -> list[TrackedDetection]:
        results = self.detector.model.track(
            frame,
            persist=self.persist,
            tracker=self.tracker_yaml,
            conf=self.detector.confidence_threshold,
            iou=self.detector.iou_threshold,
            device=self.detector.device,
            verbose=False,
        )[0]

        detections = []
        boxes = results.boxes
        if boxes is None or boxes.id is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0])
            detections.append(
                TrackedDetection(
                    xyxy=tuple(box.xyxy[0].tolist()),
                    confidence=float(box.conf[0]),
                    cls_id=cls_id,
                    cls_name=self.detector.class_names[cls_id],
                    track_id=int(box.id[0]),
                )
            )
        return detections

    def reset(self):
        """Drop tracker state so IDs restart cleanly for a new source.

        Calls each underlying tracker's own `.reset()` (BYTETracker/BOTSORT
        both implement this to clear tracks and restart the ID counter).
        Deliberately does NOT touch `self.detector.model.predictor` itself:
        `Model` (torch.nn.Module) overrides `__getattr__` to delegate any
        *missing* attribute to the wrapped `DetectionModel`, so deleting the
        `predictor` attribute makes every later `self.predictor` access
        silently resolve to `DetectionModel.predictor`, which doesn't exist
        -- the model becomes unusable after the first reset.
        """
        predictor = getattr(self.detector.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            for t in predictor.trackers:
                t.reset()

    def set_lost_track_timeout(self, frames: int):
        """Adjust how many frames a lost/occluded track is kept alive, at runtime.

        BYTETracker/BOTSORT expose `max_frames_lost` as a plain public
        attribute, read fresh on every `update()` call, so mutating it here
        takes effect immediately -- no need to reconstruct the tracker
        (which, per Tracker.reset()'s fix, is never torn down between runs).
        """
        predictor = getattr(self.detector.model, "predictor", None)
        if predictor is None or not hasattr(predictor, "trackers"):
            return
        frames = max(1, int(frames))
        for t in predictor.trackers:
            t.max_frames_lost = frames


@dataclass
class WorkerState:
    track_id: int
    compliant: bool = True
    missing_ppe: list[str] = field(default_factory=list)
    current_violation_seconds: float = 0.0   # ongoing non-compliant streak
    total_violation_seconds: float = 0.0     # lifetime accumulation this session
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    last_seen_frame: int = 0


class WorkerStateManager:
    """Tracks per-worker (per track_id) compliance history across frames."""

    def __init__(self):
        self._workers: dict[int, WorkerState] = {}

    def update(
        self, track_id: int, compliant: bool, missing_ppe: list[str], dt: float, frame_index: int
    ) -> WorkerState:
        now = time.time()
        state = self._workers.get(track_id)
        if state is None:
            state = WorkerState(track_id=track_id, first_seen=now)
            self._workers[track_id] = state

        state.compliant = compliant
        state.missing_ppe = missing_ppe
        state.last_seen = now
        state.last_seen_frame = frame_index
        if compliant:
            state.current_violation_seconds = 0.0
        else:
            state.current_violation_seconds += dt
            state.total_violation_seconds += dt
        return state

    def get(self, track_id: int) -> WorkerState | None:
        return self._workers.get(track_id)

    def all_workers(self) -> dict[int, WorkerState]:
        return dict(self._workers)

    def prune_stale(
        self, active_track_ids: set[int], current_frame_index: int, max_age_frames: int = 60
    ) -> list[int]:
        """Drop workers not seen among active_track_ids for more than
        max_age_frames frames. Returns the track_ids that were removed."""
        stale = [
            tid for tid, s in self._workers.items()
            if tid not in active_track_ids and (current_frame_index - s.last_seen_frame) > max_age_frames
        ]
        for tid in stale:
            del self._workers[tid]
        return stale
