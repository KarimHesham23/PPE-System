"""Typed application settings (replaces config.yaml).

All paths are resolved relative to the ppe_system project root, regardless
of the caller's working directory. Values can be overridden via a `.env`
file (see `.env.example`) or real environment variables, using a double
underscore to address nested fields, e.g.:

    PPE_MODEL__DEVICE=cuda
    PPE_TRACKER__TRACKER_TYPE=botsort
    PPE_VIDEO_PROCESSING__SAMPLE_INTERVAL_SECONDS=1.0
"""

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class PPEPair(BaseModel):
    present: str
    missing: str


class ModelSettings(BaseModel):
    checkpoint: str = "checkpoints/best.pt"
    # Class names/order as trained (must match checkpoint's model.names and data.yaml)
    class_names: list[str] = ["helmet", "no_helmet", "no_vest", "person", "vest"]
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.5
    device: str = "cuda"   # "cpu", "cuda", or "cuda:0"


class TrackerSettings(BaseModel):
    # Either a key into src/tracker_configs/ ("botsort", "bytetrack") or an
    # absolute/relative path to a custom tracker yaml.
    tracker_type: str = "botsort"
    persist: bool = True
    # How many consecutive frames a temporarily lost/occluded worker is kept
    # alive for -- both by the underlying tracker and by our own app-level
    # worker bookkeeping. A single knob for both, adjustable at runtime from
    # the dashboard sidebar. Frame-based (not time-based) so it means the
    # same thing regardless of the source's fps.
    lost_track_timeout_frames: int = 60


class PPELogicSettings(BaseModel):
    # Positive/negative class pairs the association logic understands.
    ppe_pairs: dict[str, PPEPair] = {
        "helmet": PPEPair(present="helmet", missing="no_helmet"),
        "vest": PPEPair(present="vest", missing="no_vest"),
    }
    person_class: str = "person"
    # PPE items that are mandatory for a worker to be considered compliant.
    required_ppe: list[str] = ["helmet", "vest"]
    # Max centroid distance (in fraction of frame diagonal) to associate a PPE box to a person.
    max_association_distance: float = 0.25
    # If no PPE box (present or missing) is found near a person for a required item,
    # treat that item as non-compliant ("fail-safe") instead of "unknown".
    fail_safe_on_missing_detection: bool = True


class ZoneSettings(BaseModel):
    zones_file: str = "data/zones/zones.json"
    # A worker only triggers a zone violation if inside a danger zone AND non-compliant.
    point: str = "foot"   # "foot" (bottom-center of box) or "centroid"


class AlertSettings(BaseModel):
    snapshot_dir: str = "data/snapshots"
    # Seconds a worker must remain compliant before a new violation can be logged again.
    debounce_seconds: float = 10


class DatabaseSettings(BaseModel):
    path: str = "data/ppe_system.db"


class ReportSettings(BaseModel):
    output_dir: str = "reports/output"


class VideoProcessingSettings(BaseModel):
    # 1 means process every frame. Presets used by the UI: 1, 5, 15, 30.
    sample_interval_frames: int = 1


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_prefix="PPE_",
        extra="ignore",
    )

    model: ModelSettings = Field(default_factory=ModelSettings)
    tracker: TrackerSettings = Field(default_factory=TrackerSettings)
    ppe_logic: PPELogicSettings = Field(default_factory=PPELogicSettings)
    zones: ZoneSettings = Field(default_factory=ZoneSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    reports: ReportSettings = Field(default_factory=ReportSettings)
    video_processing: VideoProcessingSettings = Field(default_factory=VideoProcessingSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a path from settings relative to the project root."""
    p = Path(relative_path)
    return p if p.is_absolute() else PROJECT_ROOT / p
