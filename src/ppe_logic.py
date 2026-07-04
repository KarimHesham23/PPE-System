"""Associate PPE detections to persons and derive per-person compliance.

A required PPE item (e.g. "helmet") is defined by a pair of mutually
exclusive classes: a "present" class (helmet) and a "missing" class
(no_helmet). For each person we find the nearest such box (of either
class) within a distance threshold and read its state off the matched
class.
"""

import math
from dataclasses import dataclass, field

from src.detector import Detection
from src.settings import Settings, get_settings


@dataclass
class PersonCompliance:
    person: Detection
    person_index: int
    item_status: dict[str, str] = field(default_factory=dict)   # requirement -> present/missing/unknown
    item_compliant: dict[str, bool] = field(default_factory=dict)
    compliant: bool = True
    missing_ppe: list[str] = field(default_factory=list)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _greedy_associate(
    persons: list[Detection], candidates: list[Detection], max_dist: float
) -> dict[int, Detection]:
    """Nearest-neighbor greedy matching: each candidate box goes to at most
    one person, each person gets at most one candidate for this item."""
    pairs = []
    for pi, p in enumerate(persons):
        for ci, c in enumerate(candidates):
            dist = _distance(p.centroid, c.centroid)
            if dist <= max_dist:
                pairs.append((dist, pi, ci))
    pairs.sort(key=lambda t: t[0])

    assigned: dict[int, Detection] = {}
    used_candidates: set[int] = set()
    for _, pi, ci in pairs:
        if pi in assigned or ci in used_candidates:
            continue
        assigned[pi] = candidates[ci]
        used_candidates.add(ci)
    return assigned


def evaluate_compliance(
    detections: list[Detection],
    frame_shape: tuple[int, int],
    settings: Settings | None = None,
) -> list[PersonCompliance]:
    """frame_shape is (height, width)."""
    settings = settings or get_settings()
    logic_cfg = settings.ppe_logic

    person_class = logic_cfg.person_class
    ppe_pairs = logic_cfg.ppe_pairs
    required = logic_cfg.required_ppe
    fail_safe = logic_cfg.fail_safe_on_missing_detection
    max_dist_frac = logic_cfg.max_association_distance

    h, w = frame_shape
    diag = math.hypot(h, w)
    max_dist = max_dist_frac * diag

    persons = [d for d in detections if d.cls_name == person_class]
    records = [PersonCompliance(person=p, person_index=i) for i, p in enumerate(persons)]

    for item_name in required:
        pair = ppe_pairs[item_name]
        candidates = [d for d in detections if d.cls_name in (pair.present, pair.missing)]
        assigned = _greedy_associate(persons, candidates, max_dist)

        for pi, record in enumerate(records):
            match = assigned.get(pi)
            if match is None:
                status = "unknown"
                ok = not fail_safe
            elif match.cls_name == pair.present:
                status = "present"
                ok = True
            else:
                status = "missing"
                ok = False

            record.item_status[item_name] = status
            record.item_compliant[item_name] = ok

    for record in records:
        record.compliant = all(record.item_compliant.values())
        record.missing_ppe = [
            name for name, ok in record.item_compliant.items() if not ok
        ]

    return records
