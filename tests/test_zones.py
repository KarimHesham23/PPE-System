"""Standalone smoke test for zones.py (Step 4).

Covers the headless logic only (save/load round trip, point-in-polygon,
combined zone+compliance violation check). The interactive polygon editor
in tools/draw_zones.py needs a human clicking a live window and can't be
exercised from an automated test.

Run: python -m tests.test_zones   (from ppe_system/)
"""

from pathlib import Path

from src.detector import Detection
from src.zones import Zone, check_zone_violation, load_zones, save_zones, zone_for_point

TEST_ZONES_PATH = Path(__file__).resolve().parent / "output" / "test_zones.json"


def test_save_and_load_roundtrip():
    zones = [
        Zone(name="loading_dock", points=[(0, 0), (100, 0), (100, 100), (0, 100)]),
        Zone(name="crane_area", points=[(200, 200), (300, 200), (250, 300)]),
    ]
    save_zones(zones, path=str(TEST_ZONES_PATH))
    loaded = load_zones(path=str(TEST_ZONES_PATH))

    assert len(loaded) == 2
    assert loaded[0].name == "loading_dock"
    assert loaded[0].points[2] == (100, 100)
    print(f"OK: saved/loaded {len(loaded)} zones from {TEST_ZONES_PATH}")
    return loaded


def test_point_in_polygon(zones):
    inside = zone_for_point((50, 50), zones)
    outside = zone_for_point((500, 500), zones)
    assert inside == "loading_dock"
    assert outside is None
    print(f"OK: point-in-polygon -> inside={inside}, outside={outside}")


def test_zone_violation_requires_noncompliance(zones):
    person_in_zone = Detection(xyxy=(30, 30, 70, 70), confidence=0.9, cls_id=3, cls_name="person")
    person_outside = Detection(xyxy=(600, 600, 640, 640), confidence=0.9, cls_id=3, cls_name="person")

    violation_noncompliant, zone_name = check_zone_violation(person_in_zone, zones, compliant=False)
    violation_compliant, _ = check_zone_violation(person_in_zone, zones, compliant=True)
    violation_outside, _ = check_zone_violation(person_outside, zones, compliant=False)

    assert violation_noncompliant is True and zone_name == "loading_dock"
    assert violation_compliant is False, "compliant worker in a zone should NOT be a violation"
    assert violation_outside is False, "non-compliant worker outside any zone should NOT be a violation"
    print("OK: zone violation only fires when inside a zone AND non-compliant")


if __name__ == "__main__":
    zones = test_save_and_load_roundtrip()
    test_point_in_polygon(zones)
    test_zone_violation_requires_noncompliance(zones)
