"""Standalone smoke test for reports/export.py (Step 8).

Run: python -m tests.test_reports   (from ppe_system/)

Reuses the DB populated by tests/test_pipeline.py -- run that first (or this
test seeds a couple of rows itself if the DB is empty).
"""

from pathlib import Path

from reports.export import export_csv, export_pdf
from src.database import Database
from src.settings import DatabaseSettings, ReportSettings, Settings

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TEST_DB_PATH = OUTPUT_DIR / "reports_test.db"
REPORTS_OUTPUT_DIR = OUTPUT_DIR / "reports_output"


def _test_settings() -> Settings:
    return Settings(
        database=DatabaseSettings(path=str(TEST_DB_PATH)),
        reports=ReportSettings(output_dir=str(REPORTS_OUTPUT_DIR)),
    )


def test_export_csv_and_pdf():
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()

    settings = _test_settings()
    db = Database(settings)
    db.log_violation(1, ["helmet"], "loading_dock", None, duration=12.5)
    db.log_violation(2, ["helmet", "vest"], "crane_area", None, duration=30.0)
    db.log_violation(1, ["vest"], None, None, duration=5.0)

    csv_path = export_csv(db, settings=settings)
    assert csv_path.exists() and csv_path.stat().st_size > 0
    print(f"OK: CSV exported to {csv_path}")

    pdf_path = export_pdf(db, period_label="Smoke Test", settings=settings)
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
    print(f"OK: PDF exported to {pdf_path}")

    with open(csv_path) as f:
        content = f.read()
    assert "loading_dock" in content and "crane_area" in content

    stats = db.compliance_stats()
    print(f"compliance_stats: {stats}")
    assert stats["total_workers"] == 2
    assert stats["workers_with_violations"] == 2


if __name__ == "__main__":
    test_export_csv_and_pdf()
