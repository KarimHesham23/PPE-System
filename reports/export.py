"""CSV export + PDF summary generation for a date range of violations."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.database import Database
from src.settings import Settings, get_settings, resolve_path

VIOLATION_COLUMNS = ["id", "worker_id", "missing_ppe", "zone", "timestamp", "snapshot_path", "duration", "analysis_id"]


def _output_dir(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    out_dir = resolve_path(settings.reports.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def export_csv(
    db: Database, start: str | None = None, end: str | None = None, settings: Settings | None = None
) -> Path:
    violations = db.get_violations(start=start, end=end)
    out_path = _output_dir(settings) / f"ppe_violations_{_timestamp_slug()}.csv"
    df = pd.DataFrame(violations, columns=VIOLATION_COLUMNS) if violations else pd.DataFrame(columns=VIOLATION_COLUMNS)
    df.to_csv(out_path, index=False)
    return out_path


def _per_worker_breakdown(violations: list[dict]) -> list[dict]:
    by_worker = defaultdict(lambda: {"violations": 0, "duration": 0.0, "missing": Counter()})
    for v in violations:
        w = by_worker[v["worker_id"]]
        w["violations"] += 1
        w["duration"] += v["duration"]
        for item in v["missing_ppe"].split(","):
            item = item.strip()
            if item:
                w["missing"][item] += 1

    rows = []
    for worker_id in sorted(by_worker):
        data = by_worker[worker_id]
        missing_summary = ", ".join(f"{k} ({v})" for k, v in data["missing"].most_common())
        rows.append({
            "worker_id": worker_id,
            "violations": data["violations"],
            "duration_min": round(data["duration"] / 60, 1),
            "missing_ppe": missing_summary,
        })
    return rows


def export_pdf(
    db: Database,
    start: str | None = None,
    end: str | None = None,
    period_label: str = "",
    settings: Settings | None = None,
) -> Path:
    violations = db.get_violations(start=start, end=end)
    stats = db.compliance_stats(start=start, end=end)
    worker_rows = _per_worker_breakdown(violations)

    out_path = _output_dir(settings) / f"ppe_report_{_timestamp_slug()}.pdf"
    doc = SimpleDocTemplate(str(out_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("PPE Compliance Report", styles["Title"]))
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(Paragraph(f"Period: {period_label or 'All time'} | Generated: {generated}", styles["Normal"]))
    story.append(Spacer(1, 16))

    header_style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a19")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c3c2b7")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f4")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
    ])

    summary_data = [
        ["Metric", "Value"],
        ["Monitored workers", stats["total_workers"]],
        ["Workers with violations", stats["workers_with_violations"]],
        ["Compliance rate", f"{stats['compliance_rate'] * 100:.1f}%"],
        ["Total violations logged", stats["total_violations"]],
        ["Total violation time", f"{stats['total_violation_seconds'] / 60:.1f} min"],
    ]
    summary_table = Table(summary_data, colWidths=[220, 220])
    summary_table.setStyle(header_style)
    story.append(summary_table)
    story.append(Spacer(1, 20))

    story.append(Paragraph("Per-Worker Breakdown", styles["Heading2"]))
    if worker_rows:
        table_data = [["Worker ID", "Violations", "Duration (min)", "Missing PPE"]]
        table_data += [
            [f"#{r['worker_id']}", r["violations"], r["duration_min"], r["missing_ppe"]]
            for r in worker_rows
        ]
        worker_pdf_table = Table(table_data, colWidths=[70, 70, 90, 210])
        worker_pdf_table.setStyle(header_style)
        story.append(worker_pdf_table)
    else:
        story.append(Paragraph("No violations logged in this period.", styles["Normal"]))

    doc.build(story)
    return out_path
