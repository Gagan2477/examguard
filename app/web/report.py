from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict

from app.storage.events_db import EventsDB


def build_report_files(run_dir: Path, events: EventsDB) -> Dict[str, str]:
    stats = events.stats_per_student()
    recent = events.list_recent(limit=500)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "summary": {
            "n_events": len(recent),
            "n_students_with_events": len(stats),
        },
        "per_student": stats,
        "events": list(reversed(recent)),
    }

    json_path = run_dir / "report.json"
    html_path = run_dir / "report.html"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Minimal HTML, easy to open locally.
    rows = "\n".join(
        f"<tr><td>{s['seat_id']}</td><td>{s['roll']}</td><td>{s['name']}</td>"
        f"<td>{s['n_events']}</td><td>{s['avg_severity']:.2f}</td><td>{s['max_severity']:.2f}</td></tr>"
        for s in stats
    )
    ev_rows = "\n".join(
        f"<tr><td>{e['ts_ms']}</td><td>{e['seat_id']}</td><td>{e['roll']}</td><td>{e['name']}</td>"
        f"<td>{e['event_type']}</td><td>{e['severity']:.2f}</td><td><pre>{json.dumps(e['details'], ensure_ascii=False)}</pre></td></tr>"
        for e in list(reversed(recent))
    )
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Exam Proctoring Report</title>
  <style>
    body {{ font-family: system-ui, Segoe UI, Arial; margin: 24px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; vertical-align: top; }}
    th {{ background: #f6f6f6; text-align: left; }}
    pre {{ margin: 0; white-space: pre-wrap; word-break: break-word; }}
  </style>
</head>
<body>
  <h2>Exam Proctoring Report</h2>
  <div><b>Generated:</b> {report['generated_at']}</div>
  <div><b>Run directory:</b> {report['run_dir']}</div>

  <h3>Per-student summary</h3>
  <table>
    <thead><tr><th>Seat</th><th>Roll</th><th>Name</th><th>#Events</th><th>Avg severity</th><th>Max severity</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>

  <h3>Event timeline</h3>
  <table>
    <thead><tr><th>ts_ms</th><th>Seat</th><th>Roll</th><th>Name</th><th>Type</th><th>Severity</th><th>Details</th></tr></thead>
    <tbody>{ev_rows}</tbody>
  </table>

  <p>JSON report: <code>{json_path.name}</code></p>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")

    return {"report_json": str(json_path), "report_html": str(html_path)}

