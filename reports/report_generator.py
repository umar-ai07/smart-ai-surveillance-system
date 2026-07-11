import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.platypus import HRFlowable
from datetime import datetime
from database.db_manager import get_recent_detections, get_alerts, get_stats

def generate_report(output_path=None, limit=100, threat_type=None):
    """Generate PDF incident report from database"""

    if not output_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"reports/surveillance_report_{timestamp}.pdf"

    os.makedirs("reports", exist_ok=True)

    # Create PDF document
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=inch,
        bottomMargin=inch
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=20,
        textColor=colors.HexColor('#1a1a2e'),
        spaceAfter=10
    )

    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#16213e'),
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=5
    )

    elements = []

    # Title
    elements.append(Paragraph("Smart AI Surveillance System", title_style))
    elements.append(Paragraph("Incident Detection Report", heading_style))
    elements.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1a1a2e')))
    elements.append(Spacer(1, 0.2 * inch))

    # Report info
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elements.append(Paragraph(f"Generated: {timestamp_str}", normal_style))
    elements.append(Paragraph(f"Developer: Muhammad Umar Farooq Khan", normal_style))
    elements.append(Paragraph(f"Institution: Superior University Lahore", normal_style))
    elements.append(Spacer(1, 0.2 * inch))

    # Statistics section
    elements.append(Paragraph("System Statistics", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 0.1 * inch))

    stats = get_stats()

    stats_data = [
        ["Metric", "Value"],
        ["Total Detections", str(stats['total_detections'])],
        ["Total Alerts", str(stats['total_alerts'])],
        ["Total Face Logs", str(stats['total_face_logs'])],
    ]

    # Add detections by type
    for threat, count in stats.get('detections_by_type', {}).items():
        stats_data.append([f"{threat.upper()} Detections", str(count)])

    stats_table = Table(stats_data, colWidths=[3 * inch, 3 * inch])
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a1a2e')),
        ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
        ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, 0), 12),
        ('ALIGN',      (0, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')]),
        ('GRID',       (0, 0), (-1, -1), 0.5, colors.grey),
        ('FONTSIZE',   (0, 1), (-1, -1), 10),
        ('TOPPADDING',    (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))

    elements.append(stats_table)
    elements.append(Spacer(1, 0.3 * inch))

    # Detections section
    elements.append(Paragraph("Detection Log", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 0.1 * inch))

    detections = get_recent_detections(limit=limit, threat_type=threat_type)

    if detections:
        det_data = [["ID", "Threat Type", "Confidence", "Timestamp", "Camera"]]

        for det in detections:
            det_data.append([
                str(det.get('id', '')),
                det.get('threat_type', '').upper(),
                f"{float(det.get('confidence', 0)):.2f}",
                det.get('timestamp', ''),
                str(det.get('camera_id', 0))
            ])

        det_table = Table(
            det_data,
            colWidths=[0.5*inch, 1.5*inch, 1.2*inch, 2.5*inch, 0.8*inch]
        )
        det_table.setStyle(TableStyle([
            ('BACKGROUND',    (0, 0), (-1, 0), colors.HexColor('#16213e')),
            ('TEXTCOLOR',     (0, 0), (-1, 0), colors.white),
            ('FONTNAME',      (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE',      (0, 0), (-1, 0), 10),
            ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
            ('ROWBACKGROUNDS',(0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
            ('GRID',          (0, 0), (-1, -1), 0.5, colors.grey),
            ('FONTSIZE',      (0, 1), (-1, -1), 9),
            ('TOPPADDING',    (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))

        elements.append(det_table)
    else:
        elements.append(Paragraph("No detections found.", normal_style))

    elements.append(Spacer(1, 0.3 * inch))

    # Alerts section
    elements.append(Paragraph("Alert Log", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 0.1 * inch))

    alerts = get_alerts(limit=50)

    if alerts:
        alert_data = [["ID", "Threat Type", "Severity", "Message", "Timestamp"]]

        for alert in alerts:
            alert_data.append([
                str(alert.get('id', '')),
                alert.get('threat_type', '').upper(),
                alert.get('severity', '').upper(),
                alert.get('message', ''),
                alert.get('timestamp', '')
            ])

        alert_table = Table(
            alert_data,
            colWidths=[0.5*inch, 1.2*inch, 1.0*inch, 2.3*inch, 1.5*inch]
        )
        alert_table.setStyle(TableStyle([
            ('BACKGROUND',    (0, 0), (-1, 0), colors.HexColor('#c0392b')),
            ('TEXTCOLOR',     (0, 0), (-1, 0), colors.white),
            ('FONTNAME',      (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE',      (0, 0), (-1, 0), 10),
            ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
            ('ROWBACKGROUNDS',(0, 1), (-1, -1), [colors.white, colors.HexColor('#fdf0f0')]),
            ('GRID',          (0, 0), (-1, -1), 0.5, colors.grey),
            ('FONTSIZE',      (0, 1), (-1, -1), 9),
            ('TOPPADDING',    (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))

        elements.append(alert_table)
    else:
        elements.append(Paragraph("No alerts found.", normal_style))

    elements.append(Spacer(1, 0.3 * inch))

    # Footer
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#1a1a2e')))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph(
        "Smart AI Surveillance & Threat Detection System | Muhammad Umar Farooq Khan | Superior University Lahore | 2026",
        normal_style
    ))

    # Build PDF
    doc.build(elements)
    print(f"[REPORT] PDF report generated: {output_path}")
    return output_path

if __name__ == "__main__":
    path = generate_report()
    print(f"[REPORT] Report saved at: {path}")