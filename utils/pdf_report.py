"""
utils/pdf_report.py
--------------------
Generates a simple, clean PDF report for a single churn prediction result,
using reportlab (pure-Python, no external binary dependencies).
"""

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_prediction_pdf(record: dict, result: dict) -> bytes:
    """
    Build a PDF report summarizing one prediction and return the raw bytes.

    Args:
        record: The raw customer input fields.
        result: The output of predict.predict_single().

    Returns:
        Bytes of the generated PDF file.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Customer Churn Prediction Report", styles["Title"]))
    story.append(
        Paragraph(
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Prediction Summary", styles["Heading2"]))
    summary_data = [
        ["Prediction", result["prediction"]],
        ["Churn Probability", f"{result['probability'] * 100:.2f}%"],
        ["Confidence Score", f"{result['confidence'] * 100:.2f}%"],
        ["Risk Level", result["risk_level"]],
        ["Model Used", result["model_used"]],
    ]
    summary_table = Table(summary_data, colWidths=[6 * cm, 8 * cm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#2c3e50")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Recommendation", styles["Heading2"]))
    story.append(Paragraph(result["recommendation"], styles["Normal"]))
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Customer Input Details", styles["Heading2"]))
    detail_data = [["Field", "Value"]] + [[str(k), str(v)] for k, v in record.items()]
    detail_table = Table(detail_data, colWidths=[6 * cm, 8 * cm])
    detail_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ]
        )
    )
    story.append(detail_table)

    if result.get("top_features"):
        story.append(Spacer(1, 0.5 * cm))
        story.append(Paragraph("Top Contributing Features", styles["Heading2"]))
        feat_data = [["Feature", "Importance"]] + [
            [f["feature"], f["importance"]] for f in result["top_features"]
        ]
        feat_table = Table(feat_data, colWidths=[6 * cm, 8 * cm])
        feat_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16a085")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        story.append(feat_table)

    doc.build(story)
    return buffer.getvalue()
