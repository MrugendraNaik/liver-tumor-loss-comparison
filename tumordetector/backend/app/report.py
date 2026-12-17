"""Printable PDF report for a completed study."""

from __future__ import annotations

import io
from datetime import datetime, timezone

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as PdfImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from . import config, rendering

INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#64748b")
RULE = colors.HexColor("#cbd5e1")

SEVERITY_COLORS = {
    "none": "#059669",
    "low": "#0891b2",
    "moderate": "#d97706",
    "high": "#dc2626",
}

DISCLAIMER = (
    "This report was produced by an automated deep-learning segmentation model "
    "(5-fold cross-validated 3D U-Net) as a research and decision-support aid. "
    "It is <b>not a diagnosis</b> and has not been cleared by any regulatory body "
    "for clinical use. All measurements are derived from an algorithmic "
    "segmentation and must be independently verified by a qualified radiologist "
    "before informing any clinical decision."
)


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontSize=17, textColor=INK, spaceAfter=2, alignment=0
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["Normal"], fontSize=9, textColor=MUTED, spaceAfter=10
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontSize=11.5, textColor=INK, spaceBefore=12, spaceAfter=5
        ),
        "body": ParagraphStyle("body", parent=base["Normal"], fontSize=9, textColor=INK, leading=13),
        "small": ParagraphStyle(
            "small", parent=base["Normal"], fontSize=7.5, textColor=MUTED, leading=10
        ),
        "caption": ParagraphStyle(
            "caption", parent=base["Normal"], fontSize=7.5, textColor=MUTED, alignment=TA_CENTER
        ),
    }


def _kv_table(rows: list[tuple[str, object]], widths: tuple[float, float]) -> Table:
    table = Table([[key, value] for key, value in rows], colWidths=list(widths))
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
                ("TEXTCOLOR", (1, 0), (1, -1), INK),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -2), 0.25, RULE),
            ]
        )
    )
    return table


def _metric_row(items: list[tuple[str, str, str]], width: float, styles: dict) -> Table:
    """A row of headline numbers: (value, unit, label) per cell."""
    values = [
        Paragraph(
            f"<font size=15><b>{value}</b></font> <font size=8>{unit}</font>", styles["body"]
        )
        for value, unit, _ in items
    ]
    labels = [
        Paragraph(f"<font size=7.5 color='#64748b'>{label.upper()}</font>", styles["body"])
        for _, _, label in items
    ]
    table = Table([values, labels], colWidths=[width / len(items)] * len(items))
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.5, RULE),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("BOX", (0, 0), (-1, -1), 0.5, RULE),
            ]
        )
    )
    return table


def _key_slices(findings: dict, prediction: np.ndarray) -> list[int]:
    """Pick up to three informative axial slices to illustrate the report."""
    lesions = findings.get("lesions") or []
    if lesions:
        chosen = [lesion["largest_slice"] for lesion in lesions[:3]]
    else:
        liver_slices = findings.get("liver_slice_indices") or []
        if not liver_slices:
            return [prediction.shape[2] // 2]
        chosen = [
            liver_slices[len(liver_slices) // 4],
            liver_slices[len(liver_slices) // 2],
            liver_slices[3 * len(liver_slices) // 4],
        ]
    return sorted(dict.fromkeys(int(index) for index in chosen))


def build_report(study: dict, volume: np.ndarray, prediction: np.ndarray) -> bytes:
    styles = _styles()
    findings = study.get("findings") or {}
    model_info = study.get("model_info") or {}

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"Liver Tumour Analysis - {study.get('study_id', '')}",
        author="TumorDetector",
    )
    content_width = doc.width
    story: list = []

    generated = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    story.append(Paragraph("Liver &amp; Tumour Segmentation Report", styles["title"]))
    story.append(
        Paragraph(
            f"AI-assisted analysis &middot; Study {study.get('study_id', '-')} "
            f"&middot; Generated {generated}",
            styles["subtitle"],
        )
    )

    banner = Table(
        [[Paragraph("<b>RESEARCH / DECISION SUPPORT ONLY &mdash; NOT A DIAGNOSIS</b>", styles["small"])]],
        colWidths=[content_width],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3c7")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#f59e0b")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([banner, Spacer(1, 10)])

    # -- patient / acquisition ---------------------------------------------
    half = content_width / 2 - 4 * mm
    patient_rows = [
        ("Patient name", study.get("patient_name") or "-"),
        ("Patient ID", study.get("patient_id") or "-"),
        ("Sex / Age", f"{study.get('patient_sex') or '-'} / {study.get('patient_age') or '-'}"),
        ("Accession", study.get("accession") or "-"),
        ("Referred by", study.get("referring_physician") or "-"),
    ]
    shape = study.get("shape") or []
    spacing = study.get("spacing_mm") or []
    acquisition_rows = [
        ("Submitted", (study.get("created_at") or "-").replace("T", " ")),
        ("Source file", study.get("source_filename") or "-"),
        ("Volume", " x ".join(str(v) for v in shape) if shape else "-"),
        ("Voxel spacing", (" x ".join(f"{s:.2f}" for s in spacing) + " mm") if spacing else "-"),
        ("Description", study.get("study_description") or "-"),
    ]
    columns = Table(
        [
            [
                _kv_table(patient_rows, (28 * mm, half - 28 * mm)),
                _kv_table(acquisition_rows, (28 * mm, half - 28 * mm)),
            ]
        ],
        colWidths=[half + 4 * mm, half],
    )
    columns.setStyle(
        TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (0, 0), 0)])
    )
    story.append(Paragraph("Patient &amp; acquisition", styles["h2"]))
    story.append(columns)

    # -- headline findings --------------------------------------------------
    story.append(Paragraph("Quantitative findings", styles["h2"]))
    severity = findings.get("severity", "none")
    severity_color = SEVERITY_COLORS.get(severity, "#64748b")
    detected = findings.get("tumor_detected")
    verdict = Table(
        [
            [
                Paragraph(
                    f"<font color='{severity_color}' size=11><b>"
                    f"{'TUMOUR DETECTED' if detected else 'NO TUMOUR DETECTED'}"
                    f"</b></font>  <font size=8 color='#64748b'>burden band: {severity}</font>",
                    styles["body"],
                )
            ],
            [
                Paragraph(
                    f"<font size=8 color='#475569'>{findings.get('severity_rationale', '')}</font>",
                    styles["body"],
                )
            ],
        ],
        colWidths=[content_width],
    )
    verdict.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([verdict, Spacer(1, 4)])

    story.append(
        _metric_row(
            [
                (f"{findings.get('total_liver_ml', 0):,.0f}", "mL", "Total liver volume"),
                (f"{findings.get('tumor_volume_ml', 0):,.2f}", "mL", "Tumour volume"),
                (f"{findings.get('tumor_burden_pct', 0):.2f}", "%", "Tumour burden"),
                (f"{findings.get('lesion_count', 0)}", "", "Lesions"),
            ],
            content_width,
            styles,
        )
    )

    # -- lesion table -------------------------------------------------------
    lesions = findings.get("lesions") or []
    if lesions:
        story.append(Paragraph("Lesion inventory", styles["h2"]))
        header = ["#", "Volume (mL)", "Long axis (mm)", "Short axis (mm)", "Axial slices", "Approx. location"]
        rows = [header] + [
            [
                str(lesion["id"]),
                f"{lesion['volume_ml']:.2f}",
                f"{lesion['long_axis_mm']:.1f}",
                f"{lesion['short_axis_mm']:.1f}",
                f"{lesion['slice_range'][0]}-{lesion['slice_range'][1]}",
                lesion["location"],
            ]
            for lesion in lesions[:20]
        ]
        table = Table(
            rows,
            colWidths=[10 * mm, 24 * mm, 26 * mm, 27 * mm, 24 * mm, content_width - 111 * mm],
        )
        table.setStyle(
            TableStyle(
                [
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), INK),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.25, RULE),
                    ("ALIGN", (1, 0), (4, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fafafa")]),
                ]
            )
        )
        story.append(table)
        if len(lesions) > 20:
            story.append(
                Paragraph(f"{len(lesions) - 20} further lesions omitted from this table.", styles["small"])
            )

    # -- imaging ------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Key axial slices", styles["h2"]))
    story.append(
        Paragraph(
            "<font color='#0284c7'>&#9632;</font> liver &nbsp;&nbsp; "
            "<font color='#e11d48'>&#9632;</font> tumour &nbsp;&nbsp; "
            f"Window: abdomen (C {config.WINDOW_PRESETS['abdomen']['center']} / "
            f"W {config.WINDOW_PRESETS['abdomen']['width']} HU). Radiological orientation.",
            styles["small"],
        )
    )
    story.append(Spacer(1, 5))

    preset = config.WINDOW_PRESETS["abdomen"]
    figures: list = []
    for index in _key_slices(findings, prediction):
        picture = rendering.composite_slice(
            volume, prediction, index, preset["center"], preset["width"], opacity=0.45, max_size=700
        )
        stream = io.BytesIO()
        picture.save(stream, format="PNG")
        stream.seek(0)
        cell_width = min(content_width / 2 - 6 * mm, 78 * mm)
        cell_height = cell_width * picture.height / picture.width
        # A plain list of flowables, not KeepTogether: reportlab only resolves
        # KeepTogether at frame level, and inside a table cell it reports a
        # sentinel height that blows up the layout.
        figures.append(
            [
                PdfImage(stream, width=cell_width, height=cell_height),
                Paragraph(f"Axial slice {index}", styles["caption"]),
            ]
        )

    for start in range(0, len(figures), 2):
        pair = list(figures[start : start + 2])
        while len(pair) < 2:
            pair.append(Paragraph("", styles["body"]))
        grid = Table([pair], colWidths=[content_width / 2] * 2)
        grid.setStyle(
            TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")])
        )
        story.extend([grid, Spacer(1, 8)])

    # -- provenance ---------------------------------------------------------
    story.append(Paragraph("Model &amp; provenance", styles["h2"]))
    agreement = model_info.get("fold_agreement") or {}
    confidence = model_info.get("mean_confidence") or {}

    def _pct(value) -> str:
        return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "-"

    folds_used = model_info.get("folds_used") or []
    provenance_rows = [
        ("Architecture", model_info.get("architecture", "3D U-Net (MONAI)")),
        ("Ensemble", f"{len(folds_used)} folds: " + (", ".join(folds_used) or "-")),
        ("Cross-validation", model_info.get("kfold_summary", "-")),
        (
            "Inter-fold agreement",
            f"liver {_pct(agreement.get('liver'))} &middot; tumour {_pct(agreement.get('tumor'))}",
        ),
        (
            "Mean confidence",
            f"liver {_pct(confidence.get('liver'))} &middot; tumour {_pct(confidence.get('tumor'))}",
        ),
        ("Compute", f"{model_info.get('device_name', '-')} &middot; {model_info.get('duration_s', '-')} s"),
    ]
    story.append(
        _kv_table(
            [(key, Paragraph(str(value), styles["body"])) for key, value in provenance_rows],
            (40 * mm, content_width - 40 * mm),
        )
    )

    warnings = study.get("warnings") or []
    if warnings:
        story.append(Paragraph("Processing notes", styles["h2"]))
        for warning in warnings:
            story.append(Paragraph(f"&bull; {warning}", styles["small"]))

    story.append(Spacer(1, 12))
    story.append(Paragraph(DISCLAIMER, styles["small"]))

    def _footer(canvas, document) -> None:
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, 12 * mm, A4[0] - 18 * mm, 12 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            18 * mm, 8 * mm,
            f"TumorDetector  |  Study {study.get('study_id', '')}  |  Not for diagnostic use",
        )
        canvas.drawRightString(A4[0] - 18 * mm, 8 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
