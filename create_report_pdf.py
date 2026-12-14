
from pathlib import Path
import re
import html

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "docs" / "Colon_Cancer_CT_Research_Report.md"
OUTPUT_FILE = PROJECT_DIR / "docs" / "Colon_Cancer_CT_Research_Report.pdf"

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ReportTitle",
    parent=styles["Title"],
    fontSize=19,
    leading=25,
    alignment=TA_CENTER,
    spaceAfter=24
))

styles.add(ParagraphStyle(
    name="SectionHeading",
    parent=styles["Heading2"],
    fontSize=13,
    leading=17,
    spaceBefore=14,
    spaceAfter=8
))

styles.add(ParagraphStyle(
    name="BodyTextCustom",
    parent=styles["BodyText"],
    fontSize=9,
    leading=14,
    spaceAfter=7
))

def format_inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.*?)`", r"<font name='Courier'>\1</font>", text)
    return text

def draw_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawString(0.65 * inch, 0.4 * inch,
                      "Colon Cancer CT Research Project")
    canvas.drawRightString(7.85 * inch, 0.4 * inch,
                           f"Page {doc.page}")
    canvas.restoreState()

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Report not found: {INPUT_FILE}")

lines = INPUT_FILE.read_text(encoding="utf-8").splitlines()

story = []
i = 0
first_heading = True

while i < len(lines):
    line = lines[i].strip()

    if not line:
        i += 1
        continue

    # Markdown tables
    if line.startswith("|"):
        table_lines = []

        while i < len(lines) and lines[i].strip().startswith("|"):
            row = lines[i].strip().strip("|")
            cells = [cell.strip() for cell in row.split("|")]

            # Skip Markdown separator rows
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                table_lines.append(cells)

            i += 1

        if table_lines:
            column_count = max(len(row) for row in table_lines)
            table_data = []

            for row in table_lines:
                row += [""] * (column_count - len(row))
                table_data.append([
                    Paragraph(format_inline(cell), styles["BodyTextCustom"])
                    for cell in row
                ])

            available_width = 7.2 * inch
            col_width = available_width / column_count

            table = Table(
                table_data,
                colWidths=[col_width] * column_count,
                repeatRows=1
            )

            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))

            story.append(table)
            story.append(Spacer(1, 10))

        continue

    # Main title
    if line.startswith("# "):
        title = line[2:].strip()
        story.append(Paragraph(
            format_inline(title),
            styles["ReportTitle"]
        ))
        first_heading = False

    # Section headings
    elif line.startswith("## "):
        heading = line[3:].strip()
        story.append(Paragraph(
            format_inline(heading),
            styles["SectionHeading"]
        ))

    # Bullet points
    elif line.startswith("- "):
        story.append(Paragraph(
            "&#8226; " + format_inline(line[2:]),
            styles["BodyTextCustom"]
        ))

    # Numbered points
    elif re.match(r"^\d+\.\s", line):
        story.append(Paragraph(
            format_inline(line),
            styles["BodyTextCustom"]
        ))

    # Normal paragraph
    else:
        story.append(Paragraph(
            format_inline(line),
            styles["BodyTextCustom"]
        ))

    i += 1

doc = SimpleDocTemplate(
    str(OUTPUT_FILE),
    pagesize=A4,
    rightMargin=0.65 * inch,
    leftMargin=0.65 * inch,
    topMargin=0.65 * inch,
    bottomMargin=0.65 * inch
)

doc.build(story, onFirstPage=draw_page, onLaterPages=draw_page)

print("PDF REPORT CREATED SUCCESSFULLY")
print("Saved at:", OUTPUT_FILE)
print("File size:", OUTPUT_FILE.stat().st_size, "bytes")
