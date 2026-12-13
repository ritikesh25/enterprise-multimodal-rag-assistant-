"""Generate a small, deterministic enterprise corpus with known facts, so retrieval can be scored exactly.

Three PDFs mixing prose, ruled tables and a bar chart image, plus two distractor PDFs that are semantically
near-identical but factually different (last year's report; a draft policy with look-alike control IDs).
Dense embeddings struggle to tell them apart, which is exactly where BM25 and the reranker earn their place.
"""
import io
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw


def _table(page, x0, y0, rows, col_w=150, row_h=20):
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = fitz.Rect(x0 + c * col_w, y0 + r * row_h, x0 + (c + 1) * col_w, y0 + (r + 1) * row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y1 - 6), cell, fontsize=9)


def _text(page, y, paragraphs, width=470):
    for p in paragraphs:
        rect = fitz.Rect(72, y, 72 + width, y + 200)
        page.insert_textbox(rect, p, fontsize=10)
        y += 14 * (len(p) // 80 + 2)
    return y


def _bar_chart() -> bytes:
    img = Image.new("RGB", (480, 300), "white")
    d = ImageDraw.Draw(img)
    d.text((140, 10), "Customer churn rate by region (2025)", fill="black")
    regions, values = ["North America", "Europe", "APAC", "LATAM"], [4.2, 5.1, 7.8, 6.3]
    for i, (r, v) in enumerate(zip(regions, values)):
        x = 50 + i * 110
        top = 260 - int(v * 25)
        d.rectangle([x, top, x + 60, 260], fill=(40, 110, 200))
        d.text((x + 10, top - 14), f"{v}%", fill="black")
        d.text((x - 5, 268), r, fill="black")
    d.line([40, 260, 470, 260], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_corpus(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []

    doc = fitz.open()
    p1 = doc.new_page()
    _text(p1, 60, [
        "Acme Corp Annual Report 2025. Total revenue reached $48.6 million, up 18% year over year, "
        "driven by the enterprise analytics product line. Operating margin improved to 21%.",
        "The board approved a new headquarters in Austin, Texas, scheduled to open in March 2026.",
    ])
    _table(p1, 72, 220, [["Quarter", "Revenue ($M)"], ["Q1 2025", "10.4"], ["Q2 2025", "11.7"],
                         ["Q3 2025", "12.9"], ["Q4 2025", "13.6"]])
    p2 = doc.new_page()
    _text(p2, 60, ["Customer retention. The chart below shows churn by region; APAC churn remains the highest "
                   "and is the focus of the 2026 retention program."])
    p2.insert_image(fitz.Rect(72, 130, 552, 430), stream=_bar_chart())
    paths.append(out / "acme_annual_report_2025.pdf")
    doc.save(str(paths[-1]))

    doc = fitz.open()
    p1 = doc.new_page()
    _text(p1, 60, [
        "IT Security Policy. Control SEC-4471: multi-factor authentication is mandatory for all remote access, "
        "including VPN and SaaS administration consoles.",
        "Control SEC-2208: passwords must be at least 14 characters and are rotated every 90 days for "
        "privileged accounts.",
        "Security incidents must be reported to the SOC within 24 hours of discovery via the incident portal.",
    ])
    p2 = doc.new_page()
    _text(p2, 60, ["Data retention schedule. Records are kept for the periods below unless legal hold applies."])
    _table(p2, 72, 110, [["Record type", "Retention"], ["Financial records", "7 years"],
                         ["Email", "3 years"], ["Access logs", "1 year"]])
    paths.append(out / "it_security_policy.pdf")
    doc.save(str(paths[-1]))

    doc = fitz.open()
    p1 = doc.new_page()
    _text(p1, 60, [
        "Employee Handbook. Full-time employees receive 24 days of paid time off per year, accrued monthly.",
        "Parental leave is 16 weeks fully paid for all parents, available within the first year after birth or adoption.",
        "Hybrid work: employees work from the office at least two days per week; core hours are 10am to 3pm local time.",
    ])
    paths.append(out / "hr_handbook.pdf")
    doc.save(str(paths[-1]))

    # --- distractors: never labelled relevant in the golden set ---
    doc = fitz.open()
    p1 = doc.new_page()
    _text(p1, 60, [
        "Acme Corp Annual Report 2024. Total revenue reached $41.2 million, up 9% year over year. "
        "Operating margin was 17%. The company continued to operate from its Denver headquarters.",
    ])
    _table(p1, 72, 160, [["Quarter", "Revenue ($M)"], ["Q1 2024", "9.6"], ["Q2 2024", "10.1"],
                         ["Q3 2024", "10.8"], ["Q4 2024", "10.7"]])
    paths.append(out / "acme_annual_report_2024.pdf")
    doc.save(str(paths[-1]))

    doc = fitz.open()
    p1 = doc.new_page()
    _text(p1, 60, [
        "DRAFT IT Security Standard (superseded). Control SEC-4417: remote access requires a corporate device "
        "and a hardware token for VPN connections.",
        "Control SEC-2280: passwords must be at least 12 characters and are rotated every 180 days.",
        "Security incidents should be reported to the help desk within 72 hours.",
    ])
    paths.append(out / "it_security_standard_draft.pdf")
    doc.save(str(paths[-1]))
    return paths
