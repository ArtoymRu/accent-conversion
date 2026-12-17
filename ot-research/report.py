"""Lay out OT_REPORT.md with vector figures. One research question per page."""

import io
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib as mpl
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path("results")
W, H = 612, 828
M = 42
L = W - 2 * M
INK = "#142e46"
ACC = "#007968"
SLATE = "#50677b"
for face, suffix in [("Sans", ""), ("Bold", "-Bold")]:
    pdfmetrics.registerFont(
        TTFont(
            face, str(Path(mpl.get_data_path()) / f"fonts/ttf/DejaVuSans{suffix}.ttf")
        )
    )
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Bold")


def block(s, font="Sans", size=10):
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", escape(s))
    sty = ParagraphStyle(
        "body",
        fontName=font,
        fontSize=size,
        leading=size * 1.42,
        textColor=HexColor(INK),
    )
    return Paragraph(s, sty)


def table(s):
    rows = [
        [v.strip() for v in line.strip("|").split("|")]
        for i, line in enumerate(s.splitlines())
        if i != 1
    ]
    t = Table(rows, colWidths=[102, 48, 77, 62, 75, 72, 92], rowHeights=19)
    t.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Sans", 8.6),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [HexColor("#edf4f6"), HexColor("#f9fbfc")],
                ),
                ("BACKGROUND", (0, 0), (-1, 0), HexColor(INK)),
                ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#ffffff")),
                ("FONTNAME", (0, 0), (-1, 0), "Bold"),
            ]
        )
    )
    return t


def page(src, i, body):
    title, *lines = src.split("\n\n")
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(W, H), invariant=1)
    c.setFillColor(HexColor(ACC))
    c.setFont("Bold", 8.5)
    c.drawString(M, H - 33, "ACCENT CONVERSION     /     LATENT STUDY")
    c.drawRightString(W - M, H - 33, "L2-ARCTIC     ·     HuBERT 6")
    c.setStrokeColor(HexColor("#cedeeb"))
    for h in [H - 44, 41]:
        c.line(M, h, W - M, h)
    c.setFillColor(HexColor(SLATE))
    c.setFont("Sans", 8)
    c.drawString(
        M,
        25,
        "Optimal transport for continuous accent conversion     /     Research pilot",
    )
    c.drawRightString(W - M, 25, f"{i:02d}   /   09")
    title = title.lstrip("# ")
    heading = block(
        title, "Bold", min(21, 20 * L / pdfmetrics.stringWidth(title, "Bold", 20))
    )
    h = H - 57 - heading.wrap(L, H)[1]
    heading.drawOn(c, M, h)
    h -= 13
    fig = None
    for s in lines:
        if s.startswith("!["):
            p = ROOT / re.search(r"\((.*)\)", s)[1]
            img = PdfReader(p.with_suffix(".pdf")).pages[0]
            sc = L / float(img.mediabox.width)
            h -= float(img.mediabox.height) * sc + 3
            fig = img, Transformation().scale(sc).translate(M, h)
            h -= 14
            continue
        if s.startswith("|"):
            obj = table(s)
        elif s.startswith("###"):
            obj = block(s[4:], "Bold", body + 1.3)
        else:
            obj = block(s, size=body)
        h -= obj.wrap(L, H)[1]
        obj.drawOn(c, M, h)
        h -= 10
    c.save()
    result = PdfReader(io.BytesIO(buf.getvalue())).pages[0]
    if fig:
        result.merge_transformed_page(*fig)
    return result, h, title


def main():
    w = PdfWriter()
    text = (ROOT / "OT_REPORT.md").read_text().strip()
    for i, part in enumerate(text.split("\n\n## "), 1):
        for font in [10.8, 10.5, 10.25, 10, 9.75, 9.5, 9.25, 9, 8.75]:
            pg, h, title = page(part, i, font)
            if h > 45:
                break
        assert h > 45, (i, h)
        print(i, font, round(h), title)
        w.add_page(pg)
        w.add_outline_item(title, i - 1)
    w.add_metadata(
        {
            "/Title": text.splitlines()[0][2:],
            "/Subject": "Latent-space pilot on pooled HuBERT representations",
        }
    )
    w.write(ROOT / "OT_REPORT.pdf")
    reader = PdfReader(ROOT / "OT_REPORT.pdf")
    assert len(reader.pages) == 9 and all(
        len(pg.extract_text()) > 700 for pg in reader.pages
    )


if __name__ == "__main__":
    main()
