"""Convert the monochrome Word report into a print-ready HTML for PDF export."""

from __future__ import annotations

import html
import shutil
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
ASSETS = DOCS / "pdf_assets"
SOURCE = DOCS / "Capstone_Report.docx"
OUTPUT = DOCS / "Capstone_Report.html"


def iter_blocks(doc: Document):
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def paragraph_html(paragraph: Paragraph, doc: Document, image_counter: list[int]) -> str:
    pieces: list[str] = []
    for run in paragraph.runs:
        for blip in run._r.xpath(".//a:blip"):
            rel_id = blip.get(qn("r:embed"))
            if not rel_id or rel_id not in doc.part.related_parts:
                continue
            part = doc.part.related_parts[rel_id]
            suffix = ".png" if "png" in part.content_type else ".jpg"
            name = f"figure_{image_counter[0]:02d}{suffix}"
            (ASSETS / name).write_bytes(part.blob)
            pieces.append(
                f'<figure><img src="pdf_assets/{name}" alt="Report figure"></figure>'
            )
            image_counter[0] += 1
        if run.text:
            pieces.append(html.escape(run.text).replace("\n", "<br>"))

    body = "".join(pieces)
    if not body.strip():
        return ""
    style = paragraph.style.name if paragraph.style else "Normal"
    if style == "Title":
        return f'<h1 class="title">{body}</h1>'
    if style.startswith("Heading"):
        level = "".join(ch for ch in style if ch.isdigit()) or "2"
        return f"<h{level}>{body}</h{level}>"
    if style == "List Bullet":
        return f'<p class="bullet">&bull; {body}</p>'
    if body.startswith("Figure "):
        return f'<p class="caption">{body}</p>'
    return f"<p>{body}</p>"


def table_html(table: Table) -> str:
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    if not rows:
        return ""
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in rows[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows[1:]
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build() -> Path:
    if ASSETS.exists():
        shutil.rmtree(ASSETS)
    ASSETS.mkdir(parents=True)

    doc = Document(SOURCE)
    image_counter = [1]
    blocks: list[str] = []
    for block in iter_blocks(doc):
        if isinstance(block, Paragraph):
            rendered = paragraph_html(block, doc, image_counter)
        else:
            rendered = table_html(block)
        if rendered:
            blocks.append(rendered)

    css = """
    @page { size: A4; margin: 18mm; }
    * { box-sizing: border-box; }
    body {
      font-family: Calibri, Arial, sans-serif;
      font-size: 10.5pt;
      line-height: 1.35;
      color: #000000;
      background: #ffffff;
      margin: 0;
    }
    h1, h2, h3, h4 { color: #000000; margin-top: 16pt; margin-bottom: 6pt; }
    h1.title { text-align: center; font-size: 20pt; margin-top: 4pt; }
    h2 { font-size: 14pt; border-bottom: 1px solid #000000; padding-bottom: 2pt; }
    h3 { font-size: 11.5pt; }
    p { margin: 5pt 0; text-align: justify; }
    p.bullet { margin-left: 18pt; text-indent: -12pt; }
    p.caption { text-align: center; font-style: italic; margin-top: 2pt; }
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 8pt 0 12pt 0;
      font-size: 9pt;
      background: #ffffff;
    }
    th, td {
      border: 1px solid #000000;
      padding: 4pt 5pt;
      color: #000000;
      background: #ffffff;
      text-align: left;
      vertical-align: top;
    }
    th { font-weight: bold; }
    figure { margin: 10pt 0 4pt 0; text-align: center; }
    img { max-width: 100%; height: auto; }
    """

    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{css}</style></head><body>{''.join(blocks)}</body></html>"
    )
    OUTPUT.write_text(html_doc, encoding="utf-8")
    print(f"HTML written to {OUTPUT}")
    return OUTPUT


if __name__ == "__main__":
    build()
