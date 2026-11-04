"""PDF page rendering and text/image extraction using PyMuPDF.

PDF pages are rasterized from the vector source at a high DPI (default 800),
matching TransRay/Evince ``pdf-page`` — sharp glyphs for layout / OCR / formulas.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import fitz
from PIL import Image

# Same caps as Evince / TransRay pdf-page (TRANSRAY_PDF_DPI).
DEFAULT_PDF_RENDER_DPI = 800
MIN_PDF_RENDER_DPI = 96
MAX_PDF_RENDER_DPI = 1200


def resolve_pdf_render_dpi(explicit: int | None = None) -> int:
    """Resolve PDF raster DPI: explicit → ``INK2MD_PDF_DPI`` / ``TRANSRAY_PDF_DPI`` → 800."""
    if explicit is not None:
        return max(MIN_PDF_RENDER_DPI, min(int(explicit), MAX_PDF_RENDER_DPI))
    for key in ("INK2MD_PDF_DPI", "TRANSRAY_PDF_DPI"):
        raw = (os.environ.get(key) or "").strip()
        if not raw:
            continue
        try:
            return max(MIN_PDF_RENDER_DPI, min(int(raw), MAX_PDF_RENDER_DPI))
        except ValueError:
            pass
    return DEFAULT_PDF_RENDER_DPI


@dataclass
class PDFPage:
    """Rendered PDF page with metadata."""
    image: Image.Image
    page_num: int
    width: float
    height: float
    dpi: int


def normalize_flow_text(text: str) -> str:
    """Turn PDF line breaks into flowing paragraphs.

    - Paragraph breaks (blank lines) are preserved as ``\\n\\n``.
    - Single newlines inside a paragraph become spaces.
    - End-of-line hyphenation (``word-\\nnext``) is merged without the hyphen.
    """
    if not text or not text.strip():
        return text.strip() if text else ""

    paras = re.split(r"\n\s*\n+", text.strip())
    out_paras: list[str] = []
    for para in paras:
        joined = _join_wrapped_lines_in_paragraph(para)
        if joined:
            out_paras.append(joined)
    return "\n\n".join(out_paras)


def _join_wrapped_lines_in_paragraph(para: str) -> str:
    lines = [ln.strip() for ln in para.split("\n")]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""
    out = lines[0]
    for ln in lines[1:]:
        if out.rstrip().endswith("-"):
            out = out.rstrip()[:-1].rstrip() + ln
        else:
            out = out + " " + ln
    return re.sub(r" +", " ", out).strip()


class PDFRenderer:
    """Render PDF pages to images and extract embedded content."""

    def __init__(self, dpi: int | None = None):
        self.dpi = resolve_pdf_render_dpi(dpi)

    def open(self, pdf_path: str | Path) -> fitz.Document:
        return fitz.open(str(pdf_path))

    def render_page(self, page: fitz.Page, page_num: int = 0) -> PDFPage:
        """High-DPI vector rasterization of one PDF page (then layout/OCR/formula)."""
        zoom = self.dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return PDFPage(
            image=img,
            page_num=page_num,
            width=pix.width,
            height=pix.height,
            dpi=self.dpi,
        )

    def extract_text_in_bbox(
        self, page: fitz.Page, bbox: tuple[float, float, float, float]
    ) -> str:
        """Extract text from a specific region of a PDF page.

        bbox is in rendered image coordinates (at self.dpi).
        We convert back to PDF coordinates (72 dpi).
        """
        scale = 72.0 / self.dpi
        pdf_rect = fitz.Rect(
            bbox[0] * scale,
            bbox[1] * scale,
            bbox[2] * scale,
            bbox[3] * scale,
        )
        return page.get_text("text", clip=pdf_rect).strip()

    def extract_image_in_bbox(
        self, page_image: Image.Image, bbox: tuple[float, float, float, float]
    ) -> Image.Image:
        """Crop a region from the rendered page image."""
        x0, y0, x1, y1 = [int(v) for v in bbox]
        return page_image.crop((x0, y0, x1, y1))

    def extract_table_text(
        self, page: fitz.Page, bbox: tuple[float, float, float, float]
    ) -> str:
        """Extract table content as text from a region.

        Uses PyMuPDF's built-in table finder when available,
        falls back to raw text extraction.
        """
        scale = 72.0 / self.dpi
        pdf_rect = fitz.Rect(
            bbox[0] * scale,
            bbox[1] * scale,
            bbox[2] * scale,
            bbox[3] * scale,
        )

        try:
            tabs = page.find_tables(clip=pdf_rect)
            if tabs and tabs.tables:
                table = tabs.tables[0]
                return self._table_to_markdown(table)
        except Exception:
            pass

        return page.get_text("text", clip=pdf_rect).strip()

    @staticmethod
    def _table_to_markdown(table) -> str:
        """Convert a PyMuPDF table to Markdown format."""
        data = table.extract()
        if not data:
            return ""

        def clean_cell(cell):
            if cell is None:
                return ""
            return str(cell).replace("\n", " ").strip()

        lines = []
        header = [clean_cell(c) for c in data[0]]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")

        for row in data[1:]:
            cells = [clean_cell(c) for c in row]
            while len(cells) < len(header):
                cells.append("")
            lines.append("| " + " | ".join(cells[:len(header)]) + " |")

        return "\n".join(lines)
