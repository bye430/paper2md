"""栅格图文字 OCR（PyMuPDF + pdf_renderer 文本规范化）。

不经过 PDF 渲染管线：整图仅 **打开一次** ``fitz`` 文档，各版面块在页面坐标系下 ``get_pixmap(clip=…)`` 裁切后
再对小图做 OCR，避免每块重复 ``PIL→PNG→fitz.open`` 解码整图。

需系统 Tesseract（及带 OCR 的 PyMuPDF 构建）。"""
from __future__ import annotations

import io
import os
import sys
from contextlib import contextmanager

from PIL import Image

# Leptonica/Tesseract refuse / warn below this; also skip useless gutter slivers.
_MIN_OCR_PX = 3
_MIN_USEFUL_W = 8
_MIN_USEFUL_H = 8


@contextmanager
def _suppress_tesseract_noise():
    """Drop leptonica ``Image too small to scale!!`` spam from fd 2."""
    try:
        stderr_fd = sys.stderr.fileno()
    except Exception:
        yield
        return
    devnull = None
    saved = None
    try:
        saved = os.dup(stderr_fd)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stderr_fd)
        yield
    except Exception:
        yield
    finally:
        if saved is not None:
            try:
                os.dup2(saved, stderr_fd)
            except Exception:
                pass
            os.close(saved)
        if devnull is not None:
            os.close(devnull)


def ocr_pil_image(pil: Image.Image, dpi: int = 220) -> str:
    """对单张 RGB 图做整图 OCR（独立打开文档；适合 CLI 单图或小块）。"""
    pil = pil.convert("RGB")
    w, h = pil.size
    if w < 48 or h < 24:
        pil = pil.resize((max(80, w * 3), max(40, h * 3)), Image.Resampling.LANCZOS)
    with RasterPageOcr(pil, dpi=dpi) as sess:
        return sess.ocr_full_page()


class RasterPageOcr:
    """同一张栅格图只解码一次 PyMuPDF，按 PIL 像素坐标块做区域 OCR。"""

    def __init__(self, pil: Image.Image, dpi: int = 220):
        import fitz

        from pdf_renderer import normalize_flow_text

        self._normalize = normalize_flow_text
        self.dpi = dpi
        self._pil = pil.convert("RGB")
        self._pw, self._ph = self._pil.size
        buf = io.BytesIO()
        self._pil.save(buf, format="PNG", optimize=True)
        self._doc = fitz.open(stream=buf.getvalue(), filetype="png")
        self._page = self._doc[0]
        self._page_rect = self._page.rect

    def close(self) -> None:
        if self._doc is not None:
            self._doc.close()
            self._doc = None
            self._page = None

    def __enter__(self) -> RasterPageOcr:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def ocr_full_page(self) -> str:
        """整页 OCR（单页栅格图）。"""
        page = self._page
        with _suppress_tesseract_noise():
            tp = page.get_textpage_ocr(dpi=self.dpi, full=True)
            t = page.get_text(textpage=tp) or ""
        return self._normalize(t)

    def ocr_pil_bbox(self, x0: int, y0: int, x1: int, y1: int) -> str:
        """版面块 bbox 使用 **PIL 图像像素坐标**（与 DocLayout 输出一致）。"""
        import fitz

        if self._page is None:
            return ""

        if x1 - x0 < _MIN_USEFUL_W or y1 - y0 < _MIN_USEFUL_H:
            return ""

        W, H = self._pw, self._ph
        pr = self._page_rect
        # fitz 打开 PNG 后 page 尺寸可能与 PIL 不完全一致，按比例映射裁切框
        clip = fitz.Rect(
            x0 * pr.width / W,
            y0 * pr.height / H,
            x1 * pr.width / W,
            y1 * pr.height / H,
        )
        clip = clip & pr
        if clip.is_empty or clip.width < 1 or clip.height < 1:
            return ""

        z = self.dpi / 72.0
        mat = fitz.Matrix(z, z)
        pix = self._page.get_pixmap(matrix=mat, clip=clip, alpha=False)
        if pix.width < _MIN_OCR_PX or pix.height < _MIN_OCR_PX:
            return ""
        # Upscale razor-thin crops so leptonica's min-width (3) is satisfied.
        if pix.width < _MIN_USEFUL_W or pix.height < _MIN_USEFUL_H:
            scale = max(
                _MIN_USEFUL_W / max(1, pix.width),
                _MIN_USEFUL_H / max(1, pix.height),
                2.0,
            )
            pix = fitz.Pixmap(
                pix,
                max(_MIN_USEFUL_W, int(round(pix.width * scale))),
                max(_MIN_USEFUL_H, int(round(pix.height * scale))),
            )

        sub = fitz.open()
        try:
            # Page size == pixmap pixels; OCR at 72dpi avoids a second upsample
            # that amplifies 1–2px noise into ``Image too small to scale!!``.
            p2 = sub.new_page(width=pix.width, height=pix.height)
            p2.insert_image(p2.rect, pixmap=pix)
            with _suppress_tesseract_noise():
                tp2 = p2.get_textpage_ocr(dpi=72, full=True)
                t = p2.get_text(textpage=tp2) or ""
            return self._normalize(t)
        finally:
            sub.close()
