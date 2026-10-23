"""Patch simple-table regions in existing Markdown using layout + StructTable."""

from __future__ import annotations

import gc
import re
from pathlib import Path

import torch
from PIL import Image
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from .layout_detector import LayoutDetector
from .pdf_renderer import PDFRenderer, resolve_pdf_render_dpi
from .table_recognizer import TableRecognizer

console = Console()

PAGE_SEP = "\n\n---\n\n"
# ink2md simple_tables 输出：非 Markdown 管道的表格包在 ``` 中
SIMPLE_TABLE_FENCE_RE = re.compile(r"```[ \t]*\n([\s\S]*?)```", re.MULTILINE)


def format_table_markdown(text: str) -> str:
    """与 MarkdownAssembler 中 table 块一致。"""
    text = (text or "").strip()
    if not text:
        return ""
    if text.startswith("|"):
        return text
    return f"```\n{text}\n```"


def replace_simple_tables_in_page(page_md: str, replacements: list[str]) -> str:
    """按出现顺序，用 StructTable 结果替换页内 ``` 简单表格块。"""
    if not replacements:
        return page_md

    parts: list[str] = []
    last = 0
    rep_idx = 0
    for m in SIMPLE_TABLE_FENCE_RE.finditer(page_md):
        if rep_idx >= len(replacements):
            break
        parts.append(page_md[last : m.start()])
        new = replacements[rep_idx]
        rep_idx += 1
        if new.strip():
            parts.append(new)
        else:
            parts.append(page_md[m.start() : m.end()])
        last = m.end()
    parts.append(page_md[last:])
    return "".join(parts)


class TableMdPatcher:
    """仅跑版面表格 + StructTable，原位替换已有 MD 中的简单表格。"""

    def __init__(
        self,
        layout_model_path: str = "models/doclayout_yolo/doclayout_yolo_docstructbench_imgsz1024.pt",
        table_model_path: str = "models/struct_table",
        dpi: int | None = None,
        device: str | None = None,
        layout_conf: float = 0.25,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dpi = resolve_pdf_render_dpi(dpi)

        console.print("[bold]Loading layout detector...[/bold]")
        self.layout_detector = LayoutDetector(
            model_path=layout_model_path,
            conf_threshold=layout_conf,
            device=self.device,
        )
        console.print("[bold]Loading StructTable (lazy)...[/bold]")
        table_device = "cpu" if self.device == "cuda" else self.device
        self.table_recognizer = TableRecognizer(
            model_path=table_model_path,
            device=table_device,
            lazy_load=True,
        )
        self.pdf_renderer = PDFRenderer(dpi=self.dpi)
        console.print("[bold]Preloading StructTable...[/bold]")
        self.table_recognizer._load_model()

    def patch_file(
        self,
        pdf_path: str | Path,
        md_path: str | Path,
        page_range: tuple[int, int] | None = None,
    ) -> str:
        pdf_path = Path(pdf_path)
        md_path = Path(md_path)
        original = md_path.read_text(encoding="utf-8")

        doc = self.pdf_renderer.open(pdf_path)
        total_pages = len(doc)
        start, end = 0, total_pages
        if page_range:
            start, end = page_range
            start = max(0, start)
            end = min(total_pages, end)

        page_parts = original.split(PAGE_SEP)
        expected_pages = end - start
        if len(page_parts) != expected_pages:
            console.print(
                f"[yellow]页数不一致: MD 有 {len(page_parts)} 段, "
                f"PDF 页 {start+1}-{end} 共 {expected_pages} 页；按较短长度对齐[/yellow]"
            )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task("StructTable 替换表格...", total=expected_pages)

            for offset, page_idx in enumerate(range(start, end)):
                if offset >= len(page_parts):
                    break
                page = doc[page_idx]
                replacements = self._recognize_page_tables(page, page_idx)
                n_fence = len(SIMPLE_TABLE_FENCE_RE.findall(page_parts[offset]))
                if len(replacements) != n_fence:
                    console.print(
                        f"[yellow]第 {page_idx + 1} 页: 检测到 {len(replacements)} 个表格, "
                        f"MD 中 {n_fence} 处 ``` 块[/yellow]"
                    )
                page_parts[offset] = replace_simple_tables_in_page(
                    page_parts[offset], replacements
                )
                md_path.write_text(PAGE_SEP.join(page_parts), encoding="utf-8")
                console.print(
                    f"  第 {page_idx + 1} 页: 替换 {min(len(replacements), n_fence)} 处表格"
                )
                progress.advance(task)
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                    gc.collect()

        doc.close()
        self.table_recognizer.unload()

        patched = PAGE_SEP.join(page_parts)
        md_path.write_text(patched, encoding="utf-8")
        console.print(f"[green]已更新表格:[/green] {md_path}")
        return patched

    def _recognize_page_tables(self, page, page_idx: int) -> list[str]:
        rendered = self.pdf_renderer.render_page(page, page_idx)
        blocks = self.layout_detector.detect(rendered.image, page_idx)
        table_images: list[Image.Image] = []
        for block in blocks:
            if block.category != "table":
                continue
            cropped = self.pdf_renderer.extract_image_in_bbox(rendered.image, block.bbox)
            table_images.append(cropped.convert("RGB"))

        if not table_images:
            return []

        formatted: list[str] = []
        for i, img in enumerate(table_images, 1):
            console.print(f"    StructTable 表格 {i}/{len(table_images)} (p.{page_idx + 1})")
            formatted.append(format_table_markdown(self.table_recognizer.recognize(img)))
        return formatted
