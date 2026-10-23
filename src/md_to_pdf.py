"""将 Markdown 转为版式 PDF（供 Evince 等查看翻译结果）。

使用 PyMuPDF ``Story`` 将受限 HTML 排版为多页 A4；不依赖 pandoc。
"""

from __future__ import annotations

import html
import re
from pathlib import Path

_IMG_MD = re.compile(r"^\s*!\[(?P<alt>[^\]]*)\]\((?P<url>[^)]+)\)\s*$")


def _md_to_html_fragment(md: str, *, resource_dir: Path | None = None) -> str:
    """把 Evince 翻译产出的 Markdown 转成简单 HTML（标题、段落、分隔线、注释、插图）。"""
    lines = md.replace("\r\n", "\n").split("\n")
    parts: list[str] = []
    buf: list[str] = []

    def flush_para() -> None:
        nonlocal buf
        if not buf:
            return
        text = " ".join(x.strip() for x in buf if x.strip())
        buf = []
        if not text:
            return
        parts.append(f"<p>{html.escape(text)}</p>")

    for line in lines:
        s = line.rstrip()
        if not s.strip():
            flush_para()
            continue
        if s.strip() == "---":
            flush_para()
            parts.append("<hr/>")
            continue
        img_m = _IMG_MD.match(line)
        if img_m:
            flush_para()
            rel = img_m.group("url").strip()
            uri = ""
            if resource_dir and rel and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", rel):
                try:
                    p = (resource_dir / rel).resolve()
                    if p.is_file():
                        uri = p.as_uri()
                except OSError:
                    uri = ""
            if uri:
                parts.append(
                    f'<p><img src="{html.escape(uri)}" style="max-width:95%;"/></p>'
                )
            else:
                parts.append(f"<pre>{html.escape(line.strip())}</pre>")
            continue
        if re.match(r"^<!--.*-->$", s.strip()):
            flush_para()
            parts.append(f"<pre>{html.escape(s.strip())}</pre>")
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", s)
        if m:
            flush_para()
            level = len(m.group(1))
            inner = html.escape(m.group(2).strip())
            tag = f"h{min(level, 3)}"
            parts.append(f"<{tag}>{inner}</{tag}>")
            continue
        buf.append(s)
    flush_para()
    body = "\n".join(parts) if parts else "<p></p>"
    return f"<article>{body}</article>"


def markdown_string_to_pdf(
    md_text: str,
    pdf_path: str | Path,
    *,
    title: str | None = None,
    resource_dir: str | Path | None = None,
) -> None:
    """把 Markdown 字符串写入 ``pdf_path``。

    ``resource_dir`` 为 Markdown 文件所在目录时，可按相对路径解析 ``![](…)``。"""
    import fitz

    base = Path(resource_dir).resolve() if resource_dir else None
    fragment = _md_to_html_fragment(md_text, resource_dir=base)
    head = ""
    if title:
        head = f"<title>{html.escape(title)}</title>"
    html_doc = f"<html><head>{head}<meta charset='utf-8'/></head><body>{fragment}</body></html>"
    css = """
    body { font-family: sans-serif; font-size: 11pt; line-height: 1.35; }
    h1 { font-size: 18pt; }
    h2 { font-size: 15pt; margin-top: 0.6em; }
    h3 { font-size: 13pt; margin-top: 0.5em; }
    pre { font-size: 9pt; background: #f4f4f4; padding: 6px; white-space: pre-wrap; }
    p { margin: 0.35em 0; }
    article { margin: 0; padding: 0; }
    """
    story = fitz.Story(html_doc, user_css=css)
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    writer = fitz.DocumentWriter(str(pdf_path))
    mediabox = fitz.paper_rect("a4")
    while True:
        dev = writer.begin_page(mediabox)
        more, _filled = story.place(mediabox)
        story.draw(dev, None)
        writer.end_page()
        if not more:
            break
    writer.close()


def markdown_file_to_pdf(md_path: str | Path, pdf_path: str | Path, *, title: str | None = None) -> None:
    md_path = Path(md_path)
    text = md_path.read_text(encoding="utf-8", errors="replace")
    markdown_string_to_pdf(text, pdf_path, title=title or md_path.stem, resource_dir=md_path.parent)
