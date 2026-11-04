# -*- coding: utf-8 -*-
"""UniMERNet 公式识别模型路径解析（tiny / small / base 及自定义目录）。"""

from __future__ import annotations

import os
from pathlib import Path

# (models 子目录名, 默认权重文件名)
UNIMERNET_VARIANTS: dict[str, tuple[str, str]] = {
    "tiny": ("unimernet_tiny", "unimernet_tiny.pth"),
    "small": ("unimernet_small", "unimernet_small.pth"),
    "base": ("unimernet_base", "pytorch_model.pth"),
}

_WEIGHT_CANDIDATES = (
    "pytorch_model.pth",
    "unimernet_base.pth",
    "unimernet_small.pth",
    "unimernet_tiny.pth",
)


def _repo_models_root(ink2md_root: Path | None = None) -> Path:
    if ink2md_root is not None:
        return ink2md_root / "models"
    env = (os.environ.get("PDFFORGE_INK2MD_SRC") or os.environ.get("DOC_TRANSLATE_INK2MD_SRC") or "").strip()
    if env:
        return Path(env).resolve().parent / "models"
    # 与 doc_translate 并列的 productivity 布局
    here = Path(__file__).resolve()
    for p in (here.parent.parent, *here.parent.parents):
        models = p / "models"
        if (p / "src" / "recognizer.py").is_file() and models.is_dir():
            return models
    return here.parent.parent / "models"


def detect_weight_name(model_dir: Path) -> str:
    """在模型目录中查找已下载的权重文件。"""
    for name in _WEIGHT_CANDIDATES:
        if (model_dir / name).is_file():
            return name
    raise FileNotFoundError(
        f"在 {model_dir} 未找到 UniMERNet 权重（尝试过: {', '.join(_WEIGHT_CANDIDATES)}）"
    )


def resolve_formula_model(
    *,
    model_dir: str | None = None,
    variant: str | None = None,
    weight_name: str | None = None,
    ink2md_root: Path | None = None,
) -> tuple[Path, str]:
    """返回 (绝对模型目录, 权重文件名)。"""
    explicit_dir = (model_dir or os.environ.get("DOC_TRANSLATE_FORMULA_MODEL_DIR") or "").strip()
    explicit_wt = (weight_name or os.environ.get("DOC_TRANSLATE_FORMULA_WEIGHT") or "").strip()
    if explicit_dir:
        md = Path(explicit_dir).expanduser().resolve()
        wt = explicit_wt or detect_weight_name(md)
        if not (md / wt).is_file():
            raise FileNotFoundError(f"缺少权重: {md / wt}")
        return md, wt
    else:
        v = (
            variant
            or os.environ.get("TRANSRAY_UNIMERNET_VARIANT")
            or os.environ.get("PDFFORGE_UNIMERNET_VARIANT")
            or "base"
        ).strip().lower()
        sub, default_wt = UNIMERNET_VARIANTS.get(v, UNIMERNET_VARIANTS["base"])
        md = _repo_models_root(ink2md_root) / sub
        if not md.is_dir() and v != "tiny":
            # 未下载 base/small 时回退 tiny（若存在）
            tiny = _repo_models_root(ink2md_root) / "unimernet_tiny"
            if tiny.is_dir():
                md = tiny
                default_wt = "unimernet_tiny.pth"
    wt = explicit_wt or detect_weight_name(md)
    if not (md / wt).is_file():
        raise FileNotFoundError(f"缺少权重: {md / wt}")
    return md, wt
