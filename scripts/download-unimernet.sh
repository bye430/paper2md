#!/usr/bin/env bash
# 下载 UniMERNet 公式识别权重到 ink2md/models/（支持 tiny | small | base）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VARIANT="${1:-base}"
case "$VARIANT" in
  tiny|small|base) ;;
  *)
    echo "用法: $0 [tiny|small|base]  （默认 base）" >&2
    exit 2
    ;;
esac
REPO="wanderkid/unimernet_${VARIANT}"
DEST="$ROOT/models/unimernet_${VARIANT}"
mkdir -p "$DEST"
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "HF_ENDPOINT=$HF_ENDPOINT"
fi
if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO" --local-dir "$DEST"
elif command -v hf >/dev/null 2>&1; then
  hf download "$REPO" --local-dir "$DEST"
else
  echo "请安装 huggingface_hub: pip install -U huggingface_hub" >&2
  exit 1
fi
echo "已下载到 $DEST"
ls -lh "$DEST"/*.pth 2>/dev/null || ls -lh "$DEST"/pytorch_model.pth 2>/dev/null || true
