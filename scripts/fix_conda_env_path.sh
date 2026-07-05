#!/bin/bash
# Ensure conda-env/ still points at the current physics-of-llm directory.
# This is needed after copying or moving the project because console-script
# shebangs and text metadata can contain absolute paths from the previous path.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FV="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_ENV="${FV}/conda-env"
MARKER="${CONDA_ENV}/.embedded_path"
PY_HELPER="${SCRIPT_DIR}/_fix_conda_env_path.py"
PY_BIN="${CONDA_ENV}/bin/python3.10"

if [ ! -d "$CONDA_ENV" ]; then
  echo "[fix_conda_env_path] ${CONDA_ENV} 不存在，跳过" >&2
  exit 0
fi

RECORDED=""
if [ -f "$MARKER" ]; then
  RECORDED="$(cat "$MARKER")"
elif [ -f "${CONDA_ENV}/bin/torchrun" ]; then
  # First run without a marker: infer the embedded path from torchrun's shebang.
  SHEBANG="$(head -1 "${CONDA_ENV}/bin/torchrun")"
  RECORDED="${SHEBANG#\#!}"
  RECORDED="${RECORDED%/conda-env/bin/python}"
fi

if [ -z "$RECORDED" ] || [ "$RECORDED" == "$FV" ]; then
  echo "$FV" > "$MARKER"
  exit 0
fi

echo "[fix_conda_env_path] 检测到路径变化：${RECORDED} -> ${FV}，开始修复 conda-env 内嵌路径..."
"$PY_BIN" "$PY_HELPER" "$RECORDED" "$FV" "$CONDA_ENV"
echo "$FV" > "$MARKER"
echo "[fix_conda_env_path] 修复完成。"
