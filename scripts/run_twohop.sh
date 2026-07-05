#!/bin/bash
# Launch qwen3_moe_pure two-hop fact pretraining.
# The training loop saves HuggingFace-format hf-* checkpoints for evaluation.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FV="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_ENV="${FV}/conda-env"

# Keep the embedded conda environment usable after this directory is moved.
# This updates stale absolute paths before invoking torchrun.
bash "${SCRIPT_DIR}/fix_conda_env_path.sh"

export PATH="${CONDA_ENV}/bin:${PATH}"
echo $(which python)

OUTPUT_DIR="${FV}/workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p"
INTERFCG_PATH="${FV}/configs/internlm_cfg.py"
LLMCFG_PATH="${FV}/model_config"          # HuggingFace model config: model_type=qwen3_moe_pure

cd ${FV}
export TRITON_CACHE_DIR="/tmp/.triton"
PY_ARGS=${PY_ARGS:-""}

if [ ! -d "$OUTPUT_DIR" ]; then
  mkdir -p "$OUTPUT_DIR"
fi
SCRIPT_NAME=$(basename "$0")
cp "$0" "${OUTPUT_DIR}/${SCRIPT_NAME}"

# Prefer project-local dependencies and model patches over external packages.
export PYTHONPATH="${FV}/third_party:${FV}/third_party/DeepGemm:${FV}/third_party/interntrain:${FV}:${FV}/_xtuner":${PYTHONPATH}

echo "=== START TORCHRUN ==="

env \
  HF_DATASETS_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  GROUPED_GEMM_USE_CUTLASS=1 \
  torchrun \
    --nproc-per-node=4 \
    ${FV}/train/pretrain_fact.py \
    --internlm-cfg  ${INTERFCG_PATH} \
    --llm  ${LLMCFG_PATH} \
    --work-dir ${OUTPUT_DIR} \
    --warmup-ratio 0 \
    --lr 1e-5 \
    --lr-min 1e-5 \
    --wd 0.1 \
    --log-interval 1 \
    --gc-interval 2000 \
    --seed 4096 \
    --checkpoint-interval 0.1 \
    --hf-interval 0.1 \
    --checkpoint-max-keep 10 \
    --selective-recompute 1.0 \
    --dtype bf16 \
    --resume \
    --compile \
    ${PY_ARGS} \
    >> "${OUTPUT_DIR}/training_log.txt" 2>&1

echo "==== END TORCHRUN ===="
