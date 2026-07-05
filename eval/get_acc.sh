#!/bin/bash
# Evaluate qwen3_moe_pure HuggingFace-format hf-* checkpoints.
# The project-local transformers copy provides qwen3_moe_pure inference support.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FV="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_ENV="${FV}/conda-env"

# Keep the embedded conda environment usable after this directory is moved.
# This updates stale absolute paths before invoking Python.
bash "${FV}/scripts/fix_conda_env_path.sh"

export PATH="${CONDA_ENV}/bin:${PATH}"
echo "Python used: $(which python)"

# Add the parent of eval/transformers so import resolution uses this copy first.
export PYTHONPATH="${FV}/eval:${PYTHONPATH}"
python -c "import transformers; print('transformers from:', transformers.__file__)"

TEST_SCRIPT=${FV}/eval/get_acc.py

# Timestamped training run directory. Replace <TIMESTAMP> with the directory
# created under OUTPUT_DIR by scripts/run_twohop.sh.
BASE_CKPT_DIR="${FV}/workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p/20260703234840"
test_data_path=${FV}/data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/test/constructed_test_data.json

CKPT_STEPS=(01000 02000 03000)
topk=5
ratio=0.01
dtype=bf16

declare -a RESULTS
for step in "${CKPT_STEPS[@]}"; do
  CKPT_PATH=${BASE_CKPT_DIR}/hf-${step}
  echo
  echo "=================================================="
  echo "Evaluating ckpt step = ${step} | ${CKPT_PATH}"
  echo "=================================================="
  OUTPUT=$(
    python ${TEST_SCRIPT} \
      --ckpt-path ${CKPT_PATH} \
      --test-data ${test_data_path} \
      --dtype ${dtype} \
      --topk ${topk} \
      --ratio ${ratio}
  )
  echo "${OUTPUT}"
  ACC=$(echo "${OUTPUT}" | grep -E "Acc|Accuracy" | tail -n 1 | awk '{print $NF}')
  RESULTS+=("step=${step}, acc=${ACC}")
done

echo
echo "==================== ACC SUMMARY ===================="
for line in "${RESULTS[@]}"; do echo "${line}"; done
echo "====================================================="
