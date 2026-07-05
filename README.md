# physics-of-llm

`physics-of-llm` 是一个研究 language model 事实组合能力的训练与评测工程。当前主线任务是 **two-hop fact composition**：模型在训练阶段见过完整的一跳事实和部分双跳问答，在测试阶段需要组合已学事实，回答未直接训练过的双跳问题。

本仓库的核心目标不是绑定某个固定模型，而是提供一个可复现的事实组合实验框架：数据构造、训练切分、模型训练、checkpoint 评测和实验记录都可以替换。我们当前已经完成了从参考 `qwen3_moe_pure` baseline 到 Qwen3.5 / Megatron-SWIFT 训练与评测的改造，并在 held-out two-hop 测试集上取得了稳定结果。

## News

- **2026-07-05**: `Qwen3.5-9B data-aug-full v3 checkpoint-13400` 在 24,000 条 held-out two-hop 测试样本上达到 `top-5 accuracy = 0.97575` (`23418/24000`)。
- **2026-07-05**: 将参考 `mixed_train.jsonl` 清洗为 `2,500,000` 条 ms-swift SFT QA，其中 `500,000` 条双跳 QA、`2,000,000` 条一跳事实 QA。
- **2026-07-05**: 合并上下文增强数据后得到 `3,000,000` 条 `messages` schema 训练样本。
- **2026-07-04**: 使用 `deepseek-v4-flash` 对 two-hop 样本生成 `502,400` 条增强样本，并完成 schema 校验。

## Highlights

- **可控事实组合任务**：合成实体、关系和两跳路径，清楚区分“记住一跳事实”和“组合得到双跳答案”。
- **训练/测试切分明确**：训练集包含完整一跳事实和约 80% 双跳组合问答，测试集使用剩余约 20% 未直接训练的双跳问题。
- **多路线模型实验**：支持仓库参考 `qwen3_moe_pure` 训练链路，也支持基于全局 `ms-swift` / Megatron-SWIFT 的 Qwen3.5/Qwen3.6 训练和评测。
- **轻量可解释评测**：`eval/get_acc.py` 使用 next-token top-k 命中率，直接检查模型在 `Answer:` 后是否把标准答案 token 排进前 k。
- **内部实验记录**：训练、数据处理、DLC 任务、评测脚本和指标均按实验目录记录；公开 Git 提交默认只保留轻量源码与说明。

## Overview

Two-hop fact composition 的样本来自一个合成关系图。训练中模型会看到一跳事实：

```text
Eli's manager is Terri.
Terri's boss is Roland.
```

也会看到部分双跳问答：

```text
Who is the boss of manager of Eli?
Answer: Roland.
```

测试时，模型需要回答未在训练集中直接出现过的双跳组合：

```json
{
  "content": "Who is the boss of manager of June?\nAnswer:",
  "question": "Who is the boss of manager of June?",
  "answer": "Roland"
}
```

如果模型只是在记忆训练问答，held-out 双跳问题应当很难直接命中；如果模型学到了组合规则和底层一跳事实，它应能沿着 `subject -> relation_1 -> intermediate -> relation_2 -> answer` 推出答案。

## Performance

当前最稳妥可公开的完整评测结果如下：

| Run | Model | Training data | Test set | Metric | Result |
| --- | --- | --- | --- | --- | --- |
| `data-aug-full v3 / checkpoint-13400` | `Qwen3.5-9B` | `cleaned_plus_with_context.jsonl`，约 3.0M SFT QA | `constructed_test_data.json`，24,000 条 held-out two-hop 样本 | next-token top-5 accuracy | **0.97575** (`23418/24000`) |

指标说明：

- 评测逻辑与 `eval/get_acc.py` 对齐。
- 每条样本输入以 `Answer:` 结尾，只 forward 一次。
- 取最后一个 token 位置的 logits，检查标准答案 normalize 后是否以前 `topk` 预测 token 中某个 token 开头。
- 这不是完整生成式 exact match，也不等价于多 token chain-of-thought 评测；它是一个用于事实组合探针的 next-token top-k 指标。

## Data Preparation

参考数据目录：

```text
data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/
├── train/fact_pretrain/mixed_train.jsonl
├── train/fact_pretrain/cleaned.jsonl
├── test/constructed_test_data.json
└── Augment/cleaned_plus_with_context.jsonl
```

主要数据产物：

| Artifact | Rows | Schema | Purpose |
| --- | ---: | --- | --- |
| `mixed_train.jsonl` | 100,000 | `{"content": ...}` | 参考 pretrain 文本，每行包含 20 条一跳事实和 5 条双跳 QA |
| `cleaned.jsonl` | 2,500,000 | `{"messages": [...]}` | ms-swift SFT QA，包含一跳事实 QA 与双跳 QA |
| `aug.jsonl` | 502,400 | `{"content": ..., "answer": ...}` | LLM 改写增强样本 |
| `cleaned_plus_with_context.jsonl` | 3,000,000 | `{"messages": [...]}` | 当前 9B data-aug-full v3 主训练数据 |
| `constructed_test_data.json` | 24,000 | `content/question/answer` | held-out two-hop 测试集 |

注意：公开 Git 提交默认不包含大规模数据文件、模型权重和 checkpoint。请从内部存储或 release artifact 恢复到上述路径后再运行训练/评测。

## Setup

推荐使用已经安装好的全局 `ms-swift` 环境：

```bash
which swift
python -c "import swift; print(swift.__file__)"
```

如果要运行仓库内参考 `qwen3_moe_pure` 训练链路，需要同时准备：

- `torch` / `torchrun`
- `transformers`
- `safetensors`
- `tqdm`
- 项目本地依赖快照：`third_party/`、`_xtuner/`
- 评测专用 transformers 副本：`eval/transformers/`
- Qwen tokenizer：`vocab/Qwen3-30B-A3B-Base/`

本仓库默认使用离线路径，训练和评测前请确认数据、tokenizer、checkpoint 均已放到 README 中写明的位置。

## Quick Start

### Reference two-hop training

```bash
cd /mnt/cpfsB/tianleniu/physics-of-llm
bash scripts/run_twohop.sh
```

默认训练入口：

```text
train/pretrain_fact.py
configs/internlm_cfg.py
model_config/config.json
```

默认输出：

```text
workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p
```

完整训练会启动多卡 GPU 并写入大量 checkpoint。临时验证时建议复制脚本到单独实验目录，显式修改输出目录、步数、batch 和 checkpoint 间隔。

### Evaluation

```bash
cd /mnt/cpfsB/tianleniu/physics-of-llm
bash eval/get_acc.sh
```

如需评测某个 checkpoint，也可以直接运行：

```bash
python eval/get_acc.py \
  --ckpt-path /path/to/hf-checkpoint \
  --test-data data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/test/constructed_test_data.json \
  --dtype bf16 \
  --topk 5 \
  --ratio 1.0
```

`eval/get_acc.sh` 中的 `BASE_CKPT_DIR` 和 `CKPT_STEPS` 必须指向真实存在的 checkpoint。若使用自定义模型或自定义数据，请同步说明模型加载方式、输入 schema、答案匹配规则和指标含义。

## Project Structure

```text
physics-of-llm/
├── scripts/              # 训练启动脚本
├── train/                # 参考训练入口
├── configs/              # InternTrain 风格训练配置
├── model_config/         # HF config 与 tokenizer 配置
├── xpuyu/                # 自定义模型、patch、算子和工具
├── eval/                 # 评测入口与脚本
├── docs/                 # 项目说明和实验记录规范
├── data/                 # 大规模数据，默认不随 Git 提交
├── workspace/            # 训练输出，默认不随 Git 提交
└── megatron_output/      # Megatron-SWIFT 输出，默认不随 Git 提交
```

## Reproducibility Checklist

新增方案或复现实验时，请显式记录：

- 模型结构、tokenizer、初始化 checkpoint。
- 数据路径、生成方式、schema、样本数和 train/test split。
- 训练参数：batch、lr、total steps、seq len、seed、精度、GPU 数、并行方式。
- 评测参数：checkpoint、test set、topk、ratio、dtype、指标定义。
- baseline 对比方式和完整运行命令。

## Citation

如果这个项目对你的研究有帮助，可以引用：

```bibtex
@misc{physics_of_llm_2026,
  title        = {physics-of-llm: Probing Factual Composition in Language Models},
  author       = {physics-of-llm Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/turturturturtur/physics-of-llm}}
}
```

## Contact

请通过 GitHub Issues 反馈问题、复现实验结果或提交改进建议。
