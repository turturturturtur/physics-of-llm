# physics-of-llm: Agent 工作指南

> 本文档面向 AI Coding Agent。项目代码、注释和实验记录主要使用中文，因此本指南以中文撰写。

## 1. 项目定位

`physics-of-llm` 是一个研究 language model 事实组合能力的训练与评测工程。题目目标是研究和验证模型的事实组合能力，并不强制使用仓库里当前这套特制模型、训练脚本或数据集；允许自定义模型、模型规模、数据构造方式、训练流程和评测方式。

当前仓库提供的参考实现是 **two-hop fact composition**：训练集中包含完整一跳事实和约 80% 双跳组合问答，测试集使用剩余约 20% 未直接训练过的双跳问题，评测模型是否能组合已学单跳事实得到答案。以下路径和配置是参考 baseline，而不是题目的硬性限制：

- 任务：`two-hop fact composition`
- 模型类型：`qwen3_moe_pure`
- 训练入口：`train/pretrain_fact.py`
- 训练脚本：`scripts/run_twohop.sh`
- 训练配置：`configs/internlm_cfg.py`
- 模型配置：`model_config/config.json`
- 评测入口：`eval/get_acc.py`
- 评测脚本：`eval/get_acc.sh`
- 训练数据：`data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/train/fact_pretrain/mixed_train.jsonl`
- 评测数据：`data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/test/constructed_test_data.json`
- 默认输出：`workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p`

如果用户要求探索新方案，可以基于参考实现改造，也可以新增独立训练/评测入口。自定义方案必须显式说明：模型结构、tokenizer、训练数据生成逻辑、训练/评测切分、评测指标、baseline 对比方式和复现命令。

## 2. 工作区与路径约定

当前项目路径是：

```text
/mnt/cpfsB/tianleniu/physics-of-llm
```

执行命令时默认从项目根目录开始

```bash
cd /mnt/cpfsB/tianleniu/physics-of-llm
bash scripts/run_twohop.sh
```

按 README 设计，本目录应是“拷贝即用”的离线工程。环境依赖以**全局已经安装好的 `ms-swift` / `swift`** 为准：训练、数据处理、SFT/评测相关任务应使用当前全局环境中的 `ms-swift`，不要为了本项目强行把仓库内 `ms-swift/` 注入 `PYTHONPATH`，也不要把全局 `swift` 误判为错误环境。

核心目录：

```text
physics-of-llm/
├── scripts/              # 训练启动脚本和 conda-env 路径修复脚本
├── train/                # 训练入口
├── configs/              # InternTrain 风格训练配置
├── model_config/         # HuggingFace 模型配置与 tokenizer 文件
├── ms-swift/             # 本地源码副本/参考；默认环境入口是全局已安装的 ms-swift
├── xpuyu/                # 自定义模型、训练 patch、算子和工具
├── _xtuner/              # xtuner lite 训练基础设施，本地依赖
├── third_party/          # InternTrain 与 DeepGemm，本地依赖
├── eval/                 # 评测脚本和评测专用 transformers 副本
├── data/                 # 当前参考 two-hop fact 训练/测试数据；允许新增自定义数据
├── vocab/                # Qwen tokenizer 目录
├── conda-env/            # 随项目迁移的 Python 运行环境；已经弃用，不用再维护
└── workspace/            # 训练日志、DCP checkpoint、HF checkpoint 输出目录
```

## 3. 基本工程原则

1. **先读再改**：修改前先读相关 README、脚本、配置和调用链，不要只根据文件名猜测行为。
2. **最小必要修改**：围绕用户目标修改，避免无关重构、格式化大文件或移动目录。
3. **不要静默兜底**：路径不存在、参数非法、数据 schema 不符、checkpoint 缺失时，应显式报错或用 `assert` 暴露问题，不要自动猜相似路径、相似 checkpoint 或相似参数。
4. **关键参数必须显式**：训练/评测的数据、模型、checkpoint、步数、batch、lr、精度、并行度、端口、输出路径必须在命令或记录中写清楚；自定义模型和自定义数据还必须记录 schema、生成脚本、loader、指标定义和 baseline。
5. **环境依赖 `ms-swift`**：默认使用全局已经安装好的 `ms-swift` / `swift`，这是本项目正确依赖来源。运行前可用 `which swift` 和 `python -c "import swift; print(swift.__file__)"` 确认当前环境；不要默认把 `${FV}/ms-swift` 加入 `PYTHONPATH` 覆盖全局安装。项目内 `third_party/`、`_xtuner/` 和本地 tokenizer/checkpoint 仍按参考脚本使用。如果 `conda-env/` 缺失，先报告环境缺口，除非用户明确要求，不要联网下载模型、数据或 Python 包。
6. **保护外部源码副本**：`third_party/`、`_xtuner/`、`ms-swift/` 和 `eval/transformers/` 视作 vendored 代码。只有当问题明确落在这些目录，且读清调用链后，才做最小修改。
7. **不要擅自跑长任务**：完整训练、全量评测或多卡 GPU 任务可能耗时耗资源。用户未明确要求时，优先做静态检查、小样本验证或给出需要确认的命令。
8. **不破坏用户改动**：工作区可能不是 git 仓库，也可能包含其他 Agent 或用户的文件。不要删除、重命名、覆盖无关文件；如需覆盖已有记录，必须先确认。

## 4. 任务分流与记录要求

本项目后续任务按三类记录：`develop/`、`debug/`、`experiments/`。如果目录不存在，第一次需要时创建。只查询源码、解释代码、回答一次性问题且不产生修改或实验结果时，可以不落记录。

### 4.1 开发 develop

适用场景：

- 新增或修改代码能力、工具脚本、配置生成逻辑。
- 修改文档、README、AGENTS、使用说明。
- 调整训练/评测脚本但不是为了修复已定位 bug。

每次开发使用独立子目录：

```text
develop/
├── index.html
└── <清晰任务名>/
    ├── plan.md
    ├── summary.md
    └── summary.html
```

开发 SOP：

1. 正式修改前写 `plan.md`，说明任务背景、目标行为、修改范围、实现逻辑、验收方式和风险。
2. 按计划做最小修改。长任务分 phase，每个 phase 完成后先验证再继续。
3. 修改后检查实际变更范围；如果不是 git 仓库，用 `find`、`stat`、`sed` 等方式确认文件内容。
4. 运行对应测试、dry-run 或静态检查；文档修改至少检查路径、命令和引用是否一致。
5. 写 `summary.md` / `summary.html`，记录变更清单、验收结果、未运行测试的原因和残余风险。
6. 更新 `develop/index.html`，最新记录放最上方，并链接到本次 `summary.html`。

`develop/index.html` 至少包含：时间、任务名、变动简述、验收结果、详情链接。

### 4.2 Debug

适用场景：

- 用户提供报错、失败日志、异常指标或错误现象，需要定位原因。
- 训练、评测、数据处理或脚本运行失败，需要修复。
- 需要解释为什么结果不对或行为不符合预期。

每次 debug 使用独立子目录：

```text
debug/
├── index.html
└── <清晰问题名>/
    ├── diagnosis.md
    ├── diagnosis.html
    ├── fix_plan.md
    ├── logs/
    ├── repro/
    └── artifacts/
```

Debug SOP：

1. 收集用户提供的命令、日志、输入数据、环境变量、checkpoint 路径和现象。
2. 阅读相关代码和配置，先定位调用链，不要只根据报错猜根因。
3. 能用 CPU 或小样本复现的问题，优先本机最小复现；需要 GPU 的问题，先说明资源需求和预计风险。
4. 定位根因后先写 `diagnosis.md` 和 `fix_plan.md`，再做最小修复。
5. 修复后运行复现命令或等价验收；如果仍失败，记录新现象并继续定位。
6. 写 `diagnosis.html` 并更新 `debug/index.html`。

`diagnosis.md/html` 必须包含：问题现象、影响范围、定位过程、根因解释、修复计划、修改清单、验收记录、残余风险。失败、跳过、无法运行的验证也要写原因。

### 4.3 实验 experiments

适用场景：

- 正式运行训练、评测、数据构造、数据转换或 checkpoint 验证。
- 需要产出可复现日志、指标、样本、checkpoint 或报告。
- 修改 `eval/get_acc.sh` 的 checkpoint 列表并跑评测，也属于实验。

每次实验使用独立子目录：

```text
experiments/
├── index.html
└── <清晰实验名>/
    ├── report.md
    ├── report.html
    ├── README.md
    ├── commands/
    ├── configs/
    ├── logs/
    ├── results/
    └── artifacts/
```

实验前必须确认：

1. 实验类型：训练 / Eval / 数据处理 / checkpoint 检查 / smoke test。
2. 模型配置、模型代码入口、tokenizer 或 checkpoint 路径；自定义模型不得被强行套用到 `qwen3_moe_pure` 流程中。
3. 数据路径、生成方式、schema、样本数、字段名和训练/测试切分；自定义数据必须保留生成脚本或可复现说明。
4. 关键超参数：batch、lr、total steps、seq len、seed、精度、GPU 数、端口、并行方式。
5. 输出目录、日志目录、checkpoint 保存策略。
6. 是否使用默认脚本；如复制脚本，副本必须保存在本次 `commands/` 或 `configs/` 中。

实验记录要求：

- 保存完整命令，不要只写“运行了脚本”。
- 保存 stdout/stderr、训练日志或评测输出；大型日志可保留路径和关键 excerpt。
- 保存 `metrics.json` / `metrics.jsonl` 或清晰的指标表。
- 报告中必须写实验目的、setting、输入输出、结果、结论、失败与重试记录、复现方式。
- 更新 `experiments/index.html`，最新记录放最上方。

## 5. 训练工作流

当前参考训练命令：

```bash
cd /mnt/cpfsB/tianleniu/physics-of-llm
bash scripts/run_twohop.sh
```

`scripts/run_twohop.sh` 是仓库内置 `qwen3_moe_pure` + two-hop 数据的参考训练脚本，会执行：

- 调用 `scripts/fix_conda_env_path.sh` 修复随目录迁移的 conda 路径。
- 设置 `PATH="${FV}/conda-env/bin:${PATH}"`。
- 设置 `PYTHONPATH` 指向 `third_party/`、`third_party/DeepGemm/`、`third_party/interntrain/`、项目根和 `_xtuner/`。
- 使用 `HF_DATASETS_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。
- 用 `torchrun --nproc-per-node=4 train/pretrain_fact.py` 启动训练。
- 将输出追加写入默认输出目录下的 `training_log.txt`。
- 将启动脚本副本复制到输出目录。

使用参考训练脚本前重点检查：

- `conda-env/` 是否存在；如果不存在，默认训练脚本会找不到项目内 Python。
- 全局 `ms-swift` / `swift` 是否可用且版本符合当前任务；涉及 `swift`、数据处理或自定义训练流程时，应使用全局已安装的 `swift`，不要默认设置 `PYTHONPATH="${FV}/ms-swift${PYTHONPATH:+:${PYTHONPATH}}"` 覆盖它。
- `scripts/run_twohop.sh`：实际 launcher、环境变量、`torchrun` 参数、输出路径。
- `configs/internlm_cfg.py`：数据路径、`TOTAL_STEP`、`MICRO_BATCH_SIZE`、`SEQ_LEN`、dataset 类型、DCP checkpoint 配置。
- `model_config/config.json`：HF 模型结构和 `model_type=qwen3_moe_pure`。
- `train/pretrain_fact.py`：训练循环、resume、loss/backward、HF checkpoint 保存逻辑。
- `xpuyu/patches/qwen3_moe.py`：patched forward、MoE auxiliary loss、FSDP 和 `save_pretrained`。
- `xpuyu/modelings/qwen3_moe/modeling_qwen3_moe.py`：模型结构、router、MoE、attention。

注意：

- 题目允许自定义模型和数据。若新方案不是 `qwen3_moe_pure`，应新增清晰命名的脚本、配置和模型代码，不要把无关模型硬塞进现有 qwen3_moe patch。
- 若自定义数据不是当前 two-hop JSON/JSONL 格式，必须同步实现或指定数据生成、加载、训练字段映射和评测字段映射。
- `model_config/config.json` 和 `configs/internlm_cfg.py` 都含模型相关字段；不要看到不一致就直接改。先追踪 `train/pretrain_fact.py` 中实际用哪个配置构建模型，再给结论。
- 默认 `--resume` 会尝试从 `--work-dir` 恢复。排查“从头训练还是续训”时必须检查 `training_log.txt`、`ckpt-*`、`snapshot-*` 和 `hf-*`。
- `--checkpoint-interval` 与 `--hf-interval` 可以是总 step 的比例；默认脚本里 `0.1` 对应每 10% 总步数保存一次。
- 完整训练会写大量 checkpoint。临时验证时优先使用单独输出目录，并记录为何不会污染默认结果。

## 6. 评测工作流

当前参考评测命令：

```bash
cd /mnt/cpfsB/tianleniu/physics-of-llm
bash eval/get_acc.sh
```

参考评测链路：

```text
eval/get_acc.sh
  -> 设置 PATH 和 PYTHONPATH
  -> 确保 import transformers 命中 eval/transformers
  -> 遍历 CKPT_STEPS
  -> python eval/get_acc.py --ckpt-path <hf-*>
  -> 输出每个 checkpoint 的 Accuracy 和最终汇总
```

使用参考评测脚本前重点检查：

- `BASE_CKPT_DIR` 是否指向真实时间戳目录。
- `CKPT_STEPS` 中的 `hf-<step>` 是否存在。
- `test_data_path` 是否是本次实验要评测的数据；使用自定义数据时，字段和指标必须与评测脚本匹配。
- `topk`、`ratio`、`dtype` 是否符合用户目标。
- 脚本打印的 `transformers from:` 是否指向 `physics-of-llm/eval/transformers/...`。

`eval/get_acc.py` 的指标语义是当前参考实现的 next-token top-k 命中率：样本 `content` 以 `Answer:` 结尾，脚本取最后一个 token 位置的 logits，检查标准答案 normalize 后是否以前 `topk` 预测 token 中某个 token 开头。它不是完整生成式 exact match，也不是题目唯一允许的评测方式。

自定义模型或数据可以使用新的评测脚本。新评测脚本必须说明输入格式、模型加载方式、答案匹配规则、随机抽样策略、指标含义和与参考 baseline 的可比性。如果模型能被标准 HuggingFace `transformers` 直接加载，不要强行依赖 `eval/transformers/models/qwen3_moe_pure/`。

如果要临时评测某个新 checkpoint，优先复制 `eval/get_acc.sh` 到 `experiments/<name>/commands/` 后修改副本，避免把参考脚本中的历史时间戳改坏。确实需要更新参考脚本时，必须在记录中说明原因。

## 7. 修改边界

优先修改这些项目自有文件：

- `scripts/`
- `train/`
- `configs/`
- `model_config/`
- `xpuyu/`
- `eval/get_acc.py`
- `eval/get_acc.sh`
- `docs/`
- 顶层 `README.md`、`AGENTS.md`

谨慎修改这些本地依赖或外部源码副本：

- `_xtuner/`
- `third_party/`
- `ms-swift/`
- `eval/transformers/`
- `conda-env/`
- `vocab/`

需要调整当前参考模型的模型架构、`model_type`、checkpoint key、MoE 权重布局、forward 签名或 HF 保存/加载逻辑时，必须同步检查训练侧和评测侧：

- 训练侧：`xpuyu/modelings/qwen3_moe/`、`xpuyu/patches/qwen3_moe.py`
- 评测侧：`eval/transformers/models/qwen3_moe_pure/`
- 配置侧：`model_config/config.json`
- checkpoint 侧：已有 `hf-*` 能否继续加载

如果是完全自定义模型，优先新增独立目录、配置和评测入口，并在实验记录里说明它和参考 `qwen3_moe_pure` baseline 的关系；不要把自定义模型伪装成 `qwen3_moe_pure`，除非权重结构、config 和加载逻辑确实兼容。

## 8. 验收要求

根据修改类型选择最小但有效的验收：

- 文档修改：检查文件存在、标题/路径/命令准确，必要时用 `sed` 复读关键段落。
- Shell 脚本修改：运行 `bash -n <script>`；能 dry-run 的先 dry-run。
- Python 工具修改：运行对应单元测试、`python -m py_compile <file>` 或最小样本命令。
- 训练链路修改：至少做小步数或小样本 smoke；如果无法跑 GPU，写清楚未验证原因和最可信的静态证据。
- 评测链路修改：用一个真实或最小 checkpoint 跑 `ratio` 小样本；如果 checkpoint 不存在，记录检查到的路径问题。

任何验收结果都要包含命令、输出位置和结论。不要只写“已验证”。

## 9. 记录与沟通格式

- 用户没有特别要求时，用中文回复。
- 路径、命令、配置项、函数名使用反引号标记。
- 最终回复简洁说明：改了什么、在哪个文件、如何检查、还有什么未验证。
- 如果任务需要用户确认关键超参数、GPU 资源或外部同步目标，先问清楚再启动长任务。
- 如果发现 README、脚本和实际代码有冲突，不要直接修正文档掩盖问题；先说明冲突、给出证据，再按用户目标处理。
