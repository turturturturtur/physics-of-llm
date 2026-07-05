# Experiments 记录要求

本文档规定每次实验任务完成后，`./experiments/` 汇总和单次实验报告需要如何书写。适用于数据清洗、数据转换、CPT、SFT、RLHF、Eval、Judge、DLC 提交和正式指标产出。

## 1. 适用场景

以下任务应归入 experiments：

- 使用 `data-juicer` 做数据清洗、过滤、转换或统计。
- 运行 `swift pt`、`swift sft`、`swift rlhf`、`swift export`、`swift eval`。
- 运行 `lmms-eval`、judge、model-based 或 rule-based 多模态评测。
- 提交 DLC 训练、评测或数据处理任务。
- 需要产出可复现结果、日志、指标、样本或 checkpoint。

如果任务主要是修 bug，应读 `./docs/debug记录要求.md`。如果任务主要是新增代码或文档能力，应读 `./docs/develop记录要求.md`。

## 2. 目录结构

每次实验必须在 `./experiments/` 下创建独立子目录：

```text
experiments/
├── index.html
└── <清晰实验名>/
    ├── report.html
    ├── report.md                 # 可选，但建议保留
    ├── README.md                  # 可选，说明如何复现
    ├── commands/
    │   └── run.sh                 # 实际运行命令或脚本副本
    ├── configs/                   # 实验配置、DLC 配置、评测配置
    ├── logs/                      # stdout、stderr、DLC 日志
    ├── results/                   # metrics、samples、judge 结果
    └── artifacts/                 # 其他产物
```

如果从 `./template/` 复制脚本，必须保留复制后的脚本副本，不要只记录模板路径。所有实验产物和日志必须落在本次实验子目录或其明确记录的外部路径中。

## 3. 实验前确认

启动实验前必须确认：

1. 实验类型：数据清洗、数据转换、CPT、SFT、RLHF、Export、Eval、Judge 中的哪一种。
2. 模型路径或 ModelScope/HuggingFace model id。
3. 数据集路径、schema、样本数和媒体文件可访问性。
4. 训练或评测超参数：batch、lr、epoch、max_length、seed、并行方式、GPU 数、端口、精度等。
5. 输出目录、日志目录和 checkpoint 保存策略。
6. 需要使用的模板脚本、配置文件和环境变量。
7. 用户未明确给出的关键参数不能擅自决定；模板中已有默认值也要在启动前和用户确认。

对于不符合预期的输入、缺失路径、非法字段、权重不归一、任务名不匹配等情况，应直接报错并停止，不做静默修正。

## 4. DLC 运行要求

需要 DLC 的实验必须记录并执行：

- 显式使用 `/bin/bash -c '...'`，避免 DLC Worker 默认 shell 不兼容。
- 在脚本中完成 conda 激活和 `PYTHONPATH=${PROJECT_ROOT}/ms-swift${PYTHONPATH:+:${PYTHONPATH}}` 设置。
- 记录 `CUDA_VISIBLE_DEVICES`、`NPROC_PER_NODE`、`MASTER_PORT`，并确认进程数和可见 GPU 数匹配。
- 启动 subagent 或等价监控流程持续监控 DLC 状态。
- 如果任务 queueing，继续监控，不提前放弃。
- 如果任务失败，保存失败日志、退出码和失败原因；是否重试以及如何重试必须记录。

## 5. experiments/index.html 汇总要求

`./experiments/index.html` 是实验总览页面。每次实验结束后，必须新增一条记录，字段至少包含：

| 字段 | 要求 |
| --- | --- |
| 时间 | 使用明确时间，例如 `2026-06-19 17:34 CST` |
| 实验名称 | 能说明实验目的和对象 |
| 实验类型 | 数据清洗 / CPT / SFT / RLHF / Export / Eval / Judge / DLC |
| 关键 setting | 模型、数据、核心超参数或评测任务 |
| 状态 | 成功 / 失败 / 中止 / 待确认 |
| 结果摘要 | 关键指标、输出路径或失败原因 |
| 详情链接 | 指向本次 `report.html` |

更新规则：

- 新记录插入最上方，保持时间倒序。
- 只追加本次实验，不覆盖历史记录。
- 链接使用相对路径，例如 `./qwen25_7b_sft_20260619/report.html`。

## 6. report.html 必备内容

单次实验报告必须包含：

1. 顶部导航：返回 `../index.html`。
2. 实验目的：为什么跑这个实验，验证什么假设或产出什么结果。
3. 实验原理：训练、评测、数据处理或 judge 的核心思路。
4. 实验 setting：模型、数据、超参数、环境变量、并行方式、DLC 资源、随机种子。
5. 输入输出：输入数据、脚本、配置、checkpoint、输出目录、日志路径。
6. 实际命令：保存完整命令或脚本路径，不能只写“运行模板”。
7. 结果对比：指标表、loss、accuracy、judge 结果、baseline 或历史结果对比。
8. 结论分析：实验成功与否、原因分析、是否满足用户目标。
9. 失败与重试记录：如果失败，写退出码、日志、根因和下一步。
10. 复现方式：说明如何从本次子目录重新运行或查看结果。
11. 飞书同步：如果用户提供飞书表格，记录同步位置、同步时间和人工检查结果。

报告的基础结构和配色参考 `./docs/汇总要求.md` 的四模块要求：实验原理、超参数与 setting、结果对比、结论分析。

## 7. 结果文件要求

正式实验应尽量保存以下结构化产物：

- `commands/`：实际执行命令、脚本副本、DLC submit 命令。
- `configs/`：训练配置、评测配置、DLC 配置、数据处理配置。
- `logs/`：stdout、stderr、DLC 日志、失败日志。
- `results/metrics.json` 或 `results/metrics.jsonl`：关键指标。
- `results/samples/`：评测 samples 或必要示例。
- `results/judge/`：LLM judge 或规则判分结果。
- `checkpoint.json`：长任务 resume 状态、已完成 run、失败 run、输出路径和指标摘要。

如果某类产物不存在，报告中必须说明原因。

## 8. 飞书同步要求

如果用户提供飞书表格、文档或其他同步目标：

1. 先在本地报告中整理并复核结果。
2. 在用户确认实验结果可以同步后，再调用 `lark-cli`。
3. 同步前检查目标表格、sheet、行列或文档位置。
4. 同步后再次读取或检查目标位置，确认写入正确。
5. 在 `report.html` 中记录同步时间、位置和检查结论。

没有用户确认时，不要擅自把实验结果写入飞书。
