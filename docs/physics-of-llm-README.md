# physics-of-llm

## 1. 整体项目说明

`physics-of-llm` 是一个用于研究 language model 事实组合能力的训练与评测工程。当前默认实验是 two-hop fact composition：先构造一批合成实体和关系，再观察模型在见过全部单跳知识、以及部分双跳组合示例之后，是否能组合出未直接训练过的双跳事实。

本实验的数据构造思路如下：

- 实体规模：约 500 个实体。
- 关系规模：20 种 relation，例如 `teacher`、`manager`、`advisor`、`sponsor`、`patron` 等。
- 图结构：围绕这些实体和关系构造多层关系图，形成形如 `A's father is B`、`B's mother is C` 的单跳事实。
- 单跳知识：训练集中包含完整的一跳关系事实，使模型具备基础事实记忆。
- 双跳知识：从关系图中枚举组合关系，例如 `Who is the sponsor of patron of Elijah?`，其答案等价于先找 `Elijah --patron--> Aidan`，再找 `Aidan --sponsor--> Josiah`。
- 训练/测试切分：训练集包含全部单跳知识和约 80% 的双跳组合问答，测试集使用剩余约 20% 的双跳组合问题。
- 评测目标：测试模型是否能基于已学习的单跳事实和一部分组合示范，泛化到未见过的双跳组合。

训练样本是若干条事实和问答拼接成的 `content` 文本，例如：

```text
Ginger's overseer is Gillian. Who is the sponsor of patron of Elijah?
Answer: Josiah.
```

测试样本会把最后一个待评测问题的答案留空，并在 JSON 字段里单独保存标准答案：

```json
{
  "content": "Who is the sponsor of patron of Elijah?\nAnswer:",
  "question": "Who is the sponsor of patron of Elijah?",
  "answer": "Josiah"
}
```

当前工程默认使用 `qwen3_moe_pure` 架构做 causal language modeling 训练。训练过程中会保存 HuggingFace 格式的 `hf-*` checkpoint，评测脚本直接加载这些 checkpoint 做 next-token top-k accuracy。

这个目录被整理成“拷贝即用”的形态：训练代码、评测代码、模型实现、tokenizer、数据、第三方训练框架和 Python 运行环境都放在 `physics-of-llm/` 内部。正常情况下不需要联网安装依赖，也不需要额外 `conda activate`。

核心目录如下：

```text
physics-of-llm/
├── scripts/              # 训练启动脚本和 conda-env 路径修复脚本
├── train/                # 训练入口
├── configs/              # InternTrain 风格训练配置
├── model_config/         # HuggingFace 模型配置与 tokenizer 文件
├── xpuyu/                # 自定义模型、训练 patch、算子和工具
├── _xtuner/              # xtuner lite 训练基础设施
├── third_party/          # InternTrain 与 DeepGemm
├── eval/                 # 评测脚本和评测专用 transformers 副本
├── data/                 # two-hop fact 训练/测试数据
├── vocab/                # Qwen tokenizer 目录
├── conda-env/            # 随项目迁移的 Python 运行环境
└── workspace/            # 训练日志、DCP checkpoint、HF checkpoint 输出目录
```

默认实验信息：

```text
任务: two-hop fact composition
模型类型: qwen3_moe_pure
训练入口: train/pretrain_fact.py
训练脚本: scripts/run_twohop.sh
训练配置: configs/internlm_cfg.py
模型配置: model_config/config.json
评测入口: eval/get_acc.py
评测脚本: eval/get_acc.sh
训练数据: data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/train/fact_pretrain/mixed_train.jsonl
评测数据: data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/test/constructed_test_data.json
默认输出: workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p
```

默认模型规模以 `model_config/config.json` 为准：

```text
hidden_size: 2048
num_hidden_layers: 8
num_attention_heads: 32
num_key_value_heads: 4
head_dim: 64
intermediate_size: 6144
moe_intermediate_size: 768
num_experts: 16
num_experts_per_tok: 4
vocab_size: 151936
torch_dtype: bfloat16
```

默认训练设置以 `configs/internlm_cfg.py` 和 `scripts/run_twohop.sh` 为准：

```text
TOTAL_STEP: 10000
SEQ_LEN: 256
MICRO_BATCH_SIZE: 512
MICRO_NUM: 1
DATASET_TYPE: streaming
STREAMING_DATASET_VERSION: 2
PACK_DATASET_BREAK_MODE: cut
TOKENIZER_WRAPPER_TYPE: pretrain
LEARNING_RATE: 1e-5
WEIGHT_DECAY: 0.1
CHECKPOINT_EVERY: 1000
torchrun --nproc-per-node: 4
```

## 2. 训练以及评测启动说明

### 启动训练

从项目根目录执行：

```bash
cd /mnt/shared-storage-user/huaermo/code/xpuyu-dev_hxy_fact/xpuyu-version/physics-of-llm
bash scripts/run_twohop.sh
```

训练脚本会前台执行 `torchrun`，输出追加写入：

```text
workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p/training_log.txt
```

查看训练日志：

```bash
OUT=workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p
tail -f ${OUT}/training_log.txt
```

训练产物会写到 `OUT/<TIMESTAMP>/` 下，其中 `hf-01000`、`hf-02000` 等目录是可直接评测的 HuggingFace checkpoint。

### 启动评测

先编辑 `eval/get_acc.sh`：

```bash
BASE_CKPT_DIR="${FV}/workspace/qwen3-ar-moe-fact/fact-composition/twohop/fact-Qwen3-30B-A3B-Base-ar-2048hidden-768inter-100000r_20f_5h2_80p/<TIMESTAMP>"
CKPT_STEPS=(01000 02000 03000)
topk=5
ratio=0.01
dtype=bf16
```

把 `<TIMESTAMP>` 改成真实训练输出目录名，并按需修改 `CKPT_STEPS`。

启动评测：

```bash
cd /mnt/shared-storage-user/huaermo/code/xpuyu-dev_hxy_fact/xpuyu-version/physics-of-llm
bash eval/get_acc.sh
```

评测脚本会逐个加载 `BASE_CKPT_DIR/hf-<step>`，输出每个 checkpoint 的 accuracy，并在最后打印汇总。

## 3. 训练框架说明

训练链路由 `scripts/run_twohop.sh` 启动，核心入口是 `train/pretrain_fact.py`。

整体调用关系：

```text
scripts/run_twohop.sh
  -> torchrun --nproc-per-node=4 train/pretrain_fact.py
    -> 读取 configs/internlm_cfg.py
    -> 注册 qwen3_moe_pure 模型和训练 patch
    -> 初始化分布式环境和 FSDP/MoE mesh
    -> 构建 streaming dataset
    -> 构建 patched_llm
    -> 执行 forward / loss / backward / optimizer.step
    -> 保存 DCP checkpoint 和 hf-* checkpoint
```

### 模型代码在哪里

模型的基础结构写在：

```text
xpuyu/modelings/qwen3_moe/modeling_qwen3_moe.py
```

里面主要包含：

- `Qwen3MoeForCausalLM`：Causal LM 顶层模型。
- `Qwen3MoeModel`：decoder-only backbone。
- `Qwen3MoeDecoderLayer`：单层 decoder block。
- `Qwen3MoeGQAWithNormAttention`：GQA attention。
- `Qwen3Moe`：MoE block。
- `Qwen3MoeTopkRouter`：router，负责为 token 选择 expert。
- `Qwen3MoeMLP`：dense MLP/expert MLP 结构。

训练时真正运行的 forward 不是直接使用 HuggingFace 原始 `forward`，而是由 patch 接管：

```text
xpuyu/patches/qwen3_moe.py
```

其中最关键的是：

- `HybridQwen3MoeForCasualLM.patched_casual_forward()`：替换 `Qwen3MoeForCausalLM.forward`，负责调用 backbone、接 `lm_head`、计算 cross entropy loss，并附加 MoE auxiliary loss。
- `HybridQwen3MoeForCasualLM.patched_model_forward()`：替换 `Qwen3MoeModel.forward`，负责 embedding、rotary position embedding、逐层 decoder forward、收集 router logits。
- `HybridQwen3MoeForCasualLM.apply_fsdp()` 相关逻辑：把模型包装到 FSDP、MoE/EP mesh 和本地训练路径中。

注册入口在：

```text
xpuyu/modelings/__init__.py
xpuyu/patches/__init__.py
```

`train/pretrain_fact.py` 会调用 `register_remote_code()` 和 `register_patches()`，使 `AutoModelForCausalLM` 构建出的 `qwen3_moe_pure` 被 xtuner lite 的 Hybrid patch 接管。

### 前向传播如何完成

每个训练 step 的核心 forward 在 `train/pretrain_fact.py` 的训练循环中触发：

```python
outputs = patched_llm(
    input_ids=input_ids,
    position_ids=position_ids,
    labels=labels,
    label_shifted=True,
    use_cache=False,
    cu_seq_lens_q=cu_seq_lens,
    cu_seq_lens_k=cu_seq_lens,
    max_length_q=max_length,
    max_length_k=max_length,
    sequence_parallel_mesh=patched_llm.sequence_parallel_mesh,
    aux_loss_global_average=not args.disable_global_average,
)
```

实际计算顺序可以理解为：

```text
input_ids
  -> embed_tokens
  -> rotary position embedding
  -> for each decoder layer:
       RMSNorm
       GQA attention
       residual
       RMSNorm
       router selects top-k experts
       grouped MoE expert computation
       residual
  -> final RMSNorm
  -> lm_head
  -> cross entropy loss
  -> router balancing loss / z loss
```

其中 attention、decoder layer、MoE block 的模块定义在 `xpuyu/modelings/qwen3_moe/modeling_qwen3_moe.py`，训练期的顶层调度和 loss 计算在 `xpuyu/patches/qwen3_moe.py`。

MoE 计算的关键路径是：

```text
Qwen3MoeTopkRouter.forward()
  -> 得到 topk_ids / topk_weights
Qwen3Moe.forward()
  -> 调用 moe_forward()
  -> dispatch token 到 expert
  -> grouped expert MLP
  -> combine expert 输出
```

训练脚本默认 `--compile`，部分 MoE expert 模块会经过 `torch.compile`。FSDP、DTensor、GroupedLinear、DeepGemm 等底层执行细节由 `xpuyu/patches/`、`xpuyu/ops/`、`_xtuner/` 和 `third_party/DeepGemm/` 共同提供。

### backward 在哪里完成

backward 在 `train/pretrain_fact.py` 的训练循环中显式执行：

```python
loss.backward()
```

这里的 `loss` 由主语言模型 loss 和 MoE 辅助 loss 组成：

```text
loss = outputs.loss + balancing_loss + z_loss
```

`loss.backward()` 之后执行：

```python
grad_norm = patched_llm.clip_grad_norm(args.max_grad_norm).cpu()
optimizer.step()
optimizer.zero_grad()
lr_scheduler.step()
```

- forward 和 loss 由 `patched_llm(...)` 触发。
- backward 由 PyTorch autograd 从 `loss.backward()` 开始。
- FSDP 梯度同步、参数 shard、DTensor 通信等由 FSDP/xtuner lite 包装层处理。
- MoE 中自定义 dispatch/combine 或 permutation 的反向传播由 `xpuyu/ops/` 中对应 `torch.autograd.Function.backward()` 实现。

### 数据和 checkpoint 流程

训练数据流程：

```text
mixed_train.jsonl
  -> InternTrain streaming dataset v2
  -> Qwen2Tokenizer
  -> pretrain tokenizer wrapper
  -> pack / cut 到 SEQ_LEN=256
  -> micro_bsz=512
  -> patched_llm forward
  -> loss / backward / optimizer.step
```

checkpoint 分两类：

- DCP checkpoint：用于训练恢复，由 InternTrain 配置控制，写入 `workspace/interntrain_ckpts/`。
- HF checkpoint：用于评测，由训练 patch 保存为 `hf-*` 目录，写入每次运行的时间戳目录。

如果需要调整训练或模型，优先看这些文件：

- 训练启动参数：`scripts/run_twohop.sh`
- 总步数、batch、序列长度、数据路径、checkpoint 路径：`configs/internlm_cfg.py`
- 模型层数、hidden size、专家数、MoE hidden size、attention heads：`model_config/config.json`
- 模型 forward 结构：`xpuyu/modelings/qwen3_moe/modeling_qwen3_moe.py`
- 训练期 patched forward、loss、save/load：`xpuyu/patches/qwen3_moe.py`

如果修改 `model_type`、MoE 权重布局、forward 签名或 checkpoint key，还需要同步检查评测侧的 `eval/transformers/models/qwen3_moe_pure/`。

## 4. 评测框架说明

评测链路由 `eval/get_acc.sh` 启动，核心入口是 `eval/get_acc.py`。评测不走训练 patch，也不会调用 `loss.backward()`，只做 HuggingFace 推理。

整体调用关系：

```text
eval/get_acc.sh
  -> 设置 PATH 和 PYTHONPATH
  -> 使用 eval/transformers 作为 transformers 实现
  -> 循环遍历 CKPT_STEPS
  -> python eval/get_acc.py --ckpt-path <hf-*>
    -> AutoTokenizer.from_pretrained(hf-*)
    -> AutoModelForCausalLM.from_pretrained(hf-*)
    -> 读取 constructed_test_data.json
    -> 对每条样本取最后一个 token 的 logits
    -> top-k token 命中 answer 则计为正确
    -> 输出 Accuracy
```

评测侧使用独立的 transformers 副本：

```text
eval/transformers/
```

`eval/get_acc.sh` 会设置：

```bash
export PYTHONPATH="${FV}/eval:${PYTHONPATH}"
```

这样 `import transformers` 会优先命中 `eval/transformers/`，从而支持 `model_type=qwen3_moe_pure` 的 checkpoint 加载。这个设置只影响评测进程，不会改写训练环境。

主要评测设置在 `eval/get_acc.sh` 中：

```bash
CKPT_STEPS=(01000 02000 03000)
topk=5
ratio=0.01
dtype=bf16
```

含义如下：

- `CKPT_STEPS`：要评测的 checkpoint 步数，对应 `hf-01000`、`hf-02000` 等目录。
- `topk`：检查答案是否出现在最后一个位置预测分布的 top-k token 中。
- `ratio`：抽样评测比例，`1.0` 表示使用完整测试集。
- `dtype`：模型加载 dtype，支持 `fp16`、`bf16`、`float32`。

`eval/get_acc.py` 的评测逻辑：

1. 从 `hf-*` 目录加载 tokenizer 和模型。
2. 读取 `constructed_test_data.json`。
3. 对每条样本的 `content` 做一次 forward。
4. 取最后一个 token 位置的 logits。
5. 计算 top-k token。
6. 对预测 token 和标准答案做简单 normalize：去掉 tokenizer 前缀、空白、标点，并统一小写。
7. 如果标准答案以某个 top-k token 开头，则计为命中。

这种评测方式专门用于当前 two-hop fact 数据。测试样本的 `content` 以 `Answer:` 结尾，模型只需要预测答案的下一个 token，因此评测关注 next-token top-k accuracy，而不是完整生成文本。

评测输入输出：

- 输入 checkpoint：训练产生的 `hf-*` 目录。
- 输入数据：`constructed_test_data.json`。
- 输出指标：`Accuracy = correct / total`。
- 输出位置：默认打印到终端；如需保留日志，可重定向 `bash eval/get_acc.sh > eval.log 2>&1`。

排查评测问题时优先检查：

1. `BASE_CKPT_DIR` 是否已经把 `<TIMESTAMP>` 改成真实目录。
2. `CKPT_STEPS` 中的 `hf-*` 目录是否存在。
3. `eval/get_acc.sh` 打印的 `transformers from:` 是否指向 `physics-of-llm/eval/transformers/...`。
4. checkpoint 里的 `config.json`、tokenizer 文件和模型权重是否完整。
5. GPU 显存是否足够加载对应 checkpoint。
