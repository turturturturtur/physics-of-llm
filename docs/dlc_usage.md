# DLC 客户端工具使用指南

> 本文档详细介绍如何在 DSW（Data Science Workshop）环境中使用 `dlc` 命令行客户端向阿里云 PAI（Platform for AI）提交 DLC（Deep Learning Containers）训练任务。
>
> 官方文档参考：[https://help.aliyun.com/zh/pai/developer-reference/before-you-begin-1](https://help.aliyun.com/zh/pai/developer-reference/before-you-begin-1)

---

## 目录

1. [概述](#概述)
2. [前置准备](#前置准备)
3. [首次配置（用户认证）](#首次配置用户认证)
4. [提交训练任务](#提交训练任务)
5. [常用命令速查](#常用命令速查)
6. [项目中的批量提交实践](#项目中的批量提交实践)
7. [常见问题与注意事项](#常见问题与注意事项)

---

## 概述

除了在 PAI 控制台手动创建 DLC 任务外，更高效、可自动化的方式是在 DSW 实例中通过命令行调用 `dlc` 客户端工具提交任务。该方式支持：

- **批量提交**：通过脚本一次提交数十个预处理或训练任务。
- **参数化配置**：所有资源规格、挂载路径、启动命令均可通过命令行参数指定。
- **CI/CD 集成**：可与数据流水线、实验管理系统对接，实现全自动调度。

本项目的 `dlc` 可执行文件已放置在仓库根目录：

```bash
# 验证文件存在且可执行
ls -l ./dlc
file ./dlc        # 应输出: ELF 64-bit LSB executable, x86-64
```

---

## 前置准备

### 1. 申请 DSW 节点

通常用于提交任务的 DSW 实例 **只需 CPU，无需 GPU**。建议规格：

- CPU：8 核及以上
- 内存：32 GiB 及以上
- 镜像：官方 Python 基础镜像即可

### 2. 下载客户端工具

如果本地尚未有 `dlc` 二进制文件，请从官方文档提供的链接下载 **Linux 64 版本客户端**：

- 下载地址：参见官方文档 [下载客户端工具](https://help.aliyun.com/zh/pai/developer-reference/before-you-begin-1) 页面
- 下载后，将文件移动到项目目录或任意可持久化路径（如挂载的 CPFS/NAS 目录）

本项目已将客户端置于仓库根目录，无需额外下载。

### 3. 添加可执行权限

```bash
chmod +x /path/to/dlc
```

> **提示**：若将 `dlc` 加入 `PATH`，可直接使用 `dlc` 命令；否则需使用相对或绝对路径调用，例如 `./dlc`。

---

## 首次配置（用户认证）

首次使用 `dlc` 客户端前，必须配置阿里云的 **AccessKey ID**、**AccessKey Secret** 以及 DLC 服务的 **Endpoint** 和 **Region**。配置只需执行一次，会持久化保存到 `~/.dlc/config`。

### 3.1 获取 AccessKey

- AccessKey ID 和 AccessKey Secret 可在您的阿里云账密邮件或 [RAM 控制台](https://ram.console.aliyun.com/) 中获取。
- **安全提示**：请勿将 AccessKey 硬编码在公开仓库中。如多人共享 DSW 环境，建议统一由管理员完成配置。

### 3.2 执行配置命令

```bash
/path/to/dlc config \
    --protocol https \
    --access_id <你的AccessKeyId> \
    --access_key <你的AccessKeySecret> \
    --endpoint 'pai-dlc.cn-wulanchabu.aliyuncs.com' \
    --region cn-wulanchabu
```

**参数说明**：

| 参数 | 是否必选 | 说明 |
|------|----------|------|
| `--protocol` | 是 | 通信协议，固定为 `https` |
| `--access_id` | 是 | 阿里云 AccessKey ID |
| `--access_key` | 是 | 阿里云 AccessKey Secret |
| `--endpoint` | 是 | DLC 服务 Endpoint，本项目使用 `pai-dlc.cn-wulanchabu.aliyuncs.com` |
| `--region` | 是 | 地域 ID，本项目使用 `cn-wulanchabu`（乌兰察布） |

配置成功后，终端会输出：

```
[OK] Configuration saved to: ~/.dlc/config
```

此后在同一用户环境下，无需重复执行 `dlc config`。

---

## 提交训练任务

### 4.1 基本命令结构

提交一个 PyTorch 分布式训练任务的核心命令为：

```bash
/path/to/dlc submit pytorchjob \
    --name=<任务名称> \
    --command='<启动命令>' \
    --data_source_uris=<存储挂载列表> \
    --resource_id=<资源组ID> \
    --workspace_id=<工作空间ID> \
    --vpc_id=<VPC ID> \
    --switch_id=<交换机ID> \
    --security_group_id=<安全组ID> \
    --priority=<优先级> \
    --extended_cidrs=<扩展网段> \
    --workers=<节点数> \
    --worker_image=<镜像地址> \
    --worker_cpu=<每节点CPU核数> \
    --worker_memory=<每节点内存> \
    --worker_shared_memory=<共享内存> \
    --worker_gpu=<每节点GPU卡数>
```

### 4.2 完整示例

以下是一个具有完整注释的提交示例。您可以根据实际任务替换 `<...>` 中的内容：

```bash
./dlc submit pytorchjob \
    --name=nice_train \                          # DLC 任务在控制台显示的名称
    --command='source /path/to/conda.sh
conda activate {your_env}
bash ray_dlc_launcher.sh
bash run.sh' \                                 # 任务启动后在容器内执行的命令（支持多行）
    --data_source_uris=cpfs://cpfs-xxx.cn-wulanchabu/.../::/mnt/data/cpfs,oss://pai-xxx.oss-cn-wulanchabu-internal.aliyuncs.com/::/mnt/data/oss \  # 存储挂载路径，逗号分隔
    --resource_id=quotaev2tl4w6aw0 \            # 资源配额 ID（Resource Group）
    --workspace_id=240810 \                     # PAI 工作空间 ID
    --vpc_id=vpc-0jl5rpw5qokp6p2ettip6 \        # VPC 网络 ID
    --switch_id=vsw-0jlmr9rjzed093yr9c0kz \     # vSwitch ID
    --security_group_id=sg-0jl0pd5qaerdj75wmred \  # 安全组 ID
    --priority=9 \                               # 当前 Innovator-Tune GPU 任务约定优先级
    --extended_cidrs="10.1.255.0/29,10.1.255.8/29,10.1.16.0/20" \  # 容器网络扩展 CIDR
    --workers=2 \                                # 使用的节点（Worker）数量
    --worker_image=dsw-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/pai/xxx \  # 容器镜像路径
    --worker_cpu=86 \                            # 每个节点的 CPU 核数
    --worker_memory=1350Gi \                     # 每个节点的内存容量
    --worker_shared_memory=1350Gi \              # 每个节点的共享内存（/dev/shm）容量
    --worker_gpu=8                               # 每个节点的 GPU 卡数（CPU 任务设为 0 或不传）
```

### 4.3 关键参数详解

#### `--command`

- 任务启动后在 **每个 Worker 容器** 内执行的 shell 命令。
- 支持多行字符串，建议用单引号包裹以避免变量提前展开。
- 典型流程：加载 conda → 激活环境 → 执行训练脚本。

#### `--data_source_uris`

- 用于将外部存储挂载到容器内的路径。
- 格式：`{协议}://{存储实例地址}/{路径}::{容器内挂载点}`
- 多个挂载用逗号 `,` 分隔。
- 常见协议：
  - `cpfs://` — CPFS 并行文件系统（适合大数据集、高并发读写）
  - `oss://` — 对象存储 OSS（适合归档、读取为主）
  - `nas://` — NAS 文件系统（适合中小规模数据、代码库）

**本项目当前挂载示例**：

```text
cpfs://cpfs-298fffb575a502fe.cn-wulanchabu/ptc-29f47d9393ad2b16/exp-29f2869e7d984aa6/::/mnt/cpfs,
oss://pai-wlcb-ai-oss.oss-cn-wulanchabu-internal.aliyuncs.com/::/mnt/oss,
nas://292a8d49e93-kgi71.cn-wulanchabu.nas.aliyuncs.com/::/mnt/nas
```

#### `--worker_image`

- 指定 Worker 节点运行的 Docker 镜像。
- 必须使用 **VPC 内网地址** 的镜像仓库（如 `dsw-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/...`），否则节点可能拉取失败。
- 本项目常用镜像示例：
  - `dsw-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/pai/python:3.13.9-gpu-cu129-ubuntu22.04-9e1c8c7e-1764331625`

#### `--priority`

- 任务调度优先级由 PAI/DLC 资源组策略决定；复制脚本时以当前团队脚本约定为准。
- 当前 Innovator-Tune 训练、转换和评测脚本统一使用 `--priority=9`。

#### `--workers`、`--worker_cpu`、`--worker_memory`、`--worker_gpu`

| 参数 | CPU 预处理任务建议 | GPU 训练任务建议 |
|------|-------------------|-----------------|
| `workers` | `1` | 根据分布式策略，如 `1`、`2`、`4` |
| `worker_cpu` | `32` | `86`（当前推荐） |
| `worker_memory` | `128Gi` | `1350Gi`（当前推荐） |
| `worker_shared_memory` | `128Gi` | `1350Gi`（当前推荐） |
| `worker_gpu` | `0`（或不传） | `8` |

> **注意**：对于纯 CPU 任务，建议 **不显式传入 `--worker_gpu`** 或将其设为 `0`，以避免意外占用 GPU 配额。

#### GPU 资源配置

当前 Innovator-Tune 训练/评测任务优先使用 8 卡节点作为调度原子。8 / 16 / 32 卡任务不要改 `worker_gpu`，而是固定 `worker_gpu=8`，通过 `workers=1/2/4` 控制总卡数。

| 用途 | `RESOURCE_ID` | `WORKSPACE_ID` | 推荐镜像 | 备注 |
|------|---------------|----------------|----------|------|
| Innovator-Tune GPU 资源池 | `quotaev2tl4w6aw0` | `240810` | `dsw-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/pai/python:3.13.9-gpu-cu129-ubuntu22.04-9e1c8c7e-1764331625` | 默认 GPU 训练/评测镜像。 |

推荐单节点资源申请保持一致，避免超过物理机可调度余量：

```bash
--worker_cpu=86 \
--worker_memory=1350Gi \
--worker_shared_memory=1350Gi \
--worker_gpu=8 \
--priority=9
```

总卡数映射：

| 总 GPU | `workers` | 每节点 GPU | 说明 |
|--------|-----------|------------|------|
| 8 卡 | `1` | `8` | 单节点任务；也适合 convert / lmms-eval。 |
| 16 卡 | `2` | `8` | 两节点分布式训练。 |
| 32 卡 | `4` | `8` | 四节点分布式训练。 |

多节点 Innovator-Tune SFT / CPT 配置文件中建议保持：

```yaml
gpu_num: 8
nnodes: 0
node_rank: 0
master_addr: ""
master_port: 0
```

DLC 会注入 `WORLD_SIZE`、`RANK`、`MASTER_ADDR`、`MASTER_PORT`，Innovator-Tune 会优先使用这些环境变量。不要通过把 YAML 里的 `gpu_num` 改成 16 或 32 来表达总卡数；总卡数由提交命令的 `workers` 决定。

#### 提交前资源池探测

当前 `dlc` public CLI 不能直接查询每个资源池的精确剩余 CPU / GPU / 内存。提交正式训练前，必须先用目标资源规格提交一个短时空任务做资源池探测：

1. 使用与正式任务完全相同的 `workspace_id`、`resource_id` 或 `worker_spec`、`workers`、`worker_cpu`、`worker_memory`、`worker_shared_memory`、`worker_gpu`、`priority` 和网络 / 挂载参数。
2. 将 `--command` 设置为短时空命令，例如 `sleep 300`，并把 `--job_max_running_time_minutes` 设为较小值，例如 `10`。
3. 提交后观察任务状态。如果几分钟内从 `Queuing` / `Pending` 进入 `Running`，说明该资源池当前可以满足目标规格；应立即 `dlc stop <probe-job-id>` 释放资源，然后再提交真实训练。
4. 如果几分钟内一直停留在 `Queuing` / `Pending`，说明该卡池当前空间不足或调度不可用；停止或删除探测任务，等待资源释放后重新探测。

探测任务必须按正式任务的目标大小申请资源。不要用更小的 `workers`、GPU、CPU 或内存去推断更大训练任务能否调度。

#### `--job_max_running_time_minutes`

- 任务最大运行时间（分钟），超过后系统会自动终止任务。
- 建议根据任务预估时长设置，例如 `1440`（24 小时）。

### 4.4 提交 Data-Juicer RayTaskJob 清洗任务

Data-Juicer 的 Ray 清洗任务使用 `raytaskjob` 类型提交。当前项目约定 DLC 命令行层面的 Worker 资源保持固定，后续只需要替换任务名和 `--command` 中的 YAML 配置路径。

```bash
./dlc submit raytaskjob \
    --name="innovator-dj-rnq-rayjob-$(date +%Y%m%d_%H%M%S)" \
    --command="dj-process --config /mnt/cpfsB/tianleniu/AutoMix/config/data-quality/examples/datajuicer_rnq_ray_clean_20260616.yaml" \
    --resource_id=quotaiag9vumw8oq \
    --workspace_id=240810 \
    --vpc_id=vpc-0jl5rpw5qokp6p2ettip6 \
    --switch_id=vsw-0jlmr9rjzed093yr9c0kz \
    --security_group_id=sg-0jl0pd5qaerdj75wmred \
    --extended_cidrs=10.1.255.0/29,10.1.255.8/29,10.1.16.0/20 \
    --worker_image=dsw-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/pai/data-juicer:1.4.5.2-pytorch2.6-cpu-py310-ubuntu22.04 \
    --worker_cpu=20 \
    --worker_memory=10Gi \
    --worker_shared_memory=16Gi \
    --worker_gpu=0 \
    --workers=1 \
    --priority=9 \
    --job_max_running_time_minutes=30 \
    --region=cn-wulanchabu \
    --endpoint=pai-dlc.cn-wulanchabu.aliyuncs.com
```

可变项只有：

- `--name`：建议保留时间戳，便于在 DLC 控制台区分不同清洗任务。
- `--command`：通常只替换 `--config` 后面的 YAML 路径，例如换成新的 `config/data-quality/examples/*.yaml`。

不要改命令行中的 `--worker_cpu`、`--worker_memory`、`--worker_shared_memory`、`--worker_gpu` 和 `--workers`。如果清洗 YAML 内部声明的 Ray / Data-Juicer 资源较大，只调整 YAML 中的资源配置；DLC 命令行层面的 Worker 资源数仍按上面的固定值提交。

---

## 常用命令速查

除 `submit` 外，`dlc` 客户端还提供任务管理、日志查看等功能。

### 5.1 查看任务列表

```bash
./dlc get job
```

- 列出当前工作空间下的所有 DLC 任务及其状态（Running / Succeeded / Failed / Pending）。
- 可配合 `grep` 过滤，例如：

```bash
./dlc get job | grep fineweb-preprocess
```

### 5.2 周期检查任务状态

长训练提交后不要只依赖人工记忆。建议用 `tmux + sleep` 开一个轻量轮询会话，每隔一段时间记录一次状态；后续任何人接手时都能看日志。

按任务 ID 检查：

```bash
JOB_ID=dlcxxxxxxxxxxxxxx
INTERVAL_SECONDS=1800
tmux new-session -d -s "dlc-watch-${JOB_ID}" "
cd /mnt/cpfsB/tianleniu/AutoMix
while true; do
  date
./dlc get job ${JOB_ID}
  echo
  sleep ${INTERVAL_SECONDS}
done 2>&1 | tee -a /tmp/dlc_watch_${JOB_ID}.log
"
```

当前 Innovator-Tune 任务查询必须显式带乌兰察布 endpoint 和 workspace：

```bash
./dlc get job ${JOB_ID} \
  -w 240810 \
  --region=cn-wulanchabu \
  --endpoint=pai-dlc.cn-wulanchabu.aliyuncs.com \
  --show_detail
```

按任务名前缀检查：

```bash
JOB_PATTERN='sft-sfe-780k'
INTERVAL_SECONDS=1800
tmux new-session -d -s "dlc-watch-${JOB_PATTERN}" "
cd /mnt/cpfsB/tianleniu/AutoMix
while true; do
  date
  ./dlc get job -w 240810 --region=cn-wulanchabu --endpoint=pai-dlc.cn-wulanchabu.aliyuncs.com | grep \"${JOB_PATTERN}\" || true
  echo
  sleep ${INTERVAL_SECONDS}
done 2>&1 | tee -a /tmp/dlc_watch_${JOB_PATTERN}.log
"
```

常用操作：

```bash
tmux ls
tmux attach -t dlc-watch-<job-id-or-pattern>
tmux kill-session -t dlc-watch-<job-id-or-pattern>
tail -f /tmp/dlc_watch_<job-id-or-pattern>.log
```

推荐首次检查间隔为 `1800` 秒（30 分钟）。如果任务长时间停留在 `Queuing` / `Pending`，先查看任务详情和 pod 事件；确认资源池不足时，停止该任务并等待资源释放后重提。

### 5.3 查看任务日志

```bash
./dlc logs <job-name-or-id>
```

- 实时查看正在运行任务的日志输出。
- 对于多 Worker 任务，通常需要指定 Pod 名称（可通过 `./dlc get job` 查看）。

### 5.4 停止任务

```bash
./dlc stop job <job-id> \
  --force \
  --region=cn-wulanchabu \
  --endpoint=pai-dlc.cn-wulanchabu.aliyuncs.com
```

### 5.5 删除任务

```bash
./dlc delete <job-name-or-id>
```

### 5.6 自动补全（可选）

`dlc` 支持类似 `kubectl` 的 Shell 自动补全功能。

**安装 bash-completion（如未安装）**：

```bash
# Linux
sudo yum install bash-completion && source /etc/profile.d/bash_completion.sh

# 或 Debian/Ubuntu
sudo apt-get update && sudo apt-get install bash-completion
```

**启用 dlc 自动补全**：

```bash
source <(./dlc completion bash)
```

此后在命令行输入 `./dlc ` 后连续按两次 `Tab` 键，即可看到可用子命令提示：

```
completion  config      create      delete      get         help        logs        stop        submit
```

---

## 项目中的批量提交实践

本项目在 `scripts/submit_pai_cluster.sh` 中封装了一套完整的批量提交逻辑，用于并行处理 FineWeb-Edu 数据集。

### 6.1 脚本特点

- **分片调度**：将 20 个数据分片（CC-MAIN-*）映射为 20 个独立的 DLC 任务。
- **纯 CPU 规格**：每个任务仅申请 1 节点、32 CPU、128 GiB 内存，不占用 GPU。
- **Dry-Run 模式**：先打印命令，确认无误后再实际提交。
- **防限流**：每次提交间隔 1 秒，避免触发 API 限流。

### 6.2 使用方法

```bash
# 1. 进入项目根目录
cd /mnt/cpfs/tianleniu/Mixture_research

# 2. （推荐）先 Dry Run，检查生成的命令是否正确
bash scripts/submit_pai_cluster.sh --dry-run --range 0 2

# 3. 正式提交前 3 个任务（索引 0 ~ 2）
bash scripts/submit_pai_cluster.sh --range 0 2

# 4. 提交全部 20 个任务（默认范围 0 ~ 19，可在脚本中修改）
bash scripts/submit_pai_cluster.sh
```

### 6.3 脚本中的固定参数

以下参数已根据团队基础设施硬编码在脚本中，通常无需修改：

| 参数 | 值 | 说明 |
|------|-----|------|
| `RESOURCE_ID` | `quotaev2tl4w6aw0` | GPU 资源组 |
| `WORKSPACE_ID` | `240810` | 工作空间 ID |
| `VPC_ID` | `vpc-0jl5rpw5qokp6p2ettip6` | 团队 VPC |
| `SWITCH_ID` | `vsw-0jlmr9rjzed093yr9c0kz` | 团队 vSwitch |
| `SECURITY_GROUP_ID` | `sg-0jl0pd5qaerdj75wmred` | 团队安全组 |
| `EXTENDED_CIDRS` | `10.1.255.0/29,10.1.255.8/29,10.1.16.0/20` | 容器网段 |
| `DATA_SOURCE_URIS` | CPFS + OSS + NAS 三联挂载 | 代码、数据、模型分离存储 |

### 6.4 自定义 Worker 镜像

如果官方镜像有更新，可通过环境变量覆盖：

```bash
export WORKER_IMAGE="dsw-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/pai/python:3.13.9-gpu-cu129-ubuntu22.04-9e1c8c7e-1764331625"
bash scripts/submit_pai_cluster.sh --range 0 0
```

---

## 常见问题与注意事项

### Q1: 执行 `dlc` 时报证书错误？

```text
x509: certificate signed by unknown authority
```

**解决**：更新系统 CA 证书包。

```bash
sudo apt-get update && sudo apt-get install ca-certificates
# 或
sudo yum install ca-certificates
```

### Q2: 任务一直处于 Pending 状态？

- 检查 `--resource_id` 对应的资源组是否还有剩余配额（CPU / GPU / 内存）。
- 正式训练提交前先按“提交前资源池探测”流程提交目标规格空任务；若几分钟内不能进入 `Running`，先停止探测任务，等待资源释放后再重试。
- 检查 `--worker_image` 是否为 VPC 内网地址，公网地址在 DLC 节点可能无法拉取。
- 检查 `--priority` 是否过低，被高优先级任务抢占。

### Q3: 任务容器内看不到挂载的数据？

- 确认 `--data_source_uris` 中的挂载路径与容器内路径（`::` 后的部分）是否正确。
- 确认存储实例的权限是否允许当前账号访问。
- CPFS 挂载通常需要数秒初始化时间，在启动命令开头添加 `sleep 5` 或检查路径存在性：

```bash
--command='ls /mnt/cpfs && ls /mnt/nas && bash run.sh'
```

### Q4: 如何查看已提交任务的详细事件（Events）？

目前命令行客户端不直接提供 Events 查看，建议：

1. 使用 `./dlc get job` 获取任务 ID。
2. 登录 [PAI 控制台](https://pai.console.aliyun.com/) → DLC → 任务列表 → 点击任务名称查看事件流。

---

## 附录：完整参数速查表

| 参数 | 类型 | 示例 | 说明 |
|------|------|------|------|
| `--name` | STRING | `fineweb-preprocess-01` | 任务名称 |
| `--command` | STRING | `'bash run.sh'` | 容器启动命令 |
| `--data_source_uris` | STRING | `cpfs://...::/mnt/cpfs,oss://...::/mnt/oss` | 存储挂载 |
| `--resource_id` | STRING | `quotaev2tl4w6aw0` | 资源组 ID |
| `--workspace_id` | STRING | `240810` | 工作空间 ID |
| `--vpc_id` | STRING | `vpc-0jl5rpw5qokp6p2ettip6` | VPC ID |
| `--switch_id` | STRING | `vsw-0jlmr9rjzed093yr9c0kz` | vSwitch ID |
| `--security_group_id` | STRING | `sg-0jl0pd5qaerdj75wmred` | 安全组 ID |
| `--extended_cidrs` | STRING | `10.1.255.0/29,...` | 扩展网段 |
| `--priority` | INT | `9` | 当前 Innovator-Tune GPU 任务约定优先级 |
| `--workers` | INT | `2` | Worker 节点数 |
| `--worker_image` | STRING | `dsw-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/...` | 容器镜像 |
| `--worker_cpu` | INT | `86` | 每节点 CPU |
| `--worker_memory` | STRING | `1350Gi` | 每节点内存 |
| `--worker_shared_memory` | STRING | `1350Gi` | 每节点共享内存 |
| `--worker_gpu` | INT | `8` | 每节点 GPU |
| `--job_max_running_time_minutes` | INT | `1440` | 最大运行时长（分钟） |

---

*文档维护：Mixture_research 项目*
*最后更新：2026-06-20*
