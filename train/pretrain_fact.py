# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import functools
import gc
import itertools
import json
import os
import re
import shutil
import signal
import sys
import time
import wandb
import queue
import threading
import traceback
from collections import OrderedDict, defaultdict
from concurrent.futures import wait
from contextlib import nullcontext
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import requests
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from internlm.utils.common import assert_current_device_empty
from internlm.utils.execution_time import execution_time_collecter as etc
from mmengine import mkdir_or_exist
from mmengine.dist import master_only
from mmengine.runner import set_random_seed
from mmengine.utils import digit_version, get_git_hash
from mmengine.utils.dl_utils import collect_env
from torch import multiprocessing as mp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.distributed_c10d import ReduceOp
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from xtuner._lite import get_device, get_logger, get_torch_device_module
from xtuner._lite.accelerate import profile_time_and_memory
from xtuner._lite.parallel import setup_parallel
from xtuner._lite.patches import AutoPatch, FSDPConfig, patch_default_plan
from xtuner._lite.patches.torch import dispatch_torch_fsdp_param
from xtuner._lite.utils.misc import XTUNER_DETERMINISTIC

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers import logging as transformers_logging
from xpuyu.modelings import register_remote_code, replace_model_type_from_cfg
from xpuyu.ops.htod_streams import set_htod_streams
from xpuyu.patches import register_patches
from xpuyu.utils.misc import (
    LoadWoInit,
    calculate_model_parameters,
    count_gmm_grad_none,
    rank0_first,
    record_git_info,
    safe_register_signal_handler,
)
from xpuyu.utils.profile import memory_snapshot, torch_profiling
from xpuyu.utils.save_checkpoint_utlls import save_dcp_checkpoint_async
from xpuyu.utils.setup_moe import setup_moe


assert_current_device_empty()

with etc.collect_execute_time("import_time"):
    from internlm.core.context import global_context as gpc
    from internlm.data.build_dataloader import (
        build_train_loader_with_data_type,
    )
    from internlm.data.train_state import get_train_state
    from internlm.data.utils import get_lang_subset_types
    from internlm.initialize import initialize_distributed_env
    from internlm.train.pipeline import load_new_batch_with_train_state
    from internlm.utils.common import (
        catch_error_node,
    )


gc.disable()
logger = get_logger()

DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


def log_format(rank, debug=False):
    formatter = f"[XTuner][RANK {rank}]"
    formatter += "[{time:YYYY-MM-DD HH:mm:ss}][<level>{level}</level>]"

    if debug:
        formatter += "[<cyan>{name}</cyan>:"
        formatter += "<cyan>{function}</cyan>:"
        formatter += "<cyan>{line}</cyan>]"

    formatter += " <level>{message}</level>"
    return formatter


def send_to_feishu(web_hook, msg):
    header = {"Content-Type": "application/json;charset=UTF-8"}

    body = {"msg_type": "text", "content": {"text": f'<at user_id="all">所有人</at>{msg}'}}

    try:
        requests.post(url=web_hook, json=body, headers=header, timeout=1)
    except requests.exceptions.RequestException:
        pass


def record_wandb(wandb_kargs, queue):
    # Initialize the WandB run
    wandb.init(**wandb_kargs)
    i = 0
    while True:
        if not queue.empty():
            tag, value, step = queue.get()
            if tag == "over":
                wandb.join()
                queue.put(("over", 0, 0))
                break
            wandb.log({tag: value}, step=step)
            i += 1
        else:
            time.sleep(0.01)


class WandbWrapper:
    def __init__(
        self,
        project_name="internlm2-1_8b",
        entity=None,
        name="",
        queue_size=3000,
        dataset_types=[],
        only_rank0=True,
    ):
        if only_rank0 and dist.get_rank() != 0:
            self.queue = None
            self.thread = None
        else:
            wandb_kargs = dict(
                project=project_name,
                entity=entity,
                name=name,  # You can use name as run name
            )
            ctx = mp.get_context("spawn")
            self.queue = ctx.Queue(maxsize=queue_size)
            self.thread = ctx.Process(target=record_wandb, args=(wandb_kargs, self.queue))
            self.thread.start()
        self.dataset_types = dataset_types + ["undefined"]  # TODO: Check this mapping

    def qsize(self):
        if self.queue is not None:
            return self.queue.qsize()
        else:
            return 0

    def add_scalar(
        self,
        tag,
        scalar_value,
        global_step=None,
        new_style=False,
        double_precision=False,
        reduce_op=None,
    ):
        if reduce_op is not None:
            if isinstance(scalar_value, torch.Tensor):
                scalar_value = scalar_value.detach().clone().cuda()
            else:
                scalar_value = torch.tensor(scalar_value).cuda()
            dist.all_reduce(scalar_value, op=reduce_op)
            scalar_value = scalar_value.item()

        # Put the data in the queue to be logged by the thread
        if self.thread is not None:
            self.queue.put((tag, scalar_value, global_step), block=False)

    def add_train_dynamics(self, loss, balancing_loss, z_loss, steps):
        # ReduceOp.AVG 聚合多卡的记录数据
        self.add_scalar(
            "train_loss/mean_loss", loss, global_step=steps, reduce_op=ReduceOp.AVG
        )
        self.add_scalar(
            "train_loss/max_loss", loss, global_step=steps, reduce_op=ReduceOp.MAX
        )
        self.add_scalar(
            "train_loss/balancing_loss", balancing_loss, global_step=steps,
        )
        self.add_scalar(
            "train_loss/z_loss", z_loss, global_step=steps,
        )

    def add_optimize_info(self, grad_norm, train_state, cur_lr, steps):
        self.add_scalar(
            "optimize/grad_norm", grad_norm, global_step=steps, reduce_op=ReduceOp.AVG
        )
        self.add_scalar(
            "optimize/inf_nan_skip_batches",
            train_state.inf_nan_skip_batches,
            global_step=steps,
            reduce_op=ReduceOp.AVG,
        )
        """增加一行记录实时学习率"""
        self.add_scalar(
            "optimize/learning_rate", cur_lr, global_step=steps, reduce_op=ReduceOp.AVG
        )

    def add_data_infos(self, batch, train_state, step):
        # tokens for classes
        type_ids = batch[0]["type_ids"]  # B L
        type_ids[type_ids == -1] = len(self.dataset_types) - 1
        count = torch.bincount(
            type_ids.flatten(), minlength=len(self.dataset_types))
        count = dict(
            (f"{self.dataset_types[i]}", v) for i, v in enumerate(count.tolist())
        )
        for k, v in count.items():
            self.add_scalar("data_tokens/" + k, v, step,
                            reduce_op=ReduceOp.AVG)

        # epochs for subsets
        used_epochs = train_state.data_state_dict["used_epochs"]
        for file_name, e in used_epochs.items():
            self.add_scalar(
                # 不要对 items 设置 ReduceOp.AVG, 大概率卡死
                # 更新：应该还是可以设置 ReduceOp.SUM
                f"data_subset_epochs/{file_name}",
                e,
                step,
                ReduceOp.SUM,
            )  # only in rank 0

    def add_speed_info(self, tgs, e2e_tgs, step):
        self.add_scalar("speed/tgs", tgs, step, reduce_op=ReduceOp.AVG)
        self.add_scalar("speed/e2e_tgs", e2e_tgs, step, reduce_op=ReduceOp.AVG)
        self.add_scalar("speed/tb_qsize", self.qsize(), step, reduce_op=None)


def has_metadata(path, check_dir_name=("model", "optimizer", "others")):
    if not os.path.isdir(path):
        return False

    has_meta = False
    for dir_name in check_dir_name:
        if os.path.exists(os.path.join(path, dir_name)):
            has_meta = os.path.exists(
                os.path.join(path, dir_name, ".metadata"))
            if not has_meta:
                break
        else:
            has_meta = False
            break
    return has_meta


def record_tensorboard(tensorboard_kargs, queue):
    writer = SummaryWriter(**tensorboard_kargs)
    i = 0
    while True:
        if not queue.empty():
            tag, value, step = queue.get()
            if tag == "over":
                writer.close()
                break
            writer.add_scalar(tag, value, step)
            i += 1
        else:
            time.sleep(0.01)


class SummaryWriterWrapper(SummaryWriter):
    def __init__(
        self,
        # tensorboard args
        log_dir=None,
        comment="",
        purge_step=None,
        max_queue=10,
        flush_secs=120,
        filename_suffix="",
        # others
        dataset_types=[],
        queue_size=3000,
        only_rank0=True,
    ):
        if only_rank0 and dist.get_rank() != 0:
            self.queue = None
            self.thread = None
        else:
            tensorboard_kargs = dict(
                log_dir=log_dir,
                comment=comment,
                purge_step=purge_step,
                max_queue=max_queue,
                flush_secs=flush_secs,
                filename_suffix=filename_suffix,
            )
            ctx = mp.get_context("spawn")
            self.queue = ctx.Queue(maxsize=queue_size)
            self.thread = ctx.Process(target=record_tensorboard, args=(tensorboard_kargs, self.queue))
            self.thread.start()
        self.dataset_types = dataset_types + ["undefined"]  # TODO: Check this mapping

    def qsize(self):
        if self.queue is not None:
            return self.queue.qsize()
        else:
            return 0

    def add_scalar(
        self,
        tag,
        scalar_value,
        global_step=None,
        walltime=None,
        new_style=False,
        double_precision=False,
        reduce_op=None,
    ):
        if reduce_op is not None:
            scalar_value = torch.tensor(scalar_value).cuda()
            dist.all_reduce(scalar_value, op=reduce_op)
            scalar_value = scalar_value.item()
        if self.thread is not None:
            self.queue.put((tag, scalar_value, global_step), block=False)

    # def add_train_dynamics(self, reduced_llm_loss, reduced_moe_loss, unreduced_loss, correct_preds, batch, steps):
    #     self.add_scalar("train_loss/reduced_llm_loss", reduced_llm_loss, global_step=steps)
    #     self.add_scalar("train_loss/reduced_moe_loss", reduced_moe_loss, global_step=steps)

    def add_optimize_info(self, grad_norm, train_state, steps):
        self.add_scalar("optimize/grad_norm", grad_norm, global_step=steps)
        self.add_scalar(
            "optimize/inf_nan_skip_batches",
            train_state.inf_nan_skip_batches,
            global_step=steps,
        )

    def add_data_infos(self, batch, train_state, step):
        # tokens for classes
        type_ids = batch[0]["type_ids"]  # B L
        type_ids[type_ids == -1] = len(self.dataset_types) - 1
        count = torch.bincount(type_ids.flatten(), minlength=len(self.dataset_types))
        count = {f"{self.dataset_types[i]}": v for i, v in enumerate(count.tolist())}
        for k, v in count.items():
            self.add_scalar("data_tokens/" + k, v, step)

        # epochs for subsets
        used_epochs = train_state.data_state_dict["used_epochs"]
        for file_name, e in used_epochs.items():
            self.add_scalar(f"data_subset_epochs_rank0/{file_name}", e, step, reduce_op=None)  # only in rank 0

        self.add_scalar("num_consumed_tokens", train_state.num_consumed_tokens, step, reduce_op=None)

    def add_speed_info(self, tgs, e2e_tgs, step):
        self.add_scalar("speed/tgs", tgs, step, reduce_op=None)
        self.add_scalar("speed/e2e_tgs", e2e_tgs, step, reduce_op=None)
        self.add_scalar("speed/tb_qsize", self.qsize(), step, reduce_op=None)

    def add_moe_info(self, model_level_info, per_layer_info, step):
        # model info
        for key, value in model_level_info.items():
            self.add_scalar(f"moe/{key}", value, step)

        # per layer info
        for key, value in per_layer_info.items():
            for layer_id, v in enumerate(value):
                self.add_scalar(f"moe_{key}/{layer_id}", v, step)

    def close(self):
        if self.queue is not None:
            self.queue.put(("over", 0, 0))


@rank0_first
def build_config(args, new_llm_cfg):
    llm_cfg = AutoConfig.from_pretrained(args.llm, **new_llm_cfg)
    return llm_cfg


def build_llm_model(args, config, dtype=torch.float32):
    if args.load_pretrain:
        with LoadWoInit():
            llm = AutoModelForCausalLM.from_pretrained(
                args.llm,
                config=config,
                torch_dtype=dtype,
                attn_implementation=config.attn_implementation,
                device_map="meta",
            )
    else:
        llm = AutoModelForCausalLM.from_config(
            config=config, torch_dtype=dtype, attn_implementation=config.attn_implementation
        )

    # Ensure all numerical values in the optimizer are fp32.
    # FSDP will use low precision during forward.
    llm.to(dtype)
    llm.config.use_cache = False

    return llm


@torch.no_grad()
def update_bias(model, total_expert_counts_pre_iter, expected_loads, bias_update_speed):
    """Implementation for the following paper:
    Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts
    https://arxiv.org/abs/2408.15664

    TODO: refactor it later.
    """
    first_k_dense_replace = model.config.first_k_dense_replace
    n_layer, n_routed_experts = total_expert_counts_pre_iter.size()

    for i_layer in range(n_layer):
        # 前 l 层是 mlp 层，跳过
        e_score_correction_bias = model.model.layers[first_k_dense_replace + i_layer].mlp.gate.e_score_correction_bias
        expected_load = expected_loads[i_layer]
        current_loads = total_expert_counts_pre_iter[i_layer]

        load_diff = current_loads - expected_load
        update_mask = load_diff != 0  # 只更新需要调整的专家
        updates = torch.where(load_diff > 0, -bias_update_speed, bias_update_speed) * update_mask.float()

        e_score_correction_bias.add_(updates)


def parse_args():
    parser = argparse.ArgumentParser(description="Train LLM")

    model_args = parser.add_argument_group("model", "Model Related Settings")
    model_args.add_argument("--llm", help="repo id or local path of the model")
    model_args.add_argument("--internlm-cfg", help="interntrain config file")
    model_args.add_argument("--llm-cfg", help="model config file")
    model_args.add_argument("--load-pretrain", action="store_true")
    model_args.add_argument(
        "-t", "--tokenizer", help=("repo id or local path of the tokenizer. Defaults to the same as `model`")
    )
    model_args.add_argument(
        "--dtype",
        default="auto",
        choices=["fp16", "bf16", "auto"],
        help=(
            "the dtype of the model forward. When set to 'auto', it will "
            "automatically determine whether bf16 is available, "
            "prioritizing the use of bf16."
        ),
    )

    model_args.add_argument(
        "--selective-recompute",
        default=1.0,
        type=float,
        help=(
            "the ratio of re-computation for transforemer layers. "
            "The maximum is 1; the larger the value, the less memory "
            "required for training. The default is 1, meaning all layers "
            "need to be re-computated."
        ),
    )
    model_args.add_argument("--compile", action="store_true", help=(""))
    model_args.add_argument("--cpu-offload", action="store_true", help=(""))
    model_args.add_argument("--sp-size", type=int, default=1, help="")
    model_args.add_argument("--tp-size", type=int, default=1, help="")
    model_args.add_argument("--ep-size", type=int, default=1, help="")
    model_args.add_argument("--intra-layer-micro-batch", type=int, default=1)

    optim_args = parser.add_argument_group("optim", "Optim Related Settings")

    optim_args.add_argument("--lr", default=4e-5, type=float, help="learning rate.")
    optim_args.add_argument("--lr-min", default=6e-6, type=float, help="min learning rate.")
    optim_args.add_argument("--wd", default=0.01, type=float, help="weight decay.")
    optim_args.add_argument("--max-grad-norm", default=1, type=float, help="gradient clipping")
    optim_args.add_argument(
        "--warmup-ratio",
        default=0.03,
        type=float,
        help=("the proportion of training steps for learning rate warm-up in relation to the total training steps."),
    )
    optim_args.add_argument("--adam-beta1", default=0.9, type=float, help="adam beta1")
    optim_args.add_argument("--adam-beta2", default=0.95, type=float, help="adam beta2")
    optim_args.add_argument("--adam-epsilon", default=1e-8, type=float, help="adam eps")

    parser.add_argument("-c", "--config", default=None)
    parser.add_argument("--work-dir", default="work_dirs", help="the dir to save logs and checkpoints")
    parser.add_argument("--feishu-webhook", default=None, help="Webhook of Feishu Group Chat Bot")
    parser.add_argument("--feishu-interval", default=100, type=int, help="feishu interval")
    parser.add_argument("--log-wandb", action="store_true")
    parser.add_argument("--wandb-project-name", type=str, default="tmp")
    parser.add_argument("--wandb-run-name", type=str, default="tmp")
    parser.add_argument("--gc-interval", default=100, type=int)

    parser.add_argument(
        "--checkpoint-interval",
        default=-1,
        type=float,
        help=(
            "how many steps to save a checkpoint; it can be a floating "
            "point number less than 1, or an integer greater than or equal "
            "to 1. When it's a floating point, it will be multiplied by the "
            "total number of training steps."
        ),
    )
    parser.add_argument(
        "--snapshot-interval",
        default=0,
        type=float,
        help=("how many steps to save a snapshot checkpoint; 0 is disable"),
    )
    parser.add_argument(
        "--hf-interval",
        default=-1,
        type=float,
        help=(
            "how many steps to save a hf model; it can be a floating "
            "point number less than 1, or an integer greater than or equal "
            "to 1. When it's a floating point, it will be multiplied by the "
            "total number of training steps."
        ),
    )
    parser.add_argument("--checkpoint-max-keep", default=2, type=int, help=("Maximum number of saved checkpoints。"))
    parser.add_argument(
        "--checkpoint-drop-optimizer",
        action="store_true",
        help=(
            "only model parameters are saved when saving a checkpoint. "
            "This can significantly reduce the size of checkpoint files, "
            "but the saved checkpoints cannot be resumed."
        ),
    )
    parser.add_argument(
        "--checkpoint-drop-model",
        action="store_true",
        help=(
            "only model parameters are saved when saving a checkpoint. "
            "This can significantly reduce the size of checkpoint files, "
            "but the saved checkpoints cannot be resumed."
        ),
    )
    parser.add_argument("--global-batch-size", type=int, default=0, help="global batch size")
    parser.add_argument("--log-interval", default=1, type=int, help="log interval")
    parser.add_argument("--resume", action="store_true", help="latest checkpoint path to be resumed.")
    parser.add_argument("--resume-from", type=str, help="specify checkpoint path to be resumed from.")
    parser.add_argument("--skip-resume-model", action="store_true", help="skip model when resume")
    parser.add_argument("--skip-resume-optimizer", action="store_true", help="skip optimizer when resume")
    parser.add_argument("--skip-resume-schedule", action="store_true", help="skip schedule when resume")
    parser.add_argument("--skip-resume-dataset", action="store_true", help="skip dataset when resume")
    parser.add_argument("--seed", type=int, default=0, help="random seed for the training")
    parser.add_argument("--debug", action="store_true", help="Set logger level to `DEBUG`")
    parser.add_argument(
        "--tracking", type=str, choices=["json"], default=None, help="Set the experiment tracking backend"
    )
    parser.add_argument("--use-fa3", action="store_true", help="to use flash-attention-3")
    parser.add_argument("--use-deepep", action="store_true", help="to use deepep")
    parser.add_argument("--is-decay", action="store_true", help="to decay lr")
    parser.add_argument("--tensorboard", action="store_true", help="tensorboard log dir")
    parser.add_argument("--port", type=int, default=8888, help="port")
    parser.add_argument("--seq-length", type=int, default=-1, help=("The seq length in each fwd-bwd."))
    parser.add_argument("--enable-mem-profile", action="store_true", help=(""))
    parser.add_argument("--enable-torch-profile", action="store_true", help=(""))
    parser.add_argument("--profile-steps", type=int, nargs="*", default=[10], help="")
    parser.add_argument("--enable-fp8-opt", action="store_true", help="to use float8 opt")
    parser.add_argument("--enable-fp8", action="store_true", help="to use float8 training")
    parser.add_argument("--scaling-granularity-gemm", default="tensorwise")
    parser.add_argument("--scaling-granularity-grouped-gemm", default="tilewise")
    parser.add_argument("--bias-update-speed", default=0.001, type=float, help="only for deepseekv3")
    parser.add_argument("--disable-global-average", action="store_true")
    parser.add_argument(
        "--topk-method",
        choices=["noaux_tc", "greedy"],
        default="greedy",
        help="dsv3 模型的路由方式，"
        "xpuyu 默认使用 greedy 的路由方式而非官方的 noaux_tc，使用 greedy 路由的情况下默认会把配置文件中的"
        "`topk_group` 和 `n_group` 设置成一样，实现在 `noaxu_tc` 路由代码下的等价 greedy 路由，方便适配下游推理引擎。"
        "注意，目前该参数只在 dsv3 模型下生效",
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="开启 autoresume 时，--resume 的优先级会高于 --resume-from，会优先加载 work-dir 下保存的 checkpoint",
    )
    args = parser.parse_args()
    return args


def is_interval(step, total_steps, interval):
    return (step + 1) % interval == 0 or (step + 1) == total_steps


def find_latest_timestamp(work_dir):
    # Initialize variables to keep track of the latest timestamp and its corresponding directory
    latest_timestamp = None

    # Iterate over all files and directories in the specified directory
    for entry in os.listdir(work_dir):
        full_path = os.path.join(work_dir, entry)

        # Check if the entry is a directory
        if os.path.isdir(full_path):
            try:
                # Try to interpret the directory name as a timestamp
                timestamp = datetime.strptime(entry, "%Y%m%d%H%M%S")

                # Update the latest timestamp and directory if this one is more recent
                if latest_timestamp is None or timestamp > latest_timestamp:
                    latest_timestamp = timestamp
            except ValueError:
                # If conversion fails, skip this entry
                continue

    if latest_timestamp is not None:
        latest_timestamp = latest_timestamp.strftime("%Y%m%d%H%M%S")

    return latest_timestamp


def find_checkpoints(directory, prefix="ckpt"):
    if prefix == "ckpt":
        pattern = r"^ckpt-(\d+)$"
    elif prefix == "hf":
        pattern = r"^hf-(\d+)$"
    elif prefix == "snapshot":
        pattern = r"^snapshot-(\d+)$"
    else:
        raise ValueError

    all_folders = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]

    checkpoints = []
    for folder in all_folders:
        match = re.match(pattern, folder)
        if match:
            # 将文件夹名和匹配到的数字转换为整数并存储为元组
            checkpoints.append((folder, int(match.group(1))))

    checkpoints.sort(key=lambda x: x[1])

    return [os.path.join(directory, folder[0]) for folder in checkpoints]


def has_router_or_aux(config):
    return getattr(config, "output_router_logits", False) or getattr(config, "seq_aux", False)


def conditional_logger(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        enable_flag = args[0].feishu_webhook
        # Only enable error capture mode when feishu alarm is enabled
        if enable_flag is not None:
            return logger.catch(func)(*args, **kwargs)
        else:
            return func(*args, **kwargs)

    return wrapper


@conditional_logger
def pretrain(args):
    ###########################################################################
    #                           1. Environment                                #
    ###########################################################################
    # DCP checkpoint planning can spend tens of minutes in shape validation for
    # large FSDP jobs. This patch skips that validation to keep checkpoint save
    # latency acceptable; checkpoint integrity should be verified during resume
    # or evaluation.
    patch_default_plan()
    if args.enable_fp8:
        # Support cases where param.numel() is not evenly divided by num_gpus
        dispatch_torch_fsdp_param()

    with etc.collect_execute_time("init_comm_time"):
        catch_error_node(initialize_distributed_env)(
            config=args.internlm_cfg,
            launcher="torch",
            master_port=args.port,
            seed=args.seed,
            old_config=True,
        )

    args.total_steps = gpc.config.data.total_steps
    assert hasattr(gpc, "config") and gpc.config is not None

    register_remote_code()
    register_patches()
    setup_parallel()
    if XTUNER_DETERMINISTIC:
        torch.use_deterministic_algorithms(True, warn_only=True)
    set_htod_streams(args.intra_layer_micro_batch)

    # Initialize MoE process groups before model construction.
    setup_moe(args.ep_size)
    set_random_seed(args.seed)

    if args.use_fa3:
        # Transformers does not expose the Hopper FA3 kernel here, so wire in
        # flash_attn_interface explicitly when FA3 is requested.
        import flash_attn_interface

        import transformers.modeling_flash_attention_utils

        transformers.modeling_flash_attention_utils.flash_attn_varlen_func = (
            flash_attn_interface.flash_attn_varlen_func
        )
        logger.info("Flash attention 3 Enabled!")

    rank = dist.get_rank()

    if args.resume:
        mkdir_or_exist(args.work_dir)
        timestamp = find_latest_timestamp(args.work_dir)

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    else:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    objects = [timestamp]
    dist.broadcast_object_list(objects, src=0)
    timestamp = objects[0]

    args.work_dir = os.path.join(args.work_dir, timestamp)
    mkdir_or_exist(args.work_dir)

    if rank == 0:
        record_git_info(args.work_dir)

    log_file = os.path.join(args.work_dir, f"rank{rank}.log")
    dataset_types, dataset_subset_types = get_lang_subset_types(gpc.config.data.train_folder)

    logger.remove()
    # Change the log format printed in the terminal
    lvl = "DEBUG" if args.debug else "INFO"
    logger.add(sys.stderr, level=lvl, format=log_format(rank, args.debug))
    # Change the format saved in the log file
    logger.add(log_file, format=log_format(rank), backtrace=True, catch=True)

    if args.feishu_webhook:

        def log_handler(record):
            if record["level"].name == "WARNING":
                if rank == 0:
                    send_to_feishu(args.feishu_webhook, f"[WARNING] {record['message']}\n{args.work_dir}")
            elif record["level"].name == "TRACE":
                if rank == 0:
                    send_to_feishu(args.feishu_webhook, f"[TRACE] {record['message']}\n{args.work_dir}")
            elif record["level"].name == "ERROR":
                send_to_feishu(
                    args.feishu_webhook,
                    f"[ERROR][{rank}] 任务失败\n{args.work_dir}。错误信息： {record.get('exception', '')}",
                )

        def signal_term_handler(signum, frame):
            send_to_feishu(
                args.feishu_webhook,
                f"[ERROR][{rank}] 任务失败\n{args.work_dir}。错误信息： {traceback.format_stack(frame)}",
            )

        logger.add(sys.stderr, level="TRACE", filter=log_handler, catch=True)

        logger.trace("任务开始")
        safe_register_signal_handler(signal_term_handler, signal.SIGTERM)

    if rank == 0:
        env = collect_env()
        import xtuner

        import transformers

        env["Transformers"] = transformers.__version__
        env["XTuner"] = f"{xtuner.__version__}+{get_git_hash(digits=6)}"
        runtime_env = OrderedDict()
        runtime_env.update(env)
        runtime_env["Seed"] = args.seed
        runtime_env["World Size"] = dist.get_world_size()
        # runtime_env['Distributed launcher'] = dist_launcher

        runtime_env_info = "\n    " + "\n    ".join(f"{k}: {v}" for k, v in runtime_env.items())
        dash_line = "-" * 60
        logger.info("\n" + dash_line + "\nRuntime environment:" + runtime_env_info + "\n" + dash_line + "\n")
    # -------------------    Environment  End  ------------------------------ #
    ###########################################################################
    #                          3. FSDP                                        #
    ###########################################################################
    if args.dtype == "auto":
        args.dtype = "bf16" if DEVICE_MODULE.is_bf16_supported() else "fp16"

    if args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "bf16":
        if DEVICE_MODULE.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            raise RuntimeError("The device does not support `bf16`, please set `dtype` to `fp16`.")
    else:
        raise RuntimeError(f"`dtype` only supports `fp16`, `bf16` or `auto`, but found {args.dtype}.")

    if args.ep_size == 1:
        assert args.intra_layer_micro_batch == 1, (
            "When ep_size=1, the intra_layer_micro_batch parameter is ineffective and must be set to 1."
        )

    if args.compile:
        torch._dynamo.config.cache_size_limit = 128

    new_llm_cfg = {}
    if not args.load_pretrain:
        new_llm_cfg = args.llm_cfg
        if new_llm_cfg is not None:
            with open(new_llm_cfg) as f:
                new_llm_cfg = json.load(f)
            assert isinstance(new_llm_cfg, dict)
        else:
            new_llm_cfg = {}
    else:
        logger.info("Loading pretrain model... Ignore the llm_cfg file.")

    llm_cfg = build_config(args, new_llm_cfg)
    llm_cfg = replace_model_type_from_cfg(args.llm, llm_cfg, new_llm_cfg)
    llm_cfg.use_cache = False
    llm_cfg.torch_dtype = dtype
    llm_cfg.attn_implementation = "flash_attention_2"

    # Runtime attributes consumed by local patched model implementations.
    llm_cfg.micro_forward = args.intra_layer_micro_batch > 1
    llm_cfg.ep_size = args.ep_size
    llm_cfg.debug = args.debug
    llm_cfg.use_deepep = args.use_deepep
    # Keep this flag on the model config because the current xtuner path reads it there.
    llm_cfg.skip_checkpoint = not args.load_pretrain

    if hasattr(llm_cfg, "quantization_config"):
        # 无论原来的量化配置是什么，我们用 tile-wise fp8 训练后都应该存成 tile-wise fp8 的量化配置
        # 如果存成 fp8 格式的 hf model，在 save_pretrained 接口里会强行写入对应的 quantization_config
        # 无论是否使用 fp8 训练，都需要把 quantization_config 删除掉，否则 model 中可能会有无法训练的 FP8Linear module
        del llm_cfg.quantization_config

    if (
        hasattr(llm_cfg, "topk_method")
        and hasattr(llm_cfg, "topk_group")
        and hasattr(llm_cfg, "n_group")
        and args.topk_method == "greedy"
    ):
        llm_cfg.topk_group = llm_cfg.n_group

    with torch.device("meta"):
        transformers_logging.set_verbosity_error()
        llm = build_llm_model(args, llm_cfg)
        transformers_logging.set_verbosity_warning()

    fsdp_config = FSDPConfig(
        ep_size=args.ep_size,
        tp_size=args.tp_size,
        sp_size=args.sp_size,
        reshard_after_forward=True,
        cpu_offload=args.cpu_offload,
        reduce_dtype=dtype,
        param_dtype=dtype,
        torch_compile=args.compile,
        recompute_ratio=args.selective_recompute,
        enable_fp8=args.enable_fp8,
        scaling_granularity_gemm=args.scaling_granularity_gemm,
        scaling_granularity_grouped_gemm=args.scaling_granularity_grouped_gemm,
    )

    with profile_time_and_memory("[Patch Model Init]"):
        patched_llm = AutoPatch.from_causal_lm(llm, fsdp_config)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.llm, trust_remote_code=True)
    except:  # noqa: E722
        tokenizer = None

    ###########################################################################
    #                     replace config                                     #
    ###########################################################################
    dp_size = patched_llm.data_parallel_mesh.size()
    dp_mesh = patched_llm.data_parallel_mesh
    dp_rank = dp_mesh.get_local_rank()

    sp_mesh = patched_llm.sequence_parallel_mesh
    tp_mesh = patched_llm.tp_mesh

    if args.ep_size == 1:
        assert args.intra_layer_micro_batch == 1, (
            "When ep_size=1, the intra_layer_micro_batch parameter is ineffective and must be set to 1."
        )
    assert int(args.intra_layer_micro_batch) >= 1, (
        "The `intra_layer_micro_batch` should be greater than or equal to 1."
    )

    # ============= The following logic is very important; please verify it carefully. ============= #
    if args.global_batch_size == 0:
        logger.info(
            "The global_batch_size is set to 0, which will default to "
            "using the internal automatic calculation logic of interntrain. "
            "Please ensure that this is correct on your own."
        )

    else:
        gpc.config.data.global_batch_size = args.global_batch_size
        step_batch_size_without_seqlen = gpc.config.data.micro_bsz * gpc.config.data.seq_len * dp_size
        assert gpc.config.data.global_batch_size % step_batch_size_without_seqlen == 0
        gpc.config.data.gradient_accumulation = gpc.config.data.global_batch_size // step_batch_size_without_seqlen
        gpc.config.data.micro_num = gpc.config.data.gradient_accumulation
        gpc.config.data.batch_size = gpc.config.data.gradient_accumulation

    # =========================================================================================== #
    if args.seq_length == -1:
        args.seq_length = gpc.config.data.seq_len * gpc.config.data.micro_bsz
        args.iters_per_step = gpc.config.data.gradient_accumulation
        bs_per_iter = 1

        # (6,4k) intra_layer_micro_batch=2 -> bs_per_iter=2，梯度累加变成 3, 一次运行 (2,4k)
        #  (6,4k) intra_layer_micro_batch=3 -> bs_per_iter=3，梯度累加变成 2, 一次运行 (3,4k)
        # 在这个设置下，一次 forward shape 是 (args.intra_layer_micro_batch, 4k),不会变成 (args.intra_layer_micro_batch, 8k)
        # 如果想变成 8k，则需要指定 args.seq_length=8k，这样才能和之前逻辑对齐
        if args.intra_layer_micro_batch > 1:
            assert args.iters_per_step % args.intra_layer_micro_batch == 0, (
                "The `intra_layer_micro_batch` should be a divisor of `gradient_accumulation`."
            )
            bs_per_iter = args.intra_layer_micro_batch
            args.iters_per_step = args.iters_per_step // args.intra_layer_micro_batch

        assert args.iters_per_step >= 1, (
            f"The args.intra_layer_micro_batch[{args.intra_layer_micro_batch}] is set incorrectly. Please reset it."
        )
    else:
        assert args.seq_length % (gpc.config.data.seq_len * gpc.config.data.micro_bsz) == 0, (
            f"args.seq_length = {args.seq_length}, gpc.config.data.seq_len = {gpc.config.data.seq_len}, gpc.config.data.micro_bsz = {gpc.config.data.micro_bsz}"
        )
        bs_per_iter = args.seq_length // (gpc.config.data.seq_len * gpc.config.data.micro_bsz)
        args.iters_per_step = gpc.config.data.gradient_accumulation // bs_per_iter

        # 假设外部设置为 (4,2048) 希望采用 4096 长度训练
        # 那么开始 bs_per_iter=2，gradient_accumulation=2
        # 如果再次设置 args.intra_layer_micro_batch=2，那么 bs_per_iter=4, 2，gradient_accumulation=1
        # 同时在后面处理会自动变成一次 forward 为 (2,4096)
        if args.intra_layer_micro_batch > 1:
            args.iters_per_step = args.iters_per_step // args.intra_layer_micro_batch
            bs_per_iter *= args.intra_layer_micro_batch

        assert args.iters_per_step >= 1, f"The args.seq_length[{args.seq_length}] is set incorrectly. Please reset it."

    logger.info(args)
    logger.info(gpc.config.data)

    with profile_time_and_memory("[FSDP]"):
        # TODO: The pre-training doesn't currently need this variable;
        #  the reset is just to avoid errors.
        patched_llm._fsdp_config.max_length = args.seq_length

        patched_llm.fully_shard()
        if dist.get_rank() == 0:
            logger.info(patched_llm.patched_model)

    calculate_model_parameters(patched_llm.patched_model, patched_llm.patched_model.config)

    # print(patched_llm.patched_model)
    # exit()

    gc.collect()
    # --------------------------    FSDP  End  ------------------------------ #
    # --------------------------    DataLoader  ------------------------------ #
    logger.info(f"data_rank: {dp_rank}, data_world_size: {dp_size}")

    start_load_data_t = time.time()
    with etc.collect_execute_time("load_data_time"):
        train_dl = build_train_loader_with_data_type(
            data_cfg=gpc.config.data,
            data_rank=dp_rank,
            data_world_size=dp_size,
        )
    train_state = get_train_state(train_dl)

    gc.collect()

    load_data_cost_time = time.time() - start_load_data_t
    logger.info(f"[Dataset & Dataloader] Cost {load_data_cost_time:.2f}s")
    ###########################################################################
    #                      4. Optimizer & Scheduler                           #
    ###########################################################################
    if args.enable_fp8_opt:
        from torchao.optim import AdamFp8

        optimizer = AdamFp8(
            patched_llm.trainable_parameters(),
            lr=args.lr,
            weight_decay=args.wd,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
        )
    else:
        optimizer = AdamW(
            patched_llm.trainable_parameters(),
            lr=args.lr,
            weight_decay=args.wd,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
        )

    iters_per_step = args.iters_per_step
    total_steps = args.total_steps

    if args.checkpoint_interval == -1:
        checkpoint_interval = total_steps
    elif args.checkpoint_interval < 1:
        checkpoint_interval = int(total_steps * args.checkpoint_interval)
    else:
        checkpoint_interval = int(args.checkpoint_interval)

    if args.hf_interval == -1:
        hf_interval = total_steps
    elif args.hf_interval < 1:
        hf_interval = int(total_steps * args.hf_interval)
    else:
        hf_interval = int(args.hf_interval)

    if args.warmup_ratio < 1:
        warmup_steps = int(args.warmup_ratio * total_steps)
    else:
        warmup_steps = int(args.warmup_ratio)

    def warmup_fn(x):
        return x / warmup_steps if x < warmup_steps else 1

    warmup_scheduler = LambdaLR(optimizer, warmup_fn)

    # cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=args.lr_min)
    lr_min = args.lr_min if args.is_decay else args.lr
    linear_scheduler = LinearLR(
        optimizer, start_factor=1.0, end_factor=lr_min / args.lr, total_iters=total_steps - warmup_steps
    )
    lr_scheduler = SequentialLR(
        optimizer=optimizer,
        schedulers=[warmup_scheduler, linear_scheduler],
        milestones=[warmup_steps],
    )

    gc.collect()
    # ----------------    Optimizer & Scheduler End   ----------------------- #

    ###########################################################################
    #                      5. (Optional) Resume                               #
    ###########################################################################
    if args.resume or args.resume_from:
        # Due to the complexity of the processing logic, it is required that the others folder must exist
        check_dir_name = ["others"]
        if not args.skip_resume_model:
            check_dir_name.append("model")
        if not args.skip_resume_optimizer:
            check_dir_name.append("optimizer")

        if args.resume_from is None or args.auto_resume:
            snapshot_checkpoints = find_checkpoints(args.work_dir, prefix="snapshot")
            ckpt_checkpoints = find_checkpoints(args.work_dir, prefix="ckpt")
            _checkpoints = snapshot_checkpoints + ckpt_checkpoints

            # checkpoint path is:
            # /<work-dir>/ckpt-<step>
            # /<work-dir>/snapshot-<step>
            # split it with "-" and get the last part as step
            for checkpoint in sorted(_checkpoints, key=lambda x: os.path.basename(x).split("-")[-1], reverse=True):
                if has_metadata(checkpoint, check_dir_name):
                    args.resume_from = checkpoint
                    break
                else:
                    logger.warning(f"Checkpoint {checkpoint} does not have metadata, skipping it.")
        else:
            has_meta = has_metadata(args.resume_from, check_dir_name)
            assert has_meta, f"Checkpoint {args.resume_from} does not exist."

        if args.resume_from:
            if digit_version(torch.__version__) >= digit_version("2.5.0"):
                # weight_only is default to True after torch 2.5
                from xtuner._lite.accelerate.float8_gmm.fsdp_utils import (
                    WeightWithDynamicChannelwiseFloat8CastTensorGMM,
                    WeightWithDynamicFloat8CastTensor,
                    WeightWithDynamicTilewiseFloat8CastTensor,
                    WeightWithDynamicTilewiseFloat8CastTensorGMM,
                )

                torch.serialization.add_safe_globals(
                    [
                        WeightWithDynamicFloat8CastTensor,
                        WeightWithDynamicChannelwiseFloat8CastTensorGMM,
                        WeightWithDynamicTilewiseFloat8CastTensor,
                        WeightWithDynamicTilewiseFloat8CastTensorGMM,
                    ]
                )

            logger.info(f"Found checkpoint to resume in {args.resume_from}")
            with profile_time_and_memory("[Resume]"):
                _load_options = StateDictOptions(cpu_offload=True, ignore_frozen_params=True)
                _set_options = StateDictOptions(cpu_offload=True, strict=False)
                if not args.skip_resume_optimizer:
                    shard_optimizer_state_dict = get_optimizer_state_dict(
                        patched_llm.patched_model, optimizer, options=_load_options
                    )
                    logger.info("====== Resuming optimizer state dict ======")
                    optimizer_state_dict = {"optimizer": shard_optimizer_state_dict}
                    dcp.load(
                        state_dict=optimizer_state_dict,
                        checkpoint_id=os.path.join(args.resume_from, "optimizer"),
                    )
                    set_optimizer_state_dict(
                        patched_llm.patched_model,
                        optimizer,
                        optim_state_dict=optimizer_state_dict["optimizer"],
                        options=_set_options,
                    )

                if not args.skip_resume_schedule:
                    logger.info("====== Resuming optimizer state dict ======")
                    lr_scheduler_state_dict = torch.load(os.path.join(args.resume_from, "lr_scheduler.pt"))
                    lr_scheduler.load_state_dict(lr_scheduler_state_dict)

                if not args.skip_resume_model:
                    shard_model_state_dict = get_model_state_dict(patched_llm.patched_model, options=_load_options)

                    logger.info("====== Resuming model state dict ======")
                    model_state_dict = {"model": shard_model_state_dict}
                    # inplace state_dict
                    dcp.load(
                        state_dict=model_state_dict,
                        checkpoint_id=os.path.join(args.resume_from, "model"),
                    )
                    set_model_state_dict(patched_llm.patched_model, model_state_dict["model"], options=_set_options)

                logger.info("====== Resuming others state dict ======")
                others = {"train_state": train_state}
                dcp.load(
                    state_dict=others,
                    checkpoint_id=os.path.join(args.resume_from, "others"),
                )

                if not args.skip_resume_dataset:
                    if hasattr(train_state, "batch_sampler") and not isinstance(
                        train_state.batch_sampler, torch.utils.data.sampler.BatchSampler
                    ):
                        logger.info("Resuming training with batch_sampler.")
                        sampler_states = torch.load(os.path.join(args.resume_from, "sampler.pt"), weights_only=False)
                        train_dl.batch_sampler.load_state_dict(sampler_states)
                        # track the actual updates of sampler when using weighted sampling
                        train_state.init_batch_sampler(train_dl.batch_sampler)

                    assert hasattr(train_state, "data_state_dict") and hasattr(train_state, "batch_sampler")
                    state_dict_list = torch.load((os.path.join(args.resume_from, "dataset.pt")), weights_only=False)

                    if dp_rank == 0:
                        cur_dataset_consumed_tokens = state_dict_list[0].pop("dataset_consumed_tokens", {})
                        train_state.data_state_dict["dataset_consumed_tokens"].update(cur_dataset_consumed_tokens)

                    if len(state_dict_list) == dp_size:
                        train_dl.dataset.load_state_dict(state_dict_list[dp_rank])
                    else:
                        if state_dict_list[0]["epochs_to_use"]:
                            raise NotImplementedError(
                                "Cannot resume training if dp_size changed with `epochs_to_use` set."
                                " Try set `epochs_to_use` to None."
                            )
                        multiple_packed_states_group: Dict[str, List[Dict]] = defaultdict(list)
                        consumed_samples = defaultdict(int)
                        for state_dict in state_dict_list:
                            for key, value in state_dict["consumed_samples"].items():
                                consumed_samples[key] += value
                            for key, value in state_dict["multiple_packed_states"].items():
                                multiple_packed_states_group[key].append(value)
                        used_epochs = [state_dict["used_epochs"] for state_dict in state_dict_list]
                        max_used_epochs = {k: max(d[k] for d in used_epochs) for k in used_epochs[0]}

                        for key in list(multiple_packed_states_group.keys()):
                            sort_metrics = [
                                (
                                    state_dict["tokenization_states"]["aggregation_states"]["file_shift"],
                                    state_dict["tokenization_states"]["aggregation_states"]["jsonl_states"][
                                        "line_shift"
                                    ],
                                    state_dict["seq_offset"],
                                )
                                for state_dict in multiple_packed_states_group[key]
                            ]
                            multiple_packed_states_group[key] = sorted(
                                zip(sort_metrics, multiple_packed_states_group[key]), key=lambda x: x[0]
                            )[-1][-1]

                        if dp_rank == 0:
                            state_dict = {
                                "rng_state": np.random.RandomState(seed=args.seed).get_state(),
                                "multiple_packed_states": multiple_packed_states_group,
                                "consumed_samples": consumed_samples,
                                "used_epochs": max_used_epochs,
                            }
                        else:
                            state_dict = {
                                "rng_state": np.random.RandomState(seed=args.seed + dp_rank).get_state(),
                                "multiple_packed_states": multiple_packed_states_group,
                                "consumed_samples": {},
                                "used_epochs": max_used_epochs,
                            }
                        train_dl.dataset.load_state_dict(state_dict)

        else:
            logger.warning(f"There is no checkpoint available for resuming training in {args.work_dir}.")

    if train_state.batch_count >= total_steps:
        logger.info("Training has finished, exiting...")
        return

    gpc.train_state = train_state
    ###########################################################################
    #                          6. Training                                    #
    ###########################################################################
    if args.log_wandb:
        # tbwriter = SummaryWriterWrapper(
        #     log_dir=args.work_dir + f"/tensorboard/rank_{dist.get_rank()}",
        #     dataset_types=dataset_types,
        #     only_rank0=not args.debug,
        # )
        wandbwriter = WandbWrapper(
            project_name=args.wandb_project_name,
            name=args.wandb_run_name,
            queue_size=total_steps * 400,
            dataset_types=dataset_types,
        )
        tbwriter = None
    else:
        wandbwriter = None
        tbwriter = None

    total_consumed_tokens = 0
    dcp_task_coordinator = None
    dcp_snapshot_task_coordinator = None
    hf_handle = None
    start_train_t = time.time()
    DEVICE_MODULE.empty_cache()
    DEVICE_MODULE.reset_peak_memory_stats()
    max_memory = DEVICE_MODULE.max_memory_allocated()
    logger.info(f"[Train] Begin Train Loop. The current GPU memory is {(max_memory / 1024**3):.1f}GB")

    train_iter = iter(train_dl)
    time_used_by_val_and_save_ckpt = 0

    tracking_writer = None
    if args.tracking and rank == 0:
        if args.tracking == "json":
            import jsonlines

            tracking_writer = jsonlines.open(os.path.join(args.work_dir, "exp-tracking.jsonl"), mode="a", flush=True)

    logger.info(
        f"Gradient Accumulation: {iters_per_step}, One forward shape: ({args.intra_layer_micro_batch}, {args.seq_length}), "
        f"Compile: {args.compile}, CPU Offload: {args.cpu_offload}"
    )

    for batch_count in itertools.count(train_state.batch_count):
        if is_interval(train_state.batch_count + 1, total_steps, args.gc_interval):
            gc.collect()

        if train_state.batch_count + 1 >= total_steps:
            break

        torch.cuda.reset_peak_memory_stats()

        step_loss = 0
        step_llm_loss = 0
        step_balancing_loss = 0
        step_z_loss = 0
        step_start_t = time.time()
        step_consumed_tokens = 0

        _data_start_t = time.time()

        step_data_list = []
        rank_grad_tokens = 0
        rank_non_pad_tokens = 0
        total_expert_counts_pre_iter = None
        # the first dim is grad acc step
        batch, train_iter = load_new_batch_with_train_state(
            train_dl=train_dl, train_iter=train_iter, train_state=train_state
        )

        inputs, labels = batch
        input_ids = inputs["input_ids"]
        cu_seqlens = inputs["cu_seqlens"]
        assert input_ids.shape[0] == gpc.config.data.gradient_accumulation

        gpc.config.batch_count = batch_count
        train_state.batch_count = batch_count
        train_state.num_consumed_samples_in_epoch += len(batch[1])

        for _iter in range(iters_per_step):
            input_ids_iter = []
            labels_iter = []
            num_tokens_iter = []
            for idx in range(bs_per_iter):
                pos = _iter * bs_per_iter + idx
                input_ids_iter.append(input_ids[pos : pos + 1])
                labels_iter.append(labels[pos : pos + 1])
                cu_seqlens_iter = cu_seqlens[pos]
                num_token = cu_seqlens_iter[1:] - cu_seqlens_iter[:-1]
                if num_token[-1] == 0:
                    num_token = num_token[:-1]
                num_tokens_iter.append(num_token)

            if args.intra_layer_micro_batch > 1:
                # (args.intra_layer_micro_batch, n)
                input_ids_iter = torch.cat(input_ids_iter, dim=0)
                labels_iter = torch.cat(labels_iter, dim=0)

                _num_iter = bs_per_iter // args.intra_layer_micro_batch
                if _num_iter > 1:
                    input_ids_iter = input_ids_iter.reshape(args.intra_layer_micro_batch, -1)
                    labels_iter = labels_iter.reshape(args.intra_layer_micro_batch, -1)
            else:
                # (1,n)
                input_ids_iter = torch.cat(input_ids_iter, dim=-1)
                labels_iter = torch.cat(labels_iter, dim=-1)
                num_tokens_iter = torch.cat(num_tokens_iter, dim=-1)
            rank_grad_tokens += (labels_iter >= 0).sum()
            attention_mask = input_ids_iter != 0  # pad token id is 0
            rank_non_pad_tokens += attention_mask.sum()
            step_data_list.append(
                {
                    "input_ids": input_ids_iter,
                    "labels": labels_iter,
                    "num_tokens": num_tokens_iter,
                    "attention_mask": attention_mask,
                }
            )

        global_grad_tokens = rank_grad_tokens.to(DEVICE)
        dist.all_reduce(global_grad_tokens, group=patched_llm.data_parallel_mesh.get_group())

        step_data_time = time.time() - _data_start_t

        for _iter in range(iters_per_step):
            data = step_data_list[_iter]
            input_ids = data["input_ids"].to(DEVICE)
            labels = data["labels"].to(DEVICE)
            # logger.info(f"{input_ids[:, :100]=}, {labels[:, :100]=},{tokenizer.decode(input_ids[0, :100])}")
            # time.sleep(29)

            if args.intra_layer_micro_batch > 1:
                # (args.intra_layer_micro_batch, n)
                _num_iter = bs_per_iter // args.intra_layer_micro_batch

                position_ids_list = []
                cu_seq_lens_list = []
                max_length_list = []
                for k in range(args.intra_layer_micro_batch):
                    _num_tokens = []
                    for j in range(_num_iter):
                        index = k * _num_iter + j
                        num_tokens = data["num_tokens"][index]
                        _num_tokens.append(num_tokens)
                    num_tokens = torch.cat(_num_tokens, dim=-1).tolist()

                    cu_seq_lens = torch.cumsum(torch.IntTensor([0] + num_tokens), dim=0).to(DEVICE).int()
                    cu_seq_lens_list.append(cu_seq_lens)
                    max_length_list.append(max(num_tokens))

                    position_ids = [torch.arange(num) for num in num_tokens]
                    position_ids = torch.cat(position_ids, dim=0).to(DEVICE).unsqueeze_(0)
                    position_ids_list.append(position_ids)

                position_ids = torch.cat(position_ids_list, dim=0).to(DEVICE)
                assert position_ids.shape[0] == args.intra_layer_micro_batch
                assert position_ids.shape == input_ids.shape
                cu_seq_lens = cu_seq_lens_list
                max_length = max_length_list
            else:
                # (1,n)
                num_tokens = data["num_tokens"].tolist()

                cu_seq_lens = torch.cumsum(torch.IntTensor([0] + num_tokens), dim=0).to(DEVICE).int()
                position_ids = [torch.arange(num) for num in num_tokens]
                position_ids = torch.cat(position_ids, dim=0).to(DEVICE).unsqueeze_(0)

                max_length = max(num_tokens)

            patched_llm.train()

            torch_profile_cxt = nullcontext()
            mem_profile_cxt = nullcontext()
            if _iter == 0 and (batch_count + 1) in list(args.profile_steps):
                # Only the first iteration needs to be profiled when gradient accumulation is used.
                if args.enable_torch_profile:
                    torch_profile_cxt = torch_profiling(args.work_dir, batch_count + 1)
                if args.enable_mem_profile:
                    mem_profile_cxt = memory_snapshot(args.work_dir, batch_count + 1)

            with torch_profile_cxt, mem_profile_cxt:
                rank_grad_tokens = (labels >= 0).sum()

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

                if args.disable_global_average:
                    loss = outputs.loss / iters_per_step
                    llm_loss_log = outputs.loss * rank_grad_tokens / global_grad_tokens * dp_size
                    llm_loss_log = llm_loss_log.detach()
                else:
                    loss = outputs.loss * rank_grad_tokens / global_grad_tokens * dp_size
                    llm_loss_log = loss.detach()

                step_llm_loss += llm_loss_log

                if has_router_or_aux(patched_llm.patched_model.config):
                    # TODO: Hard code 实现
                    # 在 loss reduce 后先加上辅助 loss，确保 aux loss 和 loss 独立处理
                    # 0: balance loss, 1: z loss
                    loss += (outputs.aux_loss[0] + outputs.aux_loss[1]) / iters_per_step
                    step_balancing_loss += (outputs.aux_loss[0]).detach() / iters_per_step
                    step_z_loss += (outputs.aux_loss[1]).detach() / iters_per_step

                    if len(outputs.aux_loss) == 3:
                        tokens_per_expert_global_all_layers = outputs.aux_loss[2]
                        if total_expert_counts_pre_iter is not None:
                            total_expert_counts_pre_iter += tokens_per_expert_global_all_layers
                        else:
                            total_expert_counts_pre_iter = tokens_per_expert_global_all_layers

                del outputs
                loss.backward()

            step_loss = step_loss + loss
            step_consumed_tokens += input_ids.numel() / patched_llm.data_mesh.size()  # data_mesh 表示相同数据的 mesh

        # 更新 bias
        maxvio = 0
        if total_expert_counts_pre_iter is not None:
            # (nlayer, n_experts)
            avg_count_load = total_expert_counts_pre_iter.float().mean(1)
            max_load_i, _ = torch.max(total_expert_counts_pre_iter, dim=1)
            maxvio_all_layers = (max_load_i - avg_count_load) / avg_count_load
            maxvio = maxvio_all_layers.mean().item()
            update_bias(
                patched_llm.patched_model, total_expert_counts_pre_iter, avg_count_load, args.bias_update_speed
            )

        step_reduced_loss = step_llm_loss
        dist.all_reduce(step_reduced_loss, group=dp_mesh.get_group())
        step_reduced_loss = step_reduced_loss.item() / dp_size

        if has_router_or_aux(patched_llm.patched_model.config):
            world_size = dist.get_world_size()
            reduced_step_balancing_loss = step_balancing_loss
            reduced_step_z_loss = step_z_loss
            dist.all_reduce(reduced_step_balancing_loss.div_(world_size), ReduceOp.SUM)
            dist.all_reduce(reduced_step_z_loss.div_(world_size), ReduceOp.SUM)
        else:
            reduced_step_balancing_loss = torch.tensor(0)
            reduced_step_z_loss = torch.tensor(0)
        # TODO: 让只推理一层的情况也有 balance loss
        
        grad_norm = patched_llm.clip_grad_norm(args.max_grad_norm).cpu()

        if grad_norm.isnan() or grad_norm.isinf():
            train_state.inf_nan_skip_batches += 1
            logger.info(f"The grad norm is NaN={grad_norm.isnan()} or Inf={grad_norm.isinf()}, skip this batch.")
            optimizer.zero_grad()
        else:
            optimizer.step()
            optimizer.zero_grad()
        lr_scheduler.step()

        # todo (曹巍瀚)：验证正确性
        if not hasattr(train_state, "gmm_grad_none"):
            train_state.gmm_grad_none = 0
        train_state.gmm_grad_none += count_gmm_grad_none(patched_llm)

        patched_llm.precompute_float8_dynamic_scale_for_fsdp()

        step_time = time.time() - step_start_t
        eta = step_time * (total_steps - train_state.batch_count - 1)
        eta = timedelta(seconds=int(eta))
        tgs = int(step_consumed_tokens / step_time)
        max_memory = torch.cuda.max_memory_allocated()
        total_consumed_tokens += step_consumed_tokens
        end2end_tgs = int(total_consumed_tokens / (time.time() - start_train_t - time_used_by_val_and_save_ckpt))

        train_state.num_consumed_tokens += step_consumed_tokens * dp_mesh.size()

        # log to tensorboard
        cur_lr = lr_scheduler.get_last_lr()[0]
        if wandbwriter:
            tensorboard_start_time = time.time()
            # tbwriter.add_data_infos(batch, train_state, batch_count + 1)
            # tbwriter.add_scalar("lr", cur_lr, batch_count + 1)
            # tbwriter.add_scalar("reduce_loss", step_reduced_loss, batch_count + 1)
            # tbwriter.add_optimize_info(grad_norm.detach().clone(), train_state, batch_count + 1)
            # tbwriter.add_speed_info(tgs, end2end_tgs, batch_count + 1)
            wandbwriter.add_data_infos(batch, train_state, batch_count + 1)
            wandbwriter.add_train_dynamics(
                step_loss, reduced_step_balancing_loss.item(), reduced_step_z_loss.item(), batch_count + 1)
            wandbwriter.add_optimize_info(
                grad_norm.detach().clone(), train_state, cur_lr, batch_count + 1)
            wandbwriter.add_speed_info(tgs, end2end_tgs, batch_count + 1)

            tensorboard_time = time.time() - tensorboard_start_time
        else:
            tensorboard_time = -1

        if is_interval(train_state.batch_count, total_steps, args.log_interval):
            if has_router_or_aux(patched_llm.patched_model.config):
                disp_loss = (
                    f"total_loss: {step_loss:.3f}  reduced_llm_loss: {step_reduced_loss:.3f}  "
                    f"reduced_balancing_loss: {reduced_step_balancing_loss.item():.3f}  "
                    f"reduced_z_loss: {reduced_step_z_loss.item():.3f}  maxvio: {maxvio:.3f} "
                )
            else:
                disp_loss = f"total_loss: {step_loss:.3f}  loss(reduced): {step_reduced_loss:.3f}  "
            logger.info(
                f"[Train] Step "
                f"{train_state.batch_count + 1}/{total_steps}  "
                f"lr: {cur_lr:.6f}  {disp_loss}"
                f"grad_norm: {grad_norm:.2f}  "
                f"max_memory: {(max_memory / 1024**3):.1f}GB  "
                f"text_tokens: {step_consumed_tokens}  "
                f"num_consumed_tokens: {train_state.num_consumed_tokens}  "
                f"total_skip_nan_inf: {train_state.inf_nan_skip_batches}  "
                f"gmm_grad_none: {train_state.gmm_grad_none}  "
                f"tgs: {tgs} e2e_tgs: {end2end_tgs} data_time: {step_data_time:.2f}s  "
                f"time: {step_time:.2f}s tb_time: {tensorboard_time:.2f} "
                f"eta: {eta}"
            )

            if tracking_writer is not None:
                tracking_writer.write(
                    {
                        "step": train_state.batch_count,
                        "lr": cur_lr,
                        "loss": step_reduced_loss,
                        "grad_norm": grad_norm.item(),
                        "time": step_time,
                    }
                )

        if is_interval(train_state.batch_count, total_steps, args.feishu_interval):
            logger.trace(
                f"Step {train_state.batch_count + 1}/{total_steps},  "
                f"loss(reduced): {step_reduced_loss:.3f}, "
                f"grad_norm: {grad_norm:.3f}, "
                f"e2e_tgs {end2end_tgs}"
            )

        time_before_save = time.time()

        num_digits = len(str(abs(total_steps)))
        if hf_interval != 0 and is_interval(train_state.batch_count, total_steps, hf_interval):
            hf_dir = os.path.join(args.work_dir, f"hf-{train_state.batch_count + 1:0{num_digits}}")
            logger.info(f"[HF Checkpoint] Start saving HF checkpoint to {hf_dir} .........")
            with profile_time_and_memory("[HF Checkpoint]"):
                if hf_handle is not None:
                    wait([hf_handle])

                with torch.no_grad():
                    if hasattr(patched_llm.patched_model.config, "quantization_config"):
                        save_dtype = torch.float8_e4m3fn
                        hf_handle = patched_llm.save_pretrained(hf_dir, save_dtype=save_dtype)
                    else:
                        hf_handle = patched_llm.save_pretrained(hf_dir)

                @master_only
                def hf_remove(future=None):
                    # NOTE: this function is only applicable for rank0
                    if tokenizer is not None:
                        tokenizer.save_pretrained(hf_dir)
                    else:
                        logger.warning("Fail to save tokenizer.")

                    saved_hf_checkpoints = find_checkpoints(args.work_dir, prefix="hf")
                    if len(saved_hf_checkpoints) > args.checkpoint_max_keep:
                        for _ckpt in saved_hf_checkpoints[: -args.checkpoint_max_keep]:
                            shutil.rmtree(_ckpt)
                            logger.info("[HF Checkpoint] Delete the oldest checkpoint.")

                if hf_handle:
                    hf_handle.add_done_callback(hf_remove)
                else:
                    hf_remove()

        if checkpoint_interval != 0 and is_interval(train_state.batch_count, total_steps, checkpoint_interval):

            @master_only
            def ckpt_remove():
                saved_checkpoints = find_checkpoints(args.work_dir)
                if len(saved_checkpoints) > args.checkpoint_max_keep:
                    for _ckpt in saved_checkpoints[: -args.checkpoint_max_keep]:
                        shutil.rmtree(_ckpt)
                        logger.info(f"[PT Checkpoint] Delete the oldest checkpoint: {_ckpt}.")

            ckpt_dir = os.path.join(args.work_dir, f"ckpt-{train_state.batch_count + 1:0{num_digits}}")
            dcp_task_coordinator = save_dcp_checkpoint_async(
                ckpt_dir,
                llm,
                optimizer,
                lr_scheduler,
                train_state,
                dcp_task_coordinator,
                dp_mesh,
                sp_mesh,
                tp_mesh,
                ckpt_remove,
                checkpoint_drop_optimizer=args.checkpoint_drop_optimizer,
                checkpoint_drop_model=args.checkpoint_drop_model,
            )

        elif args.snapshot_interval > 0 and (train_state.batch_count + 1) % args.snapshot_interval == 0:

            @master_only
            def snapshot_remove():
                saved_checkpoints = find_checkpoints(args.work_dir, prefix="snapshot")
                if len(saved_checkpoints) > 1:
                    for _ckpt in saved_checkpoints[:-1]:
                        shutil.rmtree(_ckpt)
                        logger.info(f"[PT Checkpoint] Delete the oldest snapshot checkpoint: {_ckpt}.")

            ckpt_dir = os.path.join(args.work_dir, f"snapshot-{train_state.batch_count + 1:0{num_digits}}")
            dcp_snapshot_task_coordinator = save_dcp_checkpoint_async(
                ckpt_dir,
                llm,
                optimizer,
                lr_scheduler,
                train_state,
                dcp_snapshot_task_coordinator,
                dp_mesh,
                sp_mesh,
                tp_mesh,
                snapshot_remove,
                checkpoint_drop_optimizer=args.checkpoint_drop_optimizer,
                checkpoint_drop_model=args.checkpoint_drop_model,
            )

        time_used_by_val_and_save_ckpt += time.time() - time_before_save

    if dcp_task_coordinator is not None:
        dcp_task_coordinator.wait()

    if dcp_snapshot_task_coordinator is not None:
        dcp_snapshot_task_coordinator.wait()

    if hf_handle is not None:
        wait([hf_handle])

    logger.trace("Task Finished")

    train_cost_time = time.time() - start_train_t
    logger.info(f"[Train] Cost {timedelta(seconds=int(train_cost_time))}")
    # ------------------------    Training  End  ---------------------------- #
    if tracking_writer is not None:
        tracking_writer.close()

    if tbwriter is not None:
        tbwriter.close()


if __name__ == "__main__":
    args = parse_args()
    pretrain(args)
    if dist.is_initialized():
        dist.destroy_process_group()
