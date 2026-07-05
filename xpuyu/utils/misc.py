# Copyright (c) OpenMMLab. All rights reserved.
# Copied from the source code of `enum.StrEnum` to support Python<3.11
import os
import re
import signal
import threading
from concurrent.futures import wait
from enum import Enum
from functools import partial, wraps
from pathlib import Path
from typing import Callable, Optional, Union

import torch
import torch.distributed as dist
from mmengine import is_installed
from torch.distributed._tensor import DTensor


class StrEnum(str, Enum):
    """Enum where members are also (and must be) strings."""

    def __new__(cls, *values):
        """Values must already be of type `str`"""
        if len(values) > 3:
            raise TypeError(f"too many arguments for str(): {values!r}")
        if len(values) == 1:
            # it must be a string
            if not isinstance(values[0], str):
                raise TypeError(f"{values[0]!r} is not a string")
        if len(values) >= 2:
            # check that encoding argument is a string
            if not isinstance(values[1], str):
                raise TypeError(f"encoding must be a string, not {values[1]!r}")
        if len(values) == 3:
            # check that errors argument is a string
            if not isinstance(values[2], str):
                raise TypeError("errors must be a string, not %r" % (values[2]))
        value = str(*values)
        member = str.__new__(cls, value)
        member._value_ = value
        return member


class LoadWoInit:
    """Context manager that disable parameter initialization."""

    def __init__(self):
        self.constant_ = torch.nn.init.constant_
        self.zeros_ = torch.nn.init.zeros_
        self.ones_ = torch.nn.init.ones_
        self.uniform_ = torch.nn.init.uniform_
        self.normal_ = torch.nn.init.normal_
        self.kaiming_uniform_ = torch.nn.init.kaiming_uniform_
        self.kaiming_normal_ = torch.nn.init.kaiming_normal_

    def __enter__(self, *args, **kwargs):
        torch.nn.init.constant_ = lambda *args, **kwargs: None
        torch.nn.init.zeros_ = lambda *args, **kwargs: None
        torch.nn.init.ones_ = lambda *args, **kwargs: None
        torch.nn.init.uniform_ = lambda *args, **kwargs: None
        torch.nn.init.normal_ = lambda *args, **kwargs: None
        torch.nn.init.kaiming_uniform_ = lambda *args, **kwargs: None
        torch.nn.init.kaiming_normal_ = lambda *args, **kwargs: None

    def __exit__(self, *args, **kwargs):
        torch.nn.init.constant_ = self.constant_
        torch.nn.init.zeros_ = self.zeros_
        torch.nn.init.ones_ = self.ones_
        torch.nn.init.uniform_ = self.uniform_
        torch.nn.init.normal_ = self.normal_
        torch.nn.init.kaiming_uniform_ = self.kaiming_uniform_
        torch.nn.init.kaiming_normal_ = self.kaiming_normal_


def calculate_model_parameters(llm, cfg):
    from xtuner._lite import get_logger

    logger = get_logger()

    numel_act = 0
    numel_total = 0
    numel_moe = 0
    numel_wo_moe = 0
    numel_attn = 0
    numel_dense = 0

    # We only support
    if hasattr(cfg, "model_type") and cfg.model_type == "deepseek_v3":
        is_moe = True
        assert hasattr(cfg, "n_routed_experts"), "There is no `n_routed_experts` attribute for deepseek_v3 config."
        assert hasattr(cfg, "num_experts_per_tok"), (
            "There is no `num_experts_per_tok` attribute for deepseek_v3 config."
        )
        num_experts = cfg.n_routed_experts
        num_activated_experts = cfg.num_experts_per_tok
    elif hasattr(cfg, "model_type") and cfg.model_type == "internlm3_moe":
        is_moe = True
        assert hasattr(cfg, "num_experts"), "There is no `num_experts` attribute for internlm3_moe config."
        assert hasattr(cfg, "num_experts_per_tok"), (
            "There is no `num_experts_per_tok` attribute for internlm3_moe config."
        )
        num_experts = cfg.num_experts
        num_activated_experts = cfg.num_experts_per_tok
    else:
        logger.warning(
            "NOTE: Model appears to be a dense model, but this is not guaranteed. If incorrect, please update the model detection logic in `xpuyu/utils/misc.py:calculate_model_parameters`"
        )
        is_moe = False

    if is_moe:
        # Moe model
        for name, param in llm.named_parameters():
            if ".experts." in name or ".shared_experts." in name:
                numel_moe += param.numel()
                numel_act += param.numel() * num_activated_experts / num_experts
            else:
                numel_wo_moe += param.numel()
                numel_act += param.numel()

            if "layers.0." in name or "layers.1." in name or "layers.2." in name:
                numel_dense += param.numel()

            if "attention" in name or "self_attn" in name:
                numel_attn += param.numel()

            numel_total += param.numel()

        logger.info(
            f"Total act param: {numel_act / 1e9:.3f}B, Total param: {numel_total / 1e9:.3f}B, "
            f"MoE param: {numel_moe / 1e9:.3f}B, Other param: {numel_wo_moe / 1e9:.3f}B, "
            f"Attn param: {numel_attn / 1e9:.3f}B, MoE act param: {(numel_act - numel_wo_moe) / 1e9:.3f}B, "
            f"Dense Param: {numel_dense / 1e9:.3f}B"
        )
    else:
        # Dense model
        for name, param in llm.named_parameters():
            numel_total += param.numel()
            numel_act += param.numel()
            if "attention" in name or "self_attn" in name:
                numel_attn += param.numel()
            else:
                numel_wo_moe += param.numel()

        logger.info(
            f"Total param: {numel_total / 1e9}, Other param: {numel_wo_moe / 1e9}, Attn param: {numel_attn / 1e9}"
        )


def rank0_first(func):
    """A decorator to ensure proper distributed loading order to avoid cache
    conflicts.

    This ensures:
    1. Global rank 0 loads first to build a shared cache (when all nodes share memory)
    2. Local rank 0 on each node loads next to build node-specific caches
    3. All other ranks load last, utilizing the existing caches

    The barriers ensure proper synchronization between these stages.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        if not dist.is_initialized():
            return func(*args, **kwargs)

        local_rank = int(os.environ.get("LOCAL_RANK", -1))
        if dist.get_rank() == 0:
            # global rank0 first to build the cache (if all nodes have shared memory)
            result = func(*args, **kwargs)
        dist.barrier()

        if local_rank == 0 and dist.get_rank() != 0:
            # local rank0 first to build the cache (if each node has their own memory)
            result = func(*args, **kwargs)
        dist.barrier()

        if dist.get_rank() != 0 and local_rank != 0:
            # other rank can load from cache
            result = func(*args, **kwargs)
        dist.barrier()

        return result

    return wrapper


threading_lock = threading.Lock()


class CPUThreadTaskCoordinator:
    def __init__(self, futures, callback):
        self.futures = futures
        self.callback = callback
        self._completed_tasks = 0

        assert isinstance(self.futures, list), "futures should be a list"
        for future in futures:
            future.add_done_callback(self.task_done)

    def task_done(self, future):
        # To call the callback only when all futures are done
        with threading_lock:
            self._completed_tasks += 1
            if self._completed_tasks == len(self.futures):
                self._completed_tasks = 0
                if self.callback is not None:
                    self.callback(future)

    def wait(self):
        wait(self.futures)


def set_param_attr(scoped_attr: str, param: Union[torch.nn.Parameter, DTensor], value: bool) -> None:
    if hasattr(param, scoped_attr):
        setattr(param, scoped_attr, value)


def get_param_attr(scoped_attr: str, param: Union[torch.nn.Parameter, DTensor]) -> Optional[bool]:
    return getattr(param, scoped_attr, None)


set_param_gmm_grad_none_valid = partial(set_param_attr, {"scoped_attr": "_gmm_grad_none_valid"})
get_param_gmm_grad_none_valid = partial(get_param_attr, {"scoped_attr": "_gmm_grad_none_valid"})


def count_gmm_grad_none(patched_model: torch.nn.Module) -> int:
    count = 0
    for name, module in patched_model.named_modules():
        if name.endswith(".experts") and getattr(module, "grad_none_valid", False):
            count += 1
    return count


def replace_compile(name):
    """Remove the keys required by compile and get clean hf format ckpt."""
    if ".moe_pre_layer." in name:
        name = name.replace(".moe_pre_layer.", ".")
    if "._orig_mod." in name:
        name = name.replace("._orig_mod.", ".")
    return name


def safe_register_signal_handler(handler: Callable, sig: signal.Signals):
    original_handler = signal.getsignal(sig)

    # Call the original handler if it's callable
    @wraps(handler)
    def handler_wrapper(signum, frame):
        if callable(original_handler) and original_handler != signal.SIG_DFL and original_handler != signal.SIG_IGN:
            original_handler(signum, frame)
        handler(signum, frame)

    signal.signal(sig, handler_wrapper)


def record_git_info(work_dirs: Path) -> None:
    if isinstance(work_dirs, str):
        work_dirs = Path(work_dirs)

    if not is_installed("git"):
        return None

    import xtuner
    from git import InvalidGitRepositoryError, Repo

    import xpuyu

    try:
        import internlm
    except ImportError:
        internlm = None

    try:
        repo = Repo(str(Path(next(iter(xpuyu.__path__))).parent))
    except InvalidGitRepositoryError:
        return None

    commit = str(repo.commit())
    staged = repo.git.diff("--cached")
    unstaged = repo.git.diff()

    ckpts = list(work_dirs.glob("ckpt-[0-9]*"))
    # All paths from glob match the pattern "ckpt-[0-9]*", so re.search will always succeed
    ckpts = sorted(ckpts, key=lambda x: int(re.search(r"ckpt-(\d*)", str(x)).group(1)))  # type: ignore

    first_save_dir = work_dirs / "git_info"

    if not first_save_dir.exists() or not ckpts:
        saved_dir = first_save_dir
    else:
        saved_dir = work_dirs / f"git_info-{ckpts[-1].name}"

    saved_dir.mkdir(exist_ok=True)

    with open(saved_dir / "staged.patch", "w") as f:
        f.write(staged)

    with open(saved_dir / "unstaged.patch", "w") as f:
        f.write(unstaged)

    with open(saved_dir / commit, "w") as f:
        f.write(f"XPuyu Path: {xpuyu.__path__}\n")
        f.write(f"XTuner Path: {xtuner.__path__}\n")
        if internlm is not None:
            f.write(f"InternTrain Path: {internlm.__path__}\n")
