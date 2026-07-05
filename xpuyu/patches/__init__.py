# Copyright (c) OpenMMLab. All rights reserved.
from .internlm3 import HybridInternLM3MoEForCausalLM
from .qwen3_moe import HybridQwen3MoeForCasualLM


def register_patches():
    from xtuner._lite.patches.auto import CUDA_PATCH_MAP

    from xpuyu.modelings.internlm3 import InternLM3MoEForCausalLM
    from xpuyu.modelings.qwen3_moe import Qwen3MoeForCausalLM

    CUDA_PATCH_MAP[InternLM3MoEForCausalLM] = HybridInternLM3MoEForCausalLM
    CUDA_PATCH_MAP[Qwen3MoeForCausalLM] = HybridQwen3MoeForCasualLM
