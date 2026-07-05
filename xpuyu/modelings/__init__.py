# Copyright (c) OpenMMLab. All rights reserved.
# internlm3 是 HybridQwen3MoeForCasualLM 的基类链依赖，需要保留。
from .internlm3 import InternLM3MoEConfig, InternLM3MoEForCausalLM
from .qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM


def register_remote_code():
    from xtuner._lite.modelings import register_remote_code as _register_remote_code

    _register_remote_code()

    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register("internlm3_moe", InternLM3MoEConfig, exist_ok=True)
    AutoConfig.register("qwen3_moe_pure", Qwen3MoeConfig, exist_ok=True)

    AutoModelForCausalLM.register(InternLM3MoEConfig, InternLM3MoEForCausalLM, exist_ok=True)
    AutoModelForCausalLM.register(Qwen3MoeConfig, Qwen3MoeForCausalLM, exist_ok=True)


def replace_model_type_from_cfg(model_path, llm_cfg, new_llm_cfg=None):
    """补全 MoE 训练所需字段。只支持 model_type='qwen3_moe_pure'。"""
    if llm_cfg.model_type != "qwen3_moe_pure":
        raise ValueError(
            f"only model_type 'qwen3_moe_pure' is supported, got {llm_cfg.model_type}"
        )
    _name_or_path = llm_cfg._name_or_path  # used by save_pretrained
    if new_llm_cfg is None:
        new_llm_cfg = {}
    config_dict, kwargs = llm_cfg.get_config_dict(model_path, **new_llm_cfg)
    llm_cfg = Qwen3MoeConfig.from_dict(config_dict, **kwargs)
    llm_cfg._name_or_path = _name_or_path
    llm_cfg.model_type = "qwen3_moe_pure"

    llm_cfg.aux_loss_alpha = llm_cfg.router_aux_loss_coef
    llm_cfg.n_routed_experts = llm_cfg.num_experts
    llm_cfg.first_k_dense_replace = 0
    llm_cfg.n_shared_experts = None
    llm_cfg._topk_gate_type = "sigmoid"
    llm_cfg._balance_loss_type = "no_bias"
    llm_cfg.fuse_cross_entropy = True
    llm_cfg._attn_type = "gqa_norm"

    return llm_cfg
