# Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch Qwen3 MoE model."""
import math
import warnings
from typing import List, Optional, Tuple, Union, Callable, Any, Optional
from einops import rearrange

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.generation.utils import GenerationMixin
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.modeling_attn_mask_utils import (
    AttentionMaskConverter,
    _prepare_4d_attention_mask,
    _prepare_4d_causal_attention_mask,
)
from transformers.configuration_utils import PretrainedConfig

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs

from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    SequenceClassifierOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel, ALL_ATTENTION_FUNCTIONS
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import (
    LossKwargs,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from transformers.utils.import_utils import is_torch_fx_available
from .configuration_qwen3_moe import Qwen3MoeConfig
import torch.distributed as dist
import numpy as np
from transformers.processing_utils import Unpack
from xpuyu.ops.htod_streams import get_htod_streams

from torch.nn.attention.flex_attention import (
    create_block_mask as create_block_causal_mask_flex,
)
from xtuner._lite.accelerate.ops import gmm, permute_func, unpermute_func
from xtuner._lite.patches.llama import all_to_all as sp_all_to_all

# fixme
GROUPED_GEMM_INSTALLED = True


from torch.distributed._tensor import DTensor

from xpuyu.utils.misc import set_param_gmm_grad_none_valid
from xpuyu.ops.custom_permute import (
    permute_func as permute_v2,
    unpermute_func as unpermute_v2,
)

handle_dic = {}


def build_activation(act_type: str):
    if act_type in ("silu", "swish"):
        return nn.SiLU()
    elif act_type == "gelu":
        return nn.GELU()
    elif act_type == "relu":
        return nn.ReLU(inplace=False)
    elif act_type == "tanh":
        return nn.Tanh()
    else:
        raise ValueError(f"Unknown activation: {act_type}")


logger = logging.get_logger(__name__)

from xtuner._lite import get_logger
logger_xtuner = get_logger()

_CONFIG_FOR_DOC = "Qwen3MoeConfig"


class GroupedLinear(nn.Module):
    def __init__(self, in_features, out_features, num_routed_experts):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_routed_experts = num_routed_experts
        self.weight = nn.Parameter(torch.empty(num_routed_experts * out_features, in_features))

    def forward(self, x, tokens_per_expert):
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        weight = weight.view(-1, self.out_features, self.in_features)
        out = gmm(x, weight, tokens_per_expert, trans_a=False, trans_b=True)
        return out


class MoEBlock(nn.Module):
    def __init__(
        self, 
        input_size, 
        intermediate_size, 
        output_size, 
        n_routed_experts, 
        config
    ):
        super().__init__()
        self.config = config
        
        if config.moe_gate_intermediate:
            self.fused_w1w3 = GroupedLinear(input_size, 2 * intermediate_size, n_routed_experts)
        else:
            self.fused_w1w3 = GroupedLinear(input_size, intermediate_size, n_routed_experts) # TODO: 做一些intermediate更小但是experts更多的实验

        self.w2 = GroupedLinear(intermediate_size, output_size, n_routed_experts)
        
        if config.moe_only_update_router:
            self.fused_w1w3.requires_grad_(False)
            self.w2.requires_grad_(False)

    def forward(self, x, tokens_per_expert):
        gate_up_out = self.fused_w1w3(x, tokens_per_expert)

        if self.config.moe_gate_intermediate:
            gate_out, up_out = gate_up_out.chunk(2, dim=-1)
            if self.config.moe_act:
                gate_out = F.silu(gate_out)
            out = gate_out * up_out
        else:
            out = gate_up_out
            if self.config.moe_act:
                out = F.silu(out)

        res = self.w2(out, tokens_per_expert)

        return res


class Qwen3MoeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """Qwen3MoeRMSNorm is equivalent to T5LayerNorm."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


ALL_LAYERNORM_LAYERS.append(Qwen3MoeRMSNorm)

class Qwen3MoeRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def _dynamic_frequency_update(self, position_ids, device):
        """Dynamic RoPE layers should recompute `inv_freq` in the following
        situations:

        1 - growing beyond the cached sequence length (allow scaling)
        2 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:  # growth
            inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device, seq_len=seq_len)
            self.register_buffer("inv_freq", inv_freq, persistent=False)  # TODO joao: may break with compilation
            self.max_seq_len_cached = seq_len

        if seq_len < self.original_max_seq_len and self.max_seq_len_cached > self.original_max_seq_len:  # reset
            # This .to() is needed if the model has been moved to a device after being initialized (because
            # the buffer is automatically moved, but not the original copy)
            self.original_inv_freq = self.original_inv_freq.to(device)
            self.register_buffer("inv_freq", self.original_inv_freq, persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len

    @torch.no_grad()
    def forward(self, x, position_ids):
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)

        # Core RoPE block
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float().to(x.device) @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# Copied from transformers.models.llama.modeling_llama.rotate_half
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.llama.modeling_llama.apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed



class Qwen3MoeMLP(nn.Module):
    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class Qwen3MoeTopkRouter(nn.Module):
    def __init__(
        self, 
        config,
        input_size = None,
        intermediate_size = None,
    ):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.seq_aux = config.seq_aux
        self.topk_method = config.topk_method
        # self.n_group = config.n_group
        # self.topk_group = config.topk_group

        # topk selection algorithm
        self.norm_topk_prob = config.norm_topk_prob
        self.scale_topk_prob = config.scale_topk_prob
        self.scale_dot_product = config.scale_dot_product

        self.input_size = config.hidden_size if input_size is None else input_size
        self.intermediate_size = config.moe_intermediate_size if intermediate_size is None else intermediate_size

        # 仅保留 independent router：门控为单个 Linear，不支持分组门控。
        assert config.moe_n_groups == 1, "only moe_n_groups=1 is supported"
        self.gate = nn.Linear(self.input_size, self.n_routed_experts, bias=False)
        self.experts_per_group = None
        self.group_gate = None

    def forward(self, hidden_states, keys=None, layer_idx=None):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)

        # independent router：router_logits = gate(x) * 0.95**layer_idx（layer_idx=None 时为 1.0）
        router_logits = self.gate(hidden_states).to(self.gate.weight.dtype) * 0.95 ** (
            layer_idx if layer_idx is not None else 0
        )

        if self.scale_dot_product:
            router_logits = router_logits / math.sqrt(self.input_size)

        # moe_n_groups == 1 + softmax 路由
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights_topk, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)

        if self.norm_topk_prob:
            routing_weights_topk = routing_weights_topk / routing_weights_topk.sum(dim=-1, keepdim=True)

        if self.scale_topk_prob:
            routing_weights_topk = routing_weights_topk * self.config.num_experts_per_tok

        return routing_weights_topk, selected_experts, router_logits

            

class Qwen3Moe(nn.Module):
    """A mixed expert module containing shared experts."""

    def __init__(
        self, 
        config: Qwen3MoeConfig, 
        input_size=None, 
        intermediate_size=None, 
        output_size=None,
        n_routed_experts=None,
        n_shared_experts=None,
        num_experts_per_tok=None
    ):
        super().__init__()
        self.config = config

        self.input_size = (
            config.hidden_size if input_size is None else input_size
        )
        self.intermediate_size = (
            config.moe_intermediate_size if intermediate_size is None else intermediate_size
        )
        self.output_size = (
            config.hidden_size if output_size is None else output_size
        )
        self.n_routed_experts = (
            config.n_routed_experts if n_routed_experts is None else n_routed_experts
        )
        self.n_shared_experts = (
            config.n_shared_experts if n_shared_experts is None else n_shared_experts
        )
        self.num_experts_per_tok = (
            config.num_experts_per_tok if num_experts_per_tok is None else num_experts_per_tok
        )


        # 专家并行 (EP/all_to_all) 代码已移除，仅支持 ep_size=1。
        if getattr(config, "ep_size", 1) and config.ep_size > 1:
            logger_xtuner.warning(
                f"ep_size={config.ep_size} > 1 is not supported here (EP/all_to_all removed); "
                f"running with ep_size=1 instead."
            )
        self.ep_size = 1
        self.experts_per_rank = self.n_routed_experts
        self.ep_rank = 0
        self.experts = MoEBlock(
            input_size=self.input_size,
            intermediate_size=self.intermediate_size,
            output_size=self.output_size,
            n_routed_experts=self.n_routed_experts,
            config=config,
        )
        self.use_deepep = False

        self.gate = Qwen3MoeTopkRouter(config, input_size=self.input_size, intermediate_size=self.intermediate_size)

        self.norm_topk_prob = config.norm_topk_prob

        # TODO handle it later
        if config.n_shared_experts is not None:
            self.shared_experts = Qwen3MoeMLP(
                config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
            )

    def forward(self, hidden_states, layer_idx):
        identity = hidden_states
        orig_shape = hidden_states.shape
        output_shape = (*(hidden_states.shape[:-1]), self.output_size)

        topk_weight, topk_idx, scores = self.gate(hidden_states, None, layer_idx)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        y = self.moe_forward(hidden_states, topk_idx, topk_weight)
        y = y.to(hidden_states.dtype).view(*orig_shape)

        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(identity)
            
        return y, scores

    def moe_forward(self, x, topk_ids, topk_weight):
        # 仅支持 ep_size=1（本 run）。专家并行 (EP / all_to_all) 分支已移除。
        # (e, )
        tokens_per_expert = torch.histc(
            topk_ids, bins=self.n_routed_experts, min=0, max=self.n_routed_experts
        )

        # permute：把相同 expert 的 tokens 排在一起
        permutated_local_input_tokens, reversed_local_input_permutation_mapping = (
            permute_func(x, topk_ids.to(torch.int32))
        )

        expert_output = self.experts(
            permutated_local_input_tokens, tokens_per_expert=tokens_per_expert
        )

        output = unpermute_func(
            expert_output,
            reversed_local_input_permutation_mapping,
            topk_weight.to(torch.float32),
        )

        return output

# Copied from transformers.models.llama.modeling_llama.repeat_kv
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """This is the equivalent of torch.repeat_interleave(x, dim=1,
    repeats=n_rep).

    The hidden states go from (batch, num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen,
    head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout, training=module.training
    )
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights

def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0

class Qwen3MoeGQAWithNormAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper."""

    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.is_causal = True


        # linear_to_moe=False，q/k/v/o 恒为标准 nn.Linear
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

        self.q_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape
        self.sliding_window = config.sliding_window
        if not (
            self.config.use_sliding_window
            and getattr(self.config, "sliding_window", None) is not None
            and self.layer_idx >= self.config.max_window_layers
        ):
            self.sliding_window = None

        self.scaling = self.head_dim ** (-0.5)
        if self.config.rope_scaling is not None:
            mscale_all_dim = self.config.rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = self.config.rope_scaling["factor"]
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale
    
    @torch.compile(fullgraph=True)
    def cal_qkv(
        self, 
        hidden_states, 
        position_embeddings, 
        past_key_value, 
        cache_position, 
        meta_q_proj, 
        meta_k_proj, 
        meta_v_proj, 
        layer_idx,
        **kwargs
    ):
        bsz, seq_len, input_size = hidden_states.shape
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        sequence_parallel_mesh = kwargs.pop("sequence_parallel_mesh", None)
        if sequence_parallel_mesh and sequence_parallel_mesh.size() > 1:
            sp_size = sequence_parallel_mesh.size()
            num_kv_heads = key_states.size(1)
            if sp_size > num_kv_heads:
                assert sp_size % num_kv_heads == 0
                key_states = repeat_kv(key_states, sp_size // num_kv_heads)
                value_states = repeat_kv(value_states, sp_size // num_kv_heads)

            query_states = sp_all_to_all(query_states, scatter_dim=1, gather_dim=2, mesh=sequence_parallel_mesh)
            key_states = sp_all_to_all(key_states, scatter_dim=1, gather_dim=2, mesh=sequence_parallel_mesh)
            value_states = sp_all_to_all(value_states, scatter_dim=1, gather_dim=2, mesh=sequence_parallel_mesh)
        
        return query_states, key_states, value_states
    
    @torch.compile(fullgraph=True)
    def cal_o(
        self, 
        attn_output, 
        input_shape, 
        sequence_parallel_mesh,
        meta_o_proj,
        layer_idx
    ):
        if sequence_parallel_mesh and sequence_parallel_mesh.size() > 1:
            attn_output = sp_all_to_all(attn_output, scatter_dim=1, gather_dim=2, mesh=sequence_parallel_mesh)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        meta_q_proj: Optional[torch.Tensor] = None,
        meta_k_proj: Optional[torch.Tensor] = None,
        meta_v_proj: Optional[torch.Tensor] = None,
        meta_o_proj: Optional[torch.Tensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]

        layer_idx_qkv = self.layer_idx if getattr(self.config, "qkv_moe_scalar", False) else None
        layer_idx_o = self.layer_idx if getattr(self.config, "o_moe_scalar", False) else None
        query_states, key_states, value_states = self.cal_qkv(
            hidden_states, 
            position_embeddings, 
            past_key_value, 
            cache_position, 
            meta_q_proj, 
            meta_k_proj, 
            meta_v_proj, 
            layer_idx_qkv,
            **kwargs
        )

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
                logger.warning_once(
                    "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                    'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
                )
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        sequence_parallel_mesh = kwargs.pop("sequence_parallel_mesh", None)
        attn_output = self.cal_o(attn_output, input_shape, sequence_parallel_mesh, meta_o_proj, layer_idx_o)

        return attn_output, attn_weights


class Qwen3MoePreLayer(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        # 本 config _attn_type 恒为 'gqa_norm'，仅保留该注意力实现。
        assert getattr(config, '_attn_type', '') == 'gqa_norm', (
            f"qwen3_moe (simplified) only supports _attn_type='gqa_norm', got {getattr(config, '_attn_type', '')}"
        )
        self.self_attn = Qwen3MoeGQAWithNormAttention(config=config, layer_idx=layer_idx)
        self.input_layernorm = Qwen3MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        output_attentions: bool,
        use_cache: bool,
        cache_position: torch.LongTensor,
        position_embeddings: torch.Tensor,
        meta_q_proj: torch.Tensor,
        meta_k_proj: torch.Tensor,
        meta_v_proj: torch.Tensor,
        meta_o_proj: torch.Tensor,
        **kwargs,
    ):  

        residual_i = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, self_attn_weights_i = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            meta_q_proj=meta_q_proj,
            meta_k_proj=meta_k_proj,
            meta_v_proj=meta_v_proj,
            meta_o_proj=meta_o_proj,
            **kwargs,
        )
        hidden_states = residual_i + hidden_states
        residual_i = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return hidden_states, residual_i


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.config = config
        self.micro_forward = (
            config.micro_forward and layer_idx >= config.first_k_dense_replace
        )
        self.layer_idx = layer_idx
        self.n_shared_experts = config.n_shared_experts

        if layer_idx >= config.first_k_dense_replace:
            # MoE 层恒为 Qwen3Moe
            self.mlp = Qwen3Moe(config)
        else:
            self.mlp = Qwen3MoeMLP(config)

        # linear_to_moe=False，注意力子层用原 config 构建
        self.moe_pre_layer = Qwen3MoePreLayer(config, layer_idx)

    def forward(
        self,
        *hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        output_router_logits: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  
        meta_mlp: Optional[nn.Module] = None, # self.meta_mlp
        meta_q_proj: Optional[nn.Module] = None,
        meta_k_proj: Optional[nn.Module] = None,
        meta_v_proj: Optional[nn.Module] = None,
        meta_o_proj: Optional[nn.Module] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[
        torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]
    ]:  
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        if type(hidden_states) == tuple:
            hidden_states = hidden_states[0]

        hidden_shape = None
        if isinstance(kwargs['max_length_q'], (list, tuple)):
            max_seqlen = kwargs['max_length_q']
            cu_seq_lens = kwargs['cu_seq_lens_k']

            if isinstance(max_seqlen, list):
                # TODO: 可以考虑在这个地方移除 padding 来加速计算
                max_seqlen = max(max_seqlen)

                new_cumulative_lengths = [cu_seq_lens[0]]
                sum_cum_max = cu_seq_lens[0][-1]

                for _cumulative_lengths in cu_seq_lens[1:]:
                    _cumulative_lengths = _cumulative_lengths[1:].clone()
                    _cumulative_lengths += sum_cum_max
                    new_cumulative_lengths.append(_cumulative_lengths)
                    sum_cum_max = _cumulative_lengths[-1]
                cu_seq_lens = torch.cat(new_cumulative_lengths)

            kwargs['max_length_q'] = max_seqlen
            kwargs['max_length_k'] = max_seqlen
            kwargs['cu_seq_lens_q'] = cu_seq_lens
            kwargs['cu_seq_lens_k'] = cu_seq_lens

            hidden_shape = hidden_states.shape
            hidden_states = hidden_states.flatten(0, 1)[None] # (1, bs * seq_len, hidden_dim)
            position_ids = position_ids.flatten(0, 1)[None] # [1, 1024]
            cos, sin = position_embeddings
            cos = cos.flatten(0, 1)[None]
            sin = sin.flatten(0, 1)[None]
            position_embeddings=(cos, sin)

        hidden_states, residual = self.moe_pre_layer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            meta_q_proj=meta_q_proj,
            meta_k_proj=meta_k_proj,
            meta_v_proj=meta_v_proj,
            meta_o_proj=meta_o_proj,
            **kwargs,
        )
        layer_idx_mlp = self.layer_idx if getattr(self.config, "mlp_moe_scalar", False) else None
        # 本 config meta_mlp 恒为 None，直接走 self.mlp
        hidden_states = self.mlp(hidden_states,layer_idx_mlp)

        if hidden_shape is not None:
            # Reverse hidden_states: (1, bs*seq_len, hidden_dim) -> (bs, seq_len, hidden_dim)
            hidden_states = hidden_states.reshape(hidden_shape)
            residual = residual.reshape(hidden_shape)

        if isinstance(hidden_states, tuple):
            hidden_states, scores = hidden_states
        else:
            scores = None
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        if output_router_logits:
            outputs += (scores,)

        return outputs


QWEN3_MOE_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`Qwen3MoeConfig`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare Qwen3Moe Model outputting raw hidden-states without any specific head on top.",
    QWEN3_MOE_START_DOCSTRING,
)
class Qwen3MoePreTrainedModel(PreTrainedModel):
    config_class = Qwen3MoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3MoeDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        pass

Qwen3Moe_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`.

            [What are position IDs?](../glossary#position-ids)
        past_key_values (`Cache` or `tuple(tuple(torch.FloatTensor))`, *optional*):
            Pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used to speed up sequential decoding. This typically consists in the `past_key_values`
            returned by the model at a previous stage of decoding, when `use_cache=True` or `config.use_cache=True`.

            Two formats are allowed:
            - a [`~cache_utils.Cache`] instance;
            - Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
            shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`). This is also known as the legacy
            cache format.

            The model will output the same cache format that is fed as input. If no `past_key_values` are passed, the
            legacy cache format will be returned.

            If `past_key_values` are used, the user can optionally input only the last `input_ids` (those that don't
            have their past key value states given to this model) of shape `(batch_size, 1)` instead of all `input_ids`
            of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""


@add_start_docstrings(
    "The bare Qwen3Moe Model outputting raw hidden-states without any specific head on top.",
    Qwen3Moe_INPUTS_DOCSTRING,
)
class Qwen3MoeModel(Qwen3MoePreTrainedModel):
    """Transformer decoder consisting of *config.num_hidden_layers* layers.
    Each layer is a [`Qwen3MoeDecoderLayer`]

    Args:
        config: Qwen3MoeConfig
    """

    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.61.*"]

    def __init__(self, config: Qwen3MoeConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.micro_forward = config.micro_forward
        self.first_k_dense_replace = config.first_k_dense_replace

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )

        # 顶层辅助 mlp / 注意力投影 MoE 均不构建
        self.meta_mlp = None
        self.meta_q_proj = None
        self.meta_k_proj = None
        self.meta_v_proj = None
        self.meta_o_proj = None

        self.layers = nn.ModuleList(
            [
                Qwen3MoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3MoeRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # print("Qwen3MoeModel init: Here, Here, Here")

        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @add_start_docstrings_to_model_forward(Qwen3Moe_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        # Base forward is intentionally disabled: training runs through the Hybrid
        # patch (HybridQwen3MoeForCasualLM) and eval through a separate qwen3_moe_pure
        # class, neither of which calls this method. Base modeling only contributes
        # module structure (__init__) and _init_weights. If this ever fires, that
        # assumption has broken somewhere and needs investigating before proceeding.
        raise NotImplementedError(
            "Qwen3MoeModel.forward is not used: training goes through the Hybrid "
            "patch and eval through a separate qwen3_moe_pure implementation."
        )
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # retrieve input_ids and inputs_embeds
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        # TODO (joao): remove this exception in v4.56 -- it exists for users that try to pass a legacy cache
        if not isinstance(past_key_values, (type(None), Cache)):
            raise ValueError("The `past_key_values` should be either a `Cache` object or `None`.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask,
            inputs_embeds,
            cache_position,
            past_key_values,
            output_attentions,
        )

        # embed positions
        hidden_states = inputs_embeds

        # create posiution embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for layer_idx, decoder_layer in enumerate(
            self.layers[: self.config.num_hidden_layers]
        ):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **flash_attn_kwargs,
                )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        output = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
        return output if return_dict else output.to_tuple()

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and (attention_mask == 0.0).any():
                return attention_mask
            return None


        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        using_static_cache = isinstance(past_key_values, StaticCache)

        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        if (
            self.config._attn_implementation == "sdpa"
            and not using_static_cache
            and not output_attentions
        ):
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        sequence_length = input_tensor.shape[1]
        if using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu"]
            and not output_attentions
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            min_dtype = torch.finfo(dtype).min
            causal_mask = AttentionMaskConverter._unmask_unattended(
                causal_mask, min_dtype
            )

        return causal_mask


class KwargsForCausalLM(FlashAttentionKwargs, LossKwargs): ...


def _init_weights(module, config=None):
    std = config.initializer_range
    # init_scale_factor = config.routed_scaling_factor # TODO Check it 
    
    if isinstance(module, nn.Linear):
        device = module.weight.data.device
        if device == torch.device("meta"):
            return
        module.weight.data.normal_(mean=0.0, std=std)
        if module.bias is not None:
            module.bias.data.zero_()
        module.to(device)

    elif isinstance(module, nn.Embedding):
        device = module.weight.data.device
        if device == torch.device("meta"):
            return
        module.weight.data.normal_(mean=0.0, std=std)
        module.to(device)
        
    elif isinstance(module, MoEBlock):
        device = module.fused_w1w3.weight.data.device
        if device == torch.device("meta"):
            return
        from xpuyu.modelings.internlm3.moe_train import scaled_init_method_normal, get_layer_idx

        if isinstance(module.fused_w1w3.weight.data, DTensor):
            module.fused_w1w3.weight.data.to_local().normal_(mean=0.0, std=std)
            # nn.init.normal_(module.fused_w1w3.data.to_local(), mean=0.0, std=std)
            try:
                scaled_init_method_normal(sigma=std, num_layers=get_layer_idx(module.name))(module.w2.weight.data.to_local())
            except:
                scaled_init_method_normal(sigma=std)(module.w2.weight.data.to_local())
        else:
            module.fused_w1w3.weight.data.normal_(mean=0.0, std=std)
            # nn.init.normal_(module.fused_w1w3.data, mean=0.0, std=std)
            try:
                scaled_init_method_normal(sigma=std, num_layers=get_layer_idx(module.name))(module.w2.weight.data)
            except:
                scaled_init_method_normal(sigma=std)(module.w2.weight.data)
            
        module.to(device)


class Qwen3MoeForCausalLM(Qwen3MoePreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3MoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        self.aux_loss_alpha = config.aux_loss_alpha
        self.num_experts = config.n_routed_experts
        self.num_experts_per_tok = config.num_experts_per_tok

        # Initialize weights and apply final processing
        # we scale the weight in wv, o_proj, w1, down_proj, w3,
        # module name is necessary during init weights
        for name, module in self.named_modules():
            module.name = name
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @add_start_docstrings_to_model_forward(Qwen3Moe_INPUTS_DOCSTRING)
    @replace_return_docstrings(
        output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC
    )
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

            logits_to_keep (`int` or `torch.Tensor`, *optional*):
                If an `int`, compute logits for the last `logits_to_keep` tokens. If `0`, calculate logits for all
                `input_ids` (special case). Only last token logits are needed for generation, and calculating them only for that
                token can save memory, which becomes pretty significant for long sequences or large vocabulary size.
                If a `torch.Tensor`, must be 1D corresponding to the indices to keep in the sequence length dimension.
                This is useful when using packed tensor format (single dimension for batch and sequence length).

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen3MoeForCausalLM

        >>> model = Qwen3MoeForCausalLM.from_pretrained("Qwen/Qwen3-MoE")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-MoE")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = (
            slice(-num_logits_to_keep, None)
            if isinstance(num_logits_to_keep, int)
            else num_logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
