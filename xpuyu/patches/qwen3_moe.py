import json
import math
import os
import shutil
import types
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.distributions
import torch.nn as nn
import torch.nn.functional as F
from mmengine import mkdir_or_exist
from packaging import version
from safetensors.torch import save_file
from torch import distributed as dist
from torch.distributed._composable.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    fully_shard,
)
from torch.distributed._functional_collectives import all_reduce
from torch.distributed._tensor import DTensor, distribute_tensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate
from tqdm import tqdm
from xtuner._lite import get_logger
from xtuner._lite.accelerate import liger_kernel_is_available
from xtuner._lite.accelerate.float8_gmm.float8_linear_tile_wise import TileWiseFloat8Linear
from xtuner._lite.accelerate.ops.rms_norm import rms_norm_fn
from xtuner._lite.patches.base import (
    FSDPConfig,
    HFCheckpointLoader,
    ModelConfig,
    lazy_init_fn,
)
from xtuner._lite.patches.llama import all_to_all
from xtuner._lite.utils.misc import XTUNER_DETERMINISTIC

from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import (
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from xpuyu.modelings.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeForCausalLM,
    Qwen3MoeModel,
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
    KwargsForCausalLM,
    _init_weights,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)
from xpuyu.modelings.internlm3.modeling_internlm3_moe import _compute_aux_loss_func as no_bias_compute_aux_loss_func
from xpuyu.ops.dequant_kernel import weight_dequant
from xpuyu.ops.quant_kernel import cast_to_per_block_fp8
from xpuyu.patches.internlm3 import HybridInternLM3MoEForCausalLM
from xpuyu.utils.misc import replace_compile

from xpuyu.patches.internlm3 import _apply_ep, _replicate_other_params


logger = get_logger()


class _AllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, group, tensor):
        ctx.group = group
        ctx.op = op
        tensor = tensor.clone(memory_format=torch.contiguous_format)
        tensor = all_reduce(tensor, op, group=group)
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        return (None, None) + (_AllReduce.apply(ctx.op, ctx.group, grad_output),)


def all_reduce_autograd(tensor, op, group):
    return _AllReduce.apply(op, group, tensor)


@torch.compile(fullgraph=True)
def _cal_loss(router_logits, num_routed_experts, num_experts_per_tok, aux_loss_global_average, attention_mask):
    num_layers = router_logits.shape[0]
    router_logits = router_logits.float()  # (nlayers, seq, ne)

    routing_weights = router_logits / torch.sum(router_logits, dim=-1, keepdim=True)

    _, selected_experts = torch.topk(routing_weights, num_experts_per_tok, dim=-1)
    selected_experts_flat = selected_experts.view(num_layers, -1)
    offset = torch.arange(num_layers, device=router_logits.device).unsqueeze(1) * num_routed_experts
    selected_experts_offset = selected_experts_flat + offset
    tokens_per_expert_flat = torch.histc(
        selected_experts_offset.view(-1),
        bins=num_layers * num_routed_experts,
        min=0,
        max=num_layers * num_routed_experts,
    )
    tokens_per_expert = tokens_per_expert_flat.view(num_layers, num_routed_experts)  # (nlayers, ne)

    tokens_per_expert_global = tokens_per_expert.to(routing_weights.dtype)  # (nlayers, ne)
    if aux_loss_global_average and dist.is_initialized():
        tokens_per_expert_global = all_reduce(tokens_per_expert_global, "sum", dist.group.WORLD)  # (nlayers, ne)
        tokens_global = tokens_per_expert_global.sum(-1)  # (nlayers, )
        seqlen_global = tokens_global // num_experts_per_tok
        routing_weights_sum_global = all_reduce_autograd(
            routing_weights.sum(dim=1), "sum", dist.group.WORLD
        )  # (nlayers, )
        routing_weights_mean_global = routing_weights_sum_global / seqlen_global.unsqueeze(-1)
        scale_global = num_routed_experts / tokens_global

        tokens_per_expert_global_for_bias = tokens_per_expert_global
    else:
        scale_global = num_routed_experts / (router_logits.shape[1] * num_experts_per_tok)
        routing_weights_mean_global = routing_weights.mean(dim=1)

        if dist.is_initialized():
            tokens_per_expert_global_for_bias = all_reduce(tokens_per_expert_global, "sum", dist.group.WORLD)

    balancing_loss = scale_global * (tokens_per_expert_global * routing_weights_mean_global).sum(-1)
    balancing_loss = balancing_loss.sum()

    return balancing_loss, tokens_per_expert_global_for_bias.detach_()


def _compute_aux_loss_func(
    router_logits_all_layers,
    num_routed_experts,
    num_experts_per_tok,
    attention_mask=None,
    aux_loss_global_average=False,
):
    if len(router_logits_all_layers) == 0:
        return 0, 0

    router_logits = torch.stack(router_logits_all_layers, dim=0)  # (nlayers, seq, topk)
    if attention_mask is not None:
        attention_mask = attention_mask.view(-1).bool()  # (seq, )
        router_logits = router_logits[:, attention_mask]

    return _cal_loss(router_logits, num_routed_experts, num_experts_per_tok, aux_loss_global_average, attention_mask)


class _UnusedAttnSentinel(nn.Module):
    """Placeholder class for `attn_cls`. The model never instantiates it, so the base
    class's `isinstance(module, attn_cls)` check in `dispatch_hf_code` never matches
    and attention is left un-patched, running through
    `Qwen3MoeGQAWithNormAttention.forward` as-is."""
    pass


class HybridQwen3MoeForCasualLM(HybridInternLM3MoEForCausalLM):
    rotary_emb_cls = Qwen3MoeRotaryEmbedding
    attn_cls = _UnusedAttnSentinel  # no instance of this class exists, so attention is never patched
    layer_cls = Qwen3MoeDecoderLayer
    causal_cls = Qwen3MoeForCausalLM
    model_cls = Qwen3MoeModel
    rms_norm_cls = Qwen3MoeRMSNorm

    def __init__(self, model, fsdp_config=None):
        # NOTE: Why we set fsdp_config.max_length to None?
        # Because we need to set max_length to None in the parent class.
        # If we don't do this, the max_length will be passed to the parent class.
        # And the parent class will set max_length to the config.
        _max_length = fsdp_config.max_length
        fsdp_config.max_length = None
        super().__init__(model, fsdp_config)
        fsdp_config.max_length = _max_length

        if fsdp_config.max_length is not None:
            # TODO: How to process yarn? This part is different from InternLM3
            self.patched_model.model.rotary_emb = Qwen3MoeRotaryEmbedding(self.patched_model.config).to(
                self.device_type
            )

        # bf16 训练，enable_fp8 恒为 False：fp8 tile-wise RMSNorm 派发去掉；
        # fully_shard/save_pretrained 里其余受 enable_fp8 门控的分支保留为 inert，不影响 save 逻辑。

    @staticmethod
    def patched_casual_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        balancing_loss_global_average: bool = True,
        label_shifted=False,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[Tuple, MoeCausalLMOutputWithPast]:
        # print("patched_casual_forward: Here, Here, Here")
        # exit()
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        seq_aux = self.config.seq_aux

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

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

        hidden_states = outputs[0]

        if labels is None:
            loss = None

            logits = self.lm_head(hidden_states)
            if isinstance(logits, DTensor):
                logits = logits.to_local()
        else:
            if liger_kernel_is_available():
                # unable to return logits when using Liger Kernel
                logits = None

                if label_shifted:
                    shift_hidden_states = hidden_states
                    shift_labels = labels
                else:
                    shift_hidden_states = hidden_states[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()

                shift_hidden_states = shift_hidden_states.view(-1, self.config.hidden_size)
                shift_labels = shift_labels.view(-1)
                shift_labels = shift_labels.to(shift_hidden_states.device)

                from liger_kernel.transformers.fused_linear_cross_entropy import (
                    LigerFusedLinearCrossEntropyLoss,
                )

                loss_fct = LigerFusedLinearCrossEntropyLoss()

                lm_head_weight = self.lm_head.weight
                if isinstance(lm_head_weight, DTensor):
                    # assert isinstance(shift_hidden_states, DTensor)
                    # shift_hidden_states = shift_hidden_states.to_local()
                    lm_head_weight = self.lm_head.weight.to_local()

                loss = loss_fct(lm_head_weight, shift_hidden_states, shift_labels, self.lm_head.bias)
            else:
                logits = self.lm_head(hidden_states)

                if label_shifted:
                    shift_logits = logits
                    shift_labels = labels
                else:
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()

                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1)
                shift_labels = shift_labels.to(shift_logits.device)

                loss_fct = torch.nn.CrossEntropyLoss()
                loss = loss_fct(shift_logits, shift_labels)

        aux_loss = None
        if seq_aux:
            if attention_mask is None:
                # compatible with micro-batch
                attention_mask = input_ids.view(1, -1) != 0  # pad token id is 0

            if getattr(self.config, "_balance_loss_type", "") == "no_bias":
                balancing_loss, z_loss = no_bias_compute_aux_loss_func(
                    outputs.router_logits if return_dict else outputs[-1],
                    self.num_experts,
                    self.num_experts_per_tok,
                    attention_mask=attention_mask,
                    aux_loss_global_average=balancing_loss_global_average,
                )
                aux_loss = (self.aux_loss_alpha * balancing_loss, 0.0 * z_loss)
            else:
                balancing_loss, tokens_per_expert_global_all_layers = _compute_aux_loss_func(
                    outputs.router_logits if return_dict else outputs[-1],
                    self.num_experts,
                    self.num_experts_per_tok,
                    attention_mask=attention_mask,
                    aux_loss_global_average=balancing_loss_global_average,
                )
                aux_loss = (
                    self.aux_loss_alpha * balancing_loss,
                    torch.tensor(0.0, device=balancing_loss.device),
                    tokens_per_expert_global_all_layers,
                )

        if not return_dict:
            # output = (logits,) + outputs[1:]
            # return (loss,) + output if loss is not None else output
            raise NotImplementedError()

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    @staticmethod
    def patched_model_forward(
        self: Qwen3MoeModel,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[Tuple, MoeModelOutputWithPast]:
        # print("patched_model_forward: Here, Here, Here")
        # exit()
        if XTUNER_DETERMINISTIC:
            # TODO: Require flash-attn >= 2.6
            flash_attn_kwargs["deterministic"] = True  # type: ignore
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        seq_aux = self.config.seq_aux

        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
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
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        all_router_logits = () if seq_aux else None

        if self.config.micro_forward:
            # position_embeddings is tuple
            position_embeddings_cos = position_embeddings[0]
            position_embeddings_sin = position_embeddings[1]
            position_embeddings_microbs = tuple(
                (
                    position_embeddings_cos[i : i + 1, ...],
                    position_embeddings_sin[i : i + 1, ...],
                )
                for i in range(position_embeddings_cos.shape[0])
            )

        # print(f"meta_mlp: {self.meta_mlp}")
        # print("Here, Here, Here, xpuyu-dev/xpuyu/patches/qwen3_moe.py patched_model_forward")
        # print("Here, Here, Here")
        # exit()

        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            # print("decoderlayerIdx:", layer_idx)
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if (
                layer_idx >= self.first_k_dense_replace
                and self.micro_forward
                and isinstance(hidden_states, torch.Tensor)
            ):
                hidden_states = torch.split(hidden_states, 1, dim=0)

            if layer_idx >= self.first_k_dense_replace and self.micro_forward:
                position_embeddings = position_embeddings_microbs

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
                # 为了兼容可重入式 checkpoint，需要确保需要计算梯度的输入输出必须是 tensor，而非 list[tensor] 嵌套格式
                if isinstance(hidden_states, (list, tuple)):
                    layer_outputs = decoder_layer(
                        *hidden_states,  # 如果是 list 则拆开分成多个 tensor 输入，否则不会计算梯度
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        output_attentions=output_attentions,
                        output_router_logits=seq_aux,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        **flash_attn_kwargs,
                    )  
                    if seq_aux:
                        hidden_states = layer_outputs[: len(layer_outputs) // 2]
                        router_logits = layer_outputs[len(layer_outputs) // 2 :]
                        layer_outputs = [hidden_states, router_logits]
                    else:
                        layer_outputs = [layer_outputs]
                else:
                    layer_outputs = decoder_layer(
                        hidden_states,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        output_attentions=output_attentions,
                        output_router_logits=seq_aux,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        meta_mlp=self.meta_mlp,
                        meta_q_proj=self.meta_q_proj,
                        meta_k_proj=self.meta_k_proj,
                        meta_v_proj=self.meta_v_proj,
                        meta_o_proj=self.meta_o_proj,
                        **flash_attn_kwargs,
                    )
            hidden_states = layer_outputs[0]  # [1, 3692, 7168]

            if self.micro_forward and layer_idx >= self.first_k_dense_replace:
                assert isinstance(hidden_states, (list, tuple)), f"Expected list or tuple, got {type(hidden_states)}"

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            if seq_aux and layer_outputs[-1] is not None:
                if self.config.micro_forward:
                    assert isinstance(layer_outputs[-1], (list, tuple))
                    x = torch.cat(layer_outputs[-1], dim=0)
                    all_router_logits += (x,)
                else:
                    all_router_logits += (layer_outputs[-1],)
        
        if self.micro_forward:
            assert isinstance(hidden_states, (list, tuple))
            hidden_states = torch.cat(hidden_states, dim=0)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        output = MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            router_logits=all_router_logits,
        )
        return output if return_dict else output.to_tuple()

    def init_model_config(self, fsdp_config: FSDPConfig):
        assert self.patched_model.config.num_key_value_heads >= fsdp_config.tp_size
        assert self.patched_model.config.num_key_value_heads % fsdp_config.tp_size == 0

        self._model_config = ModelConfig(
            num_hidden_layers=self.patched_model.config.num_hidden_layers,
            num_attention_heads=self.patched_model.config.num_attention_heads,
            num_key_value_heads=self.patched_model.config.num_key_value_heads // fsdp_config.tp_size,
            hidden_size=self.patched_model.config.hidden_size,
            intermediate_size=self.patched_model.config.intermediate_size,
            vocab_size=self.patched_model.config.vocab_size,
            # TODO: This is different from InternLM3MOE
            head_dim=self.patched_model.config.hidden_size // self.patched_model.config.num_attention_heads,
        )

    def apply_ep_checkpoint_load(self, layer, layer_idx, hf_checkpoint_loader, is_tile_wise_fp8=False):
        ep_rank = self.ep_mesh.get_local_rank()
        ep_size = self.ep_mesh.size()
        num_experts = self._patched_model.config.n_routed_experts
        n_local_experts = num_experts // ep_size

        for sub_name, param in layer.state_dict().items():
            full_name = f"model.layers.{layer_idx}.{sub_name}"
            full_name = replace_compile(full_name)

            if "e_score_correction_bias" in sub_name:
                # NOTE: e_score_correction_bias is a buffer, not a parameter
                param.data.copy_(hf_checkpoint_loader.load(full_name).contiguous())
                continue

            if layer_idx < self._patched_model.config.first_k_dense_replace:
                full_name_scale_inv = full_name + "_scale_inv"
                if full_name_scale_inv in hf_checkpoint_loader.weight_map.keys():
                    # use fp8: convert it to bf16
                    loaded_tensor = hf_checkpoint_loader.load(full_name)
                    scale_inv_tensor = hf_checkpoint_loader.load(full_name_scale_inv)
                    loaded_tensor = weight_dequant(loaded_tensor.cuda(), scale_inv_tensor.cuda())
                else:
                    loaded_tensor = hf_checkpoint_loader.load(full_name)

                if isinstance(param, DTensor):
                    param = param._local_tensor

                loaded_tensor = loaded_tensor.contiguous()

                if param.shape == loaded_tensor.shape:
                    param.data.copy_(loaded_tensor)
                elif is_tile_wise_fp8:

                    assert param.numel() >= loaded_tensor.numel(), (
                        f"param name {full_name} param.shape {param.shape} loaded_tensor.shape {loaded_tensor.shape}"
                    )

                    param.data.zero_()
                    torch.as_strided(param.data, (*loaded_tensor.shape,), stride=param.data.stride()).copy_(
                        loaded_tensor
                    )
                else:
                    raise RuntimeError(
                        f"The shape of {full_name} ({param.shape}) "
                        f"is inconsistent with that in the checkpoint({loaded_tensor.shape}), "
                        "it is initialized to 0 by default."
                    )
            else:
                # MoE Layers - Already GroupedLinear as we have called `_apply_ep`
                if "fused_w1w3" in sub_name:
                    assert "fused_w1w3.weight" in sub_name, f"we got {sub_name} but expect fused_w1w3.weight"

                    gate_intermediate = getattr(self.patched_model.config, "moe_gate_intermediate", True)
                    if gate_intermediate:
                        w1_list, w3_list = [], []
                        for eid in range(num_experts):
                            if eid // n_local_experts == ep_rank:
                                w1_name = full_name.replace("fused_w1w3.weight", f"{eid}.up_proj.weight")
                                w3_name = full_name.replace("fused_w1w3.weight", f"{eid}.gate_proj.weight")

                                w1_scale_inv_name, w3_scale_inv_name = (
                                    w1_name + "_scale_inv",
                                    w3_name + "_scale_inv",
                                )

                                if (
                                    w1_scale_inv_name in hf_checkpoint_loader.weight_map.keys()
                                    and w3_scale_inv_name in hf_checkpoint_loader.weight_map.keys()
                                ):
                                    # use fp8: convert it to bf16
                                    w1_weight = hf_checkpoint_loader.load(w1_name)
                                    w3_weight = hf_checkpoint_loader.load(w3_name)
                                    w1_scale_inv = hf_checkpoint_loader.load(w1_scale_inv_name)
                                    w3_scale_inv = hf_checkpoint_loader.load(w3_scale_inv_name)
                                    w1 = weight_dequant(w1_weight.cuda(), w1_scale_inv.cuda())
                                    w3 = weight_dequant(w3_weight.cuda(), w3_scale_inv.cuda())
                                else:
                                    # use bf16
                                    w1 = hf_checkpoint_loader.load(w1_name)
                                    w3 = hf_checkpoint_loader.load(w3_name)

                                if w1 is not None and w3 is not None:
                                    w1_list.append(w1)
                                    w3_list.append(w3)

                        if w1_list and w3_list:
                            # Note: w1 denotes the up_proj weight and w3 denotes the gate_proj weight, be careful for the order.
                            fused = (
                                torch.cat(
                                    [torch.cat([w3_list[e], w1_list[e]], dim=0) for e in range(n_local_experts)],
                                    dim=0,
                                )
                                .cuda()
                                .contiguous()
                            )
                            if isinstance(param, DTensor):
                                param.to_local().data.copy_(fused)
                            else:
                                param.data.copy_(fused.contiguous())
                        else:
                            raise NotImplementedError
                    else:
                        w1_list = []
                        for eid in range(num_experts):
                            if eid // n_local_experts == ep_rank:
                                w1_name = full_name.replace("fused_w1w3.weight", f"{eid}.up_proj.weight")
                                w1_scale_inv_name = w1_name + "_scale_inv"
                                if w1_scale_inv_name in hf_checkpoint_loader.weight_map.keys():
                                    w1_weight = hf_checkpoint_loader.load(w1_name)
                                    w1_scale_inv = hf_checkpoint_loader.load(w1_scale_inv_name)
                                    w1 = weight_dequant(w1_weight.cuda(), w1_scale_inv.cuda())
                                else:
                                    w1 = hf_checkpoint_loader.load(w1_name)
                                if w1 is not None:
                                    w1_list.append(w1)

                        if w1_list:
                            fused = torch.cat(w1_list, dim=0).cuda().contiguous()
                            if isinstance(param, DTensor):
                                param.to_local().data.copy_(fused)
                            else:
                                param.data.copy_(fused.contiguous())
                        else:
                            raise NotImplementedError

                elif "w2" in sub_name:
                    assert "w2.weight" in sub_name, f"we expect w2.weight but got {sub_name}"

                    # Collect individual expert weights for this EP rank
                    w2_list = []
                    for eid in range(num_experts):
                        if eid // n_local_experts == ep_rank:
                            w2_name = full_name.replace("w2.weight", f"{eid}.down_proj.weight")
                            w2_scale_inv_name = w2_name + "_scale_inv"
                            if w2_scale_inv_name in hf_checkpoint_loader.weight_map.keys():
                                # use fp8: convert it to bf16
                                w2_weight = hf_checkpoint_loader.load(w2_name)
                                w2_scale_inv = hf_checkpoint_loader.load(w2_scale_inv_name)
                                w2 = weight_dequant(w2_weight.cuda(), w2_scale_inv.cuda())
                            else:
                                # use bf16
                                w2 = hf_checkpoint_loader.load(w2_name)

                            if w2 is not None:
                                w2_list.append(w2)

                    if w2_list:
                        # Fuse the expert weights for this EP rank
                        fused = torch.cat(w2_list, dim=0).cuda().contiguous()
                        if isinstance(param, DTensor):
                            param.to_local().data.copy_(fused)
                        else:
                            param.data.copy_(fused)
                    else:
                        raise NotImplementedError
                else:
                    # Non-expert parameters
                    full_name = replace_compile(full_name)

                    # qwen-moe
                    if "mlp.gate.gate.weight" in full_name:
                        full_name = full_name.replace("mlp.gate.gate.weight", "mlp.gate.weight")

                    # dequant from fp8 to bf16
                    full_name_scale_inv = full_name + "_scale_inv"
                    if full_name_scale_inv in hf_checkpoint_loader.weight_map.keys():
                        # use fp8: convert it to bf16
                        loaded_tensor = hf_checkpoint_loader.load(full_name)
                        scale_inv_tensor = hf_checkpoint_loader.load(full_name_scale_inv)
                        loaded_tensor = weight_dequant(loaded_tensor.cuda(), scale_inv_tensor.cuda())
                    else:
                        # use bf16
                        loaded_tensor = hf_checkpoint_loader.load(full_name)

                    if isinstance(param, DTensor):
                        param = param._local_tensor

                    if loaded_tensor is None:
                        print(f"{full_name} is missing in the checkpoint")
                    else:
                        loaded_tensor = loaded_tensor.cuda().contiguous()

                        if param.shape == loaded_tensor.shape:
                            param.data.copy_(loaded_tensor)
                        elif is_tile_wise_fp8:
                            # we expand the out_features / in_features to
                            # make fsdp compatible with block-wise fp8
                            # in Float8Handler.convert_to_float8_training
                            assert param.numel() >= loaded_tensor.numel(), (
                                f"param name {full_name} param.shape {param.shape} loaded_tensor.shape {loaded_tensor.shape}"
                            )
                            # 把 pad 部分置零，opt.step() 的时候 weight decay 不会影响 pad 部分的数值 (w = w * (1 - lr * wd))
                            # 由于 pad 部分的 grad 一直是 0，pad 部分的数值恒为 0
                            param.data.zero_()
                            torch.as_strided(param.data, (*loaded_tensor.shape,), stride=param.data.stride()).copy_(
                                loaded_tensor
                            )
                        else:
                            raise RuntimeError(
                                f"The shape of {full_name} ({param.shape}) "
                                f"is inconsistent with that in the checkpoint({loaded_tensor.shape}), "
                                "it is initialized to 0 by default."
                            )

    def fully_shard(self, partial_init_weight=True) -> None:
        mp_policy = MixedPrecisionPolicy(
            param_dtype=self.fsdp_config.param_dtype, reduce_dtype=self.fsdp_config.reduce_dtype
        )

        self.patched_model.model.rotary_emb = self.rotary_emb_cls(self.patched_model.config)

        num_recompute_layers = int(self.model_config.num_hidden_layers * self.fsdp_config.recompute_ratio)

        num_experts = self.patched_model.config.n_routed_experts

        first_k_dense_replace = self.patched_model.config.first_k_dense_replace
        if self._fsdp_config.enable_fp8:
            self._float8_handler.convert_to_float8_training(
                self.patched_model.model, fsdp_size=self.experts_fsdp_mesh.size(), fsdp_shard_dim=0
            )
        if not getattr(self.patched_model.config, "skip_checkpoint", False):
            hf_checkpoint_loader = HFCheckpointLoader(self.patched_model.config._name_or_path)
            param_init_fn = partial(
                lazy_init_fn,
                module2name={mod: name for name, mod in self.patched_model.named_modules()},
                checkpoint_loader=hf_checkpoint_loader,
                ep_mesh=self.ep_mesh,
                is_tile_wise_fp8=self.fsdp_config.enable_fp8
                and self.fsdp_config.scaling_granularity_gemm == "tilewise",
            )

        if self.fsdp_config.enable_fp8 and torch.distributed.is_initialized():
            os.environ["DG_CACHE_DIR"] = f"/tmp/.deep_gemm-{torch.distributed.get_rank()}"

        for layer_idx, layer in enumerate(tqdm(self.patched_model.model.layers, desc="[Fully Shard]")):
            if self.fsdp_config.ep_size > 1:
                _apply_ep(layer, self.ep_mesh)
                if not self.fsdp_config.disable_non_ep_repeat:
                    _replicate_other_params(layer, self.ep_mesh)

            layer.to_empty(device=torch.cuda.current_device())

            if hasattr(layer.mlp, "gate") and hasattr(layer.mlp.gate, "e_score_correction_bias"):
                layer.mlp.gate.e_score_correction_bias = layer.mlp.gate.e_score_correction_bias.to(torch.float32)

            if not getattr(self.patched_model.config, "skip_checkpoint", False):
                self.apply_ep_checkpoint_load(
                    layer,
                    layer_idx,
                    hf_checkpoint_loader,
                    is_tile_wise_fp8=self.fsdp_config.enable_fp8
                    and self.fsdp_config.scaling_granularity_gemm == "tilewise",
                )

            # self.dispatch_hf_code(layer)
            if self.fsdp_config.torch_compile:
                if layer_idx < first_k_dense_replace:
                    layer = torch.compile(layer)
                    self.patched_model.model.layers[layer_idx] = layer
                else:

                    if layer.mlp is not None:
                        layer.mlp.experts = torch.compile(layer.mlp.experts, fullgraph=True)
                        if hasattr(layer.mlp, "shared_experts"):
                            layer.mlp.shared_experts = torch.compile(layer.mlp.shared_experts, fullgraph=True)

            if layer_idx < num_recompute_layers - 1:
                layer = ptd_checkpoint_wrapper(
                    layer,
                    preserve_rng_state=False,
                    checkpoint_impl=CheckpointImpl.REENTRANT,
                )

            self.patched_model.model.layers[layer_idx] = layer

            if layer_idx >= len(self.patched_model.model.layers) - 1:
                reshard_after_forward = False
            else:
                reshard_after_forward = self.fsdp_config.reshard_after_forward

            fully_shard(
                layer,
                mesh=self.experts_fsdp_mesh,
                mp_policy=mp_policy,
                reshard_after_forward=reshard_after_forward,
                offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
            )

        if version.parse(torch.__version__) >= version.parse("2.5.0"):
            for layer_cur, layer_next in zip(
                self.patched_model.model.layers[:-1],
                self.patched_model.model.layers[1:],
            ):
                layer_cur.set_modules_to_forward_prefetch([layer_next])

        if self.fsdp_config.ep_size > 1:
            if not self.fsdp_config.disable_non_ep_repeat:
                _replicate_other_params(self.patched_model.lm_head, self.ep_mesh)
                _replicate_other_params(self.patched_model.model.embed_tokens, self.ep_mesh)
                _replicate_other_params(self.patched_model.model.norm, self.ep_mesh)

        if not getattr(self.patched_model.config, "skip_checkpoint", False):
            self.patched_model.lm_head.apply(param_init_fn)
            self.patched_model.model.embed_tokens.apply(param_init_fn)
            self.patched_model.model.norm.apply(param_init_fn)
            if self.patched_model.model.meta_mlp is not None:
                self.patched_model.model.meta_mlp.apply(param_init_fn)

                if partial_init_weight and hasattr(self.patched_model.model.meta_mlp, "gate") and hasattr(self.patched_model.model.meta_mlp.gate, "weight"):
                    nn.init.kaiming_uniform_(self.patched_model.model.meta_mlp.gate.weight.to_local(), a=math.sqrt(5))
                    if hasattr(self.patched_model.model.meta_mlp.gate, "e_score_correction_bias"):
                        self.patched_model.model.meta_mlp.gate.e_score_correction_bias.data.zero_()
            if self.patched_model.model.meta_q_proj is not None:
                self.patched_model.model.meta_q_proj.apply(param_init_fn)

                if partial_init_weight and hasattr(self.patched_model.model.meta_q_proj, "gate") and hasattr(self.patched_model.model.meta_q_proj.gate, "weight"):
                    nn.init.kaiming_uniform_(self.patched_model.model.meta_q_proj.gate.weight.to_local(), a=math.sqrt(5))
                    if hasattr(self.patched_model.model.meta_q_proj.gate, "e_score_correction_bias"):
                        self.patched_model.model.meta_q_proj.gate.e_score_correction_bias.data.zero_()
            if self.patched_model.model.meta_k_proj is not None:
                self.patched_model.model.meta_k_proj.apply(param_init_fn)

                if partial_init_weight and hasattr(self.patched_model.model.meta_k_proj, "gate") and hasattr(self.patched_model.model.meta_k_proj.gate, "weight"):
                    nn.init.kaiming_uniform_(self.patched_model.model.meta_k_proj.gate.weight.to_local(), a=math.sqrt(5))
                    if hasattr(self.patched_model.model.meta_k_proj.gate, "e_score_correction_bias"):
                        self.patched_model.model.meta_k_proj.gate.e_score_correction_bias.data.zero_()
            if self.patched_model.model.meta_v_proj is not None:
                self.patched_model.model.meta_v_proj.apply(param_init_fn)

                if partial_init_weight and hasattr(self.patched_model.model.meta_v_proj, "gate") and hasattr(self.patched_model.model.meta_v_proj.gate, "weight"):
                    nn.init.kaiming_uniform_(self.patched_model.model.meta_v_proj.gate.weight.to_local(), a=math.sqrt(5))
                    if hasattr(self.patched_model.model.meta_v_proj.gate, "e_score_correction_bias"):
                        self.patched_model.model.meta_v_proj.gate.e_score_correction_bias.data.zero_()
            if self.patched_model.model.meta_o_proj is not None:
                self.patched_model.model.meta_o_proj.apply(param_init_fn)

                if partial_init_weight and hasattr(self.patched_model.model.meta_o_proj, "gate") and hasattr(self.patched_model.model.meta_o_proj.gate, "weight"):
                    nn.init.kaiming_uniform_(self.patched_model.model.meta_o_proj.gate.weight.to_local(), a=math.sqrt(5))
                    if hasattr(self.patched_model.model.meta_o_proj.gate, "e_score_correction_bias"):
                        self.patched_model.model.meta_o_proj.gate.e_score_correction_bias.data.zero_()
        else:
            self.patched_model.lm_head.to_empty(device=torch.cuda.current_device())
            self.patched_model.model.embed_tokens.to_empty(device=torch.cuda.current_device())
            self.patched_model.model.norm.to_empty(device=torch.cuda.current_device())
            if self.patched_model.model.meta_mlp is not None:
                self.patched_model.model.meta_mlp.to_empty(device=torch.cuda.current_device())

                self.patched_model.model.meta_mlp.experts = torch.compile(self.patched_model.model.meta_mlp.experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_mlp, "shared_experts"):
                    self.patched_model.model.meta_mlp.shared_experts = torch.compile(self.patched_model.model.meta_mlp.shared_experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_mlp, "gate") and hasattr(self.patched_model.model.meta_mlp.gate, "e_score_correction_bias"):
                    self.patched_model.model.meta_mlp.gate.e_score_correction_bias = self.patched_model.model.meta_mlp.gate.e_score_correction_bias.to(torch.float32)
            if self.patched_model.model.meta_q_proj is not None:
                self.patched_model.model.meta_q_proj.to_empty(device=torch.cuda.current_device())

                self.patched_model.model.meta_q_proj.experts = torch.compile(self.patched_model.model.meta_q_proj.experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_q_proj, "shared_experts"):
                    self.patched_model.model.meta_q_proj.shared_experts = torch.compile(self.patched_model.model.meta_q_proj.shared_experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_q_proj, "gate") and hasattr(self.patched_model.model.meta_q_proj.gate, "e_score_correction_bias"):
                    self.patched_model.model.meta_q_proj.gate.e_score_correction_bias = self.patched_model.model.meta_q_proj.gate.e_score_correction_bias.to(torch.float32)
            if self.patched_model.model.meta_k_proj is not None:
                self.patched_model.model.meta_k_proj.to_empty(device=torch.cuda.current_device())

                self.patched_model.model.meta_k_proj.experts = torch.compile(self.patched_model.model.meta_k_proj.experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_k_proj, "shared_experts"):
                    self.patched_model.model.meta_k_proj.shared_experts = torch.compile(self.patched_model.model.meta_k_proj.shared_experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_k_proj, "gate") and hasattr(self.patched_model.model.meta_k_proj.gate, "e_score_correction_bias"):
                    self.patched_model.model.meta_k_proj.gate.e_score_correction_bias = self.patched_model.model.meta_k_proj.gate.e_score_correction_bias.to(torch.float32)
            if self.patched_model.model.meta_v_proj is not None:
                self.patched_model.model.meta_v_proj.to_empty(device=torch.cuda.current_device())

                self.patched_model.model.meta_v_proj.experts = torch.compile(self.patched_model.model.meta_v_proj.experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_v_proj, "shared_experts"):
                    self.patched_model.model.meta_v_proj.shared_experts = torch.compile(self.patched_model.model.meta_v_proj.shared_experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_v_proj, "gate") and hasattr(self.patched_model.model.meta_v_proj.gate, "e_score_correction_bias"):
                    self.patched_model.model.meta_v_proj.gate.e_score_correction_bias = self.patched_model.model.meta_v_proj.gate.e_score_correction_bias.to(torch.float32)
            if self.patched_model.model.meta_o_proj is not None:
                self.patched_model.model.meta_o_proj.to_empty(device=torch.cuda.current_device())

                self.patched_model.model.meta_o_proj.experts = torch.compile(self.patched_model.model.meta_o_proj.experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_o_proj, "shared_experts"):
                    self.patched_model.model.meta_o_proj.shared_experts = torch.compile(self.patched_model.model.meta_o_proj.shared_experts, fullgraph=True)
                if hasattr(self.patched_model.model.meta_o_proj, "gate") and hasattr(self.patched_model.model.meta_o_proj.gate, "e_score_correction_bias"):
                    self.patched_model.model.meta_o_proj.gate.e_score_correction_bias = self.patched_model.model.meta_o_proj.gate.e_score_correction_bias.to(torch.float32)
        
        fully_shard(
            self.patched_model,
            mesh=self.experts_fsdp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=self.fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
        )

        if self._fsdp_config.enable_fp8 and self._fsdp_config.scaling_granularity_gemm == "tilewise":
            from xtuner._lite.accelerate.float8_gmm.float8_linear_tile_wise import TileWiseFloat8Linear

        if getattr(self.patched_model.config, "skip_checkpoint", False) and partial_init_weight:
            for name, module in self.patched_model.named_modules():
                module.name = name

            _partial_init_weights = partial(_init_weights, config=self.patched_model.config)
            self.patched_model.apply(_partial_init_weights)
            for layer in self.patched_model.model.layers:
                if hasattr(layer.mlp, "gate") and hasattr(layer.mlp.gate, "weight"):
                    nn.init.kaiming_uniform_(layer.mlp.gate.weight.to_local(), a=math.sqrt(5))
                    if hasattr(layer.mlp.gate, "e_score_correction_bias"):
                        layer.mlp.gate.e_score_correction_bias.data.zero_()
            for module in self.patched_model.modules():
                if "Qwen3MoeRMSNorm" in type(module).__name__:
                    module.weight.data.to_local().copy_(torch.ones_like(module.weight.data.to_local()))

            if self._fsdp_config.enable_fp8 and self._fsdp_config.scaling_granularity_gemm == "tilewise":
                # 对于被 pad 过的 TileWiseFloat8Linear weight，需要把 pad 部分置零，否则可能会影响 weight scale 的计算
                # skip_checkpoint = False 的时候已经在 _xtuner/xtuner/_lite/patches/base.py lazy_init_fn 里处理过了
                for module in self.patched_model.modules():
                    if (
                        isinstance(module, TileWiseFloat8Linear)
                        and module._out_features_before_pad < module.out_features
                    ):
                        from xtuner._lite.accelerate.float8_gmm.fsdp_utils import (
                            WeightWithDynamicTilewiseFloat8CastTensor,
                        )

                        with torch.no_grad():
                            # 不用考虑 bias 因为 bias 是 bf16 的
                            w = module.weight
                            w_full = w.full_tensor()

                            w_full[module._out_features_before_pad :].copy_(0.0)

                            w_full = WeightWithDynamicTilewiseFloat8CastTensor(
                                w_full,
                                linear_mm_config=module.linear_mm_config,
                                dtype=torch.float8_e4m3fn,
                                ori_shape=w_full.shape,
                            )
                            w_new = nn.Parameter(distribute_tensor(w_full, w.device_mesh, w.placements))
                            module.register_parameter("weight", w_new)

        if self._fsdp_config.enable_fp8 and self._fsdp_config.scaling_granularity_grouped_gemm == "channelwise":
            amax_need_reduce = self.experts_fsdp_mesh.size() * self.ep_mesh.size() > num_experts
            if amax_need_reduce:
                from xtuner._lite.accelerate.float8_gmm.fsdp_utils import init_per_expert_fp8_quant_device_mesh_w2

                init_per_expert_fp8_quant_device_mesh_w2(
                    num_experts, self.experts_fsdp_mesh.size(), self.ep_mesh.size()
                )
        elif self._fsdp_config.enable_fp8 and self._fsdp_config.scaling_granularity_gemm == "tilewise":
            from torch.distributed.fsdp._fully_shard import FSDPModule
            from xtuner._lite.accelerate.float8_gmm.fsdp_utils import (
                set_tilewise_fp8_gmm_reduce_group,
                set_tilewise_fp8_reduce_group,
            )

            set_tilewise_fp8_gmm_reduce_group(self.experts_fsdp_mesh.size(), self.ep_mesh.size())
            fsdp_modules = [module for module in self.patched_model.modules() if isinstance(module, FSDPModule)]
            for fsdp_module in fsdp_modules:
                for fsdp_param in fsdp_module._get_fsdp_state()._fsdp_param_group.fsdp_params:
                    if isinstance(fsdp_param._module_info.module, TileWiseFloat8Linear):
                        set_tilewise_fp8_reduce_group(
                            ori_shape=fsdp_param.sharded_param.shape,  # sharded_param 是 fsdp_param._module_info.module.weight
                            local_shape=fsdp_param._sharded_param_data.shape,  # _sharded_param_data 是 padded_sharded_param.view(-1) 得到的
                            fsdp_size=self.experts_fsdp_mesh.size(),
                            ep_size=self.ep_mesh.size(),
                            shard_dim=0,
                        )

    @staticmethod
    def get_module_from_param_name(module, param_name):
        names = param_name.split(".")[:-1]  # -1 is weight or bias
        for name in names:
            module = getattr(module, name, None)
            if module is None:
                return None
        return module

    def save_pretrained(
        self,
        save_directory: Union[str, os.PathLike],
        save_dtype=torch.bfloat16,
        topk_method: str = "greedy",
        **kwargs,
    ):
        """Save the model to the specified directory with improved error
        handling and synchronization.

        Args:
            save_directory: Directory to save the model
            save_dtype: Data type to save the model (torch.float8_e4m3fn or torch.bfloat16)
            kwargs: Additional arguments
        """
        mkdir_or_exist(save_directory)

        torch.cuda.empty_cache()

        assert save_dtype in [torch.float8_e4m3fn, torch.bfloat16], f"save_dtype {save_dtype} is not supported"

        num_experts = self.patched_model.config.n_routed_experts
        ep_rank = self.ep_mesh.get_local_rank()
        ep_size = self.ep_mesh.size()
        n_local_experts = num_experts // ep_size

        _fsdp_coordinate = self.experts_fsdp_mesh.get_coordinate()
        assert _fsdp_coordinate is not None, "FSDP coordinate is None"
        fsdp_coordinate = _fsdp_coordinate[0]
        if fsdp_coordinate == 0:
            file_save_tasks = []
            executor = ThreadPoolExecutor(max_workers=1)
        else:
            file_save_tasks = None
            executor = None

        # TODO Add layer assignment to different rank
        # ep_index = self.ep_mesh.get_rank()
        # num_layers_per_epgroup = self.patched_model.config.num_hidden_layers // ep_size

        def should_convert_to_fp8(key: str) -> bool:
            """Determine if a bf16 model key should be converted to FP8."""
            excluded_patterns = [".gate.", "layernorm", "lm_head.", "embed_tokens."]
            if any(pattern in key.lower() for pattern in excluded_patterns):
                return False
            return key.endswith("_proj.weight") or ("self_attn.kv_a_proj_with_mqa" in key)

        index = {}
        saved_keys = []

        for layer_idx, layer in enumerate(tqdm(self.patched_model.model.layers, desc="[Save Pretrained]")):
            if layer_idx < self.patched_model.config.first_k_dense_replace:
                # dense layers
                layer.unshard()
                layer_state_dict = {}
                suffix = f"layer-{layer_idx}-dense.safetensors"
                layer_save_path = os.path.join(save_directory, suffix)
                for sub_name, param in layer.state_dict().items():
                    if isinstance(param, DTensor):
                        param = param.full_tensor()
                    if save_dtype == torch.bfloat16:
                        param = param.to(save_dtype)
                    name = f"model.layers.{layer_idx}.{sub_name}"
                    name = replace_compile(name)

                    if dist.get_rank() == 0:
                        module = self.get_module_from_param_name(layer, sub_name)
                        if isinstance(module, TileWiseFloat8Linear):
                            # Some linear modules in self.patched_model has been padded to make
                            # fsdp compatible with block-wise fp8 in Float8Handler.convert_to_float8_training
                            # We need to slice the actually used part out
                            param = torch.as_strided(
                                param,
                                (module._out_features_before_pad, module._in_features_before_pad),
                                stride=param.stride(),
                            )
                        if save_dtype == torch.float8_e4m3fn:
                            if should_convert_to_fp8(name):
                                weight_fp8, weight_scale = cast_to_per_block_fp8(param)
                                layer_state_dict[name] = weight_fp8.contiguous().to("cpu")
                                layer_state_dict[name + "_scale_inv"] = weight_scale.contiguous().to("cpu")
                                index[name] = suffix
                                index[name + "_scale_inv"] = suffix
                            else:  # layernorm case
                                layer_state_dict[name] = param.contiguous().to("cpu")
                                index[name] = suffix
                        elif save_dtype == torch.bfloat16:
                            layer_state_dict[name] = param.contiguous().to("cpu")
                            index[name] = suffix
                        else:
                            raise NotImplementedError(f"save_dtype {save_dtype} is not supported for {name}.")
                    saved_keys.append(name)

                layer.reshard()
                if dist.get_rank() == 0:
                    assert file_save_tasks is not None
                    assert executor is not None
                    torch.cuda.synchronize()
                    torch.cpu.synchronize()
                    task = executor.submit(save_file, layer_state_dict, layer_save_path)
                    file_save_tasks.append(task)
                dist.barrier()
            else:
                # # TODO Add layer assignment to different rank
                # if (layer_idx - self.patched_llm.config.first_k_dense_replace ) // ep_size == ep_index:
                layer.unshard()
                layer_state_dict = {}
                suffix = f"layer-{layer_idx}-ep-{ep_rank}-of-{ep_size}.safetensors"
                layer_save_path = os.path.join(save_directory, suffix)
                for sub_name, param in layer.state_dict().items():
                    name = f"model.layers.{layer_idx}.{sub_name}"
                    if "fused_w1w3" in name:
                        # TODO CHECK it: add assert
                        assert "fused_w1w3.weight" in name, f"we got name {name} but expect fused_w1w2.weight"

                        if isinstance(param, DTensor):
                            if self.ep_mesh.size() > 1:
                                param = param.redistribute(placements=[Replicate(), param.placements[1]])
                                param = param.to_local()
                            else:
                                param = param.full_tensor()

                        if save_dtype == torch.bfloat16:
                            param = param.to(save_dtype)
                            # shape: [ep x dout x 2, din] dout=2048, din=7168

                        w1w3_list = torch.chunk(param, n_local_experts, dim=0)
                        assert len(w1w3_list) == n_local_experts, f"{len(w1w3_list)} and {n_local_experts}"

                        # 按 moe_gate_intermediate 决定专家 MLP 落盘布局：
                        #   True  -> SwiGLU 专家: fused_w1w3=[gate;up] 拆成 gate_proj + up_proj
                        #   False -> plain  专家: fused_w1w3=up，每 expert 直接 up_proj，无 gate_proj
                        gate_intermediate = getattr(self.patched_model.config, "moe_gate_intermediate", True)
                        if gate_intermediate:
                            w1w3_list = [torch.chunk(w1w3, 2, dim=0) for w1w3 in w1w3_list]
                            # when forwarding, w1 denotes the up_proj and w3 denotes the gate_proj, so we need to
                            # pay attention to the order of them to align with the forward process.
                            w1_list = [w1w3[1] for w1w3 in w1w3_list]
                            w3_list = [w1w3[0] for w1w3 in w1w3_list]

                            for eid in range(num_experts):
                                # TODO CHECK it: add .weight
                                w1_name = name.replace("fused_w1w3.weight", f"{eid}.up_proj.weight")
                                w3_name = name.replace("fused_w1w3.weight", f"{eid}.gate_proj.weight")

                                _suffix = f"layer-{layer_idx}-ep-{eid // n_local_experts}-of-{ep_size}.safetensors"
                                w1_name = replace_compile(w1_name)
                                w3_name = replace_compile(w3_name)

                                if save_dtype == torch.float8_e4m3fn:
                                    if should_convert_to_fp8(w1_name) and should_convert_to_fp8(w3_name):
                                        index[w1_name] = _suffix
                                        index[w3_name] = _suffix
                                        index[w1_name + "_scale_inv"] = _suffix
                                        index[w3_name + "_scale_inv"] = _suffix
                                    else:
                                        index[w1_name] = _suffix
                                        index[w3_name] = _suffix
                                elif save_dtype == torch.bfloat16:
                                    index[w1_name] = _suffix
                                    index[w3_name] = _suffix
                                else:
                                    raise NotImplementedError(f"save_dtype {save_dtype} is not supported for {name}.")

                                if eid >= n_local_experts * ep_rank and eid < n_local_experts * (ep_rank + 1):
                                    # TODO CHECK it: delete .T to match the requirements of fp8;
                                    w1_weight = w1_list[eid - n_local_experts * ep_rank]
                                    w3_weight = w3_list[eid - n_local_experts * ep_rank]
                                    if save_dtype == torch.float8_e4m3fn:
                                        if should_convert_to_fp8(w1_name) and should_convert_to_fp8(w3_name):
                                            w1_weight_fp8, w1_scale_inv = cast_to_per_block_fp8(w1_weight)
                                            w3_weight_fp8, w3_scale_inv = cast_to_per_block_fp8(w3_weight)
                                            layer_state_dict[w1_name] = w1_weight_fp8.contiguous().to("cpu")
                                            layer_state_dict[w3_name] = w3_weight_fp8.contiguous().to("cpu")
                                            layer_state_dict[w1_name + "_scale_inv"] = w1_scale_inv
                                            layer_state_dict[w3_name + "_scale_inv"] = w3_scale_inv
                                        else:  # layernorm
                                            layer_state_dict[w1_name] = w1_weight.contiguous().to("cpu")
                                            layer_state_dict[w3_name] = w3_weight.contiguous().to("cpu")
                                    elif save_dtype == torch.bfloat16:
                                        layer_state_dict[w1_name] = w1_weight.contiguous().to("cpu")
                                        layer_state_dict[w3_name] = w3_weight.contiguous().to("cpu")
                                    else:
                                        raise NotImplementedError(f"save_dtype {save_dtype} is not supported for {name}.")
                        else:
                            # plain 专家：每 expert 直接 up_proj = 完整 fused_w1w3 chunk，无 gate_proj
                            for eid in range(num_experts):
                                w1_name = name.replace("fused_w1w3.weight", f"{eid}.up_proj.weight")
                                _suffix = f"layer-{layer_idx}-ep-{eid // n_local_experts}-of-{ep_size}.safetensors"
                                w1_name = replace_compile(w1_name)

                                if save_dtype == torch.float8_e4m3fn:
                                    index[w1_name] = _suffix
                                    if should_convert_to_fp8(w1_name):
                                        index[w1_name + "_scale_inv"] = _suffix
                                elif save_dtype == torch.bfloat16:
                                    index[w1_name] = _suffix
                                else:
                                    raise NotImplementedError(f"save_dtype {save_dtype} is not supported for {name}.")

                                if eid >= n_local_experts * ep_rank and eid < n_local_experts * (ep_rank + 1):
                                    w1_weight = w1w3_list[eid - n_local_experts * ep_rank]
                                    if save_dtype == torch.float8_e4m3fn:
                                        if should_convert_to_fp8(w1_name):
                                            w1_weight_fp8, w1_scale_inv = cast_to_per_block_fp8(w1_weight)
                                            layer_state_dict[w1_name] = w1_weight_fp8.contiguous().to("cpu")
                                            layer_state_dict[w1_name + "_scale_inv"] = w1_scale_inv
                                        else:
                                            layer_state_dict[w1_name] = w1_weight.contiguous().to("cpu")
                                    elif save_dtype == torch.bfloat16:
                                        layer_state_dict[w1_name] = w1_weight.contiguous().to("cpu")
                                    else:
                                        raise NotImplementedError(f"save_dtype {save_dtype} is not supported for {name}.")

                    elif "w2" in name:
                        assert "w2.weight" in name, f"we got name {name} but expect w2.weight"
                        if isinstance(param, DTensor):
                            if self.ep_mesh.size() > 1:
                                param = param.redistribute(placements=[Replicate(), param.placements[1]])
                                param = param.to_local()
                            else:
                                param = param.full_tensor()

                        if save_dtype == torch.bfloat16:
                            param = param.to(save_dtype)

                        w2_list = torch.chunk(param, n_local_experts, dim=0)
                        for eid in range(num_experts):
                            _suffix = f"layer-{layer_idx}-ep-{eid // n_local_experts}-of-{ep_size}.safetensors"
                            # TODO CHECK it: add .weight to w2
                            w2_name = name.replace("w2.weight", f"{eid}.down_proj.weight")
                            w2_name = replace_compile(w2_name)

                            if save_dtype == torch.float8_e4m3fn:
                                if should_convert_to_fp8(w2_name):
                                    index[w2_name] = _suffix
                                    index[w2_name + "_scale_inv"] = _suffix
                                else:
                                    index[w2_name] = _suffix
                            else:
                                index[w2_name] = _suffix

                            if eid >= n_local_experts * ep_rank and eid < n_local_experts * (ep_rank + 1):
                                # TODO CHECK it: delete .T to match the requirements of fp8;
                                w2_weight = w2_list[eid - n_local_experts * ep_rank]
                                if save_dtype == torch.float8_e4m3fn:
                                    if should_convert_to_fp8(w2_name):
                                        w2_weight_fp8, w2_scale_inv = cast_to_per_block_fp8(w2_weight)
                                        layer_state_dict[w2_name] = w2_weight_fp8.contiguous().to("cpu")
                                        layer_state_dict[w2_name + "_scale_inv"] = w2_scale_inv.to("cpu")
                                    else:  # layernorm
                                        layer_state_dict[w2_name] = w2_weight.contiguous().to("cpu")
                                elif save_dtype == torch.bfloat16:
                                    layer_state_dict[w2_name] = w2_weight.contiguous().to("cpu")
                                else:
                                    raise NotImplementedError(f"save_dtype {save_dtype} is not supported for {name}.")

                    else:
                        if isinstance(param, DTensor):
                            param = param.full_tensor()

                        if "e_score_correction_bias" in name:
                            param = param.to(torch.float32)
                        elif save_dtype == torch.bfloat16:
                            param = param.to(save_dtype)
                        name = replace_compile(name)

                        # qwen-moe
                        if "mlp.gate.gate.weight" in name:
                            name = name.replace("mlp.gate.gate.weight", "mlp.gate.weight")

                        if self.ep_mesh.get_local_rank() == 0:
                            module = self.get_module_from_param_name(layer, sub_name)
                            if isinstance(module, TileWiseFloat8Linear):
                                # Some linear modules in self.patched_model has been padded to make
                                # fsdp compatible with block-wise fp8 in Float8Handler.convert_to_float8_training
                                # We need to slice the actually used part out
                                param = torch.as_strided(
                                    param,
                                    (module._out_features_before_pad, module._in_features_before_pad),
                                    stride=param.stride(),
                                )

                            if save_dtype == torch.float8_e4m3fn:
                                if should_convert_to_fp8(name):
                                    param_fp8, scale_inv = cast_to_per_block_fp8(param)
                                    layer_state_dict[name] = param_fp8.contiguous().to("cpu")
                                    layer_state_dict[name + "_scale_inv"] = scale_inv.to("cpu")
                                    index[name] = suffix
                                    index[name + "_scale_inv"] = suffix
                                else:  # layernorm case
                                    layer_state_dict[name] = param.contiguous().to("cpu")
                                    index[name] = suffix
                            elif save_dtype == torch.bfloat16:
                                layer_state_dict[name] = param.contiguous().to("cpu")
                                index[name] = suffix
                            else:
                                raise NotImplementedError(f"save_dtype {save_dtype} is not supported for {name}.")

                    saved_keys.append(name)
                layer.reshard()
                torch.cuda.synchronize()
                torch.cpu.synchronize()
                if file_save_tasks is not None and executor is not None:
                    task = executor.submit(save_file, layer_state_dict, layer_save_path)
                    file_save_tasks.append(task)

        others_state_dict = {}
        others_save_path = os.path.join(save_directory, "others.safetensors")
        for name, param in self._patched_model.state_dict().items():
            # qwen-moe
            if "mlp.gate.gate.weight" in name:
                name = name.replace("mlp.gate.gate.weight", "mlp.gate.weight")

            # assert isinstance(param, DTensor) and param.placements == Replicate()
            if name not in saved_keys and replace_compile(name) not in saved_keys:
                name = replace_compile(name)

                saved_keys.append(name)
                if self.ep_mesh.get_local_rank() == 0:
                    # force it to bf16 even when `save_dtype` is fp8
                    others_state_dict[name] = param.full_tensor().contiguous().to("cpu").to(torch.bfloat16)
                index[name] = "others.safetensors"

        total_size = sum([param.numel() for _, param in self._patched_model.state_dict().items()])
        metadata = {"total_size": total_size * 2}

        if dist.get_rank() == 0:
            save_file(others_state_dict, others_save_path)
            with open(os.path.join(save_directory, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"metadata": metadata, "weight_map": index}, f, ensure_ascii=False, indent=4)

            ori_hf_dir = self._patched_model.config._name_or_path
            assert os.path.exists(os.path.join(ori_hf_dir, "config.json")), (
                f"File {os.path.join(ori_hf_dir, 'config.json')} not found"
            )

            # copy other files to save_directory
            for file in os.listdir(ori_hf_dir):
                if "safetensors" in file or "bin" in file:
                    continue
                elif os.path.isdir(os.path.join(ori_hf_dir, file)):
                    continue
                else:
                    try:
                        shutil.copy(os.path.join(ori_hf_dir, file), os.path.join(save_directory, file))
                    except PermissionError:
                        logger.warning(f"Permission denied for {file}, skipping.")
                        continue

            # modify config.json
            with open(os.path.join(ori_hf_dir, "config.json"), encoding="utf-8") as f:
                config = json.load(f)
                if save_dtype is torch.float8_e4m3fn:
                    if "quantization_config" not in config:
                        config["quantization_config"] = {
                            "activation_scheme": "dynamic",
                            "fmt": "e4m3",
                            "quant_method": "fp8",
                            "weight_block_size": [128, 128],
                        }
                elif save_dtype is torch.bfloat16:
                    if "quantization_config" in config:
                        config.pop("quantization_config")
                else:
                    raise NotImplementedError(f"save_dtype {save_dtype} is not supported")

                if (
                    "topk_method" in config
                    and "topk_group" in config
                    and "n_group" in config
                    and topk_method == "greedy"
                ):
                    config["topk_group"] = config["n_group"]

            with open(os.path.join(save_directory, "config.json"), "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)

        if file_save_tasks is not None:
            progress = tqdm(total=len(file_save_tasks), desc="[Save Pretrained]")
            while file_save_tasks:
                done, file_save_tasks = wait(file_save_tasks, f"RANK {dist.get_rank()}: FIRST_COMPLETED")
                for task in done:
                    task.result()
                    progress.update(1)
        dist.barrier()
