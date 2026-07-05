import math
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed._tensor import DTensor
from xtuner._lite.accelerate.ops import gmm, permute_func, unpermute_func

from xpuyu.ops.custom_permute import (
    permute_func as permute_v2,
)
from xpuyu.ops.custom_permute import (
    unpermute_func as unpermute_v2,
)
from xpuyu.ops.htod_streams import get_htod_streams
from xpuyu.utils.setup_moe import get_ep_mesh


try:
    from xpuyu.ops.deepep_op import (
        buffer_capture,
        capture_event_bwd,
        capture_event_fwd,
        deep_ep_combine,
        deep_ep_combine_fwd_bwd_only,
        deep_ep_dispatch,
        deep_ep_dispatch_fwd_bwd_only,
        wait_event_bwd,
        wait_event_fwd,
    )
except ImportError:
    buffer_capture = None
    deep_ep_combine = None
    deep_ep_dispatch = None
    capture_event_bwd = None
    capture_event_fwd = None
    deep_ep_combine_fwd_bwd_only = None
    deep_ep_dispatch_fwd_bwd_only = None
    wait_event_bwd = None
    wait_event_fwd = None


from .configuration_internlm3_moe import InternLM3MoEConfig
from .modeling_internlm3_moe import (
    InternLM3MoEAttention,
    InternLM3MoEMLP,
    InternLM3MoERMSNorm,
)


# fixme
GROUPED_GEMM_INSTALLED = True


handle_dic = {}


def no_oper(input_, dic_, h_id):
    return NoOper.apply(input_, dic_, h_id)


class NoOper(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, handle_dic, h_id):
        ctx.handle_dic = handle_dic
        ctx.h_id = h_id
        return input_

    @staticmethod
    def backward(ctx, grad_output):
        handle = ctx.handle_dic.pop(ctx.h_id)
        handle.wait()
        del handle  # Beware of memory leaks.
        return grad_output, None, None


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
    def __init__(self, hidden_size, intermediate_size, num_routed_experts):
        super().__init__()
        self.in_features = hidden_size
        self.out_features = intermediate_size
        self.num_routed_experts = num_routed_experts
        self.fused_w1w3 = GroupedLinear(hidden_size, 2 * intermediate_size, num_routed_experts)
        self.w2 = GroupedLinear(intermediate_size, hidden_size, num_routed_experts)

    def forward(self, x, tokens_per_expert):
        gate_up_out = self.fused_w1w3(x, tokens_per_expert)
        gate_out, up_out = gate_up_out.chunk(2, dim=-1)
        gate_out = F.silu(gate_out)
        out = gate_out * up_out
        res = self.w2(out, tokens_per_expert)
        return res


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        inputs: torch.Tensor,
        output_split_sizes=None,
        input_split_sizes=None,
        group: dist.ProcessGroup = None,
        async_op=False,
    ) -> torch.Tensor:
        ctx.input_shape = inputs.shape
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group

        world_size = dist.get_world_size(group=group)
        if world_size == 1:
            return inputs, None

        inputs = inputs.contiguous()
        out = (
            torch.empty_like(inputs)
            if output_split_sizes is None
            else inputs.new_empty(size=[sum(output_split_sizes)] + list(inputs.size()[1:]))
        )
        handle = dist.all_to_all_single(
            out,
            inputs,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
            async_op=async_op,
        )

        return out, handle

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor, _) -> Tuple[None, torch.Tensor]:
        if ctx.needs_input_grad[0]:
            world_size = dist.get_world_size(group=ctx.group)
            if world_size == 1:
                return grad_output, None, None, None, None

            grad_output = grad_output.contiguous()
            out = torch.empty(ctx.input_shape, device=grad_output.device, dtype=grad_output.dtype)
            dist.all_to_all_single(
                out,
                grad_output,
                output_split_sizes=ctx.input_split_sizes,
                input_split_sizes=ctx.output_split_sizes,
                group=ctx.group,
            )
            return out, None, None, None, None
        return None, None, None, None, None


def all_to_all(x, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
    return _AllToAll.apply(x, output_split_sizes, input_split_sizes, group, async_op)


def all_to_all_fwd(inputs, output_split_sizes, input_split_sizes, group):
    world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return inputs, None

    inputs = inputs.contiguous()
    out = (
        torch.empty_like(inputs)
        if output_split_sizes is None
        else inputs.new_empty(size=[sum(output_split_sizes)] + list(inputs.size()[1:]))
    )
    handle = dist.all_to_all_single(
        out,
        inputs,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
        async_op=True,
    )
    return out, handle


class _AllToAll_BWD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        inputs: torch.Tensor,
        output_split_sizes=None,
        input_split_sizes=None,
        group: dist.ProcessGroup = None,
        async_op=False,
        handle_dic=None,
        name="default",
        extra_input=None,
    ):
        ctx.handle_dic = handle_dic
        ctx.h_id = name

        ctx.input_shape = inputs.shape
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group
        return extra_input, None

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor, _) -> Tuple[None, torch.Tensor]:
        if ctx.needs_input_grad[0]:
            world_size = dist.get_world_size(group=ctx.group)

            if world_size == 1:
                return grad_output, None, None, None, None

            grad_output = grad_output.contiguous()
            out = torch.empty(ctx.input_shape, device=grad_output.device, dtype=grad_output.dtype)
            handle = dist.all_to_all_single(
                out,
                grad_output,
                output_split_sizes=ctx.input_split_sizes,
                input_split_sizes=ctx.output_split_sizes,
                group=ctx.group,
                async_op=True,
            )
            ctx.handle_dic[ctx.h_id] = handle
            return out, None, None, None, None, None, None, None
        return None, None, None, None, None, None, None, None


def all_to_all_fwd_bwd_overlap(
    x,
    output_split_sizes=None,
    input_split_sizes=None,
    group=None,
    async_op=True,
    handle_dic=None,
    name="",
    is_forward=True,
    extra_input=None,
):
    if is_forward:
        return all_to_all_fwd(x, output_split_sizes, input_split_sizes, group)
    else:
        return _AllToAll_BWD.apply(
            x, output_split_sizes, input_split_sizes, group, async_op, handle_dic, name, extra_input
        )


class InternLM3MoELayer(nn.Module):
    """InternLM3MoELayer is a mixed expert layer with shared experts."""

    def __init__(self, config: InternLM3MoEConfig):
        super().__init__()
        self.config = config
        self.moe_use_new_logic = False
        self.num_routed_experts = config.num_experts
        self.num_shared_experts = config.num_shared_experts
        self.num_experts_per_tok = config.num_experts_per_tok

        self.gate = nn.Linear(config.hidden_size, self.num_routed_experts, bias=False)

        ep_size = config.ep_size
        if ep_size > 1:
            ep_mesh = get_ep_mesh()
            ep_group = ep_mesh.get_group()
            self.ep_rank = dist.get_rank(ep_group)
            self.ep_size = ep_size
            self.experts_per_rank = config.num_experts // ep_size
            self.use_deepep = self.config.use_deepep
        else:
            self.ep_rank = 0
            self.ep_size = 1
            self.experts_per_rank = config.num_experts
            self.use_deepep = False
        self.experts = MoEBlock(config.hidden_size, config.intermediate_size, config.num_experts)

        local_expert_indices_offset = self.ep_rank * self.experts_per_rank
        self.local_expert_indices = [local_expert_indices_offset + i for i in range(self.experts_per_rank)]
        self.expert_ids_per_ep_rank = torch.tensor(
            [i % self.experts_per_rank for i in range(self.num_routed_experts)], dtype=torch.int32, device="cuda"
        )

        # modified
        self.norm_topk_prob = config.norm_topk_prob

        if self.num_shared_experts > 0:
            self.shared_experts = InternLM3MoEMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size * self.num_shared_experts,
                hidden_act=config.hidden_act,
            )

    def moe_forward_part1(self, x, topk_ids):
        # (e, )
        tokens_per_expert = torch.histc(topk_ids, bins=self.num_routed_experts, min=0, max=self.num_routed_experts)

        if GROUPED_GEMM_INSTALLED:
            permutated_local_input_tokens, reversed_local_input_permutation_mapping = permute_func(
                x, topk_ids.to(torch.int32)
            )
        else:
            raise NotImplementedError

        ep_mesh = get_ep_mesh()
        ep_group = ep_mesh.get_group()

        if self.ep_size > 1:
            input_splits = (
                tokens_per_expert.reshape(self.ep_size, self.experts_per_rank)
                .sum(dim=1)
                .to(torch.device("cpu"))
                .numpy()
            )

            # (e, )
            tokens_per_expert_group = tokens_per_expert.new_empty(tokens_per_expert.shape[0])

            dist.all_to_all_single(tokens_per_expert_group, tokens_per_expert, group=ep_group)

            # (r0e0, r0e1, ..., r0ei-1,
            #  r1e0, r1e1, ..., r1ei-1,
            tokens_per_expert_group = tokens_per_expert_group.view(self.ep_size, -1)

            output_splits = tokens_per_expert_group.sum(dim=-1).to(torch.device("cpu")).numpy()
            # (num_local_expert, )
            num_tokens_per_local_expert = tokens_per_expert_group.sum(dim=0)

            if self.experts_per_rank > 1:
                global_input_tokens_local_experts_indices = torch.repeat_interleave(
                    self.expert_ids_per_ep_rank, tokens_per_expert_group.ravel()
                )
            else:
                global_input_tokens_local_experts_indices = None

            return (
                permutated_local_input_tokens,
                output_splits,
                input_splits,
                (
                    num_tokens_per_local_expert,
                    global_input_tokens_local_experts_indices,
                    reversed_local_input_permutation_mapping,
                ),
            )

    def moe_all_to_all_pre(
        self,
        permutated_local_input_tokens,
        output_splits,
        input_splits,
        async_op=False,
        handle_dic=None,
        name="",
        is_forward=True,
        extra_input=None,
    ):
        ep_mesh = get_ep_mesh()
        ep_group = ep_mesh.get_group()
        if async_op:
            global_input_tokens, handle = all_to_all_fwd_bwd_overlap(
                permutated_local_input_tokens,
                output_splits,
                input_splits,
                ep_group,
                handle_dic=handle_dic,
                name=name,
                is_forward=is_forward,
                extra_input=extra_input,
            )
            return handle, global_input_tokens
        else:
            global_input_tokens, handle = all_to_all(
                permutated_local_input_tokens, output_splits, input_splits, ep_group
            )
            return None, global_input_tokens

    def moe_forward_part2(
        self, global_input_tokens, num_tokens_per_local_expert, global_input_tokens_local_experts_indices
    ):
        if self.experts_per_rank > 1:
            global_input_tokens, reversed_global_input_permutation_mapping = permute_func(
                global_input_tokens, global_input_tokens_local_experts_indices.to(torch.int32)
            )

        expert_output = self.experts(global_input_tokens, tokens_per_expert=num_tokens_per_local_expert)

        if self.ep_size > 1:
            if self.experts_per_rank > 1:
                expert_output = unpermute_func(expert_output, reversed_global_input_permutation_mapping)

            return expert_output

    def moe_all_to_all_post(
        self,
        expert_output,
        output_splits,
        input_splits,
        async_op=False,
        handle_dic=None,
        name="",
        is_forward=True,
        extra_input=None,
    ):
        ep_mesh = get_ep_mesh()
        ep_group = ep_mesh.get_group()
        if async_op:
            permutated_local_input_tokens, handle = all_to_all_fwd_bwd_overlap(
                expert_output,
                input_splits,
                output_splits,
                ep_group,
                handle_dic=handle_dic,
                name=name,
                is_forward=is_forward,
                extra_input=extra_input,
            )
            return handle, permutated_local_input_tokens
        else:
            permutated_local_input_tokens, handle = all_to_all(expert_output, input_splits, output_splits, ep_group)
            return None, permutated_local_input_tokens

    def moe_forward_part3(self, permutated_local_input_tokens, reversed_local_input_permutation_mapping, topk_weight):
        output = unpermute_func(
            permutated_local_input_tokens,
            reversed_local_input_permutation_mapping,
            topk_weight.to(torch.float32),
        )
        return output

    def moe_forward(self, x, topk_ids, topk_weight):
        # (e, )
        tokens_per_expert = torch.histc(topk_ids, bins=self.num_routed_experts, min=0, max=self.num_routed_experts)

        permutated_local_input_tokens, reversed_local_input_permutation_mapping = permute_func(
            x, topk_ids.to(torch.int32)
        )

        ep_mesh = get_ep_mesh()
        ep_group = ep_mesh.get_group()

        if self.ep_size > 1:
            input_splits = (
                tokens_per_expert.reshape(self.ep_size, self.experts_per_rank)
                .sum(dim=1)
                .to(torch.device("cpu"))
                .numpy()
            )

            # (e, )
            tokens_per_expert_group = tokens_per_expert.new_empty(tokens_per_expert.shape[0])  # 64
            # (r0e0, r0e1, ..., r0ei-1, r1e0, r1e1, ..., r1ei-1, r2e0, ...)

            dist.all_to_all_single(tokens_per_expert_group, tokens_per_expert, group=ep_group)

            # (r0e0, r0e1, ..., r0ei-1,
            #  r1e0, r1e1, ..., r1ei-1,
            tokens_per_expert_group = tokens_per_expert_group.view(self.ep_size, -1)  # 2,32

            output_splits = tokens_per_expert_group.sum(dim=-1).to(torch.device("cpu")).numpy()
            # (num_local_expert, )
            num_tokens_per_local_expert = tokens_per_expert_group.sum(dim=0)

            if self.experts_per_rank > 1:
                global_input_tokens_local_experts_indices = torch.repeat_interleave(
                    self.expert_ids_per_ep_rank,
                    tokens_per_expert_group.ravel(),  # 64,值为 0~31 0~31
                )  # 2,32

            global_input_tokens, _ = all_to_all(
                permutated_local_input_tokens,
                output_splits,
                input_splits,
                ep_group,  # 131072,512
            )

            if self.experts_per_rank > 1:
                global_input_tokens, reversed_global_input_permutation_mapping = permute_func(
                    global_input_tokens, global_input_tokens_local_experts_indices.to(torch.int32)
                )
        else:
            global_input_tokens = permutated_local_input_tokens
            num_tokens_per_local_expert = tokens_per_expert

        expert_output = self.experts(global_input_tokens, tokens_per_expert=num_tokens_per_local_expert)

        if self.ep_size > 1:
            if self.experts_per_rank > 1:
                expert_output = unpermute_func(expert_output, reversed_global_input_permutation_mapping)
            permutated_local_input_tokens, _ = all_to_all(expert_output, input_splits, output_splits, ep_group)
        else:
            permutated_local_input_tokens = expert_output

        output = unpermute_func(
            permutated_local_input_tokens,
            reversed_local_input_permutation_mapping,
            topk_weight.to(torch.float32),
        )
        return output

    def moe_forward_part0(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flattened_states = hidden_states.view(-1, hidden_dim)

        router_logits = self.gate(flattened_states)
        if self.config.debug:
            noise = torch.randn_like(router_logits) * 50
            router_logits = router_logits + noise
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights_topk, selected_experts = torch.topk(routing_weights, self.num_experts_per_tok, dim=-1)

        if self.norm_topk_prob:
            routing_weights_topk = routing_weights_topk / routing_weights_topk.sum(dim=-1, keepdim=True)
        return flattened_states, selected_experts, routing_weights_topk, router_logits

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.moe_use_new_logic:
            # TODO: Delete
            batch_size, sequence_length, hidden_dim = hidden_states.shape
            flattened_states, selected_experts, routing_weights_topk, router_logits = self.moe_forward_part0(
                hidden_states
            )

            (
                permutated_local_input_tokens,
                output_splits,
                input_splits,
                (
                    num_tokens_per_local_expert,
                    global_input_tokens_local_experts_indices,
                    reversed_local_input_permutation_mapping,
                ),
            ) = self.moe_forward_part1(flattened_states, selected_experts)

            _, global_input_tokens = self.moe_all_to_all_pre(
                permutated_local_input_tokens, output_splits, input_splits, async_op=False
            )

            expert_output = self.moe_forward_part2(
                global_input_tokens, num_tokens_per_local_expert, global_input_tokens_local_experts_indices
            )

            # TODO: 这是一个不符合预期的情况，如果没有下面的 del， 在纯 forward 时候，global_input_tokens 导致显存更多
            del global_input_tokens, global_input_tokens_local_experts_indices, num_tokens_per_local_expert

            _, permutated_local_input_tokens = self.moe_all_to_all_post(
                expert_output, output_splits, input_splits, async_op=False
            )

            output = self.moe_forward_part3(
                permutated_local_input_tokens, reversed_local_input_permutation_mapping, routing_weights_topk
            ).view(batch_size, sequence_length, hidden_dim)

            del permutated_local_input_tokens, reversed_local_input_permutation_mapping, routing_weights_topk
            return output, router_logits

        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flattened_states = hidden_states.view(-1, hidden_dim)

        router_logits = self.gate(flattened_states)
        if self.config.debug:
            noise = torch.randn_like(router_logits) * 50
            router_logits = router_logits + noise
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights_topk, selected_experts = torch.topk(routing_weights, self.num_experts_per_tok, dim=-1)

        if self.norm_topk_prob:
            routing_weights_topk = routing_weights_topk / routing_weights_topk.sum(dim=-1, keepdim=True)

        if self.use_deepep:
            output = self.moe_forward_deepep(flattened_states, selected_experts, routing_weights_topk)
        else:
            output = self.moe_forward(flattened_states, selected_experts, routing_weights_topk)
        output = output.view(batch_size, sequence_length, hidden_dim)
        if self.num_shared_experts > 0:
            output = output + self.shared_experts(hidden_states)
        return output, router_logits

    def moe_forward_deepep(self, x, topk_ids, topk_weight):
        ep_group = get_ep_mesh().get_group()
        previous_event = buffer_capture()
        # dispatch token
        (
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            deepep_comm_handle,
            previous_event,
        ) = deep_ep_dispatch(x, topk_ids, topk_weight, self.num_routed_experts, ep_group, previous_event)
        if previous_event is not None:
            previous_event.current_stream_wait()

        reduced_local_tokens = self.moe_forward_deepep_experts_part(
            recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list
        )

        previous_event = buffer_capture()
        # combine token
        combined_x, previous_event = deep_ep_combine(
            reduced_local_tokens, deepep_comm_handle, ep_group, previous_event
        )
        if previous_event is not None:
            previous_event.current_stream_wait()
        return combined_x

    def moe_forward_deepep_experts_part(
        self, recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, micro_batch_idx=0
    ):
        if recv_x.numel() > 0:
            num_out_tokens = sum(num_recv_tokens_per_expert_list)
            num_neg_one_idx = recv_topk_idx.numel() - num_out_tokens
            recv_topk_idx_int32 = recv_topk_idx.int()
            expanded_local_tokens, row_id_map = permute_v2(
                recv_x, recv_topk_idx_int32, num_out_tokens, num_neg_one_idx
            )
            # reduce cpu wait time
            htod_streams = get_htod_streams()
            if htod_streams:
                htod_stream = htod_streams[micro_batch_idx]
                with torch.cuda.stream(htod_stream):
                    # todo: bf16 training efficiency may be affected
                    num_tokens_per_local_expert = torch.tensor(
                        num_recv_tokens_per_expert_list, dtype=torch.long, device="cuda"
                    )
                    event = torch.cuda.Event()
                    event.record(htod_stream)
                torch.cuda.current_stream().wait_event(event)

            expert_output = self.experts(expanded_local_tokens, num_tokens_per_local_expert)
            reduced_local_tokens = unpermute_v2(expert_output, row_id_map, recv_topk_weights)
        else:
            reduced_local_tokens = recv_x
        return reduced_local_tokens


class InternLM3MoEPreLayer(nn.Module):
    def __init__(self, config: InternLM3MoEConfig, layer_idx: int):
        super().__init__()
        self.self_attn = InternLM3MoEAttention(config=config, layer_idx=layer_idx)
        self.input_layernorm = InternLM3MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = InternLM3MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        output_attentions: bool,
        use_cache: bool,
        cache_position: torch.LongTensor,
        position_embeddings: torch.Tensor,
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
            **kwargs,
        )
        hidden_states = residual_i + hidden_states
        residual_i = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return hidden_states, residual_i


class InternLM3MoEDecoderLayer(nn.Module):
    """InternLM3MoE decoder layer."""

    def __init__(self, config: InternLM3MoEConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.micro_forward = config.micro_forward
        self.layer_idx = layer_idx

        self.block_sparse_moe = (
            InternLM3MoELayer(config)
            if config.num_experts > 1
            else InternLM3MoEMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
            )
        )
        self.num_shared_experts = config.num_shared_experts
        self.register_buffer("hidden_factor", torch.tensor(config.hidden_factor), persistent=True)
        self.moe_pre_layer = InternLM3MoEPreLayer(config, layer_idx)

    def micro_batch_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = False,
        output_router_logits: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
        cu_seq_lens_q: Optional[torch.LongTensor] = None,
        cu_seq_lens_k: Optional[torch.LongTensor] = None,
        max_length_q: Optional[int] = None,
        max_length_k: Optional[int] = None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        async_op = True

        # forward 第 1 个 bs 的 attn
        # ---------------------------------------------------------------------------
        temp_save_list = []
        other_save_list = []
        for i in range(len(hidden_states)):
            hidden_state_i = hidden_states[i]
            position_ids_i = position_ids[i : i + 1]
            position_embeddings_i = position_embeddings[i]
            cumulative_lengths_i = cu_seq_lens_q[i]
            max_seqlen_i = max_length_q[i]

            if isinstance(max_seqlen_i, list):
                # TODO: 可以考虑在这个地方移除 padding 来加速计算
                max_seqlen_i = max(seqlen.max() for seqlen in max_seqlen_i)
                new_cumulative_lengths = [cumulative_lengths_i[0]]
                sum_cum_max = cumulative_lengths_i[0][-1]

                for _cumulative_lengths in cumulative_lengths_i[1:]:
                    # 排除第一个 0
                    # TODO: 小心这个 clone，否则数据会 inplace 改变，从而下一次迭代时候出错
                    _cumulative_lengths = _cumulative_lengths[1:].clone()
                    _cumulative_lengths += sum_cum_max
                    new_cumulative_lengths.append(_cumulative_lengths)
                    sum_cum_max = _cumulative_lengths[-1]
                cumulative_lengths_i = torch.cat(new_cumulative_lengths)

            hidden_state_i, residual_i = self.moe_pre_layer(
                hidden_states=hidden_state_i,
                attention_mask=None,
                position_ids=position_ids_i,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings_i,
                cu_seq_lens_q=cumulative_lengths_i,
                cu_seq_lens_k=cumulative_lengths_i,
                max_length_q=max_seqlen_i,
                max_length_k=max_seqlen_i,
                **kwargs,
            )
            shared_experts_input_i = hidden_state_i

            (
                flattened_state_i,
                selected_experts_i,
                routing_weights_topk_i,
                router_logits_i,
            ) = self.block_sparse_moe.moe_forward_part0(hidden_state_i)
            other_save_list.append([residual_i, routing_weights_topk_i, router_logits_i, shared_experts_input_i])

            (
                permutated_local_input_tokens_i,
                output_splits_i,
                input_splits_i,
                (
                    num_tokens_per_local_expert_i,
                    global_input_tokens_local_experts_indices_i,
                    reversed_local_input_permutation_mapping_i,
                ),
            ) = self.block_sparse_moe.moe_forward_part1(flattened_state_i, selected_experts_i)

            if i > 0:
                _, temp_save_list[-1][1] = self.block_sparse_moe.moe_all_to_all_pre(
                    temp_save_list[-1][2],
                    temp_save_list[-1][3],
                    temp_save_list[-1][4],
                    async_op=async_op,
                    is_forward=False,
                    handle_dic=handle_dic,
                    name=f"{self.layer_idx}_pre_{i - 1}",
                    extra_input=temp_save_list[-1][1],
                )

            permutated_local_input_tokens_i = no_oper(
                permutated_local_input_tokens_i, handle_dic, f"{self.layer_idx}_pre_{i}"
            )
            handle_0_i, global_input_tokens_i = self.block_sparse_moe.moe_all_to_all_pre(
                permutated_local_input_tokens_i, output_splits_i, input_splits_i, async_op=async_op, is_forward=True
            )
            temp_save_list.append(
                [
                    handle_0_i,
                    global_input_tokens_i,
                    permutated_local_input_tokens_i,
                    output_splits_i,
                    input_splits_i,
                    num_tokens_per_local_expert_i,
                    global_input_tokens_local_experts_indices_i,
                    reversed_local_input_permutation_mapping_i,
                ]
            )

        # forward 第 1 个 bs 的 mlp
        # ---------------------------------------------------------------------------
        for i in range(len(temp_save_list)):
            (
                handle_0_i,
                global_input_tokens_i,
                permutated_local_input_tokens_i,
                output_splits_i,
                input_splits_i,
                num_tokens_per_local_expert_i,
                global_input_tokens_local_experts_indices_i,
                reversed_local_input_permutation_mapping_i,
            ) = temp_save_list[i]
            if async_op:
                handle_0_i.wait()
            expert_output_i = self.block_sparse_moe.moe_forward_part2(
                global_input_tokens_i, num_tokens_per_local_expert_i, global_input_tokens_local_experts_indices_i
            )
            del global_input_tokens_i, global_input_tokens_local_experts_indices_i, num_tokens_per_local_expert_i

            if i == 0:
                _, temp_save_list[len(temp_save_list) - 1][1] = self.block_sparse_moe.moe_all_to_all_pre(
                    temp_save_list[len(temp_save_list) - 1][2],
                    temp_save_list[len(temp_save_list) - 1][3],
                    temp_save_list[len(temp_save_list) - 1][4],
                    async_op=async_op,
                    is_forward=False,
                    handle_dic=handle_dic,
                    name=f"{self.layer_idx}_pre_{len(temp_save_list) - 1}",
                    extra_input=temp_save_list[len(temp_save_list) - 1][1],
                )
            else:
                _, temp_save_list[i - 1][1] = self.block_sparse_moe.moe_all_to_all_post(
                    temp_save_list[i - 1][5],
                    temp_save_list[i - 1][2],
                    temp_save_list[i - 1][3],
                    async_op=async_op,
                    is_forward=False,
                    handle_dic=handle_dic,
                    name=f"{self.layer_idx}_post_{i - 1}",
                    extra_input=temp_save_list[i - 1][1],
                )
            expert_output_i = no_oper(expert_output_i, handle_dic, f"{self.layer_idx}_post_{i}")
            handle_1_i, permutated_local_input_tokens_i = self.block_sparse_moe.moe_all_to_all_post(
                expert_output_i, output_splits_i, input_splits_i, async_op=async_op, is_forward=True
            )
            if i == len(temp_save_list) - 1:
                _, permutated_local_input_tokens_i = self.block_sparse_moe.moe_all_to_all_post(
                    expert_output_i,
                    output_splits_i,
                    input_splits_i,
                    async_op=async_op,
                    is_forward=False,
                    handle_dic=handle_dic,
                    name=f"{self.layer_idx}_post_{i}",
                    extra_input=permutated_local_input_tokens_i,
                )

            temp_save_list[i] = [
                handle_1_i,
                permutated_local_input_tokens_i,
                output_splits_i,
                input_splits_i,
                reversed_local_input_permutation_mapping_i,
                expert_output_i,
            ]

        # ---------------------------------------------------------------------------
        hidden_states_list = []
        router_logits_list = []
        # forward 第 1 个 bs 的 其余部分
        for i in range(len(temp_save_list)):
            (
                handle_1_i,
                permutated_local_input_tokens_i,
                _,
                _,
                reversed_local_input_permutation_mapping_i,
                expert_output_i,
            ) = temp_save_list[i]
            residual_i, routing_weights_topk_i, router_logits_i, shared_experts_input_i = other_save_list[i]
            batch_size, sequence_length, hidden_dim = shared_experts_input_i.shape
            if self.num_shared_experts > 0:
                shared_experts_output_i = self.block_sparse_moe.shared_experts(shared_experts_input_i)

            if async_op:
                handle_1_i.wait()
            hidden_state_i = self.block_sparse_moe.moe_forward_part3(
                permutated_local_input_tokens_i, reversed_local_input_permutation_mapping_i, routing_weights_topk_i
            ).view(batch_size, sequence_length, hidden_dim)
            del permutated_local_input_tokens_i, expert_output_i

            if self.num_shared_experts > 0:
                hidden_state_i = hidden_state_i + shared_experts_output_i

            # deepnorm
            hidden_state_i = residual_i + hidden_state_i * self.hidden_factor
            hidden_states_list.append(hidden_state_i)
            router_logits_list.append(router_logits_i)

        del temp_save_list
        del other_save_list

        outputs = tuple(hidden_states_list)  # 可重入式 checkpoint，必须是 tuple

        if output_attentions:
            pass
        if use_cache:
            pass

        if output_router_logits:
            hidden_states_list.extend(router_logits_list)
            outputs = tuple(hidden_states_list)
            # outputs += (router_logits_list,)

        return outputs

    def micro_batch_forward_deepep(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = False,
        output_router_logits: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
        cu_seq_lens_q: Optional[torch.LongTensor] = None,
        cu_seq_lens_k: Optional[torch.LongTensor] = None,
        max_length_q: Optional[int] = None,
        max_length_k: Optional[int] = None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        async_op = True  # noqa: F841
        fwd_comm_dtype_fp8 = False
        bwd_comm_dtype_fp8 = False
        ep_mesh = get_ep_mesh()
        ep_group = ep_mesh.get_group()

        # forward 第 1 个 bs 的 attn
        # ---------------------------------------------------------------------------
        temp_save_list = []
        other_save_list = []
        for i in range(len(hidden_states)):
            hidden_state_i = hidden_states[i]
            position_ids_i = position_ids[i : i + 1]
            position_embeddings_i = position_embeddings[i]
            cumulative_lengths_i = cu_seq_lens_q[i]
            max_seqlen_i = max_length_q[i]

            if isinstance(max_seqlen_i, list):
                # TODO: 可以考虑在这个地方移除 padding 来加速计算
                max_seqlen_i = max(seqlen.max() for seqlen in max_seqlen_i)
                new_cumulative_lengths = [cumulative_lengths_i[0]]
                sum_cum_max = cumulative_lengths_i[0][-1]

                for _cumulative_lengths in cumulative_lengths_i[1:]:
                    # 排除第一个 0
                    # TODO: 小心这个 clone，否则数据会 inplace 改变，从而下一次迭代时候出错
                    _cumulative_lengths = _cumulative_lengths[1:].clone()
                    _cumulative_lengths += sum_cum_max
                    new_cumulative_lengths.append(_cumulative_lengths)
                    sum_cum_max = _cumulative_lengths[-1]
                cumulative_lengths_i = torch.cat(new_cumulative_lengths)

            hidden_state_i, residual_i = self.moe_pre_layer(
                hidden_states=hidden_state_i,
                attention_mask=None,
                position_ids=position_ids_i,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings_i,
                cu_seq_lens_q=cumulative_lengths_i,
                cu_seq_lens_k=cumulative_lengths_i,
                max_length_q=max_seqlen_i,
                max_length_k=max_seqlen_i,
                **kwargs,
            )
            shared_experts_input_i = hidden_state_i

            (
                flattened_state_i,
                selected_experts_i,
                routing_weights_topk_i,
                router_logits_i,
            ) = self.block_sparse_moe.moe_forward_part0(hidden_state_i)
            other_save_list.append([residual_i, router_logits_i, shared_experts_input_i])

            if i > 0:
                target_batch_idx = i - 1
                dispatch_bwd_previous_event_key = f"layer_{self.layer_idx}_dispatch_bwd_previous_{target_batch_idx}"
                dispatch_bwd_finish_event_key = f"layer_{self.layer_idx}_dispatch_bwd_finish_{target_batch_idx}"
                temp_save_list[target_batch_idx][2], temp_save_list[target_batch_idx][4] = (
                    deep_ep_dispatch_fwd_bwd_only(
                        temp_save_list[target_batch_idx][0],  # flattened_state_i
                        None,
                        temp_save_list[target_batch_idx][1],  # routing_weights_topk_i
                        self.block_sparse_moe.num_routed_experts,
                        ep_group,
                        dispatch_bwd_previous_event_key,
                        dispatch_bwd_finish_event_key,
                        fwd_comm_dtype_fp8=fwd_comm_dtype_fp8,
                        is_forward=False,
                        deepep_comm_handle=temp_save_list[target_batch_idx][6],  # deepep_comm_handle_i
                        recv_x=temp_save_list[target_batch_idx][2],  # recv_state_i
                        recv_topk_weights=temp_save_list[target_batch_idx][4],  # recv_topk_weights_i
                    )
                )

            dispatch_fwd_previous_event_key = f"layer_{self.layer_idx}_dispatch_fwd_previous_{i}"
            dispatch_fwd_finish_event_key = f"layer_{self.layer_idx}_dispatch_fwd_finish_{i}"
            dispatch_bwd_finish_event_key = f"layer_{self.layer_idx}_dispatch_bwd_finish_{i}"
            capture_event_fwd(dispatch_fwd_previous_event_key)
            flattened_state_i = wait_event_bwd(flattened_state_i, dispatch_bwd_finish_event_key)
            (
                recv_state_i,
                recv_topk_idx_i,
                recv_topk_weights_i,
                recv_num_recv_tokens_per_expert_list_i,
                deepep_comm_handle_i,
            ) = deep_ep_dispatch_fwd_bwd_only(
                flattened_state_i,
                selected_experts_i,
                routing_weights_topk_i,
                num_routed_experts=self.block_sparse_moe.num_routed_experts,
                group=ep_group,
                previous_event_key=dispatch_fwd_previous_event_key,
                finish_event_key=dispatch_fwd_finish_event_key,
                fwd_comm_dtype_fp8=fwd_comm_dtype_fp8,
                is_forward=True,
            )
            temp_save_list.append(
                [
                    flattened_state_i,
                    routing_weights_topk_i,
                    recv_state_i,
                    recv_topk_idx_i,
                    recv_topk_weights_i,
                    recv_num_recv_tokens_per_expert_list_i,
                    deepep_comm_handle_i,
                ]
            )

        # forward 第 1 个 bs 的 mlp
        # ---------------------------------------------------------------------------
        temp_save_list_len = len(temp_save_list)

        for i in range(temp_save_list_len):
            (
                flattened_state_i,
                routing_weights_topk_i,
                recv_state_i,
                recv_topk_idx_i,
                recv_topk_weights_i,
                recv_num_recv_tokens_per_expert_list_i,
                deepep_comm_handle_i,
            ) = temp_save_list[i]
            del flattened_state_i, routing_weights_topk_i

            dispatch_fwd_finish_event_key = f"layer_{self.layer_idx}_dispatch_fwd_finish_{i}"
            dispatch_bwd_previous_event_key = f"layer_{self.layer_idx}_dispatch_bwd_previous_{i}"
            wait_event_fwd(dispatch_fwd_finish_event_key)
            recv_state_i = capture_event_bwd(recv_state_i, dispatch_bwd_previous_event_key)
            expert_output_i = self.block_sparse_moe.moe_forward_deepep_experts_part(
                recv_state_i, recv_topk_idx_i, recv_topk_weights_i, recv_num_recv_tokens_per_expert_list_i, i
            )
            del recv_state_i, recv_topk_idx_i, recv_topk_weights_i, recv_num_recv_tokens_per_expert_list_i

            if i == 0:
                target_batch_idx = temp_save_list_len - 1
                dispatch_bwd_previous_event_key = f"layer_{self.layer_idx}_dispatch_bwd_previous_{target_batch_idx}"
                dispatch_bwd_finish_event_key = f"layer_{self.layer_idx}_dispatch_bwd_finish_{target_batch_idx}"
                temp_save_list[target_batch_idx][2], temp_save_list[target_batch_idx][4] = (
                    deep_ep_dispatch_fwd_bwd_only(
                        temp_save_list[target_batch_idx][0],  # flattened_state_i
                        None,
                        temp_save_list[target_batch_idx][1],  # routing_weights_topk_i
                        self.block_sparse_moe.num_routed_experts,
                        ep_group,
                        dispatch_bwd_previous_event_key,
                        dispatch_bwd_finish_event_key,
                        fwd_comm_dtype_fp8=fwd_comm_dtype_fp8,
                        is_forward=False,
                        deepep_comm_handle=temp_save_list[target_batch_idx][6],  # deepep_comm_handle_i
                        recv_x=temp_save_list[target_batch_idx][2],  # recv_state_i
                        recv_topk_weights=temp_save_list[target_batch_idx][4],  # recv_topk_weights_i
                    )
                )
            else:
                target_batch_idx = i - 1
                combine_bwd_previous_event_key = f"layer_{self.layer_idx}_combine_bwd_previous_{target_batch_idx}"
                combine_bwd_finish_event_key = f"layer_{self.layer_idx}_combine_bwd_finish_{target_batch_idx}"
                temp_save_list[target_batch_idx][2] = deep_ep_combine_fwd_bwd_only(
                    temp_save_list[target_batch_idx][0],  # expert_output_i
                    temp_save_list[target_batch_idx][1],  # deepep_comm_handle_i
                    ep_group,
                    combine_bwd_previous_event_key,
                    combine_bwd_finish_event_key,
                    bwd_comm_dtype_fp8=bwd_comm_dtype_fp8,
                    is_forward=False,
                    combined_x=temp_save_list[target_batch_idx][2],  # combined_expert_output_i
                )

            combine_fwd_previous_event_key = f"layer_{self.layer_idx}_combine_fwd_previous_{i}"
            combine_fwd_finish_event_key = f"layer_{self.layer_idx}_combine_fwd_finish_{i}"
            combine_bwd_finish_event_key = f"layer_{self.layer_idx}_combine_bwd_finish_{i}"
            capture_event_fwd(combine_fwd_previous_event_key)
            expert_output_i = wait_event_bwd(expert_output_i, combine_bwd_finish_event_key)
            combined_expert_output_i = deep_ep_combine_fwd_bwd_only(
                expert_output_i,
                deepep_comm_handle_i,
                ep_group,
                combine_fwd_previous_event_key,
                combine_fwd_finish_event_key,
                is_forward=True,
            )
            if i == temp_save_list_len - 1:
                combine_bwd_previous_event_key = f"layer_{self.layer_idx}_combine_bwd_previous_{i}"
                combined_expert_output_i = deep_ep_combine_fwd_bwd_only(
                    expert_output_i,
                    deepep_comm_handle_i,
                    ep_group,
                    combine_bwd_previous_event_key,
                    combine_bwd_finish_event_key,
                    bwd_comm_dtype_fp8=bwd_comm_dtype_fp8,
                    is_forward=False,
                    combined_x=combined_expert_output_i,
                )
            temp_save_list[i] = [
                expert_output_i,
                deepep_comm_handle_i,
                combined_expert_output_i,
            ]

        # ---------------------------------------------------------------------------
        hidden_states_list = []
        router_logits_list = []
        # forward 第 1 个 bs 的 其余部分
        for i in range(temp_save_list_len):
            residual_i, router_logits_i, shared_experts_input_i = other_save_list[i]
            if self.num_shared_experts > 0:
                shared_experts_output_i = self.block_sparse_moe.shared_experts(shared_experts_input_i)
            combined_expert_output_i = temp_save_list[i][2]
            combine_fwd_finish_event_key = f"layer_{self.layer_idx}_combine_fwd_finish_{i}"
            wait_event_fwd(combine_fwd_finish_event_key)
            combine_bwd_previous_event_key = f"layer_{self.layer_idx}_combine_bwd_previous_{i}"
            combined_expert_output_i = capture_event_bwd(combined_expert_output_i, combine_bwd_previous_event_key)
            if self.num_shared_experts > 0:
                combined_expert_output_i = combined_expert_output_i + shared_experts_output_i
            # deepnorm
            hidden_state_i = (
                residual_i + combined_expert_output_i.view(*shared_experts_input_i.shape) * self.hidden_factor
            )
            hidden_states_list.append(hidden_state_i)
            router_logits_list.append(router_logits_i)

        del temp_save_list
        del other_save_list

        outputs = tuple(hidden_states_list)  # 可重入式 checkpoint，必须是 tuple

        if output_attentions:
            pass
        if use_cache:
            pass

        if output_router_logits:
            hidden_states_list.extend(router_logits_list)
            outputs = tuple(hidden_states_list)
            # outputs += (router_logits_list,)

        return outputs

    def forward(
        self,
        *hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        output_router_logits: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if self.micro_forward:
            if isinstance(self.block_sparse_moe, InternLM3MoELayer) and self.block_sparse_moe.use_deepep:
                outputs = self.micro_batch_forward_deepep(
                    hidden_states,
                    attention_mask,
                    position_ids,
                    output_attentions,
                    output_router_logits,
                    use_cache,
                    cache_position,
                    position_embeddings,
                    **kwargs,
                )
            else:
                outputs = self.micro_batch_forward(
                    hidden_states,
                    attention_mask,
                    position_ids,
                    output_attentions,
                    output_router_logits,
                    use_cache,
                    cache_position,
                    position_embeddings,
                    **kwargs,
                )
            return outputs

        hidden_states = hidden_states[0]

        hidden_states, residual = self.moe_pre_layer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )

        hidden_states = self.block_sparse_moe(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states, router_logits = hidden_states
        else:
            router_logits = None

        # deepnorm
        hidden_states = residual + hidden_states * self.hidden_factor

        outputs = (hidden_states,)

        if output_attentions:
            pass

        if output_router_logits:
            outputs += (router_logits,)

        return outputs


def scaled_init_method_normal(sigma: float = 1.0, num_layers: int = 1):
    """Init method based on N(0, sigma/sqrt(2*num_layers)."""
    std = sigma / math.sqrt(2.0 * num_layers)

    def init_(tensor):
        return tensor.normal_(mean=0.0, std=std)
        # return nn.init.normal_(tensor, mean=0.0, std=std)

    return init_


def get_layer_idx(module_name):
    import re

    match = re.search(r"layers\.(\d+)", module_name)
    assert match, f"{module_name} module name wrong"
    return int(match.group(1)) + 1


# Note: 不能放到 InternLM3MoEPreTrainedModel 里面作为一个方法，会导致 save_pretaind 时候卡死
def _init_weights(module, config=None):
    std = config.initializer_range
    init_scale_factor = config.init_scale_factor
    if isinstance(module, nn.Linear):
        device = module.weight.data.device
        if device == torch.device("meta"):
            return
        module.cuda()
        if "q_proj" in module.name or "k_proj" in module.name or "v_proj" in module.name or "lm_head" in module.name:
            module.weight.data.normal_(mean=0.0, std=std)
            # nn.init.normal_(module.weight.data, mean=0.0, std=std)
        elif "o_proj" in module.name:
            scaled_init_method_normal(sigma=std, num_layers=get_layer_idx(module.name))(module.weight.data)
        elif module.name.endswith("gate"):
            print(module.name)
            module.weight.data.normal_(mean=0.0, std=0.01)
            # nn.init.normal_(module.weight.data, mean=0.0, std=0.01)

        # deepnorm
        if "o_proj" in module.name or "v_proj" in module.name:
            module.weight.data.div_(init_scale_factor)

        if module.bias is not None:
            module.bias.data.zero_()
            # 0 / init_scale_factor = 0

        module.to(device)
    elif isinstance(module, nn.Embedding):
        device = module.weight.data.device
        if device == torch.device("meta"):
            return
        module.cuda()
        module.weight.data.normal_(mean=0.0, std=std)
        # nn.init.normal_(module.weight.data, mean=0.0, std=std)
        # if module.padding_idx is not None:
        #     module.weight.data[module.padding_idx].zero_()
        module.to(device)
    elif isinstance(module, MoEBlock):
        device = module.fused_w1w3.weight.data.device
        if device == torch.device("meta"):
            return
        module.cuda()

        if isinstance(module.fused_w1w3.weight.data, DTensor):
            module.fused_w1w3.weight.data.to_local().normal_(mean=0.0, std=std)
            scaled_init_method_normal(sigma=std, num_layers=get_layer_idx(module.name))(
                module.w2.weight.data.to_local()
            )
        else:
            module.fused_w1w3.weight.data.normal_(mean=0.0, std=std)
            scaled_init_method_normal(sigma=std, num_layers=get_layer_idx(module.name))(module.w2.weight.data)
        module.fused_w1w3.weight.data.div_(init_scale_factor)
        module.w2.weight.data.div_(init_scale_factor)

        module.to(device)
