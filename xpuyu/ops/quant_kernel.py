# Copyright (c) OpenMMLab. All rights reserved.
import torch


def to_fp8_saturated(x: torch.Tensor, float8_dtype: torch.dtype):
    max_value = torch.finfo(float8_dtype).max
    x = x.clamp(min=-max_value, max=max_value)
    return x.to(float8_dtype)


def _get_min_alignment(size: int, alignment_value: int) -> int:
    return (1 + ((size - 1) // alignment_value)) * alignment_value


def pad_tensor_for_matmul(tensor, dims) -> torch.Tensor:
    assert tensor.dim() == 2
    dim1, dim2 = tensor.shape

    if isinstance(dims, int):
        dims = (dims,)

    dim1_aligned = _get_min_alignment(dim1, 128) if 0 in dims else dim1
    dim2_aligned = _get_min_alignment(dim2, 128) if 1 in dims else dim2

    pad_dim1 = dim1_aligned - dim1
    pad_dim2 = dim2_aligned - dim2

    return torch.nn.functional.pad(tensor, (0, pad_dim2, 0, pad_dim1))


@torch.compile(fullgraph=True)
def cast_to_per_block_fp8(w, float8_dtype=torch.float8_e4m3fn):
    dout_ori, din_ori = w.shape
    w = pad_tensor_for_matmul(w, (0, 1))
    dout, din = w.shape
    block_size = 128
    w = (
        w.view(dout // block_size, block_size, din // block_size, block_size)
        .transpose(1, 2)
        .reshape(-1, block_size * block_size)
    )
    w_amax = w.abs().amax(-1, True)
    w_scale = w_amax.float() / torch.finfo(float8_dtype).max
    w_scaled = w.float() / w_scale
    w_bits_fp8 = to_fp8_saturated(w_scaled, float8_dtype)
    w_bits_fp8 = (
        w_bits_fp8.view(dout // block_size, din // block_size, block_size, block_size)
        .transpose(1, 2)
        .reshape(dout, din)
    )
    w_scale = w_scale.view(dout // block_size, din // block_size)
    w_bits_fp8 = w_bits_fp8[:dout_ori, :din_ori]
    return w_bits_fp8, w_scale
