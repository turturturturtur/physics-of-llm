# Copyright (c) OpenMMLab. All rights reserved.
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh


_EP_MESH = None


def setup_moe(ep_size):
    world_size = dist.get_world_size()
    experts_fsdp_size = world_size // ep_size
    moe_model_mesh = init_device_mesh("cuda", (experts_fsdp_size, ep_size), mesh_dim_names=("experts_fsdp", "ep"))

    global _EP_MESH
    _EP_MESH = moe_model_mesh["ep"]


def get_ep_mesh():
    return _EP_MESH
