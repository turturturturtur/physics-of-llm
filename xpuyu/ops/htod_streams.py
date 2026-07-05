# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional

import torch
import torch.distributed as dist


# Use htod_stream to reduce cpu wait time
# HTOD_STREAMS must be set after intra_layer_micro_batch is determined
# Currently, we need to init `intra_layer_micro_batch` cuda streams.
# Don't know why one cuda stream fails.
# todo
HTOD_STREAMS: Optional[List[torch.cuda.Stream]] = None


def set_htod_streams(intra_layer_micro_batch):
    assert dist.is_initialized(), "Call set_htod_streams after dist initialized."
    global HTOD_STREAMS
    HTOD_STREAMS = [torch.cuda.Stream(device=torch.cuda.current_device()) for _ in range(intra_layer_micro_batch)]


def get_htod_streams():
    return HTOD_STREAMS
