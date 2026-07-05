# Copyright (c) OpenMMLab. All rights reserved.
import contextlib
import os
import pickle
import time

import torch
from xtuner._lite import get_logger


logger = get_logger()

# Reference: https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/profiling.py

MEMORY_SNAPSHOT_MAX_ENTRIES = 100000


@contextlib.contextmanager
def memory_snapshot(work_dir, curr_step: int = 0):
    snapshot_dir = os.path.join(work_dir, "memory_snapshot")
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir, exist_ok=True)
    rank = torch.distributed.get_rank()

    class MemoryProfiler:
        def __init__(self, step_num: int):
            torch.cuda.memory._record_memory_history(max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES)
            # when resume training, we start from the last step
            self.step_num = step_num

        def step(self, exit_ctx: bool = False):
            if not exit_ctx:
                dir_name = f"mem_profile_iteration_{self.step_num}"
            else:
                dir_name = f"mem_profile_iteration_{self.step_num}_exit"
            curr_snapshot_dir = os.path.join(snapshot_dir, dir_name)
            if not os.path.exists(curr_snapshot_dir):
                os.makedirs(curr_snapshot_dir, exist_ok=True)
            logger.info(f"Dumping memory snapshot at step {self.step_num}")
            begin = time.monotonic()
            with open(f"{curr_snapshot_dir}/rank{rank}_memory_snapshot.pickle", "wb") as output:
                pickle.dump(torch.cuda.memory._snapshot(), output)
            logger.info(f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds")

    profiler = MemoryProfiler(curr_step)
    try:
        yield
        profiler.step(exit_ctx=False)
    except torch.OutOfMemoryError:
        profiler.step(exit_ctx=True)


def _format_time(time_us):
    """Define how to format time in FunctionEvent."""
    US_IN_SECOND = 1000.0 * 1000.0
    US_IN_MS = 1000.0
    if time_us >= US_IN_SECOND:
        return f"{time_us / US_IN_SECOND:.3f}s"
    if time_us >= US_IN_MS:
        return f"{time_us / US_IN_MS:.3f}ms"
    return f"{time_us:.3f}us"


def get_total_time(events):
    t = sum([x.self_device_time_total for x in events])
    return _format_time(t)


@contextlib.contextmanager
def torch_profiling(work_dir, curr_step: int = 0):
    trace_dir = os.path.join(work_dir, "torch_snapshot")
    if not os.path.exists(trace_dir):
        os.makedirs(trace_dir, exist_ok=True)
    rank = torch.distributed.get_rank()

    def trace_handler(prof):
        curr_trace_dir_name = "iteration_" + str(curr_step)
        curr_trace_dir = os.path.join(trace_dir, curr_trace_dir_name)
        if not os.path.exists(curr_trace_dir):
            os.makedirs(curr_trace_dir, exist_ok=True)

        total_device_time = get_total_time(prof.key_averages())

        logger.info(f"Dumping profiler traces at step {curr_step}")
        begin = time.monotonic()
        prof.export_chrome_trace(f"{curr_trace_dir}/rank{rank}_trace_time-{total_device_time}.json")
        logger.info(
            f"Finished dumping profiler traces in {time.monotonic() - begin:.2f} seconds, "
            f"total device time: {total_device_time}"
        )

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        on_trace_ready=trace_handler,
        record_shapes=True,
    ):
        yield
