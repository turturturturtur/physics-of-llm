# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import pickle
import shutil
import tempfile
from itertools import chain, zip_longest
from typing import List, Optional

import mmengine
import torch


def collect_results_cpu(result_part: list, size: int, mesh, tmpdir: Optional[str] = None) -> Optional[list]:
    """Collect results under cpu mode.

    On cpu mode, this function will save the results on different gpus to
    ``tmpdir`` and collect them by the rank 0 worker.

    Args:
        result_part (list): Result list containing result parts
            to be collected. Each item of ``result_part`` should be a picklable
            object.
        size (int): Size of the results, commonly equal to length of
            the results.
        tmpdir (str | None): Temporal directory for collected results to
            store. If set to None, it will create a random temporal directory
            for it. Defaults to None.

    Returns:
        list or None: The collected results.

    Examples:
        >>> # distributed environment
        >>> # We have 2 process groups, 2 ranks.
        >>> import mmengine.dist as dist
        >>> if dist.get_rank() == 0:
                data = ['foo', {1: 2}]
            else:
                data = [24, {'a': 'b'}]
        >>> size = 4
        >>> output = dist.collect_results_cpu(data, size)
        >>> output
        ['foo', 24, {1: 2}, {'a': 'b'}]  # rank 0
        None  # rank 1
    """
    world_size = mesh.size()
    rank = mesh.get_rank()
    src = mesh.mesh[0].item()
    rank_list = mesh.mesh.flatten().tolist()
    if world_size == 1:
        return result_part[:size]

    # create a tmp dir if it is not specified
    if tmpdir is None:
        MAX_LEN = 512
        # 32 is whitespace
        dir_tensor = torch.full((MAX_LEN,), 32, dtype=torch.uint8)
        if rank == src:
            mmengine.mkdir_or_exist(".dist_test")
            tmpdir = tempfile.mkdtemp(dir=".dist_test")
            tmpdir = torch.tensor(bytearray(tmpdir.encode()), dtype=torch.uint8)
            dir_tensor[: len(tmpdir)] = tmpdir
        mmengine.dist.broadcast(dir_tensor, src, mesh.get_group())
        tmpdir = dir_tensor.numpy().tobytes().decode().rstrip()
    else:
        mmengine.mkdir_or_exist(tmpdir)

    # dump the part result to the dir
    with open(osp.join(tmpdir, f"part_{rank}.pkl"), "wb") as f:  # type: ignore
        pickle.dump(result_part, f, protocol=2)

    torch.distributed.barrier(mesh.get_group())

    # collect all parts
    if rank != src:
        return None
    else:
        # load results of all parts from tmp dir
        part_list: List[List] = []
        for i in rank_list:
            path = osp.join(tmpdir, f"part_{i}.pkl")  # type: ignore
            if not osp.exists(path):
                # raise FileNotFoundError(
                #     f'{tmpdir} is not an shared directory for '
                #     f'rank {i}, please make sure {tmpdir} is a shared '
                #     'directory for all ranks!')
                print(f"{path} not found!")
                part_list.append([])
            else:
                with open(path, "rb") as f:
                    part_list.append(pickle.load(f))
        # sort the results
        ordered_results = []
        zipped_results = zip_longest(*part_list)
        ordered_results = [i for i in chain.from_iterable(zipped_results) if i is not None]
        # the dataloader may pad some samples
        ordered_results = ordered_results[:size]
        # remove tmp dir
        shutil.rmtree(tmpdir)  # type: ignore
        return ordered_results
