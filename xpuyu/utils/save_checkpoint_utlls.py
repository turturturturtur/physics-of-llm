# Copyright (c) OpenMMLab. All rights reserved.
import os
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from mmengine import mkdir_or_exist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, get_optimizer_state_dict
from xtuner._lite import get_logger
from xtuner._lite.accelerate import profile_time_and_memory


logger = get_logger()


def save_dcp_checkpoint_async(
    ckpt_dir,
    llm,
    optimizer,
    lr_scheduler,
    train_state,
    dcp_task_coordinator,
    dp_mesh,
    sp_mesh=None,
    tp_mesh=None,
    callback=None,
    **kwargs,
):
    assert "checkpoint_drop_optimizer" in kwargs
    assert "checkpoint_drop_model" in kwargs

    is_snap_shot = "snapshot" in ckpt_dir

    dp_rank = dp_mesh.get_local_rank()
    dp_size = dp_mesh.size()
    sp_rank = sp_mesh.get_local_rank() if sp_mesh is not None else 0
    tp_rank = tp_mesh.get_local_rank() if tp_mesh is not None else 0

    if is_snap_shot:
        checkpoint_drop_optimizer = False
        checkpoint_drop_model = False
    else:
        checkpoint_drop_optimizer = kwargs["checkpoint_drop_optimizer"]
        checkpoint_drop_model = kwargs["checkpoint_drop_model"]

    if checkpoint_drop_optimizer and checkpoint_drop_model:
        logger.info(f"[HF Checkpoint] Start saving PT checkpoint to {ckpt_dir} .........")

        others = {"train_state": train_state.state_dict()}
        others_dcp_dir = os.path.join(ckpt_dir, "others")
        dcp.save(others, checkpoint_id=others_dcp_dir)
    else:
        logger.info(f"[HF Checkpoint] Start saving PT checkpoint to {ckpt_dir} .........")
        if dp_mesh.get_rank() == 0:
            mkdir_or_exist(ckpt_dir)
        dist.barrier()

        with profile_time_and_memory("[PT Checkpoint]"):
            if dcp_task_coordinator is not None:
                dcp_task_coordinator.wait()

            if hasattr(train_state, "data_state_dict") and tp_rank == 0 and sp_rank == 0:
                # pretrain
                assert hasattr(train_state, "batch_sampler")

                state_dict_list = [None] * dp_size
                dist.all_gather_object(state_dict_list, train_state.data_state_dict, group=dp_mesh.get_group())

                reduced_dataset_consumed_tokens = defaultdict(int)
                for cur_dataset_state_dict in state_dict_list:
                    cur_dataset_consumed_tokens = cur_dataset_state_dict["dataset_consumed_tokens"]
                    for k, v in cur_dataset_consumed_tokens.items():
                        reduced_dataset_consumed_tokens[k] += v

                if dp_rank == 0:
                    state_dict_list[0]["dataset_consumed_tokens"] = dict(reduced_dataset_consumed_tokens)
                    for i in range(1, len(state_dict_list)):
                        state_dict_list[i]["dataset_consumed_tokens"] = {}
                    train_state.data_state_dict["dataset_consumed_tokens"] = reduced_dataset_consumed_tokens
                    logger.info(
                        f"Save ckpt. Cur batch:{train_state.batch_count}, "
                        f"dataset consumed tokens statistical overview:\n{reduced_dataset_consumed_tokens}"
                    )
                    torch.save(state_dict_list, os.path.join(ckpt_dir, "dataset.pt"))

                    if hasattr(train_state, "batch_sampler") and not isinstance(
                        train_state.batch_sampler, torch.utils.data.sampler.BatchSampler
                    ):
                        sampler_state = train_state.batch_sampler.state_dict()
                        torch.save(sampler_state, os.path.join(ckpt_dir, "sampler.pt"))

                    torch.save(train_state.state_dict(), os.path.join(ckpt_dir, "context.pt"))
                else:
                    train_state.data_state_dict["dataset_consumed_tokens"] = defaultdict(int)

            if dist.get_rank() == 0:
                torch.save(lr_scheduler.state_dict(), os.path.join(ckpt_dir, "lr_scheduler.pt"))

            dist.barrier()

            # FSDP cannot be saved via torch.save
            # Refer to https://pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html  # noqa: E501
            _options = StateDictOptions(cpu_offload=True, ignore_frozen_params=True)

            if not checkpoint_drop_optimizer:
                shard_optimizer_state_dict = get_optimizer_state_dict(llm, optimizer, options=_options)
                shard_optimizer_state_dict = {"optimizer": shard_optimizer_state_dict}
                optimizer_dcp_dir = os.path.join(ckpt_dir, "optimizer")

                # Must set different gloo group, otherwise empty save
                dcp.save(shard_optimizer_state_dict, checkpoint_id=optimizer_dcp_dir)

            if not checkpoint_drop_model:
                shard_model_state_dict = get_model_state_dict(llm, options=_options)

                model_state_dict = {"model": shard_model_state_dict}
                model_dcp_dir = os.path.join(ckpt_dir, "model")
                dcp.save(model_state_dict, checkpoint_id=model_dcp_dir)

            others = {"train_state": train_state.state_dict()}
            others_dcp_dir = os.path.join(ckpt_dir, "others")
            dcp.save(others, checkpoint_id=others_dcp_dir)

    if callback is not None:
        callback()
