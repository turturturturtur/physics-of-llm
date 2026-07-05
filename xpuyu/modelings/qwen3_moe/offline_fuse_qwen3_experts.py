import argparse
import json
import os
import shutil
from collections import defaultdict

import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm


device = "cpu"


# Hyperparameters for Deepseekv3
NUM_DENSE_LAYERS = 3
NUM_HIDDEN_LAYERS = 61


def get_tensor_size(tensor):
    """Estimate the memory size of a tensor in bytes."""
    return tensor.numel() * torch.finfo(tensor.dtype).bits // 8


def ifcontains(key: str, expected_keys: list[str]):
    return any(_k in key for _k in expected_keys)


class MOEModelConverter:
    def __init__(
        self,
        num_experts=256,
        hidden_size=7168,
        ffn_size=2048,
        second_moe_layers=4,
        first_dense_layers=1,
        size_of_safetensor=8,
    ):
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.ffn_size = ffn_size

        self.SECOND_MOE_LAYERS = second_moe_layers
        self.FIRST_DENSE_LAYERS = first_dense_layers

        self.SIZE_THRESHOLD = size_of_safetensor * 1024 * 1024 * 1024  # 8GB
        self.safetensor_name2model_keys = defaultdict(list)

        self.first_dense_expected_keys = []
        self.second_moe_expected_keys = []
        self.expected_keys = []
        self.weight_map = {}
        self.global_layer_id = 0

    def copy_other_files(self, input_dir, output_dir):
        """Copy other files to output directory."""
        FILE_NAMES = [
            "config.json",
            "configuration_deepseek.py",
            "modeling_deepseek.py",
            "tokenizer_config.json",
            "tokenizer.json",
        ]
        for file_name in FILE_NAMES:
            src_file_path = os.path.join(input_dir, file_name)
            dst_file_path = os.path.join(output_dir, file_name)
            if os.path.exists(src_file_path):
                shutil.copy(src_file_path, dst_file_path)

    def get_weight_map(self, model_folder, all_layers=False):
        # for dense layers
        for i in range(self.FIRST_DENSE_LAYERS):
            self.first_dense_expected_keys.append(f"layers.{i}")

        # for moe layers
        for i in range(NUM_DENSE_LAYERS, self.SECOND_MOE_LAYERS + NUM_DENSE_LAYERS):
            self.second_moe_expected_keys.append(f"layers.{i}")

        self.expected_keys = self.first_dense_expected_keys + self.second_moe_expected_keys
        self.expected_keys.append("model.embed_tokens.weight")
        self.expected_keys.append("lm_head.weight")
        self.expected_keys.append("model.norm.weight")

        safetensor_index = os.path.join(model_folder, "model.safetensors.index.json")
        assert os.path.exists(safetensor_index), f"safetensor index file not found: {safetensor_index}"

        with open(safetensor_index) as f:
            idx_book = json.load(f)
            if all_layers:  # no filter
                self.weight_map = idx_book["weight_map"]
                self.FIRST_DENSE_LAYERS = NUM_DENSE_LAYERS
                self.SECOND_MOE_LAYERS = NUM_HIDDEN_LAYERS - NUM_DENSE_LAYERS
            else:
                self.weight_map = {
                    k: v for k, v in idx_book["weight_map"].items() if ifcontains(k, self.expected_keys)
                }

        assert self.FIRST_DENSE_LAYERS < NUM_DENSE_LAYERS + 1, (
            f"first_dense_layers must be in range [0, {NUM_DENSE_LAYERS})"
        )
        assert self.SECOND_MOE_LAYERS <= NUM_HIDDEN_LAYERS - NUM_DENSE_LAYERS, (
            f"second_moe_layers must be in range [0, {NUM_HIDDEN_LAYERS - NUM_DENSE_LAYERS})"
        )

    def save_chunk(self, chunk, output_dir, chunk_idx):
        output_path = os.path.join(output_dir, f"model-{chunk_idx:05d}.safetensors")
        save_file(chunk, output_path)
        chunk_size = sum(t.nelement() * t.element_size() for t in chunk.values()) / (1024**3)
        print(f"Saved chunk {chunk_idx} to {output_path} with size {chunk_size:.2f}GB")
        print(f"Keys in chunk: {list(chunk.keys())}")
        return output_path

    def get_layer_state_dict(self, layer_idx, model_folder):
        layer_prefix = f"model.layers.{layer_idx}."
        state_dict = {}
        safetensor_set = set()
        for key, safetensor_name in self.weight_map.items():
            if layer_prefix in key or key in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"]:
                safetensor_set.add(safetensor_name)

        for safetensor_name in safetensor_set:
            _state_dict = load_file(os.path.join(model_folder, safetensor_name), device=device)
            for key in _state_dict:
                if layer_prefix in key or key in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"]:
                    state_dict[key] = _state_dict[key]
            del _state_dict

        torch.cuda.empty_cache()
        return state_dict

    def process_dense_layers(self, model_folder, output_dir):
        print(">>>>>>>>>>>>>>>>>>> Processing dense layers")
        current_chunk, current_size, chunk_idx, fused_map_index = {}, 0, 0, {}

        for layer_idx in tqdm(range(self.FIRST_DENSE_LAYERS), desc="Dense layers"):
            layer_state_dict = self.get_layer_state_dict(layer_idx, model_folder)

            for key, tensor in layer_state_dict.items():
                current_chunk[key.replace(f"model.layers.{layer_idx}.", f"model.layers.{self.global_layer_id}.")] = (
                    tensor
                )
                current_size += get_tensor_size(tensor)
                fused_map_index[key.replace(f"model.layers.{layer_idx}.", f"model.layers.{self.global_layer_id}.")] = (
                    f"model-{chunk_idx:05d}.safetensors"
                )

                if current_size >= self.SIZE_THRESHOLD:
                    self.save_chunk(current_chunk, output_dir, chunk_idx)
                    chunk_idx += 1
                    current_chunk, current_size = {}, 0
            self.global_layer_id += 1

        if current_chunk:
            self.save_chunk(current_chunk, output_dir, chunk_idx)
            chunk_idx += 1

        return chunk_idx, fused_map_index

    def process_moe_layers(self, model_folder, output_dir, start_chunk_idx, fused_map_index):
        print(">>>>>>>>>>>>>>>>>>>> Processing MoE layers")
        current_chunk, current_size, chunk_idx = {}, 0, start_chunk_idx

        for layer_idx in tqdm(range(NUM_DENSE_LAYERS, self.SECOND_MOE_LAYERS + NUM_DENSE_LAYERS), desc="MoE layers"):
            print(f"Processing MoE layer {layer_idx}")

            layer_state_dict = self.get_layer_state_dict(layer_idx, model_folder)

            w1_list = [
                layer_state_dict[f"model.layers.{layer_idx}.mlp.experts.{e}.up_proj.weight"]
                .pin_memory()
                .to("cuda", non_blocking=True)
                for e in range(self.num_experts)
            ]
            w3_list = [
                layer_state_dict[f"model.layers.{layer_idx}.mlp.experts.{e}.gate_proj.weight"]
                .pin_memory()
                .to("cuda", non_blocking=True)
                for e in range(self.num_experts)
            ]
            w2_list = [
                layer_state_dict[f"model.layers.{layer_idx}.mlp.experts.{e}.down_proj.weight"]
                .pin_memory()
                .to("cuda", non_blocking=True)
                for e in range(self.num_experts)
            ]

            torch.cuda.synchronize()

            fused_w1w3 = torch.cat([torch.cat([w1.T, w3.T], dim=1) for w1, w3 in zip(w1_list, w3_list)], dim=0)
            fused_w2 = torch.cat([w.T for w in w2_list], dim=0)

            for name, tensor in [
                (f"model.layers.{layer_idx}.mlp.experts.fused_w1w3", fused_w1w3.contiguous().cpu()),
                (f"model.layers.{layer_idx}.mlp.experts.w2", fused_w2.contiguous().cpu()),
            ]:
                tensor_size = tensor.nelement() * tensor.element_size()
                if current_size + tensor_size > self.SIZE_THRESHOLD and current_chunk:
                    self.save_chunk(current_chunk, output_dir, chunk_idx)
                    chunk_idx += 1
                    current_chunk, current_size = {}, 0

                current_chunk[name.replace(f"model.layers.{layer_idx}.", f"model.layers.{self.global_layer_id}.")] = (
                    tensor
                )
                current_size += tensor_size
                fused_map_index[
                    name.replace(f"model.layers.{layer_idx}.", f"model.layers.{self.global_layer_id}.")
                ] = f"model-{chunk_idx:05d}.safetensors"

            for key, tensor in layer_state_dict.items():
                if f"model.layers.{layer_idx}." in key and ".experts." not in key:
                    tensor_size = tensor.nelement() * tensor.element_size()
                    if current_size + tensor_size > self.SIZE_THRESHOLD and current_chunk:
                        self.save_chunk(current_chunk, output_dir, chunk_idx)
                        chunk_idx += 1
                        current_chunk, current_size = {}, 0

                    current_chunk[
                        key.replace(f"model.layers.{layer_idx}.", f"model.layers.{self.global_layer_id}.")
                    ] = tensor
                    current_size += tensor_size
                    fused_map_index[
                        key.replace(f"model.layers.{layer_idx}.", f"model.layers.{self.global_layer_id}.")
                    ] = f"model-{chunk_idx:05d}.safetensors"

            for e in range(self.num_experts):
                for w in ["up_proj.weight", "down_proj.weight", "gate_proj.weight"]:
                    del layer_state_dict[f"model.layers.{layer_idx}.mlp.experts.{e}.{w}"]
            torch.cuda.empty_cache()

            self.global_layer_id += 1

        if current_chunk:
            self.save_chunk(current_chunk, output_dir, chunk_idx)

        return fused_map_index

    def convert_to_fused(self, model_folder, output_dir, all_layers=False):
        print("Converting split model to fused format")
        os.makedirs(output_dir, exist_ok=True)

        chunk_idx, fused_map_index = self.process_dense_layers(model_folder, output_dir)
        fused_map_index = self.process_moe_layers(model_folder, output_dir, chunk_idx, fused_map_index)
        self.copy_other_files(model_folder, output_dir)

        with open(os.path.join(output_dir, "config.json")) as f:
            config = json.load(f)
            config["n_routed_experts"] = self.num_experts
            config["first_k_dense_replace"] = self.FIRST_DENSE_LAYERS
            if all_layers:
                config["num_hidden_layers"] = self.SECOND_MOE_LAYERS + self.FIRST_DENSE_LAYERS - 1  # last one is MTP
            else:
                config["num_hidden_layers"] = self.SECOND_MOE_LAYERS + self.FIRST_DENSE_LAYERS
            with open(os.path.join(output_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2)

        index_data = {"metadata": {"format": "pt"}, "weight_map": fused_map_index}
        index_path = os.path.join(output_dir, "model.safetensors.index.json")
        with open(index_path, "w") as f:
            json.dump(index_data, f, indent=2)

        print(f"All fused layers saved in: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert DeepSeek-V3 model to fused format")
    parser.add_argument(
        "--model_folder",
        type=str,
        required=True,
        help="Path to the input model folder",
        default="/cpfs01/shared/llm_ddd/opencompass/models/hf_hub/models--deepseek-ai--DeepSeek-V3-BF16",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output directory")
    parser.add_argument("--first_dense_layers", type=int, default=3, help="Number of first dense layers")
    parser.add_argument("--second_moe_layers", type=int, default=1, help="Number of second MoE layers")
    parser.add_argument("--all-layers", action="store_true", help="Convert all layers")
    parser.add_argument("--size_of_safetensor", type=int, default=8, help="Size of safetensor in GB")
    parser.add_argument("--profile", action="store_true", default=False, help="Profile the conversion")
    args = parser.parse_args()

    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)

    config_path = os.path.join(args.model_folder, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    num_experts = config.get("n_routed_experts", 256)
    hidden_size = config.get("hidden_size", 7168)
    ffn_size = config.get("moe_intermediate_size", 2048)

    converter = MOEModelConverter(
        num_experts=num_experts,
        hidden_size=hidden_size,
        ffn_size=ffn_size,
        second_moe_layers=args.second_moe_layers,
        first_dense_layers=args.first_dense_layers,
        size_of_safetensor=args.size_of_safetensor,
    )
    converter.get_weight_map(args.model_folder, args.all_layers)

    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(
            record_shapes=True, profile_memory=True, activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
        ) as prof:
            converter.convert_to_fused(args.model_folder, args.output_dir, args.all_layers)
        prof.export_chrome_trace("profiler_for_offline_convert_dpsv3_moe.json")
    else:
        converter.convert_to_fused(args.model_folder, args.output_dir, args.all_layers)


if __name__ == "__main__":
    main()
