# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# JAX Conversion
import os
import jax
import jax.numpy as jnp
import random
import numpy as np
from transformers import set_seed, AutoTokenizer
import json
from flax import jax_utils


def print_rank_0(msg, rank=0):
    if rank <= 0:
        print(msg)


def to_device(batch, device=None):
    # JAX arrays are already on device, just ensure they're jax arrays
    output = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            output[k] = jnp.array(v)
        elif isinstance(v, (list, tuple)) and len(v) > 0 and isinstance(v[0], (int, float)):
            output[k] = jnp.array(v)
        else:
            output[k] = v
    return output


class MovingAverage:

    def __init__(self):
        self.count = 0
        self.total = 0
        self.mean = 0

    def update(self, num):
        self.total += num
        self.count += 1
        self.mean = self.total / self.count

        return self.mean


def load_hf_tokenizer(model_name_or_path, fast_tokenizer=True):
    if "llama" in model_name_or_path:
        from transformers.models.llama import LlamaTokenizer
        tokenizer = LlamaTokenizer.from_pretrained(
            model_name_or_path, fast_tokenizer=fast_tokenizer)
        if tokenizer.pad_token is None:
            # assert tokenizer.eos_token is not None
            tokenizer.add_special_tokens({'pad_token': tokenizer.unk_token})
            # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            tokenizer.padding_side = 'left'
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, fast_tokenizer=fast_tokenizer, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        # for falcon
        if tokenizer.bos_token is None:
            tokenizer.bos_token = tokenizer.eos_token
        # make sure tokenizer is right pad in our logic
        tokenizer.padding_side = 'left'

    tokenizer.truncation_side = "left"

    return tokenizer


def save_hf_format(model, tokenizer, args, sub_folder=""):
    # used to save huggingface format, so we can use it for hf.from_pretrained
    from flax import serialization
    import pickle
    
    model_to_save = model
    CONFIG_NAME = "config.json"
    WEIGHTS_NAME = "flax_model.msgpack"
    output_dir = os.path.join(args.output_dir, sub_folder)
    os.makedirs(output_dir, exist_ok=True)
    output_model_file = os.path.join(output_dir, WEIGHTS_NAME)
    output_config_file = os.path.join(output_dir, CONFIG_NAME)
    
    # Save Flax model params
    if hasattr(model_to_save, 'params'):
        params = model_to_save.params
    elif hasattr(model_to_save, 'module') and hasattr(model_to_save.module, 'params'):
        params = model_to_save.module.params
    else:
        params = model_to_save
    
    with open(output_model_file, 'wb') as f:
        f.write(serialization.to_bytes(params))
    
    if hasattr(model_to_save, 'config'):
        model_to_save.config.to_json_file(output_config_file)
    elif hasattr(model_to_save, 'module') and hasattr(model_to_save.module, 'config'):
        model_to_save.module.config.to_json_file(output_config_file)
    
    tokenizer.save_pretrained(output_dir)

def set_random_seed(seed):
    if seed is not None:
        set_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        # JAX uses a key-based RNG system
        key = jax.random.PRNGKey(seed)
        return key


def get_all_reduce_mean(tensor):
    # JAX uses pmap for distributed operations
    # This is a placeholder - actual implementation depends on pmap setup
    world_size = jax.process_count()
    tensor = jax.lax.psum(tensor, axis_name='batch')
    tensor = tensor / world_size
    return tensor


def get_optimizer_grouped_parameters(
    model,
    weight_decay,
    lora_lr=5e-4,
    no_decay_name_list=["bias", "LayerNorm", "layer_norm"],
    lora_name_list=["lora_right_weight", "lora_left_weight"],
):
    # JAX/Flax uses optax for optimizers with parameter filtering
    import optax
    
    # Flax models use params dict structure
    def should_decay(path, param):
        path_str = '/'.join(path) if isinstance(path, tuple) else str(path)
        # Check if parameter should have weight decay
        if any(nd in path_str for nd in no_decay_name_list):
            return False
        if any(nd in path_str for nd in lora_name_list):
            return False  # LoRA params handled separately
        return True
    
    def is_lora_param(path, param):
        path_str = '/'.join(path) if isinstance(path, tuple) else str(path)
        return any(nd in path_str for nd in lora_name_list)
    
    # Return filter functions for optax
    return {
        'weight_decay_filter': should_decay,
        'lora_filter': is_lora_param,
        'weight_decay': weight_decay,
        'lora_lr': lora_lr,
    }


def moving_average(model_params, model_ema_params, beta=0.992):
    # JAX version of moving average using tree_map
    from flax.core import freeze, unfreeze
    
    def update_param(param, param_ema):
        return beta * param_ema + (1 - beta) * param
    
    if isinstance(model_params, dict):
        model_params = unfreeze(model_params) if isinstance(model_params, freeze) else model_params
        model_ema_params = unfreeze(model_ema_params) if isinstance(model_ema_params, freeze) else model_ema_params
    
    updated_params = jax.tree_map(update_param, model_params, model_ema_params)
    return freeze(updated_params) if isinstance(model_ema_params, freeze) else updated_params


def save_zero_three_model(model_ema, global_rank, save_dir, zero_stage=0, sub_folder=""):
    # JAX doesn't have ZeRO stage 3 equivalent - use standard saving
    from flax import serialization
    
    save_dir = os.path.join(save_dir, sub_folder)
    os.makedirs(save_dir, exist_ok=True)
    WEIGHTS_NAME = "flax_model.msgpack"
    output_model_file = os.path.join(save_dir, WEIGHTS_NAME)

    model_to_save = model_ema
    if hasattr(model_ema, 'module'):
        model_to_save = model_ema.module
    
    if global_rank == 0:
        if hasattr(model_to_save, 'params'):
            params = model_to_save.params
        else:
            params = model_to_save
        
        # Filter out lora params if needed
        from flax.core import freeze, unfreeze
        if isinstance(params, dict):
            params = unfreeze(params) if isinstance(params, freeze) else params
            filtered_params = {k: v for k, v in params.items() if "lora" not in k}
            params = freeze(filtered_params) if isinstance(params, freeze) else filtered_params
        
        with open(output_model_file, 'wb') as f:
            f.write(serialization.to_bytes(params))
