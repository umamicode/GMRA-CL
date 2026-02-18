# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# JAX Conversion
import os
import math
import jax
import jax.numpy as jnp
from transformers import (
    AutoConfig,
)
from huggingface_hub import snapshot_download
from transformers import FlaxLlamaForCausalLM, FlaxAutoModelForCausalLM
from flax import linen as nn


def create_hf_model(model_class,
                    model_name_or_path,
                    tokenizer,
                    ds_config=None,
                    disable_dropout=False,
                    ):
    model_config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)

    if disable_dropout:
        model_config.dropout = 0.0
    
    # Use Flax models instead of PyTorch
    try:
        # Try to load Flax model directly
        model = FlaxAutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            config=model_config,
            trust_remote_code=True,
            _do_init=False  # We'll initialize params separately
        )
    except:
        # Fallback: convert from PyTorch if Flax version not available
        from transformers import AutoModelForCausalLM
        pt_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            config=model_config,
            trust_remote_code=True
        )
        # Convert PyTorch to Flax (this is a simplified version)
        model = FlaxAutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            config=model_config,
            trust_remote_code=True,
            from_pt=True,
            _do_init=False
        )

    # Initialize parameters
    key = jax.random.PRNGKey(0)
    input_shape = (1, 1)  # batch_size, seq_len
    params = model.init_weights(key, input_shape)
    
    # llama use eos_token_id but not end_token_id
    model.config.end_token_id = tokenizer.eos_token_id
    # compatible with OPT and llama2
    model.config.pad_token_id = model.config.eos_token_id
    
    # Resize token embeddings - vocab size should be multiple of 8
    vocab_size = int(8 * math.ceil(len(tokenizer) / 8.0))
    if hasattr(model, 'resize_token_embeddings'):
        # Flax models handle this differently
        if vocab_size != model.config.vocab_size:
            # Need to recreate model with new vocab size
            model_config.vocab_size = vocab_size
            model = FlaxAutoModelForCausalLM.from_config(
                model_config,
                _do_init=False
            )
            params = model.init_weights(key, input_shape)

    return model, params
