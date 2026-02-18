# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# JAX Conversion - DeepSpeed config no longer needed, but kept for compatibility
GLOBAL_BATCH_SIZE = 32
MICRO_BATCH_SIZE = 4


def get_train_ds_config(offload,
                        stage=2,
                        enable_hybrid_engine=False,
                        inference_tp_size=1,
                        release_inference_cache=False,
                        pin_parameters=True,
                        tp_gather_partition_size=8,
                        max_out_tokens=512,
                        enable_tensorboard=False,
                        tb_path="",
                        tb_name=""):
    # JAX doesn't use DeepSpeed config - return empty dict for compatibility
    # JAX handles distributed training via pmap/pjit
    return {}


def get_eval_ds_config(offload, stage=0):
    # JAX doesn't use DeepSpeed config - return empty dict for compatibility
    return {}
