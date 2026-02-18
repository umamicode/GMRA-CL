"""
    >>> prompt = "Hey, are you conscious? Can you talk to me?"
    >>> inputs = tokenizer(prompt, return_tensors="pt")

    >>> # Generate
    >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
    >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
"""

# !/usr/bin/env python
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
import argparse
import os
import math
import sys
from tqdm import tqdm
import pandas as pd
import json

import jax
import jax.numpy as jnp
import numpy as np
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from transformers import (
    LlamaTokenizer,
)
from transformers import FlaxAutoModelForCausalLM

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
from utils.data.data_collator import DataCollator
from utils.data.data_utils import create_prompt_dataset
from utils.utils import print_rank_0, to_device, save_hf_format, set_random_seed, get_all_reduce_mean, \
    get_optimizer_grouped_parameters, save_zero_three_model, load_hf_tokenizer
from utils.ds_utils import get_train_ds_config
from utils.model.model_utils import create_hf_model
from evaluations import eval_ScienceQA, eval_MeetingBank, eval_PapyrusF, eval_CStance, eval_Py150, eval_FOMC, eval_NumGLUE_cm, eval_NumGLUE_ds # to be continued
from training.params import Method2Class, AllDatasetName

from model.Replay.LFPT5 import getInitialPrompt
from model.Dynamic_network.PP import PP, convert_PP_model
from model.Dynamic_network.L2P import convert_L2P_model


# dist.init_process_group(backend='nccl')

# # add flash attention
# from utils.flash_attention.llama_flash_att import replace_llama_attn_with_flash_attn
# from utils.flash_attention.bloom_flash_att import replace_bloom_attn_with_flash_attn

# replace_llama_attn_with_flash_attn()
# replace_bloom_attn_with_flash_attn()


def parse_args():
    def list_of_strings(arg):
        return arg.split(',')
    parser = argparse.ArgumentParser(
        description=
        "Finetune a transformers model on a causal language modeling task")
    parser.add_argument('--data_path',
                        type=str,
                        default='Dahoas/rm-static',
                        help='Path to the training dataset. A single data path.')
    parser.add_argument('--dataset_name',
                    type=list_of_strings,
                    default='all',
                    help='Dataset to be used.')
    parser.add_argument(
        '--data_output_path',
        type=str,
        default='/tmp/data_files/',
        help=
        'Where to store the data-related files such as shuffle index. This needs to be on a local storage of a node (not on a shared storage)'
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help=
        "Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--inference_model_path",
        type=str,
        help=
        "Path to inference model.",
        required=True,
    )

    parser.add_argument(
        "--max_prompt_len",
        type=int,
        default=512,
        help="The maximum sequence length.",
    )
    # inference params
    parser.add_argument(
        "--max_ans_len",
        type=int,
        default=256,
        help="The maximum answer length.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Generate temperature params.",
    )
    parser.add_argument(
        "--inference_batch",
        type=int,
        default=4,
        help="Inference batch size.",
    )

    parser.add_argument("--output_dir",
                        type=str,
                        default=None,
                        help="Where to store the model.")
    parser.add_argument("--seed",
                        type=int,
                        default=42,
                        help="A seed for reproducible training.")

    # local_rank 一般表示当前进程在当前节点的编号，global_rank 表示当前进程在所有进程中的编号
    # local_rank 为 -1 时，表示不使用分布式训练。这个值一般由 pytorch/deepspeed 自动设置，用户不用管
    parser.add_argument("--local_rank",
                        type=int,
                        default=-1,
                        help="local_rank for distributed training on gpus")

    # added by wangxiao
    parser.add_argument('--inference_output_path',
                        type=str,
                        default=None,
                        help="Where to store inference results.")
    parser.add_argument('--CL_method',
            default=None,
            help='continual learning method used')

    # JAX doesn't use DeepSpeed config
    args = parser.parse_args()

    return args


def main():
    args = parse_args()
    # local_rank = int(os.getenv('LOCAL_RANK', '0'))
    # 自动获取 word_size
    world_size = int(os.getenv('WORLD_SIZE', '1'))

    # JAX distributed setup
    if args.local_rank == -1:
        device = None  # JAX handles device placement
        args.global_rank = 0
    else:
        try:
            jax.distributed.initialize()
            args.global_rank = jax.process_index()
        except:
            args.global_rank = 0
        device = None

    # If passed along, set the training seed now.
    set_random_seed(args.seed)
    # Barrier to make sure all process are ready to train
    # torch.distributed.barrier()


    # set evaluation batch size
    # only support bs = 1, cause right padding training logic
    # TODO, modify left pad for training and inference
    from transformers import GenerationConfig
    generation_config = GenerationConfig(
        temperature=args.temperature,
        do_sample=True,
        num_return_sequences=1
    )
    
    def dist_results_gather(generate_ids, pad_token=-1):
        # JAX version - simplified for single device or use jax.pmap for multi-device
        result = generate_ids  # JAX array
        local_batch_size = result.shape[0]
        local_seq_len = result.shape[1]
        
        # For multi-device, use jax.pmap or jax.lax.all_gather
        # For now, simplified version
        max_seq_len = local_seq_len
        
        # Pad if needed
        if result.shape[1] < max_seq_len:
            pad_width = ((0, 0), (max_seq_len - result.shape[1], 0))
            result = jnp.pad(result, pad_width, mode='constant', constant_values=pad_token)
        
        return result, max_seq_len
    
    def prediction(model, params, infer_dataloader):
        predicted_sequences = []
        sources_sequences = []
        label_sequences = []

        for step, batch in enumerate(infer_dataloader):
            ground_truths_ids = tokenizer(batch['gts'], 
                                            truncation=True,
                                            max_length=args.max_ans_len,
                                            add_special_tokens=False,
                                            padding='max_length',
                                            return_tensors='np')['input_ids']  # JAX uses numpy
            del batch['gts']
            del batch['sources']
            batch = to_device(batch, device)
            prompt_len = batch['input_ids'].shape[1]

            # update progress bar
            if args.global_rank == 0:
                progress_bar.update(1)
                description = f"Step {step}"
                progress_bar.set_description(description, refresh=False)

            # JAX generation
            input_ids = batch['input_ids']
            attention_mask = batch.get('attention_mask', None)
            
            generate_ids = model.generate(
                {'params': params},
                input_ids,
                attention_mask=attention_mask,
                max_length=input_ids.shape[1] + args.max_ans_len,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.unk_token_id,
                temperature=args.temperature,
                do_sample=True,
                num_return_sequences=1,
                rngs={'params': jax.random.PRNGKey(42)}
            ).sequences
            
            # Convert to numpy for decoding
            generate_ids_np = np.array(generate_ids)
            ground_truths_ids_np = np.array(ground_truths_ids)
            
            # add for distributed 
            gathered_ids, max_seq_len = dist_results_gather(generate_ids_np, tokenizer.eos_token_id)
            gathered_labels, max_label_len = dist_results_gather(ground_truths_ids_np, tokenizer.eos_token_id)

            if args.global_rank <= 0:
                sou_sequences = tokenizer.batch_decode(gathered_ids[:, :max_seq_len], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                pre_sequences = tokenizer.batch_decode(gathered_ids[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                lab_sequences = tokenizer.batch_decode(gathered_labels[:, :max_label_len], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                predicted_sequences += pre_sequences
                sources_sequences += sou_sequences
                label_sequences += lab_sequences

        return sources_sequences, predicted_sequences, label_sequences


    def save_inference_results(evaluation_result: dict, sources_sequences: list, predicted_sequences: list,
                                ground_truths: list, round: int, i_task: int, task: str):
        # save as a json file
        df = {"eval": evaluation_result, 'prompts': sources_sequences, 'results': predicted_sequences,
                'labels': ground_truths}
        if not os.path.exists(args.inference_output_path):
            os.makedirs(args.inference_output_path)

        with open(args.inference_output_path + "/results-" + str(round) + "-" + str(i_task) + "-" + task + ".json", "w+", encoding='utf-8') as file:
            json.dump(df, file, ensure_ascii=False)
    
    if args.dataset_name[0] == "all":
        Datasets = AllDatasetName
    else:
        Datasets = args.dataset_name
        
    dataset_len = len(Datasets)
    

    for round in range(dataset_len):
        tokenizer = load_hf_tokenizer(args.model_name_or_path, fast_tokenizer=True)

        # default the LLM is decoder only model, so padding side is left
        assert tokenizer.padding_side == 'left'
        assert tokenizer.truncation_side == "left"

        model, params = create_hf_model(FlaxAutoModelForCausalLM,
                                args.model_name_or_path,
                                tokenizer,
                                ds_config=None,
                                )
        if args.CL_method == "LFPT5":
            from utils.my_peft import get_peft_model, PromptTuningInit, PromptTuningConfig, LoraConfig, TaskType

            initial_prompt = getInitialPrompt(tokenizer, prompt_token_number=300)
            peft_config = PromptTuningConfig(
                task_type=TaskType.CAUSAL_LM,
                prompt_tuning_init=PromptTuningInit.TEXT,
                num_virtual_tokens=300,
                prompt_tuning_init_text=initial_prompt,
                tokenizer_name_or_path=args.model_name_or_path,
            )
            model = get_peft_model(model, peft_config)

        if args.CL_method == "O-LoRA":
            from utils.my_peft import get_peft_model, PromptTuningInit, PromptTuningConfig, LoraConfig, TaskType

            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=32, lora_dropout=0.1
            )
            model = get_peft_model(model, peft_config)
            for name, param in model.named_parameters():
                if name.find("loranew_") != -1:
                    param.requires_grad = True
                elif name.find("lora_") != -1:
                    param.requires_grad = False
                    
        if args.CL_method == "OGD":
            from peft import get_peft_model, LoraConfig, TaskType
            
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=32, lora_dropout=0.1
            )
            model = get_peft_model(model, peft_config)
            for name, param in model.named_parameters():
                if name.find("lora") != -1:
                    param.requires_grad = True
                    
            if args.CL_method=="PP" or args.CL_method=="L2P":
                # Get embedding dimensions from params
                if "opt" in args.model_name_or_path.lower():
                    embed_tokens_shape = params['model']['decoder']['embed_tokens']['embedding'].shape
                    args.embed_tokens_dim = embed_tokens_shape[1]
                    args.embed_tokens_length = embed_tokens_shape[0]
                elif "llama" in args.model_name_or_path.lower():
                    embed_tokens_shape = params['model']['embed_tokens']['embedding'].shape
                    args.embed_tokens_dim = embed_tokens_shape[1]
                    args.embed_tokens_length = embed_tokens_shape[0]
                
                if args.CL_method=="PP":
                    args.prefix_len = 20
                    model, params = convert_PP_model(model, params, args)
                    
                elif args.CL_method=="L2P":
                    args.pool_size = 10
                    args.prompt_length = 5
                    args.prompt_init = "uniform"
                    model, params = convert_L2P_model(model, params, args)
        inference_model_path = os.path.join(args.inference_model_path, str(round))

        # Load Flax model params
        from flax import serialization
        with open(os.path.join(inference_model_path, "flax_model.msgpack"), 'rb') as f:
            params = serialization.from_bytes(params, f.read())
        
        # JAX doesn't use DeepSpeed inference - model is ready to use

        for infer_task_id in range(round+1):
            dataset = Datasets[infer_task_id]
            dataset_path = os.path.join(args.data_path,dataset)

            # Prepare the data
            _, _, infer_dataset = create_prompt_dataset(
                args.local_rank,
                dataset_path,
                args.data_output_path,
                args.seed
            )

            inf_data_collator = DataCollator(
                tokenizer,
                model=model,
                padding="longest",
                max_prompt_len=args.max_prompt_len,
                max_ans_len=args.max_ans_len,
                pad_to_multiple_of=8,
                inference=True
            )

            infer_sampler = SequentialSampler(infer_dataset)
            infer_dataloader = DataLoader(infer_dataset,
                                        collate_fn=inf_data_collator,
                                        sampler=infer_sampler,
                                        batch_size=args.inference_batch)

            progress_bar = tqdm(total=len(infer_dataloader), leave=True, disable=(args.global_rank != 0))

            # Inference !
            print_rank_0("***** Start inference *****", args.global_rank)
            sources_sequences, predicted_sequences, ground_truths = prediction(model, params, infer_dataloader)

            # Get Accuracy/ROUGE/BLEU/...
            # The evaluation result is stored in a dictionary. e.g. {"accuracy": .., "rouge-L": ..}
            if args.global_rank <= 0:

                if dataset == "ScienceQA":
                    evaluation_result = eval_ScienceQA.eval(predicted_sequences, ground_truths)
                elif dataset == "MeetingBank":
                    evaluation_result = eval_MeetingBank.eval(predicted_sequences, ground_truths)
                elif dataset == "C-STANCE":
                    evaluation_result = eval_CStance.eval(predicted_sequences, ground_truths)
                elif dataset == "Papyrus-f":
                    evaluation_result = eval_PapyrusF.eval(predicted_sequences, ground_truths)
                elif dataset == "Py150":
                    evaluation_result = eval_Py150.eval(predicted_sequences, ground_truths)
                elif dataset == "FOMC":
                    evaluation_result = eval_FOMC.eval(predicted_sequences, ground_truths)
                elif dataset == "NumGLUE-cm":
                    evaluation_result = eval_NumGLUE_cm.eval(predicted_sequences, ground_truths)
                elif dataset == "NumGLUE-ds":
                    evaluation_result = eval_NumGLUE_ds.eval(predicted_sequences, ground_truths)
                else:
                    evaluation_result = {}

                print("***** Saving inference results *****")
                save_inference_results(evaluation_result, sources_sequences, predicted_sequences, ground_truths, round, infer_task_id, dataset)

if __name__ == "__main__":
    main()
