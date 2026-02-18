#!/usr/bin/env python
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
import sys
sys.dont_write_bytecode = True

import argparse
import os
import math
import sys
from tqdm import tqdm
import random

import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, ConcatDataset, Subset
from torch.utils.data.distributed import DistributedSampler

from transformers import (
    LlamaForCausalLM,
    LlamaTokenizer,
    AutoModelForCausalLM,
    SchedulerType,
    default_data_collator,
    get_scheduler,
    get_constant_schedule_with_warmup
)

import deepspeed
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
from deepspeed.utils import safe_get_full_grad


sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
from utils.data.data_utils import create_prompt_dataset
from utils.data.data_collator import DataCollator
from utils.utils import print_rank_0, to_device, save_hf_format, set_random_seed, get_all_reduce_mean, get_optimizer_grouped_parameters, save_zero_three_model, load_hf_tokenizer
from utils.ds_utils import get_train_ds_config
from utils.module.lora import convert_linear_layer_to_lora, convert_lora_to_linear_layer, only_optimize_lora_parameters
from utils.model.model_utils import create_hf_model

# add flash attention
from utils.flash_attention.llama_flash_att import replace_llama_attn_with_flash_attn
from utils.flash_attention.bloom_flash_att import replace_bloom_attn_with_flash_attn

#replace_llama_attn_with_flash_attn()
#replace_bloom_attn_with_flash_attn()

# my_peft中修改了lora相关的逻辑
from model.Replay.LFPT5 import getInitialPrompt
from model.Dynamic_network.PP import PP, convert_PP_model
from model.Dynamic_network.L2P import convert_L2P_model


from params import Method2Class, AllDatasetName


from deepspeed.profiling.flops_profiler import FlopsProfiler

import copy
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
import torch.nn.functional as F   # only needed for the BN‑update loader


def parse_args():
    def list_of_strings(arg):
        return arg.split(',')
    parser = argparse.ArgumentParser(
        description=
        "Finetune a transformers model on a causal language modeling task")
    parser.add_argument('--data_path',
                        type=str,
                        default='Dahoas/rm-static',
                        help='Path to the training dataset, a single data path.')
    parser.add_argument('--dataset_name',
                        type=list_of_strings,
                        default='all',
                        help='Dataset to be used.')
    
    parser.add_argument('--replay_dataset_name',
                    type=str,
                    default='Lima',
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
        "--per_device_train_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--max_prompt_len",
        type=int,
        default=512,
        help="The maximum sequence length.",
    )
    parser.add_argument(
        "--max_ans_len",
        type=int,
        default=512,
        help="The maximum sequence length.",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help=
        "Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay",
                        type=float,
                        default=0.,
                        help="Weight decay to use.")
    parser.add_argument("--num_train_epochs",
                        type=list_of_strings,
                        default=None,
                        help="Total number of training epochs to perform.")
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help=
        "Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="cosine",
        help="The scheduler type to use.",
        choices=[
            "linear", "cosine", "cosine_with_restarts", "polynomial",
            "constant", "constant_with_warmup"
        ],
    )
    parser.add_argument(
        "--num_warmup_steps",
        type=int,
        default=0,
        help="Number of steps for the warmup in the lr scheduler.")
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
    parser.add_argument('--gradient_checkpointing',
                        action='store_true',
                        help='Enable HF gradient checkpointing for model.')
    # store_true 表示如果命令行中有这个参数，则 args.disable_dropout 为 True, 否则默认为 False
    parser.add_argument('--disable_dropout',
                        action='store_true',
                        help='Disable the dropout of the model.')
    # deepspeed features
    parser.add_argument('--offload',
                        action='store_true',
                        help='Enable ZeRO Offload techniques.')
    parser.add_argument(
        '--zero_stage',
        type=int,
        default=0,
        help='ZeRO optimization stage for Actor model (and clones).')
    
    ## Tensorboard logging
    parser.add_argument('--enable_tensorboard',
                        action='store_true',
                        help='Enable tensorboard logging')
    parser.add_argument('--tensorboard_path',
                        type=str,
                        default="step1_tensorboard")
    ## Print loss
    parser.add_argument('--print_loss',
                        action='store_true',
                        help='Prints loss at each step.')
    # added by wangxiao
    parser.add_argument('--past_task_ratio',
                default=None,
                help='Replay ratio used for past task')
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()


    return args


def main():
    args = parse_args()

    if args.local_rank == -1:
        device = torch.device("cuda")
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        # torch.distributed.init_process_group(backend='nccl')
        deepspeed.init_distributed()

    args.global_rank = torch.distributed.get_rank()

    ds_config = get_train_ds_config(offload=args.offload,
                                    stage=args.zero_stage,
                                    enable_tensorboard=args.enable_tensorboard,
                                    tb_path=args.tensorboard_path,
                                    tb_name="v2_sft")
    # set batch size
    ds_config[
        'train_micro_batch_size_per_gpu'] = args.per_device_train_batch_size
    ds_config[
        'train_batch_size'] = args.per_device_train_batch_size * torch.distributed.get_world_size(
        ) * args.gradient_accumulation_steps

    # If passed along, set the training seed now.
    set_random_seed(args.seed)
    # Barrier to make sure all process are ready to train
    torch.distributed.barrier()

    tokenizer = load_hf_tokenizer(args.model_name_or_path, fast_tokenizer=True)
    # default the LLM is decoder only model, so padding side is left
    assert tokenizer.padding_side == 'left'
    assert tokenizer.truncation_side == "left"

    model = create_hf_model(AutoModelForCausalLM,
                            args.model_name_or_path,
                            tokenizer,
                            ds_config=ds_config,
                            disable_dropout=args.disable_dropout
                            )
    
    ##### FLOPS #####
    meter = FlopsMeter(model,
                    profile_step=0,      # micro‑batch number to profile
                    print_profile=True,  # set False for one‑line summary only
                    global_rank=args.global_rank)    
    ##### FLOPS #####
    
    train_task_list = {}
    eval_task_list = {}
    test_task_list = {}
    
    replay_dataset_list={}

    def get_dataset(dataset):
        dataset_path = os.path.join(args.data_path,dataset)
        # Prepare the data
        if dataset==args.replay_dataset_name:
            sample_ratio=None
        else:
            sample_ratio=eval(args.past_task_ratio)
        replay_dataset, _, _ = create_prompt_dataset(
            args.local_rank,
            dataset_path,
            args.data_output_path,
            args.seed,
            sample_ratio=sample_ratio
        )
        train_dataset, eval_dataset, test_dataset = create_prompt_dataset(
            args.local_rank,
            dataset_path,
            args.data_output_path,
            args.seed,
        )
        
        # DataLoaders creation:
        if args.local_rank == -1:
            train_sampler = RandomSampler(train_dataset)
            eval_sampler = SequentialSampler(eval_dataset)
            test_sampler = SequentialSampler(test_dataset)
            

        else:
            train_sampler = DistributedSampler(train_dataset)
            eval_sampler = DistributedSampler(eval_dataset)
            test_sampler = DistributedSampler(test_dataset)


        data_collator  = DataCollator(
            tokenizer,
            padding="longest",
            max_prompt_len=args.max_prompt_len,
            max_ans_len=args.max_ans_len,
            pad_to_multiple_of=8,
            inference=False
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
                

        train_dataloader = DataLoader(train_dataset,
                                    collate_fn=data_collator,
                                    sampler=train_sampler,
                                    batch_size=args.per_device_train_batch_size)

        eval_dataloader = DataLoader(eval_dataset,
                                    collate_fn=data_collator,
                                    sampler=eval_sampler,
                                    batch_size=args.per_device_eval_batch_size)
        test_dataloader = DataLoader(test_dataset,
                            collate_fn=inf_data_collator,
                            sampler=test_sampler,
                            batch_size=args.per_device_eval_batch_size)
        return train_dataloader, replay_dataset, eval_dataloader, test_dataloader
    
    replay_dataloader,replay_dataset,_,_ = get_dataset(args.replay_dataset_name)
    replay_dataset_list[args.replay_dataset_name] = replay_dataset

    if args.dataset_name[0] == "all":
        Datasets = AllDatasetName
    else:
        Datasets = args.dataset_name
    for dataset in Datasets:
        train_dataloader, replay_dataset, eval_dataloader, test_dataloader = get_dataset(dataset)
 
        train_task_list[dataset] = train_dataloader
        eval_task_list[dataset] = eval_dataloader
        test_task_list[dataset] = test_dataloader
        replay_dataset_list[dataset] = replay_dataset

    def get_optimizer(model):
        # Split weights in two groups, one with weight decay and the other not.
        optimizer_grouped_parameters = get_optimizer_grouped_parameters(
            model, args.weight_decay)

        AdamOptimizer = DeepSpeedCPUAdam if args.offload else FusedAdam
        optimizer = AdamOptimizer(optimizer_grouped_parameters,
                                lr=args.learning_rate,
                                betas=(0.9, 0.95))
        
        total_train_dataloader_len = sum(len(train_task_list[task]) for task in list(train_task_list.keys()))
        num_update_steps_per_epoch = math.ceil(
            total_train_dataloader_len / args.gradient_accumulation_steps)
        lr_scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps
        )
        
        return optimizer, lr_scheduler
                    
    optimizer, lr_scheduler = get_optimizer(model)
    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=args,
        config=ds_config,
        lr_scheduler=lr_scheduler,
        dist_init_required=True)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Train!
    print_rank_0("***** Running training *****", args.global_rank)
    # print_rank_0(
    #     f"***** Evaluating perplexity, Epoch {0}/{args.num_train_epochs} *****",
    #     args.global_rank)
    # perplexity = evaluation(model, eval_dataloader)
    # print_rank_0(f"ppl: {perplexity}", args.global_rank)

    # Initialize the global progress bar

    # ==============================================================
    # train_one_task:  current task + replay data in one DataLoader
    # ==============================================================

    def train_one_task(task_name: str, i_task: int, epochs: int):
        device = torch.device("cuda", args.local_rank if args.local_rank != -1 else 0)
        swa_model, swa_sched = None, None
        swa_start = int(0.25 * epochs)

        # 1️⃣  — prepare current + replay datasets
        current_ds = train_task_list[task_name].dataset
        replay_sets = [replay_dataset_list[Datasets[j]] for j in range(i_task)]
        replay_sets.append(replay_dataset_list[args.replay_dataset_name])
        mixed_ds = ConcatDataset([current_ds] + replay_sets)

        # 2️⃣  — sampler & loader
        if args.local_rank == -1:
            sampler = RandomSampler(mixed_ds)
        else:
            sampler = DistributedSampler(mixed_ds)

        data_collator = DataCollator(
            tokenizer,
            padding="longest",
            max_prompt_len=args.max_prompt_len,
            max_ans_len=args.max_ans_len,
            pad_to_multiple_of=8,
            inference=False,
        )

        train_loader = DataLoader(
            mixed_ds,
            sampler=sampler,
            collate_fn=data_collator,
            batch_size=args.per_device_train_batch_size,
        )

        # 3️⃣  — keep snapshot before any BiC
        prev_state = {n: p.detach().clone().cpu() for n, p in model.named_parameters()}

        # 4️⃣  — fine-tune loop (current + replay)
        total_steps = epochs * len(train_loader)
        pbar = tqdm(total=total_steps, disable=(args.global_rank != 0))
        for epoch in range(epochs):
            print_rank_0(f"[{task_name}] Epoch {epoch+1}/{epochs}", args.global_rank)
            model.train()
            for step, batch in enumerate(train_loader):
                del batch["sources"]
                batch = to_device(batch, device)
                if epoch == 0 and step == 0:
                    meter(step, "before")
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
                if epoch == 0 and step == 0:
                    meter(step, "after")
                model.backward(loss)
                model.step()
                if args.global_rank == 0:
                    pbar.update(1)
                    pbar.set_description(f"T{i_task} E{epoch+1} L={loss.item():.4f}", refresh=False)

            # 5️⃣  — optional moment-trim & SWA (unchanged from yours)
            if i_task > 0 and epoch >= swa_start:
                if swa_model is None:
                    pre_swa_trim(model.module if hasattr(model, "module") else model,
                                prev_state, train_loader, device, keep=20)
                    swa_model, swa_sched = make_swa(model, swa_lr=args.learning_rate)
                else:
                    base = model.module if hasattr(model, "module") else model
                    swa_model.update_parameters(base)
                    swa_sched.step()

        if i_task > 0:
            print_rank_0("⤷ swapping in SWA weights", args.global_rank)
            base = model.module if hasattr(model, "module") else model
            for swa_p, base_p in zip(swa_model.parameters(), base.parameters()):
                base_p.data.copy_(swa_p.data)

        # 6️⃣  — BiC calibration **inside** this function
        # freeze all weights
        for p in model.parameters():
            p.requires_grad = False

        # build a tiny “memory” of M=20 exemplars per past task + anchor
        M = 20
        mem_dict = {}
        for past_i in range(i_task):
            name = Datasets[past_i]
            ds = replay_dataset_list[name]
            mem_dict[name] = [{"idx": i} for i in range(min(len(ds), M))]
        # anchor replay set
        anchor_ds = replay_dataset_list[args.replay_dataset_name]
        mem_dict[args.replay_dataset_name] = [{"idx": i} for i in range(min(len(anchor_ds), M))]

        class SimpleMemory:
            def __init__(self, d): self.memory = d
        local_memory = SimpleMemory(mem_dict)

        # build BiC validation loader
        bic_loader = build_bic_lm_val_loader(
            local_memory,
            current_ds,
            tokenizer,
            args,
            M=M
        )

        # learn α, β
        alpha = torch.nn.Parameter(torch.ones(1, device=device))
        beta = torch.nn.Parameter(torch.zeros(1, device=device))
        opt_b = torch.optim.Adam([alpha, beta], lr=1e-2)

        model.eval()
        for _ in range(5):
            for batch in bic_loader:
                batch = to_device(batch, device)
                with torch.no_grad():
                    raw_logits = model(**batch, use_cache=False).logits
                cal_logits = alpha * raw_logits + beta
                labels = batch["labels"][:, 1:].reshape(-1)
                loss_bic = F.cross_entropy(
                    cal_logits.view(-1, cal_logits.size(-1)),
                    labels,
                    ignore_index=-100
                )
                opt_b.zero_grad()
                loss_bic.backward()
                opt_b.step()

        # monkey-patch model.forward
        orig_forward = model.forward
        def biased_forward(*args_, **kwargs_):
            out = orig_forward(*args_, **kwargs_)
            out.logits = alpha * out.logits + beta
            return out
        model.forward = biased_forward

        # done!  next time you call model(...) it uses the calibrated α,β


    def build_bic_lm_val_loader(memory, train_dataset, tokenizer, args, M=20):
        """
        Build a tiny val‐loader mixing M exemplars from each old task
        (from memory) with M examples from the current train_dataset.
        """
        idxs = []
        # 1) old‐task exemplars
        for c, exemplars in memory.memory.items():
            idxs += [ex["idx"] for ex in exemplars[:M]]
        # 2) new‐task examples (first M of train_dataset)
        idxs += list(range(M))
        sampler = RandomSampler(idxs)
        val_set = Subset(train_dataset, idxs)
        collator = DataCollator(
            tokenizer,
            padding="longest",
            max_prompt_len=args.max_prompt_len,
            max_ans_len=args.max_ans_len,
            pad_to_multiple_of=8,
            inference=False,
        )
        return DataLoader(
            val_set,
            sampler=sampler,
            collate_fn=collator,
            batch_size=args.per_device_eval_batch_size,
        )






    def save_model(round):
        if args.output_dir is not None:
            print_rank_0('saving model ...', args.global_rank)

        if args.global_rank == 0:
            save_hf_format(model, tokenizer, args, sub_folder=str(round))

        if args.zero_stage == 3:
            # For zero stage 3, each gpu only has a part of the model, so we need a special save function
            save_zero_three_model(model,
                                  args.global_rank,
                                  args.output_dir,
                                  zero_stage=args.zero_stage)
        print_rank_0('Sucessful saving model after round {}'.format(round), args.global_rank)


    for i_task, task in enumerate(train_task_list):
        train_one_task(task, i_task, int(args.num_train_epochs[i_task]) + 1)
        save_model(i_task)

        
class FlopsMeter:
    """
    One‑shot FLOPs/MACs/params profiler.
    Call `meter(step, when)` inside the train loop:

        meter(step, "before")   # right before the forward pass
        meter(step, "after")    # right after the forward pass

    After it profiles once it disables itself, so overhead is negligible.
    """
    def __init__(self, model,
                 profile_step: int = 0,
                 print_profile: bool = False,
                 global_rank: int = 0):
        self.profiler       = FlopsProfiler(model)
        self.profile_step   = profile_step
        self.print_profile  = print_profile
        self.global_rank    = global_rank
        self._done          = False       # ensures a single run
        self._running       = False       # internal flag

    def __call__(self, step: int, when: str):
        """`when` ∈ {"before", "after"}."""
        if self._done or self.global_rank != 0:
            return                                                # nothing to do

        if when == "before" and step == self.profile_step:
            self.profiler.start_profile()
            self._running = True

        elif when == "after" and self._running:
            self.profiler.stop_profile()
            flops  = self.profiler.get_total_flops()
            macs   = self.profiler.get_total_macs()
            params = self.profiler.get_total_params()

            if self.print_profile:
                self.profiler.print_model_profile(profile_step=self.profile_step)

            self.profiler.end_profile()          # remove hooks
            print_rank_0(
                f"[FLOPs] params {params/1e6:.1f} M | "
                f"MACs/step {macs/1e12:.3f} T | "
                f"FLOPs/step {flops/1e12:.3f} T",
                self.global_rank
            )
            self._done = True
            self._running = False







if __name__ == "__main__":
    main()
