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
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, ConcatDataset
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
    def train_one_task(task, i_task, epochs):
        #prev_state = {n: p.detach().clone().cpu() for n, p in model.named_parameters()}
        prev_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        swa_model, swa_sched= None, None
        swa_start = int(0.25 * epochs)
        #### TRAIN ####
        train_dataloader = train_task_list[task]
        eval_dataloader = eval_task_list[task]
        total_steps = epochs * len(train_dataloader)
        progress_bar = tqdm(total=total_steps, leave=True, disable=(args.global_rank != 0))
        for epoch in range(epochs):
            print_rank_0(
                f"Beginning of Epoch {epoch+1}/{epochs}, Total Micro Batches {len(train_dataloader)}",
                args.global_rank)
            model.train()

            for step, batch in enumerate(train_dataloader):
                del batch['sources']
                batch = to_device(batch, device)
                if epoch == 0 and step ==0: ##FLOP
                    meter(step, "before") ##FLOP
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
                # Update the description to include current step and loss, if needed
                if args.global_rank == 0:
                    # Update the progress bar
                    progress_bar.update(1)
                    description = f"Epoch {epoch+1}, Step {step}, Loss: {loss.item():.4f}"
                    progress_bar.set_description(description, refresh=False)

                if epoch == 0 and step ==0: ##FLOP
                    meter(step, "after")
                model.backward(loss)
                # Correct gradient accumulation steps are handled withing the deepspeed engine's backward call.
                model.step()
                if epoch >= swa_start:
                    if swa_model is None:
                        pre_swa_trim(model.module if hasattr(model, "module") else model, prev_state, train_dataloader, device, keep=20)
                        del prev_state
                        torch.cuda.empty_cache()
                        swa_model, swa_sched = make_swa(model, swa_lr=args.learning_rate*2)
                    else:
                        if step % 20 == 0:
                            base = model.module if hasattr(model,"module") else model
                            swa_model.update_parameters(base)
        #------------Ours------------
        if swa_model is not None:
            base = model.module if hasattr(model, "module") else model
            print_rank_0("⤷ swapping in SWA weights", args.global_rank)
            for swa_p, base_p in zip(swa_model.parameters(), base.parameters()):
                base_p.data.copy_(swa_p.data)
        else:
            print_rank_0("[WARNING] SWA was never initialized, skipping swap", args.global_rank)
        
        del swa_model, swa_sched

        # 2) Clear out the CPU‐side moment‐score state
        _compute_moment_score.__dict__["state"].clear()

        # 3) Empty PyTorch's CUDA cache to defragment
        torch.cuda.empty_cache()


    def replay(i_task, epochs):
        #swa_model, swa_sched = make_swa(model, swa_lr=args.learning_rate*2)
        replay_datasets = [replay_dataset_list[Datasets[i]] for i in range(i_task)]
        replay_datasets.append(replay_dataset_list[args.replay_dataset_name])
        replay_datasets = ConcatDataset(replay_datasets)
        replay_sampler = RandomSampler(replay_datasets)
        
        data_collator  = DataCollator(
            tokenizer,
            padding="longest",
            max_prompt_len=args.max_prompt_len,
            max_ans_len=args.max_ans_len,
            pad_to_multiple_of=8,
            inference=False
        )
        replay_dataloader = DataLoader(replay_datasets,
                                    collate_fn=data_collator,
                                    sampler=replay_sampler,
                                    batch_size=args.per_device_train_batch_size)
        if args.local_rank == -1:
            device = torch.device("cuda")
        else:
            torch.cuda.set_device(args.local_rank)
            device = torch.device("cuda", args.local_rank)
        
        #### TRAIN ####
        print("Replaying....................................")

        total_steps = epochs * len(replay_dataloader)
        progress_bar = tqdm(total=total_steps, leave=True, disable=(args.global_rank != 0))
        for epoch in range(epochs):
            print_rank_0(
                f"Beginning of Epoch {epoch+1}/{epochs}, Total Micro Batches {len(train_dataloader)}",
                args.global_rank)
            model.train()

            for step, batch in enumerate(replay_dataloader):
                del batch['sources']
                batch = to_device(batch, device)
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
                # Update the description to include current step and loss, if needed
                if args.global_rank == 0:
                    # Update the progress bar
                    progress_bar.update(1)
                    description = f"Epoch {epoch+1}, Step {step}, Loss: {loss.item():.4f}"
                    progress_bar.set_description(description, refresh=False)

                model.backward(loss)
                # Correct gradient accumulation steps are handled withing the deepspeed engine's backward call.
                model.step()
                #if step % 20 == 0:
                #    base = model.module if hasattr(model,"module") else model
                #    swa_model.update_parameters(base)
                #    #swa_sched.step()

        #------------Ours------------
        #print_rank_0("⤷ swapping in SWA weights", args.global_rank)
        #for swa_p, base_p in zip(swa_model.parameters(), base.parameters()):
        #    base_p.data.copy_(swa_p.data)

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
        train_one_task(task, i_task, int(args.num_train_epochs[i_task]))
        replay(i_task, 1)
        save_model(i_task)
        # CL_Trainer.save_model()
        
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

#OURS
'''
def _compute_moment_score(model, x,
                          beta1=0.9, beta2=0.999, eps=1e-8):
    """First×second‑moment proxy   score = |m̂| · v̂."""
    params = [p for p in model.parameters() if p.requires_grad]
    #loss   = F.cross_entropy(model(**x).logits, y)
    #grads  = torch.autograd.grad(loss, params)
    # HF Causal‑LMs compute the token‑level CE internally when
    # a `labels` tensor is in the batch, so just call the model.
    loss   = model(**x, use_cache=False).loss
    grads  = torch.autograd.grad(
        loss, params, retain_graph=False, create_graph=False,
        allow_unused=True)

    flat_scores, state = [], _compute_moment_score.__dict__.setdefault("state", {})
    for p, g in zip(params, grads):
        if g is None:
            g = torch.zeros_like(p)

        sid = id(p)
        m, v, t = state.get(sid, (torch.zeros_like(p), torch.zeros_like(p), 0))
        t += 1
        m.mul_(beta1).add_(g.abs(), alpha=1 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        state[sid] = (m, v, t)

        flat_scores.append((m_hat.abs() * v_hat).flatten())
    return torch.cat(flat_scores)
'''
def _compute_moment_score(model, x,
                          beta1=0.9, beta2=0.999, eps=1e-8):
    """First×second-moment proxy score = |m̂| · v̂."""
    params = [p for p in model.parameters() if p.requires_grad]
    loss   = model(**x, use_cache=False).loss
    grads  = torch.autograd.grad(
        loss, params,
        retain_graph=False, create_graph=False,
        allow_unused=True
    )

    flat_scores = []
    # persistent dict, but now holds CPU tensors only
    state = _compute_moment_score.__dict__.setdefault("state", {})

    for p, g in zip(params, grads):
        sid = id(p)

        # initialize on CPU exactly once
        if sid not in state:
            # store CPU-resident buffers
            state[sid] = (
                torch.zeros_like(p, device="cpu"),
                torch.zeros_like(p, device="cpu"),
                0
            )
        m_cpu, v_cpu, t = state[sid]
        t += 1

        # bring grad to CPU for the update
        if g is None:
            g_cpu = torch.zeros_like(p, device="cpu")
        else:
            g_cpu = g.detach().cpu()

        # update the EMA buffers on CPU
        m_cpu.mul_(beta1).add_(g_cpu.abs(), alpha=(1 - beta1))
        v_cpu.mul_(beta2).addcmul_(g_cpu, g_cpu, value=(1 - beta2))

        # bias-correct
        m_hat = m_cpu / (1 - beta1 ** t)
        v_hat = v_cpu / (1 - beta2 ** t)

        # save back
        state[sid] = (m_cpu, v_cpu, t)

        # compute score on CPU then move just the flattened scores to GPU
        score_cpu = (m_hat.abs() * v_hat).flatten()
        flat_scores.append(score_cpu.to(p.device))

    # once you’ve used these scores (e.g. inside pre_swa_trim), you can clear:
    # _compute_moment_score.__dict__["state"].clear()

    return torch.cat(flat_scores)

# .....................................................................
def pre_swa_trim(model, prev_state, train_loader, device, keep=20):
    """Mix unimportant weights with their *previous‑task* value."""
    if prev_state is None:
        return                                             # first task

    # ---- single mini‑batch for scoring (same as original impl) ----
    batch = next(iter(train_loader))
    del batch['sources']
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    scores = _compute_moment_score(model, batch)

    # ---- overwrite low‑importance weights ----
    offset, k_frac = 0, keep / 100.0
    with torch.no_grad():
        for name, p in model.named_parameters():
            old = prev_state.get(name)
            n   = p.numel()
            if old is None or old.numel() != n:
                offset += n
                continue

            thresh = scores[offset:offset + n].topk(max(int(n * k_frac), 1)).values.min()
            mask   = scores[offset:offset + n].view_as(p) >= thresh
            offset += n

            old = old.to(p.device, dtype=p.dtype)
            p[~mask].mul_(0.5).add_(old[~mask], alpha=0.5)

def make_swa(ds_engine, swa_lr):
    base_opt = ds_engine.optimizer            # DeepSpeedZeroOptimizer
    if hasattr(base_opt, "optimizer"):        # ← the real Adam/FusedAdam
        base_opt = base_opt.optimizer

    swa_model = AveragedModel(ds_engine.module, device=torch.cuda.current_device())
    #swa_sched = SWALR(base_opt, anneal_epochs=5, swa_lr=swa_lr, anneal_strategy="cos")
    swa_sched = SWALR(base_opt, anneal_epochs=100, swa_lr=swa_lr, anneal_strategy="cos")
    return swa_model, swa_sched

if __name__ == "__main__":
    main()
