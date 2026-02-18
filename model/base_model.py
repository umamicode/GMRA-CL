import jax
import jax.numpy as jnp
from utils.utils import print_rank_0, to_device, save_hf_format, set_random_seed, get_all_reduce_mean, get_optimizer_grouped_parameters, save_zero_three_model, load_hf_tokenizer
from utils.data.data_utils import create_prompt_dataset
from utils.data.data_collator import DataCollator
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm
import optax
import json
import os
import time
from evaluations import eval_ScienceQA, eval_MeetingBank, eval_PapyrusF, eval_CStance, eval_Py150, eval_FOMC, eval_NumGLUE_cm, eval_NumGLUE_ds # to be continued
from transformers import GenerationConfig
generation_config = GenerationConfig(
    temperature=0.1,
    do_sample=True,
    num_return_sequences=1
)


class CL_Base_Model:
    def __init__(self,
                 model,
                 params,
                 tokenizer,
                 optimizer,
                 train_task_list,
                 eval_task_list,
                 test_task_list,
                 args):
        self.model = model
        self.params = params
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.opt_state = None
        self.train_task_list = train_task_list
        self.eval_task_list = eval_task_list
        self.test_task_list = test_task_list
        self.args = args
        self.rng = jax.random.PRNGKey(args.seed if hasattr(args, 'seed') else 42)
        
        
    def perplexity_evaluation(self, eval_dataloader, device=None):
        # 验证集上测困惑度
        losses = 0
        for step, batch in enumerate(eval_dataloader):
            del batch['sources']
            batch = to_device(batch, device)
            
            # JAX model forward
            input_ids = batch['input_ids']
            attention_mask = batch.get('attention_mask', None)
            labels = batch.get('labels', None)
            
            # Apply model
            logits = self.model.apply(
                {'params': self.params},
                input_ids,
                attention_mask=attention_mask,
                train=False,
                rngs={'dropout': self.rng}
            )
            
            # Compute loss
            if labels is not None:
                loss_fn = optax.softmax_cross_entropy_with_integer_labels
                loss = loss_fn(logits, labels).mean()
                losses += float(loss)
        
        losses = losses / (step + 1)
        try:
            perplexity = float(jnp.exp(losses))
        except OverflowError:
            perplexity = float("inf")
        try:
            perplexity = get_all_reduce_mean(jnp.array(perplexity))
            perplexity = float(perplexity) if hasattr(perplexity, 'item') else float(perplexity)
        except:
            pass
        return perplexity


    def train_one_task(self, task, i_task, epochs):
        # 在单独某个任务上训练
        device = None  # JAX handles device placement automatically
        
        #### TRAIN ####
        train_dataloader = self.train_task_list[task]
        eval_dataloader = self.eval_task_list[task]
        total_steps = epochs * len(train_dataloader)
        global_rank = getattr(self.args, 'global_rank', 0)
        progress_bar = tqdm(total=total_steps, leave=True, disable=(global_rank != 0))
        
        # Initialize optimizer state if not already done
        if self.opt_state is None:
            self.opt_state = self.optimizer.init(self.params)
        
        for epoch in range(epochs):
            print_rank_0(
                f"Beginning of Epoch {epoch+1}/{epochs}, Total Micro Batches {len(train_dataloader)}",
                global_rank)

            for step, batch in enumerate(train_dataloader):
                del batch['sources']
                batch = to_device(batch, device)
                
                input_ids = batch['input_ids']
                attention_mask = batch.get('attention_mask', None)
                labels = batch.get('labels', None)
                
                # JAX training step
                def loss_fn(params):
                    logits = self.model.apply(
                        {'params': params},
                        input_ids,
                        attention_mask=attention_mask,
                        train=True,
                        rngs={'dropout': self.rng}
                    )
                    if labels is not None:
                        loss_fn_inner = optax.softmax_cross_entropy_with_integer_labels
                        loss = loss_fn_inner(logits, labels).mean()
                        return loss
                    return 0.0
                
                # Compute gradients
                grad_fn = jax.value_and_grad(loss_fn)
                loss, grads = grad_fn(self.params)
                
                # Update parameters
                updates, self.opt_state = self.optimizer.update(grads, self.opt_state, self.params)
                self.params = optax.apply_updates(self.params, updates)
                
                # Update progress bar
                if global_rank == 0:
                    progress_bar.update(1)
                    description = f"Epoch {epoch+1}, Step {step}, Loss: {float(loss):.4f}"
                    progress_bar.set_description(description, refresh=False)
                
                # Update RNG for next step
                self.rng = jax.random.split(self.rng)[0]


            # Evaluate perplexity on the validation set.
            # print_rank_0(
            #     f"***** Evaluating perplexity, Epoch {epoch+1}/{epochs} *****",
            #     self.args.global_rank)
            # perplexity = self.perplexity_evaluation(eval_dataloader, device)
            # print_rank_0(f"ppl: {perplexity}", self.args.global_rank)
            # self.model.tput_timer.update_epoch_count()
    
    
    def train_continual(self):
        for i_task, task in enumerate(self.train_task_list):
            self.train_one_task(task, i_task, int(self.args.num_train_epochs[i_task]))
            self.save_model(i_task)

    
    def save_model(self, round):
        if self.args.output_dir is not None:
            global_rank = getattr(self.args, 'global_rank', 0)
            print_rank_0('saving model to ' + self.args.output_dir + "/" + str(round) + '...', global_rank)

        global_rank = getattr(self.args, 'global_rank', 0)
        if global_rank == 0:
            # Save model with params
            model_with_params = type('ModelWithParams', (), {
                'params': self.params,
                'config': self.model.config if hasattr(self.model, 'config') else None
            })()
            save_hf_format(model_with_params, self.tokenizer, self.args, sub_folder=str(round))

        zero_stage = getattr(self.args, 'zero_stage', 0)
        if zero_stage == 3:
            # JAX doesn't have ZeRO stage 3, but we can still save
            save_zero_three_model(
                type('ModelWithParams', (), {'params': self.params})(),
                global_rank,
                self.args.output_dir,
                zero_stage=zero_stage,
                sub_folder=str(round)
            )
        print_rank_0('Sucessful saving model after round {}'.format(round), global_rank)
        
