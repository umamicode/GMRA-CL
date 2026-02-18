from copy import deepcopy

import jax
import jax.numpy as jnp
from tqdm.auto import tqdm
import optax
from model.base_model import CL_Base_Model
from utils.utils import to_device



class EWC(CL_Base_Model):
    def __init__(self, model, params, tokenizer, optimizer, train_task_list, eval_task_list, test_task_list, args, lambda_ewc=400):
        super().__init__(model, params, tokenizer, optimizer, train_task_list, eval_task_list, test_task_list, args)
        self.lambda_ewc = lambda_ewc
        
        # JAX: params is already a dict structure
        self._previous_params = {}
        from flax.core import freeze, unfreeze
        
        # Store previous params (deep copy)
        if isinstance(self.params, dict):
            params_unfrozen = unfreeze(self.params) if isinstance(self.params, freeze) else self.params
            for key, value in params_unfrozen.items():
                self._previous_params[key] = jnp.array(value)  # Previous task parameters
        
        self.grads = {}  # 存储节点名称与节点的grad
        self.fisher = {}
        self.init_fisher()


    
    def init_fisher(self):
        # JAX: Initialize fisher information matrix
        from flax.core import freeze, unfreeze
        if isinstance(self.params, dict):
            params_unfrozen = unfreeze(self.params) if isinstance(self.params, freeze) else self.params
            for key, value in params_unfrozen.items():
                self.fisher[key] = jnp.zeros_like(value)  # 初始化零矩阵
            
    #计算每个参数的Fisher信息矩阵的值：每个样本输入模型，每个参数计算梯度的平方和，除以总的样本数量
    def _update_fisher(self):
        for key in self.grads.keys():
            if key in self.fisher:
                self.fisher[key] = self.fisher[key] + (self.grads[key] ** 2) / self.train_length
    
    #正则化，除以训练集长度
    def _regular_fisher(self):
        for key in self.fisher.keys():
            self.fisher[key] = self.fisher[key] / self.train_length

    
    def _update_previous_params(self):
        # JAX: Update previous params
        from flax.core import freeze, unfreeze
        if isinstance(self.params, dict):
            params_unfrozen = unfreeze(self.params) if isinstance(self.params, freeze) else self.params
            for key, value in params_unfrozen.items():
                self._previous_params[key] = jnp.array(value)  # Previous task parameters

    #计算惩罚loss
    def penalty(self):
        restrict_loss = 0.0
        precision_matrices = self.fisher
        from flax.core import freeze, unfreeze
        if isinstance(self.params, dict):
            params_unfrozen = unfreeze(self.params) if isinstance(self.params, freeze) else self.params
            for key, value in params_unfrozen.items():
                if key in precision_matrices and key in self._previous_params:
                    restrict_loss_params = precision_matrices[key] * (value - self._previous_params[key]) ** 2
                    restrict_loss += jnp.sum(restrict_loss_params)
        return restrict_loss
    
    def train_step(self, params, batch, rng):
        # JAX training step
        input_ids = batch['input_ids']
        attention_mask = batch.get('attention_mask', None)
        labels = batch['labels']
        
        def loss_fn(params):
            logits = self.model.apply(
                {'params': params},
                input_ids,
                attention_mask=attention_mask,
                train=True,
                rngs={'dropout': rng}
            )
            loss_fn_inner = optax.softmax_cross_entropy_with_integer_labels
            loss = loss_fn_inner(logits, labels).mean()
            
            if self.task_num != 0:
                restrict_loss = self.penalty()
                loss = loss + 0.5 * self.lambda_ewc * restrict_loss
            
            return loss
        
        return loss_fn
    
    def save_grad(self, grads, name):
        # JAX: Store gradients
        grad = jnp.nan_to_num(grads, nan=0.0)
        self.grads[name] = grad
        return grad
    
    def retain_grad(self):
        # JAX doesn't use hooks - gradients are computed explicitly
        # This is a placeholder - actual gradient storage happens in train_one_task
        pass
    
    
    def train_one_task(self,
                       task,
                       i_task,
                       epochs=40):

        print('task = ', task)
        self.task_num = i_task

        dataloader_train = self.train_task_list[task]
        self.train_length = len(dataloader_train)
        total_steps = epochs * len(dataloader_train)
        global_rank = getattr(self.args, 'global_rank', 0)
        progress_bar = tqdm(total=total_steps, leave=True, disable=(global_rank != 0))

        # Initialize optimizer state if needed
        if self.opt_state is None:
            self.opt_state = self.optimizer.init(self.params)

        for epoch in range(epochs):
            print(epoch)

            for step, batch in enumerate(tqdm(dataloader_train)):
                del batch['sources']
                batch = to_device(batch, None)  # JAX handles device
                
                # Compute loss and gradients
                loss_fn = self.train_step(self.params, batch, self.rng)
                grad_fn = jax.value_and_grad(loss_fn)
                loss, grads = grad_fn(self.params)
                
                # Store gradients for Fisher information
                from flax.core import freeze, unfreeze
                if isinstance(grads, dict):
                    grads_unfrozen = unfreeze(grads) if isinstance(grads, freeze) else grads
                    for key, value in grads_unfrozen.items():
                        if key in self.fisher:
                            self.grads[key] = value
                
                # Update parameters
                updates, self.opt_state = self.optimizer.update(grads, self.opt_state, self.params)
                self.params = optax.apply_updates(self.params, updates)
                
                if global_rank == 0:
                    progress_bar.update(1)
                    description = f"Epoch {epoch+1}, Step {step}, Loss: {float(loss):.4f}"
                    progress_bar.set_description(description, refresh=False)
                
                self._update_fisher()
                self.rng = jax.random.split(self.rng)[0]


    
    # Train model continually
    def train_continual(self):
        # JAX doesn't use hooks - gradients computed explicitly
        for i_task, task in enumerate(self.train_task_list):
            self.task_num = i_task
            self.train_one_task(task, i_task, int(self.args.num_train_epochs[i_task]))
            # self._regular_fisher()
            
            self._update_previous_params()
            self.save_model(i_task)
            
            


