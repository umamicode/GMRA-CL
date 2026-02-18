import jax
import jax.numpy as jnp
from tqdm.auto import tqdm
import optax
from model.base_model import CL_Base_Model
from utils.utils import to_device


def count_parameter(params):
    # JAX: Count parameters in params dict
    total = 0
    from flax.core import freeze, unfreeze
    if isinstance(params, dict):
        params_unfrozen = unfreeze(params) if isinstance(params, freeze) else params
        for value in params_unfrozen.values():
            if isinstance(value, dict):
                total += count_parameter(value)
            else:
                total += value.size
    return total

def orthonormalize(vectors, normalize=True, start_idx=0):
    # JAX version
    assert (vectors.shape[1] <= vectors.shape[0]), 'number of vectors must be smaller or equal to the dimension'
    
    if normalize:
        vectors = vectors.at[:, 0].set(vectors[:, 0] / jnp.linalg.norm(vectors[:, 0], ord=2))
    else:
        vectors = vectors.at[:, 0].set(vectors[:, 0])

    if start_idx == 0:
        start_idx = 1
    for i in tqdm(range(start_idx, vectors.shape[1]), desc="orthonormalizing ..."):
        vector = vectors[:, i]
        V = vectors[:, :i]
        PV_vector = jnp.dot(V, jnp.dot(V.T, vector))
        if normalize:
            norm = jnp.linalg.norm(vector - PV_vector, ord=2)
            vectors = vectors.at[:, i].set((vector - PV_vector) / norm)
        else:
            vectors = vectors.at[:, i].set((vector - PV_vector))

    return vectors

class OGD(CL_Base_Model):
    
    def __init__(self, model, params, tokenizer, optimizer, train_task_list, eval_task_list, test_task_list, args, max_memories=150):
        super().__init__(model, params, tokenizer, optimizer, train_task_list, eval_task_list, test_task_list, args)
        
        # JAX: Extract grad dimensions from params
        self.grad_dims = []
        from flax.core import freeze, unfreeze
        
        def count_lora_params(params_dict, prefix=""):
            for key, value in params_dict.items():
                full_key = f"{prefix}.{key}" if prefix else key
                if "lora" in full_key.lower():
                    if isinstance(value, dict):
                        count_lora_params(value, full_key)
                    else:
                        self.grad_dims.append(value.size)
                elif isinstance(value, dict):
                    count_lora_params(value, full_key)
        
        if isinstance(self.params, dict):
            params_unfrozen = unfreeze(self.params) if isinstance(self.params, freeze) else self.params
            count_lora_params(params_unfrozen)
        
        self.cnt = len(self.grad_dims)
        self.max_memories = max_memories  # max memory for one task
        
        n_params = sum(self.grad_dims)
        self.cur_grads = jnp.zeros(n_params, dtype=jnp.bfloat16)  # 存储每个任务的梯度
        self.ogd_basis = jnp.empty((n_params, 0), dtype=jnp.bfloat16)

    
    def project_vec(self, gradient):
        # JAX version
        raw_shape = gradient.shape
        beg = sum(self.grad_dims[:self.cnt-1])
        end = sum(self.grad_dims[:self.cnt])
        self.cnt -= 1
        proj_basis = self.ogd_basis[beg:end, :]
        
        if proj_basis.shape[1] > 0 and self.i_task != 0:  # param x basis_size
            gradient_flat = gradient.flatten()
            PV_vector = jnp.dot(proj_basis, jnp.dot(proj_basis.T, gradient_flat))
            gradient_flat = gradient_flat - PV_vector
            return gradient_flat.reshape(raw_shape)
        else:
            return gradient
        
    def store_grads(self, grads_dict, grad_dims):
        # JAX: Store gradients from grads dict
        # This method is kept for compatibility but may not be used in JAX version
        pass
    
        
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
            return loss
        
        return loss_fn
    
    
    def train_one_task(self,
                       task,
                       i_task,
                       epochs,
                       ):

        dataloader_train = self.train_task_list[task]
        self.i_task = i_task
        global_rank = getattr(self.args, 'global_rank', 0)

        self.new_basis = []
        
        # Initialize optimizer state if needed
        if self.opt_state is None:
            self.opt_state = self.optimizer.init(self.params)
        
        for epoch in range(epochs):
            total_steps = epochs * len(dataloader_train)
            progress_bar = tqdm(total=total_steps, leave=True, disable=(global_rank != 0))
            
            for step, batch in enumerate(tqdm(dataloader_train)):
                del batch['sources']
                batch = to_device(batch, None)  # JAX handles device
                
                # Compute loss and gradients
                loss_fn = self.train_step(self.params, batch, self.rng)
                grad_fn = jax.value_and_grad(loss_fn)
                loss, grads = grad_fn(self.params)
                
                # Project gradients
                from flax.core import freeze, unfreeze
                if isinstance(grads, dict):
                    grads_unfrozen = unfreeze(grads) if isinstance(grads, freeze) else grads
                    
                    def project_grads(grads_dict, prefix=""):
                        for key, value in grads_dict.items():
                            full_key = f"{prefix}.{key}" if prefix else key
                            if "lora" in full_key.lower():
                                if isinstance(value, dict):
                                    project_grads(value, full_key)
                                else:
                                    if value is not None:
                                        grads_dict[key] = self.project_vec(value)
                            elif isinstance(value, dict):
                                project_grads(value, full_key)
                    
                    project_grads(grads_unfrozen)
                    grads = freeze(grads_unfrozen) if isinstance(grads, freeze) else grads_unfrozen
                
                # Store gradients for basis
                cnt = 0
                def extract_lora_grads(grads_dict, prefix=""):
                    nonlocal cnt
                    for key, value in grads_dict.items():
                        full_key = f"{prefix}.{key}" if prefix else key
                        if "lora" in full_key.lower():
                            if isinstance(value, dict):
                                extract_lora_grads(value, full_key)
                            else:
                                if value is not None:
                                    beg = 0 if cnt == 0 else sum(self.grad_dims[:cnt])
                                    en = sum(self.grad_dims[:cnt + 1])
                                    grad_flat = jnp.nan_to_num(value.flatten(), nan=0.0)
                                    self.cur_grads = self.cur_grads.at[beg:en].set(grad_flat)
                                cnt += 1
                        elif isinstance(value, dict):
                            extract_lora_grads(value, full_key)
                
                if isinstance(grads, dict):
                    grads_unfrozen = unfreeze(grads) if isinstance(grads, freeze) else grads
                    extract_lora_grads(grads_unfrozen)
                
                if global_rank == 0:
                    progress_bar.update(1)
                    description = f"Epoch {epoch+1}, Step {step}, Loss: {float(loss):.4f}"
                    progress_bar.set_description(description, refresh=False)
                
                # Store basis on last epoch
                if epoch == (epochs - 1):
                    self.new_basis.append(self.cur_grads.copy())
                
                # Update parameters
                self.cnt = len(self.grad_dims)
                updates, self.opt_state = self.optimizer.update(grads, self.opt_state, self.params)
                self.params = optax.apply_updates(self.params, updates)
                self.rng = jax.random.split(self.rng)[0]
            
            # Orthonormalize
        if len(self.new_basis) > 0:
            new_basis_tensor = jnp.stack(self.new_basis).T
            self.ogd_basis = jnp.concatenate([self.ogd_basis, new_basis_tensor], axis=1)
            self.ogd_basis = orthonormalize(self.ogd_basis, normalize=True)

    
    def train_continual(self):
        # JAX doesn't use hooks - projection happens in train_one_task
        for i_task, task in enumerate(self.train_task_list):
            self.i_task = i_task
            self.train_one_task(task, i_task, int(self.args.num_train_epochs[i_task]))
            self.save_model(i_task)

            # for j_task, _task in enumerate(self.train_task_list):
            #     if j_task > i_task:
            #         break
            #     self.evaluate(i_task, j_task, _task)
