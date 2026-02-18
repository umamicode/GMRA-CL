from model.base_model import CL_Base_Model
import os
import time
from utils.utils import print_rank_0
from flax import serialization


class lora(CL_Base_Model):
    def __init__(self,
                 model, params, tokenizer, optimizer, train_task_list, eval_task_list, test_task_list, args,
                 ):
        super().__init__(model, params, tokenizer, optimizer, train_task_list, eval_task_list, test_task_list, args)

    
    def save_model(self, i_task):
        if self.args.output_dir is not None:
            global_rank = getattr(self.args, 'global_rank', 0)
            print_rank_0('saving the final model ...', global_rank)

        global_rank = getattr(self.args, 'global_rank', 0)
        if global_rank == 0:
            peft_model_id = os.path.join(self.args.output_dir, str(i_task))
            if not os.path.exists(peft_model_id):
                os.makedirs(peft_model_id)
            
            # Save Flax model params
            model_file = os.path.join(peft_model_id, "flax_model.msgpack")
            with open(model_file, 'wb') as f:
                f.write(serialization.to_bytes(self.params))
            
            # Save config if available
            if hasattr(self.model, 'config'):
                config_file = os.path.join(peft_model_id, "config.json")
                self.model.config.to_json_file(config_file)
            
            self.tokenizer.save_pretrained(peft_model_id)
            print_rank_0(f'Sucessfully saving the final model to {peft_model_id}', global_rank)
            
