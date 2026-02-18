import torch
from transformers import pipeline


#huggingface-cli download --local-dir Llama-3.2-1B-Instruct meta-llama/Llama-3.2-1B-Instruct  --exclude "original/*"
#huggingface-cli download --local-dir Llama-3.2-3B-Instruct meta-llama/Llama-3.2-3B-Instruct  --exclude "original/*"


model_id = "meta-llama/Llama-3.2-3B-Instruct"

pipe = pipeline(
    "text-generation", 
    model=model_id, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

print(pipe("The key to life is"))

