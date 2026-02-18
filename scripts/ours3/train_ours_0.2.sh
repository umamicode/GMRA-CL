#!bin/bash

port=$(shuf -i25000-30000 -n1)
deepspeed --include=localhost:0,1 --master_port $port training/ours_v3.py  \
    --data_path ./data/TRACE-Benchmark/LLM-CL-Benchmark_500 \
    --dataset_name C-STANCE,FOMC,MeetingBank,Py150,ScienceQA,NumGLUE-cm,NumGLUE-ds,20Minuten \
    --replay_dataset_name Lima \
    --model_name_or_path ./models/Llama-3.2-1B-Instruct \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 16 \
    --max_prompt_len 1024 \
    --max_ans_len 512 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --num_train_epochs 5,3,7,5,3,5,5,7 \
    --gradient_accumulation_steps 16 \
    --lr_scheduler_type cosine \
    --num_warmup_steps 0 \
    --seed 1234 \
    --zero_stage 2 \
    --deepspeed \
    --print_loss \
    --past_task_ratio 0.2 \
    --output_dir ./outputs/ours_v3_0.2 > ./outputs/ours_v3_0.2/train_0.2.log
    #--include=localhost:0 