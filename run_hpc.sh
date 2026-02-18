#!/bin/bash

#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=2
#SBATCH --time=23:00:00
#SBATCH --mem=60GB
#SBATCH --gres=gpu:2
#SBATCH --job-name=down
#SBATCH --output=down.out
#SBATCH --error=down.err
#SBATCH --mail-user=dc5535@nyu.edu
#SBATCH --account=pr_212_general
module purge

#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; python3 download.py"

#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/train_replay.sh"
singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; huggingface-cli download --local-dir Llama-3.2-3B-Instruct meta-llama/Llama-3.2-3B-Instruct  --exclude "original/*""

#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; MAX_JOBS=4 pip install flash-attn --no-build-isolation --use-pep517 -v"
#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; MAX_JOBS=4 pip install flash-attn==2.8.1 --no-build-isolation --use-pep517 -v"
#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; pip install -r requirements.txt"
#
#end