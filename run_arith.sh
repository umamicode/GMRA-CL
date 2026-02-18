#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:3
#SBATCH --mem=50G
#SBATCH --time=48:00:00
#SBATCH --job-name=task_arithmetic
#SBATCH --output=task_arithmetic.out
#SBATCH --error=task_arithmetic_%j.err
#SBATCH --mail-user=dc5535@nyu.edu
#SBATCH --account=pr_212_general
module purge

singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/icarl/train_icarl_0.2.sh"
#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/icarl/train_icarl_0.4.sh"
#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/icarl/train_icarl_0.6.sh"
#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/icarl/train_icarl_0.8.sh"

#end