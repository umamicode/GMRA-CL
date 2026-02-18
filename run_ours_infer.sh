#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem=20G
#SBATCH --time=23:00:00
#SBATCH --job-name=ours_infer
#SBATCH --output=ours_infer_%j.out
#SBATCH --error=ours_infer_%j.err
#SBATCH --mail-user=dc5535@nyu.edu
#SBATCH --account=pr_212_general
module purge


#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/ours/infer_seq_0.2.sh"
#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/ours/infer_seq_0.4.sh"
#singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/ours/infer_seq_0.6.sh"
singularity exec --nv --overlay /scratch/dc5535/lm/lm.ext3:ro /scratch/dc5535/lm/lm.sif /bin/bash -c "source /ext3/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256; sh scripts/ours/infer_seq_0.8.sh"

#end