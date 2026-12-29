#!/bin/bash
#SBATCH --job-name=semid2
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# Submit from the project folder:  sbatch slurm/run.sbatch
# Four jobs share the list of runs. Submit again to continue anything unfinished.
set -e
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'"
python prepare.py
python sweep.py --shard "$SLURM_ARRAY_TASK_ID" --shards 4 --max-hours 47 || echo "sweep stopped early, see above"
python analyze.py
