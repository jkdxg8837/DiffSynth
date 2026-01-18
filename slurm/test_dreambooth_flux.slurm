#!/bin/bash
#
#SBATCH --job-name=db_flux_test # Job name for tracking
#SBATCH --partition=mlsys-ada  # Partition you wish to use (see above for list)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32      # Number of CPU threads used by your job
#SBATCH --gres=gpu:1     # Number of GPUs to use 
# 80GB of system RAM will be allocated with 1 GPU specified

#SBATCH --time=1-00:00:00      # Job time limit set to 2 days (48 hours)
#SBATCH --output=./joboutput/zimage_%j.out # Standard out from your job
#SBATCH --error=./joboutput/zimage_%j.err  # Standard error from your job

## Initialisation ##
source /etc/profile.d/modules.sh
source /etc/profile.d/conda.sh
source ~/.bashrc
conda activate /dcs/large/u5649209/envs/zimage

## Execute your program(s) ##
python slurm/test_dreambooth_flux.py \
--ckpt_path "/dcs/pg24/u5649209/data/workspace/DiffSynth-Studio/models/train/db_FLUX.1-dev_lora_reinit_25/epoch-0.safetensors"