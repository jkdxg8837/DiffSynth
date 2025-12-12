#!/bin/bash
#
#SBATCH --job-name=zimage_finetune # Job name for tracking
<<<<<<< HEAD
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
python slurm/train_dreambooth_zimage.py
=======
#SBATCH --partition=gpu  # Partition you wish to use (see above for list)
#SBATCH --gres=gpu:ampere_a100:1 # Number of GPUs to use 
#SBATCH --account=su007-hw-gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32      # Number of CPU threads used by your job
# 80GB of system RAM will be allocated with 1 GPU specified

#SBATCH --time=2-00:00:00      # Job time limit set to 2 days (48 hours)
#SBATCH --output=./joboutput/joboutput_%j.out # Standard out from your job
#SBATCH --error=./joboutput/joboutput_%j.err  # Standard error from your job

## Initialisation ##
source /home/j/jiayang_gu/.bashrc
source activate omini
export WANDB_KEY="05e08cadfa8f29b4fb78407724e732c453648de6"
export PROJECT="pretrain_sit"

## Execute your program(s) ##
python /home/j/jiayang_gu/workspace/DiffSynth-Studio/slurm/train_dreambooth_zimage.py
>>>>>>> 1fc52d7 (11)
