#!/bin/bash
#SBATCH --job-name=flow_matching
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:H100_SXM5
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=12:00:00

ml python/3.12.1
source $GROUP_HOME/envs/flow-matching/bin/activate

cd $SCRATCH/flow_matching
CKPT_DIR=checkpoints/vanilla_${SLURM_JOB_ID}
mkdir -p logs $CKPT_DIR

python train.py --config configs/cifar10.yaml --epochs 300 --checkpoint_dir $CKPT_DIR
