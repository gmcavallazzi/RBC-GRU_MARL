#!/bin/bash
#SBATCH --job-name=dd_tctrl
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

echo "========================================================="
echo "Salt-finger DD MARL Training — Temperature control"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
date
echo "========================================================="

module load nvhpc/26.1 miniforge3/26.1.0
source activate cans_drl

export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
nvidia-smi

python train_dd_multi.py --config config_dd_fingers_tcontrol.yaml --device cuda

echo "Training finished"
date
