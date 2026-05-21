#!/bin/bash
#SBATCH --job-name=cavity_rbc
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

echo "========================================================="
echo "Starting Concurrent RBC Single and Multi Agent Training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
date
echo "========================================================="

# 1. Environment Setup
module load nvhpc/26.1 miniforge3/26.1.0
source activate cans_drl

export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export LD_LIBRARY_PATH="$SLURM_SUBMIT_DIR/../dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH"

export OMP_NUM_THREADS=1
export OMPI_MCA_rmaps_base_oversubscribe=1
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"

echo "Conda environment: $CONDA_DEFAULT_ENV"
nvidia-smi
echo "========================================================="

# Create dedicated log directories so the outputs don't mix in the slurm.out file
#mkdir -p logs_rbc_single logs_rbc_multi
mkdir -p logs_rbc_single_nogru logs_rbc_multi_nogru

# 2. Launch both jobs simultaneously in the background
echo "Launching train_rbc_single.py (nogru) in background..."
python train_rbc_single.py --config config_rbc_nogru.yaml --checkpoint-dir ./checkpoints_rbc_single_nogru --logs-dir ./logs_rbc_single_nogru > logs_rbc_single_nogru/terminal_output.log 2> logs_rbc_single_nogru/terminal_error.log &
PID_SINGLE=$!

echo "Launching train_rbc_multi.py (nogru) in background..."
python train_rbc_multi.py --config config_rbc_nogru.yaml --checkpoint-dir ./checkpoints_rbc_multi_nogru --logs-dir ./logs_rbc_multi_nogru > logs_rbc_multi_nogru/terminal_output.log 2> logs_rbc_multi_nogru/terminal_error.log &
PID_MULTI=$!

# 3. Wait for both jobs to finish
echo "Waiting for both jobs to complete..."
wait $PID_SINGLE
echo "Single-agent job completed (Status: $?)"

wait $PID_MULTI
echo "Multi-agent job completed (Status: $?)"

echo "========================================================="
echo "All training finished"
date
echo "========================================================="
