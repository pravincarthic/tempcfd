#!/bin/bash
#SBATCH --job-name=pse-nemo-gpu
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4              # A100 SXM (use 8 on DGX A100 nodes)
#SBATCH --ntasks-per-node=32           # 8 ranks per GPU under MPS
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --exclusive
#SBATCH --output=pse-gpu-%j.out

set -euo pipefail
module purge
module load gcc openmpi cuda           # site-specific

export OMP_NUM_THREADS=1
# several ranks share each A100 through MPS (one daemon per node)
srun --ntasks-per-node=1 nvidia-cuda-mps-control -d || true

CFG=${1:-config/su2_nemo_air7_gpu.json}
OUT=${2:-results/$SLURM_JOB_ID}
# build once:  make -C cpp cuda   (nvcc sm_80, MPI)
# batches of parallel.batch modes per rank through the CUDA kernels;
# rank r uses GPU local_rank % n_gpus
srun --cpu-bind=cores cpp/build/pse-nemo-cuda "$CFG" -o "$OUT"

srun --ntasks-per-node=1 bash -c 'echo quit | nvidia-cuda-mps-control' || true
