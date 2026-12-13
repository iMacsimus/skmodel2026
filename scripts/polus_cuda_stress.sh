#!/bin/bash -l
#BSUB -J cuda-memory-stress
#BSUB -q short
#BSUB -n 2
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=2:mode=exclusive_process"
#BSUB -W 00:10
#BSUB -o cuda-stress-%J.out
#BSUB -e cuda-stress-%J.err

set -eo pipefail
cd "${LS_SUBCWD:-$PWD}"
module load OpenMPI/4.0.0
ulimit -s 10240

nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
mpi_args=(--mca pml ob1 --mca btl self,smcuda --mca btl_smcuda_use_cuda_ipc 0)
grids=(864 1088)  # About 14.6 GiB per GPU with the error buffers allocated.
for ranks in 1 2; do
  grid=${grids[ranks - 1]}
  printf '\nSTART main-cuda N=%s L=1 ranks=%s check_error=1\n' "$grid" "$ranks"
  mpirun -np "$ranks" "${mpi_args[@]}" ./main-cuda "$grid" 1 1
  printf 'DONE main-cuda N=%s L=1 ranks=%s check_error=1\n' "$grid" "$ranks"
done
