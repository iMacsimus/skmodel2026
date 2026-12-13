#!/bin/bash -l
#BSUB -J cuda-sweep
#BSUB -q short
#BSUB -n 2
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=2:mode=exclusive_process"
#BSUB -W 00:10
#BSUB -o cuda-sweep-%J.out
#BSUB -e cuda-sweep-%J.err

set -eo pipefail
cd "${LS_SUBCWD:-$PWD}"
module load OpenMPI/4.0.0
ulimit -s 10240

mpi_args=(--mca pml ob1 --mca btl self,smcuda --mca btl_smcuda_use_cuda_ipc 0)
for grid in 128 256 512 864 1088; do
  ranks_for_grid=(1 2)
  if (( grid == 1088 )); then
    ranks_for_grid=(2)
  fi
  for length in 1 3.141592653589793; do
    for ranks in "${ranks_for_grid[@]}"; do
      for check_error in 0 1; do
        for repeat in 1 2 3; do
          printf '\nSTART main-cuda N=%s L=%s ranks=%s check_error=%s repeat=%s\n' \
            "$grid" "$length" "$ranks" "$check_error" "$repeat"
          mpirun -np "$ranks" "${mpi_args[@]}" ./main-cuda "$grid" "$length" "$check_error"
          printf 'DONE main-cuda N=%s L=%s ranks=%s check_error=%s repeat=%s\n' \
            "$grid" "$length" "$ranks" "$check_error" "$repeat"
        done
      done
    done
  done
done
