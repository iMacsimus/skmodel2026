#!/bin/bash
#SBATCH --job-name=mpi-timing
#SBATCH --partition=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=mpi-timing-%j.out
#SBATCH --error=mpi-timing-%j.err

set -euo pipefail

run_case() {
  local mode=$1 grid=$2 ranks=$3 threads=$4
  local cpu_threads_per_core=1 check_error repeat
  if (( ranks * threads > 48 )); then
    cpu_threads_per_core=2
  fi
  for check_error in 0 1; do
    for repeat in 1 2 3; do
      printf '\nSTART main-%s N=%s L=1 ranks=%s threads=%s check_error=%s repeat=%s\n' \
        "$mode" "$grid" "$ranks" "$threads" "$check_error" "$repeat"
      if [[ $plan_only == false ]]; then
        OMP_NUM_THREADS="$threads" srun --exact --input=none --mpi=pmi2 \
          --nodes=1 --ntasks="$ranks" --cpus-per-task="$threads" \
          --threads-per-core="$cpu_threads_per_core" --cpu-bind=threads \
          "./build/main-$mode" "$grid" 1 "$check_error" "$threads"
      fi
    done
  done
}

plan_only=false
if [[ ${1:-} == --plan ]]; then
  plan_only=true
else
  cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
  test -x ./build/main-mpi
  test -x ./build/main-mpi-openmp
  export LD_LIBRARY_PATH="/usr/lib/a3net/mpich/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export MPIR_CVAR_NEMESIS_NETMOD=tcp
  export OMP_PLACES=threads OMP_PROC_BIND=spread OMP_DYNAMIC=false
fi

for grid in 128 256 512; do
  for ranks in 2 4 8 16 32 48 64 96; do
    run_case mpi "$grid" "$ranks" 1
  done
  for ranks in 1 2 4 8 12 16 24; do
    run_case mpi-openmp "$grid" "$ranks" 4
  done
done
for grid in 768 1024; do
  run_case mpi "$grid" 48 1
  run_case mpi-openmp "$grid" 12 4
done
