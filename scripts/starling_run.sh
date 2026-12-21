#!/bin/bash
#SBATCH --job-name=starling-sweep
#SBATCH --partition=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=starling-sweep-%j.out
#SBATCH --error=starling-sweep-%j.err

set -euo pipefail

physical_cores=48
logical_cpus=96
grids=(128 256 512 768 1024)
lengths=(1 3.141592653589793)
error_modes=(0 1)
omp_threads=(2 4 8 16 32 48 64 96)
mpi_ranks=(2 4 8 16 32 48 64 96)
hybrid_four_thread_ranks=(1 2 4 8 16 24)
repetitions=8
omp_only=false
if [[ ${1:-} == --omp-pi ]]; then
  omp_only=true
  grids=(128 256 512)
  lengths=(3.141592653589793)
  shift
fi

run_case() {
  local grid=$1 length=$2 check_error=$3 mode=$4 ranks=$5 threads=$6
  if (( ranks * threads > logical_cpus )); then
    echo "Configuration exceeds one Starling node: ${ranks}x${threads}" >&2
    exit 1
  fi
  local cpu_threads_per_core=1 mpi=none repeat run output
  if (( ranks * threads > physical_cores )); then
    cpu_threads_per_core=2
  fi
  if [[ $mode == mpi* ]]; then
    mpi=pmi2
  fi

  for ((repeat = 1; repeat <= repetitions; ++repeat)); do
    run="${mode}_N${grid}_L${length}_E${check_error}_P${ranks}_T${threads}_R${repeat}"
    if "$plan_only"; then
      printf '%s\n' "$run"
      continue
    fi
    output="$results/$run.out"
    if [[ -f "$results/$run.done" ]]; then
      echo "SKIP $run"
      continue
    fi

    echo "START $run $(date -Is)"
    OMP_NUM_THREADS="$threads" srun --exact --input=none --mpi="$mpi" \
      --nodes=1 --ntasks="$ranks" --cpus-per-task="$threads" \
      --threads-per-core="$cpu_threads_per_core" --cpu-bind=threads \
      "$build_dir/main-$mode" "$grid" "$length" "$check_error" "$threads" \
      >"$output.partial" 2>"$results/$run.err" || {
        echo "FAILED $run. See $results/$run.err. Resubmit to retry." >&2
        exit 1
      }
    if ! grep -Eq '^(Compute time|Total program time): ' "$output.partial"; then
      echo "Incomplete output: $run" >&2
      exit 1
    fi
    mv "$output.partial" "$output"
    touch "$results/$run.done"
    echo "DONE $run $(date -Is)"
  done
}

estimate_case() {
  local mode=$1 ranks=$2 threads=$3
  local workers=$((ranks * threads))
  if (( workers > physical_cores )); then
    workers=$physical_cores
  fi
  # Estimate work per core. Prefer error checking off when estimates tie.
  local estimate=$((grid * grid * grid / workers))
  printf '%d %s %s %s %s %d %d\n' \
    "$estimate" "$check_error" "$grid" "$length" "$mode" "$ranks" "$threads"
}

sweep_cases() {
  local grid length check_error threads ranks
  for grid in "${grids[@]}"; do
    for length in "${lengths[@]}"; do
      for check_error in "${error_modes[@]}"; do
        if (( grid == 768 || grid == 1024 )); then
          estimate_case mpi 48 1
          estimate_case openmp 1 32
          continue
        fi
        estimate_case seq 1 1
        for threads in "${omp_threads[@]}"; do
          estimate_case openmp 1 "$threads"
        done
        if "$omp_only"; then
          continue
        fi
        for ranks in "${mpi_ranks[@]}"; do
          estimate_case mpi "$ranks" 1
        done
        for ranks in "${hybrid_four_thread_ranks[@]}"; do
          estimate_case mpi-openmp "$ranks" 4
        done
      done
    done
  done
}

run_sweep() {
  local estimate check_error grid length mode ranks threads
  sweep_cases | LC_ALL=C sort -s -k1,1n -k2,2n |
    while read -r estimate check_error grid length mode ranks threads; do
      run_case "$grid" "$length" "$check_error" "$mode" "$ranks" "$threads"
    done
}

if [[ ${1:-} == --plan ]]; then
  plan_only=true
  run_sweep
  exit
fi
plan_only=false

: "${SLURM_JOB_ID:?Submit this script with sbatch on Starling}"
cd "${SLURM_SUBMIT_DIR:?}"
build_dir=${STARLING_BUILD_DIR:-"$PWD/build"}
binaries=("$build_dir"/main-{seq,openmp})
if ! "$omp_only"; then
  binaries+=("$build_dir"/main-{mpi,mpi-openmp})
fi
for binary in "${binaries[@]}"; do
  if [[ ! -x "$binary" ]]; then
    echo "Missing executable: $binary" >&2
    exit 1
  fi
done

# This is a one-node sweep. The A3 netmod exhausts injection buffers at 48 ranks.
export LD_LIBRARY_PATH="/usr/lib/a3net/mpich/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MPIR_CVAR_NEMESIS_NETMOD=tcp
export OMP_PLACES=threads OMP_PROC_BIND=spread OMP_DYNAMIC=false

results="$PWD/starling-results"
mkdir -p "$results"
exec 9>"$results/sweep.lock"
flock -n 9 || { echo 'Another sweep is using this results directory' >&2; exit 1; }

run_sweep
