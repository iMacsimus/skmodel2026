#!/bin/bash
#SBATCH --job-name=mpi-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=mpi-sweep-%j.out
#SBATCH --error=mpi-sweep-%j.err

set -euo pipefail
cd "$HOME/skmodel2026"
executable="$PWD/build/main-mpi"
launcher=/usr/lib/a3net/mpich/bin/mpirun
binary_hash=$(sha256sum "$executable" | cut -d ' ' -f 1)
results="$PWD/mpi-results/$binary_hash"
mkdir -p "$results"
exec 9>"$results/sweep.lock"
flock -n 9 || { echo 'Another sweep is running for this binary'; exit 1; }
export OMP_NUM_THREADS=1

for grid in 128 256 512; do
  for length in 1 3.141592653589793; do
    for processes in 1 4 8 16 32; do
      for repeat in 1 2 3; do
        run="N${grid}_L${length}_P${processes}_R${repeat}"
        output="$results/$run.out"
        if [[ -f "$results/$run.done" ]]; then
          echo "SKIP $run"
          continue
        fi
        echo "START $run $(date -Is)"
        if "$launcher" -n "$processes" "$executable" "$grid" "$length" 1 1 >"$output.partial" 2>"$results/$run.err"; then
          if ! grep -q '^Total time: ' "$output.partial"; then
            echo "Incomplete output: $run" >&2
            exit 1
          fi
          mv "$output.partial" "$output"
          touch "$results/$run.done"
          echo "DONE $run $(date -Is)"
        else
          echo "FAILED $run; resubmit to retry" >&2
          exit 1
        fi
      done
    done
  done
done
