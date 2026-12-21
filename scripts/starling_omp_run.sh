#!/bin/bash
#SBATCH --job-name=starling-omp
#SBATCH --partition=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=starling-omp-%j.out
#SBATCH --error=starling-omp-%j.err

set -euo pipefail

if [[ -n ${SLURM_JOB_ID:-} ]]; then
  scripts_dir="${SLURM_SUBMIT_DIR:?}/scripts"
else
  scripts_dir=$(dirname -- "${BASH_SOURCE[0]}")
fi
exec bash "$scripts_dir/starling_run.sh" --omp-pi "$@"
