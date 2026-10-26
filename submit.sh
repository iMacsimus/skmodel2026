#!/bin/bash
GRID=$1
THREADS=$2

echo "arg1=[$1] arg2=[$2] argc=$#"

if [ -z "$GRID" ] || [ -z "$THREADS" ]; then
    echo "Usage: $0 <GRID> <THREADS>"
    exit 1
fi

if [ "$THREADS" -gt 160 ]; then
    echo "Threads must be <= 160"
    exit 1
fi

CORES=$(( (THREADS + 7) / 8 ))
if [ "$CORES" -lt 1 ]; then CORES=1; fi

JOB="main_${GRID}_${THREADS}"

sed -e "s/@JOB@/$JOB/g" \
    -e "s/@GRID@/$GRID/g" \
    -e "s/@THREADS@/$THREADS/g" \
    main_grid_threads.template | \
    bsub -n "$CORES" -R "span[hosts=1] affinity[core($CORES)]"