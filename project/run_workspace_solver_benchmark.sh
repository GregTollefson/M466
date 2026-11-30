#!/bin/bash

set -euo pipefail

mkdir -p results

for t in 2 4 8 16 32; do

    echo "Benchmarking complete solver with $t Julia threads"

    julia --project=.. --threads=$t \
        benchmark_workspace_solver.jl \
        | tee "results/m23_solver_t${t}.log"

done
