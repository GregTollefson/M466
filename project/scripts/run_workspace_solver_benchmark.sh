#!/bin/bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

mkdir -p results

for t in 2 4 8 16 32; do

    echo "Benchmarking complete solver with $t Julia threads"

    julia --project=.. --threads=$t \
        benchmarks/benchmark_workspace_solver.jl \
        | tee "results/m23_solver_t${t}.log"

done
