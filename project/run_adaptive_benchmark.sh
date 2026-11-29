#!/bin/bash

set -euo pipefail

mkdir -p results

for t in 1 2 4 8 16 32
do
    echo "Running comparative benchmark with $t threads..."

    julia --project=.. --threads=$t benchmark_adaptive.jl \
        | tee results/thread_scaling_adaptive_${t}.txt

    echo ""
done

echo "Comparative benchmarks complete."
