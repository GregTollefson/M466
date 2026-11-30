#!/bin/bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

mkdir -p results

for t in 1 2 4 8 16 32
do
    echo "Running comparative benchmark with $t threads..."

    julia --project=.. --threads=$t benchmarks/benchmark_adaptive.jl \
        | tee results/thread_scaling_adaptive_${t}.txt

    echo ""
done

echo "Comparative benchmarks complete."
