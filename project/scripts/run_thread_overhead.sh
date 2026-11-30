#!/bin/bash

# Benchmark Julia thread scheduling overhead

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

mkdir -p results

for t in 1 2 4 8 16 32
do
    echo "Running benchmark with $t threads..."

    julia --project=.. --threads=$t benchmarks/benchmark_thread_overhead.jl \
        | tee results/thread_overhead_${t}.txt

    echo ""
done

echo "Thread overhead benchmarks complete."
