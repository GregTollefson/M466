#!/bin/bash

# Benchmark Julia thread scheduling overhead

set -euo pipefail

mkdir -p results

for t in 1 2 4 8 16 32
do
    echo "Running benchmark with $t threads..."

    julia --project=.. --threads=$t benchmark_thread_overhead.jl \
        | tee results/thread_overhead_${t}.txt

    echo ""
done

echo "Thread overhead benchmarks complete."
