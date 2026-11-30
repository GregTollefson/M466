
# benchmark_cpu.jl
# M2.1 - Sequential CPU performance baseline

using LinearAlgebra
using Statistics
using Printf

include("../src/cpu/operator.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/multigrid.jl")

BLAS.set_num_threads(1)

# Benchmark configuration
const TOL = 1e-8
const MAXCYCLES = 50
const REPEATS = 5

# Solve the Poisson equation using multigrid
function solve_multigrid!(u, f, h)

    cycles = 0
    res = relative_residual(u, f, h)

    while res > TOL && cycles < MAXCYCLES
        vcycle!(u, f, h)
        cycles += 1
        res = relative_residual(u, f, h)
    end

    return cycles, res
end

# Benchmark a single grid size
function benchmark_grid(N)

    h = 1.0 / (N + 1)

    u = zeros(Float64, N+2, N+2)
    f = ones(Float64, N, N)

    # Warm-up run (excluded from measurements)
    solve_multigrid!(u, f, h)

    times = zeros(REPEATS)
    allocations = zeros(REPEATS)

    cycles = 0
    res = 0.0

    for k in 1:REPEATS

        # Reset the initial solution
        fill!(u, 0.0)

        # Garbage collection before timing
        GC.gc()

        # Measure execution time and allocated bytes
        result = @timed solve_multigrid!(u, f, h)

        cycles, res = result.value

        times[k] = result.time
        allocations[k] = result.bytes

        @assert res < TOL "Solver failed to converge"
    end

    return (
        N = N,
        unknowns = N^2,
        cycles = cycles,
        residual = res,
        median_time = median(times),
        min_time = minimum(times),
        allocated_mb = median(allocations) / 1e6
    )
end

# Main benchmark
function main()

    grid_sizes = [63, 127, 255, 511, 1023, 2047]

    println("\nSequential CPU Multigrid Benchmark")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())
    println("Repetitions:   ", REPEATS)

    println("-"^100)

    @printf("%8s %12s %8s %14s %12s %12s %14s\n",
            "N", "Unknowns", "Cycles", "Residual",
            "Median(s)", "Min(s)", "Allocated(MB)")

    println("-"^100)

    for N in grid_sizes

        r = benchmark_grid(N)

        @printf("%8d %12d %8d %14.4e %12.6f %12.6f %14.3f\n",
                r.N,
                r.unknowns,
                r.cycles,
                r.residual,
                r.median_time,
                r.min_time,
                r.allocated_mb)
    end

    println("-"^100)
end

main()
