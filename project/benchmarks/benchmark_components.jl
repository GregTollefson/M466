
# benchmark_components.jl
# M2.1c - CPU component-level benchmarking

using LinearAlgebra
using Statistics
using Printf

include("../src/cpu/operator.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/multigrid.jl")

BLAS.set_num_threads(1)

const REPEATS = 5

# Benchmark an individual operation
function benchmark_operation(operation; setup=()->nothing)

    # Warm-up run
    setup()
    operation()

    times = zeros(REPEATS)
    allocations = zeros(REPEATS)

    for k in 1:REPEATS

        # Restore initial conditions
        setup()

        # Garbage collection outside timed region
        GC.gc()

        result = @timed operation()

        times[k] = result.time
        allocations[k] = result.bytes
    end

    return (
        median_time = median(times),
        min_time = minimum(times),
        allocated_mb = median(allocations) / 1e6
    )
end


# Benchmark all components at a given grid size
function benchmark_components(N)

    h = 1.0 / (N + 1)
    Nc = (N - 1) ÷ 2

    u = zeros(Float64, N+2, N+2)
    f = ones(Float64, N, N)

    # Generate a representative intermediate solution
    vcycle!(u, f, h)

    # Prepare working arrays
    u_ref = copy(u)
    u_work = copy(u)

    # Prepare residual and coarse-grid correction
    r = compute_residual(u_ref, f, h)
    rc = restrict_full_weighting(r)

    ec = zeros(Float64, Nc+2, Nc+2)
    vcycle!(ec, rc, 2*h)

    ef = prolong_bilinear(ec[2:Nc+1, 2:Nc+1])

    # Restore working solution before mutating operations
    reset_u!() = copyto!(u_work, u_ref)

    # Operations to benchmark
    operations = [
        (
            "Red-black smoothing",
            () -> redblack_step!(u_work, f, h),
            reset_u!
        ),
        (
            "Poisson operator",
            () -> apply_operator(u_ref, h),
            () -> nothing
        ),
        (
            "Residual calculation",
            () -> compute_residual(u_ref, f, h),
            () -> nothing
        ),
        (
            "Restriction",
            () -> restrict_full_weighting(r),
            () -> nothing
        ),
        (
            "Prolongation + slice",
            () -> prolong_bilinear(ec[2:Nc+1, 2:Nc+1]),
            () -> nothing
        ),
        (
            "Solution correction",
            () -> (u_work[2:N+1, 2:N+1] .+= ef),
            reset_u!
        ),
        (
            "Relative residual",
            () -> relative_residual(u_ref, f, h),
            () -> nothing
        ),
        (
            "Complete V-cycle",
            () -> vcycle!(u_work, f, h),
            reset_u!
        )
    ]

    println("\nGrid size N = ", N)
    println("Number of unknowns = ", N^2)
    println("-"^78)

    @printf("%-26s %14s %14s %18s\n",
            "Operation",
            "Median(ms)",
            "Min(ms)",
            "Allocated(MB)")

    println("-"^78)

    for (name, operation, setup) in operations

        result = benchmark_operation(operation; setup=setup)

        @printf("%-26s %14.6f %14.6f %18.6f\n",
                name,
                result.median_time * 1000,
                result.min_time * 1000,
                result.allocated_mb)
    end

    println("-"^78)
end


# Main benchmark
function main()

    println("\nCPU Multigrid Component Benchmark")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())
    println("Repetitions:   ", REPEATS)

    grid_sizes = [63, 127, 255, 511, 1023, 2047]

    for N in grid_sizes
        benchmark_components(N)
    end
end

main()
