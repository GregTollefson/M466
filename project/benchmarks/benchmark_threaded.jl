# benchmark_threaded.jl
# CPU multigrid thread-scaling benchmark

using LinearAlgebra
using Statistics
using Printf
using Random

include("../src/cpu/operator.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/redblack_threaded.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/multigrid.jl")

BLAS.set_num_threads(1)
Random.seed!(42)

function benchmark_operation!(operation, u; reps=10)

    # Warm-up: exclude initial compilation
    fill!(u, 0.0)
    operation()

    times = zeros(reps)

    for k in 1:reps

        # Reset solution outside timed region
        fill!(u, 0.0)

        times[k] = @elapsed operation()

    end

    return 1000 * median(times)
end


function run_benchmarks()

    println("CPU Multigrid Thread Scaling")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())

    for N in [63, 127, 255, 511, 1023, 2047]

        h = 1.0 / (N + 1)
        f = rand(N, N)

        u = zeros(Float64, N+2, N+2)

        # Sequential smoothing
        smooth_seq = benchmark_operation!(
            () -> redblack_step!(u, f, h), u
        )

        # Threaded smoothing
        smooth_thr = benchmark_operation!(
            () -> redblack_step_threaded!(u, f, h), u
        )

        # Sequential V-cycle
        vcycle_seq = benchmark_operation!(
            () -> vcycle!(u, f, h;
                          smoother=redblack_step!), u
        )

        # Threaded V-cycle
        vcycle_thr = benchmark_operation!(
            () -> vcycle!(u, f, h;
                          smoother=redblack_step_threaded!), u
        )

        println("\nGrid size N = ", N)
        println("Number of unknowns = ", N^2)
        println("-"^76)

        @printf("%-24s %14s %14s %12s\n",
                "Operation", "Serial(ms)",
                "Threaded(ms)", "Speedup")

        println("-"^76)

        @printf("%-24s %14.6f %14.6f %11.3fx\n",
                "Red-black smoothing",
                smooth_seq, smooth_thr,
                smooth_seq / smooth_thr)

        @printf("%-24s %14.6f %14.6f %11.3fx\n",
                "Complete V-cycle",
                vcycle_seq, vcycle_thr,
                vcycle_seq / vcycle_thr)
    end
end

run_benchmarks()