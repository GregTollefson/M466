# benchmark_adaptive.jl
# Comparative CPU multigrid benchmark

using LinearAlgebra
using Statistics
using Printf
using Random

include("../src/cpu/operator.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/redblack_threaded.jl")
include("../src/cpu/redblack_static.jl")
include("../src/cpu/redblack_adaptive.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/multigrid.jl")

BLAS.set_num_threads(1)
Random.seed!(42)

function benchmark_methods!(methods, u, f, h;
                            reps=10, cycle=false)

    m = length(methods)
    times = zeros(reps, m)

    # Warm-up all implementations
    for (_, smoother) in methods
        fill!(u, 0.0)

        if cycle
            vcycle!(u, f, h; smoother=smoother)
        else
            smoother(u, f, h)
        end
    end

    # Benchmark with rotating execution order
    for k in 1:reps
        for j in 1:m

            idx = mod1(j + k - 1, m)
            smoother = methods[idx][2]

            # Garbage collection outside timed region
            if cycle
                GC.gc()
            end

            # Reset initial conditions
            fill!(u, 0.0)

            if cycle
                times[k, idx] = @elapsed vcycle!(
                    u, f, h; smoother=smoother)
            else
                times[k, idx] = @elapsed smoother(u, f, h)
            end
        end
    end

    return times .* 1000
end


function print_results(methods, times)

    baseline = median(times[:, 1])

    @printf("%-16s %14s %14s %12s\n",
            "Method", "Median(ms)", "Min(ms)", "Speedup")

    println("-"^62)

    for j in eachindex(methods)

        med = median(times[:, j])
        minval = minimum(times[:, j])
        speedup = baseline / med

        @printf("%-16s %14.6f %14.6f %11.3fx\n",
                methods[j][1], med, minval, speedup)
    end
end


function run_benchmarks()

    methods = [
        ("Sequential", redblack_step!),
        ("Dynamic",    redblack_step_threaded!),
        ("Static",     redblack_step_static!),
        ("Adaptive",   redblack_step_adaptive!)
    ]

    println("CPU Multigrid Comparative Benchmark")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())

    for N in [63, 127, 255, 511, 1023, 2047]

        h = 1.0 / (N + 1)
        f = rand(N, N)
        u = zeros(Float64, N+2, N+2)

        println("\n", "="^62)
        println("Grid size N = ", N)
        println("Number of unknowns = ", N^2)
        println("="^62)

        println("\nRed-black smoothing\n")

        times = benchmark_methods!(
            methods, u, f, h; cycle=false)

        print_results(methods, times)

        println("\nComplete V-cycle\n")

        times = benchmark_methods!(
            methods, u, f, h; cycle=true)

        print_results(methods, times)
    end
end

run_benchmarks()